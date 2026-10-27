#!/usr/bin/env python3
"""Build Furiosa RNGD artifacts (SDK 2026.4).

  llm : `fxb build <output>/source <output>/model.fxb` -- an FXB kernel bundle. source/ is the HF
        checkout (symlinks) with the config/lm_head fixes the registry fallback needs
        (fxb_compat.py); furiosa_llm.LLM(<output>/source, fxb=<output>/model.fxb) loads both.
        --model is a README name (settings from src/profiler/model_set.py NPU_BUILD) or an HF id.
  cv  : torch.export -> Furiosa rewrites -> furiosa.torch compiler -> EDF (or graph only with
        --skip-compile, which is what artifact_flops.py reads).
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import operator
import os
import re
import shlex
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
DEFAULT_ARTIFACT_ROOT = ROOT / "outputs" / "furiosa_artifacts"
FXB_NAME = "model.fxb"
FXB_SOURCE = "fxb_source.json"   # model.fxb 옆: {"model", "hf_id", "source", "chips", "changes", "furiosa_llm"}
FXB_SOURCE_DIR = "source"         # fxb_compat.prepare_source 가 만든 로컬 모델 폴더 (LLM(<이 폴더>, fxb=...))


def ensure_stdlib_profile_module() -> None:
    """Prevent local profile.py from shadowing stdlib profile for cProfile users."""

    existing = sys.modules.get("profile")
    existing_file = getattr(existing, "__file__", "") if existing is not None else ""
    if existing is not None and existing_file and Path(existing_file).resolve() != THIS_DIR / "profile.py":
        return

    saved_path = list(sys.path)
    try:
        sys.modules.pop("profile", None)
        sys.path = [
            entry
            for entry in sys.path
            if Path(entry or os.getcwd()).resolve() != THIS_DIR
        ]
        __import__("profile")
    finally:
        sys.path = saved_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Furiosa RNGD artifact (SDK 2026.4).")
    parser.add_argument("--type", choices=["auto", "llm", "cv"], default="auto", help="Artifact type to build.")
    parser.add_argument("--model", required=True,
                        help="LLM: README name (src/profiler/model_set.py) or Hugging Face id. CV: torchvision model name.")
    parser.add_argument(
        "--mode",
        choices=["build", "download"],
        default="build",
        help="LLM: build = fxb build; download = fxb download <repo> (prebuilt FXB into the FXB cache).",
    )
    parser.add_argument("--output", type=Path, help="Output directory (default outputs/furiosa_artifacts/<type>/<name>).")
    parser.add_argument("--force", action="store_true",
                        help="Rebuild even if the output already exists. By default a finished build is skipped.")
    parser.add_argument("--dry-run", action="store_true")
    # -- CV
    parser.add_argument("--image-size", type=int, default=224, help="CV input image size.")
    parser.add_argument("--split", action="store_true", help="For CV, build one EDF per model stage/block.")
    parser.add_argument(
        "--fusion",
        type=int,
        default=1,
        help="CV only: PEs fused into one logical device. ResNet/EfficientNet need 4 "
             "(large 3x3 convs overflow 1-PE SRAM); MobileNet builds at 1. Avoid 8 "
             "(tactic-solver bug).",
    )
    parser.add_argument("--stop-on-error", action="store_true", help="Stop split CV build at the first failed component.")
    parser.add_argument("--skip-compile", action="store_true", help="For CV, run export/rewrite/verification only.")
    parser.add_argument("--verify-rewrites", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--rewrite-rtol", type=float, default=1e-4)
    parser.add_argument("--rewrite-atol", type=float, default=1e-4)
    # -- LLM (passed through to fxb build, same names)
    parser.add_argument("-tp", "--tensor-parallel-size", type=int, help="PEs per tensor-parallel group (default: model preset)")
    parser.add_argument("-pp", "--pipeline-parallel-size", type=int)
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument("-O", "--optim-level", choices=["O0", "O1", "O2", "O3"],
                        help="bucket filtering: O0 minimal .. O3 full (fxb default O3)")
    parser.add_argument("--tokenwise-buckets")
    parser.add_argument("--attention-buckets")
    parser.add_argument("--exclude-attention-buckets")
    parser.add_argument("--concurrency", type=int, help="parallel kernel compilations")
    parser.add_argument("--compiler-cache-dir", type=Path)
    return parser.parse_args()



def safe_name(value: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]+", "_", value).strip("_").lower()


def resolve_artifact_type(args: argparse.Namespace) -> str:
    if args.type != "auto":
        return args.type
    try:
        import torchvision.models as models

        if hasattr(models, args.model):
            return "cv"
    except Exception:
        pass
    return "llm"


def default_output_for(args: argparse.Namespace, artifact_type: str) -> Path:
    if args.output is not None:
        return args.output
    return DEFAULT_ARTIFACT_ROOT / artifact_type / safe_name(args.model.split("/")[-1])



def make_conv_max_pool2d(torch_mod: Any, nn_mod: Any, channels: int, *, stride: int = 2, padding: int = 1) -> Any:
    class ConvMaxPool2d(nn_mod.Module):
        def __init__(self) -> None:
            super().__init__()
            for idx, (row, col) in enumerate((r, c) for r in range(3) for c in range(3)):
                weight = torch_mod.zeros(channels, 1, 3, 3)
                weight[:, 0, row, col] = 1.0
                self.register_buffer(f"w{idx}", weight)

        @staticmethod
        def pairmax(left: Any, right: Any) -> Any:
            return torch_mod.nn.functional.relu(left - right) + right

        def forward(self, source: Any) -> Any:
            values = [
                torch_mod.nn.functional.conv2d(
                    source,
                    getattr(self, f"w{idx}"),
                    None,
                    stride,
                    padding,
                    1,
                    channels,
                )
                for idx in range(9)
            ]
            current = values[0]
            for value in values[1:]:
                current = self.pairmax(current, value)
            return current

    return ConvMaxPool2d()


def make_split_output_conv2d(torch_mod: Any, nn_mod: Any, conv: Any, *, chunk_size: int = 64) -> Any:
    class SplitOutputConv2d(nn_mod.Module):
        def __init__(self) -> None:
            super().__init__()
            self.parts = nn_mod.ModuleList()
            for start in range(0, int(conv.out_channels), chunk_size):
                end = min(start + chunk_size, int(conv.out_channels))
                part = nn_mod.Conv2d(
                    int(conv.in_channels),
                    end - start,
                    conv.kernel_size,
                    conv.stride,
                    conv.padding,
                    conv.dilation,
                    conv.groups,
                    bias=conv.bias is not None,
                    padding_mode=conv.padding_mode,
                )
                with torch_mod.no_grad():
                    part.weight.copy_(conv.weight[start:end])
                    if conv.bias is not None:
                        part.bias.copy_(conv.bias[start:end])
                self.parts.append(part.eval())

        def forward(self, source: Any) -> Any:
            return torch_mod.cat([part(source) for part in self.parts], dim=1)

    return SplitOutputConv2d().eval()


def fuse_resnet_conv_bn_for_furiosa(model: Any, torch_mod: Any, nn_mod: Any) -> int:
    fuse_conv_bn_eval = torch_mod.nn.utils.fusion.fuse_conv_bn_eval
    fused = 0

    def maybe_fuse(parent: Any, conv_name: str, bn_name: str) -> None:
        nonlocal fused
        conv = getattr(parent, conv_name, None)
        bn = getattr(parent, bn_name, None)
        if isinstance(conv, nn_mod.Conv2d) and isinstance(bn, nn_mod.BatchNorm2d):
            setattr(parent, conv_name, fuse_conv_bn_eval(conv.eval(), bn.eval()))
            setattr(parent, bn_name, nn_mod.Identity())
            fused += 1

    model.eval()
    for module in model.modules():
        maybe_fuse(module, "conv1", "bn1")
        maybe_fuse(module, "conv2", "bn2")
        maybe_fuse(module, "conv3", "bn3")
        downsample = getattr(module, "downsample", None)
        if (
            isinstance(downsample, nn_mod.Sequential)
            and len(downsample) >= 2
            and isinstance(downsample[0], nn_mod.Conv2d)
            and isinstance(downsample[1], nn_mod.BatchNorm2d)
        ):
            downsample[0] = fuse_conv_bn_eval(downsample[0].eval(), downsample[1].eval())
            downsample[1] = nn_mod.Identity()
            fused += 1

    return fused


def split_large_resnet_3x3_convs_for_furiosa(
    model: Any,
    torch_mod: Any,
    nn_mod: Any,
    *,
    chunk_size: int = 64,
) -> int:
    changed = 0
    for module in model.modules():
        conv = getattr(module, "conv2", None)
        if not isinstance(conv, nn_mod.Conv2d):
            continue
        kernel = conv.kernel_size if isinstance(conv.kernel_size, tuple) else (conv.kernel_size, conv.kernel_size)
        if (
            kernel == (3, 3)
            and int(conv.groups) == 1
            and int(conv.out_channels) > chunk_size
            and int(conv.out_channels) % chunk_size == 0
        ):
            module.conv2 = make_split_output_conv2d(torch_mod, nn_mod, conv, chunk_size=chunk_size)
            changed += 1
    return changed


def fuse_conv_bn_general(model: Any, torch_mod: Any) -> Any:
    """Fold every Conv->BatchNorm pair via FX, for non-ResNet CV models.

    The ResNet path fuses by attribute name (conv1/bn1, downsample). Mobile-style
    nets (MobileNetV3, ShuffleNetV2, MNASNet, EfficientNet) keep their conv+bn in
    Sequential blocks, so name matching misses them and the leftover BatchNorm
    exports as the mutable aten._native_batch_norm_legit, which the Furiosa
    decomposition pass rejects. FX-level fusion removes the BN entirely and is
    the same transform bench.py uses. Falls back to the original model if the
    graph is not FX-traceable, leaving behavior unchanged.
    """
    try:
        from torch.fx.experimental.optimization import fuse
        return fuse(model.eval(), inplace=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[furiosa-cv] general conv-bn fusion skipped: {type(exc).__name__}: {exc}")
        return model


def swap_attention_for_furiosa(model: Any, nn_mod: Any) -> int:
    """nn.MultiheadAttention -> explicit matmul attention, same as the bench.py run path.

    Furiosa's decompose cannot handle MHA's SDPA output layout (ViT fails with
    "Cannot view a tensor with shape [197, 1, 12, 64] ..."); see bench._explicit_attention.
    """
    import importlib.util

    before = sum(isinstance(m, nn_mod.MultiheadAttention) for m in model.modules())
    if before:
        spec = importlib.util.spec_from_file_location("furiosa_bench", THIS_DIR / "bench.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        bench._explicit_attention(model)
    return before - sum(isinstance(m, nn_mod.MultiheadAttention) for m in model.modules())


def patch_cv_model_for_furiosa(model: Any, model_name: str, torch_mod: Any, nn_mod: Any) -> dict[str, int]:
    counts = {"conv_bn_fusions": 0, "split_output_conv2d_modules": 0, "conv_max_pool2d_modules": 0,
              "explicit_attention_modules": swap_attention_for_furiosa(model, nn_mod)}
    if model_name.startswith("resnet"):
        counts["conv_bn_fusions"] = fuse_resnet_conv_bn_for_furiosa(model, torch_mod, nn_mod)
        counts["split_output_conv2d_modules"] = split_large_resnet_3x3_convs_for_furiosa(model, torch_mod, nn_mod)
    if model_name.startswith("resnet") and hasattr(model, "maxpool"):
        maxpool = model.maxpool
        if isinstance(maxpool, nn_mod.MaxPool2d):
            kernel = maxpool.kernel_size if isinstance(maxpool.kernel_size, tuple) else (maxpool.kernel_size, maxpool.kernel_size)
            stride = maxpool.stride if isinstance(maxpool.stride, tuple) else (maxpool.stride, maxpool.stride)
            padding = maxpool.padding if isinstance(maxpool.padding, tuple) else (maxpool.padding, maxpool.padding)
            dilation = maxpool.dilation if isinstance(maxpool.dilation, tuple) else (maxpool.dilation, maxpool.dilation)
            if kernel == (3, 3) and stride == (2, 2) and padding == (1, 1) and dilation == (1, 1) and not maxpool.ceil_mode:
                channels = int(getattr(getattr(model, "conv1", None), "out_channels", 64))
                model.maxpool = make_conv_max_pool2d(torch_mod, nn_mod, channels, stride=2, padding=1)
                counts["conv_max_pool2d_modules"] += 1
    return counts


def _shape_of(node: Any) -> tuple[int, ...] | None:
    value = node.meta.get("val") if hasattr(node, "meta") else None
    shape = getattr(value, "shape", None)
    if shape is None:
        tensor_meta = node.meta.get("tensor_meta") if hasattr(node, "meta") else None
        shape = getattr(tensor_meta, "shape", None)
    if shape is None:
        return None
    return tuple(int(dim) for dim in shape)


def _contiguous_stride(shape: tuple[int, ...]) -> tuple[int, ...]:
    stride = []
    acc = 1
    for dim in reversed(shape):
        stride.append(acc)
        acc *= max(1, int(dim))
    return tuple(reversed(stride))


def _set_tensor_meta(node: Any, ref_node: Any, torch_mod: Any, shape: tuple[int, ...] | None = None) -> None:
    node.meta = dict(getattr(ref_node, "meta", {}))
    if shape is None:
        return
    ref_val = ref_node.meta.get("val") if hasattr(ref_node, "meta") else None
    dtype = getattr(ref_val, "dtype", torch_mod.float32)
    fake_mode = getattr(ref_val, "fake_mode", None)
    fake = torch_mod.empty(shape, dtype=dtype)
    if fake_mode is not None:
        fake = fake_mode.from_tensor(fake)
    node.meta["val"] = fake
    tensor_meta = node.meta.get("tensor_meta")
    if tensor_meta is not None and hasattr(tensor_meta, "_replace"):
        node.meta["tensor_meta"] = tensor_meta._replace(
            shape=torch_mod.Size(shape),
            dtype=dtype,
            stride=_contiguous_stride(shape),
            memory_format=torch_mod.contiguous_format,
        )


def _replace_tuple_output(graph: Any, tuple_node: Any, replacement: Any, output_index: int, torch_mod: Any) -> bool:
    replaced = False
    for user in list(tuple_node.users):
        if user.op != "call_function" or user.target != operator.getitem:
            continue
        if user.args[1] == output_index:
            _set_tensor_meta(replacement, user, torch_mod)
            user.replace_all_uses_with(replacement)
            graph.erase_node(user)
            replaced = True

    for user in list(tuple_node.users):
        if user.op == "call_function" and user.target == operator.getitem and not user.users:
            graph.erase_node(user)

    if replaced and not tuple_node.users:
        graph.erase_node(tuple_node)
    return replaced


def rewrite_var_mean_for_furiosa(exported: Any, torch_mod: Any) -> int:
    graph = exported.graph_module.graph
    changed = 0
    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != torch_mod.ops.aten.var_mean.correction:
            continue
        source, dims = node.args[:2]
        correction = node.kwargs.get("correction", 1)
        keepdim = node.kwargs.get("keepdim", False)
        if correction != 0:
            continue

        var_getitem = None
        mean_getitem = None
        for user in list(node.users):
            if user.op != "call_function" or user.target != operator.getitem:
                continue
            if user.args[1] == 0:
                var_getitem = user
            elif user.args[1] == 1:
                mean_getitem = user
        if var_getitem is None or mean_getitem is None:
            continue

        with graph.inserting_before(node):
            mean = graph.call_function(torch_mod.ops.aten.mean.dim, args=(source, dims, keepdim))
            diff = graph.call_function(torch_mod.ops.aten.sub.Tensor, args=(source, mean))
            square = graph.call_function(torch_mod.ops.aten.mul.Tensor, args=(diff, diff))
            var = graph.call_function(torch_mod.ops.aten.mean.dim, args=(square, dims, keepdim))

        mean.meta = dict(mean_getitem.meta)
        var.meta = dict(var_getitem.meta)
        diff.meta = dict(source.meta)
        square.meta = dict(source.meta)
        var_getitem.replace_all_uses_with(var)
        mean_getitem.replace_all_uses_with(mean)
        graph.erase_node(var_getitem)
        graph.erase_node(mean_getitem)
        graph.erase_node(node)
        changed += 1

    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def rewrite_batch_norm_for_furiosa(exported: Any, torch_mod: Any) -> int:
    graph = exported.graph_module.graph
    changed = 0
    target = torch_mod.ops.aten._native_batch_norm_legit_no_training.default

    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != target:
            continue
        if len(node.args) < 7:
            continue
        source, weight, bias, running_mean, running_var, _momentum, eps = node.args[:7]
        source_shape = _shape_of(source)
        channels_shape = _shape_of(running_mean)
        if source_shape is None or channels_shape is None or len(channels_shape) != 1:
            continue
        channels = channels_shape[0]
        view_shape = (1, channels) + ((1,) * max(0, len(source_shape) - 2))

        with graph.inserting_before(node):
            var_eps = graph.call_function(torch_mod.ops.aten.add.Tensor, args=(running_var, float(eps)))
            inv_std = graph.call_function(torch_mod.ops.aten.rsqrt.default, args=(var_eps,))
            scale = graph.call_function(torch_mod.ops.aten.mul.Tensor, args=(weight, inv_std))
            mean_scale = graph.call_function(torch_mod.ops.aten.mul.Tensor, args=(running_mean, scale))
            offset = graph.call_function(torch_mod.ops.aten.sub.Tensor, args=(bias, mean_scale))
            scale_view = graph.call_function(torch_mod.ops.aten.view.default, args=(scale, list(view_shape)))
            offset_view = graph.call_function(torch_mod.ops.aten.view.default, args=(offset, list(view_shape)))
            scaled = graph.call_function(torch_mod.ops.aten.mul.Tensor, args=(source, scale_view))
            output = graph.call_function(torch_mod.ops.aten.add.Tensor, args=(scaled, offset_view))

        for new_node in (var_eps, inv_std, scale, mean_scale, offset):
            _set_tensor_meta(new_node, running_var, torch_mod, channels_shape)
        _set_tensor_meta(scale_view, source, torch_mod, view_shape)
        _set_tensor_meta(offset_view, source, torch_mod, view_shape)
        _set_tensor_meta(scaled, source, torch_mod, source_shape)

        if _replace_tuple_output(graph, node, output, 0, torch_mod):
            changed += 1

    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def rewrite_flash_attention_for_furiosa(exported: Any, torch_mod: Any) -> int:
    graph = exported.graph_module.graph
    changed = 0
    target = torch_mod.ops.aten._scaled_dot_product_flash_attention_for_cpu.default

    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != target:
            continue
        if len(node.args) < 3:
            continue
        query, key, value = node.args[:3]
        query_shape = _shape_of(query)
        if query_shape is None or len(query_shape) != 4:
            continue
        batch, heads, query_len, head_dim = query_shape
        key_len = _shape_of(key)[2] if _shape_of(key) else query_len
        flat_heads = batch * heads
        scale = 1.0 / math.sqrt(float(head_dim))

        with graph.inserting_before(node):
            q_contiguous = graph.call_function(
                torch_mod.ops.aten.clone.default,
                args=(query,),
                kwargs={"memory_format": torch_mod.contiguous_format},
            )
            q_flat = graph.call_function(torch_mod.ops.aten.view.default, args=(q_contiguous, [flat_heads, query_len, head_dim]))
            k_perm = graph.call_function(torch_mod.ops.aten.permute.default, args=(key, [0, 1, 3, 2]))
            k_contiguous = graph.call_function(
                torch_mod.ops.aten.clone.default,
                args=(k_perm,),
                kwargs={"memory_format": torch_mod.contiguous_format},
            )
            k_flat = graph.call_function(torch_mod.ops.aten.view.default, args=(k_contiguous, [flat_heads, head_dim, key_len]))
            v_contiguous = graph.call_function(
                torch_mod.ops.aten.clone.default,
                args=(value,),
                kwargs={"memory_format": torch_mod.contiguous_format},
            )
            v_flat = graph.call_function(torch_mod.ops.aten.view.default, args=(v_contiguous, [flat_heads, key_len, head_dim]))
            scores = graph.call_function(torch_mod.ops.aten.bmm.default, args=(q_flat, k_flat))
            scaled_scores = graph.call_function(torch_mod.ops.aten.mul.Tensor, args=(scores, scale))
            probs = graph.call_function(torch_mod.ops.aten._softmax.default, args=(scaled_scores, -1, False))
            attn_flat = graph.call_function(torch_mod.ops.aten.bmm.default, args=(probs, v_flat))
            output = graph.call_function(torch_mod.ops.aten.view.default, args=(attn_flat, [batch, heads, query_len, head_dim]))
            token_major = graph.call_function(torch_mod.ops.aten.view.default, args=(attn_flat, [heads, query_len, head_dim]))
            token_major = graph.call_function(torch_mod.ops.aten.permute.default, args=(token_major, [1, 0, 2]))
            token_major = graph.call_function(
                torch_mod.ops.aten.clone.default,
                args=(token_major,),
                kwargs={"memory_format": torch_mod.contiguous_format},
            )
            token_major_flat = graph.call_function(torch_mod.ops.aten.view.default, args=(token_major, [query_len, heads * head_dim]))

        _set_tensor_meta(q_contiguous, query, torch_mod, query_shape)
        _set_tensor_meta(q_flat, query, torch_mod, (flat_heads, query_len, head_dim))
        _set_tensor_meta(k_perm, key, torch_mod, (batch, heads, head_dim, key_len))
        _set_tensor_meta(k_contiguous, k_perm, torch_mod, (batch, heads, head_dim, key_len))
        _set_tensor_meta(k_flat, key, torch_mod, (flat_heads, head_dim, key_len))
        _set_tensor_meta(v_contiguous, value, torch_mod, _shape_of(value))
        _set_tensor_meta(v_flat, value, torch_mod, (flat_heads, key_len, head_dim))
        _set_tensor_meta(scores, query, torch_mod, (flat_heads, query_len, key_len))
        _set_tensor_meta(scaled_scores, scores, torch_mod, (flat_heads, query_len, key_len))
        _set_tensor_meta(probs, scores, torch_mod, (flat_heads, query_len, key_len))
        _set_tensor_meta(attn_flat, query, torch_mod, (flat_heads, query_len, head_dim))
        _set_tensor_meta(token_major_flat, query, torch_mod, (query_len, heads * head_dim))

        replaced = False
        getitem0 = None
        for user in list(node.users):
            if user.op == "call_function" and user.target == operator.getitem and user.args[1] == 0:
                getitem0 = user
                break

        if getitem0 is not None and batch == 1:
            for permute_user in list(getitem0.users):
                if (
                    permute_user.op == "call_function"
                    and permute_user.target == torch_mod.ops.aten.permute.default
                    and list(permute_user.args[1]) == [2, 0, 1, 3]
                ):
                    for view_user in list(permute_user.users):
                        if (
                            view_user.op == "call_function"
                            and view_user.target == torch_mod.ops.aten.view.default
                            and list(view_user.args[1]) == [query_len, heads * head_dim]
                        ):
                            _set_tensor_meta(token_major_flat, view_user, torch_mod)
                            view_user.replace_all_uses_with(token_major_flat)
                            graph.erase_node(view_user)
                            if not permute_user.users:
                                graph.erase_node(permute_user)
                            if not getitem0.users:
                                graph.erase_node(getitem0)
                            replaced = True
                            break
                    if replaced:
                        break

        if not replaced:
            replaced = _replace_tuple_output(graph, node, output, 0, torch_mod)

        for user in list(node.users):
            if user.op == "call_function" and user.target == operator.getitem and not user.users:
                graph.erase_node(user)

        if replaced and not node.users:
            graph.erase_node(node)
        if replaced:
            changed += 1

    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def rewrite_max_pool2d_with_indices_for_furiosa(exported: Any, torch_mod: Any) -> int:
    graph = exported.graph_module.graph
    changed = 0
    target = torch_mod.ops.aten.max_pool2d_with_indices.default

    for node in list(graph.nodes):
        if node.op != "call_function" or node.target != target:
            continue
        if len(node.args) < 2:
            continue

        source = node.args[0]
        kernel = list(node.args[1])
        stride = list(node.args[2]) if len(node.args) > 2 else kernel
        padding = list(node.args[3]) if len(node.args) > 3 else [0, 0]
        dilation = list(node.args[4]) if len(node.args) > 4 else [1, 1]
        ceil_mode = bool(node.args[5]) if len(node.args) > 5 else False
        if len(kernel) != 2 or len(stride) != 2 or len(padding) != 2 or len(dilation) != 2:
            continue
        if dilation != [1, 1] or ceil_mode:
            continue

        output_getitem = None
        for user in list(node.users):
            if user.op == "call_function" and user.target == operator.getitem and user.args[1] == 0:
                output_getitem = user
                break
        if output_getitem is None:
            continue

        output_shape = _shape_of(output_getitem)
        source_shape = _shape_of(source)
        if output_shape is None or len(output_shape) != 4 or source_shape is None or len(source_shape) != 4:
            continue
        n, c, in_h, in_w = source_shape
        _, _, out_h, out_w = output_shape
        kh, kw = int(kernel[0]), int(kernel[1])
        sh, sw = int(stride[0]), int(stride[1])
        ph, pw = int(padding[0]), int(padding[1])
        padded_shape = (n, c, in_h + 2 * ph, in_w + 2 * pw)
        row_shape = (n, c, out_h, padded_shape[3])

        with graph.inserting_before(node):
            current = None
            padded = source
            if ph or pw:
                padded = graph.call_function(torch_mod.ops.aten.constant_pad_nd.default, args=(source, [pw, pw, ph, ph], 0.0))
                _set_tensor_meta(padded, source, torch_mod, padded_shape)
            for dy in range(kh):
                for dx in range(kw):
                    row = graph.call_function(torch_mod.ops.aten.slice.Tensor, args=(padded, 2, dy, dy + out_h * sh, sh))
                    _set_tensor_meta(row, source, torch_mod, row_shape)
                    window = graph.call_function(torch_mod.ops.aten.slice.Tensor, args=(row, 3, dx, dx + out_w * sw, sw))
                    _set_tensor_meta(window, output_getitem, torch_mod, output_shape)
                    if current is None:
                        current = window
                    else:
                        current = graph.call_function(torch_mod.ops.aten.maximum.default, args=(current, window))
                        _set_tensor_meta(current, output_getitem, torch_mod, output_shape)

        if current is None:
            continue
        _set_tensor_meta(current, output_getitem, torch_mod)
        output_getitem.replace_all_uses_with(current)
        graph.erase_node(output_getitem)

        for user in list(node.users):
            if user.op == "call_function" and user.target == operator.getitem and not user.users:
                graph.erase_node(user)
        if not node.users:
            graph.erase_node(node)
        changed += 1

    if changed:
        graph.lint()
        exported.graph_module.recompile()
    return changed


def write_graph_shapes(exported: Any, out_dir: Path) -> Path:
    """Record each graph node's tensor shape (graph_shapes.json, keyed by node name).

    The FX text dump has no shapes, so artifact_flops.py would otherwise have to
    re-derive them op by op -- and any op it cannot propagate (e.g. the slice/maximum
    max-pool rewrite) silently zeroes everything downstream. The exported graph
    already carries the shapes in node.meta, so the artifact keeps them.
    """
    shapes: dict[str, list[int]] = {}
    for node in exported.graph_module.graph.nodes:
        shape = _shape_of(node)
        if shape is not None:
            shapes[node.name] = [int(d) for d in shape]
    path = out_dir / "graph_shapes.json"
    path.write_text(json.dumps(shapes), encoding="utf-8")
    return path


def apply_furiosa_cv_rewrites(exported: Any, torch_mod: Any) -> dict[str, int]:
    return {
        "var_mean_rewrites": rewrite_var_mean_for_furiosa(exported, torch_mod),
        "batch_norm_rewrites": rewrite_batch_norm_for_furiosa(exported, torch_mod),
        "max_pool2d_rewrites": rewrite_max_pool2d_with_indices_for_furiosa(exported, torch_mod),
        "flash_attention_rewrites": rewrite_flash_attention_for_furiosa(exported, torch_mod),
    }


def _flatten_tensors(value: Any, torch_mod: Any) -> list[Any]:
    if isinstance(value, torch_mod.Tensor):
        return [value.detach()]
    if isinstance(value, (list, tuple)):
        tensors: list[Any] = []
        for item in value:
            tensors.extend(_flatten_tensors(item, torch_mod))
        return tensors
    if isinstance(value, dict):
        tensors = []
        for key in sorted(value):
            tensors.extend(_flatten_tensors(value[key], torch_mod))
        return tensors
    return []


def clone_tensor_outputs(value: Any, torch_mod: Any) -> Any:
    if isinstance(value, torch_mod.Tensor):
        return value.detach().clone()
    if isinstance(value, tuple):
        return tuple(clone_tensor_outputs(item, torch_mod) for item in value)
    if isinstance(value, list):
        return [clone_tensor_outputs(item, torch_mod) for item in value]
    if isinstance(value, dict):
        return {key: clone_tensor_outputs(item, torch_mod) for key, item in value.items()}
    return value


def verify_rewrite_equivalence(
    model: Any,
    rewritten: Any,
    example: Any,
    torch_mod: Any,
    *,
    rtol: float,
    atol: float,
) -> dict[str, Any]:
    with torch_mod.inference_mode():
        expected = model(example)
        actual = rewritten.module()(example)

    expected_tensors = _flatten_tensors(expected, torch_mod)
    actual_tensors = _flatten_tensors(actual, torch_mod)
    if len(expected_tensors) != len(actual_tensors):
        raise RuntimeError(
            f"rewrite verification failed: output tensor count differs "
            f"({len(expected_tensors)} != {len(actual_tensors)})"
        )

    max_abs = 0.0
    max_rel = 0.0
    allclose = True
    for expected_tensor, actual_tensor in zip(expected_tensors, actual_tensors):
        expected_float = expected_tensor.detach().float()
        actual_float = actual_tensor.detach().float()
        diff = (expected_float - actual_float).abs()
        if diff.numel():
            max_abs = max(max_abs, float(diff.max().item()))
            denom = expected_float.abs().clamp_min(atol)
            max_rel = max(max_rel, float((diff / denom).max().item()))
        allclose = allclose and bool(torch_mod.allclose(expected_tensor, actual_tensor, rtol=rtol, atol=atol))

    result = {
        "checked": True,
        "tensor_count": len(expected_tensors),
        "rtol": rtol,
        "atol": atol,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "allclose": allclose,
    }
    if not allclose:
        raise RuntimeError(f"rewrite verification failed: {result}")
    return result


def _cv_paths(output: Path, model_name: str) -> tuple[Path, Path, Path]:
    if output.suffix == ".edf":
        edf_path = output
        out_dir = output.parent
    else:
        out_dir = output
        edf_path = out_dir / f"{safe_name(model_name)}.edf"
    metadata_path = out_dir / "artifact.json"
    return out_dir, edf_path, metadata_path


def verify_tensor_outputs(expected: Any, actual: Any, torch_mod: Any, *, rtol: float, atol: float) -> dict[str, Any]:
    expected_tensors = _flatten_tensors(expected, torch_mod)
    actual_tensors = _flatten_tensors(actual, torch_mod)
    if len(expected_tensors) != len(actual_tensors):
        raise RuntimeError(
            f"verification failed: output tensor count differs "
            f"({len(expected_tensors)} != {len(actual_tensors)})"
        )

    max_abs = 0.0
    max_rel = 0.0
    allclose = True
    for expected_tensor, actual_tensor in zip(expected_tensors, actual_tensors):
        expected_float = expected_tensor.detach().float()
        actual_float = actual_tensor.detach().float()
        diff = (expected_float - actual_float).abs()
        if diff.numel():
            max_abs = max(max_abs, float(diff.max().item()))
            denom = expected_float.abs().clamp_min(atol)
            max_rel = max(max_rel, float((diff / denom).max().item()))
        allclose = allclose and bool(torch_mod.allclose(expected_tensor, actual_tensor, rtol=rtol, atol=atol))

    return {
        "checked": True,
        "tensor_count": len(expected_tensors),
        "rtol": rtol,
        "atol": atol,
        "max_abs_diff": max_abs,
        "max_rel_diff": max_rel,
        "allclose": allclose,
    }


def resnet_split_components(model: Any, nn_mod: Any) -> list[tuple[str, Any]]:
    required = ("conv1", "bn1", "relu", "maxpool", "layer1", "layer2", "layer3", "layer4", "avgpool", "fc")
    missing = [name for name in required if not hasattr(model, name)]
    if missing:
        raise ValueError(f"--split currently supports torchvision ResNet-style models only; missing: {missing}")

    class Stem(nn_mod.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.conv1 = base.conv1
            self.bn1 = base.bn1
            self.relu = base.relu
            self.maxpool = base.maxpool

        def forward(self, source: Any) -> Any:
            source = self.conv1(source)
            source = self.bn1(source)
            source = self.relu(source)
            return self.maxpool(source)

    class Head(nn_mod.Module):
        def __init__(self, base: Any) -> None:
            super().__init__()
            self.avgpool = base.avgpool
            self.fc = base.fc

        def forward(self, source: Any) -> Any:
            import torch

            source = self.avgpool(source)
            source = torch.flatten(source, 1)
            return self.fc(source)

    components: list[tuple[str, Any]] = [("stem", Stem(model).eval())]
    for layer_name in ("layer1", "layer2", "layer3", "layer4"):
        layer = getattr(model, layer_name)
        for idx, block in enumerate(layer):
            components.append((f"{layer_name}_{idx}", block.eval()))
    components.append(("head", Head(model).eval()))
    return components


def compile_cv_component(
    *,
    name: str,
    module: Any,
    example: Any,
    out_dir: Path,
    args: argparse.Namespace,
    torch_mod: Any,
    decompose_fn: Any,
    compile_fn: Any,
) -> tuple[dict[str, Any], Any]:
    component_dir = out_dir / name
    component_dir.mkdir(parents=True, exist_ok=True)
    edf_path = component_dir / f"{name}.edf"

    exported = torch_mod.export.export(module, (example,))
    before_graph = str(exported.graph_module.graph)
    before_path = component_dir / "torch_export_graph_before.txt"
    before_path.write_text(before_graph, encoding="utf-8")

    decomposed = decompose_fn(exported)
    rewrite_counts = apply_furiosa_cv_rewrites(decomposed, torch_mod)
    after_graph = str(decomposed.graph_module.graph)
    after_path = component_dir / "torch_export_graph_after_decompose.txt"
    after_path.write_text(after_graph, encoding="utf-8")
    write_graph_shapes(decomposed, after_path.parent)

    with torch_mod.inference_mode():
        expected = module(example)
        actual = decomposed.module()(example)
    verification = verify_tensor_outputs(
        expected,
        actual,
        torch_mod,
        rtol=args.rewrite_rtol,
        atol=args.rewrite_atol,
    )
    if args.verify_rewrites and not verification["allclose"]:
        raise RuntimeError(f"{name} rewrite verification failed: {verification}")

    compile_skipped = bool(args.skip_compile or args.dry_run)
    if not compile_skipped:
        edf = compile_fn(decomposed)
        edf_path.write_bytes(edf.serialize())

    result = {
        "name": name,
        "status": "skipped" if compile_skipped else "ok",
        "artifact_path": str(edf_path),
        "compile_skipped": compile_skipped,
        "graph_before": str(before_path),
        "graph_after": str(after_path),
        "input_shape": list(example.shape),
        "output_shape": list(expected.shape) if hasattr(expected, "shape") else None,
        "verification": verification,
        **rewrite_counts,
    }
    (component_dir / "artifact.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result, clone_tensor_outputs(expected, torch_mod)


def build_split_cv_artifact(
    args: argparse.Namespace,
    *,
    baseline_model: Any,
    model: Any,
    model_patch_counts: dict[str, int],
    example: Any,
    out_dir: Path,
    metadata_path: Path,
    torch_mod: Any,
    nn_mod: Any,
    decompose_fn: Any,
    compile_fn: Any,
) -> int:
    with torch_mod.inference_mode():
        baseline_output = baseline_model(example)
        patched_output = model(example)
    full_verification = verify_tensor_outputs(
        baseline_output,
        patched_output,
        torch_mod,
        rtol=args.rewrite_rtol,
        atol=args.rewrite_atol,
    )
    if args.verify_rewrites and not full_verification["allclose"]:
        raise RuntimeError(f"split CV model patch verification failed: {full_verification}")

    components = resnet_split_components(model, nn_mod)
    current = example
    results = []
    for name, module in components:
        input_shape = list(current.shape) if hasattr(current, "shape") else None
        print(f"[cv split] {name}: input_shape={input_shape}", flush=True)
        try:
            result, current = compile_cv_component(
                name=name,
                module=module,
                example=current,
                out_dir=out_dir,
                args=args,
                torch_mod=torch_mod,
                decompose_fn=decompose_fn,
                compile_fn=compile_fn,
            )
        except Exception as exc:
            error_details = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
            result = {
                "name": name,
                "status": "failed",
                "error": str(exc).splitlines()[0],
                "error_details": error_details,
                "input_shape": input_shape,
            }
            results.append(result)
            print(f"[cv split] {name}: failed: {result['error']}", flush=True)
            if args.stop_on_error:
                break
            with torch_mod.inference_mode():
                next_current = module(current)
            current = clone_tensor_outputs(next_current, torch_mod)
            continue
        results.append(result)
        print(f"[cv split] {name}: {result['status']}", flush=True)

    metadata = {
        "format": "furiosa-cv-split-edf",
        "model_type": "cv",
        "model": args.model,
        "image_size": int(args.image_size),
        "split": True,
        "component_count": len(results),
        "ok_count": sum(1 for item in results if item["status"] == "ok"),
        "failed_count": sum(1 for item in results if item["status"] == "failed"),
        "compile_skipped": bool(args.skip_compile or args.dry_run),
        "full_model_verification": full_verification,
        **model_patch_counts,
        "components": results,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


def build_cv_artifact(args: argparse.Namespace) -> int:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    out_dir, edf_path, metadata_path = _cv_paths(args.output, args.model)
    if args.dry_run:
        print(
            json.dumps(
                {
                    "type": "cv",
                    "model": args.model,
                    "image_size": args.image_size,
                    "output_dir": str(out_dir),
                    "artifact_path": str(edf_path),
                    "metadata_path": str(metadata_path),
                    "compile_skipped": bool(args.skip_compile or args.dry_run),
                    "dry_run": True,
                    "split": bool(args.split),
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    # A non-split CV build is done when its EDF exists. Split builds record
    # per-component status in artifact.json and are left to their own resume
    # logic, so only guard the simple case here.
    if not args.force and not args.split and edf_path.exists():
        print(f"[furiosa-cv] skip: EDF already at {edf_path}. Use --force to rebuild.")
        return 0

    ensure_stdlib_profile_module()
    import torch
    import torch.nn as nn
    import torchvision.models as models
    import furiosa.torch  # noqa: F401
    from furiosa.torch.compiler import compile as furiosa_compile
    from furiosa.torch.export.passes import decompose

    # Large 3x3 convolutions (ResNet, EfficientNet) do not fit one PE's SRAM and
    # fail to lower ("TransposedLower ... LowLevelTailCrop") at the default
    # fusion of 1. Fusing PEs gives an operator more SRAM; 4 is the value that
    # compiles these without tripping the fusion=8 tactic-solver bug.
    if args.fusion and args.fusion > 1:
        furiosa.torch.set_fusion(args.fusion)

    out_dir.mkdir(parents=True, exist_ok=True)
    edf_path.parent.mkdir(parents=True, exist_ok=True)

    model_fn = getattr(models, args.model)
    baseline_model = model_fn(weights=None).eval()
    model = copy.deepcopy(baseline_model).eval()
    model_patch_counts = patch_cv_model_for_furiosa(model, args.model, torch, nn)
    if not args.model.startswith("resnet"):
        # ResNet folds conv-bn by name above; everything else needs FX-level
        # folding or its BatchNorm survives to the decomposition pass and fails.
        model = fuse_conv_bn_general(model, torch)
    example = torch.randn(1, 3, int(args.image_size), int(args.image_size))

    if args.split:
        return build_split_cv_artifact(
            args,
            baseline_model=baseline_model,
            model=model,
            model_patch_counts=model_patch_counts,
            example=example,
            out_dir=out_dir,
            metadata_path=metadata_path,
            torch_mod=torch,
            nn_mod=nn,
            decompose_fn=decompose,
            compile_fn=furiosa_compile,
        )

    exported = torch.export.export(model, (example,))
    before_graph = str(exported.graph_module.graph)
    before_path = out_dir / "torch_export_graph_before.txt"
    before_path.write_text(before_graph, encoding="utf-8")

    decomposed = decompose(exported)
    rewrite_counts = apply_furiosa_cv_rewrites(decomposed, torch)
    after_graph = str(decomposed.graph_module.graph)
    after_path = out_dir / "torch_export_graph_after_decompose.txt"
    after_path.write_text(after_graph, encoding="utf-8")
    write_graph_shapes(decomposed, after_path.parent)

    verification = {"checked": False}
    if args.verify_rewrites:
        verification = verify_rewrite_equivalence(
            baseline_model,
            decomposed,
            example,
            torch,
            rtol=args.rewrite_rtol,
            atol=args.rewrite_atol,
        )

    rewrite_summary = {
        **model_patch_counts,
        **rewrite_counts,
        "conv2d_before": "aten.conv2d" in before_graph,
        "conv2d_after": "aten.conv2d" in after_graph,
        "convolution_after": "aten.convolution" in after_graph,
        "var_mean_after": "aten.var_mean" in after_graph,
        "batch_norm_after": "aten._native_batch_norm" in after_graph,
        "max_pool2d_with_indices_after": "aten.max_pool2d_with_indices" in after_graph,
        "flash_attention_after": "aten._scaled_dot_product_flash_attention" in after_graph,
        "verification": verification,
    }
    rewrite_summary_path = out_dir / "rewrite_summary.json"
    rewrite_summary_path.write_text(json.dumps(rewrite_summary, ensure_ascii=False, indent=2), encoding="utf-8")

    compile_skipped = bool(args.skip_compile or args.dry_run)
    if not compile_skipped:
        edf = furiosa_compile(decomposed)
        edf_path.write_bytes(edf.serialize())

    metadata = {
        "format": "furiosa-cv-edf",
        "model_type": "cv",
        "model": args.model,
        "image_size": int(args.image_size),
        "artifact_path": str(edf_path),
        "compile_skipped": compile_skipped,
        "graph_before": str(before_path),
        "graph_after": str(after_path),
        "rewrite_summary": str(rewrite_summary_path),
        **rewrite_summary,
    }
    metadata_path.write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(metadata, ensure_ascii=False, indent=2))
    return 0


def fxb_build_command(args: argparse.Namespace, source: Path, build: dict) -> list[str]:
    # fxb_compat.py = fxb CLI + EXAONE 소형 모델 우회. --no-enable-sampler: 레지스트리 대체 항목의
    # 장치 샘플러는 대체 항목의 eos 를 쓰므로 샘플링은 호스트에서 한다 (fxb_compat.py 머리말).
    cmd = [sys.executable, str(THIS_DIR / "fxb_compat.py")]
    if build["qkv_tile"] is not None:
        cmd += ["--exaone-chips", str(build["chips"]), "--exaone-qkv-tile", str(build["qkv_tile"])]
    cmd += ["build", "--no-enable-sampler", str(source), str(args.output / FXB_NAME)]
    tp = args.tensor_parallel_size or (8 * build["chips"] if build["chips"] > 1 else None)
    for flag, value in (("-tp", tp), ("-pp", args.pipeline_parallel_size),
                        ("--max-model-len", args.max_model_len), ("-O", args.optim_level),
                        ("--tokenwise-buckets", args.tokenwise_buckets),
                        ("--attention-buckets", args.attention_buckets),
                        ("--exclude-attention-buckets", args.exclude_attention_buckets),
                        ("--concurrency", args.concurrency), ("--compiler-cache-dir", args.compiler_cache_dir)):
        if value is not None:
            cmd += [flag, str(value)]
    if args.dry_run:
        cmd.append("--dry-run")
    return cmd


def npu_build_config(model: str) -> dict:
    """README 모델 이름이면 model_set.NPU_BUILD, 아니면 HF id 그대로 1칩."""
    sys.path.insert(0, str(ROOT / "src" / "profiler"))
    import model_set

    if model in model_set.LLM_MODELS:
        if model in model_set.NPU_UNSUPPORTED:
            raise SystemExit(f"[fxb] {model}: NPU 미지원 - {model_set.NPU_UNSUPPORTED[model]}")
        if model in model_set.NPU_SPLIT:
            raise SystemExit(f"[fxb] {model}: FXB 빌드 불가 ({model_set.NPU_SPLIT[model]}) "
                             "-> src/furiosa/split_llm.py (CPU+NPU prefill) 로 측정, 빌드할 것 없음")
        return model_set.npu_build(model)
    return {"hf_id": model, "chips": 1, "qkv_tile": None}


def build_llm_artifact(args: argparse.Namespace) -> int:
    if args.mode == "download":
        cmd = ["fxb", "download", args.model]
        print("[fxb] " + " ".join(shlex.quote(c) for c in cmd))
        return 0 if args.dry_run else subprocess.call(cmd, cwd=ROOT)

    fxb = args.output / FXB_NAME
    if fxb.exists() and not args.force and not args.dry_run:
        print(f"[fxb] skip: {fxb} already exists. Use --force to rebuild.")
        return 0
    build = npu_build_config(args.model)
    args.output.mkdir(parents=True, exist_ok=True)
    # 가중치는 HF 캐시 symlink, 대체 항목에 맞춘 config / lm_head 만 새로 쓴 로컬 모델 폴더
    from fxb_compat import prepare_source

    source = args.output / FXB_SOURCE_DIR
    changes = prepare_source(build["hf_id"], source)
    for change in changes:
        print(f"[fxb] {build['hf_id']}: {change}")
    cmd = fxb_build_command(args, source, build)
    print("[fxb] " + " ".join(shlex.quote(c) for c in cmd))
    rc = subprocess.call(cmd, cwd=ROOT)
    if rc == 0 and not args.dry_run:
        import importlib.metadata as md
        (args.output / FXB_SOURCE).write_text(json.dumps(
            {"model": args.model, "hf_id": build["hf_id"], "source": FXB_SOURCE_DIR,
             "chips": build["chips"], "changes": changes,
             "furiosa_llm": md.version("furiosa-llm")}, ensure_ascii=False, indent=2) + "\n")
    return rc



def main() -> int:
    args = parse_args()
    invocation_cwd = Path.cwd()
    artifact_type = resolve_artifact_type(args)
    args.output = default_output_for(args, artifact_type)
    if not args.output.is_absolute():
        args.output = (invocation_cwd / args.output).resolve()

    if artifact_type == "cv":
        return build_cv_artifact(args)
    return build_llm_artifact(args)


if __name__ == "__main__":
    sys.exit(main())
