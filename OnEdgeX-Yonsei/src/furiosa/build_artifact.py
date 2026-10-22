#!/usr/bin/env python3
"""Build Furiosa RNGD artifacts for LLM and CV models."""

from __future__ import annotations

import argparse
import copy
import contextlib
import json
import math
import operator
import os
import re
import shutil
import shlex
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Any


DEFAULT_MODEL = "furiosa-ai/Qwen2.5-0.5B-Instruct"
THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
DEFAULT_ARTIFACT_ROOT = ROOT / "outputs" / "furiosa_artifacts"
DEFAULT_LLM_OUTPUT = DEFAULT_ARTIFACT_ROOT / "llm" / "qwen2.5-0.5b-instruct"
DEFAULT_SMALL_LLM_BUCKET_LEN = int(os.getenv("FURIOSA_SMALL_LLM_BUCKET_LEN", "128"))
RNGD_PES_PER_NPU = 8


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


def remove_local_furiosa_from_pythonpath(env: dict[str, str]) -> dict[str, str]:
    pythonpath = env.get("PYTHONPATH")
    if not pythonpath:
        return env

    cleaned = []
    for entry in pythonpath.split(os.pathsep):
        if not entry:
            continue
        try:
            if Path(entry).resolve() == THIS_DIR:
                continue
        except OSError:
            pass
        cleaned.append(entry)
    if cleaned:
        env["PYTHONPATH"] = os.pathsep.join(cleaned)
    else:
        env.pop("PYTHONPATH", None)
    return env


def _shim_tactic_kernel_module() -> None:
    """Bridge a rename that breaks furiosa-llm on SDK 2026.3.0.

    furiosa-torch 2026.3.0 renamed TacticKernelModule to TclModule, but
    furiosa-models is still pinned at 2026.2.0 (no 2026.3.0 was ever published)
    and imports the old name, so `from furiosa.torch import TacticKernelModule`
    raises ImportError and the whole LLM path dies at import time.

    Aliasing the new class under the old name is enough: furiosa-models only
    uses it as a base class for its MoE operator.
    """
    try:
        import torch  # noqa: F401  (loads libc10 for furiosa.torch._C)
        import furiosa.torch as furiosa_torch
    except ImportError:
        return

    if not hasattr(furiosa_torch, "TacticKernelModule") and hasattr(furiosa_torch, "TclModule"):
        furiosa_torch.TacticKernelModule = furiosa_torch.TclModule


def _build_worker_setup() -> None:
    """Per-process setup for the build: SDK shim, then pin the furiosa device.

    Tracing opens a stream on the *current* furiosa device (thread-local, default
    furiosa:0). If another process holds that NPU, the open panics across the FFI
    boundary and the Ray worker dies with SIGABRT -- so point it at --npu instead.
    The index comes from FURIOSA_BUILD_NPU (Ray cannot export a partial as the hook).
    At fusion=1 furiosa:N counts PEs, not chips (furiosa:8 = npu1 PE0), hence * 8.
    """
    _shim_tactic_kernel_module()
    import torch

    npu = int(os.environ.get("FURIOSA_BUILD_NPU", "0"))
    torch.furiosa.exchange_device(torch.device("furiosa", npu * RNGD_PES_PER_NPU))


@contextlib.contextmanager
def safe_llm_import_context() -> Any:
    saved_cwd = os.getcwd()
    saved_path = list(sys.path)
    try:
        sys.path = [
            entry
            for entry in sys.path
            if Path(entry or saved_cwd).resolve() != THIS_DIR
        ]
        os.chdir(ROOT)
        ensure_stdlib_profile_module()
        _shim_tactic_kernel_module()
        yield
    finally:
        os.chdir(saved_cwd)
        sys.path = saved_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Furiosa RNGD artifact.")
    parser.add_argument("--type", choices=["auto", "llm", "cv"], default="auto", help="Artifact type to build.")
    parser.add_argument("--model", default=os.getenv("FURIOSA_MODEL_ID", DEFAULT_MODEL))
    parser.add_argument("--model-tpye", dest="model", help=argparse.SUPPRESS)
    parser.add_argument("--revision", default=os.getenv("FURIOSA_MODEL_REVISION"))
    parser.add_argument(
        "--mode",
        choices=["auto", "download-prebuilt", "build"],
        default=os.getenv("FURIOSA_ARTIFACT_MODE", "auto"),
        help="auto downloads Furiosa prebuilt artifacts and builds regular HF models.",
    )
    parser.add_argument("--download", action="store_true", help="Alias for --mode download-prebuilt.")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(os.getenv("FURIOSA_ARTIFACT_DIR")) if os.getenv("FURIOSA_ARTIFACT_DIR") else None,
    )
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
    parser.add_argument("--name", default=os.getenv("FURIOSA_ARTIFACT_NAME"))
    parser.add_argument("-tp", "--tensor-parallel-size", type=int, default=int(os.getenv("FURIOSA_TP", "8")))
    parser.add_argument("-pp", "--pipeline-parallel-size", type=int, default=int(os.getenv("FURIOSA_PP", "1")))
    parser.add_argument("--max-model-len", type=int, default=int(os.getenv("FURIOSA_MAX_MODEL_LEN", "2048")))
    parser.add_argument(
        "--model-dtype",
        choices=["auto", "bfloat16", "float16", "float32"],
        default=os.getenv("FURIOSA_MODEL_DTYPE", "bfloat16"),
        help="LLM model/KV-cache dtype hint. Default bfloat16 keeps Furiosa CausalModelServer tracing consistent.",
    )
    parser.add_argument("--prefill-bucket", action="append", default=[], help="batch,context pair. Example: 1,128")
    parser.add_argument("--decode-bucket", action="append", default=[], help="batch,context pair. Example: 1,2048")
    parser.add_argument("--append-bucket", action="append", default=[], help="batch,attention,input_ids triple. Example: 1,1024,128")
    parser.add_argument("--tokenwise-seq-len", action="append", type=int, default=[])
    parser.add_argument(
        "--skip-q-len",
        action="append",
        type=int,
        default=[],
        help="With the preset buckets: drop every bucket whose tokenwise q_len (batch x input "
             "tokens) is this value -- for a shape the compiler has no tactic for "
             "(EXAONE-4.0-1.2B: 2).",
    )
    parser.add_argument(
        "--bucket-mode",
        choices=["small", "preset"],
        default=os.getenv("FURIOSA_BUCKET_MODE", "small"),
        help="LLM bucket policy. small compiles a minimal bucket set first; preset uses Furiosa's full model preset.",
    )
    parser.add_argument("--num-hidden-layers", type=int, help="LLM smoke-test override for config.num_hidden_layers.")
    parser.add_argument("--num-compile-workers", type=int)
    parser.add_argument("--num-pipeline-builder-workers", type=int)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--no-bundle-binaries", action="store_true")
    parser.add_argument(
        "--force",
        action="store_true",
        help="Rebuild even if a complete artifact already exists at --output. "
             "By default a finished artifact is skipped so re-running a batch is cheap.",
    )
    parser.add_argument("--npu", type=int, default=int(os.getenv("FURIOSA_BUILD_NPU", "0")),
                        help="LLM build: physical NPU the tracing step opens (default 0). It must "
                             "not be held by another process.")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    if args.download:
        args.mode = "download-prebuilt"
    return args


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
    if artifact_type == "cv":
        return DEFAULT_ARTIFACT_ROOT / "cv" / safe_name(args.model)
    if args.model == DEFAULT_MODEL:
        return DEFAULT_LLM_OUTPUT
    return DEFAULT_ARTIFACT_ROOT / "llm" / safe_name(args.model)


def parse_int_tuple(value: str, expected_len: int, flag: str) -> tuple[int, ...]:
    try:
        parsed = tuple(int(item) for item in value.split(","))
    except Exception as exc:
        raise ValueError(f"Invalid {flag} value: {value}") from exc
    if len(parsed) != expected_len or any(item <= 0 for item in parsed):
        raise ValueError(f"Invalid {flag} value: {value}")
    return parsed


def has_explicit_llm_buckets(args: argparse.Namespace) -> bool:
    return bool(args.prefill_bucket or args.decode_bucket or args.append_bucket or args.tokenwise_seq_len)


def small_llm_bucket_len(args: argparse.Namespace) -> int:
    if args.max_model_len:
        return max(1, min(DEFAULT_SMALL_LLM_BUCKET_LEN, int(args.max_model_len)))
    return DEFAULT_SMALL_LLM_BUCKET_LEN


def small_llm_append_input_len(bucket_len: int) -> int:
    if bucket_len <= 2:
        return 1
    return max(2, min(bucket_len - 1, bucket_len // 2))


def apply_llm_bucket_defaults(args: argparse.Namespace) -> None:
    if args.mode == "download-prebuilt" or args.bucket_mode != "small":
        return

    bucket_len = small_llm_bucket_len(args)
    append_input_len = small_llm_append_input_len(bucket_len)
    if not args.prefill_bucket:
        args.prefill_bucket = [f"1,{bucket_len}"]
    if not args.decode_bucket:
        args.decode_bucket = [f"1,{bucket_len}"]
    if not args.append_bucket:
        args.append_bucket = [f"1,{bucket_len},{append_input_len}"]
    if not args.tokenwise_seq_len:
        args.tokenwise_seq_len = sorted({1, append_input_len, bucket_len})


def has_python_api_only_options(args: argparse.Namespace) -> bool:
    return bool(args.append_bucket or args.tokenwise_seq_len or args.skip_q_len
                or (args.model_dtype and args.model_dtype != "auto"))


def preset_without_q_lens(args: argparse.Namespace, skip: set[int]) -> tuple[list, list, list, list]:
    """The preset furiosa-llm would pick for this model, minus every bucket whose
    tokenwise q_len (batch x input tokens) is in `skip`.

    find_preset falls back to the nearest preset of the same model_type, so
    EXAONE-4.0-1.2B gets the EXAONE-4.0-32B buckets, whose q_len 2 (tokenwise 2,
    batch-2 decode) has no einsum_rope_q tactic at head_dim 64. Keeping the rest
    of the preset keeps the artifact comparable with the other models' builds.
    """
    from transformers import AutoConfig
    from furiosa_llm.artifact.presets import filter_preset_by_max_model_len, find_preset

    config = AutoConfig.from_pretrained(args.model, revision=args.revision,
                                        trust_remote_code=args.trust_remote_code)
    preset = find_preset(config.model_type, config.hidden_size, config.intermediate_size,
                         is_generative=True)
    if preset is None:
        raise SystemExit(f"--skip-q-len: no bucket preset for model_type={config.model_type}")
    preset = filter_preset_by_max_model_len(preset, args.max_model_len)
    # q_len per bucket: prefill (batch, seq) -> batch*seq, decode (batch, ctx) -> batch
    # (one new token each), append (batch, attn, input) -> batch*input.
    return (
        [b for b in preset.prefill_buckets if b[0] * b[1] not in skip],
        [b for b in preset.decode_buckets if b[0] not in skip],
        [b for b in preset.append_buckets if b[0] * b[2] not in skip],
        [s for s in preset.tokenwise_seq_lens if s not in skip],
    )


def llm_hf_overrides(args: argparse.Namespace) -> dict[str, Any]:
    overrides: dict[str, Any] = {}
    if args.model_dtype and args.model_dtype != "auto":
        overrides["torch_dtype"] = args.model_dtype
    if args.num_hidden_layers:
        overrides["num_hidden_layers"] = args.num_hidden_layers
    return overrides


def preflight_llm_model(args: argparse.Namespace) -> None:
    if args.mode == "download-prebuilt":
        return
    aliases: dict[str, Any] = {}
    model_type = ""
    try:
        ensure_stdlib_profile_module()
        from transformers import AutoConfig

        config = AutoConfig.from_pretrained(
            args.model,
            trust_remote_code=args.trust_remote_code,
            revision=args.revision,
        )
        config_dict = config.to_dict()
        model_type = str(config_dict.get("model_type", ""))
        aliases = {
            "max_position_embeddings": config_dict.get("n_positions") or config_dict.get("n_ctx"),
            "hidden_size": config_dict.get("n_embd"),
            "intermediate_size": config_dict.get("n_inner") or (
                4 * int(config_dict["n_embd"]) if config_dict.get("n_embd") else None
            ),
        }
    except Exception:
        pass

    looks_like_gpt2 = "gpt2" in safe_name(args.model)
    if model_type != "gpt2" and not looks_like_gpt2:
        return

    if not aliases:
        aliases = {
            "max_position_embeddings": 1024,
            "hidden_size": 768,
            "intermediate_size": 3072,
        }
    alias_text = ", ".join(f"{key}={value}" for key, value in aliases.items() if value is not None)
    raise SystemExit(
        "GPT-2 is not a good target for the current Furiosa-LLM artifact builder path. "
        "Its HuggingFace config uses GPT-2 field names "
        f"({alias_text}) instead of the required generic fields, and this SDK build path "
        "is optimized for Furiosa-supported Llama/Qwen-style causal models. "
        "Use a supported model such as Qwen/Qwen2.5-0.5B-Instruct for --mode build, "
        "or use --download with a Furiosa prebuilt artifact repository."
    )


def is_prebuilt_artifact_dir(path: Path) -> bool:
    return (path / "artifact.json").exists() and (path / "binary_bundle.zip").exists()


def materialize_prebuilt_artifact(args: argparse.Namespace) -> int:
    from huggingface_hub import snapshot_download

    if Path(args.model).expanduser().exists():
        snapshot_path = Path(args.model).expanduser().resolve()
    else:
        snapshot_path = Path(
            snapshot_download(
                repo_id=args.model,
                revision=args.revision,
            )
        )

    if not is_prebuilt_artifact_dir(snapshot_path):
        if args.mode == "download-prebuilt":
            raise RuntimeError(f"{args.model} is not a Furiosa prebuilt artifact: {snapshot_path}")
        return -1

    args.output.mkdir(parents=True, exist_ok=True)
    shutil.copytree(snapshot_path, args.output, dirs_exist_ok=True, symlinks=False)
    print(f"[furiosa-llm] materialized prebuilt artifact: {snapshot_path} -> {args.output}")
    return 0


def build_command(args: argparse.Namespace) -> list[str]:
    furiosa_llm_cli = shutil.which("furiosa-llm")
    if furiosa_llm_cli is None:
        sibling = Path(sys.executable).with_name("furiosa-llm")
        furiosa_llm_cli = str(sibling) if sibling.exists() else "furiosa-llm"

    cmd = [
        furiosa_llm_cli,
        "build",
        args.model,
        str(args.output),
        "--tensor-parallel-size",
        str(args.tensor_parallel_size),
        "--pipeline-parallel-size",
        str(args.pipeline_parallel_size),
        "--max-model-len",
        str(args.max_model_len),
    ]

    if args.name:
        cmd.extend(["--name", args.name])
    for bucket in args.prefill_bucket:
        cmd.extend(["--prefill-buckets", bucket])
    for bucket in args.decode_bucket:
        cmd.extend(["--decode-buckets", bucket])
    if args.num_compile_workers:
        cmd.extend(["--num-compile-workers", str(args.num_compile_workers)])
    if args.num_pipeline_builder_workers:
        cmd.extend(["--num-pipeline-builder-workers", str(args.num_pipeline_builder_workers)])
    if args.cache_dir:
        cmd.extend(["--cache-dir", str(args.cache_dir)])
    if args.trust_remote_code:
        cmd.append("--trust-remote-code")
    if args.no_bundle_binaries:
        cmd.append("--no-bundle-binaries")
    if args.num_hidden_layers:
        cmd.extend(["--additional-model-config", f"num_hidden_layers={args.num_hidden_layers}"])

    return cmd


def build_with_python_api(args: argparse.Namespace) -> int:
    with safe_llm_import_context():
        from furiosa_llm.artifact import (
            ArtifactBuilder,
            ArtifactConfig,
            BucketConfig,
            CompilerConfig,
            ModelConfig,
            ParallelConfig,
        )

        prefill_buckets = [parse_int_tuple(bucket, 2, "--prefill-bucket") for bucket in args.prefill_bucket]
        decode_buckets = [parse_int_tuple(bucket, 2, "--decode-bucket") for bucket in args.decode_bucket]
        append_buckets = [parse_int_tuple(bucket, 3, "--append-bucket") for bucket in args.append_bucket]
        tokenwise_seq_lens = list(args.tokenwise_seq_len)
        if args.skip_q_len:
            if prefill_buckets or decode_buckets or append_buckets or tokenwise_seq_lens:
                raise SystemExit("--skip-q-len filters the preset; do not pass explicit buckets with it")
            prefill_buckets, decode_buckets, append_buckets, tokenwise_seq_lens = \
                preset_without_q_lens(args, set(args.skip_q_len))
            print(f"[furiosa-llm] preset minus q_len {sorted(set(args.skip_q_len))}: "
                  f"prefill={len(prefill_buckets)} decode={len(decode_buckets)} "
                  f"append={len(append_buckets)} tokenwise={tokenwise_seq_lens}")

        builder = ArtifactBuilder(
            args.model,
            name=args.name or "",
            model_config=ModelConfig(
                trust_remote_code=args.trust_remote_code or None,
                revision=args.revision,
                hf_overrides=llm_hf_overrides(args),
                max_model_len=args.max_model_len,
            ),
            parallel_config=ParallelConfig(
                tensor_parallel_size=args.tensor_parallel_size,
                pipeline_parallel_size=args.pipeline_parallel_size,
            ),
            bucket_config=BucketConfig(
                prefill_buckets=tuple(prefill_buckets),
                decode_buckets=tuple(decode_buckets),
                append_buckets=tuple(append_buckets),
                tokenwise_seq_lens=tuple(tokenwise_seq_lens),
            ),
            compiler_config=CompilerConfig(),
            artifact_config=ArtifactConfig(bundle_binaries=not args.no_bundle_binaries),
        )
        build_kwargs = {
            "num_pipeline_builder_workers": args.num_pipeline_builder_workers or 1,
            "num_compile_workers": args.num_compile_workers or 1,
        }
        if args.cache_dir:
            build_kwargs["cache_dir"] = args.cache_dir
        # The pipeline builder runs in Ray actors -- fresh interpreters that re-import
        # furiosa-models and hit the TacticKernelModule ImportError our in-process shim
        # fixed. furiosa-llm only calls ray.init() when Ray is not up yet, so start it
        # here with the shim as a worker setup hook. The hook imports torch before Ray
        # blanks CUDA_VISIBLE_DEVICES for the (num_gpus=0) actor, which leaves torch
        # believing CUDA exists with zero devices (dynamo IndexError in has_triton);
        # the build never uses a GPU, so hide it from process start.
        import ray

        os.environ["FURIOSA_BUILD_NPU"] = str(args.npu)
        _build_worker_setup()
        if not ray.is_initialized():
            ray.init(runtime_env={
                "worker_process_setup_hook": _build_worker_setup,
                "env_vars": {"CUDA_VISIBLE_DEVICES": "", "FURIOSA_BUILD_NPU": str(args.npu)}})
        builder.build(args.output, **build_kwargs)
    return 0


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


def build_llm_artifact(args: argparse.Namespace) -> int:
    if not args.force and is_prebuilt_artifact_dir(args.output):
        print(f"[furiosa-llm] skip: complete artifact already at {args.output} "
              f"(artifact.json + binary_bundle.zip). Use --force to rebuild.")
        return 0

    preflight_llm_model(args)
    apply_llm_bucket_defaults(args)

    if args.dry_run:
        print(f"[furiosa-llm] mode={args.mode}")
        if args.mode in {"auto", "download-prebuilt"}:
            print(f"[furiosa-llm] prebuilt artifact target: {args.model} -> {args.output}")
        if args.mode == "download-prebuilt":
            return 0
        if has_python_api_only_options(args):
            print("[furiosa-llm] fallback build backend: python api")
            print(
                f"[furiosa-llm] dtype={args.model_dtype} prefill={args.prefill_bucket} "
                f"decode={args.decode_bucket} append={args.append_bucket} "
                f"tokenwise={args.tokenwise_seq_len} bucket_mode={args.bucket_mode} "
                f"num_hidden_layers={args.num_hidden_layers}"
            )
        else:
            cmd = build_command(args)
            print("[furiosa-llm] fallback build command:")
            print(" ".join(shlex.quote(part) for part in cmd))
        return 0

    if args.mode in {"auto", "download-prebuilt"}:
        materialized = materialize_prebuilt_artifact(args)
        if materialized == 0:
            return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    if has_python_api_only_options(args):
        print("[furiosa-llm] build backend: python api")
        print(
            f"[furiosa-llm] dtype={args.model_dtype} prefill={args.prefill_bucket} "
            f"decode={args.decode_bucket} append={args.append_bucket} "
            f"tokenwise={args.tokenwise_seq_len} bucket_mode={args.bucket_mode} "
            f"num_hidden_layers={args.num_hidden_layers}"
        )
        return build_with_python_api(args)

    cmd = build_command(args)
    print("[furiosa-llm] build command:")
    print(" ".join(shlex.quote(part) for part in cmd))
    env = remove_local_furiosa_from_pythonpath(os.environ.copy())
    return subprocess.call(cmd, cwd=ROOT, env=env)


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
