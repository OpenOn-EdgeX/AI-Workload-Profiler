#!/usr/bin/env python3
"""Measure real RNGD latency for a torch model, for calibrating static estimates.

Unlike trace.py, which replays a pre-built EDF artifact, this compiles from a
torch model through the current SDK path and times it on device:

    torch.export -> furiosa.torch.CompileModule.from_exported -> .to(device) -> run (SDK 2026.4)

SDK details:

  * The compiled CompileModule holds the parameters/buffers itself, so it is
    called with the user inputs only. The lifted tensors are still returned by
    compile_for_rngd -- measure.py counts them as the on-device weight payload.
  * Devices are named furiosa:N (N over PEs, 8 per chip), not npu:N.
  * Do not set TORCH_DEVICE_BACKEND_AUTOLOAD=0 here: it also skips registering
    the furiosa device ("Expected one of cpu, cuda, ... device type: furiosa").

Example:
    python src/furiosa/bench.py --model resnet50
    python src/furiosa/bench.py --model resnet50 --image-size 128 --repeat 100 --json
"""

from __future__ import annotations

import argparse
import contextlib
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Any, List, Sequence, Tuple


def _unshadow_stdlib_profile() -> None:
    """
    Keep the sibling profile.py from shadowing the stdlib `profile` module.

    Running this file as a script puts src/furiosa/ at the head of sys.path,
    where profile.py masks the stdlib module that cProfile -- and therefore
    torch._dynamo -- imports. Dropping this directory is safe because nothing
    here imports a sibling module.
    """
    here = Path(__file__).resolve().parent
    sys.path[:] = [
        entry for entry in sys.path
        if entry and Path(entry).resolve() != here
    ]
    sys.modules.pop("profile", None)


_unshadow_stdlib_profile()

DEFAULT_DEVICE = "furiosa:0"


def _lifted_inputs(ep: Any) -> List[Any]:
    """
    Parameters and buffers in the order the compiled Runnable expects them.

    torch.export puts every lifted tensor ahead of the user inputs, so their
    order comes from the graph signature rather than from state_dict iteration.
    """
    from torch.export.graph_signature import InputKind

    state_dict = dict(ep.state_dict)
    constants = dict(getattr(ep, "constants", {}) or {})

    lifted: List[Any] = []
    for spec in ep.graph_signature.input_specs:
        if spec.kind == InputKind.USER_INPUT:
            continue
        target = spec.target
        if target in state_dict:
            lifted.append(state_dict[target])
        elif target in constants:
            lifted.append(constants[target])
        else:
            raise KeyError(f"lifted input {target!r} found in neither state_dict nor constants")
    return lifted


def _fuse_conv_bn(model: Any) -> Any:
    """
    Fold BatchNorm into the preceding Conv.

    Without this, torch.export emits the mutable aten._native_batch_norm_legit
    even in eval mode, and the Furiosa decomposition pass rejects the graph. The
    fold is the standard inference-time transform and is what build_artifact.py
    does on the CV path.
    """
    from torch.fx.experimental.optimization import fuse

    try:
        return fuse(model, inplace=False)
    except Exception as exc:  # noqa: BLE001
        print(f"[bench] conv-bn fusion skipped: {type(exc).__name__}: {exc}")
        return model


def _explicit_attention(model: Any) -> Any:
    """
    Swap nn.MultiheadAttention for the same self-attention written as matmuls.

    On CPU, scaled_dot_product_attention returns its (B, H, L, D) output laid out
    as (B, L, H, D), so MHA's permute(2, 0, 1, 3).contiguous() is a no-op and
    torch.export drops the copy. The Furiosa decomposition of SDPA produces a
    standard-layout output, and the uncopied view then fails (ViT: "Cannot view
    a tensor with shape [197, 1, 12, 64] ... as (197, 768)"). Plain matmuls keep
    the copy in the graph. Same weights and math (self-attention, no mask, eval).
    """
    import torch
    import torch.nn.functional as F

    class ExplicitSelfAttention(torch.nn.Module):
        def __init__(self, mha: Any) -> None:
            super().__init__()
            self.num_heads = mha.num_heads
            self.head_dim = mha.embed_dim // mha.num_heads
            self.in_proj_weight = mha.in_proj_weight
            self.in_proj_bias = mha.in_proj_bias
            self.out_proj = mha.out_proj

        def forward(self, query: Any, key: Any, value: Any, need_weights: bool = False, **_: Any):
            assert key is query and value is query, "self-attention only"
            b, l, e = query.shape
            qkv = F.linear(query, self.in_proj_weight, self.in_proj_bias)
            qkv = qkv.view(b, l, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = torch.softmax(q @ k.transpose(-2, -1) * self.head_dim ** -0.5, dim=-1) @ v
            return self.out_proj(attn.transpose(1, 2).reshape(b, l, e)), None

    for parent in list(model.modules()):
        for child_name, child in list(parent.named_children()):
            if (isinstance(child, torch.nn.MultiheadAttention) and child.batch_first
                    and child._qkv_same_embed_dim and child.bias_k is None
                    and not child.add_zero_attn):
                setattr(parent, child_name, ExplicitSelfAttention(child))
    return model


def prepare_for_rngd(model: Any) -> Any:
    """Inference-time rewrites every RNGD compile needs: explicit attention, conv-bn fold."""
    return _fuse_conv_bn(_explicit_attention(model))


def build_model(name: str, image_size: int, dtype: str = "bf16") -> Tuple[Any, Tuple[Any, ...]]:
    """
    Return an eval-mode, RNGD-prepared torchvision model and one example input.

    Defaults to bfloat16: RNGD computes in bf16, and fp32 convolutions fail to
    lower ("TransposedLower[f32]") in the current SDK.
    """
    import torch
    import torchvision.models as tvm

    if not hasattr(tvm, name):
        raise ValueError(f"unknown torchvision model: {name}")

    torch_dtype = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]

    model = getattr(tvm, name)(weights=None).eval()
    model = prepare_for_rngd(model).to(torch_dtype)
    example = (torch.randn(1, 3, image_size, image_size, dtype=torch_dtype),)
    return model, example


def compile_for_rngd(
    model: Any, example: Sequence[Any], device: str, fusion: int = 1
) -> Tuple[Any, List[Any]]:
    """
    Compile a torch model for RNGD and place it on `device`.

    Returns (module, lifted): call module(*inputs); lifted = the parameters and
    buffers torch.export lifted out of the graph (now carried inside the module),
    returned only so callers can count the device weight payload.

    `fusion` fuses that many PEs into one logical device, which multiplies the
    SRAM available to a single operator. At the SDK default of 1 PE, large 3x3
    convolutions fail to tile ("TransposedLower ... LowLevelTailCrop"); the
    video_runtime stack defaults to 8 for the same reason.
    """
    import torch
    import furiosa.torch as ft

    # Fusion is process-global, sticky, AND write-once in this SDK: set_fusion
    # raises "num_fusion is already set" on a second call. Set it on first use;
    # afterwards only verify -- a mismatch means the caller must use a fresh
    # process (silently reusing the old fusion skews every measurement).
    want = max(1, int(fusion or 1))
    try:
        ft.set_fusion(want)
    except RuntimeError as e:
        if "already set" not in str(e):
            raise
        cur = None
        with contextlib.suppress(Exception):
            cur = ft.get_fusion()
        cur_n = getattr(cur, "num_fusion", cur)
        if cur_n is not None and int(cur_n) != want:
            raise RuntimeError(
                f"fusion already fixed to {cur_n} in this process, wanted {want}; "
                f"run models with different fusion in separate processes"
            ) from e

    with torch.no_grad():
        ep = torch.export.export(model, tuple(example))
        runnable = ft.CompileModule.from_exported(ep)
        runnable.to(device)

    lifted = [t.to(device) for t in _lifted_inputs(ep)]
    return runnable, lifted


def compile_via_torch_compile(
    model: Any,
    example: Sequence[Any],
    device: str,
    fusion: int = 1,
    eager_fallback: bool = True,
    cache_dir: str | None = None,
) -> Tuple[Any, List[Any]]:
    """
    Compile with torch.compile and the Furiosa backend.

    This is the path the video_runtime stack uses. Unlike the monolithic
    export route (compile_for_rngd) it partitions the graph, so a subgraph the compiler cannot
    lower does not fail the whole model -- with eager_fallback it runs on the
    host instead. Whole ResNet50 needs this: even at fusion=8 the single-DFG
    route dies inside the tactic solver ("empty transition cost table").

    Returns (callable, []) so it matches compile_for_rngd's shape; parameters
    stay owned by the module here rather than being passed positionally.
    """
    import torch
    import furiosa.torch as ft
    from furiosa.torch import backend as furiosa_backend

    if fusion and fusion > 1:
        ft.set_fusion(fusion)
    if cache_dir:
        ft.config.set_cache_config(ft.config.CacheConfig(root_dir=cache_dir, summary=False))

    model = model.to(device)
    compiled = torch.compile(
        model,
        backend=furiosa_backend.with_config(eager_fallback=eager_fallback),
        fullgraph=not eager_fallback,
    )
    return compiled, []


def benchmark(
    model_name: str = "resnet50",
    image_size: int = 224,
    dtype: str = "bf16",
    device: str = DEFAULT_DEVICE,
    fusion: int = 1,
    mode: str = "export",
    eager_fallback: bool = True,
    cache_dir: str | None = None,
    warmup: int = 5,
    repeat: int = 50,
    profile_dir: Path | None = None,
) -> dict:
    """Compile, run and time a model on RNGD. Returns a summary dict."""
    import torch

    model, example = build_model(model_name, image_size, dtype)

    t0 = time.perf_counter()
    if mode == "export":
        runnable, lifted = compile_for_rngd(model, example, device, fusion)
    else:
        runnable, lifted = compile_via_torch_compile(
            model, example, device, fusion, eager_fallback, cache_dir
        )
    compile_s = time.perf_counter() - t0

    inputs = [t.to(device) for t in example]
    call_args = tuple(inputs)

    with torch.no_grad():
        for _ in range(max(0, warmup)):
            runnable(*call_args)

        samples: List[float] = []
        for _ in range(max(1, repeat)):
            start = time.perf_counter()
            outputs = runnable(*call_args)
            samples.append(time.perf_counter() - start)

    if profile_dir is not None:
        _write_profile(runnable, call_args, profile_dir)

    shapes = [tuple(o.shape) for o in (outputs if isinstance(outputs, (list, tuple)) else [outputs])]
    ordered = sorted(samples)
    mean_s = statistics.fmean(samples)

    return {
        "model": model_name,
        "image_size": image_size,
        "dtype": dtype,
        "device": device,
        "fusion": fusion,
        "mode": mode,
        "eager_fallback": eager_fallback,
        "compile_s": compile_s,
        "warmup": warmup,
        "repeat": repeat,
        "output_shapes": shapes,
        "mean_ms": mean_s * 1e3,
        "median_ms": statistics.median(samples) * 1e3,
        "p90_ms": ordered[int(len(ordered) * 0.9) - 1] * 1e3,
        "min_ms": ordered[0] * 1e3,
        "max_ms": ordered[-1] * 1e3,
        "stdev_ms": (statistics.stdev(samples) * 1e3) if len(samples) > 1 else 0.0,
        "throughput_ips": (1.0 / mean_s) if mean_s > 0 else 0.0,
    }


def _write_profile(runnable: Any, call_args: Sequence[Any], profile_dir: Path) -> None:
    """Capture one profiled iteration. Best-effort: profiling is not the measurement."""
    import torch
    from furiosa.torch.profiler import Profiler, RecordFunction

    profile_dir.mkdir(parents=True, exist_ok=True)
    try:
        with Profiler() as prof:
            with torch.no_grad():
                with RecordFunction("bench.forward"):
                    runnable(*call_args)
        for attr, filename in (
            ("export_chrome_trace", "trace.json"),
            ("export", "trace.json"),
        ):
            if hasattr(prof, attr):
                getattr(prof, attr)(str(profile_dir / filename))
                break
        if hasattr(prof, "key_averages"):
            table = prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=60)
            (profile_dir / "key_averages.txt").write_text(table, encoding="utf-8")
    except Exception as exc:  # noqa: BLE001
        print(f"[bench] profiling skipped: {type(exc).__name__}: {exc}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Measure real RNGD latency for a torch model")
    parser.add_argument("--model", default="resnet50", help="torchvision model name")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", default=DEFAULT_DEVICE, help="e.g. furiosa:0")
    parser.add_argument("--mode", default="export", choices=["export", "compile"],
                        help="export (default): single monolithic DFG -- the only mode that "
                             "currently produces real NPU numbers. compile: torch.compile + "
                             "furiosa backend; note its eager fallback is ~5000x slower silently")
    parser.add_argument("--no-eager-fallback", dest="eager_fallback", action="store_false",
                        help="Strict mode: fail instead of running unlowerable subgraphs on host")
    parser.add_argument("--cache-dir", default=None, help="Furiosa compiler cache root")
    parser.add_argument("--fusion", type=int, default=1,
                        help="PEs fused into one logical device. 1 (default) is what compiles "
                             "today; 8 gives an operator 8x the SRAM and fixes large-3x3-conv "
                             "tiling, but trips a tactic-solver bug on whole models")
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--profile-dir", type=Path, default=None,
                        help="Also capture a profiler trace into this directory")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    summary = benchmark(
        model_name=args.model,
        image_size=args.image_size,
        dtype=args.dtype,
        device=args.device,
        fusion=args.fusion,
        mode=args.mode,
        eager_fallback=args.eager_fallback,
        cache_dir=args.cache_dir,
        warmup=args.warmup,
        repeat=args.repeat,
        profile_dir=args.profile_dir,
    )

    if args.json:
        print(json.dumps(summary, indent=2))
    else:
        print(f"{summary['model']} @ {summary['image_size']}x{summary['image_size']} "
              f"[{summary['dtype']}] on {summary['device']} fusion={summary['fusion']} mode={summary['mode']}")
        print(f"  compile:    {summary['compile_s']:.1f} s")
        print(f"  output:     {summary['output_shapes']}")
        print(f"  mean:       {summary['mean_ms']:.3f} ms")
        print(f"  median:     {summary['median_ms']:.3f} ms")
        print(f"  p90:        {summary['p90_ms']:.3f} ms")
        print(f"  min/max:    {summary['min_ms']:.3f} / {summary['max_ms']:.3f} ms")
        print(f"  stdev:      {summary['stdev_ms']:.3f} ms")
        print(f"  throughput: {summary['throughput_ips']:.1f} inf/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
