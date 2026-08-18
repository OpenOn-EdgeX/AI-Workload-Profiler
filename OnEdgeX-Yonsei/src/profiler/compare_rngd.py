#!/usr/bin/env python3
"""Compare the static ONNX estimate against a real RNGD measurement.

Runs both halves on the same model and prints them side by side:

  * src/onnx/rngd_analyzer.py  -- static roofline from the ONNX graph
  * src/furiosa/bench.py       -- compiled and timed on device

The PE counts are matched automatically: bench.py's --fusion sets how many PEs
the measurement uses, and the analyzer is told the same number. Comparing an
8-PE estimate against a 1-PE measurement is off by ~8x and is the easiest
mistake to make here.

Usage:
    python compare_rngd.py --model mobilenet_v2
    python compare_rngd.py --model mobilenet_v2 --repeat 100 --json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = ROOT / "src" / "onnx"
BENCH_PATH = ROOT / "src" / "furiosa" / "bench.py"


def _load_module(name: str, path: Path) -> Any:
    """Import a module from an explicit path without putting its dir on sys.path.

    src/furiosa/ must stay off sys.path: its profile.py shadows the stdlib
    profile module that cProfile (and so torch._dynamo) imports.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def discover_models() -> list[tuple[str, int]]:
    """
    Find the models already exported under onnx_models/cv/.

    Returns (model_name, image_size) pairs, reading the size out of the
    model_<H>x<W>.onnx filename so each model is analyzed at the resolution it
    was actually exported for -- efficientnet_b7 is 600x600, not 224x224.
    """
    import re

    cv_dir = ROOT / "outputs" / "gpu_artifacts" / "cv"
    found: list[tuple[str, int]] = []
    if not cv_dir.is_dir():
        return found

    for model_dir in sorted(cv_dir.iterdir()):
        if not model_dir.is_dir():
            continue
        for onnx_file in sorted(model_dir.glob("model_*x*.onnx")):
            m = re.match(r"model_(\d+)x(\d+)\.onnx$", onnx_file.name)
            if m:
                found.append((model_dir.name, int(m.group(1))))
                break
    return found


def ensure_onnx(model_name: str, image_size: int) -> Path:
    """Return an ONNX file for the model, exporting one if it isn't cached."""
    out_dir = ROOT / "outputs" / "gpu_artifacts" / "cv" / model_name
    out_path = out_dir / f"model_{image_size}x{image_size}.onnx"
    if out_path.exists():
        return out_path

    import torch
    import torchvision.models as tvm

    if not hasattr(tvm, model_name):
        raise ValueError(f"unknown torchvision model: {model_name}")

    out_dir.mkdir(parents=True, exist_ok=True)
    model = getattr(tvm, model_name)(weights=None).eval()
    example = torch.randn(1, 3, image_size, image_size)
    # The dynamo exporter needs onnxscript, which is not required elsewhere here.
    torch.onnx.export(model, example, str(out_path), opset_version=17, dynamo=False)
    return out_path


def run_one(args: Any, model_name: str, image_size: int, modules: dict) -> dict:
    """Analyze and measure one model. Never raises on a compile failure."""
    onnx_path = ensure_onnx(model_name, image_size)
    rngd_analyzer = modules["analyzer"]
    bench = modules["bench"]

    report = rngd_analyzer.analyze_for_rngd(
        model_path=str(onnx_path),
        model_type="cv",
        img_height=image_size,
        img_width=image_size,
        dtype=args.dtype,
        pe_count=args.fusion,
    )

    measured = None
    measure_error = None
    try:
        measured = bench.benchmark(
            model_name=model_name,
            image_size=image_size,
            dtype=args.dtype,
            device=args.device,
            fusion=args.fusion,
            warmup=args.warmup,
            repeat=args.repeat,
        )
    except Exception as exc:  # noqa: BLE001
        # Plenty of models do not compile on this SDK build (large 3x3 convs at
        # fusion=1, the tactic solver at fusion=8). The estimate is still worth
        # showing -- it is the only number available for those models.
        measure_error = f"{type(exc).__name__}: {exc}"

    est_ms = report.estimated_time_s * 1e3
    meas_ms = measured["median_ms"] if measured else None
    ratio = (meas_ms / est_ms) if (meas_ms and est_ms > 0) else None

    return _build_result(
        args, model_name, image_size, report, measured, measure_error, est_ms, meas_ms, ratio
    )


def _build_result(args, model_name, image_size, report, measured,
                  measure_error, est_ms, meas_ms, ratio) -> dict:
    return {
        "model": model_name,
        "image_size": image_size,
        "dtype": args.dtype,
        "pe_count": args.fusion,
        "gflops": report.total_flops / 1e9,
        "node_coverage_pct": report.coverage_pct,
        "flops_coverage_pct": report.flops_coverage_pct,
        "bound": report.bound,
        "estimated_ms": est_ms,
        "estimated_ips": report.estimated_throughput,
        "measured_median_ms": meas_ms,
        "measured_mean_ms": measured["mean_ms"] if measured else None,
        "measured_min_ms": measured["min_ms"] if measured else None,
        "measured_ips": measured["throughput_ips"] if measured else None,
        "optimism_ratio": ratio,
        "measure_error": measure_error,
        "host_fallback_ops": {k: v["count"] for k, v in report.unsupported.items()},
        "_report": report,
        "_measured": measured,
    }


def print_detail(args: Any, result: dict) -> None:
    """Full per-model breakdown, as printed for a single-model run."""
    report = result["_report"]
    measured = result["_measured"]
    est_ms = result["estimated_ms"]
    meas_ms = result["measured_median_ms"]
    ratio = result["optimism_ratio"]
    measure_error = result["measure_error"]

    print(f"{result['model']} @ {result['image_size']}x{result['image_size']} "
          f"[{args.dtype}] on {args.device}, {args.fusion} PE")
    print(f"  {report.total_flops / 1e9:.2f} GFLOPs, {report.bound}-bound, "
          f"coverage {report.coverage_pct:.1f}% nodes / {report.flops_coverage_pct:.1f}% FLOPs")
    if report.unsupported:
        fallback = ", ".join(f"{k} x{v['count']}" for k, v in report.unsupported.items())
        print(f"  host fallback: {fallback}")
    print()

    header = f"  {'':<12} {'latency':>12} {'throughput':>14}"
    print(header)
    print("  " + "-" * (len(header) - 2))
    print(f"  {'estimated':<12} {est_ms:>9.3f} ms {report.estimated_throughput:>10.1f} inf/s")
    if measured is None:
        print(f"  {'measured':<12} {'-- did not compile --':>27}")
        print()
        print(f"  {measure_error}")
        print("  Only the estimate is available for this model. See "
              "src/onnx/RNGD_README.md for the known compiler limits.")
        return
    print(f"  {'measured':<12} {meas_ms:>9.3f} ms {measured['throughput_ips']:>10.1f} inf/s")
    print()

    if ratio >= 1.0:
        print(f"  estimate is {ratio:.2f}x optimistic "
              f"(measured median {meas_ms:.3f} ms vs estimated {est_ms:.3f} ms)")
    else:
        print(f"  estimate is {1 / ratio:.2f}x conservative "
              f"(measured median {meas_ms:.3f} ms vs estimated {est_ms:.3f} ms)")
    print(f"  measured spread: min {measured['min_ms']:.3f} / "
          f"mean {measured['mean_ms']:.3f} / max {measured['max_ms']:.3f} ms")


def print_summary(results: list[dict]) -> None:
    """One row per model, for --model all."""
    print()
    print("Summary")
    header = (f"  {'model':<22} {'size':>5} {'GFLOPs':>8} {'cov%':>6} "
              f"{'est ms':>8} {'meas ms':>9} {'ratio':>7}")
    print(header)
    print("  " + "-" * (len(header) - 2))
    for r in results:
        meas = f"{r['measured_median_ms']:.3f}" if r["measured_median_ms"] else "--"
        ratio = f"{r['optimism_ratio']:.2f}x" if r["optimism_ratio"] else "--"
        print(f"  {r['model']:<22} {r['image_size']:>5} {r['gflops']:>8.2f} "
              f"{r['node_coverage_pct']:>6.1f} {r['estimated_ms']:>8.3f} "
              f"{meas:>9} {ratio:>7}")

    failed = [r for r in results if r["measured_median_ms"] is None]
    if failed:
        print()
        print(f"  {len(failed)}/{len(results)} did not compile:")
        for r in failed:
            print(f"    {r['model']}: {r['measure_error']}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare static RNGD estimate vs measurement")
    parser.add_argument("--model", default="mobilenet_v2",
                        help="torchvision model name; a comma-separated list; or 'all' for "
                             "every model exported under onnx_models/cv/. Note that 'all' can "
                             "take hours -- efficientnet_b7 at 600x600 alone compiles for 20+ "
                             "minutes. Prefer an explicit list when iterating.")
    parser.add_argument("--image-size", type=int, default=224,
                        help="ignored for --model all, which uses each model's exported size")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", default="furiosa:0")
    parser.add_argument("--fusion", type=int, default=1,
                        help="PEs used by the measurement; the estimate is matched to it")
    parser.add_argument("--warmup", type=int, default=20)
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    sys.path.insert(0, str(ONNX_DIR))  # rngd_analyzer does a flat `import onnx_analyzer`
    modules = {
        "analyzer": _load_module("rngd_analyzer", ONNX_DIR / "rngd_analyzer.py"),
        "bench": _load_module("furiosa_bench", BENCH_PATH),
    }

    if args.model == "all":
        targets = discover_models()
        if not targets:
            print("No models found under onnx_models/cv/. Run a single model first "
                  "so it gets exported, or export ONNX files there.", file=sys.stderr)
            return 1
    else:
        names = [n.strip() for n in args.model.split(",") if n.strip()]
        # A model already exported keeps the resolution it was exported at, so a
        # list like "resnet18,efficientnet_b7" does not silently run b7 at 224.
        exported = dict(discover_models())
        targets = [(n, exported.get(n, args.image_size)) for n in names]

    results = []
    for index, (model_name, image_size) in enumerate(targets):
        if not args.json and len(targets) > 1:
            print(f"[{index + 1}/{len(targets)}] {model_name} @ {image_size}x{image_size}",
                  flush=True)
        result = run_one(args, model_name, image_size, modules)
        results.append(result)
        if not args.json:
            print_detail(args, result)
            print()

    if args.json:
        payload = [{k: v for k, v in r.items() if not k.startswith("_")} for r in results]
        print(json.dumps(payload if len(payload) > 1 else payload[0], indent=2))
    elif len(results) > 1:
        print_summary(results)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
