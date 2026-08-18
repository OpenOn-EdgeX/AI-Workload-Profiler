#!/usr/bin/env python3
"""Compile models for RNGD ahead of time, so measurement runs are fast.

Compilation is the slow part -- efficientnet_b7 at 600x600 takes 20+ minutes,
while the timing loop afterwards takes seconds. The Furiosa compiler cache
persists across processes, so compiling once here makes every later
compare_rngd.py / bench.py run on the same model start in a couple of seconds.

It also tells you which models are even compilable on this SDK build before you
spend an hour finding out one at a time. Results are written to
outputs/rngd_precompile.json.

Usage:
    python precompile_rngd.py --model all
    python precompile_rngd.py --model mobilenet_v2,resnet18
    python precompile_rngd.py --model all --fusion 8
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import threading
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = ROOT / "src" / "furiosa" / "bench.py"
DEFAULT_MANIFEST = ROOT / "outputs" / "rngd_precompile.json"


def _fmt_dur(seconds: float) -> str:
    seconds = max(0, int(seconds))
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{(seconds % 3600) // 60:02d}m"


class LiveTimer:
    """
    Show elapsed time on one rewriting line while a compile runs.

    The compiler is a single opaque native call with no progress callback, so a
    running clock is the only honest signal available -- there is no percentage
    to report. Falls back to a static line when stdout is not a terminal, so
    piping to a log file does not fill it with carriage returns.
    """

    def __init__(self, label: str, suffix: str = "") -> None:
        self.label = label
        self.suffix = suffix
        self.interactive = sys.stdout.isatty()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.started = 0.0

    def __enter__(self) -> "LiveTimer":
        self.started = time.perf_counter()
        if self.interactive:
            self._thread = threading.Thread(target=self._tick, daemon=True)
            self._thread.start()
        else:
            print(f"{self.label} ...{self.suffix}", flush=True)
        return self

    def _tick(self) -> None:
        while not self._stop.wait(0.5):
            elapsed = time.perf_counter() - self.started
            sys.stdout.write(f"\r{self.label} ... {_fmt_dur(elapsed)}{self.suffix}\033[K")
            sys.stdout.flush()

    def __exit__(self, *exc: Any) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            sys.stdout.write("\r\033[K")
            sys.stdout.flush()


def _load_module(name: str, path: Path) -> Any:
    """Import from an explicit path, keeping src/furiosa off sys.path.

    That directory holds a profile.py which shadows the stdlib profile module
    that cProfile -- and so torch._dynamo -- imports.
    """
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"cannot load {name} from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def discover_models() -> list[tuple[str, int]]:
    """Models already exported under onnx_models/cv/, with their export resolution."""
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


# Compiler failures the SDK reports, mapped to what actually went wrong.
# The top-level exception is always a useless "failed to lower/compile the
# graph"; the real message is further down the __cause__ chain.
FAILURE_SIGNATURES: list[tuple[str, str]] = [
    ("LowLevelTailCrop",
     "SRAM tiling limit: an operator's tensor does not fit one PE. Common on "
     "large 3x3 convs. Retry with --fusion 8 to give it the whole chip."),
    ("TransposedLower",
     "weight layout could not be lowered, usually the same SRAM tiling limit as "
     "LowLevelTailCrop. Retry with --fusion 8."),
    ("empty transition cost table",
     "tactic-solver defect in this SDK build. Triggered by --fusion > 1 even on "
     "models that compile fine at --fusion 1."),
    ("mutable op violation",
     "graph still contains a mutable op (usually BatchNorm). Conv-BN folding "
     "should have removed it; the model may have a BN the fx fuser missed."),
    ("eager fallback is not allowed",
     "strict mode rejected a subgraph the compiler cannot lower."),
]


def _root_cause(exc: BaseException) -> tuple[str, str | None]:
    """
    Dig the real compiler message out of an exception chain.

    Returns (message, diagnosis). The SDK raises UnsupportedOpError("failed to
    lower the graph") at the top and puts the useful text -- which operator,
    which tensor, which pass -- in the chained RuntimeError underneath.
    """
    messages: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        text = str(current).strip()
        if text:
            messages.append(text)
        current = current.__cause__ or current.__context__

    joined = "\n".join(messages)
    diagnosis = None
    for signature, explanation in FAILURE_SIGNATURES:
        if signature in joined:
            diagnosis = explanation
            break

    # Prefer the deepest message that names something concrete over the generic
    # wrapper at the top of the chain.
    detail = next(
        (m for m in reversed(messages)
         if m and not m.startswith("failed to ") and "the graph" not in m),
        messages[0] if messages else "",
    )
    return detail.splitlines()[0][:300], diagnosis


def compile_one(bench: Any, model_name: str, image_size: int, args: Any) -> dict:
    """Compile a single model. Returns a record; never raises."""
    record: dict[str, Any] = {
        "model": model_name,
        "image_size": image_size,
        "dtype": args.dtype,
        "fusion": args.fusion,
        "device": args.device,
    }
    start = time.perf_counter()
    try:
        model, example = bench.build_model(model_name, image_size, args.dtype)
        bench.compile_for_rngd(model, example, args.device, args.fusion)
        record["ok"] = True
        record["error"] = None
    except Exception as exc:  # noqa: BLE001
        detail, diagnosis = _root_cause(exc)
        record["ok"] = False
        record["error"] = f"{type(exc).__name__}: {exc}".splitlines()[0][:200]
        record["cause"] = detail
        record["diagnosis"] = diagnosis
    record["compile_s"] = time.perf_counter() - start
    return record


def main() -> int:
    parser = argparse.ArgumentParser(description="Pre-compile models for RNGD")
    parser.add_argument("--model", default="all",
                        help="torchvision model name, comma-separated list, or 'all'")
    parser.add_argument("--image-size", type=int, default=224,
                        help="used only for models not already exported")
    parser.add_argument("--dtype", default="bf16", choices=["bf16", "fp16", "fp32"])
    parser.add_argument("--device", default="furiosa:0")
    parser.add_argument("--fusion", type=int, default=1,
                        help="PEs fused into one logical device (see RNGD_README)")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()

    bench = _load_module("furiosa_bench", BENCH_PATH)

    exported = dict(discover_models())
    if args.model == "all":
        targets = sorted(exported.items(), key=lambda kv: kv[1])  # cheapest first
        if not targets:
            print("No models under onnx_models/cv/. Export some first.", file=sys.stderr)
            return 1
    else:
        names = [n.strip() for n in args.model.split(",") if n.strip()]
        targets = [(n, exported.get(n, args.image_size)) for n in names]

    records = []
    sweep_started = time.perf_counter()
    for index, (model_name, image_size) in enumerate(targets, 1):
        label = (f"[{index}/{len(targets)}] {model_name} @ {image_size}x{image_size}")

        # ETA is extrapolated from models already compiled in this sweep, so it
        # only appears once there is something to extrapolate from. Compile time
        # varies enormously by model, so treat it as an order of magnitude.
        suffix = ""
        if not args.json and index > 1:
            done = time.perf_counter() - sweep_started
            per_model = done / (index - 1)
            remaining = per_model * (len(targets) - index + 1)
            suffix = f"   (elapsed {_fmt_dur(done)}, ~{_fmt_dur(remaining)} left)"

        if args.json:
            record = compile_one(bench, model_name, image_size, args)
        else:
            with LiveTimer(label, suffix):
                record = compile_one(bench, model_name, image_size, args)

        records.append(record)
        if not args.json:
            status = "ok" if record["ok"] else "FAILED"
            print(f"{label} ... {status} ({_fmt_dur(record['compile_s'])})", flush=True)
            if not record["ok"]:
                print(f"      cause: {record['cause']}", flush=True)
                if record.get("diagnosis"):
                    print(f"      -> {record['diagnosis']}", flush=True)

    args.manifest.parent.mkdir(parents=True, exist_ok=True)
    args.manifest.write_text(json.dumps(records, indent=2), encoding="utf-8")

    if args.json:
        print(json.dumps(records, indent=2))
        return 0

    ok = [r for r in records if r["ok"]]
    print()
    header = f"  {'model':<22} {'size':>5} {'compile':>9}  status"
    print(header)
    print("  " + "-" * (len(header) + 8))
    for r in records:
        print(f"  {r['model']:<22} {r['image_size']:>5} {r['compile_s']:>8.1f}s  "
              f"{'ok' if r['ok'] else 'FAILED'}")

    failed = [r for r in records if not r["ok"]]
    if failed:
        print()
        print("Why they failed:")
        for r in failed:
            print(f"  {r['model']}")
            print(f"    {r['cause']}")
            if r.get("diagnosis"):
                print(f"    -> {r['diagnosis']}")

    print()
    print(f"{len(ok)}/{len(records)} compiled in {_fmt_dur(time.perf_counter() - sweep_started)}. "
          f"Manifest: {args.manifest}")
    if ok:
        names = ",".join(r["model"] for r in ok)
        print("Cache is warm for these; measure them with:")
        print(f"  python compare_rngd.py --model {names}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
