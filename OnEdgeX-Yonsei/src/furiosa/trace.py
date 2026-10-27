#!/usr/bin/env python3
"""Capture execution traces for Furiosa LLM and CV artifacts on RNGD.

Reads the SDK <=2026.3 legacy artifact layout (artifact.json + EDF / binary_bundle.zip).
SDK 2026.4 LLMs ship as FXB bundles (build_artifact.py --type llm) and are not traced here.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import sys
import time
from pathlib import Path
from typing import Any


THIS_DIR = Path(__file__).resolve().parent
ROOT = THIS_DIR.parents[1]
DEFAULT_OUTPUT_DIR = ROOT / "outputs" / "profile_outputs" / "default"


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
    parser = argparse.ArgumentParser(description="Trace Furiosa artifact execution.")
    parser.add_argument("--type", choices=["auto", "llm", "cv"], default="auto")
    parser.add_argument("--artifact", required=True, help="Artifact directory or Furiosa model id.")
    parser.add_argument("--prompt", default="Profile this short Furiosa-LLM generation.")
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--devices", default=None, help="Optional Furiosa device selector, e.g. npu:0")
    parser.add_argument("--component", help="For split CV artifacts, component name to execute.")
    parser.add_argument("--max-model-len", type=int)
    parser.add_argument(
        "--expected-average-seq-length",
        type=int,
        help=(
            "Set EXPECTED_AVERAGE_SEQ_LENGTH before loading Furiosa-LLM. "
            "This tunes global/sliding-window KV pool partitioning for hybrid-attention "
            "models; it is not a total KV cache memory cap."
        ),
    )
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def _load_artifact_json(path: Path) -> dict[str, Any]:
    metadata_path = path / "artifact.json" if path.is_dir() else path.with_name("artifact.json")
    if not metadata_path.exists():
        return {}
    return json.loads(metadata_path.read_text(encoding="utf-8"))


def llm_attention_buckets(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    model = metadata.get("model", {})
    if not isinstance(model, dict):
        return []
    buckets: list[dict[str, Any]] = []
    for pipeline_metadata in model.get("pipeline_metadata_list", []) or []:
        if isinstance(pipeline_metadata, dict):
            buckets.extend(
                item
                for item in pipeline_metadata.get("attention_buckets", []) or []
                if isinstance(item, dict)
            )
    return buckets


def llm_tokenwise_buckets(metadata: dict[str, Any]) -> list[dict[str, Any]]:
    model = metadata.get("model", {})
    if not isinstance(model, dict):
        return []
    buckets: list[dict[str, Any]] = []
    for pipeline_metadata in model.get("pipeline_metadata_list", []) or []:
        if isinstance(pipeline_metadata, dict):
            buckets.extend(
                item
                for item in pipeline_metadata.get("tokenwise_buckets", []) or []
                if isinstance(item, dict)
            )
    return buckets


def assert_llm_artifact_is_schedulable(artifact: str | Path) -> None:
    metadata = _load_artifact_json(Path(artifact).expanduser())
    buckets = llm_attention_buckets(metadata)
    if not buckets:
        return
    has_extend = any(
        int(bucket.get("kv_cache_size", 0)) > 0
        and int(bucket.get("attention_size", 0)) - int(bucket.get("kv_cache_size", 0)) > 1
        for bucket in buckets
    )
    if not has_extend:
        raise RuntimeError(
            "This LLM artifact has no extend bucket "
            "(requires kv_cache_size > 0 and input_ids_size > 1). "
            "Furiosa's scheduler can hang with this bucket set. Rebuild with the current "
            "build_artifact.py default --bucket-mode small, or pass an explicit append bucket "
            "such as --append-bucket 1,128,64."
        )

    tokenwise_buckets = llm_tokenwise_buckets(metadata)
    if not tokenwise_buckets:
        return
    required_q_lens = {
        int(bucket.get("attention_size", 0)) - int(bucket.get("kv_cache_size", 0))
        for bucket in buckets
    }
    tokenwise_q_lens = {int(bucket.get("input_size", 0)) for bucket in tokenwise_buckets}
    missing_q_lens = sorted(required_q_lens - tokenwise_q_lens)
    if missing_q_lens:
        raise RuntimeError(
            "This LLM artifact has attention buckets whose q_len is not covered by "
            f"tokenwise buckets: missing={missing_q_lens}, tokenwise={sorted(tokenwise_q_lens)}. "
            "Rebuild with the current build_artifact.py default --bucket-mode small, or pass "
            "matching --tokenwise-seq-len values for every attention q_len."
        )


def is_cv_artifact(path: str | Path) -> bool:
    artifact = Path(path).expanduser()
    if artifact.suffix == ".edf":
        return True
    metadata = _load_artifact_json(artifact)
    return metadata.get("format") == "furiosa-cv-edf" or metadata.get("model_type") == "cv"


def resolve_trace_type(args: argparse.Namespace) -> str:
    if args.type != "auto":
        return args.type
    return "cv" if is_cv_artifact(args.artifact) else "llm"


def cv_edf_path(artifact: str | Path, component: str | None = None) -> Path:
    path = Path(artifact).expanduser()
    if path.suffix == ".edf":
        return path
    metadata = _load_artifact_json(path)
    if metadata.get("format") == "furiosa-cv-split-edf":
        components = [
            item
            for item in metadata.get("components", [])
            if item.get("status") == "ok" and item.get("artifact_path")
        ]
        if component:
            components = [item for item in components if item.get("name") == component]
        if not components:
            selected = f" component={component}" if component else ""
            raise FileNotFoundError(f"No compiled split CV EDF found in artifact: {path}{selected}")
        return Path(components[0]["artifact_path"]).expanduser()
    if metadata.get("artifact_path"):
        return Path(metadata["artifact_path"]).expanduser()
    edfs = sorted(path.glob("*.edf"))
    if not edfs:
        raise FileNotFoundError(f"No EDF file found in CV artifact: {path}")
    return edfs[0]


def first_completion(outputs: Any) -> Any:
    request_output = outputs[0] if isinstance(outputs, list) else outputs
    if not getattr(request_output, "outputs", None):
        raise RuntimeError("Furiosa-LLM returned no completion outputs")
    return request_output.outputs[0]


def run_generate(llm: Any, prompt: str, sampling: Any) -> tuple[str, int, float]:
    t0 = time.perf_counter()
    outputs = llm.generate([prompt], sampling)
    elapsed = time.perf_counter() - t0
    completion = first_completion(outputs)
    token_ids = list(getattr(completion, "token_ids", []) or [])
    return getattr(completion, "text", ""), len(token_ids), elapsed


def torch_dtype(torch_mod: Any, dtype: Any) -> Any:
    key = str(dtype).lower()
    if "bfloat16" in key:
        return torch_mod.bfloat16
    if "float16" in key or "half" in key:
        return torch_mod.float16
    if "float32" in key or "float" in key:
        return torch_mod.float32
    if "int64" in key:
        return torch_mod.int64
    if "int32" in key:
        return torch_mod.int32
    return torch_mod.float32


def trace_cv(args: argparse.Namespace) -> int:
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    ensure_stdlib_profile_module()
    import torch
    import furiosa.torch  # noqa: F401
    from furiosa.native_torch import ir
    from furiosa.torch import EdfModule
    from furiosa.torch.profiler import RNGDProfiler, RNGDRecordFunction
    from torch.profiler import ProfilerActivity

    args.output_dir.mkdir(parents=True, exist_ok=True)
    edf_path = cv_edf_path(args.artifact, args.component)
    artifact_path = Path(args.artifact).expanduser()
    metadata = _load_artifact_json(artifact_path)
    component_name = args.component
    if metadata.get("format") == "furiosa-cv-split-edf" and not component_name:
        component_name = edf_path.parent.name
    edf = ir.Edf.deserialize(edf_path.read_bytes())
    module = EdfModule(edf).to(args.devices or "npu:0")
    inputs = []
    for shape in edf.input_shapes:
        size = tuple(int(v) for v in shape.size)
        dtype = torch_dtype(torch, shape.dtype)
        if dtype.is_floating_point:
            tensor = torch.randn(size, dtype=dtype).to(args.devices or "npu:0")
        else:
            tensor = torch.zeros(size, dtype=dtype).to(args.devices or "npu:0")
        inputs.append(tensor)

    for _ in range(max(0, args.warmup)):
        module(inputs)

    runs = []
    trace_path = args.output_dir / "trace.json"
    key_averages_path = args.output_dir / "key_averages.txt"
    with RNGDProfiler(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
        profile_memory=True,
        with_stack=False,
        acc_events=True,
    ) as prof:
        for idx in range(max(1, args.repeat)):
            with RNGDRecordFunction("on_edgex.furiosa.cv.forward", keyword_values={"iteration": idx}):
                t0 = time.perf_counter()
                outputs = module(inputs)
                elapsed = time.perf_counter() - t0
            runs.append({"iteration": idx, "run_sec": elapsed, "output_count": len(outputs)})

    prof.export_chrome_trace(str(trace_path))
    key_averages_path.write_text(prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=80), encoding="utf-8")
    summary = {
        "artifact": str(artifact_path),
        "edf": str(edf_path),
        "component": component_name,
        "type": "cv",
        "device": args.devices or "npu:0",
        "warmup": args.warmup,
        "repeat": args.repeat,
        "avg_run_sec": sum(run["run_sec"] for run in runs) / len(runs),
        "process_peak_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2),
        "trace_path": str(trace_path),
        "key_averages_path": str(key_averages_path),
        "runs": runs,
    }
    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[furiosa-trace] summary={summary_path}")
    print(f"[furiosa-trace] trace={trace_path}")
    print(f"[furiosa-trace] key_averages={key_averages_path}")
    return 0


def trace_llm(args: argparse.Namespace) -> int:
    ensure_stdlib_profile_module()
    assert_llm_artifact_is_schedulable(args.artifact)
    from furiosa_llm import LLM, SamplingParams
    from furiosa.torch.profiler import RNGDProfiler, RNGDRecordFunction
    from torch.profiler import ProfilerActivity

    args.output_dir.mkdir(parents=True, exist_ok=True)

    llm_kwargs: dict[str, Any] = {}
    if args.devices:
        llm_kwargs["devices"] = args.devices
    if args.max_model_len:
        print(
            "[furiosa-trace] warning: --max-model-len does not reduce NPU memory "
            "for saved Furiosa-LLM artifacts in the current SDK path. The runtime "
            "still reserves remaining NPU DRAM as KV cache."
        )
    if args.expected_average_seq_length:
        if args.expected_average_seq_length <= 0:
            raise ValueError("--expected-average-seq-length must be a positive integer.")
        os.environ["EXPECTED_AVERAGE_SEQ_LENGTH"] = str(args.expected_average_seq_length)
        print(
            "[furiosa-trace] EXPECTED_AVERAGE_SEQ_LENGTH="
            f"{args.expected_average_seq_length} (hybrid-attention KV pool partition hint, "
            "not a total KV cache memory cap)"
        )

    load_start = time.perf_counter()
    llm = LLM(args.artifact, **llm_kwargs)
    load_sec = time.perf_counter() - load_start

    sampling = SamplingParams(
        max_tokens=args.max_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
    )

    for _ in range(max(0, args.warmup)):
        run_generate(llm, args.prompt, sampling)

    runs = []
    trace_path = args.output_dir / "trace.json"
    key_averages_path = args.output_dir / "key_averages.txt"

    with RNGDProfiler(
        activities=[ProfilerActivity.CPU, ProfilerActivity.PrivateUse1],
        profile_memory=True,
        with_stack=False,
        acc_events=True,
    ) as prof:
        for idx in range(max(1, args.repeat)):
            with RNGDRecordFunction(
                "on_edgex.furiosa.llm.generate",
                keyword_values={"iteration": idx, "max_tokens": args.max_tokens},
            ):
                text, token_count, elapsed = run_generate(llm, args.prompt, sampling)
            runs.append(
                {
                    "iteration": idx,
                    "generate_sec": elapsed,
                    "token_count": token_count,
                    "tokens_per_sec": (token_count / elapsed) if elapsed > 0 and token_count else None,
                    "text": text,
                }
            )

    prof.export_chrome_trace(str(trace_path))
    key_averages_path.write_text(
        prof.key_averages().table(sort_by="self_cpu_time_total", row_limit=80),
        encoding="utf-8",
    )

    total_tokens = sum(run["token_count"] for run in runs)
    total_generate_sec = sum(run["generate_sec"] for run in runs)
    summary = {
        "artifact": str(Path(args.artifact).expanduser()),
        "prompt": args.prompt,
        "load_sec": load_sec,
        "warmup": args.warmup,
        "repeat": args.repeat,
        "total_generate_sec": total_generate_sec,
        "total_tokens": total_tokens,
        "avg_tokens_per_sec": (total_tokens / total_generate_sec) if total_generate_sec > 0 and total_tokens else None,
        "trace_path": str(trace_path),
        "key_averages_path": str(key_averages_path),
        "runs": runs,
    }

    summary_path = args.output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"[furiosa-trace] summary={summary_path}")
    print(f"[furiosa-trace] trace={trace_path}")
    print(f"[furiosa-trace] key_averages={key_averages_path}")
    if summary["avg_tokens_per_sec"] is not None:
        print(f"[furiosa-trace] avg_tokens_per_sec={summary['avg_tokens_per_sec']:.2f}")
    return 0


def main() -> int:
    args = parse_args()
    if resolve_trace_type(args) == "cv":
        return trace_cv(args)
    return trace_llm(args)


if __name__ == "__main__":
    raise SystemExit(main())
