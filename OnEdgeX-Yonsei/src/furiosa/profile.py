#!/usr/bin/env python3
"""Static profiler for Furiosa artifacts and source models.

This profiler does not execute artifacts on RNGD. The LLM artifact path reads the SDK
<=2026.3 legacy format (artifact.json + binary_bundle.zip); SDK 2026.4 FXB bundles are
not analyzed here.
The output intentionally follows src/onnx_c/profiler's summary format.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import zipfile
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any


BYTES_PER_MB = 1024**2
BYTES_PER_GB = 1024**3
ROOT = Path(__file__).resolve().parents[2]
ONNX_C_PROFILER = ROOT / "src" / "onnx_c" / "profiler"


@dataclass(frozen=True)
class ArtifactProfile:
    artifact: str
    model_name: str
    model_type: str
    batch_size: int
    seq_len: int
    phase: str
    dtype: str
    weight_dtype: str
    activation_dtype: str
    kv_cache_dtype: str
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    vocab_size: int
    weight_memory_gb: float
    kv_cache_gb: float
    input_memory_mb: float
    output_memory_mb: float
    activation_buffer_mb: float
    total_memory_gb: float
    flops_gflops: float
    parameter_file_gb: float
    binary_bundle_gb: float
    compiled_program_count: int


def _load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def is_furiosa_artifact(path: str | Path) -> bool:
    artifact = Path(path).expanduser()
    return (
        artifact.is_dir()
        and (artifact / "artifact.json").exists()
        and (artifact / "config.json").exists()
        and (artifact / "binary_bundle.zip").exists()
    )


def is_split_artifact(path: str | Path) -> bool:
    return False


def is_cv_artifact(path: str | Path) -> bool:
    artifact = Path(path).expanduser()
    metadata_path = artifact / "artifact.json" if artifact.is_dir() else artifact.with_name("artifact.json")
    if not metadata_path.exists():
        return artifact.suffix == ".edf"
    try:
        metadata = _load_json(metadata_path)
    except Exception:
        return False
    return metadata.get("format") == "furiosa-cv-edf" or metadata.get("model_type") == "cv"


def load_cv_metadata(path: str | Path) -> dict[str, Any]:
    artifact = Path(path).expanduser()
    metadata_path = artifact / "artifact.json" if artifact.is_dir() else artifact.with_name("artifact.json")
    if metadata_path.exists():
        return _load_json(metadata_path)
    return {
        "format": "furiosa-cv-edf",
        "model_type": "cv",
        "model": artifact.stem,
        "image_size": 224,
        "artifact_path": str(artifact),
    }


def analyze_split_artifact(*_args: Any, **_kwargs: Any) -> Any:
    raise NotImplementedError("Split EDF artifact profiling was folded out of this compact profile entrypoint.")


def _dtype_bytes(dtype: str | None) -> float:
    key = (dtype or "bf16").lower().replace("bfloat16", "bf16").replace("float16", "fp16")
    if key in {"bf16", "fp16", "half"}:
        return 2.0
    if key in {"fp32", "float32", "float"}:
        return 4.0
    if key in {"fp64", "float64", "double"}:
        return 8.0
    if key in {"int8", "uint8", "i8", "u8"}:
        return 1.0
    if key in {"int4", "uint4", "i4", "u4", "w4"}:
        return 0.5
    if key in {"int32", "i32"}:
        return 4.0
    if key in {"int64", "i64"}:
        return 8.0
    return 2.0


def _canonical_dtype(dtype: str | None, default: str = "bf16") -> str:
    if not dtype:
        return default
    key = dtype.lower()
    if key == "bfloat16":
        return "bf16"
    if key == "float16":
        return "fp16"
    if key == "float32":
        return "fp32"
    return key


def _get_quantization_config(artifact_json: dict[str, Any]) -> dict[str, str]:
    metadata = artifact_json.get("model", {}).get("model_metadata", {})
    return metadata.get("llm_config", {}).get("quantization_config", {}) or {}


def _get_hf_config(config: dict[str, Any], artifact_json: dict[str, Any]) -> dict[str, Any]:
    artifact_config = (
        artifact_json.get("model", {})
        .get("model_metadata", {})
        .get("hf_configs", {})
    )
    merged = dict(config)
    merged.update({k: v for k, v in artifact_config.items() if v is not None})
    return merged


def _file_size_sum(paths: list[Path]) -> int:
    total = 0
    for path in paths:
        try:
            total += path.stat().st_size
        except FileNotFoundError:
            continue
    return total


def _parameter_file_bytes(artifact: Path) -> int:
    safetensors = sorted(artifact.rglob("*.safetensors"))
    if safetensors:
        return _file_size_sum(safetensors)

    candidates: list[Path] = []
    for suffix in ("*.bin", "*.pt", "*.pth"):
        candidates.extend(artifact.rglob(suffix))
    candidates = [path for path in candidates if "binary_bundle" not in path.name]
    return _file_size_sum(sorted(candidates))


def _compiled_program_count(artifact: Path) -> int:
    bundle = artifact / "binary_bundle.zip"
    if not bundle.exists():
        return 0
    try:
        with zipfile.ZipFile(bundle) as zf:
            return sum(1 for name in zf.namelist() if name.endswith(".edf"))
    except zipfile.BadZipFile:
        return 0


def _fallback_weight_bytes(config: dict[str, Any], weight_dtype: str) -> float:
    hidden = int(config.get("hidden_size", 0) or 0)
    intermediate = int(config.get("intermediate_size", 0) or 0)
    layers = int(config.get("num_hidden_layers", 0) or 0)
    heads = int(config.get("num_attention_heads", 0) or 0)
    kv_heads = int(config.get("num_key_value_heads", heads) or heads)
    head_dim = int(config.get("head_dim", 0) or (hidden // heads if heads else 0))
    vocab = int(config.get("vocab_size", 0) or 0)
    tied = bool(config.get("tie_word_embeddings", False))

    kv_dim = kv_heads * head_dim
    per_layer_params = (
        hidden * hidden
        + 2 * hidden * kv_dim
        + hidden * hidden
        + 3 * hidden * intermediate
    )
    embedding_params = vocab * hidden
    lm_head_params = 0 if tied else vocab * hidden
    norm_params = layers * hidden * 2 + hidden
    return (layers * per_layer_params + embedding_params + lm_head_params + norm_params) * _dtype_bytes(weight_dtype)


def _estimate_memory(
    *,
    artifact: Path,
    config: dict[str, Any],
    weight_dtype: str,
    activation_dtype: str,
    kv_cache_dtype: str,
    batch_size: int,
    seq_len: int,
    phase: str,
) -> dict[str, float]:
    hidden = int(config.get("hidden_size", 0) or 0)
    layers = int(config.get("num_hidden_layers", 0) or 0)
    heads = int(config.get("num_attention_heads", 0) or 0)
    kv_heads = int(config.get("num_key_value_heads", heads) or heads)
    head_dim = int(config.get("head_dim", 0) or (hidden // heads if heads else 0))
    vocab = int(config.get("vocab_size", 0) or 0)

    parameter_bytes = _parameter_file_bytes(artifact)
    runtime_weight_bytes = _fallback_weight_bytes(config, weight_dtype)
    if weight_dtype in {"int4", "uint4", "i4", "u4", "w4", "int8", "uint8", "i8", "u8"}:
        weight_bytes = runtime_weight_bytes
    else:
        weight_bytes = float(parameter_bytes) if parameter_bytes else runtime_weight_bytes
    binary_bundle_bytes = (artifact / "binary_bundle.zip").stat().st_size if (artifact / "binary_bundle.zip").exists() else 0

    kv_cache_bytes = 2.0 * layers * batch_size * seq_len * kv_heads * head_dim * _dtype_bytes(kv_cache_dtype)
    input_bytes = batch_size * seq_len * 8.0

    token_count = seq_len if phase == "prefill" else 1
    hidden_state_bytes = batch_size * token_count * hidden * _dtype_bytes(activation_dtype)
    logits_bytes = batch_size * token_count * vocab * _dtype_bytes(activation_dtype)

    # This mirrors the activation/output bucket that src/onnx_c already expects.
    output_bytes = hidden_state_bytes + logits_bytes
    activation_buffer_bytes = batch_size * seq_len * hidden * _dtype_bytes(activation_dtype) * 3.0
    total_bytes = weight_bytes + kv_cache_bytes + input_bytes + output_bytes + activation_buffer_bytes

    return {
        "weight_memory_gb": weight_bytes / BYTES_PER_GB,
        "kv_cache_gb": kv_cache_bytes / BYTES_PER_GB,
        "input_memory_mb": input_bytes / BYTES_PER_MB,
        "output_memory_mb": output_bytes / BYTES_PER_MB,
        "activation_buffer_mb": activation_buffer_bytes / BYTES_PER_MB,
        "total_memory_gb": total_bytes / BYTES_PER_GB,
        "parameter_file_gb": parameter_bytes / BYTES_PER_GB,
        "binary_bundle_gb": binary_bundle_bytes / BYTES_PER_GB,
        "compiled_program_count": _compiled_program_count(artifact),
    }


def _estimate_transformer_flops(
    *,
    config: dict[str, Any],
    batch_size: int,
    seq_len: int,
    phase: str,
) -> float:
    hidden = int(config.get("hidden_size", 0) or 0)
    intermediate = int(config.get("intermediate_size", 0) or 0)
    layers = int(config.get("num_hidden_layers", 0) or 0)
    heads = int(config.get("num_attention_heads", 0) or 0)
    kv_heads = int(config.get("num_key_value_heads", heads) or heads)
    head_dim = int(config.get("head_dim", 0) or (hidden // heads if heads else 0))
    vocab = int(config.get("vocab_size", 0) or 0)
    tied = bool(config.get("tie_word_embeddings", False))

    kv_dim = kv_heads * head_dim
    token_count = seq_len if phase == "prefill" else 1
    context_len = seq_len

    qkv_proj = 2.0 * batch_size * token_count * hidden * (hidden + 2 * kv_dim)
    out_proj = 2.0 * batch_size * token_count * hidden * hidden
    mlp = 2.0 * batch_size * token_count * (3 * hidden * intermediate)

    if phase == "prefill":
        attention_scores = 2.0 * batch_size * heads * seq_len * seq_len * head_dim
        attention_values = 2.0 * batch_size * heads * seq_len * seq_len * head_dim
    else:
        attention_scores = 2.0 * batch_size * heads * context_len * head_dim
        attention_values = 2.0 * batch_size * heads * context_len * head_dim

    per_layer = qkv_proj + out_proj + mlp + attention_scores + attention_values
    embedding_or_lm_head = 0.0 if tied and phase == "prefill" else 2.0 * batch_size * token_count * hidden * vocab
    return layers * per_layer + embedding_or_lm_head


def analyze_artifact(artifact: str | Path, batch_size: int = 1, seq_len: int = 1024, phase: str = "prefill") -> ArtifactProfile:
    artifact_path = Path(artifact).expanduser().resolve()
    if not is_furiosa_artifact(artifact_path):
        raise FileNotFoundError(f"Not a Furiosa-LLM artifact directory: {artifact_path}")

    config_json = _load_json(artifact_path / "config.json")
    artifact_json = _load_json(artifact_path / "artifact.json")
    config = _get_hf_config(config_json, artifact_json)
    quant = _get_quantization_config(artifact_json)

    model_metadata = artifact_json.get("model", {}).get("model_metadata", {})
    metadata = artifact_json.get("metadata", {})
    model_name = metadata.get("name") or config.get("_name_or_path") or artifact_path.name
    model_type = model_metadata.get("model_type") or config.get("model_type") or "llm"

    activation_dtype = _canonical_dtype(quant.get("activation"), _canonical_dtype(config.get("dtype"), "bf16"))
    weight_dtype = _canonical_dtype(quant.get("weight"), activation_dtype)
    kv_cache_dtype = _canonical_dtype(quant.get("kv_cache"), activation_dtype)
    dtype = _canonical_dtype(config.get("dtype"), activation_dtype)

    memory = _estimate_memory(
        artifact=artifact_path,
        config=config,
        weight_dtype=weight_dtype,
        activation_dtype=activation_dtype,
        kv_cache_dtype=kv_cache_dtype,
        batch_size=batch_size,
        seq_len=seq_len,
        phase=phase,
    )
    flops = _estimate_transformer_flops(config=config, batch_size=batch_size, seq_len=seq_len, phase=phase)

    hidden = int(config.get("hidden_size", 0) or 0)
    heads = int(config.get("num_attention_heads", 0) or 0)
    return ArtifactProfile(
        artifact=str(artifact_path),
        model_name=str(model_name),
        model_type=str(model_type),
        batch_size=batch_size,
        seq_len=seq_len,
        phase=phase,
        dtype=dtype,
        weight_dtype=weight_dtype,
        activation_dtype=activation_dtype,
        kv_cache_dtype=kv_cache_dtype,
        hidden_size=hidden,
        intermediate_size=int(config.get("intermediate_size", 0) or 0),
        num_hidden_layers=int(config.get("num_hidden_layers", 0) or 0),
        num_attention_heads=heads,
        num_key_value_heads=int(config.get("num_key_value_heads", heads) or heads),
        head_dim=int(config.get("head_dim", 0) or (hidden // heads if heads else 0)),
        vocab_size=int(config.get("vocab_size", 0) or 0),
        flops_gflops=flops / 1e9,
        **memory,
    )


def format_memory_from_mb(memory_mb: float) -> str:
    if memory_mb >= 1000.0:
        return f"{memory_mb / 1024.0:.2f} GB"
    return f"{memory_mb:.2f} MB"


def format_flops_from_gflops(flops_gflops: float) -> str:
    if flops_gflops >= 1000.0:
        tflops = flops_gflops / 1000.0
        if tflops >= 1000.0:
            return f"{tflops / 1000.0:.2f} PFLOPs"
        return f"{tflops:.2f} TFLOPs"
    return f"{flops_gflops:.2f} GFLOPs"


def emit_kv(profile: ArtifactProfile, skip_flops: bool = False) -> None:
    print("STATUS=OK")
    print("MODE=FURIOSA_LLM_ARTIFACT")
    print("MODEL_TYPE=llm")
    print(f"MODEL_NAME={profile.model_name}")
    print(f"COMPILED_PROGRAM_COUNT={profile.compiled_program_count}")
    print(f"WEIGHT_MEMORY_GB={profile.weight_memory_gb}")
    print(f"KV_CACHE_GB={profile.kv_cache_gb}")
    print(f"INPUT_MEMORY_MB={profile.input_memory_mb}")
    print(f"OUTPUT_MEMORY_MB={profile.output_memory_mb}")
    print(f"ACTIVATION_BUFFER_MB={profile.activation_buffer_mb}")
    print(f"ESTIMATED_TOTAL_MEMORY_GB={profile.total_memory_gb}")
    print(f"TOTAL_MEMORY_GB={profile.total_memory_gb}")
    if not skip_flops:
        print(f"FLOPS_GFLOPS={profile.flops_gflops}")


def emit_pretty(profile: ArtifactProfile, details: bool = False, skip_flops: bool = False) -> None:
    memory_text = format_memory_from_mb(profile.total_memory_gb * 1024.0)
    print("edge ai profiler")
    print(
        "Model: "
        f"type=llm, name={profile.artifact}, seq_len={profile.seq_len}, "
        f"batch={profile.batch_size}"
    )
    if skip_flops:
        print(f"Memory: {memory_text}")
    else:
        print(f"Memory: {memory_text}, FLOPs: {format_flops_from_gflops(profile.flops_gflops)}")

    if details:
        print(
            "Details: "
            f"model={profile.model_name}, artifact_model_type={profile.model_type}, "
            f"phase={profile.phase}, dtype={profile.dtype}, "
            f"W={profile.weight_dtype}, A={profile.activation_dtype}, KV={profile.kv_cache_dtype}"
        )
        print(
            "Memory breakdown: "
            f"weights={profile.weight_memory_gb:.4f} GB, "
            f"kv_cache={profile.kv_cache_gb:.4f} GB, "
            f"input={profile.input_memory_mb:.4f} MB, "
            f"output={profile.output_memory_mb:.4f} MB, "
            f"activation={profile.activation_buffer_mb:.4f} MB"
        )
        print(
            "Artifact storage: "
            f"parameter_files={profile.parameter_file_gb:.4f} GB, "
            f"binary_bundle={profile.binary_bundle_gb:.4f} GB, "
            f"compiled_programs={profile.compiled_program_count}"
        )


def infer_profile_type(args: argparse.Namespace) -> str:
    if args.type != "auto":
        return args.type
    target = args.artifact or args.model
    if target and is_furiosa_artifact(target):
        return "llm"
    if target and is_cv_artifact(target):
        return "cv"
    return args.model_type


def _cv_model_from_args(args: argparse.Namespace) -> tuple[str, int]:
    if args.artifact and is_cv_artifact(args.artifact):
        metadata = load_cv_metadata(args.artifact)
        return str(metadata.get("model") or Path(args.artifact).stem), int(metadata.get("image_size") or args.image_size)
    if args.model:
        return args.model, args.image_size
    if args.artifact:
        return str(args.artifact), args.image_size
    raise SystemExit("Set --model or --artifact for CV profiling.")


def run_c_profiler(args: argparse.Namespace, model_type: str, model_name: str, image_size: int | None = None) -> str:
    if not ONNX_C_PROFILER.exists():
        subprocess.run(["make"], cwd=ONNX_C_PROFILER.parent, check=True)
    cmd = [
        str(ONNX_C_PROFILER),
        "-model_type",
        model_type,
        "-model_name",
        model_name,
        "-batch_size",
        str(args.batch_size),
        "-seq_len",
        str(args.seq_len),
        "--dtype",
        args.dtype,
    ]
    if model_type == "cv" and image_size:
        cmd.extend(["-img_size", str(image_size)])
    if args.skip_flops:
        cmd.append("--skip_flops")
    env = os.environ.copy()
    proc = subprocess.run(
        cmd,
        cwd=ONNX_C_PROFILER.parent,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        env=env,
        check=False,
    )
    if proc.returncode != 0:
        raise RuntimeError(proc.stdout)
    return proc.stdout


def emit_external_profile(args: argparse.Namespace, model_type: str) -> int:
    if model_type == "cv":
        model_name, image_size = _cv_model_from_args(args)
    else:
        model_name = args.model or args.artifact
        image_size = None
    if not model_name:
        raise SystemExit("Set --model or --artifact.")
    stdout = run_c_profiler(args, model_type=model_type, model_name=str(model_name), image_size=image_size)
    if args.format == "json":
        print(json.dumps({"model_type": model_type, "model": str(model_name), "stdout": stdout}, ensure_ascii=False, indent=2))
    else:
        print(stdout, end="" if stdout.endswith("\n") else "\n")
    return 0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Static profile Furiosa artifacts or source models.")
    parser.add_argument("--type", choices=["auto", "llm", "cv", "diffusion"], default="auto")
    parser.add_argument("--model-type", choices=["llm", "cv", "diffusion"], default="llm")
    parser.add_argument("--artifact", help="Artifact directory or file.")
    parser.add_argument("--model", help="Source model name for static profiling.")
    parser.add_argument("--seq-len", "--seq_len", dest="seq_len", type=int, default=1024)
    parser.add_argument("--batch-size", "--batch_size", dest="batch_size", type=int, default=1)
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--phase", choices=["prefill", "decode"], default="prefill")
    parser.add_argument("--dtype", choices=["auto", "fp16", "bf16", "fp32"], default="auto")
    parser.add_argument("--skip-flops", action="store_true")
    parser.add_argument("--details", action="store_true")
    parser.add_argument("--format", choices=["pretty", "kv", "json"], default="pretty")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    profile_type = infer_profile_type(args)
    if profile_type != "llm" or (args.artifact and not is_furiosa_artifact(args.artifact)):
        return emit_external_profile(args, profile_type)
    if not args.artifact:
        raise SystemExit("Set --artifact for Furiosa-LLM artifact profiling.")
    profile = analyze_artifact(
        artifact=args.artifact,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        phase=args.phase,
    )

    if args.format == "kv":
        emit_kv(profile, skip_flops=args.skip_flops)
    elif args.format == "json":
        print(json.dumps(asdict(profile), ensure_ascii=False, indent=2))
    else:
        emit_pretty(profile, details=args.details, skip_flops=args.skip_flops)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
