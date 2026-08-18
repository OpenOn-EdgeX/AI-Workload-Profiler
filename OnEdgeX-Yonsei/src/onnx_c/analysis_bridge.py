#!/usr/bin/env python3
"""
Bridge script:
- Calls Python ONNX analyzers.
- Emits parse-friendly key=value output for the C CLI.
"""

from __future__ import annotations

import argparse
import gc
import importlib.util
import inspect
import os
import sys
from pathlib import Path

import psutil


LLM_MODEL_ALIASES = {
    "gpt2-medium": "gpt2-medium",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B",
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B",
    "llama3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "llama-3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/llama3.2-3b": "meta-llama/Llama-3.2-3B",
    "meta-llama/llama3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/llama-3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "bert-base": "bert-base-uncased",
    "bert-base-uncased": "bert-base-uncased",
}


def emit(key: str, value) -> None:
    print(f"{key}={value}")


def resolve_llm_model_name(model_name: str) -> str:
    return LLM_MODEL_ALIASES.get(model_name.strip().lower(), model_name)


def _is_furiosa_llm_artifact(model_name: str) -> bool:
    path = Path(model_name).expanduser()
    return (
        path.is_dir()
        and (path / "artifact.json").exists()
        and (path / "config.json").exists()
        and (path / "binary_bundle.zip").exists()
    )


def _load_local_module(module_filename: str, module_name: str):
    module_path = Path(__file__).resolve().parents[2] / "src" / "furiosa" / module_filename
    spec = importlib.util.spec_from_file_location(module_name, module_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Failed to load {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_furiosa_profile_module():
    return _load_local_module("profile.py", "onedgex_furiosa_profile")


def _load_split_profile_module():
    return _load_local_module("profile.py", "onedgex_furiosa_profile")


def try_emit_split_artifact_profile(args: argparse.Namespace) -> bool:
    try:
        module = _load_split_profile_module()
    except Exception:
        return False

    if not module.is_split_artifact(args.model_name):
        return False

    try:
        profile = module.analyze_split_artifact(args.model_name, selection="runtime", steps=args.num_inference_steps)
        module.emit_kv(profile, model_type=args.model_type)
        return True
    except Exception as exc:
        emit("STATUS", "ERROR")
        emit("MESSAGE", f"Split artifact analysis failed: {str(exc).replace(chr(10), ' ')}")
        return True


def try_emit_furiosa_artifact_profile(args: argparse.Namespace) -> bool:
    if args.model_type != "llm" or not _is_furiosa_llm_artifact(args.model_name):
        return False

    try:
        module = _load_furiosa_profile_module()
        profile = module.analyze_artifact(
            artifact=args.model_name,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            phase="prefill",
        )
        module.emit_kv(profile, skip_flops=args.skip_flops)
        return True
    except Exception as exc:
        emit("STATUS", "ERROR")
        emit("MESSAGE", f"Furiosa artifact analysis failed: {str(exc).replace(chr(10), ' ')}")
        return True


def _dtype_to_torch(dtype_hint: str, device: str):
    import torch

    key = (dtype_hint or "auto").lower()
    if key == "fp16":
        return torch.float16
    if key == "bf16":
        return torch.bfloat16
    if key == "fp32":
        return torch.float32
    if device.startswith("cuda"):
        return torch.float16
    return torch.float32


def _forward_with_optional_use_cache(model, input_ids):
    supports_use_cache = False
    try:
        supports_use_cache = "use_cache" in inspect.signature(model.forward).parameters
    except (TypeError, ValueError):
        supports_use_cache = False

    if supports_use_cache:
        return model(input_ids, use_cache=True)
    return model(input_ids)


def measure_llm_peak_memory_gb(model_name: str, seq_len: int, batch_size: int, dtype_hint: str):
    import torch
    from transformers import AutoModel, AutoModelForCausalLM

    resolved_model_name = resolve_llm_model_name(model_name)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = _dtype_to_torch(dtype_hint=dtype_hint, device=device)

    try:
        model = AutoModelForCausalLM.from_pretrained(
            resolved_model_name,
            torch_dtype=dtype,
        )
    except Exception:
        model = AutoModel.from_pretrained(
            resolved_model_name,
            torch_dtype=dtype,
        )
    model.eval()
    model.to(device)

    vocab_size = getattr(getattr(model, "config", None), "vocab_size", None)
    if not isinstance(vocab_size, int) or vocab_size <= 0:
        vocab_size = 50257

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device,
        dtype=torch.long,
    )

    process = psutil.Process(os.getpid())
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        with torch.no_grad():
            _forward_with_optional_use_cache(model, input_ids)
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
    else:
        gc.collect()
        baseline_memory_bytes = process.memory_info().rss
        with torch.no_grad():
            _forward_with_optional_use_cache(model, input_ids)
        gc.collect()
        peak_memory_bytes = process.memory_info().rss - baseline_memory_bytes
        if peak_memory_bytes < 0:
            peak_memory_bytes = 0

    del input_ids
    del model
    if device.startswith("cuda"):
        torch.cuda.empty_cache()

    return peak_memory_bytes / (1024 ** 3)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_type", required=True)
    parser.add_argument("--model_name", required=True)
    parser.add_argument("--batch_size", type=int, default=1)
    parser.add_argument("--seq_len", type=int, default=1024)
    parser.add_argument("--img_height", type=int, default=224)
    parser.add_argument("--img_width", type=int, default=224)
    parser.add_argument("--latent_height", type=int, default=128)
    parser.add_argument("--latent_width", type=int, default=128)
    parser.add_argument("--hidden_size", type=int, default=2048)
    parser.add_argument("--num_inference_steps", type=int, default=1)
    parser.add_argument("--dtype", type=str, default="auto", choices=["auto", "fp16", "bf16", "fp32"])
    parser.add_argument("--export_device", type=str, default=None)
    parser.add_argument("--skip_flops", action="store_true")
    parser.add_argument("--sd_components", action="store_true")
    args = parser.parse_args()

    if try_emit_split_artifact_profile(args):
        return 0

    if try_emit_furiosa_artifact_profile(args):
        return 0

    onnx_py_dir = Path(__file__).resolve().parent.parent / "onnx"
    sys.path.insert(0, str(onnx_py_dir))

    try:
        from onnx_analyzer import analyze_onnx_model, analyze_stable_diffusion_components
    except Exception as exc:  # pragma: no cover
        emit("STATUS", "ERROR")
        emit("MESSAGE", f"Failed to import onnx analyzers: {exc}")
        return 1

    try:
        if args.model_type == "diffusion" and args.sd_components:
            sd_res = analyze_stable_diffusion_components(
                model_name=args.model_name,
                batch_size=args.batch_size,
                img_height=args.img_height,
                img_width=args.img_width,
                latent_height=args.latent_height,
                latent_width=args.latent_width,
                seq_len=args.seq_len,
                hidden_size=args.hidden_size,
                num_inference_steps=args.num_inference_steps,
                dtype=args.dtype,
                export_device=args.export_device,
                skip_flops=args.skip_flops,
            )
            total = sd_res["total"]

            emit("STATUS", "OK")
            emit("MODE", "SD_COMPONENTS")
            emit("WEIGHT_MEMORY_MB", total.get("weight_memory_mb", 0.0))
            emit("ACTIVATION_MEMORY_MB", total.get("activation_memory_mb", 0.0))
            emit("TOTAL_MEMORY_MB", total.get("total_memory_mb", 0.0))
            if not args.skip_flops:
                emit("FLOPS_GFLOPS", total.get("flops_gflops", 0.0))
            return 0

        result = analyze_onnx_model(
            model_path=args.model_name,
            model_type=args.model_type,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            img_height=args.img_height,
            img_width=args.img_width,
            latent_height=args.latent_height,
            latent_width=args.latent_width,
            hidden_size=args.hidden_size,
            dtype=args.dtype,
            skip_flops=args.skip_flops,
        )

        emit("STATUS", "OK")
        emit("MODE", "SINGLE")
        emit("MODEL_TYPE", args.model_type)

        if args.model_type == "cv":
            activation_mb = result.get("activation_buffer_mb", None)
            if activation_mb is None:
                activation_mb = max(
                    0.0,
                    float(result.get("total_memory_mb", 0.0))
                    - float(result.get("weight_memory_mb", 0.0))
                    - float(result.get("input_memory_mb", 0.0))
                    - float(result.get("output_memory_mb", 0.0)),
                )
            emit("WEIGHT_MEMORY_MB", result.get("weight_memory_mb", 0.0))
            emit("INPUT_MEMORY_MB", result.get("input_memory_mb", 0.0))
            emit("OUTPUT_MEMORY_MB", result.get("output_memory_mb", 0.0))
            emit("ACTIVATION_BUFFER_MB", activation_mb)
            emit("TOTAL_MEMORY_MB", result.get("total_memory_mb", 0.0))
        elif args.model_type == "diffusion":
            emit("WEIGHT_MEMORY_MB", result.get("weight_memory_mb", 0.0))
            emit("INPUT_MEMORY_MB", result.get("input_memory_mb", 0.0))
            emit("OUTPUT_MEMORY_MB", result.get("output_memory_mb", 0.0))
            emit("ACTIVATION_BUFFER_MB", result.get("activation_buffer_mb", 0.0))
            emit("TOTAL_MEMORY_MB", result.get("total_memory_mb", 0.0))
        elif args.model_type == "rnn":
            emit("WEIGHT_MEMORY_GB", result.get("weight_memory_gb", 0.0))
            emit("STATE_MEMORY_MB", result.get("state_memory_mb", 0.0))
            emit("INPUT_MEMORY_MB", result.get("input_memory_mb", 0.0))
            emit("OUTPUT_MEMORY_MB", result.get("output_memory_mb", 0.0))
            emit("TOTAL_MEMORY_GB", result.get("total_memory_gb", 0.0))
        elif args.model_type == "text-to-audio":
            emit("WEIGHT_MEMORY_GB", result.get("weight_memory_gb", 0.0))
            emit("INPUT_MEMORY_MB", result.get("input_memory_mb", 0.0))
            emit("OUTPUT_MEMORY_MB", result.get("output_memory_mb", 0.0))
            emit("TOTAL_MEMORY_GB", result.get("total_memory_gb", 0.0))
        else:
            runtime_peak_gb = None
            if args.model_type == "llm" and os.environ.get("ONEDGEX_MEASURE_LLM_RUNTIME", "0") == "1":
                try:
                    runtime_peak_gb = measure_llm_peak_memory_gb(
                        model_name=args.model_name,
                        seq_len=args.seq_len,
                        batch_size=args.batch_size,
                        dtype_hint=args.dtype,
                    )
                except Exception as exc:
                    emit("WARNING", f"Runtime peak measurement failed: {str(exc).replace(chr(10), ' ')}")

            emit("WEIGHT_MEMORY_GB", result.get("weight_memory_gb", 0.0))
            emit("KV_CACHE_GB", result.get("kv_cache_gb", 0.0))
            emit("INPUT_MEMORY_MB", result.get("input_memory_mb", 0.0))
            emit("OUTPUT_MEMORY_MB", result.get("output_memory_mb", 0.0))
            emit("ESTIMATED_TOTAL_MEMORY_GB", result.get("total_memory_gb", 0.0))
            if runtime_peak_gb is not None:
                emit("RUNTIME_PEAK_MEMORY_GB", runtime_peak_gb)
                emit("TOTAL_MEMORY_GB", runtime_peak_gb)
            else:
                emit("TOTAL_MEMORY_GB", result.get("total_memory_gb", 0.0))

        if not args.skip_flops:
            emit("FLOPS_GFLOPS", result.get("flops", 0.0))
        return 0
    except Exception as exc:
        emit("STATUS", "ERROR")
        emit("MESSAGE", str(exc).replace("\n", " "))
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
