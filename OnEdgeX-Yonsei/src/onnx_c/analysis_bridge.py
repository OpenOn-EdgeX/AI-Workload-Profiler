#!/usr/bin/env python3
"""
Bridge script:
- Calls Python ONNX analyzers.
- Emits parse-friendly key=value output for the C CLI.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


def emit(key: str, value) -> None:
    print(f"{key}={value}")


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
            emit("WEIGHT_MEMORY_GB", result.get("weight_memory_gb", 0.0))
            emit("KV_CACHE_GB", result.get("kv_cache_gb", 0.0))
            emit("INPUT_MEMORY_MB", result.get("input_memory_mb", 0.0))
            emit("OUTPUT_MEMORY_MB", result.get("output_memory_mb", 0.0))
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
