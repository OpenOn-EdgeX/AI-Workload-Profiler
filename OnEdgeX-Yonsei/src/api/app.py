from __future__ import annotations

import json
import math
import os
import re
import subprocess
from pathlib import Path
from typing import Any, Dict, Literal, Optional

from fastapi import Depends, FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, Field


APP_TITLE = "OnEdgeX ONNX-C API"
BASE_DIR = Path(__file__).resolve().parents[1]
ONNX_C_BIN = BASE_DIR / "onnx_c" / "onnx_main_c"
RESOURCE_POOL_JSON = BASE_DIR / "onnx" / "virtual_resource_pool.json"

RAW_CORS = os.getenv("API_CORS_ALLOW_ORIGINS", "*").strip()
API_KEY = os.getenv("API_KEY", "").strip()

if not RAW_CORS:
    CORS_ORIGINS = ["*"]
else:
    CORS_ORIGINS = [x.strip() for x in RAW_CORS.split(",") if x.strip()]
    if not CORS_ORIGINS:
        CORS_ORIGINS = ["*"]


app = FastAPI(title=APP_TITLE, version="0.1.0")
app.add_middleware(
    CORSMiddleware,
    allow_origins=CORS_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class AnalysisRequest(BaseModel):
    model_type: Literal["cv", "llm", "diffusion", "rnn", "lstm", "text-to-audio", "voice"]
    model_name: str
    batch_size: int = Field(default=1, ge=1)
    seq_len: int = Field(default=1024, ge=1)
    img_height: int = Field(default=224, ge=1)
    img_width: int = Field(default=224, ge=1)
    img_size: Optional[int] = Field(default=None, ge=1)
    latent_height: int = Field(default=128, ge=1)
    latent_width: int = Field(default=128, ge=1)
    hidden_size: int = Field(default=2048, ge=1)
    num_inference_steps: int = Field(default=1, ge=1)
    dtype: Literal["auto", "fp16", "bf16", "fp32"] = "auto"
    export_device: Optional[str] = None
    skip_flops: bool = False
    sd_components: bool = False


class ResourceMappingRequest(AnalysisRequest):
    resource_state: Dict[str, Any] = Field(
        ...,
        description=(
            "Current resource snapshot. Example: "
            "{'vCPU': {'available_cores': 8, 'ram_gb_per_core': 4}, "
            " 'vGPU': {'available': {'small': 1, 'medium': 0}}, "
            " 'vNPU': {'available': {'small': 2}}}"
        ),
    )


class PlaceholderRequest(BaseModel):
    payload: Dict[str, Any] = Field(default_factory=dict)


api_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def _verify_api_key(x_api_key: Optional[str] = Depends(api_key_header)) -> None:
    if not API_KEY:
        return
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")


def _build_onnx_main_command(req: AnalysisRequest) -> list[str]:
    if not ONNX_C_BIN.exists():
        raise HTTPException(
            status_code=500,
            detail=f"onnx_main_c binary not found: {ONNX_C_BIN}",
        )

    img_h = req.img_size if req.img_size is not None else req.img_height
    img_w = req.img_size if req.img_size is not None else req.img_width

    cmd = [
        str(ONNX_C_BIN),
        "-model_type", req.model_type,
        "-model_name", req.model_name,
        "-batch_size", str(req.batch_size),
        "-seq_len", str(req.seq_len),
        "-img_height", str(img_h),
        "-img_width", str(img_w),
        "-latent_height", str(req.latent_height),
        "-latent_width", str(req.latent_width),
        "-hidden_size", str(req.hidden_size),
        "--num_inference_steps", str(req.num_inference_steps),
        "--dtype", req.dtype,
    ]
    if req.export_device:
        cmd.extend(["--export_device", req.export_device])
    if req.skip_flops:
        cmd.append("--skip_flops")
    if req.sd_components:
        cmd.append("--sd_components")
    return cmd


def _run_onnx_main(req: AnalysisRequest) -> Dict[str, Any]:
    cmd = _build_onnx_main_command(req)
    proc = subprocess.run(
        cmd,
        cwd=str(ONNX_C_BIN.parent),
        capture_output=True,
        text=True,
        check=False,
    )

    parsed = _parse_onnx_main_output(proc.stdout)

    if proc.returncode != 0:
        raise HTTPException(
            status_code=500,
            detail={
                "message": "onnx_main_c execution failed",
                "returncode": proc.returncode,
                "stderr": proc.stderr.strip(),
                "stdout": proc.stdout.strip(),
            },
        )

    return {
        "command": cmd,
        "returncode": proc.returncode,
        "stdout": proc.stdout,
        "stderr": proc.stderr,
        "parsed": parsed,
    }


def _parse_onnx_main_output(stdout: str) -> Dict[str, Any]:
    memory_line = re.compile(r"^\s*([A-Za-z ]+):\s*([0-9]+(?:\.[0-9]+)?)\s*(GB|MB)\s*$")
    flops_line = re.compile(r"^\s*flops:\s*([0-9]+(?:\.[0-9]+)?)\s*GFLOPs\s*$", re.IGNORECASE)
    hw_line = re.compile(r"^\s*HW Mapping:\s*(.+)$")

    memory_raw: Dict[str, Dict[str, Any]] = {}
    memory_mb: Dict[str, float] = {}
    warnings: list[str] = []
    flops_gflops: Optional[float] = None
    hw_mapping: Optional[str] = None

    key_map = {
        "weight": "weight_memory_mb",
        "kv cache": "kv_cache_mb",
        "input": "input_memory_mb",
        "output": "output_memory_mb",
        "activation": "activation_memory_mb",
        "state": "state_memory_mb",
        "total": "total_memory_mb",
    }

    for raw_line in stdout.splitlines():
        line = raw_line.rstrip()
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("[warn]"):
            warnings.append(stripped)

        m_mem = memory_line.match(line)
        if m_mem:
            label = m_mem.group(1).strip().lower()
            value = float(m_mem.group(2))
            unit = m_mem.group(3)
            value_mb = value * 1024.0 if unit == "GB" else value
            memory_raw[label] = {"value": value, "unit": unit}
            if label in key_map:
                memory_mb[key_map[label]] = value_mb
            continue

        m_flops = flops_line.match(line)
        if m_flops:
            flops_gflops = float(m_flops.group(1))
            continue

        m_hw = hw_line.match(line)
        if m_hw:
            hw_mapping = m_hw.group(1).strip()

    return {
        "warnings": warnings,
        "memory": memory_raw,
        "memory_mb": memory_mb,
        "flops_gflops": flops_gflops,
        "hw_mapping": hw_mapping,
    }


def _load_resource_pool() -> Dict[str, Any]:
    if not RESOURCE_POOL_JSON.exists():
        raise HTTPException(
            status_code=500,
            detail=f"virtual_resource_pool.json not found: {RESOURCE_POOL_JSON}",
        )
    with RESOURCE_POOL_JSON.open("r", encoding="utf-8") as f:
        return json.load(f)


def _safe_ceil_div(a: float, b: float) -> int:
    if b <= 0:
        return 10**9
    if a <= 0:
        return 0
    return int(math.ceil(a / b))


def _make_resource_mapping(
    analysis: Dict[str, Any],
    resource_state: Dict[str, Any],
    dtype: str,
) -> Dict[str, Any]:
    pool = _load_resource_pool()
    parsed = analysis["parsed"]
    memory_mb = parsed.get("memory_mb", {})

    total_memory_mb = float(memory_mb.get("total_memory_mb", 0.0))
    if total_memory_mb <= 0:
        weight = float(memory_mb.get("weight_memory_mb", 0.0))
        activation = float(memory_mb.get("activation_memory_mb", 0.0))
        kv_cache = float(memory_mb.get("kv_cache_mb", 0.0))
        total_memory_mb = weight + activation + kv_cache

    required_memory_gb = total_memory_mb / 1024.0
    flops_gflops = float(parsed.get("flops_gflops") or 0.0)
    required_tflops = flops_gflops / 1000.0

    candidates: list[Dict[str, Any]] = []

    cpu_state = resource_state.get("vCPU", {})
    cpu_pool = pool.get("vCPU", {})
    cpu_available = int(cpu_state.get("available_cores", 0))
    cpu_gflops_per_core = float(cpu_pool.get("performance", {}).get("gflops_per_core", 0.0))
    cpu_ram_per_core = float(cpu_state.get("ram_gb_per_core", cpu_pool.get("memory", {}).get("default_ram_gb_per_core", 0.0)))
    cpu_power = float(cpu_pool.get("power_w_per_core", 0.0))

    needed_cpu_for_flops = _safe_ceil_div(flops_gflops, cpu_gflops_per_core)
    needed_cpu_for_mem = _safe_ceil_div(required_memory_gb, cpu_ram_per_core)
    needed_cpu = max(needed_cpu_for_flops, needed_cpu_for_mem)
    if needed_cpu <= cpu_available and needed_cpu > 0:
        candidates.append(
            {
                "device": "vCPU",
                "variant": None,
                "count": needed_cpu,
                "estimated_power_w": cpu_power * needed_cpu,
                "capacity_memory_gb": cpu_ram_per_core * needed_cpu,
                "capacity_tflops": (cpu_gflops_per_core * needed_cpu) / 1000.0,
            }
        )

    gpu_state = resource_state.get("vGPU", {})
    gpu_available = gpu_state.get("available", {})
    for variant, spec in pool.get("vGPU", {}).get("variants", {}).items():
        available_count = int(gpu_available.get(variant, 0))
        if available_count <= 0:
            continue
        mem_gb = float(spec.get("memory_gb", 0.0))
        tflops = float(spec.get("fp16_tflops", 0.0))
        power_w = float(spec.get("power_w", 0.0))

        need_mem = _safe_ceil_div(required_memory_gb, mem_gb)
        need_flops = _safe_ceil_div(required_tflops, tflops)
        needed = max(need_mem, need_flops)

        if 0 < needed <= available_count:
            candidates.append(
                {
                    "device": "vGPU",
                    "variant": variant,
                    "count": needed,
                    "estimated_power_w": power_w * needed,
                    "capacity_memory_gb": mem_gb * needed,
                    "capacity_tflops": tflops * needed,
                }
            )

    npu_state = resource_state.get("vNPU", {})
    npu_available = npu_state.get("available", {})
    for variant, spec in pool.get("vNPU", {}).get("variants", {}).items():
        available_count = int(npu_available.get(variant, 0))
        if available_count <= 0:
            continue

        mem_gb = float(spec.get("memory_gb", 0.0))
        # vNPU pool currently provides bf16 throughput; use it as effective throughput for mapping.
        tflops = float(spec.get("bf16_tflops", 0.0))
        power_w = float(spec.get("power_w", 0.0))

        need_mem = _safe_ceil_div(required_memory_gb, mem_gb)
        need_flops = _safe_ceil_div(required_tflops, tflops)
        needed = max(need_mem, need_flops)

        if 0 < needed <= available_count:
            candidates.append(
                {
                    "device": "vNPU",
                    "variant": variant,
                    "count": needed,
                    "estimated_power_w": power_w * needed,
                    "capacity_memory_gb": mem_gb * needed,
                    "capacity_tflops": tflops * needed,
                }
            )

    candidates.sort(key=lambda x: (x["estimated_power_w"], x["count"]))

    return {
        "dtype": dtype,
        "required": {
            "total_memory_gb": required_memory_gb,
            "flops_gflops": flops_gflops,
            "flops_tflops": required_tflops,
        },
        "recommended": candidates[0] if candidates else None,
        "candidates": candidates,
        "message": "ok" if candidates else "No feasible mapping for current resource_state",
    }


@app.get("/health")
def health() -> Dict[str, Any]:
    return {"status": "ok", "service": APP_TITLE}


@app.post("/v1/analyze/model")
def analyze_model(
    req: AnalysisRequest,
    _: None = Depends(_verify_api_key),
) -> Dict[str, Any]:
    analysis = _run_onnx_main(req)
    return {
        "status": "ok",
        "request": req.model_dump(),
        "analysis": analysis["parsed"],
        "raw": {
            "stdout": analysis["stdout"],
            "stderr": analysis["stderr"],
        },
    }


@app.post("/v1/map/resource")
def map_resource(
    req: ResourceMappingRequest,
    _: None = Depends(_verify_api_key),
) -> Dict[str, Any]:
    analysis = _run_onnx_main(req)
    mapping = _make_resource_mapping(analysis=analysis, resource_state=req.resource_state, dtype=req.dtype)
    return {
        "status": "ok",
        "request": req.model_dump(),
        "analysis": analysis["parsed"],
        "mapping": mapping,
    }


@app.post("/v1/placeholder")
def placeholder(
    req: PlaceholderRequest,
    _: None = Depends(_verify_api_key),
) -> Dict[str, Any]:
    return {
        "status": "reserved",
        "message": "This endpoint is intentionally left for future implementation.",
        "received": req.model_dump(),
    }
