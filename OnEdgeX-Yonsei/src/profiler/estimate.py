#!/usr/bin/env python3
"""내 기법: 그래프 기반 FLOPs + memory 예측 (5 CV + 5 LLM). CPU-only, 하드웨어 불필요.

이 파일은 **예측(내 기법)만** 담당한다. 실측을 읽지도, 예측/실측을 대조하지도
않는다 -- 그 대조/역검증은 measure.py(실측 + 대조)가 이 파일의 출력을 받아서 한다.
완전한 관심사 분리: estimate = 예측, measure = 실측 + 대조.

각 device는 그 위에서 실제로 도는 것으로부터 분석한다 (NPU는 ONNX 기반이 아님):

  gpu : ONNX 그래프 + GPU 실행 모델 (tensor-core 패딩, lm_head 복원)
  npu : 실제 NPU 실행 객체
        CV  -> bench.py가 컴파일하는 torchvision 모델 (conv-bn fused, bf16)
        LLM -> 컴파일된 아티팩트 디렉터리 (weights shards + binary + 고정 IO)

    python src/profiler/estimate.py                 # both, 표
    python src/profiler/estimate.py --device npu    # npu만
    python src/profiler/estimate.py --json          # 기계 판독용 (measure --report가 소비)
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = ROOT / "src" / "onnx"
FURIOSA_DIR = ROOT / "src" / "furiosa"
MB = 1024 ** 2

CV_MODELS = ["resnet50", "resnet101", "resnet18", "mobilenet_v3_small", "squeezenet1_1"]

# LLM artifact/onnx dir names differ from the model keys (some add -instruct).
LLM_DIRS = {
    "qwen2.5-0.5b-instruct": "qwen2.5-0.5b-instruct",
    "qwen3-0.6b": "qwen3-0.6b",
    "qwen2.5-1.5b": "qwen2.5-1.5b-instruct",
    "qwen2.5-3b": "qwen2.5-3b-instruct",
    "llama-3.2-3b": "llama-3.2-3b-instruct",
}

LLM_SEQ = 128                      # prefill length for the LLM graph estimate
NPU_LLM_IO_RESERVED_MB = 2048.0    # furiosa-llm fixed IO reservation (from load plan)


def _load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _estimate_gpu() -> list:
    """GPU: ONNX graph analysis with the GPU execution model."""
    import onnx
    sys.path.insert(0, str(ONNX_DIR))
    from onnx_analyzer import analyze_cv_model, analyze_llm_model, calculate_total_flops

    rows: list = []
    for name in CV_MODELS:
        path = ROOT / "outputs" / "gpu_artifacts" / "cv" / name / "model_224x224.onnx"
        model = onnx.load(str(path))
        flops, _ = calculate_total_flops(model, batch_size=1, img_height=224, img_width=224,
                                         model_type="cv", gpu_execution_model=True)
        mr = analyze_cv_model(model, batch_size=1, img_height=224, img_width=224,
                              bytes_per_elem=2, float_dtype_size_override=2,
                              gpu_execution_model=True)
        rows.append({"model": name, "kind": "cv", "device": "gpu",
                     "flops_g": flops / 1e9, "memory_mb": mr["total_memory_mb"]})

    for name, subdir in LLM_DIRS.items():
        path = ROOT / "outputs" / "gpu_artifacts" / "llm" / subdir / "model.onnx"
        model = onnx.load(str(path))
        flops, _ = calculate_total_flops(model, batch_size=1, seq_len=LLM_SEQ,
                                         model_type="llm", gpu_execution_model=True)
        mr = analyze_llm_model(model, batch_size=1, seq_len=LLM_SEQ,
                               bytes_per_elem=2, float_dtype_size_override=2,
                               gpu_execution_model=True)
        rows.append({"model": name, "kind": "llm", "device": "gpu",
                     "flops_g": flops / 1e9, "memory_mb": mr["total_memory_gb"] * 1024})
    return rows


def _estimate_npu() -> list:
    """NPU: analyzed from the actual execution objects, NOT from ONNX.

    CV  -> the torchvision model that bench.py compiles on the fly.
    LLM -> the compiled artifact directory (weights shards + binary + config).
    """
    import re

    import torch
    from torch.profiler import ProfilerActivity, profile

    bench = _load_module("furiosa_bench", FURIOSA_DIR / "bench.py")
    aflops = _load_module("artifact_flops", FURIOSA_DIR / "artifact_flops.py")
    fprof = _load_module("furiosa_profile", FURIOSA_DIR / "profile.py")

    rows: list = []
    for name in CV_MODELS:
        model, example = bench.build_model(name, 224, "bf16")
        weights_b = sum(p.numel() * p.element_size() for p in model.parameters()) \
            + sum(b.numel() * b.element_size() for b in model.buffers())

        art = ROOT / "outputs" / "furiosa_artifacts" / "cv" / name
        if (art / "artifact.json").exists():
            flops, _detail = aflops.cv_artifact_flops(art)
        else:
            fp32 = getattr(__import__("torchvision.models", fromlist=[name]), name)(weights=None).eval()
            x = torch.randn(1, 3, 224, 224)
            with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
                fp32(x)
            flops = sum(max(0, e.flops) for e in prof.key_averages())

        with torch.no_grad():
            out = model(*example)
        io_b = sum(t.numel() * t.element_size() for t in example) + out.numel() * out.element_size()
        rows.append({"model": name, "kind": "cv", "device": "npu",
                     "flops_g": flops / 1e9, "memory_mb": (weights_b + io_b) / MB})

    for name in LLM_DIRS:
        art = ROOT / "outputs" / "furiosa_artifacts" / "llm" / name
        # weights: only the param shards artifact.json actually references
        text = (art / "artifact.json").read_text()
        referenced = set(re.findall(r"params-[\w.\-=]+\.safetensors", text))
        weights_b = 0
        for shard in referenced:
            p = art / shard
            if p.is_dir():
                weights_b += sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
            elif p.exists():
                weights_b += p.stat().st_size
        binary_b = (art / "binary_bundle.zip").stat().st_size if (art / "binary_bundle.zip").exists() else 0
        mem = (weights_b + binary_b) / MB + NPU_LLM_IO_RESERVED_MB

        p = fprof.analyze_artifact(str(art), batch_size=1, seq_len=LLM_SEQ, phase="prefill")
        rows.append({"model": name, "kind": "llm", "device": "npu",
                     "flops_g": p.flops_gflops, "memory_mb": mem})
    return rows


def estimate(device: str) -> list:
    """Graph estimate (내 기법) for one device: list of {model, kind, device,
    flops_g, memory_mb}. Consumed by measure.py --report for the comparison."""
    return _estimate_gpu() if device == "gpu" else _estimate_npu()


def main() -> int:
    ap = argparse.ArgumentParser(description="내 기법: 그래프 FLOPs/memory 예측 (예측 전용)")
    ap.add_argument("--device", choices=["gpu", "npu", "both"], default="both")
    ap.add_argument("--json", action="store_true", help="기계 판독용 (measure --report가 소비)")
    args = ap.parse_args()

    devices = ["gpu", "npu"] if args.device == "both" else [args.device]
    rows: list = []
    for dev in devices:
        rows += estimate(dev)

    if args.json:
        print(json.dumps(rows, indent=1, ensure_ascii=False))
        return 0

    for dev in devices:
        drows = [r for r in rows if r["device"] == dev]
        if not drows:
            continue
        print(f"{'model':22} {'device':>6} {'FLOPs(G)':>10} {'memory(MB)':>12}")
        print("-" * 54)
        for r in drows:
            print(f"{r['model']:22} {dev.upper():>6} {r['flops_g']:>10.2f} {r['memory_mb']:>12.1f}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
