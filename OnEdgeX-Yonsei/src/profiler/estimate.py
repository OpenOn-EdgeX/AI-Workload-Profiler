#!/usr/bin/env python3
"""내 기법: 그래프 기반 FLOPs + memory 예측 (CV + LLM). CPU-only, 하드웨어 불필요.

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
    python src/profiler/estimate.py --device npu --kind cv   # npu CV만
    python src/profiler/estimate.py --json          # 기계 판독용 (measure --report가 소비)

--json 의 각 행은 request_id (행마다 uuid4, --request-id 로 지정 가능) 와
workload_kind (INFER | TRAIN, 명세 workload.kind 와 같은 값) 로 시작한다. 지금 예측은
forward(추론)만 모델링한다. 행의 kind (cv | llm) 는 명세의 model_type 이다
(measure.py 와 저장된 results.json 이 이 이름을 써서 바꾸지 않음).
"""

from __future__ import annotations

import argparse
import contextlib
import json
import sys
import uuid
from pathlib import Path

from model_set import CV_MODELS, LLM_MODELS, NPU_SPLIT, NPU_UNSUPPORTED, gpu_onnx_dir

WORKLOAD_KINDS = ("INFER", "TRAIN")

ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = ROOT / "src" / "onnx"
FURIOSA_DIR = ROOT / "src" / "furiosa"
MB = 1024 ** 2


LLM_SEQ = 128                      # prefill length for the LLM graph estimate


def _skip(name: str, device: str, why: str) -> None:
    print(f"[estimate] skip {name} ({device}): {why}", file=sys.stderr)


def _load_module(name: str, path: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _estimate_gpu(kinds: tuple = ("cv", "llm")) -> list:
    """GPU: ONNX graph analysis with the GPU execution model."""
    import onnx
    sys.path.insert(0, str(ONNX_DIR))
    from onnx_analyzer import analyze_cv_model, analyze_llm_model, calculate_total_flops

    rows: list = []
    for name in (CV_MODELS if "cv" in kinds else []):
        path = ROOT / "outputs" / "gpu_artifacts" / "cv" / name / "model_224x224.onnx"
        if not path.exists():
            _skip(name, "gpu", f"no ONNX at {path.relative_to(ROOT)}")
            continue
        model = onnx.load(str(path), load_external_data=False)  # 모양 · dtype 만 씀
        flops, _ = calculate_total_flops(model, batch_size=1, img_height=224, img_width=224,
                                         model_type="cv", gpu_execution_model=True)
        mr = analyze_cv_model(model, batch_size=1, img_height=224, img_width=224,
                              bytes_per_elem=2, float_dtype_size_override=2,
                              gpu_execution_model=True)
        rows.append({"model": name, "kind": "cv", "device": "gpu",
                     "flops_g": flops / 1e9, "memory_mb": mr["total_memory_mb"]})

    for name in (LLM_MODELS if "llm" in kinds else []):
        path = ROOT / "outputs" / "gpu_artifacts" / "llm" / gpu_onnx_dir(name) / "model.onnx"
        if not path.exists():
            _skip(name, "gpu", f"no ONNX at {path.relative_to(ROOT)}")
            continue
        model = onnx.load(str(path), load_external_data=False)  # 모양 · dtype 만 씀
        flops, _ = calculate_total_flops(model, batch_size=1, seq_len=LLM_SEQ,
                                         model_type="llm", gpu_execution_model=True)
        mr = analyze_llm_model(model, onnx_path=str(path), batch_size=1, seq_len=LLM_SEQ,
                               bytes_per_elem=2, float_dtype_size_override=2,
                               gpu_execution_model=True)
        rows.append({"model": name, "kind": "llm", "device": "gpu",
                     "flops_g": flops / 1e9, "memory_mb": mr["total_memory_gb"] * 1024})
    return rows


def _split_payload_mb(hf_id: str) -> float:
    """split_llm.py 경로(model_set.NPU_SPLIT)가 NPU 에 올리는 바이트, 체크포인트 헤더만 읽어서.

    가중치 = 체크포인트 전체 - 임베딩 테이블(CPU 에 남음) + 공유 lm_head(NPU 로 복사됨).
    IO = 첫 hidden + RoPE cos/sin + causal mask (bf16) 입력, logits 출력, prefill LLM_SEQ 토큰.
    """
    from huggingface_hub import snapshot_download

    pats = ["*.json", "*.safetensors"]
    try:   # 캐시에 있으면 조용히 (진행 표시줄 없이)
        snap = Path(snapshot_download(hf_id, allow_patterns=pats, local_files_only=True))
    except Exception:
        snap = Path(snapshot_download(hf_id, allow_patterns=pats))
    cfg = json.loads((snap / "config.json").read_text())
    tensors = {}
    for f in snap.glob("*.safetensors"):
        with open(f, "rb") as fh:
            header = json.loads(fh.read(int.from_bytes(fh.read(8), "little")))
        tensors.update({k: v["data_offsets"][1] - v["data_offsets"][0]
                        for k, v in header.items() if k != "__metadata__"})
    embed = tensors["model.embed_tokens.weight"]
    weights = sum(tensors.values()) - embed + (embed if "lm_head.weight" not in tensors else 0)
    hidden, vocab = cfg["hidden_size"], cfg["vocab_size"]
    head_dim = cfg.get("head_dim") or hidden // cfg["num_attention_heads"]
    io = 2 * (LLM_SEQ * hidden + 2 * LLM_SEQ * head_dim + LLM_SEQ * LLM_SEQ + LLM_SEQ * vocab)
    return (weights + io) / MB


def _estimate_npu(kinds: tuple = ("cv", "llm")) -> list:
    """NPU: analyzed from the actual execution objects, NOT from ONNX.

    CV  -> the torchvision model that bench.py compiles on the fly.
    LLM -> the FXB artifact (source/ checkpoint weights + model.fxb) + the model graph for FLOPs.
    """
    import onnx
    sys.path.insert(0, str(ONNX_DIR))
    from onnx_analyzer import calculate_total_flops

    import torch
    from torch.profiler import ProfilerActivity, profile

    bench = _load_module("furiosa_bench", FURIOSA_DIR / "bench.py")
    aflops = _load_module("artifact_flops", FURIOSA_DIR / "artifact_flops.py")

    rows: list = []
    for name in (CV_MODELS if "cv" in kinds else []):
        model, example = bench.build_model(name, 224, "bf16")
        weights_b = sum(p.numel() * p.element_size() for p in model.parameters()) \
            + sum(b.numel() * b.element_size() for b in model.buffers())

        art = ROOT / "outputs" / "furiosa_artifacts" / "cv" / name
        if (art / "artifact.json").exists():
            flops, _detail = aflops.cv_artifact_flops(art)
            source = "artifact graph"
        else:
            source = "torch profiler (no artifact)"
            # Count the module that actually runs on the NPU (bench.prepare_for_rngd): for ViT
            # that is explicit matmul attention -- the stock SDPA op is invisible to the profiler.
            fp32 = bench.prepare_for_rngd(
                getattr(__import__("torchvision.models", fromlist=[name]), name)(weights=None).eval())
            x = torch.randn(1, 3, 224, 224)
            with torch.no_grad(), profile(activities=[ProfilerActivity.CPU], with_flops=True) as prof:
                fp32(x)
            flops = sum(max(0, e.flops) for e in prof.key_averages())

        with torch.no_grad():
            out = model(*example)
        io_b = sum(t.numel() * t.element_size() for t in example) + out.numel() * out.element_size()
        rows.append({"model": name, "kind": "cv", "device": "npu",
                     "flops_g": flops / 1e9, "memory_mb": (weights_b + io_b) / MB,
                     "flops_source": source})

    for name in (LLM_MODELS if "llm" in kinds else []):
        if name in NPU_UNSUPPORTED:
            _skip(name, "npu", NPU_UNSUPPORTED[name])
            continue
        art = ROOT / "outputs" / "furiosa_artifacts" / "llm" / name
        if name in NPU_SPLIT:   # split_llm.py: bytes it copies to the NPU
            mem = _split_payload_mb(LLM_MODELS[name])
        elif (art / "model.fxb").exists():
            # what the runtime loads = the weight files of source/ (the checkpoint the FXB runs,
            # FP8 for Qwen3) + the FXB kernel bundle. The KV pool is the runtime's greedy
            # reservation of the rest of HBM, not a requirement, so it is not part of this.
            src = art / "source"
            index = src / "model.safetensors.index.json"
            files = set(json.loads(index.read_text())["weight_map"].values()) if index.exists() \
                else {"model.safetensors"}
            weights_b = sum((src / f).stat().st_size for f in files)
            mem = (weights_b + (art / "model.fxb").stat().st_size) / MB
        else:
            _skip(name, "npu", f"no FXB at {art.relative_to(ROOT)}")
            continue

        # FLOPs: the model graph's prefill at LLM_SEQ (same op count as the GPU graph -- FP8
        # weights change bytes, not FLOPs)
        onnx_path = ROOT / "outputs" / "gpu_artifacts" / "llm" / gpu_onnx_dir(name) / "model.onnx"
        if not onnx_path.exists():
            _skip(name, "npu", f"no ONNX at {onnx_path.relative_to(ROOT)} (FLOPs)")
            continue
        flops, _ = calculate_total_flops(onnx.load(str(onnx_path), load_external_data=False),
                                         batch_size=1, seq_len=LLM_SEQ, model_type="llm",
                                         gpu_execution_model=True)
        rows.append({"model": name, "kind": "llm", "device": "npu",
                     "flops_g": flops / 1e9, "memory_mb": mem})
    return rows


def estimate(device: str, kinds: tuple = ("cv", "llm")) -> list:
    """Graph estimate (내 기법) for one device: list of {model, kind, device,
    flops_g, memory_mb}. Consumed by measure.py --report for the comparison."""
    return _estimate_gpu(kinds) if device == "gpu" else _estimate_npu(kinds)


def main() -> int:
    ap = argparse.ArgumentParser(description="내 기법: 그래프 FLOPs/memory 예측 (예측 전용)")
    ap.add_argument("--device", choices=["gpu", "npu", "both"], default="both")
    ap.add_argument("--kind", choices=["cv", "llm", "both"], default="both")
    ap.add_argument("--json", action="store_true", help="기계 판독용 (measure --report가 소비)")
    ap.add_argument("--request-id", default=None,
                    help="모든 행에 붙일 request_id (기본: 행마다 새 uuid4)")
    ap.add_argument("--workload-kind", choices=WORKLOAD_KINDS, default="INFER")
    args = ap.parse_args()
    if args.workload_kind != "INFER":
        # forward-only FLOPs/memory labeled TRAIN would be silently wrong
        # (no backward pass, gradients or optimizer state) -- refuse instead.
        # (resnet50 학습은 src/profile_service/graph_profile.py 의 TRAIN 경로)
        ap.error("workload_kind=TRAIN is not modeled here; estimates cover inference (forward) only")

    devices = ["gpu", "npu"] if args.device == "both" else [args.device]
    kinds = ("cv", "llm") if args.kind == "both" else (args.kind,)
    rows: list = []
    # --json 은 표준 출력이 JSON 이어야 해서 분석기가 찍는 경고는 stderr 로 돌린다
    with contextlib.redirect_stdout(sys.stderr) if args.json else contextlib.nullcontext():
        for dev in devices:
            rows += estimate(dev, kinds)

    if args.json:
        rows = [{"request_id": args.request_id or uuid.uuid4().hex,
                 "workload_kind": args.workload_kind, **r} for r in rows]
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
        by_src: dict = {}
        for r in drows:
            if r.get("flops_source"):
                by_src.setdefault(r["flops_source"], []).append(r["model"])
        for src, names in by_src.items():
            print(f"  FLOPs from {src}: {', '.join(names)}")
        print()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
