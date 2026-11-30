"""그래프 분석 x 자원 스펙 매핑: 파티션별 요청 1건 예상 실행 시간 (roofline).

연산자마다 그래프에서 FLOPs 와 읽고 쓰는 바이트를 세고 (rngd_analyzer 와 같은 셈),
파티션의 연산 성능 · 메모리 대역폭에 올려 max(연산 시간, 메모리 시간) 을 더한다:

    t = sum_node max(flops / (peak x compute_share x eff(op)),  bytes / (bandwidth x memory_share))

장치 스펙 (DEVICES):
  PRO6000  NVIDIA RTX PRO 6000 Blackwell Server Edition 데이터시트: FP32 120 TFLOPS, 1597 GB/s, MIG 최대 4 x 24 GB.
           BF16/FP16 dense 500 TFLOPS 는 데이터시트의 FP4 4 PFLOPS(sparse) 에서 sparse -> dense, FP4 -> FP8 -> BF16
           로 반씩 내린 값 (표에 직접 없음).
           MIG 몫: nvidia-smi mig -lgip (이 장비) 의 SM 46 / 94 / 188 과 메모리 1/4 · 1/2 · 전체.
  L40S     NVIDIA L40S 데이터시트: FP32 91.6 TFLOPS, BF16 dense 362 TFLOPS, 864 GB/s (MIG 없음).
  RNGD     rngd_analyzer.RNGD_SPEC (Furiosa 공개 스펙: BF16 256 TFLOPS, 1.5 TB/s, PE 8 개), PE 4 개 = 절반.
연산 효율 eff(op) 는 rngd_analyzer 의 값 (matmul 0.70, conv 0.60, elementwise 0.35, 그 외 0.50) 을 쓴다.
장치에서 도는 시간만이다 (호스트 · 커널 실행 오버헤드는 넣지 않음).
"""
from __future__ import annotations

from typing import Dict, List, Tuple

import onnx

from onnx_analyzer import build_tensor_shapes, calculate_node_flops
from rngd_analyzer import RNGD_SPEC, _dtype_bytes, _efficiency_for, _inferred_shapes, _node_bytes

# 장치: 정밀도별 peak TFLOPS, 대역폭 GB/s, 파티션 -> (연산 몫, 메모리 대역폭 몫, 메모리 GB)
DEVICES: Dict[str, dict] = {
    "PRO6000": {
        "name": "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "peak_tflops": {"fp32": 120.0, "bf16": 500.0, "fp16": 500.0},
        "bandwidth_gbps": 1597.0,
        "partitions": {"1g.24gb": (46 / 188, 0.25, 24), "2g.48gb": (94 / 188, 0.5, 48),
                       "4g.96gb": (1.0, 1.0, 96)},
    },
    "L40S": {
        "name": "NVIDIA L40S",
        "peak_tflops": {"fp32": 91.6, "bf16": 362.0, "fp16": 362.0},
        "bandwidth_gbps": 864.0,
        "partitions": {"full": (1.0, 1.0, 48)},
    },
    "RNGD": {
        "name": "FuriosaAI RNGD",
        "peak_tflops": dict(RNGD_SPEC["peak_tflops"]),
        "bandwidth_gbps": RNGD_SPEC["memory_bandwidth_gbps"],
        "partitions": {"4pe": (0.5, 0.5, 24), "8pe": (1.0, 1.0, 48)},
    },
}


def node_costs(onnx_path: str, model_type: str, batch: int = 1, img_height: int = 224,
               img_width: int = 224, seq_len: int = 1024, dtype: str = "fp32") -> List[Tuple[str, float, int]]:
    """그래프의 연산자마다 (op_type, FLOPs, 읽고 쓰는 바이트)."""
    model = onnx.load(onnx_path)
    shapes = build_tensor_shapes(model, batch_size=batch, seq_len=seq_len, img_height=img_height,
                                 img_width=img_width, model_type=model_type)
    shapes.update(_inferred_shapes(model))
    inits = {i.name for i in model.graph.initializer}
    elem = _dtype_bytes(dtype)
    out = []
    for node in model.graph.node:
        flops, _ = calculate_node_flops(node, shapes, batch_size=batch, seq_len=seq_len,
                                        initializer_names=inits, model_type=model_type)
        out.append((node.op_type, float(flops or 0), _node_bytes(node, shapes, elem)))
    return out


def partition_time_ms(costs: List[Tuple[str, float, int]], device: str, partition: str,
                      dtype: str = "fp32") -> dict:
    """한 파티션에서의 예상 실행 시간과 연산 / 메모리 쪽 몫."""
    spec = DEVICES[device]
    c_share, m_share, mem_gb = spec["partitions"][partition]
    peaks = spec["peak_tflops"]
    peak = peaks.get(dtype) or peaks.get("fp32") or peaks["bf16"]   # RNGD 는 fp32 없음 -> bf16
    peak *= 1e12 * c_share
    bw = spec["bandwidth_gbps"] * 1e9 * m_share
    total = compute_side = memory_side = 0.0
    for op, flops, nbytes in costs:
        tc = flops / (peak * _efficiency_for(op)) if flops else 0.0
        tm = nbytes / bw if nbytes else 0.0
        total += max(tc, tm)
        compute_side += tc if tc >= tm else 0.0
        memory_side += tm if tm > tc else 0.0
    return {"device": spec["name"], "partition": partition, "memory_gb": mem_gb,
            "time_ms": total * 1e3, "compute_bound_ms": compute_side * 1e3, "memory_bound_ms": memory_side * 1e3}
