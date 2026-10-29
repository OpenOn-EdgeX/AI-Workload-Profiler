"""request 하나의 COZ 파일 (명세 v8 2-2 / YR-3 의 coz): 자원을 더 주면 이 요청이 얼마나 빨라지나.

입력은 그 요청(pod 워크로드)의 xpu_perf 기록 하나. 바쁜 시간이 더 긴 장치(GPU 또는 NPU)의 작업을
scripts/k8s/causal.py 의 coupled replay 로 다시 돌린다: 파티션을 k 배로 주면 그 장치의 작업 시간이
1/k 가 된다고 보고, 요청 처리 시간(기록의 첫 launch ~ 마지막 작업 끝)이 얼마나 줄어드나를 잰다.
절감은 k=1 replay 대비 (replay 자체의 오차를 뺀다).

x (COZ speedup) = 추가로 주는 자원, 장치 전체 대비:
  GPU  MIG 슬라이스 1개 = 1/gpu_slices (기본 4, PRO 6000 의 1g)
  NPU  PE 1개 = 1/8, 기록의 PE 묶음(npu_counters 의 pe ~ pe_end) 의 배수
장치 전체를 넘는 점은 넣지 않는다. y 는 COZ 뷰어가 duration / delta 를 x=0 과 비교해 낸다.

형식: COZ 레코드 객체 배열 (JSON 응답의 coz). .coz 파일은 한 줄에 객체 하나 (JSON lines) 로 쓰고,
COZ 뷰어가 { 로 시작하는 줄을 JSON 레코드로 읽으므로 그대로 그려진다.
  {"type": "startup", "time": ns}
  {"type": "experiment", "selected": request_id, "speedup": x, "duration": ns}
  {"type": "progress-point", "name": "request_latency", "delta": 5}
COZ 뷰어는 delta 가 5 미만인 점을 버리므로 (viewer/ts/profile.ts MIN_DELTA) 점마다 replay 결과로
요청 5 번을 처리한 것으로 쓴다: duration = 요청 처리 시간 x 5, delta = 5 (뷰어의 y = duration / delta).
"""
from __future__ import annotations

import glob
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "k8s"))
import causal  # noqa: E402  coupled_replay

NPU_PES = 8
PROGRESS_POINT = "request_latency"   # COZ 파일은 ASCII 만 (뷰어 · 다른 기관 도구의 인코딩 문제 방지)
VIEWER_MIN_DELTA = 5


def _npu_pes(recording: Path) -> int:
    """기록의 NPU PE 묶음 크기 (npu_counters 의 pe ~ pe_end), 없으면 8."""
    for path in glob.glob(str(recording / "*.npu_counters.jsonl")):
        for line in open(path):
            v = json.loads(line)
            return int(v["pe_end"]) - int(v["pe"]) + 1
    return NPU_PES


def request_coz(recording: Path, request_id: str, gpu_slices: int = 4) -> list[dict]:
    """이 요청의 COZ 레코드 배열 (selected = request_id)."""
    gpu, npu = causal.load_trace(str(recording), npu=False), causal.load_trace(str(recording), npu=True)
    busy = lambda recs: sum(r[2] - r[1] for r in recs)
    use_npu = busy(npu) > busy(gpu)
    recs = npu if use_npu else gpu
    if not recs:
        raise ValueError(f"장치 작업 기록 없음: {recording}")
    if use_npu:
        base = _npu_pes(recording)
        steps = [k for k in range(1, NPU_PES // base + 1)]
        share = base / NPU_PES
    else:
        steps = list(range(1, gpu_slices + 1))
        share = 1 / gpu_slices
    cuts = sorted({round(1 - 1 / k, 4) for k in steps})
    saved, _info = causal.coupled_replay(recs, cuts)
    span_ns = max(r[2] for r in recs) - min(r[0] for r in recs)
    records = [{"type": "startup", "time": min(r[0] for r in recs)}]
    for k in steps:
        save_ns = saved[round(1 - 1 / k, 4)] - saved[0.0]
        records += [{"type": "experiment", "selected": request_id, "speedup": round((k - 1) * share, 4),
                     "duration": int(span_ns - save_ns) * VIEWER_MIN_DELTA},
                    {"type": "progress-point", "name": PROGRESS_POINT, "delta": VIEWER_MIN_DELTA}]
    return records


def coz_text(records: list[dict]) -> str:
    """.coz 파일 (한 줄에 레코드 하나, COZ 뷰어 Load Profile 로 그대로 열림)."""
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records)


def read_coz(text: str) -> list[dict]:
    return [json.loads(line) for line in text.splitlines() if line.strip()]
