"""요청 / 응답 JSON 이 명세 v8 표 형식 그대로인지 확인하고, JSON 과 필드 표를 출력한다.

  python src/profile_service/spec_check.py 1-1 src/profile_service/examples/resnet50_infer1.json
  python src/profile_service/spec_check.py 1-2 r12.json     # 경로가 없으면 outputs/test_profile_service/ 에서 찾음

필드 표 = 필드 | 명세 형식 | 실제 값 | 결과. 명세에 없는 필드, 빠진 필드, 형식이 다른 필드는 FAIL.
형식 이름은 명세 표의 "형식 / 단위" 칸 (string, int, float, int array, object array, boolean).
coz 는 .coz 파일 내용 문자열: 줄마다 startup / experiment / progress-point 와 그 key=value, ASCII 만.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[2] / "outputs" / "test_profile_service"  # test_profile_service.sh 응답

WORKLOAD = {
    "workload_id": "string",
    "kind": "string (INFER, TRAIN)",
    "input_shape": "int array",
    "precision": "string (fp32, fp16, bf16, int8)",
    "slo": {"latency_p95": "string", "throughput_per_sec": "string"},
}
PLAN = {
    "plan_id": "string",
    "placements": [{
        "node": "string", "device": "string", "partition": "string",
        "partition_size_gib": "int", "slot": "int (null 가능)", "batchsize": "int",
    }],
    "expected_latency_p95": "float",
    "expected_throughput_per_sec": "float",
    "slo": "boolean",
    "reconfig_required": "boolean",
}

# 명세 v8 의 절 번호 -> 필드 형식 (dict = object, [x] = x 의 array)
SPEC = {
    "1-1": {"request_id": "string", "request_type": "string (profile, sample)", "model_id": "string",
            "model_type": "string", "workload": WORKLOAD},
    "1-2": {"request_id": "string", "request_type": "string (profile, sample)", "model_id": "string",
            "model_type": "string",
            "profile": {
                "resource_profile": {"required_memory_mb": "int", "flops_per_request": "int"},
                "partition_predictions": [{
                    "device_model": "string", "partition": "string", "partition_size_mb": "int",
                    "batchsize": "int", "latency_p95": "float", "throughput_per_sec": "float",
                }],
            }},
    "2-1": {"request_id": "string", "model_id": "string", "model_type": "string", "workload": WORKLOAD},
    "2-2": {"request_id": "string", "model_id": "string", "model_type": "string", "coz": "coz",
            "plans": [PLAN]},
    "3-2": {"request_id": "string", "model_id": "string", "model_type": "string", "coz": "coz"},
    # 위즈온텍 ↔ 연세대 1-2 (YR-1), 2-2 (YR-2)
    "YR-1": {"items": [{"model_id": "string"}]},
    "YR-2": {"items": [{"profile_id": "string", "condition": "string",
                        "summary": {"flops_g": "float (null 가능)", "memory_mb": "float (null 가능)", "note": "string"},
                        "created_at": "string"}]},
}
# coz = .coz 파일 내용 (libcoz 텍스트): 줄마다 type 과 그 type 의 key=value
COZ_KEYS = {
    "startup": {"time"},
    "experiment": {"selected", "speedup", "duration", "selected-samples"},
    "progress-point": {"name", "type", "delta"},
}


def _coz_ok(text) -> bool:
    if not isinstance(text, str) or not text.endswith("\n") or not text.isascii():
        return False
    for line in text.splitlines():
        kind, *fields = line.split("\t")
        if kind not in COZ_KEYS or {f.split("=", 1)[0] for f in fields} != COZ_KEYS[kind]:
            return False
    return True


TITLE = {
    "1-1": "1-1) 연산량 프로파일링 요청 (Keti -> 연세대)",
    "1-2": "1-2) 연산량 프로파일링 응답 (연세대 -> Keti)",
    "2-1": "2-1) 샘플링 기반 성능 향상 예측 프로파일링 요청 (Keti -> 연세대)",
    "2-2": "2-2) 샘플링 기반 성능 향상 예측 프로파일링 응답 (연세대 -> Keti)",
    "3-2": "3-2) 상세 분석 차트 응답 (YR-3, 연세대 -> 위즈온텍)",
    "YR-1": "위즈온텍 1-2) 모델 목록 응답 (YR-1, 연세대 -> 위즈온텍)",
    "YR-2": "위즈온텍 2-2) 프로파일 결과 응답 (YR-2, 연세대 -> 위즈온텍)",
}


def _type_ok(kind: str, v) -> bool:
    if v is None:
        return "null" in kind
    base = kind.split(" (")[0]
    if base == "string":
        if not isinstance(v, str):
            return False
        if "(" in kind and "null" not in kind:
            return v in kind[kind.index("(") + 1:-1].split(", ")
        return True
    if base == "int":
        return isinstance(v, int) and not isinstance(v, bool)
    if base == "float":
        return isinstance(v, (int, float)) and not isinstance(v, bool)
    if base == "boolean":
        return isinstance(v, bool)
    if base == "int array":
        return isinstance(v, list) and all(isinstance(x, int) and not isinstance(x, bool) for x in v)
    raise ValueError(kind)


def _show(v) -> str:
    s = json.dumps(v, ensure_ascii=False)
    return s if len(s) <= 48 else s[:45] + "..."


def check(spec, value, path: str, rows: list) -> None:
    if isinstance(spec, dict):
        if not isinstance(value, dict):
            rows.append((path, "object", _show(value), "FAIL"))
            return
        for key, sub in spec.items():
            p = f"{path}.{key}" if path else key
            if key not in value:
                rows.append((p, _kind(sub), "(없음)", "FAIL"))
            else:
                check(sub, value[key], p, rows)
        for key in value.keys() - spec.keys():
            rows.append((f"{path}.{key}" if path else key, "(명세에 없음)", _show(value[key]), "FAIL"))
    elif isinstance(spec, list):
        if not isinstance(value, list):
            rows.append((path, "object array", _show(value), "FAIL"))
            return
        rows.append((path, "object array", f"{len(value)}개", "OK"))
        for i, item in enumerate(value):
            check(spec[0], item, f"{path}[{i}]", rows)
    elif spec == "coz":
        rows.append((path, "string (.coz 파일)", _show(value), "OK" if _coz_ok(value) else "FAIL"))
    else:
        rows.append((path, spec, _show(value), "OK" if _type_ok(spec, value) else "FAIL"))


def _kind(sub) -> str:
    return "object" if isinstance(sub, dict) else "object array" if isinstance(sub, list) \
        else "string (.coz 파일)" if sub == "coz" else sub


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("section", choices=sorted(SPEC))
    ap.add_argument("json")
    args = ap.parse_args()
    path = Path(args.json)
    if not path.exists() and (RESULTS / path).exists():
        path = RESULTS / path
    value = json.load(open(path, encoding="utf-8"))

    print(f"--- {TITLE[args.section]}: {path}")
    print(json.dumps(value, ensure_ascii=False, indent=2))
    if isinstance(value.get("coz"), str):
        print("--- coz 값 = .coz 파일 (그대로 저장하면 COZ 뷰어로 열림)")
        print(value["coz"], end="")

    rows: list = []
    check(SPEC[args.section], value, "", rows)
    w = [max(len(str(r[i])) for r in rows) for i in range(3)]
    print(f"--- 명세 v8 {args.section} 필드 대조")
    print(f"  {'필드':<{w[0]}}  {'명세 형식':<{w[1]}}  {'실제 값':<{w[2]}}  결과")
    for r in rows:
        print(f"  {r[0]:<{w[0]}}  {r[1]:<{w[1]}}  {r[2]:<{w[2]}}  {r[3]}")
    bad = sum(r[3] == "FAIL" for r in rows)
    print(f"  => {'OK' if not bad else f'FAIL {bad}개'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
