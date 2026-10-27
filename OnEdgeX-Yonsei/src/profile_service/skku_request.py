#!/usr/bin/env python3
"""성균관대 1-1 계획안 요청을 만든다 (연세대 -> 성균관대).

KETI 1-1 요청 하나로, 카탈로그에 있는 배치마다 그래프 분석을 다시 해서
partition_predictions 행에 required_memory_mb 와 fit_mem 을 채운다.
성능 값(latency_p95 / throughput_per_sec)은 partition_predictions.py 와 같다.

    python src/profile_service/skku_request.py src/profile_service/examples/resnet50_infer1.json
    python src/profile_service/skku_request.py req.json --profile-version 3 -o plan_request.json
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

from graph_profile import ProfileError, resource_profile
from partition_predictions import catalog_batches, partition_predictions
from profile_store import ProfileStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / "outputs" / "profile_store" / "profiles.jsonl"


def _number(value: str) -> float:
    """KETI slo 는 문자열("100"), 성균관대 요청은 숫자."""
    return float(value)


def build_plan_request(request: dict[str, Any], profile_version: int) -> dict[str, Any]:
    workload = request["workload"]
    if workload["kind"] != "INFER":
        raise ProfileError("성균관대 계획안은 INFER 만 (카탈로그가 추론 실측)")
    input_shape = list(workload["input_shape"])
    batches = catalog_batches(request["model_id"], request["model_type"], input_shape)
    if not batches:
        raise ProfileError(f"{request['model_id']} {input_shape}: 파티션별 실측 카탈로그 없음")

    required_memory_mb = {}
    for batch in batches:
        profile = resource_profile(
            model_id=request["model_id"], model_type=request["model_type"],
            model_uri=request.get("model_uri"), kind=workload["kind"],
            input_shape=[batch] + input_shape[1:], precision=workload["precision"],
            runtime=workload.get("runtime"), optimizer=workload.get("optimizer"))
        required_memory_mb[batch] = profile["required_memory_mb"]

    rows = []
    for row in partition_predictions(request["model_id"], request["model_type"], input_shape):
        rows.append({
            "device_model": row["device_model"],
            "partition": row["partition"],
            "partition_size_mb": row["partition_size_mb"],
            "batchsize": row["batchsize"],
            "required_memory_mb": required_memory_mb[row["batchsize"]],
            "latency_p95": row["latency_p95"],
            "throughput_per_sec": row["throughput_per_sec"],
            "ttft_p95": row["ttft_p95"],
            "tpot_p95": row["tpot_p95"],
            "fit_mem": required_memory_mb[row["batchsize"]] <= row["partition_size_mb"],
            "method": row["method"],
        })
    return {
        "request_id": request["request_id"],
        "model_id": request["model_id"],
        "model_version": request["model_version"],
        "model_type": request["model_type"],
        "workload": {
            "workload_id": workload["workload_id"],
            "kind": workload["kind"],
            "input_shape": input_shape,
            "precision": workload["precision"],
            "slo": {
                "latency_p95": _number(workload["slo"]["latency_p95"]),
                "throughput_per_sec": _number(workload["slo"]["throughput_per_sec"]),
            },
        },
        "profile_version": profile_version,
        "partition_predictions": rows,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request", help="KETI 1-1 요청 JSON")
    ap.add_argument("--profile-version", type=int,
                    help="기본: 저장소에서 이 workload_id 의 최신 profile_version")
    ap.add_argument("--store", default=os.environ.get("ONEDGEX_PROFILE_STORE", str(DEFAULT_STORE)))
    ap.add_argument("-o", "--output", help="쓸 파일 (기본: 표준 출력)")
    args = ap.parse_args()

    with open(args.request, encoding="utf-8") as f:
        request = json.load(f)
    version = args.profile_version
    if version is None:
        latest = ProfileStore(args.store).latest(request["workload"]["workload_id"])
        if latest is None:
            raise SystemExit("저장소에 이 workload_id 의 프로파일이 없음: 먼저 Profile 을 호출하거나 --profile-version")
        version = latest["profile_version"]
    try:
        plan_request = build_plan_request(request, version)
    except ProfileError as exc:
        raise SystemExit(f"skku_request: {exc}") from None
    text = json.dumps(plan_request, ensure_ascii=False, indent=2)
    if args.output:
        Path(args.output).write_text(text + "\n", encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
