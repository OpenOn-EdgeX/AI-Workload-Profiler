#!/usr/bin/env python3
"""성균관대 1-1 계획안 요청 (명세 v5) -> SliceWise 프로파일 카탈로그 YAML.

partition_predictions 한 행 = 카탈로그 options[] 한 개. 필드 대응은 schema/FIELDS.md.
요청은 src/profile_service/skku_request.py 가 만든다.
"""
from __future__ import annotations

import argparse

from common import dump_yaml, find_mapping, load_device, load_json

def request_conditions(model_type: str, input_shape: list[int]) -> dict[str, int]:
    """model_map.yaml conditions 키로 바꾼 입력 형태."""
    if model_type == "cv":
        return {"imgHeight": input_shape[2], "imgWidth": input_shape[3]}
    if model_type == "llm":
        return {"promptLen": input_shape[1], "outputTokens": input_shape[2]}
    return {}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request", help="성균관대 1-1 요청 JSON (skku_request.py 출력)")
    ap.add_argument("--device", required=True, help="integration/devices/<gpu>.yaml")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    request = load_json(args.request)
    workload = request["workload"]
    device = load_device(args.device)
    conditions = request_conditions(request["model_type"], workload["input_shape"])
    try:
        sw = find_mapping(onedge_name=request["model_id"], conditions=conditions)["slicewise"]
        name, model_match, runtime_model = sw["workload"], sw["modelMatch"], sw["runtimeModel"]
    except ValueError:  # SliceWise 에 짝이 없는 모델: 워크로드 번호를 이름으로
        name = model_match = runtime_model = workload["workload_id"]
    latency_slo_ms = float(workload["slo"]["latency_p95"])

    options = []
    for row in request["partition_predictions"]:
        if row["device_model"] != device["gpuModel"]:
            continue
        fit_slo = row["latency_p95"] is None or row["latency_p95"] <= latency_slo_ms
        option = {
            "workload": name,
            "modelMatch": model_match,
            "placementGroup": model_match,
            "family": request["model_type"],
            "batch": row["batchsize"],
            "profile": row["partition"],
            "mu": row["throughput_per_sec"],
            "fit": bool(row["fit_mem"] and fit_slo),
            "fitMem": bool(row["fit_mem"]),
            "fitSlo": fit_slo,
            # SliceWise peakMemMb 도 MiB 기준 = 명세 MB
            "peakMemMb": row["required_memory_mb"],
            "analysisWorkloadId": workload["workload_id"],
            "analysisVersion": request["profile_version"],
            "analysisMethod": row["method"],
        }
        for ours, theirs in (("latency_p95", "latencyMsP95"), ("ttft_p95", "ttftMsP95"),
                             ("tpot_p95", "tpotMsP95")):
            if row.get(ours) is not None:
                option[theirs] = row[ours]
        options.append(option)
    if not options:
        raise SystemExit(f"{device['gpuModel']} 행이 없음")
    slices = {p["name"]: p["slices"] for p in device["profiles"]}
    options.sort(key=lambda o: (-slices[o["profile"]], o["batch"]))

    catalog = {
        "metadata": {
            "source": "연세대 성균관대 1-1 요청 (명세 v5)",
            "generatedBy": "integration/profile_to_catalog.py",
            "gpuModel": device["gpuModel"],
            "workload": name,
            "modelMatch": model_match,
            "runtimeModel": runtime_model,
            "requestShape": conditions,
            "slo": {"latencyMs": latency_slo_ms},
            "profileOrder": [p["name"] for p in sorted(device["profiles"], key=lambda p: -p["slices"])],
            "analysisWorkloadId": workload["workload_id"],
            "analysisVersion": request["profile_version"],
        },
        "options": options,
    }
    dump_yaml(catalog, args.out)
    print(f"wrote {args.out}: {name}, {len(options)} options, {sum(o['fit'] for o in options)} fit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
