#!/usr/bin/env python3
"""
OnEdge 분석(메모리 · 연산량) + 파티션별 실측 성능으로 profile/v1 레코드를 만든다.
실측 성능은 SliceWise 카탈로그 형식(--measured-catalog)에서 같은 batch 의 option 을 읽음.
결론적으로, 파티션별 실측 성능을 SliceWise에 있던 거 가져왔음에 주의. 
나중에 지원 모델들마다 실측 성능 업데이트 필요.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone

from common import (
    CONDITION_KEYS,
    SCHEMA_VERSION,
    SOURCE,
    dump_json,
    find_mapping,
    load_device,
    load_yaml,
    onedge_analyze,
)

MIB_PER_GIB = 1024.0


def memory_breakdown(result: dict, extra_mib: float) -> dict:
    if "weight_memory_mb" in result:
        model_mib = float(result["weight_memory_mb"])
    else:
        model_mib = float(result["weight_memory_gb"]) * MIB_PER_GIB
    runtime_mib = float(result.get("input_memory_mb", 0.0)) + float(result.get("output_memory_mb", 0.0))
    runtime_mib += float(result.get("activation_buffer_mb", 0.0))
    runtime_mib += float(result.get("kv_cache_gb", 0.0)) * MIB_PER_GIB
    runtime_mib += float(result.get("state_memory_mb", 0.0))
    total = model_mib + runtime_mib + extra_mib
    return {
        "modelMiB": round(model_mib, 3),
        "runtimeDataMiB": round(runtime_mib, 3),
        "extraMiB": round(extra_mib, 3),
        "totalMiB": round(total, 3),
    }


def partition_predictions(device: dict, measured: dict, *, batch: int, total_mib: float) -> list:
    by_profile = {o["profile"]: o for o in measured["options"] if int(o["batch"]) == batch}
    preds = []
    for p in device["profiles"]:
        opt = by_profile.get(p["name"])
        if opt is None:
            continue
        pred = {
            "device": "gpu",
            "deviceModel": device["gpuModel"],
            "partition": p["name"],
            "partitionMemoryMiB": p["memoryMiB"],
            "timeShare": 1.0,
            "fitMem": total_mib <= p["memoryMiB"],
            "latencyMsP95": opt.get("latencyMsP95"),
            "latencyMsMean": opt.get("latencyMs"),
            "throughputPerSec": float(opt["mu"]),
            "method": "measured",
        }
        for key in ("ttftMsP95", "tpotMsP95"):
            if opt.get(key) is not None:
                pred[key] = opt[key]
        preds.append(pred)
    if not preds:
        raise SystemExit(f"measured catalog has no options for batch {batch}")
    return preds


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--workload-id", required=True)
    ap.add_argument("--version", type=int, default=1)
    ap.add_argument("--kind", choices=["INFER", "TRAIN"], default="INFER")
    ap.add_argument("--model", required=True, help="OnEdge -model_name")
    ap.add_argument("--model-type", required=True, help="OnEdge -model_type")
    ap.add_argument("--model-version")
    ap.add_argument("--precision", choices=["fp32", "fp16", "bf16"], required=True)
    ap.add_argument("--batch", type=int, required=True)
    ap.add_argument("--img-height", type=int)
    ap.add_argument("--img-width", type=int)
    ap.add_argument("--prompt-len", type=int)
    ap.add_argument("--output-tokens", type=int)
    ap.add_argument("--seq-len", type=int)
    ap.add_argument("--extra-mib", type=float, default=0.0)
    ap.add_argument("--device", required=True, help="integration/devices/<gpu>.yaml")
    ap.add_argument("--measured-catalog", required=True, help="SliceWise 형식 실측 카탈로그 YAML")
    ap.add_argument("--analysis-request-id")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    conditions = {
        k: v for k, v in {
            "imgHeight": args.img_height,
            "imgWidth": args.img_width,
            "promptLen": args.prompt_len,
            "outputTokens": args.output_tokens,
            "seqLen": args.seq_len,
        }.items() if v is not None
    }
    if args.model_type == "cv":
        conditions.setdefault("imgHeight", 224)
        conditions.setdefault("imgWidth", 224)

    workload = find_mapping(
        onedge_name=args.model,
        conditions={k: conditions[k] for k in CONDITION_KEYS if k in conditions},
    )["slicewise"]["workload"]
    measured = load_yaml(args.measured_catalog)
    if measured["metadata"]["workload"] != workload:
        raise SystemExit(f"measured catalog is for {measured['metadata']['workload']}, expected {workload}")

    result = onedge_analyze(args.model, args.model_type, batch=args.batch,
                            precision=args.precision, conditions=conditions)
    memory = memory_breakdown(result, args.extra_mib)
    # CV graphs are exported with a static batch of 1, so FLOPs are scaled here.
    if args.model_type == "cv" and args.batch > 1:
        single = onedge_analyze(args.model, args.model_type, batch=1,
                                precision=args.precision, conditions=conditions)
        gflops = float(single["flops"]) * args.batch
    else:
        gflops = float(result["flops"]) if result.get("flops") is not None else None

    device = load_device(args.device)
    preds = partition_predictions(device, measured, batch=args.batch, total_mib=memory["totalMiB"])

    model = {"name": args.model, "family": args.model_type, "graphRef": str(result.get("model_path", ""))}
    if args.model_version:
        model["version"] = args.model_version

    profile = {
        "schemaVersion": SCHEMA_VERSION,
        "workloadId": args.workload_id,
        "profileVersion": args.version,
        "source": SOURCE,
        "observedAt": datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds"),
        "workloadKind": args.kind,
        "model": model,
        "conditions": {"precision": args.precision, "batch": args.batch, **conditions},
        "memory": memory,
        "partitionPredictions": preds,
        "confidence": {
            "score": 1.0,
            "basis": f"measured: {measured['metadata'].get('source', args.measured_catalog)}",
        },
    }
    if gflops is not None:
        profile["compute"] = {"gflopsPerRequest": round(gflops, 4)}
    if args.analysis_request_id:
        profile["analysisRequestId"] = args.analysis_request_id

    dump_json(profile, args.out)
    print(f"wrote {args.out}: total {memory['totalMiB']} MiB, {gflops} GFLOPs, {len(preds)} measured partitions")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
