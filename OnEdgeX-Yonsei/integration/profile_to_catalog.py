#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path

from common import (
    CONDITION_KEYS,
    SLICEWISE_REQUESTS,
    dump_yaml,
    find_mapping,
    load_device,
    load_json,
    load_yaml,
)

SLO_METRICS = {
    "latencyMs": "latencyMsP95",
    "e2eMs": "latencyMsP95",
    "ttftMs": "ttftMsP95",
    "tpotMs": "tpotMsP95",
}


def fits_slo(pred: dict, slo: dict) -> bool:
    for slo_key, metric in SLO_METRICS.items():
        if slo_key in slo and pred.get(metric) is not None and float(pred[metric]) > float(slo[slo_key]):
            return False
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("profiles", nargs="+", help="profile/v1 JSON files of the same workload")
    ap.add_argument("--device", required=True, help="integration/devices/<gpu>.yaml")
    ap.add_argument("--workload-request", help="SliceWise WorkloadRequest YAML (default: SliceWise examples)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    device = load_device(args.device)
    profiles = [load_json(p) for p in args.profiles]

    entries = {
        find_mapping(
            onedge_name=p["model"]["name"],
            conditions={k: p["conditions"][k] for k in CONDITION_KEYS if k in p["conditions"]},
        )["slicewise"]["workload"]
        for p in profiles
    }
    if len(entries) != 1:
        raise SystemExit(f"profiles map to {len(entries)} SliceWise workloads: {sorted(entries)}")
    workload = entries.pop()
    entry = find_mapping(workload=workload)
    sw = entry["slicewise"]

    request_path = Path(args.workload_request or SLICEWISE_REQUESTS / f"{workload}.yaml")
    request_spec = load_yaml(request_path)["spec"]
    slo = dict(request_spec.get("slo") or {})

    options = []
    for profile in profiles:
        if profile["workloadKind"] != "INFER":
            continue
        for pred in profile["partitionPredictions"]:
            if pred["device"] != "gpu" or pred.get("timeShare", 1.0) != 1.0:
                continue
            if pred["deviceModel"] != device["gpuModel"] or pred.get("throughputPerSec") is None:
                continue
            fit_slo = fits_slo(pred, slo)
            option = {
                "workload": workload,
                "modelMatch": sw["modelMatch"],
                "placementGroup": sw["modelMatch"],
                "family": profile["model"]["family"],
                "batch": profile["conditions"]["batch"],
                "profile": pred["partition"],
                "mu": pred["throughputPerSec"],
                "fit": bool(pred["fitMem"] and fit_slo),
                "fitMem": bool(pred["fitMem"]),
                "fitSlo": fit_slo,
                "peakMemMb": profile["memory"]["totalMiB"],
            }
            if pred.get("latencyMsMean") is not None:
                option["latencyMs"] = pred["latencyMsMean"]
            for key in ("latencyMsP95", "ttftMsP95", "tpotMsP95"):
                if pred.get(key) is not None:
                    option[key] = pred[key]
            option.update({
                "analysisWorkloadId": profile["workloadId"],
                "analysisVersion": profile["profileVersion"],
                "analysisSource": profile["source"],
                "analysisObservedAt": profile["observedAt"],
                "analysisMethod": pred["method"],
                "analysisConfidence": profile["confidence"]["score"],
            })
            options.append(option)

    if not options:
        raise SystemExit("no exportable GPU predictions (missing throughputPerSec?)")
    options.sort(key=lambda o: (-next(p["slices"] for p in device["profiles"] if p["name"] == o["profile"]),
                                o["batch"]))

    first = profiles[0]
    catalog = {
        "metadata": {
            "source": "OnEdge profile/v1 via integration/profile_to_catalog.py",
            "generatedBy": "integration/profile_to_catalog.py",
            "gpuModel": device["gpuModel"],
            "workload": workload,
            "modelMatch": sw["modelMatch"],
            "runtimeModel": sw["runtimeModel"],
            "requestClass": request_spec.get("requestClass"),
            "requestShape": {k: v for k, v in (entry.get("conditions") or {}).items()
                             if k in ("promptLen", "outputTokens")},
            "slo": slo,
            "profileOrder": [p["name"] for p in sorted(device["profiles"], key=lambda p: -p["slices"])],
            "analysisWorkloadId": first["workloadId"],
        },
        "options": options,
    }
    dump_yaml(catalog, args.out)
    print(f"wrote {args.out}: {workload}, {len(options)} options, "
          f"{sum(o['fit'] for o in options)} fit")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
