#!/usr/bin/env python3
"""1-1 요청 JSON 을 ProfileService 로 보내고 1-2 응답을 JSON 으로 출력한다.

    python src/profile_service/client.py src/profile_service/examples/resnet50_infer1.json
    python src/profile_service/client.py req.json --target edge-01:50051
"""
from __future__ import annotations

import argparse
import json

import grpc
from google.protobuf import json_format

import onedgex_profile_pb2 as pb
import onedgex_profile_pb2_grpc as pb_grpc


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("request", help="1-1 요청 JSON 파일")
    ap.add_argument("--target", default="localhost:50051")
    ap.add_argument("--timeout", type=float, default=3600.0, help="초 (LLM ONNX export 를 기다릴 수 있음)")
    args = ap.parse_args()

    with open(args.request, encoding="utf-8") as f:
        request = json_format.ParseDict(json.load(f), pb.ProfileRequest())
    with grpc.insecure_channel(args.target) as channel:
        response = pb_grpc.ProfileServiceStub(channel).Profile(request, timeout=args.timeout)
    out = json_format.MessageToDict(response, preserving_proto_field_name=True,
                                    always_print_fields_with_no_presence=True)
    # optional 필드가 비어 있으면 명세대로 null 로 보인다
    for key in ("profile_id", "profile_version", "error", "profile"):
        out.setdefault(key, None)
    profile = out["profile"] or {}
    other = (profile.get("resource_profile") or {}).get("memory_breakdown_mb")
    if other is not None:
        other.setdefault("other", None)
    for row in profile.get("partition_predictions", []):
        for key in ("latency_p95", "ttft_p95", "tpot_p95"):
            row.setdefault(key, None)
    print(json.dumps(out, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
