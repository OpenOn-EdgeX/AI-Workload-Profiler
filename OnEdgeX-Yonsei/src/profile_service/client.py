#!/usr/bin/env python3
"""요청 JSON 을 ProfileService 로 보내고 응답을 JSON 으로 출력한다.

request_type 이 "profile" 이면 1-1 -> 1-2 (Profile), 없으면 2-1 -> 2-2 (Sample).

    python src/profile_service/client.py src/profile_service/examples/resnet50_infer1.json
    python src/profile_service/client.py src/profile_service/examples/resnet50_sample1.json -o sample.json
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
    ap.add_argument("-o", "--output", help="응답 JSON 파일 (기본: 표준 출력)")
    args = ap.parse_args()

    with open(args.request, encoding="utf-8") as f:
        body = json.load(f)
    sample = "request_type" not in body
    request = json_format.ParseDict(body, pb.SampleRequest() if sample else pb.ProfileRequest())
    options = [("grpc.max_receive_message_length", 512 * 1024 * 1024)]
    with grpc.insecure_channel(args.target, options=options) as channel:
        stub = pb_grpc.ProfileServiceStub(channel)
        response = (stub.Sample if sample else stub.Profile)(request, timeout=args.timeout)
    out = json_format.MessageToDict(response, preserving_proto_field_name=True,
                                    always_print_fields_with_no_presence=True)
    # proto3 JSON 은 int64 를 문자열로 쓴다 -> 명세 예시대로 정수로
    resource = (out.get("profile") or {}).get("resource_profile") or {}
    for key in ("required_memory_mb", "flops_per_request"):
        if key in resource:
            resource[key] = int(resource[key])
    # optional 필드가 비어 있으면 명세대로 null 로 보인다
    for row in (out.get("profile") or {}).get("partition_predictions", []):
        for key in ("latency_p95", "ttft_p95", "tpot_p95"):
            row.setdefault(key, None)
    if sample:
        rows = out.get("sample") or {}
        for key in ("gpu_raw", "npu_raw"):   # 고르지 않은 장치의 목록은 빼서 명세대로 하나만
            if not rows.get(key):
                rows.pop(key, None)
        int_fields = {"gpu_raw": ("dev", "stream", "pid", "t"),
                      "npu_raw": ("t0", "t", "chip", "pid", "cyc", "task", "hz"),
                      "timeline": ("t_ns", "pid", "tid", "stream", "bytes")}
        for key, fields in int_fields.items():
            for row in rows.get(key, []):
                for field in fields:
                    if row.get(field) is not None:
                        row[field] = int(row[field])
                if key == "npu_raw":
                    row["pe"] = [int(v) for v in row.get("pe", [])]
                if key == "timeline":
                    for field in ("tid", "stream", "bytes", "py_stack"):
                        row.setdefault(field, None)
    text = json.dumps(out, ensure_ascii=False, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(text + "\n")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
