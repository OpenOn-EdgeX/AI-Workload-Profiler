#!/usr/bin/env python3
"""연세대 프로파일링 gRPC 서버 (onedgex.profile.v1.ProfileService).

    conda activate edge
    python src/profile_service/server.py --port 50051

Profile: 1-1 요청 -> 그래프 분석 -> 1-2 응답. 분석할 수 없는 요청도 gRPC OK 로
돌려주고 status="failed", error=<사유> 로 알린다.
partition_predictions 는 아직 비어 있다 (성균관대 연동 단계에서 채움).
"""
from __future__ import annotations

import argparse
import os
import threading
from concurrent import futures
from datetime import datetime
from pathlib import Path

import grpc

import onedgex_profile_pb2 as pb
import onedgex_profile_pb2_grpc as pb_grpc
from graph_profile import ProfileError, resource_profile
from profile_store import ProfileStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / "outputs" / "profile_store" / "profiles.jsonl"


class ProfileService(pb_grpc.ProfileServiceServicer):
    def __init__(self, store: ProfileStore):
        self.store = store
        # onnx_analyzer 의 export / 캐시는 동시 실행을 가정하지 않는다
        self._analysis_lock = threading.Lock()

    def Profile(self, request: pb.ProfileRequest, context) -> pb.ProfileResponse:
        workload = request.workload
        response = pb.ProfileResponse(
            request_id=request.request_id,
            request_type=request.request_type,
            model_id=request.model_id,
            model_version=request.model_version,
            model_type=request.model_type,
            workload_id=workload.workload_id,
        )
        model_uri = request.model_uri if request.HasField("model_uri") else None
        runtime = workload.runtime if workload.HasField("runtime") else None
        optimizer = workload.optimizer if workload.HasField("optimizer") else None
        conditions = {
            "model_id": request.model_id,
            "model_version": request.model_version,
            "model_uri": model_uri,
            "model_type": request.model_type,
            "kind": workload.kind,
            "input_shape": list(workload.input_shape),
            "precision": workload.precision,
            "runtime": runtime,
            "optimizer": optimizer,
        }
        try:
            if request.request_type != "profile":
                raise ProfileError(f"request_type={request.request_type}: 이 RPC 는 profile 만 받음")
            if not workload.workload_id:
                raise ProfileError("workload.workload_id 가 비어 있음")
            with self._analysis_lock:
                profile = resource_profile(
                    model_id=request.model_id,
                    model_type=request.model_type,
                    model_uri=model_uri,
                    kind=workload.kind,
                    input_shape=list(workload.input_shape),
                    precision=workload.precision,
                    runtime=runtime,
                    optimizer=optimizer,
                )
        except ProfileError as exc:
            response.status = "failed"
            response.error = str(exc)
            response.created_at = datetime.now().astimezone().isoformat(timespec="seconds")
            return response

        entry = self.store.record(workload.workload_id, conditions, profile)
        memory = profile["memory_breakdown_gib"]
        breakdown = pb.MemoryBreakdownGib(model=memory["model"], runtime_data=memory["runtime_data"],
                                          train_state=memory["train_state"])
        if memory["other"] is not None:
            breakdown.other = memory["other"]
        response.profile.resource_profile.CopyFrom(pb.ResourceProfile(
            required_memory_gib=profile["required_memory_gib"],
            memory_breakdown_gib=breakdown,
            flops_per_request=profile["flops_per_request"],
            device_type=profile["device_type"],
        ))
        response.profile_id = entry["profile_id"]
        response.profile_version = entry["profile_version"]
        response.created_at = entry["created_at"]
        response.status = "ok"
        return response


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--store", default=os.environ.get("ONEDGEX_PROFILE_STORE", str(DEFAULT_STORE)),
                    help="결과 저장소 JSONL (기본: outputs/profile_store/profiles.jsonl)")
    args = ap.parse_args()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.workers))
    pb_grpc.add_ProfileServiceServicer_to_server(ProfileService(ProfileStore(args.store)), server)
    server.add_insecure_port(f"[::]:{args.port}")
    server.start()
    print(f"ProfileService on :{args.port}, store {args.store}", flush=True)
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
