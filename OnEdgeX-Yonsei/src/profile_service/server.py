#!/usr/bin/env python3
"""연세대 프로파일링 gRPC 서버 (onedgex.profile.v1.ProfileService).

    conda activate edge
    python src/profile_service/server.py --port 50051

Profile: 1-1 요청 -> 그래프 분석 -> 1-2 응답 (필드는 명세 v5 표 그대로). 분석할 수 없는
요청은 gRPC INVALID_ARGUMENT 와 사유 메시지로 돌려준다 (명세에 status / error 필드가 없음).
partition_predictions 는 SliceWise(성균관대) A100 MIG 실측 카탈로그에서 요청 배치의 행만
가져온다 (partition_predictions.py). 카탈로그에 없는 모델 · 입력 형태 · TRAIN 이면 빈 배열.

Sample: 2-1 요청 -> 2-2 응답. 샘플링은 xpu_perf 다: 워크로드 파드를
XPUPERF_OUT=<--sample-root>/<workload_id> 로 xpuperf 아래에서 돌린 기록을 `xpuperf export`
로 명세 v6 의 raw_sample (CPU · GPU · NPU 행 한 목록) 로 바꿔 돌려준다. 기록이 없으면 NOT_FOUND.
plans (민감도 & 성능 향상 예측)는 아직 빈 배열.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import tempfile
import threading
from concurrent import futures
from pathlib import Path

import grpc
from google.protobuf import json_format

import onedgex_profile_pb2 as pb
import onedgex_profile_pb2_grpc as pb_grpc
from graph_profile import ProfileError, resource_profile
from partition_predictions import partition_predictions
from profile_store import ProfileStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / "outputs" / "profile_store" / "profiles.jsonl"
DEFAULT_SAMPLE_ROOT = ROOT / "outputs" / "samples"
DEFAULT_XPUPERF = Path.home() / "Edge" / "xpu_perf" / "bin" / "xpuperf"
# 2-2 응답은 raw_sample 행이 수만 개라 gRPC 기본 4 MB 를 넘는다
MAX_MESSAGE_BYTES = 512 * 1024 * 1024


class ProfileService(pb_grpc.ProfileServiceServicer):
    def __init__(self, store: ProfileStore, sample_root: Path = DEFAULT_SAMPLE_ROOT,
                 xpuperf: Path = DEFAULT_XPUPERF):
        self.store = store
        self.sample_root, self.xpuperf = Path(sample_root), Path(xpuperf)
        # onnx_analyzer 의 export / 캐시는 동시 실행을 가정하지 않는다
        self._analysis_lock = threading.Lock()

    def Profile(self, request: pb.ProfileRequest, context) -> pb.ProfileResponse:
        workload = request.workload
        input_shape = list(workload.input_shape)
        try:
            if request.request_type != "profile":
                raise ProfileError(f"request_type={request.request_type}: 이 RPC 는 profile 만 받음")
            if not workload.workload_id:
                raise ProfileError("workload.workload_id 가 비어 있음")
            with self._analysis_lock:
                profile = resource_profile(model_id=request.model_id, model_type=request.model_type,
                                           kind=workload.kind, input_shape=input_shape,
                                           precision=workload.precision)
        except ProfileError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

        predictions = []
        if workload.kind == "INFER":
            predictions = partition_predictions(request.model_id, request.model_type, input_shape,
                                                batches=[input_shape[0]])
        # 저장소는 내부용 (위즈온텍 YR-2 / YR-3 조회, 성균관대 요청의 profile_version)
        self.store.record(workload.workload_id,
                          {"model_id": request.model_id, "model_type": request.model_type,
                           "kind": workload.kind, "input_shape": input_shape,
                           "precision": workload.precision},
                          {"resource_profile": profile, "partition_predictions": predictions})

        response = pb.ProfileResponse(request_id=request.request_id, request_type=request.request_type,
                                      model_id=request.model_id, model_type=request.model_type)
        response.profile.resource_profile.CopyFrom(pb.ResourceProfile(**profile))
        for row in predictions:
            prediction = response.profile.partition_predictions.add(
                device_model=row["device_model"], partition=row["partition"],
                partition_size_mb=row["partition_size_mb"], batchsize=row["batchsize"],
                throughput_per_sec=row["throughput_per_sec"], method=row["method"])
            for field in ("latency_p95", "ttft_p95", "tpot_p95"):
                if row[field] is not None:
                    setattr(prediction, field, row[field])
        return response


    def Sample(self, request: pb.SampleRequest, context) -> pb.SampleResponse:
        workload_id = request.workload.workload_id
        if not workload_id or "/" in workload_id or workload_id.startswith("."):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"workload.workload_id 가 잘못됨: {workload_id!r}")
        recording = self.sample_root / workload_id
        if not recording.is_dir():
            context.abort(grpc.StatusCode.NOT_FOUND, f"샘플링 기록 없음: {recording}")
        with tempfile.NamedTemporaryFile(suffix=".json") as out:
            proc = subprocess.run([str(self.xpuperf), "export", "-i", str(recording), "-o", out.name],
                                  capture_output=True, text=True)
            if proc.returncode != 0:
                tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
                context.abort(grpc.StatusCode.INTERNAL, f"xpuperf export 실패: {tail[0]}")
            exported = json.load(open(out.name))
        response = pb.SampleResponse(request_id=request.request_id, model_id=request.model_id,
                                     model_type=request.model_type)
        json_format.ParseDict({"raw_sample": exported["raw_sample"]}, response)
        return response


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--store", default=os.environ.get("ONEDGEX_PROFILE_STORE", str(DEFAULT_STORE)),
                    help="결과 저장소 JSONL (기본: outputs/profile_store/profiles.jsonl)")
    ap.add_argument("--sample-root", default=os.environ.get("ONEDGEX_SAMPLE_ROOT", str(DEFAULT_SAMPLE_ROOT)),
                    help="xpu_perf 기록 루트, 워크로드마다 <루트>/<workload_id> (기본: outputs/samples)")
    ap.add_argument("--xpuperf", default=str(DEFAULT_XPUPERF), help="xpuperf 실행 파일")
    args = ap.parse_args()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.workers),
                         options=[("grpc.max_send_message_length", MAX_MESSAGE_BYTES),
                                  ("grpc.max_receive_message_length", MAX_MESSAGE_BYTES)])
    service = ProfileService(ProfileStore(args.store), args.sample_root, args.xpuperf)
    pb_grpc.add_ProfileServiceServicer_to_server(service, server)
    server.add_insecure_port(f"[::]:{args.port}")
    server.start()
    print(f"ProfileService on :{args.port}, store {args.store}", flush=True)
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
