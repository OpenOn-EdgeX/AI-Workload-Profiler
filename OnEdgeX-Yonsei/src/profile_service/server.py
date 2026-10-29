#!/usr/bin/env python3
"""연세대 프로파일링 gRPC 서버 (onedgex.profile.v1.ProfileService).

    conda activate edge
    python src/profile_service/server.py --port 50051

Profile: 1-1 요청 -> 그래프 분석 -> 1-2 응답 (필드는 명세 v5 표 그대로). 분석할 수 없는
요청은 gRPC INVALID_ARGUMENT 와 사유 메시지로 돌려준다 (명세에 status / error 필드가 없음).
partition_predictions 는 SliceWise(성균관대) A100 MIG 실측 카탈로그에서 요청 배치의 행만
가져온다 (partition_predictions.py). 카탈로그에 없는 모델 · 입력 형태 · TRAIN 이면 빈 배열.

Sample: 2-1 요청 -> 2-2 응답 {request_id, model_id, model_type, coz, plans}. coz = 이 요청의 COZ 파일
(coz_request.py): 워크로드 파드를 XPUPERF_OUT=<--sample-root>/<workload_id> 로 xpuperf 아래에서 돌린
기록으로 "자원을 더 주면 이 요청이 얼마나 빨라지나" 를 만든다. 기록이 없으면 NOT_FOUND.
plans (민감도 & 성능 향상 예측)는 아직 빈 배열. 결과는 <--coz-dir>/<request_id>.coz (+ .meta.json) 에 남는다.

YR-3 (위즈온텍, --http-port): GET /profiles/{request_id}/coz -> 그 JSON (2-2 와 같은 coz). 없으면 404.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
from concurrent import futures
from pathlib import Path

import grpc

import onedgex_profile_pb2 as pb
import onedgex_profile_pb2_grpc as pb_grpc
from coz_request import coz_text, read_coz, request_coz
from graph_profile import ProfileError, resource_profile
from partition_predictions import partition_predictions
from profile_store import ProfileStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / "outputs" / "profile_store" / "profiles.jsonl"
DEFAULT_SAMPLE_ROOT = ROOT / "outputs" / "samples"
DEFAULT_COZ_DIR = ROOT / "outputs" / "coz"


class ProfileService(pb_grpc.ProfileServiceServicer):
    def __init__(self, store: ProfileStore, sample_root: Path = DEFAULT_SAMPLE_ROOT,
                 coz_dir: Path = DEFAULT_COZ_DIR):
        self.store = store
        self.sample_root = Path(sample_root)
        self.coz_dir = Path(coz_dir)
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
                partition_size_mb=int(row["partition_size_mb"]), batchsize=row["batchsize"],
                throughput_per_sec=row["throughput_per_sec"])
            if row["latency_p95"] is not None:
                prediction.latency_p95 = row["latency_p95"]
        return response


    def Sample(self, request: pb.SampleRequest, context) -> pb.SampleResponse:
        workload_id = request.workload.workload_id
        if not workload_id or "/" in workload_id or workload_id.startswith("."):
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"workload.workload_id 가 잘못됨: {workload_id!r}")
        recording = self.sample_root / workload_id
        if not recording.is_dir():
            context.abort(grpc.StatusCode.NOT_FOUND, f"샘플링 기록 없음: {recording}")
        try:
            coz = request_coz(recording, request.request_id)
        except ValueError as exc:
            context.abort(grpc.StatusCode.NOT_FOUND, str(exc))
        # 저장 = COZ 원본 <request_id>.coz (뷰어에 그대로 올리는 파일) + 모델 정보 <request_id>.meta.json.
        # COZ 뷰어는 모르는 줄이 있으면 Invalid Profile 이라 모델 정보는 .coz 에 넣지 않는다
        meta = {"request_id": request.request_id, "model_id": request.model_id,
                "model_type": request.model_type}
        coz_path, meta_path = _coz_paths(self.coz_dir, request.request_id)
        self.coz_dir.mkdir(parents=True, exist_ok=True)
        coz_path.write_text(coz_text(coz), encoding="utf-8")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        return pb.SampleResponse(**meta, coz=[pb.CozRecord(**r) for r in coz])


def _coz_paths(coz_dir: Path, request_id: str) -> tuple[Path, Path]:
    stem = request_id.replace("/", "_")
    return coz_dir / f"{stem}.coz", coz_dir / f"{stem}.meta.json"


def serve_yr3(port: int, coz_dir: Path) -> None:
    """위즈온텍 YR-3: GET /profiles/{request_id}/coz -> 2-2 와 같은 {request_id, model_id, model_type, coz}.
    저장된 .coz 원본과 .meta.json 을 합쳐 명세 3-2 JSON 으로 보낸다."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import unquote

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            parts = self.path.split("?")[0].strip("/").split("/")
            if len(parts) != 3 or parts[0] != "profiles" or parts[2] != "coz":
                return self._send(404, b'{"error": "GET /profiles/{request_id}/coz"}')
            coz_path, meta_path = _coz_paths(coz_dir, unquote(parts[1]))
            if not coz_path.is_file():
                return self._send(404, json.dumps({"error": f"없는 request_id: {unquote(parts[1])}"},
                                                  ensure_ascii=False).encode())
            body = {**json.loads(meta_path.read_text(encoding="utf-8")),
                    "coz": read_coz(coz_path.read_text(encoding="utf-8"))}
            self._send(200, json.dumps(body, ensure_ascii=False, indent=2).encode())

        def _send(self, code, data):
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = ThreadingHTTPServer(("", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"YR-3 HTTP on :{port}, coz {coz_dir}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--store", default=os.environ.get("ONEDGEX_PROFILE_STORE", str(DEFAULT_STORE)),
                    help="결과 저장소 JSONL (기본: outputs/profile_store/profiles.jsonl)")
    ap.add_argument("--sample-root", default=os.environ.get("ONEDGEX_SAMPLE_ROOT", str(DEFAULT_SAMPLE_ROOT)),
                    help="xpu_perf 기록 루트, 워크로드마다 <루트>/<workload_id> (기본: outputs/samples)")
    ap.add_argument("--coz-dir", default=os.environ.get("ONEDGEX_COZ_DIR", str(DEFAULT_COZ_DIR)),
                    help="request_id 마다 <dir>/<request_id>.coz + .meta.json (기본: outputs/coz)")
    ap.add_argument("--http-port", type=int, default=None,
                    help="위즈온텍 YR-3 HTTP (GET /profiles/{request_id}/coz), 없으면 끔")
    args = ap.parse_args()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.workers))
    service = ProfileService(ProfileStore(args.store), args.sample_root, args.coz_dir)
    if args.http_port:
        serve_yr3(args.http_port, Path(args.coz_dir))
    pb_grpc.add_ProfileServiceServicer_to_server(service, server)
    server.add_insecure_port(f"[::]:{args.port}")
    server.start()
    print(f"ProfileService on :{args.port}, store {args.store}", flush=True)
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
