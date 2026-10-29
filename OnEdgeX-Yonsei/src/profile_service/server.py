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
plans = 성균관대 1-2 계획안 (SliceWise planner, GPU MIG): 그 워크로드에 대해 받아 둔 <runtime>/skku/<workload_id>/response.json
그대로. 성균관대 계획이 없는 워크로드 (NPU 실행 등) 는 빈 배열. 결과는 <--coz-dir>/<request_id>.coz (+ .meta.json) 에 남는다.

위즈온텍 (--http-port): YR-1 GET /models, YR-2 GET /profiles?model_id=, YR-3 GET /profiles/{request_id}/coz
(2-2 와 같은 coz). YR-1 / YR-2 는 저장소에 있는 결과만 돌려준다.
"""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from concurrent import futures
from datetime import datetime
from functools import wraps
from pathlib import Path

import grpc
from google.protobuf import json_format

import onedgex_profile_pb2 as pb
import onedgex_profile_pb2_grpc as pb_grpc
from coz_request import request_coz
from graph_profile import ProfileError, resource_profile
from partition_predictions import partition_predictions
from profile_store import ProfileStore

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORE = ROOT / "outputs" / "profile_store" / "profiles.jsonl"
RUNTIME = Path(os.environ.get("ONEDGEX_RUNTIME", ROOT / "outputs"))   # 요청마다 생기는 데이터 (pod_requests.py 와 같음)
DEFAULT_SAMPLE_ROOT = RUNTIME / "samples"
DEFAULT_COZ_DIR = RUNTIME / "coz"
SKKU_DIR = RUNTIME / "skku"   # 성균관대 1-2 응답 <workload_id>/response.json (web/pipeline.py slicewise_plan 이 남김)
GRPC_LOG = RUNTIME / "grpc_log.jsonl"   # 받은 요청 · 보낸 응답 (gRPC 상태 포함) 한 줄씩: 웹 /api 화면이 보여 준다
_log_lock = threading.Lock()


def _logged(rpc):
    """RPC 하나를 GRPC_LOG 에 남긴다: 시각, 보낸 쪽, 요청, 응답 또는 gRPC 오류 코드 · 사유, 처리 시간."""
    to_dict = lambda m: json_format.MessageToDict(m, preserving_proto_field_name=True)  # noqa: E731

    @wraps(rpc)
    def wrap(self, request, context):
        rec = {"at": datetime.now().astimezone().isoformat(timespec="milliseconds"), "rpc": rpc.__name__,
               "peer": context.peer(), "request": to_dict(request)}
        t0 = time.time()
        try:
            response = rpc(self, request, context)
            rec.update(status="OK", response=to_dict(response))
            return response
        except Exception as exc:
            code = context.code() if hasattr(context, "code") else None
            details = context.details() if hasattr(context, "details") else None
            if isinstance(details, bytes):   # grpcio 는 abort 사유를 bytes 로 들고 있음
                details = details.decode("utf-8", "replace")
            rec.update(status=getattr(code, "name", None) or type(exc).__name__, details=details or str(exc))
            raise
        finally:
            rec["ms"] = round((time.time() - t0) * 1000, 1)
            with _log_lock:
                GRPC_LOG.parent.mkdir(parents=True, exist_ok=True)
                with GRPC_LOG.open("a", encoding="utf-8") as f:
                    f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return wrap


class ProfileService(pb_grpc.ProfileServiceServicer):
    def __init__(self, store: ProfileStore, sample_root: Path = DEFAULT_SAMPLE_ROOT,
                 coz_dir: Path = DEFAULT_COZ_DIR):
        self.store = store
        self.sample_root = Path(sample_root)
        self.coz_dir = Path(coz_dir)
        # onnx_analyzer 의 export / 캐시는 동시 실행을 가정하지 않는다
        self._analysis_lock = threading.Lock()

    @_logged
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


    @_logged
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
        coz_path.write_text(coz, encoding="utf-8")
        meta_path.write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
        response = pb.SampleResponse(**meta, coz=coz)
        for plan in _skku_plans(workload_id):
            p = response.plans.add(plan_id=plan["plan_id"], slo=bool(plan["slo"]),
                                   reconfig_required=bool(plan["reconfig_required"]),
                                   expected_throughput_per_sec=float(plan["expected_throughput_per_sec"] or 0))
            if plan.get("expected_latency_p95") is not None:
                p.expected_latency_p95 = float(plan["expected_latency_p95"])
            for x in plan["placements"]:
                q = p.placements.add(node=x["node"], device=x["device"], partition=x["partition"],
                                     partition_size_gib=int(x["partition_size_gib"] or 0), batchsize=int(x["batchsize"]))
                if x.get("slot") is not None:
                    q.slot = int(x["slot"])
        return response


def _skku_plans(workload_id: str) -> list:
    """그 워크로드의 성균관대 1-2 plans (없으면 빈 배열)."""
    path = SKKU_DIR / workload_id / "response.json"
    return json.loads(path.read_text(encoding="utf-8")).get("plans", []) if path.is_file() else []


def _coz_paths(coz_dir: Path, request_id: str) -> tuple[Path, Path]:
    stem = request_id.replace("/", "_")
    return coz_dir / f"{stem}.coz", coz_dir / f"{stem}.meta.json"


def wizontech_models(store: ProfileStore) -> dict:
    """YR-1 응답: 결과가 저장된 모델 목록."""
    return {"items": [{"model_id": m} for m in sorted({e["conditions"]["model_id"] for e in store._entries()})]}


def wizontech_profiles(store: ProfileStore, model_id: str) -> dict:
    """YR-2 응답: 그 모델의 결과를 분석 조건마다 1 건 (조건별 최신). 저장된 결과만, 새로 분석하지 않는다."""
    latest: dict = {}
    for e in store._entries():
        c = e["conditions"]
        if c["model_id"] == model_id:
            key = (c["kind"], c["precision"], tuple(c["input_shape"]))
            if key not in latest or e["created_at"] >= latest[key]["created_at"]:
                latest[key] = e
    items = []
    for (kind, precision, shape), e in sorted(latest.items()):
        rp = e["profile"]["resource_profile"]
        mib = rp["required_memory_mb"]
        items.append({
            "profile_id": e["profile_id"],
            # 그래프 분석은 GPU 실행 모델 (torch) 기준
            "condition": f"{'추론' if kind == 'INFER' else '학습'} / GPU / {precision.upper()} / "
                         f"batch {shape[0]} / 입력 {json.dumps(list(shape), separators=(',', ':'))}",
            "summary": {
                "flops_g": round(rp["flops_per_request"] / 1e9, 3),
                "memory_mb": round(mib * 2 ** 20 / 1e6, 2),
                "note": f"배치 전체 연산량. 메모리는 그래프 분석 필요 메모리 합계({mib / 1024:.2f} GiB)를 "
                        f"MB(10^6 bytes)로 환산.",
            },
            "created_at": e["created_at"],
        })
    return {"items": items}


def serve_wizontech(port: int, coz_dir: Path, store: ProfileStore) -> None:
    """위즈온텍 HTTP (명세 v8 위즈온텍 ↔ 연세대, URL 로 요청 구분):
      YR-1  GET /models                        -> {items: [{model_id}]}
      YR-2  GET /profiles?model_id=<id>        -> {items: [{profile_id, condition, summary, created_at}]}
      YR-3  GET /profiles/{request_id}/coz     -> {request_id, model_id, model_type, coz} (2-2 와 같은 coz)
    YR-3 은 저장된 .coz 원본과 .meta.json 을 합쳐 보낸다. 없는 request_id 는 404."""
    from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
    from urllib.parse import parse_qs, unquote, urlsplit

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self):
            url = urlsplit(self.path)
            parts = [unquote(p) for p in url.path.strip("/").split("/")]
            if parts == ["models"]:
                return self._json(200, wizontech_models(store))
            if parts == ["profiles"]:
                model_id = (parse_qs(url.query).get("model_id") or [""])[0]
                if not model_id:
                    return self._json(400, {"error": "GET /profiles?model_id=<model_id>"})
                return self._json(200, wizontech_profiles(store, model_id))
            if len(parts) == 3 and parts[0] == "profiles" and parts[2] == "coz":
                coz_path, meta_path = _coz_paths(coz_dir, parts[1])
                if not coz_path.is_file():
                    return self._json(404, {"error": f"없는 request_id: {parts[1]}"})
                return self._json(200, {**json.loads(meta_path.read_text(encoding="utf-8")),
                                        "coz": coz_path.read_text(encoding="utf-8")})
            self._json(404, {"error": "GET /models | /profiles?model_id= | /profiles/{request_id}/coz"})

        def _json(self, code, body):
            self._send(code, json.dumps(body, ensure_ascii=False, indent=2).encode())

        def _send(self, code, data):
            self.send_response(code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    ThreadingHTTPServer.request_queue_size = 128
    httpd = ThreadingHTTPServer(("", port), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    print(f"위즈온텍 HTTP (YR-1 / YR-2 / YR-3) on :{port}, coz {coz_dir}", flush=True)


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
                    help="위즈온텍 HTTP: YR-1 /models, YR-2 /profiles?model_id=, YR-3 /profiles/{request_id}/coz (없으면 끔)")
    args = ap.parse_args()

    server = grpc.server(futures.ThreadPoolExecutor(max_workers=args.workers))
    service = ProfileService(ProfileStore(args.store), args.sample_root, args.coz_dir)
    if args.http_port:
        serve_wizontech(args.http_port, Path(args.coz_dir), service.store)
    pb_grpc.add_ProfileServiceServicer_to_server(service, server)
    server.add_insecure_port(f"[::]:{args.port}")
    server.start()
    print(f"ProfileService on :{args.port}, store {args.store}", flush=True)
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
