#!/usr/bin/env python3
"""통합 화면 데모 (KETI 9월 deck 의 위즈온텍 통합 화면을 localhost 웹으로).

연세대가 맡은 칸은 실제 서비스에 붙어 있다:
  1-1 -> 1-2   gRPC Profile  (server.py)     필요 메모리 · 연산량 · 파티션별 예측
  2-1 -> 2-2   gRPC Sample   (server.py)     요청 단위 COZ (xpu_perf 샘플링 + coupled replay)
  3-1 -> 3-2   HTTP YR-3     (server.py --http-port)
  COZ 그래프   plasma-umass/coz 뷰어를 고치지 않고 그대로 띄우고 3-2 의 coz 를 넘긴다
k8s 워크로드 파드(scripts/k8s/pod_requests.py)가 보낸 요청도 고를 수 있다 (/api/workloads).
나머지 기관 칸(성균관대 계획안, KETI 승인, 위즈온텍 실측)은 deck 의 설계 예시 값이다.

    python src/profile_service/server.py --port 50051 --http-port 8061 &
    python src/profile_service/web/app.py --port 8090      # http://localhost:8090
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import sys
import threading
import time
import urllib.error
import urllib.request
from datetime import datetime
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import quote, unquote

HERE = Path(__file__).resolve().parent
SERVICE = HERE.parent
ROOT = SERVICE.parents[1]
sys.path.insert(0, str(SERVICE))

import grpc  # noqa: E402

import client  # noqa: E402  send() = client.py 와 같은 요청 · 응답 변환
import graph_profile  # noqa: E402
import pipeline  # noqa: E402  웹 실제 실행 (이미지 -> KETI · 연세대 · 성균관대 -> k8s 파드)
from profile_store import ProfileStore  # noqa: E402

EXAMPLES = SERVICE / "examples"


class Scenario:
    """추론1 (resnet50) 한 건: 1-1 / 2-1 을 보내고 YR-3 로 3-2 를 받는다. 마지막 결과를 들고 있다."""

    def __init__(self, grpc_target: str, yr3_url: str, store: ProfileStore, pod_results: Path):
        self.grpc_target, self.yr3_url, self.store = grpc_target, yr3_url.rstrip("/"), store
        self.pod_results = pod_results
        self.sample_root = pipeline.pod_requests.RUNTIME / "samples"   # server.py --sample-root 기본값과 같은 곳
        self.profile_request = json.loads((EXAMPLES / "resnet50_infer1.json").read_text())
        self.sample_request = json.loads((EXAMPLES / "resnet50_sample1.json").read_text())
        self.result: dict | None = None
        self.calls: dict[str, dict] = {}     # 연동별 마지막 호출 (데이터 연결 화면)
        self._lock = threading.Lock()

    def _call(self, name: str, fn):
        t0 = time.time()
        try:
            out = fn()
            self.calls[name] = {"ok": True, "at": _now(), "ms": round((time.time() - t0) * 1000)}
            return out
        except Exception as exc:  # 화면에 사유를 그대로 보인다
            self.calls[name] = {"ok": False, "at": _now(), "ms": round((time.time() - t0) * 1000),
                                "error": _reason(exc)}
            raise

    def yr3(self, request_id: str) -> dict:
        with urllib.request.urlopen(f"{self.yr3_url}/profiles/{quote(request_id)}/coz", timeout=10) as r:
            return json.loads(r.read())

    def run(self) -> dict:
        with self._lock:
            out = {"requests": {"1-1": self.profile_request, "2-1": self.sample_request},
                   "responses": {}, "errors": {}}
            for name, fn in (
                ("1-2", lambda: client.send(self.profile_request, self.grpc_target, 600)),
                ("2-2", lambda: client.send(self.sample_request, self.grpc_target, 600)),
                ("3-2", lambda: self.yr3(self.sample_request["request_id"])),
            ):
                try:
                    out["responses"][name] = self._call(name, fn)
                except Exception as exc:
                    out["errors"][name] = _reason(exc)
            self._fill(out, self.profile_request)
            out["ran_at"] = _now()
            self.result = out
            return out

    _cache: dict = {}

    def _analysis(self, what: str, profile_request: dict, device: str = ""):
        """그래프 분석 결과는 입력 조건이 같으면 같으므로 한 번만 계산 (워크로드를 고를 때 바로 바뀌게)."""
        w = profile_request["workload"]
        key = (what, profile_request["model_id"], profile_request["model_type"], w["kind"],
               tuple(w["input_shape"]), w["precision"], device)
        if key not in self._cache:
            args = dict(model_id=profile_request["model_id"], model_type=profile_request["model_type"],
                        input_shape=w["input_shape"], precision=w["precision"])
            self._cache[key] = (graph_profile.memory_parts(kind=w["kind"], **args)["memory_mib"] if what == "memory"
                                else graph_profile.partition_times(device=device, **args))
        return self._cache[key]

    def _fill(self, out: dict, profile_request: dict) -> None:
        """메모리 구성 (graph_profile.memory_parts) + 저장된 프로파일 (YR-2 저장소)."""
        w = profile_request["workload"]
        try:
            out["memory_mib"] = self._analysis("memory", profile_request)
        except Exception as exc:
            out["errors"]["memory"] = _reason(exc)
        out["stored"] = self.store.latest(w["workload_id"])
        out["measured"] = measured(self.sample_root / w["workload_id"])
        # 파티션별 예상 실행 시간 (그래프 분석 x 자원 스펙 매핑): NPU 파드 = RNGD PE, 그 외 = PRO 6000 MIG
        device = "RNGD" if out.get("device") == "npu" else "PRO6000"
        try:
            out["partition_times"] = self._analysis("times", profile_request, device)
        except Exception as exc:
            out["errors"]["partition_times"] = _reason(exc)

    def workloads(self) -> list[dict]:
        """k8s 워크로드 파드가 보낸 요청 (scripts/k8s/pod_requests.py -> <pod-results>/<workload_id>.json)."""
        items = [{"id": "infer1", "source": "web", "device": "—", "partition": None, "pod": None,
                  "model_id": self.profile_request["model_id"], "sent_at": (self.result or {}).get("ran_at")}]
        for f in sorted(p for p in self.pod_results.glob("*.json") if not p.name.endswith(".run.json")):
            d = json.loads(f.read_text())
            items.append({"id": d["workload_id"], "source": "pod", "device": d["device"],
                          "partition": d.get("partition"), "pod": d.get("pod"), "sent_at": d.get("sent_at"),
                          "run": d.get("run"), "model_id": d["requests"]["1-1"]["model_id"],
                          "image": d.get("image"), "top5": d.get("top5"), "plan": d.get("plan"),
                          "errors": d.get("errors") or {}})
        return items

    def run_partial(self, run) -> dict:
        """실행 중인 실제 실행 요청: 지금까지 끝난 단계의 값만 (안 끝난 단계는 없음 -> 화면엔 "—")."""
        st = {x["key"]: x for x in run.steps}
        done = lambda k: st[k]["status"] == "done"  # noqa: E731
        req11 = run.req11
        out = {"requests": {"1-1": req11, "2-1": {k: v for k, v in req11.items() if k != "request_type"}} if req11 else {},
               "responses": {}, "errors": {}, "ran_at": None, "device": run.device, "in_progress": True,
               "pod": run.id if done("approve") else None,
               "partition": st["approve"]["detail"].get("partition") if done("approve") else None,
               "plan": st["skku_plan"]["detail"] if done("skku_plan") else None,
               "plan_request": st["skku_req"]["detail"] if done("skku_req") else None}
        if done("profile"):
            out["responses"]["1-2"] = st["profile"]["detail"]
            self._fill(out, req11)
        else:
            out["stored"] = None
        if run.error:
            out["errors"]["run"] = run.error
        return out

    def pod(self, workload_id: str) -> dict:
        """파드가 보낸 1-1 · 2-1 과 받은 1-2 · 2-2 (+ 지금 YR-3 로 받는 3-2) 를 run() 과 같은 꼴로."""
        d = json.loads((self.pod_results / f"{workload_id}.json").read_text())
        out = {"requests": d["requests"], "responses": dict(d["responses"]), "errors": dict(d["errors"]),
               "ran_at": d.get("sent_at"), "pod": d.get("pod"), "device": d["device"],
               "partition": d.get("partition"), "plan": d.get("plan"), "plan_request": d.get("plan_request"),
               "image": d.get("image"), "top5": d.get("top5")}
        if "1-2" not in out["responses"]:
            out["errors"].pop("1-2", None)
        if "2-2" in out["responses"]:
            try:
                out["responses"]["3-2"] = self.yr3(d["requests"]["2-1"]["request_id"])
            except Exception as exc:
                out["errors"]["3-2"] = _reason(exc)
        self._fill(out, d["requests"]["1-1"])
        return out

    def status(self) -> dict:
        try:
            grpc.channel_ready_future(grpc.insecure_channel(self.grpc_target)).result(timeout=1)
            grpc_ok = True
        except grpc.FutureTimeoutError:
            grpc_ok = False
        try:
            urllib.request.urlopen(f"{self.yr3_url}/profiles/-/coz", timeout=1)
            yr3_ok = True
        except urllib.error.HTTPError:
            yr3_ok = True        # 404 = 서버는 살아 있음
        except Exception:
            yr3_ok = False
        return {"checked_at": _now(), "grpc": {"target": self.grpc_target, "up": grpc_ok},
                "yr3": {"url": self.yr3_url, "up": yr3_ok}, "calls": self.calls}


def measured(recording: Path) -> dict:
    """워크로드 기록(xpu_perf)에서 잰 요청 1건의 연산량 · 메모리. 잴 수 없으면 None (화면엔 "—").

    NPU: <pid>.npu_graphs.jsonl = 컴파일된 그래프마다 컴파일러 summary 의 FLOPs (effective_mac_count)
         와 DRAM 계획 (io + weight + stack). 가장 큰 그래프 = 모델 한 번 실행.
    GPU / CPU: xpu_perf 기록에 FLOPs · 메모리 카운터가 없음.
    """
    graphs = [json.loads(line) for f in recording.glob("*.npu_graphs.jsonl") for line in f.open() if line.strip()]
    graphs = [g for g in graphs if g.get("flops")]
    if not graphs:
        return {"flops": None, "memory_mb": None, "source": None}
    g = max(graphs, key=lambda v: v["flops"])
    dram = sum(g.get(k, 0) for k in ("dram_io", "dram_weight", "dram_stack"))
    return {"flops": g["flops"], "memory_mb": dram / 2 ** 20 if dram else None,
            "source": "xpu_perf NPU 기록 (컴파일러 summary)"}


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def _reason(exc: Exception) -> str:
    if isinstance(exc, grpc.RpcError):
        return f"{exc.code().name}: {exc.details()}"
    return f"{type(exc).__name__}: {exc}"


def make_handler(scenario: Scenario, coz_viewer: Path, runner: "pipeline.Runner"):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"   # keep-alive: 폴링마다 새 연결을 열지 않음 (포트 포워딩 터널 부하)

        def do_GET(self):
            path = unquote(self.path.split("?")[0])
            if path in ("/", "/index.html"):
                return self._file(HERE / "index.html")
            if path == "/sample.jpg":
                return self._file(HERE / "sample.jpg")
            if path.startswith("/uploads/"):
                return self._file(pipeline.UPLOADS / path[len("/uploads/"):], root=pipeline.UPLOADS)
            if path == "/api/images":
                return self._json([r.view() for r in runner.runs.values()])
            if path.startswith("/api/image/"):
                r = runner.runs.get(path[len("/api/image/"):])
                return self._json(r.view()) if r else self._send(404, b"no such run", "text/plain")
            if path.startswith("/slides/"):
                return self._file(HERE / path.lstrip("/"))
            if path.startswith("/coz-viewer/"):
                return self._file(coz_viewer / path[len("/coz-viewer/"):], root=coz_viewer)
            if path == "/api/scenario":
                return self._json(scenario.result or scenario.run())
            if path == "/api":   # API 화면: gRPC 1-1 / 2-1 · 위즈온텍 YR-1~3 를 직접 보내 보고, 실제로 주고받은 기록을 본다
                return self._file(HERE / "api.html")
            if path == "/api/grpc-log":   # server.py 가 남긴 gRPC 요청 · 응답 (최근 것부터)
                log = pipeline.pod_requests.RUNTIME / "grpc_log.jsonl"
                lines = log.read_text(encoding="utf-8").splitlines()[-100:] if log.exists() else []
                return self._json([json.loads(x) for x in reversed(lines) if x.strip()])
            if path.startswith("/api/yr/"):   # 위즈온텍 HTTP 를 그대로 중계 (같은 출처에서 부르려고)
                rest = self.path[len("/api/yr"):]
                t0 = time.time()
                try:
                    with urllib.request.urlopen(f"{scenario.yr3_url}{rest}", timeout=30) as r:
                        code, body = r.status, r.read()
                except urllib.error.HTTPError as exc:
                    code, body = exc.code, exc.read()
                except Exception as exc:
                    code, body = 502, json.dumps({"error": _reason(exc)}).encode()
                return self._json({"status": code, "ms": round((time.time() - t0) * 1000, 1),
                                   "url": f"{scenario.yr3_url}{rest}", "body": body.decode("utf-8", "replace")})
            if path == "/api/yr1":   # 위즈온텍 YR-1 (GET /models) 를 그대로
                try:
                    with urllib.request.urlopen(f"{scenario.yr3_url}/models", timeout=5) as r:
                        return self._json(json.loads(r.read()))
                except Exception as exc:
                    return self._json({"items": [], "error": _reason(exc)})
            if path == "/api/workloads":
                items = scenario.workloads()
                have = {w["id"] for w in items}
                for run in runner.runs.values():    # 실행 중인 실제 실행 요청도 고를 수 있게
                    if run.id not in have:
                        ap = next(x for x in run.steps if x["key"] == "approve")
                        items.append({"id": run.id, "source": "run", "device": run.device, "model_id": run.model,
                                      "partition": ap["detail"].get("partition") if ap["status"] == "done" else None,
                                      "in_progress": not run.error, "errors": {"run": run.error} if run.error else {}})
                return self._json(items)
            if path.startswith("/api/workload/"):
                wid = path[len("/api/workload/"):]
                if wid == "infer1":
                    return self._json(scenario.result or scenario.run())
                run = runner.runs.get(wid)
                if run and not run.result:          # 실행 중 (또는 실패): 끝난 단계까지만
                    return self._json(scenario.run_partial(run))
                try:
                    return self._json(scenario.pod(wid))
                except FileNotFoundError:
                    return self._send(404, b"no such workload", "text/plain")
            if path == "/api/status":
                return self._json(scenario.status())
            if path == "/api/profiles":
                return self._json(scenario.store._entries())
            if path.startswith("/api/coz/") and path.endswith(".coz"):
                # COZ 뷰어 ?load= 용: 3-2 응답의 coz 값 그대로
                try:
                    body = scenario.yr3(path[len("/api/coz/"):-len(".coz")])
                except Exception as exc:
                    return self._send(404, _reason(exc).encode(), "text/plain; charset=utf-8")
                return self._send(200, body["coz"].encode(), "text/plain; charset=utf-8")
            self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path.startswith("/api/image"):   # 본문 = 이미지 파일, ?model=&name=
                from urllib.parse import parse_qs, urlsplit
                q = parse_qs(urlsplit(self.path).query)
                data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
                name = (q.get("name") or ["image.jpg"])[0]
                if not data:   # 파일을 안 고르면 기본 샘플 (web/sample.jpg, 기타 사진)
                    data, name = (HERE / "sample.jpg").read_bytes(), "sample.jpg"
                try:
                    run = runner.start(data, name, (q.get("model") or ["resnet50"])[0], (q.get("device") or ["gpu"])[0])
                except RuntimeError as exc:
                    return self._send(409, str(exc).encode(), "text/plain; charset=utf-8")
                return self._json(run.view())
            if self.path in ("/api/grpc/Profile", "/api/grpc/Sample"):   # 본문 = 1-1 / 2-1 요청 JSON
                rpc = self.path.rsplit("/", 1)[1]
                t0 = time.time()
                try:
                    body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                    out = {"status": "OK", "response": client.send(body, scenario.grpc_target, 600, rpc=rpc)}
                except grpc.RpcError as exc:
                    out = {"status": exc.code().name, "details": exc.details()}
                except Exception as exc:   # JSON 이 틀렸거나 명세에 없는 필드
                    out = {"status": "BAD_REQUEST", "details": f"{type(exc).__name__}: {exc}"}
                out.update(rpc=rpc, target=scenario.grpc_target, ms=round((time.time() - t0) * 1000, 1))
                return self._json(out)
            if self.path == "/api/scenario/run":
                return self._json(scenario.run())
            self._send(404, b"not found", "text/plain")

        def _file(self, path: Path, root: Path = HERE):
            path = path.resolve()
            if root.resolve() not in path.parents and path != root.resolve() or not path.is_file():
                return self._send(404, b"not found", "text/plain")
            kind = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self._send(200, path.read_bytes(), kind)

        def _json(self, data):
            self._send(200, json.dumps(data, ensure_ascii=False).encode(), "application/json; charset=utf-8")

        def _send(self, code, data: bytes, kind: str):
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--grpc", default="localhost:50051", help="server.py gRPC 주소")
    ap.add_argument("--yr3", default="http://localhost:8061", help="server.py --http-port 주소")
    ap.add_argument("--store", default=str(ROOT / "outputs" / "profile_store" / "profiles.jsonl"))
    ap.add_argument("--pod-results", default=str(pipeline.pod_requests.RUNTIME / "pod_requests"),
                    help="scripts/k8s/pod_requests.py 의 파드 요청 결과")
    ap.add_argument("--coz-viewer", default=str(Path.home() / ".cache" / "onedgex-coz" / "coz" / "viewer"),
                    help="plasma-umass/coz 의 viewer/ 폴더 (수정 없이 그대로)")
    args = ap.parse_args()
    viewer = Path(args.coz_viewer)
    if not (viewer / "index.htm").is_file():
        print(f"COZ 뷰어 없음: {viewer} (git clone https://github.com/plasma-umass/coz)", file=sys.stderr)
        return 1
    scenario = Scenario(args.grpc, args.yr3, ProfileStore(args.store), Path(args.pod_results))
    runner = pipeline.Runner(args.grpc, scenario.store)
    ThreadingHTTPServer.request_queue_size = 128   # 기본 5 -> 실행 중 폴링이 몰리면 SYN flooding (08:23 커널 로그)
    httpd = ThreadingHTTPServer(("", args.port), make_handler(scenario, viewer, runner))
    print(f"통합 화면 데모 http://localhost:{args.port}  (gRPC {args.grpc}, YR-3 {args.yr3})", flush=True)
    httpd.serve_forever()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
