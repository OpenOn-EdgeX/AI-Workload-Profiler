"""시나리오 뷰어 — localhost 에 띄워 요청별 샘플링 데이터를 본다.

  python3 scripts/k8s/viewer.py [--run outputs/k8s_scenario/<시각>] [--port 8800]
  (보통은 ./scripts/k8s_setup.sh view)

보여주는 것:
  - 시나리오: MIG 슬롯별 요청 배치(간트) + 큐 길이, 요청 목록
  - 요청 1건: 샘플 타임라인(주기 P 마다 GPU 에 상주한 커널), 커널별 샘플/GPU 시간, 플레임그래프

샘플은 gpuperf script 와 같은 규칙으로 raw 트레이스(<pid>.records.jsonl)에서 직접 센다:
레코드 [b, e) 안에 드는 시각 k*P 하나가 샘플 하나. 그래서 주기를 바꿔도 다시 기록할 필요가 없다.
플레임그래프는 gpuperf 가 심볼화한 folded.txt (GPU 시간 가중) 를 쓴다.
stdlib 만 쓴다.
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import threading
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
TOP_K = 7  # 색을 받는 커널 수 (나머지는 Other) — 범주색 8칸 중 7칸 + 회색


def ceil_div(a, b):
    return -(-a // b)


class Store:
    def __init__(self, root, gpuperf):
        self.root = root            # outputs/k8s_scenario
        self.gpuperf = gpuperf
        self.lock = threading.Lock()
        self.traces = OrderedDict()  # (run, pod) -> 파싱된 레코드 (LRU)

    # ------------------------------------------------------------ 시나리오
    def runs(self):
        out = []
        for d in sorted(glob.glob(os.path.join(self.root, "2*")), reverse=True):
            if not os.path.exists(os.path.join(d, "requests.csv")):
                continue
            meta = self._meta(d)
            with open(os.path.join(d, "requests.csv")) as f:
                n = sum(1 for _ in f) - 1
            out.append({"id": os.path.basename(d), "profiled": os.path.isdir(os.path.join(d, "profile")),
                        "n": n, "period_ns": meta.get("period_ns")})
        return out

    def _meta(self, d):
        try:
            with open(os.path.join(d, "run.json")) as f:
                return json.load(f)
        except Exception:
            return {}

    def run(self, run_id):
        d = os.path.join(self.root, run_id)
        meta = self._meta(d)
        num = {"arrive_t", "admit_t", "start_t", "end_t", "done_t", "wait_s", "startup_s", "run_s",
               "turnaround_s", "import_s", "load_s", "infer_s", "total_s", "peak_mem_gb", "gpu_ms"}
        reqs = []
        with open(os.path.join(d, "requests.csv")) as f:
            for row in csv.DictReader(f):
                for k in list(row):
                    if k in num:
                        row[k] = float(row[k]) if row[k] not in ("", None) else None
                row["id"] = int(row["id"])
                row["gpu_samples"] = int(row["gpu_samples"]) if row.get("gpu_samples") else None
                row["profiled"] = os.path.isdir(os.path.join(d, "profile", row["pod"]))
                reqs.append(row)
        timeline = []
        tl = os.path.join(d, "timeline.csv")
        if os.path.exists(tl):
            with open(tl) as f:
                next(f)
                last = None
                for line in f:  # 0.5초 폴링이라 촘촘하다 — 값이 바뀌는 점만 보낸다
                    t, q, c = line.strip().split(",")
                    if (q, c) != last:
                        timeline.append([float(t), int(q), int(c)])
                        last = (q, c)
        summary = ""
        sp = os.path.join(d, "summary.txt")
        if os.path.exists(sp):
            with open(sp) as f:
                summary = f.read()
        meta.setdefault("models", sorted({r["model"] for r in reqs}))
        return {"id": run_id, "meta": meta, "requests": reqs, "timeline": timeline, "summary": summary}

    # ------------------------------------------------------------ 요청 1건
    def _trace(self, run_id, pod):
        key = (run_id, pod)
        with self.lock:
            if key in self.traces:
                self.traces.move_to_end(key)
                return self.traces[key]
        d = os.path.join(self.root, run_id, "profile", pod)
        names = {}
        for p in glob.glob(os.path.join(d, "*.names.jsonl")):
            with open(p) as f:
                for line in f:
                    v = json.loads(line)
                    names[v["id"]] = v["name"]
        recs = []  # (b, e, name_id, kind, stream)
        for p in glob.glob(os.path.join(d, "*.records.jsonl")):
            with open(p) as f:
                for line in f:
                    v = json.loads(line)
                    if v["e"] > v["b"]:
                        recs.append((v["b"], v["e"], v["n"], v["k"], v["s"]))
        if not recs:
            raise FileNotFoundError(f"{pod}: 트레이스 레코드 없음")
        recs.sort()
        tr = {"names": names, "recs": recs}
        with self.lock:
            self.traces[key] = tr
            while len(self.traces) > 12:
                self.traces.popitem(last=False)
        return tr

    def request(self, run_id, pod, period, nbins):
        tr = self._trace(run_id, pod)
        names, recs = tr["names"], tr["recs"]
        P = max(1, int(period))
        b0 = recs[0][0]
        e1 = max(r[1] for r in recs)
        span = e1 - b0

        per = {}  # name_id -> [samples, gpu_ns, launches, kind]
        for b, e, n, k, s in recs:
            x = per.setdefault(n, [0, 0, 0, k])
            x[0] += ceil_div(e, P) - ceil_div(b, P)  # b <= k*P < e 인 k 의 개수
            x[1] += e - b
            x[2] += 1
        # 색은 GPU 시간(주기와 무관한 정확값) 순위로 정한다 → 주기를 바꿔도 같은 커널은 같은 색
        order = sorted(per, key=lambda n: -per[n][1])
        top = order[:TOP_K]
        slot = {n: i for i, n in enumerate(top)}
        other = len(top)

        W = max(1, ceil_div(span, nbins))
        bins = [[0] * (len(top) + 1) for _ in range(nbins)]
        for b, e, n, k, s in recs:
            j = slot.get(n, other)
            i0, i1 = (b - b0) // W, min(nbins - 1, (e - 1 - b0) // W)
            for i in range(i0, i1 + 1):
                lo, hi = max(b, b0 + i * W), min(e, b0 + (i + 1) * W)
                c = ceil_div(hi, P) - ceil_div(lo, P)
                if c > 0:
                    bins[i][j] += c

        # GPU 가 하나라도 돌던 시간 (스트림 겹침은 한 번만)
        union, cur_b, cur_e = 0, None, None
        for b, e, *_ in recs:
            if cur_e is None or b > cur_e:
                if cur_e is not None:
                    union += cur_e - cur_b
                cur_b, cur_e = b, e
            else:
                cur_e = max(cur_e, e)
        union += cur_e - cur_b

        kinds = {0: "kernel", 1: "memcpy", 2: "memset"}
        kernels = [{"name": names.get(n, f"#{n}"), "samples": per[n][0], "gpu_ns": per[n][1],
                    "launches": per[n][2], "kind": kinds.get(per[n][3], "?"),
                    "slot": slot.get(n, other)} for n in order]
        meta = self._meta(os.path.join(self.root, run_id))
        t0 = meta.get("t0_epoch")
        return {
            "pod": pod, "period_ns": P, "n_records": len(recs),
            "window_ns": span, "busy_ns": union,
            "gpu_ns": sum(per[n][1] for n in per),
            "samples": sum(per[n][0] for n in per),
            # CUPTI 타임스탬프는 epoch ns 라 시나리오 시계(t0 기준 초)로 바로 옮길 수 있다
            "offset_s": (b0 / 1e9 - t0) if t0 else None,
            "top": [names.get(n, f"#{n}") for n in top],
            "bin_ns": W, "bins": bins,
            "kernels": kernels[:200], "n_kernels": len(kernels),
        }

    def flame(self, run_id, pod):
        d = os.path.join(self.root, run_id, "profile", pod)
        path = os.path.join(d, "folded.txt")
        if not os.path.exists(path):  # 분석 전에 끊긴 run 이면 지금 만든다
            subprocess.run([os.path.join(self.gpuperf, "bin", "gpuperf"), "folded", "-i", d, "-o", path],
                           capture_output=True)
        root = {"n": "all", "v": 0, "c": {}}
        with open(path) as f:
            for line in f:
                stack, _, val = line.rstrip("\n").rpartition(" ")
                if not stack:
                    continue
                v = int(val)
                root["v"] += v
                node = root
                for fr in stack.split(";"):
                    node = node["c"].setdefault(fr, {"n": fr, "v": 0, "c": {}})
                    node["v"] += v

        def pack(node):
            kids = sorted(node["c"].values(), key=lambda x: -x["v"])
            return [node["n"], node["v"], [pack(k) for k in kids]]
        return pack(root)


class Handler(BaseHTTPRequestHandler):
    store: Store = None

    def log_message(self, *a):
        pass

    def _send(self, code, body, ctype="application/json; charset=utf-8"):
        data = body if isinstance(body, bytes) else body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path in ("/", "/index.html"):
                with open(os.path.join(HERE, "viewer.html"), "rb") as f:
                    return self._send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/api/runs":
                return self._send(200, json.dumps(self.store.runs()))
            if u.path == "/api/run":
                return self._send(200, json.dumps(self.store.run(q["run"])))
            if u.path == "/api/req":
                r = self.store.request(q["run"], q["pod"], int(q.get("period", 1000000)),
                                       max(10, min(600, int(q.get("bins", 120)))))
                return self._send(200, json.dumps(r))
            if u.path == "/api/flame":
                return self._send(200, json.dumps(self.store.flame(q["run"], q["pod"])))
            self._send(404, json.dumps({"error": "not found"}))
        except FileNotFoundError as e:
            self._send(404, json.dumps({"error": str(e)}))
        except Exception as e:  # 뷰어가 죽지 않게
            self._send(500, json.dumps({"error": f"{type(e).__name__}: {e}"}))


def main():
    repo = os.path.dirname(os.path.dirname(HERE))
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.join(repo, "outputs", "k8s_scenario"))
    ap.add_argument("--port", type=int, default=8800)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--gpuperf", default=os.path.expanduser("~/Edge/gpu_perf"))
    a = ap.parse_args()
    Handler.store = Store(os.path.abspath(a.root), a.gpuperf)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"시나리오 뷰어: http://localhost:{a.port}   (결과 폴더 {a.root}, Ctrl-C 로 종료)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
