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
import re
import subprocess
import sys
import threading
from collections import OrderedDict
from concurrent.futures import ProcessPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

HERE = os.path.dirname(os.path.abspath(__file__))
TOP_K = 7  # 색을 받는 커널 수 (나머지는 Other) — 범주색 8칸 중 7칸 + 회색


def ceil_div(a, b):
    return -(-a // b)


def union_ns(spans):
    """정렬된 [b, e) 구간들의 합집합 길이 (스트림이 겹쳐도 한 번만 센다)."""
    tot, cb, ce = 0, None, None
    for b, e in spans:
        if ce is None or b > ce:
            if ce is not None:
                tot += ce - cb
            cb, ce = b, e
        else:
            ce = max(ce, e)
    return tot + (ce - cb if ce is not None else 0)


_REC = re.compile(rb'"k":(\d+).*?"b":(\d+),"e":(\d+)')


def trace_busy(d):
    """요청 트레이스 1개의 GPU 바쁜 시간. 750건을 한 번에 돌리므로 json 대신 정규식으로 필요한 필드만 읽는다."""
    iv = []
    for p in glob.glob(os.path.join(d, "*.records.jsonl")):
        with open(p, "rb") as f:
            for line in f:
                m = _REC.search(line)
                if m:
                    k, b, e = int(m[1]), int(m[2]), int(m[3])
                    if e > b:
                        iv.append((b, e, k))
    if not iv:
        return None
    iv.sort()
    return {"kernel_busy_ns": union_ns((b, e) for b, e, k in iv if k == 0),   # 커널만
            "any_busy_ns": union_ns((b, e) for b, e, _ in iv),                  # 복사 포함
            "window_ns": max(e for _, e, _ in iv) - iv[0][0]}


class Store:
    def __init__(self, root, gpuperf, coz_viewer=None):
        self.root = root            # outputs/k8s_scenario
        self.gpuperf = gpuperf
        self.coz_viewer = coz_viewer  # plasma-umass/coz 의 viewer/ 디렉토리 (그대로 서빙)
        self.causal_cache = {}
        self.lock = threading.Lock()
        self.traces = OrderedDict()  # (run, pod) -> 파싱된 레코드 (LRU)
        self.util_jobs = {}          # run -> {"done": n, "total": n}

    # ------------------------------------------------------------ 시나리오
    def runs(self):
        out = []
        for d in sorted(glob.glob(os.path.join(self.root, "2*")), reverse=True):
            if not os.path.exists(os.path.join(d, "requests.csv")):
                continue
            meta = self._meta(d)
            with open(os.path.join(d, "requests.csv")) as f:
                n = sum(1 for _ in f) - 1
            prof = os.path.join(d, "profile")
            replay_ok = False
            if meta.get("profiler") == "sampling" and not meta.get("gpumem_cycle") and os.path.isdir(prof):
                for e in os.scandir(prof):   # 새 트레이서(모든 launch 시각)로 찍힌 run 만 replay 가능
                    replay_ok = os.path.exists(os.path.join(e.path, "1.launches.txt")) or bool(
                        glob.glob(os.path.join(e.path, "*.launches.txt")))
                    break
            out.append({"id": os.path.basename(d), "profiled": os.path.isdir(prof),
                        "n": n, "period_ns": meta.get("period_ns"), "profiler": meta.get("profiler"),
                        "mig_cycle": bool(meta.get("gpumem_cycle")), "replay_ok": replay_ok,
                        "scenario_ok": n >= 100 and not meta.get("gpumem_cycle") and meta.get("profiler") != "coz"})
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
               "turnaround_s", "import_s", "load_s", "infer_s", "total_s", "peak_mem_gb", "peak_reserved_gb", "gpu_ms"}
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

    # ------------------------------------------------------------ 요청별 GPU 사용률
    def util(self, run_id):
        """요청별 GPU 바쁜 시간. 처음 한 번은 백그라운드에서 병렬 계산 후 <run>/util.json 에 캐시."""
        d = os.path.join(self.root, run_id)
        cache = os.path.join(d, "util.json")
        if os.path.exists(cache):
            with open(cache) as f:
                return {"status": "ready", "data": json.load(f)}
        prof = os.path.join(d, "profile")
        if not os.path.isdir(prof):
            return {"status": "none", "data": {}}
        with self.lock:
            job = self.util_jobs.get(run_id)
            if job is None:
                pods = sorted(os.listdir(prof))
                job = self.util_jobs[run_id] = {"done": 0, "total": len(pods)}
                threading.Thread(target=self._util_job, args=(run_id, prof, pods, cache, job), daemon=True).start()
        return {"status": "computing", "done": job["done"], "total": job["total"], "data": {}}

    def _util_job(self, run_id, prof, pods, cache, job):
        out = {}
        with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
            for pod, r in zip(pods, ex.map(trace_busy, [os.path.join(prof, p) for p in pods], chunksize=4)):
                if r:
                    out[pod] = r
                job["done"] += 1
        tmp = cache + ".tmp"
        with open(tmp, "w") as f:
            json.dump(out, f)
        os.replace(tmp, cache)
        with self.lock:
            self.util_jobs.pop(run_id, None)

    # ------------------------------------------------------------ 인과 프로파일 (COZ)
    def causal(self, run_ids):
        """virtual(online COZ run) + 실측(MIG 크기 교차 run)을 한 COZ 프로파일로. causal.py 와 같은 코드."""
        key = tuple(run_ids)
        if key not in self.causal_cache:
            import causal as causal_mod
            text, summary = causal_mod.build([os.path.join(self.root, r) for r in run_ids], self.gpuperf)
            self.causal_cache[key] = (text, summary)
        return self.causal_cache[key]

    def coz_file(self, rel):
        """COZ 뷰어 정적 파일. 축 이름만 이 시나리오의 뜻으로 바꿔서 준다 (그 외는 원본 그대로)."""
        if not self.coz_viewer:
            raise FileNotFoundError("COZ 뷰어 경로 없음 (--coz-viewer)")
        rel = rel or "index.htm"
        path = os.path.realpath(os.path.join(self.coz_viewer, rel))
        if not path.startswith(os.path.realpath(self.coz_viewer) + os.sep) or not os.path.isfile(path):
            raise FileNotFoundError(rel)
        with open(path, "rb") as f:
            data = f.read()
        if rel == "index.htm":  # 실측은 MIG 크기 3점(1g/2g/4g)뿐이라 기본 최소 점 수 10 이면 숨겨진다 → 3
            data = data.replace(b'step="1" value="10"', b'step="1" value="3"')
            data = data.replace(b'<p id="minpoints_display" class="slider-value">10</p>',
                                b'<p id="minpoints_display" class="slider-value">3</p>')
        if rel == "js/profile.js":
            # x 축 = 추가로 할당한 GPU 자원 (GPU 전체 대비, MIG 슬라이스 1개 = 25%) — 눈금도 슬라이스 단위로
            ticks = "[0, 0.25, 0.5, 0.75]"
            fmt = ("function (v) { return {0: '1g (+0%)', 0.25: '2g (+25%)', 0.5: '3슬라이스 (+50%)', "
                   "0.75: '4g (+75%)'}[v] || ''; }")
            for old, new in (
                (".text('Line speedup')", ".text('추가 자원 할당 (GPU 전체 대비, MIG 슬라이스 1개 = 25%)')"),
                (".text('Program Speedup')", ".text('성능 향상')"),
                ("let xscale = d3.scale.linear().domain([0, 1]);", "let xscale = d3.scale.linear().domain([0, 0.75]);"),
                (".orient('bottom')\n            .ticks(5)\n            .tickSize(tick_size)\n            .tickFormat(axisFormat);",
                 f".orient('bottom')\n            .tickValues({ticks})\n            .tickSize(tick_size)\n            .tickFormat({fmt});"),
                ("let xgrid = d3.svg.axis().scale(xscale).orient('bottom').tickFormat('');",
                 f"let xgrid = d3.svg.axis().scale(xscale).orient('bottom').tickValues({ticks}).tickFormat('');"),
            ):
                assert old.encode() in data, old   # COZ 뷰어가 바뀌면 바로 알 수 있게
                data = data.replace(old.encode(), new.encode())
        return data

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

        union = union_ns((b, e) for b, e, *_ in recs)  # GPU 가 하나라도 돌던 시간
        kunion = union_ns((b, e) for b, e, _, k, _ in recs if k == 0)

        kinds = {0: "kernel", 1: "memcpy", 2: "memset"}
        kernels = [{"name": names.get(n, f"#{n}"), "samples": per[n][0], "gpu_ns": per[n][1],
                    "launches": per[n][2], "kind": kinds.get(per[n][3], "?"),
                    "slot": slot.get(n, other)} for n in order]
        meta = self._meta(os.path.join(self.root, run_id))
        t0 = meta.get("t0_epoch")
        return {
            "pod": pod, "period_ns": P, "n_records": len(recs),
            "window_ns": span, "busy_ns": union, "kernel_busy_ns": kunion,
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
            if u.path == "/api/util":
                return self._send(200, json.dumps(self.store.util(q["run"])))
            if u.path == "/api/coz":
                import causal as causal_mod
                text, _ = self.store.causal([r for r in q["runs"].split(",") if r])
                return self._send(200, causal_mod.select_points(text, q.get("y", "req")), "text/plain; charset=utf-8")
            if u.path == "/api/causal":
                _, summary = self.store.causal([r for r in q["runs"].split(",") if r])
                return self._send(200, json.dumps(summary))
            if u.path.startswith("/coz/") or u.path == "/coz":
                rel = u.path[len("/coz/"):] if u.path.startswith("/coz/") else ""
                ext = os.path.splitext(rel or "index.htm")[1]
                ctype = {".htm": "text/html", ".html": "text/html", ".js": "application/javascript",
                         ".css": "text/css", ".map": "application/json", ".svg": "image/svg+xml",
                         ".woff": "font/woff", ".woff2": "font/woff2", ".ttf": "font/ttf", ".eot": "application/vnd.ms-fontobject",
                         ".png": "image/png", ".coz": "text/plain"}.get(ext, "application/octet-stream")
                return self._send(200, self.store.coz_file(rel), ctype + ("; charset=utf-8" if ctype.startswith("text") or ext == ".js" else ""))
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
    ap.add_argument("--coz-viewer", default=os.path.expanduser("~/.cache/onedgex-coz/coz/viewer"),
                    help="plasma-umass/coz 저장소의 viewer/ (k8s_setup.sh view 가 없으면 받아 둔다)")
    a = ap.parse_args()
    Handler.store = Store(os.path.abspath(a.root), a.gpuperf,
                          a.coz_viewer if os.path.isdir(a.coz_viewer) else None)
    srv = ThreadingHTTPServer((a.host, a.port), Handler)
    print(f"시나리오 뷰어: http://localhost:{a.port}   (결과 폴더 {a.root}, Ctrl-C 로 종료)", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    sys.exit(main())
