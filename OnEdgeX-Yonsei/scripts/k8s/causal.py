"""MIG 를 더 주면 얼마나 빨라지나 — COZ 형식 인과 프로파일 만들기.

모델 하나 = COZ 그래프 하나. x = 추가로 할당한 GPU 자원(GPU 전체 대비, MIG 슬라이스 1개 = 25%:
1g → 0, 2g → +25%, 슬라이스 3개 → +50%, 4g → +75%), y = 성능 향상.

  예측(replay) : `--profiler sampling` 1g 트레이스(launches.txt 가 있는 새 트레이서)를 coupled replay 로 다시 돌려
                 "커널이 x 만큼 빨라졌다면" 추론/요청이 얼마나 줄어드나 — MIG 를 바꾸지 않고 얻는 virtual speedup.
  시나리오     : 그 절감을 750건 FIFO 시나리오에 넣어 다시 시뮬레이션 — 이 모델이 빨라지면 큐가 줄어
                 다른 요청까지 포함한 평균 응답시간이 얼마나 줄어드나 (요청 간 효과).
  실측         : GPUMEM_CYCLE 로 1g/2g/4g 를 교차해 돈 run. 2g/4g 에서 커널 시간이 실제로 줄어든 비율이 x,
                 추론·요청 시간이 실제로 줄어든 비율이 y. 예측이 맞는지 보는 정답.
  online COZ   : `--profiler coz` run (xpu_perf XPUPERF_COZ). 이 요청들은 너무 짧아 라운드가 적어 분산이 커서
                 참고용으로만 넣는다.

COZ 형식 그대로 쓴다: experiment 의 duration 은 "경과 시간 − 넣은 지연"(libcoz/profiler.cpp 와 같은 정의),
progress-point 의 delta 는 그 동안 찍힌 횟수. 뷰어가 period = duration / delta 를 p=0 과 비교해 y 를 낸다.

  python3 causal.py <run> [<run> ...] -o out.coz      (보통은 viewer.py 가 /api/coz 로 불러 쓴다)
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS  # noqa: E402

PT_VIRTUAL = "online COZ (xpuperf coz, 참고용)"
PT_REPLAY_INFER = "예측: 추론 (coupled replay)"
PT_REPLAY_REQ = "예측: 요청 전체 (coupled replay)"
PT_TRUTH_INFER = "실측: 추론 (MIG 1g→2g→4g)"
PT_TRUTH_REQ = "실측: 요청 전체 (MIG 1g→2g→4g)"
PT_SYS = "시나리오: 평균 응답시간 (FIFO 재시뮬레이션)"
SLICES = (1, 2, 3, 4)          # 요청 하나가 받는 MIG 슬라이스 수
FEASIBLE = (1, 2, 4)           # PRO 6000 의 MIG 프로파일은 1g/2g/4g 뿐 (3 슬라이스짜리 없음 → 예측만)
SIZE_SLICES = {"1g.24gb": 1, "2g.48gb": 2, "4g.96gb": 4}


def x_of(k):
    """COZ x 축 값 = 추가 할당 자원 (GPU 전체 대비)."""
    return (k - 1) / 4


def cut_of(k):
    """슬라이스 k 개면 커널 시간이 1/k 로 준다고 가정 (자원에 비례) → replay 에 넣는 커널 시간 감소율."""
    return round(1 - 1 / k, 4)


XS = sorted({cut_of(k) for k in SLICES})

# COZ 그래프는 "빠르게 만든 대상"(여기선 모델) 하나에 "잰 성능"(progress point) 하나가 기본이다.
# y 를 하나 골라 그것만 남기면 모델마다 선이 1개가 된다. check 만 검증용으로 2개(예측 vs 실측).
Y_POINTS = {
    "req": [PT_REPLAY_REQ],                       # 그 모델 요청 1건이 얼마나 빨라지나 (로드 포함)
    "infer": [PT_REPLAY_INFER],                   # 추론 구간만
    "system": [PT_SYS],                           # 시나리오 전체(다른 요청 포함) 평균 응답시간
    "check": [PT_REPLAY_INFER, PT_TRUTH_INFER],   # 검증: 예측 vs 실측
    "all": None,
}


def select_points(text, y):
    """COZ 텍스트에서 고른 progress point 의 (experiment, progress-point) 쌍만 남긴다."""
    keep = Y_POINTS.get(y, Y_POINTS["req"])
    if keep is None:
        return text
    lines, out = text.splitlines(), []
    for i, l in enumerate(lines):
        if l.startswith("experiment\t"):
            continue                      # 짝인 progress-point 줄에서 같이 넣는다
        if l.startswith("progress-point\t"):
            if l.split("name=", 1)[1].split("\t", 1)[0] in keep:
                out += [lines[i - 1], l]
        else:
            out.append(l)
    return "\n".join(out) + "\n"
SIZE_ORDER = {"1g.24gb": 0, "2g.48gb": 1, "4g.96gb": 2}


def read_run(run):
    with open(os.path.join(run, "requests.csv")) as f:
        reqs = [r for r in csv.DictReader(f) if r["status"] == "ok"]
    try:
        with open(os.path.join(run, "run.json")) as f:
            meta = json.load(f)
    except Exception:
        meta = {}
    return reqs, meta


def units_per_request(model):
    """progress 단위: 실측 쪽 delta 로 쓴다 (모델 안에서는 크기와 무관하게 같은 값이라 비율만 의미 있음)."""
    kind = MODELS[model][0]
    return {"llm": 128, "audio": 256, "diffusion": 20, "cv": 32}[kind]


# ---------------------------------------------------------------- virtual (online COZ)
def virtual_lines(run, reqs, xpuperf):
    """요청 파드마다 남은 <pid>.coz.jsonl 라운드를 COZ experiment 로 옮긴다."""
    lines, summary = [], {}
    by_model = {}
    for r in reqs:
        files = glob.glob(os.path.join(run, "profile", r["pod"], "*.coz.jsonl"))
        if files:
            by_model.setdefault(r["model"], []).extend((r["pod"], f) for f in files)
    for model, files in by_model.items():
        for _, path in files:
            with open(path) as f:
                for line in f:
                    try:
                        v = json.loads(line)
                    except ValueError:
                        continue  # 덤프 중 잘린 마지막 줄
                    prog = sum(v.get("progress", {}).values())
                    p = float(v.get("p", 0))
                    eff = int(v["dur"] - p / 100.0 * v["tbusy"])  # 경과 − 넣은 지연 (xpuperf coz 의 delayPP 보정과 같음)
                    if prog <= 0 or eff <= 0:
                        continue
                    lines.append(f"experiment\tselected={model}\tspeedup={p / 100:.2f}\tduration={eff}"
                                 f"\tselected-samples={int(v['tbusy'] // 1000000)}")
                    lines.append(f"progress-point\tname={PT_VIRTUAL}\ttype=source\tdelta={int(prog)}")
        # 같은 라운드를 xpuperf coz 로도 요약 (인접 baseline 비교 — 표에 쓰는 숫자는 이쪽)
        with tempfile.TemporaryDirectory() as td:
            for pod, path in files:
                os.symlink(path, os.path.join(td, f"{pod}.coz.jsonl"))
            out = subprocess.run([os.path.join(xpuperf, "bin", "xpuperf"), "coz", "-i", td],
                                 capture_output=True, text=True).stdout
        curve = {}
        for l in out.splitlines():
            parts = l.replace("%", " ").replace("(±", " ").replace(", n=", " ").replace(")", " ").split()
            if len(parts) == 4 and not l.startswith("#"):
                try:
                    curve[float(parts[0])] = {"y": float(parts[1]), "sd": float(parts[2]), "n": int(parts[3])}
                except ValueError:
                    pass
        summary[model] = {"pods": len(files), "curve": curve}
    return lines, summary


# ---------------------------------------------------------------- 오프라인 coupled replay
def load_trace(d, npu=None):
    """(launch_ts, b, e, kind, stream). launch ts 는 launches.txt(모든 launch, 새 트레이서) 우선,
    없으면 corr2stack 4번째 열 — 후자는 콜체인 샘플링(1-in-N) 때문에 일부 launch 에만 있다.
    npu: None = 기록 전부, False = GPU(<pid>.*) 만, True = NPU(npu<pid>.*, xpuperf npu-import) 만."""
    def keep(path):
        return npu is None or os.path.basename(path).startswith("npu") == npu
    lts = {}
    full = [p for p in glob.glob(os.path.join(d, "*.launches.txt")) if keep(p)]
    for p in full or [p for p in glob.glob(os.path.join(d, "*.corr2stack.txt")) if keep(p)]:
        with open(p) as f:
            for line in f:
                q = line.split()
                if full and len(q) >= 2:
                    lts[int(q[0])] = int(q[1])
                elif len(q) >= 4:
                    lts[int(q[0])] = int(q[3])
    recs = []
    for p in glob.glob(os.path.join(d, "*.records.jsonl")):
        if not keep(p):
            continue
        with open(p) as f:
            for line in f:
                v = json.loads(line)
                if v["e"] > v["b"]:
                    recs.append((lts.get(v["c"], v["b"]), v["b"], v["e"], v["k"], v["s"], v["n"]))
    recs.sort()
    return recs


def coupled_replay(recs, xs, react_max=60_000):
    """GPU 커널을 x 만큼 빠르게 했을 때 GPU 타임라인이 얼마나 줄어드나 (ns). xpuperf whatif 의 stream FIFO
    재생에, launch 시각을 고정하지 않고 CPU-GPU 결합 두 가지를 넣었다:

      큐가 꽉 찬 launch : 원래 launch 시점에 미완료 작업이 상한(관측 최대치)에 닿아 있었으면, 그 launch 는
                          j-Q 번째 작업이 끝나 자리가 날 때까지 막힌 것 → 새 타임라인에서도 그 작업의 새 완료 시각에 묶는다
      동기화 대기       : 미완료 0 이고 직전 완료 직후(react_max 안) 에 launch 됐고 CPU 간격이 평소보다 길면
                          GPU 가 비기를 기다린 것 → 새 완료 시각에 묶는다
      나머지            : CPU 가 자기 일을 한 간격이라 그대로 유지 (launch-bound 는 그래서 안 빨라진다)
    결합된 launch 에서 CPU 자기 일은 min(원래 간격, 같은 op(이름)가 막히지 않았을 때 간격의 중앙값) — 같은 코드라
    CPU 비용이 비슷하다고 본다. x=0 이면 원래 타임라인과 같다 (자기일관성).
    """
    import heapq
    n = len(recs)
    # 원래 타임라인에서 launch 마다: 미완료 수 / 직전까지 완료된 최대 끝 시각 / 그 launch 직전에 끝난 op
    outstanding, maxend_before, last_done = [0] * n, [0] * n, [-1] * n
    h, mx, done = [], 0, -1
    for j, (l, b, e, k, s, _) in enumerate(recs):
        while h and h[0][0] <= l:
            done = heapq.heappop(h)[1]
        outstanding[j] = len(h)
        maxend_before[j] = mx
        last_done[j] = done
        heapq.heappush(h, (e, j))
        mx = max(mx, e)
    qcap = max(outstanding) if outstanding else 0
    bp = qcap >= 256                       # 큐 상한까지 차는 워크로드만 backpressure 결합
    # CUDA launch 큐 상한은 op 크기에 따라 한 숫자가 아니다(SDXL: 851~1029) → 최대치의 75% 이상이면 '꽉 참'
    near = int(0.75 * qcap)
    # 막히지 않은 launch(큐가 비지도 꽉 차지도 않음)의 간격 = CPU 가 그 op 를 내는 데 든 자기 시간
    by_name = {}
    for j in range(1, n):
        if 0 < outstanding[j] and not (bp and outstanding[j] >= near):
            by_name.setdefault(recs[j][5], []).append(recs[j][0] - recs[j - 1][0])
    allfree = sorted(g for v in by_name.values() for g in v) or [0]
    c_free = allfree[len(allfree) // 2]
    med = {k: sorted(v)[len(v) // 2] for k, v in by_name.items() if len(v) >= 3}
    own = [0] + [med.get(recs[j][5], c_free) for j in range(1, n)]
    kinds = []
    for j in range(n):
        l = recs[j][0]
        g = l - recs[j - 1][0] if j else 0
        react = l - maxend_before[j]
        if bp and outstanding[j] >= near and last_done[j] >= 0:
            kinds.append(1)                # 큐 꽉 참 → 자리를 내준(직전에 끝난) op 의 완료에 결합
        elif j and outstanding[j] == 0 and 0 <= react <= react_max and g > own[j] + react:
            kinds.append(2)                # 동기화 대기 → 직전까지의 최대 완료에 결합
        else:
            kinds.append(0)
    base_span = max(r[2] for r in recs) - recs[0][1]
    out = {}
    for x in xs:
        scale = 1.0 - x
        new_end = [0.0] * n
        prev_orig, prev_new = {}, {}
        lp_prev, mx_new = None, 0.0
        for j, (l, b, e, k, s, _) in enumerate(recs):
            g = l - recs[j - 1][0] if j else 0
            if j == 0:
                lp = l
            elif kinds[j] == 1:
                i = last_done[j]
                lp = max(lp_prev + min(g, own[j]), new_end[i] + (l - recs[i][2]))
            elif kinds[j] == 2:
                lp = max(lp_prev + min(g, own[j]), mx_new + (l - maxend_before[j]))
            else:
                lp = lp_prev + g
            po = prev_orig.get(s)
            delay = max(0, b - max(po, l)) if po is not None else max(0, b - l)
            nb = max(prev_new.get(s, lp), lp) + delay
            ne = nb + (e - b) * (scale if k == 0 else 1.0)  # 커널만 빨라진다 (복사는 그대로)
            prev_orig[s], prev_new[s] = e, ne
            new_end[j] = ne
            mx_new = max(mx_new, ne)
            lp_prev = lp
        out[x] = base_span - (mx_new - recs[0][1])
    return out, {"qcap": qcap, "backpressure": bp, "c_free_us": c_free / 1e3,
                 "coupled_bp": kinds.count(1), "coupled_sync": kinds.count(2), "ops": n}


# ---------------------------------------------------------------- 실측 (MIG 크기 교차 run)
def truth_lines(run, reqs):
    from viewer import trace_busy  # 같은 디렉토리
    groups = {}
    for r in reqs:
        if r.get("mig_profile") in SIZE_ORDER:
            groups.setdefault(r["model"], {}).setdefault(r["mig_profile"], []).append(r)
    lines, summary = [], {}
    for model, by_size in groups.items():
        if "1g.24gb" not in by_size or len(by_size) < 2:
            continue
        stats = {}
        for size, rs in by_size.items():
            kb = []
            for r in rs:
                b = trace_busy(os.path.join(run, "profile", r["pod"]))
                if b:
                    kb.append(b["kernel_busy_ns"])
            stats[size] = {
                "n": len(rs),
                "infer_s": sum(float(r["infer_s"]) for r in rs) / len(rs),
                "total_s": sum(float(r["total_s"]) for r in rs) / len(rs),
                "kernel_s": (sum(kb) / len(kb) / 1e9) if kb else None,
            }
        base = stats["1g.24gb"]
        u = units_per_request(model)
        for size in sorted(stats, key=SIZE_ORDER.get):
            s = stats[size]
            if base["kernel_s"] and s["kernel_s"]:
                s["x"] = max(0.0, 1 - s["kernel_s"] / base["kernel_s"])   # 커널 시간이 줄어든 비율
            else:
                s["x"] = None
            s["y_infer"] = 1 - s["infer_s"] / base["infer_s"]
            s["y_req"] = 1 - s["total_s"] / base["total_s"]
            s["slices"] = SIZE_SLICES[size]
            n = s["n"]
            for pt, dur in ((PT_TRUTH_INFER, s["infer_s"]), (PT_TRUTH_REQ, s["total_s"])):
                lines.append(f"experiment\tselected={model}\tspeedup={x_of(s['slices']):.2f}"
                             f"\tduration={int(dur * n * 1e9)}\tselected-samples={n}")
                lines.append(f"progress-point\tname={pt}\ttype=source\tdelta={u * n}")
        summary[model] = stats
    return lines, summary


# ---------------------------------------------------------------- 예측 (coupled replay)
def _replay_one(args):
    path, xs = args
    recs = load_trace(path)
    d, info = coupled_replay(recs, xs)
    return {str(x): d[x] / 1e9 for x in xs}, info


def replay_curves(run, reqs):
    """1g 요청마다 coupled replay → 모델별 절감 시간(초) 곡선. <run>/replay.json 에 캐시."""
    cache = os.path.join(run, "replay.json")
    if os.path.exists(cache):
        with open(cache) as f:
            c = json.load(f)
        if c.get("xs") == XS:
            return c["models"]
    from concurrent.futures import ProcessPoolExecutor
    todo = [r for r in reqs if r.get("mig_profile") == "1g.24gb"
            and glob.glob(os.path.join(run, "profile", r["pod"], "*.launches.txt"))]
    with ProcessPoolExecutor(max_workers=min(16, os.cpu_count() or 4)) as ex:
        res = list(ex.map(_replay_one, [(os.path.join(run, "profile", r["pod"]), XS) for r in todo]))
    models = {}
    for r, (save, info) in zip(todo, res):
        m = models.setdefault(r["model"], {"n": 0, "infer_s": 0.0, "total_s": 0.0, "save_s": {str(x): 0.0 for x in XS},
                                            "coupled_bp": 0, "coupled_sync": 0, "ops": 0})
        m["n"] += 1
        m["infer_s"] += float(r["infer_s"])
        m["total_s"] += float(r["total_s"])
        for x in XS:
            m["save_s"][str(x)] += save[str(x)]
        for k in ("coupled_bp", "coupled_sync", "ops"):
            m[k] += info[k]
    for m in models.values():  # 요청 1건 평균
        n = m["n"]
        m["infer_s"] /= n
        m["total_s"] /= n
        m["save_s"] = {x: v / n for x, v in m["save_s"].items()}
        m["y_infer"] = {x: v / m["infer_s"] for x, v in m["save_s"].items()}
        m["y_req"] = {x: v / m["total_s"] for x, v in m["save_s"].items()}
    with open(cache, "w") as f:
        json.dump({"xs": XS, "models": models}, f)
    return models


def replay_lines(models):
    lines = []
    for model, m in models.items():
        u, n = units_per_request(model), m["n"]
        for k in SLICES:
            sv = m["save_s"][str(cut_of(k))]
            for pt, dur in ((PT_REPLAY_INFER, m["infer_s"] - sv), (PT_REPLAY_REQ, m["total_s"] - sv)):
                lines.append(f"experiment\tselected={model}\tspeedup={x_of(k):.2f}\tduration={int(dur * n * 1e9)}"
                             f"\tselected-samples={n}")
                lines.append(f"progress-point\tname={pt}\ttype=source\tdelta={u * n}")
    return lines


# ---------------------------------------------------------------- 시나리오 (FIFO 재시뮬레이션)
def fifo_sim(reqs, saving, need=None, handoff=0.0, nslices=4):
    """도착 순서 FIFO + MIG 슬라이스 nslices 개 → (평균 응답시간, makespan).

    need[id] = 그 요청이 차지하는 슬라이스 수(1/2/4) — 자원을 더 주면 그만큼 다른 요청이 못 쓴다.
    배치는 PRO 6000 MIG 와 같게: 2g 는 {0,1} 또는 {2,3}, 4g 는 전부, 1g 는 아무 칸(짝이 이미 쓰이는 칸 먼저).
    saving[id] = 서비스 시간에서 빠지는 초. handoff = 슬롯이 빈 뒤 디스패처가 다음 파드를 만들기까지 (실측 평균).
    큐 맨 앞이 들어갈 자리가 없으면 뒤도 기다린다 (strict FIFO)."""
    need = need or {}
    free = [0.0] * nslices
    groups = {1: [[i] for i in range(nslices)], 2: [[0, 1], [2, 3]], 4: [list(range(nslices))]}
    t_first = min(r["arrive"] for r in reqs)
    turn, last, prev = 0.0, 0.0, float("-inf")
    for r in reqs:
        k = need.get(r["id"], 1)
        ready = lambda g: max(free[i] for i in g)  # noqa: E731
        g = min(groups[k], key=lambda g: (ready(g), 0 if k == 1 and free[g[0] ^ 1] > ready(g) else 1))
        start = max(r["arrive"], ready(g), prev)
        prev = start
        sv = saving.get(r["id"], 0.0)
        end = start + r["hold"] - sv           # 파드 생성 → 컨테이너 종료
        for i in g:                            # 디스패처가 파드를 지우고 다음을 만들 때까지 잡혀 있다
            free[i] = start + r["occ"] - sv + handoff
        turn += end - r["arrive"]
        last = max(last, end)
    return turn / len(reqs), last - t_first


def system_lines(run, reqs, meta, models):
    """모델 M 의 요청만 replay 절감만큼 빨라졌다면 시나리오 전체 평균 응답시간이 얼마나 줄어드나."""
    rs = sorted(({"id": r["id"], "model": r["model"], "arrive": float(r["arrive_t"]),
                  "hold": float(r["end_t"]) - float(r["admit_t"]),
                  "occ": float(r["done_t"]) - float(r["admit_t"])} for r in reqs), key=lambda r: r["arrive"])
    slots = int(meta.get("slots", 4))
    # 같은 MIG 위치에서 앞 요청이 끝난 뒤 큐에 있던 다음 요청이 들어가기까지 — 디스패처 폴링 + 파드 생성
    by, lags = {}, []
    for r in reqs:
        by.setdefault(r.get("mig_start"), []).append(r)
    for v in by.values():
        v.sort(key=lambda r: float(r["admit_t"]))
        lags += [float(b["admit_t"]) - float(a["done_t"]) for a, b in zip(v, v[1:])
                 if float(b["arrive_t"]) < float(a["done_t"])]
    handoff = sum(lags) / len(lags) if lags else 0.0
    base_turn, base_span = fifo_sim(rs, {}, None, handoff, slots)
    meas_turn = sum(float(r["turnaround_s"]) for r in reqs) / len(reqs)
    meas_span = max(float(r["end_t"]) for r in reqs) - min(float(r["arrive_t"]) for r in reqs)
    lines, summary = [], {"slots": slots, "n": len(rs), "handoff_s": handoff,
                          "sim_turn_s": base_turn, "measured_turn_s": meas_turn,
                          "sim_makespan_s": base_span, "measured_makespan_s": meas_span, "targets": {}}
    targets = [(m, [m]) for m in models] + [("모든 모델", list(models))]
    n = len(rs)
    for name, ms in targets:
        curve = {}
        for k in FEASIBLE:   # 그 모델 요청만 슬라이스 k 개를 받는다 (빨라지는 대신 자리를 더 차지)
            ids = [r["id"] for r in rs if r["model"] in ms]
            saving = {r["id"]: models[r["model"]]["save_s"][str(cut_of(k))] for r in rs if r["model"] in ms}
            turn, span = fifo_sim(rs, saving, {i: k for i in ids}, handoff, slots)
            curve[str(k)] = {"turn_s": turn, "y": 1 - turn / base_turn, "makespan_s": span}
            lines.append(f"experiment\tselected={name}\tspeedup={x_of(k):.2f}\tduration={int(turn * n * 1e9)}"
                         f"\tselected-samples={n}")
            lines.append(f"progress-point\tname={PT_SYS}\ttype=source\tdelta={n}")
        summary["targets"][name] = curve
    return lines, summary


def build(runs, xpuperf):
    """runs 의 종류를 run.json 으로 가려서 선을 만든다:
       gpumem_cycle → 실측 · profiler=sampling + launches.txt → 예측(replay) · 요청 100건 이상의 일반 run → 시나리오
       · profiler=coz → online COZ."""
    lines, out = [], {"online": {}, "truth": {}, "replay": {}, "system": None, "runs": runs}
    t0, scenario = None, None
    for run in runs:
        reqs, meta = read_run(run)
        t0 = t0 or meta.get("t0_epoch")
        if meta.get("profiler") == "coz":
            l, s = virtual_lines(run, reqs, xpuperf)
            lines += l
            out["online"].update(s)
        if meta.get("gpumem_cycle"):
            l, s = truth_lines(run, reqs)
            lines += l
            out["truth"].update(s)
        elif meta.get("profiler") == "sampling":
            models = replay_curves(run, reqs)
            if models:
                lines += replay_lines(models)
                out["replay"].update(models)
        if not meta.get("gpumem_cycle") and meta.get("profiler") != "coz" and len(reqs) >= 100:
            scenario = (run, reqs, meta)
    if scenario and out["replay"]:
        l, s = system_lines(*scenario, out["replay"])
        lines += l
        s["run"] = os.path.basename(scenario[0])
        out["system"] = s
    head = [f"startup\ttime={int((t0 or 0) * 1e9)}"]
    return "\n".join(head + lines) + "\n", out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("-o", "--out", required=True)
    ap.add_argument("--xpuperf", default=os.path.expanduser("~/Edge/xpu_perf"))
    a = ap.parse_args()
    text, summary = build(a.runs, a.xpuperf)
    with open(a.out, "w") as f:
        f.write(text)
    with open(os.path.splitext(a.out)[0] + ".json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: (list(v) if isinstance(v, dict) else v) for k, v in summary.items()}, ensure_ascii=False))


if __name__ == "__main__":
    main()
