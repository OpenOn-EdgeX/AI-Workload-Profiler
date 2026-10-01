"""동시 요청 시나리오: 모델별 N건 요청이 랜덤하게 도착 → FIFO 큐 → MIG 슬라이스에서 동시 실행.

  도착   모델당 N건(기본 50)을 섞어서 포아송 과정으로 도착시킨다 (평균 간격 1/rate 초).
  큐     도착 순서 그대로 쌓는 FIFO 하나. 앞이 못 나가면 뒤도 기다린다.
  실행   빈 슬롯이 생기면 큐 맨 앞 요청을 파드로 만든다. 파드는 HAMi 에
         nvidia.com/gpu=1 + gpumem 을 요청하고(vgpu-mode=mig), HAMi 가 그 크기에 맞는
         MIG 인스턴스(PRO 6000 이면 1g.24gb)를 그 자리에서 만들어 붙인다.
         슬롯 수(기본 4) = 동시에 살아 있는 MIG 인스턴스 수.

stdlib + kubectl 만 쓴다 (호스트의 아무 python3 로 실행 가능).
결과: <out>/requests.csv (요청별 시각), events.jsonl (이벤트 로그), summary.txt
"""
import argparse
import csv
import json
import os
import random
import re
import signal
import subprocess
import sys
import time
from collections import deque
from datetime import datetime, timezone

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from models import MODELS  # noqa: E402

LABEL_APP = "onedgex-scenario"


def kubectl(*args, input=None, check=True):
    p = subprocess.run(["kubectl", *args], input=input, capture_output=True, text=True)
    if check and p.returncode != 0:
        raise RuntimeError(f"kubectl {' '.join(args)}: {p.stderr.strip()}")
    return p.stdout


def k8s_time(s):
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).timestamp() if s else None


def dns_name(s):
    return re.sub(r"[^a-z0-9-]", "-", s.lower())


def pod_manifest(a, req):
    model = req["model"]
    mounts = [  # 호스트 경로를 같은 경로로 (읽기 전용)
        ("pyenv", a.pyenv), ("scripts", a.scripts_dir), ("hf", a.hf_home), ("torch", a.torch_home)]
    rw_mounts, prof_env = [], {}
    if a.profiler in ("sampling", "coz"):
        # gpu_perf 트레이서를 LD_PRELOAD 로 붙인다. 호스트 빌드 .so 가 ubuntu 이미지에서 그대로
        # 로드되고(glibc 동일), libcupti 는 edge env 의 pip 휠(cu12.8, 호스트 CUDA 와 같은 버전).
        # 파드마다 python 이 같은 pid 라 <pid>.* 파일이 겹치므로 출력 디렉토리를 파드별로 나눈다.
        mounts.append(("gpuperf", a.gpuperf))
        rw_mounts.append(("profile", a.profile_dir))
        prof_env = {
            "LD_PRELOAD": f"{a.gpuperf}/lib/libgpuperf.so",
            "LD_LIBRARY_PATH": a.cupti_dir,
            "GPUPERF_OUT": f"{a.profile_dir}/{req['pod']}",
        }
        if a.profiler == "coz":
            # online COZ: GPU stream(커널의 99.7~100% 가 도는 7번)을 p% 빠르게 한 것처럼 나머지를 늦추는
            # 라운드를 p 를 바꿔 가며 돌린다. 진행은 job.py 의 progress point(토큰 / UNet 블록)로 잰다.
            prof_env.update({"GPUPERF_COZ": a.coz_target, "GPUPERF_COZ_PS": a.coz_ps,
                             "GPUPERF_COZ_ROUND_MS": str(a.coz_round_ms), "GPUPERF_COZ_WARMUP_MS": "0"})
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {
            "name": req["pod"], "namespace": a.namespace,
            "labels": {"app": LABEL_APP, "onedgex/run": a.run_id, "onedgex/model": dns_name(model)},
            "annotations": {"nvidia.com/vgpu-mode": "mig"},
        },
        "spec": {
            "restartPolicy": "Never",
            "runtimeClassName": "nvidia",
            "terminationGracePeriodSeconds": 5,
            "securityContext": {"runAsUser": a.uid, "runAsGroup": a.gid},
            "containers": [{
                "name": "job",
                "image": a.image,
                "command": [f"{a.pyenv}/bin/python", f"{a.scripts_dir}/job.py", "--model", model,
                            "--cv-batch", str(a.cv_batch), "--llm-tokens", str(a.llm_tokens),
                            "--sd-steps", str(a.sd_steps), "--audio-tokens", str(a.audio_tokens)],
                "env": [{"name": k, "value": v} for k, v in {
                    # 컨테이너엔 uid 의 passwd 항목이 없어 getpass.getuser() 가 실패 → env 로 준다
                    "HOME": "/tmp", "USER": a.user, "LOGNAME": a.user,
                    "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
                    "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
                    "HF_HOME": a.hf_home, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                    "HF_MODULES_CACHE": "/tmp/hf_modules", "TORCH_HOME": a.torch_home,
                    "TRANSFORMERS_VERBOSITY": "error",
                    # edge env 의 furiosa(RNGD) torch 백엔드 플러그인은 파드 안에서 로드 실패
                    "TORCH_DEVICE_BACKEND_AUTOLOAD": "0",
                    **prof_env,
                }.items()],
                "resources": {
                    "limits": {"nvidia.com/gpu": "1", "nvidia.com/gpumem": str(req.get("gpumem", a.gpumem)),
                               "memory": "64Gi"},
                    "requests": {"cpu": "2", "memory": "8Gi"},
                },
                "volumeMounts": [{"name": n, "mountPath": p, "readOnly": True} for n, p in mounts]
                              + [{"name": n, "mountPath": p} for n, p in rw_mounts],
            }],
            "volumes": [{"name": n, "hostPath": {"path": p, "type": "Directory"}}
                        for n, p in mounts + rw_mounts],
        },
    }


def make_requests(a):
    rng = random.Random(a.seed)
    order = [m for m in a.models for _ in range(a.reqs_per_model)]
    rng.shuffle(order)
    t, reqs, seen = 0.0, [], {}
    for i, m in enumerate(order):
        t += rng.expovariate(a.arrival_rate)
        r = {"id": i, "model": m, "kind": MODELS[m][0], "pod": f"r{i:04d}-{dns_name(m)}", "arrive_t": round(t, 3)}
        if a.gpumem_cycle:  # 모델마다 k 번째 요청은 cycle[k % n] 크기 → MIG 크기를 시간상 교차해서 섞는다
            k = seen[m] = seen.get(m, -1) + 1
            r["gpumem"] = a.gpumem_cycle[k % len(a.gpumem_cycle)]
        reqs.append(r)
    return reqs


def mig_alloc(pod):
    raw = pod["metadata"].get("annotations", {}).get("hami.io/vgpu-mig-allocations")
    try:
        x = json.loads(raw)[0]
        return x.get("profile", ""), x.get("placement", {}).get("start", ""), x.get("migUUID", "")
    except Exception:
        return "", "", ""


def pct(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(round(p / 100 * (len(xs) - 1))))] if xs else float("nan")


def gpuperf_analyze(a, reqs, workers=8):
    """요청별 트레이스에 gpuperf report/folded 를 주기(-c) 로 돌리고 헤더/flat 표를 읽어 둔다."""
    from concurrent.futures import ThreadPoolExecutor
    gp = os.path.join(a.gpuperf, "bin", "gpuperf")
    period = str(a.period_ns)

    def one(r):
        d = os.path.join(a.profile_dir, r["pod"])
        if not os.path.isdir(d) or not any(f.endswith(".meta.json") for f in os.listdir(d)):
            r["prof_error"] = "트레이스 없음"
            return
        rep = subprocess.run([gp, "report", "-i", d, "-c", period, "--min-pct", "0.5"],
                             capture_output=True, text=True)
        with open(os.path.join(d, "report.txt"), "w") as f:
            f.write(rep.stdout)
        subprocess.run([gp, "folded", "-i", d, "-c", period, "-o", os.path.join(d, "folded.txt")],
                       capture_output=True, text=True)
        m = re.search(r"~(\d+) samples, ([\d.]+) ms GPU time total", rep.stdout)
        if not m:
            r["prof_error"] = (rep.stderr.strip() or "report 파싱 실패")[:200]
            return
        r["gpu_samples"], r["gpu_ms"] = int(m.group(1)), float(m.group(2))
        r["kernels"] = {}
        for line in rep.stdout.splitlines():  # flat 표: "  57.18%   8.595   600  [GPU] name"
            k = re.match(r"\s+[\d.]+%\s+([\d.]+)\s+\d+\s+(.+)$", line)
            if k:
                r["kernels"][k.group(2)] = float(k.group(1))
            elif line.startswith("# Callchain"):
                break

    with ThreadPoolExecutor(workers) as ex:
        list(ex.map(one, [r for r in reqs if r.get("status") == "ok"]))


def summarize(a, reqs, t0, timeline):
    ok = [r for r in reqs if r.get("status") == "ok"]
    fail = [r for r in reqs if r.get("status") not in ("ok", None)]
    lines = []
    w = lines.append
    w(f"run {a.run_id}: {len(reqs)} 요청 ({len(a.models)} 모델 x {a.reqs_per_model}), "
      f"도착률 {a.arrival_rate}/s, 슬롯 {a.slots}, FIFO, seed {a.seed}")
    w(f"완료 {len(ok)}  실패 {len(fail)}")
    if ok:
        span = max(r["end_t"] for r in ok) - min(r["arrive_t"] for r in reqs)
        busy = sum(r["end_t"] - r["admit_t"] for r in ok)
        w(f"makespan {span:.0f}s  처리율 {len(ok) / span * 60:.1f} req/min  "
          f"슬롯 점유율 {busy / (a.slots * span) * 100:.1f}%  "
          f"최대 큐 길이 {max(q for _, q, _ in timeline)}  최대 동시 실행 {max(c for _, _, c in timeline)}")
        w("")
        w(f"{'model':20s} {'n':>3s} {'fail':>4s} {'wait_avg':>9s} {'wait_p95':>9s} {'startup':>8s} "
          f"{'run':>7s} {'load':>7s} {'infer':>7s} {'turn_p95':>9s}  (초)")
        for m in a.models:
            rs = [r for r in ok if r["model"] == m]
            nf = sum(1 for r in fail if r["model"] == m)
            if not rs:
                w(f"{m:20s} {0:3d} {nf:4d}")
                continue
            avg = lambda k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
            w(f"{m:20s} {len(rs):3d} {nf:4d} {avg('wait_s'):9.1f} {pct([r['wait_s'] for r in rs], 95):9.1f} "
              f"{avg('startup_s'):8.1f} {avg('run_s'):7.1f} {avg('load_s'):7.1f} {avg('infer_s'):7.2f} "
              f"{pct([r['turnaround_s'] for r in rs], 95):9.1f}")
        w("")
        w("MIG 배치 (HAMi 가 고른 profile/placement 별 처리 건수):")
        slots = {}
        for r in ok:
            k = f"{r.get('mig_profile', '?')}@{r.get('mig_start', '?')}"
            slots[k] = slots.get(k, 0) + 1
        for k in sorted(slots):
            w(f"  {k:16s} {slots[k]}")
    if a.profiler == "sampling" and ok:
        w("")
        w(f"gpuperf sampling: 주기 {a.period_ns} ns (-c), 트레이스 {a.profile_dir}/<파드>/")
        w(f"{'model':20s} {'traced':>6s} {'gpu_ms':>9s} {'samples':>11s}  top kernel (모델 GPU 시간 중 %)")
        for m in a.models:
            rs = [r for r in ok if r["model"] == m and "gpu_ms" in r]
            if not rs:
                w(f"{m:20s} {0:6d}")
                continue
            tot = {}
            for r in rs:
                for k, v in r["kernels"].items():
                    tot[k] = tot.get(k, 0) + v
            gms = sum(r["gpu_ms"] for r in rs)
            top = max(tot, key=tot.get) if tot else "-"
            share = 100 * tot[top] / gms if tot and gms else 0
            w(f"{m:20s} {len(rs):6d} {gms / len(rs):9.1f} {sum(r['gpu_samples'] for r in rs) / len(rs):11.0f}  "
              f"{share:5.1f}% {top[:70]}")
        nerr = [r for r in ok if r.get("prof_error")]
        if nerr:
            w(f"  트레이스 분석 실패 {len(nerr)}건 (예: {nerr[0]['pod']}: {nerr[0]['prof_error']})")
        w("  gpu_ms/samples 는 요청 1건 평균. 커널 시간은 전수 기록이라 주기와 무관하고,")
        w("  주기는 샘플 수(gpu_ms/주기)와 gpuperf script 의 샘플 간격을 정한다.")
    if a.profiler == "coz" and getattr(a, "causal", None):
        w("")
        w(f"online COZ virtual speedup (target {a.coz_target}, gpuperf coz 집계, 인접 baseline 비교):")
        w(f"{'model':20s} {'pods':>5s}  GPU 가속 x → 추론 진행 속도 향상 y")
        for m in a.models:
            v = a.causal["virtual"].get(m)
            if not v or not v["curve"]:
                w(f"{m:20s} {'-':>5s}  (progress point 없음 — CV 는 배치 1회라 라운드가 안 생김)")
                continue
            cells = "  ".join(f"x={int(p)}% → {c['y']:+.1f}% (±{c['sd']:.1f}, n={c['n']})"
                              for p, c in sorted(v["curve"].items(), key=lambda kv: float(kv[0])))
            w(f"{m:20s} {v['pods']:5d}  {cells}")
        w(f"  COZ 뷰어 입력: {a.out}/causal.coz")
    if fail:
        w("")
        w("실패 예시:")
        for r in fail[:5]:
            w(f"  {r['pod']}: {r.get('error', '')[:300]}")
    w("")
    w("열 설명: wait=도착→파드 생성(큐 대기), startup=파드 생성→컨테이너 시작(HAMi 스케줄+MIG 생성),")
    w("         run=컨테이너 실행, load/infer=파드 안 모델 로드/추론, turn=도착→완료")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--reqs-per-model", type=int, default=50)
    ap.add_argument("--arrival-rate", type=float, default=0.5, help="전체 도착률 (req/s)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--slots", type=int, default=4, help="동시 실행 수 = MIG 인스턴스 수")
    ap.add_argument("--gpumem", type=int, default=20000, help="파드당 nvidia.com/gpumem (MiB)")
    ap.add_argument("--gpumem-cycle", default="", help="모델별 요청마다 돌려 쓸 gpumem 목록 (예: 20000,40000,80000 = 1g,2g,4g)")
    ap.add_argument("--namespace", default="onedgex")
    ap.add_argument("--image", default="ubuntu:24.04")
    ap.add_argument("--pyenv", required=True)
    ap.add_argument("--hf-home", required=True)
    ap.add_argument("--torch-home", required=True)
    ap.add_argument("--uid", type=int, default=os.getuid())
    ap.add_argument("--gid", type=int, default=os.getgid())
    ap.add_argument("--user", default=os.environ.get("USER", "onedgex"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--cv-batch", type=int, default=32)
    ap.add_argument("--llm-tokens", type=int, default=128)
    ap.add_argument("--sd-steps", type=int, default=20)
    ap.add_argument("--audio-tokens", type=int, default=256)
    ap.add_argument("--poll", type=float, default=0.5)
    ap.add_argument("--profiler", choices=["none", "sampling", "coz"], default="none")
    ap.add_argument("--coz-target", default="stream:7")
    ap.add_argument("--coz-ps", default="0,25,0,50,0,75", help="라운드마다 돌릴 virtual speedup %% (0 = baseline)")
    ap.add_argument("--coz-round-ms", type=int, default=300)
    ap.add_argument("--period-ns", type=int, default=1000000, help="gpuperf -c (GPU 시간 ns 당 샘플 1개)")
    ap.add_argument("--gpuperf", default=os.path.expanduser("~/Edge/gpu_perf"))
    ap.add_argument("--cupti-dir", default="", help="파드에서 쓸 libcupti 디렉토리 (기본: pyenv 의 nvidia/cuda_cupti/lib)")
    a = ap.parse_args()
    a.models = [m for m in a.models.split(",") if m]
    a.gpumem_cycle = [int(x) for x in a.gpumem_cycle.split(",") if x]
    if not a.cupti_dir:
        import glob as _glob
        found = sorted(_glob.glob(os.path.join(a.pyenv, "lib", "python3*", "site-packages", "nvidia", "cuda_cupti", "lib")))
        a.cupti_dir = found[0] if found else ""
    bad = [m for m in a.models if m not in MODELS]
    if bad:
        sys.exit(f"모르는 모델: {bad} (가능: {list(MODELS)})")
    a.scripts_dir = os.path.dirname(os.path.abspath(__file__))
    a.run_id = time.strftime("%Y%m%d-%H%M%S")
    os.makedirs(a.out, exist_ok=True)
    a.profile_dir = os.path.join(os.path.abspath(a.out), "profile")
    if a.profiler in ("sampling", "coz"):
        os.makedirs(a.profile_dir, exist_ok=True)  # hostPath 를 kubelet 이 만들면 root 소유가 됨

    kubectl("create", "namespace", a.namespace, check=False)
    kubectl("delete", "pods", "-n", a.namespace, "-l", f"app={LABEL_APP}", "--wait=true", check=False)

    reqs = make_requests(a)
    arrivals = deque(reqs)
    queue, running = deque(), {}
    timeline = []  # (t, 큐 길이, 실행 중)
    ev = open(os.path.join(a.out, "events.jsonl"), "w")
    t0 = time.time()
    with open(os.path.join(a.out, "run.json"), "w") as f:  # viewer.py 가 읽는다
        json.dump({"run_id": a.run_id, "t0_epoch": t0, "models": a.models, "slots": a.slots,
                   "reqs_per_model": a.reqs_per_model, "gpumem_cycle": a.gpumem_cycle, "arrival_rate": a.arrival_rate, "seed": a.seed,
                   "profiler": a.profiler, "period_ns": a.period_ns, "gpuperf": a.gpuperf}, f, indent=1)

    def event(kind, r, **kw):
        ev.write(json.dumps({"t": round(time.time() - t0, 3), "ev": kind, "id": r["id"],
                             "model": r["model"], **kw}) + "\n")
        ev.flush()

    def cleanup(*_):
        print("\n중단 — 이번 run 파드 삭제", flush=True)
        kubectl("delete", "pods", "-n", a.namespace, "-l", f"onedgex/run={a.run_id}", "--wait=false", check=False)
        sys.exit(1)
    signal.signal(signal.SIGINT, cleanup)
    signal.signal(signal.SIGTERM, cleanup)

    print(f"run {a.run_id}: {len(reqs)} 요청, 마지막 도착 t={reqs[-1]['arrive_t']:.0f}s, "
          f"슬롯 {a.slots}, 결과 → {a.out}", flush=True)
    done, last_print = 0, -1e9
    while done < len(reqs):
        now = time.time() - t0
        while arrivals and arrivals[0]["arrive_t"] <= now:
            r = arrivals.popleft()
            queue.append(r)
            event("arrive", r)

        if running:
            pods = json.loads(kubectl("get", "pods", "-n", a.namespace, "-l", f"onedgex/run={a.run_id}",
                                      "-o", "json"))["items"]
            for pod in pods:
                name = pod["metadata"]["name"]
                r = running.get(name)
                if r is None:
                    continue
                st = pod.get("status", {})
                phase = st.get("phase")
                if not r.get("mig_uuid"):  # migUUID 는 Allocate 뒤에 채워진다
                    r["mig_profile"], r["mig_start"], r["mig_uuid"] = mig_alloc(pod)
                cs = (st.get("containerStatuses") or [{}])[0].get("state", {})
                if "running" in cs and "start_seen" not in r:
                    r["start_seen"] = True
                    event("start", r, mig=f"{r['mig_profile']}@{r['mig_start']}")
                if phase == "Pending" and now - r["admit_t"] > 180 and not r.get("warned"):
                    r["warned"] = True
                    conds = [c.get("message", "") for c in st.get("conditions", []) if c.get("message")]
                    print(f"  경고: {name} 이 3분째 Pending: {conds[:1]}", flush=True)
                if phase in ("Succeeded", "Failed"):
                    term = cs.get("terminated", {})
                    log = kubectl("logs", "-n", a.namespace, name, check=False)
                    res = next((json.loads(l[7:]) for l in reversed(log.splitlines())
                                if l.startswith("RESULT ")), None)
                    r["done_t"] = round(now, 3)
                    r["start_t"] = round(k8s_time(term.get("startedAt")) - t0, 3) if term.get("startedAt") else now
                    r["end_t"] = round(k8s_time(term.get("finishedAt")) - t0, 3) if term.get("finishedAt") else now
                    if phase == "Succeeded" and res:
                        r["status"] = "ok"
                        for k in ("load_s", "infer_s", "import_s", "total_s", "peak_mem_gb", "peak_reserved_gb", "device"):
                            r[k] = res.get(k)
                    else:
                        r["status"] = "failed"
                        r["error"] = " | ".join(log.strip().splitlines()[-3:]) or term.get("reason", "")
                    r["wait_s"] = round(r["admit_t"] - r["arrive_t"], 3)
                    r["startup_s"] = round(r["start_t"] - r["admit_t"], 3)
                    r["run_s"] = round(r["end_t"] - r["start_t"], 3)
                    r["turnaround_s"] = round(r["end_t"] - r["arrive_t"], 3)
                    event("finish", r, status=r["status"], run_s=r["run_s"])
                    kubectl("delete", "pod", "-n", a.namespace, name, "--wait=false", check=False)
                    del running[name]
                    done += 1

        while queue and len(running) < a.slots:  # FIFO: 맨 앞부터
            r = queue.popleft()
            kubectl("create", "-f", "-", input=json.dumps(pod_manifest(a, r)))
            r["admit_t"] = round(time.time() - t0, 3)
            running[r["pod"]] = r
            event("admit", r, queue_len=len(queue))

        timeline.append((round(now, 1), len(queue), len(running)))
        if now - last_print >= 15:
            last_print = now
            nfail = sum(1 for r in reqs if r.get("status") == "failed")
            print(f"[t={now:6.0f}s] 도착 {len(reqs) - len(arrivals):4d}/{len(reqs)}  큐 {len(queue):4d}  "
                  f"실행 {len(running)}  완료 {done:4d} (실패 {nfail})", flush=True)
        time.sleep(a.poll)

    ev.close()
    if a.profiler == "sampling":
        print(f"\ngpuperf 분석 중 (요청 {done}건, -c {a.period_ns}) ...", flush=True)
        gpuperf_analyze(a, reqs)
    causal = None
    if a.profiler == "coz":
        import causal as causal_mod
        print("\nonline COZ 라운드 집계 중 ...", flush=True)
    cols = ["id", "model", "kind", "pod", "status", "arrive_t", "admit_t", "start_t", "end_t", "done_t",
            "wait_s", "startup_s", "run_s", "turnaround_s", "import_s", "load_s", "infer_s", "total_s",
            "peak_mem_gb", "peak_reserved_gb", "mig_profile", "mig_start", "mig_uuid", "device", "gpu_ms", "gpu_samples", "error"]
    with open(os.path.join(a.out, "requests.csv"), "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(reqs)
    with open(os.path.join(a.out, "timeline.csv"), "w") as f:
        f.write("t,queue_len,running\n" + "".join(f"{t},{q},{c}\n" for t, q, c in timeline))
    if a.profiler == "coz":
        text_coz, causal = causal_mod.build([a.out], a.gpuperf)
        with open(os.path.join(a.out, "causal.coz"), "w") as f:
            f.write(text_coz)
        with open(os.path.join(a.out, "causal.json"), "w") as f:
            json.dump(causal, f, indent=1)
    a.causal = causal
    text = summarize(a, reqs, t0, timeline)
    with open(os.path.join(a.out, "summary.txt"), "w") as f:
        f.write(text + "\n")
    print("\n" + text)


if __name__ == "__main__":
    main()
