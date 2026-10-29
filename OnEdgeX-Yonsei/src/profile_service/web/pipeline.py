"""웹 실제 실행: 이미지 한 장 -> KETI · 연세대 · 성균관대 흐름을 실제로 한 번 돈다.

  1 KETI       FIFO 대기열                 (KETI 스케줄러 대신 가장 단순한 FIFO: 도착 순서대로 한 번에 하나)
  2 KETI       -> 연세대 1-1 -> 1-2        gRPC Profile (그래프 분석: 메모리 · 연산량)
  3 연세대     -> 성균관대 1-1              skku_request.build_plan_request (배치별 그래프 분석 + fit_mem)
  4 성균관대   -> 연세대 1-2 계획안         SliceWise planner (integration/plan_scenario.py, MILP · gurobipy):
                                          1-1 -> SliceWise 카탈로그 -> 시나리오 (목표 처리량 = SLO) -> MIG 배치
  (장치는 사용자가 고름: gpu / npu. npu 면 3 · 4 를 건너뛰고 5 에서 PE 4 개 파티션 1 개)
  5 KETI       승인 -> k8s 파드             계획안 1 번째 배치의 프로파일 (A100 카탈로그 기준) 을 이 클러스터의
                                          PRO 6000 프로파일로 (같거나 큰 것) 바꿔 HAMi 가 MIG 를 만들어 붙임
  6 파드       이미지 분류 (resnet50, ImageNet 가중치) 를 xpu_perf 아래에서 -> top-5
  7 파드       -> 연세대 2-1 -> 2-2 (COZ)
끝나면 결과가 pod_requests 결과 폴더에 워크로드 하나로 남아 다른 화면이 그 값으로 바뀐다.
"""
from __future__ import annotations

import json
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "k8s"))

import client  # noqa: E402
import pod_requests  # noqa: E402
from skku_request import build_plan_request  # noqa: E402

UPLOADS = pod_requests.RUNTIME / "uploads"
NODE, DEVICE = "l40s-s3", "GPU0"
STEPS = [
    ("queue", "KETI", "FIFO 대기열"),
    ("profile", "KETI → 연세대", "1-1 → 1-2 연산량 프로파일 (그래프 분석)"),
    ("skku_req", "연세대 → 성균관대", "1-1 계획안 요청 (배치별 필요 메모리 · fit_mem)"),
    ("skku_plan", "성균관대 → 연세대", "1-2 파티션 계획안 (SliceWise planner)"),
    ("approve", "KETI", "승인 → k8s 파드 생성 (GPU: HAMi MIG / NPU: PE 파티션)"),
    ("run", "파드", "이미지 분류 + xpu_perf 기록"),
    ("coz", "파드 → 연세대", "2-1 → 2-2 성능 향상 예측 (COZ)"),
]


# 기록 중 COZ (causal.load_trace) 와 현황 화면 (app.measured) 이 읽는 파일. 나머지 (CPU 샘플 · 콜스택 · op 이름) 는 지운다
KEEP = ("*records.jsonl", "*launches.txt", "*corr2stack.txt", "*npu_counters.jsonl", "*npu_graphs.jsonl",
        "*.meta.json", "record.json")


def prune_recording(d: Path) -> None:
    keep = {p for pat in KEEP for p in d.glob(pat)}
    for p in d.iterdir() if d.is_dir() else ():
        if p.is_file() and p not in keep:
            p.unlink(missing_ok=True)


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


INTEGRATION = ROOT / "integration"
PLANNER_APP = ROOT / "mig-gpu-provisioning" / "k8s-extension-go" / "planner-engine" / "app"
A100_GIB = {"1g": 5, "2g": 10, "3g": 20, "4g": 20, "7g": 40}          # SliceWise A100 MIG 프로파일 메모리
PRO6000 = [("1g", "1g.24gb", 20000), ("2g", "2g.48gb", 40000), ("4g", "4g.96gb", 90000)]   # (slice, 프로파일, gpumem)


def to_cluster(a100_profile: str) -> tuple[str, int]:
    """A100 프로파일 (1g~7g) -> 이 클러스터 PRO 6000 의 같거나 큰 프로파일과 HAMi gpumem 요청."""
    g = int(a100_profile.rstrip("g"))
    for slices, profile, gpumem in PRO6000:
        if int(slices.rstrip("g")) >= g:
            return profile, gpumem
    return PRO6000[-1][1], PRO6000[-1][2]


def slicewise_plan(plan_request: dict, out: Path) -> dict:
    """성균관대 1-2: SliceWise planner 를 integration 코드 그대로 돌린다 (samples/infer1/run.sh 와 같은 순서).
    1-1 요청 -> 카탈로그 (profile_to_catalog.py) -> 시나리오 (GPU 1 장, 목표 처리량 = SLO) -> plan_scenario.py (MILP)."""
    import subprocess
    import yaml
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    py, wid = sys.executable, plan_request["workload"]["workload_id"]

    def sh(*args) -> str:   # integration 스크립트 (실패하면 stderr 를 그대로 올린다)
        r = subprocess.run([py, *args], cwd=INTEGRATION, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(f"{args[0]}: {(r.stderr or r.stdout)[-500:]}")
        return r.stdout
    (out / "plan_request.json").write_text(json.dumps(plan_request, ensure_ascii=False, indent=2))
    catalog = out / "resnet50_image.catalog.yaml"
    sh("profile_to_catalog.py", str(out / "plan_request.json"), "--device", "devices/a100-40gb.yaml", "--out", str(catalog))
    state = yaml.safe_load((PLANNER_APP / "mock" / "gpu-states" / "migrant-empty-9-a100.yaml").read_text())
    state["metadata"].update(scenario="onedgex-empty-1-a100", maxGpuCount=1,
                             migRulesRef=str(PLANNER_APP / "mock" / "mig-rules" / "a100-40gb.yaml"))
    state["gpus"] = state["gpus"][:1]                                   # 이 클러스터의 MIG GPU = 1 장
    (out / "gpu-state.yaml").write_text(yaml.safe_dump(state, sort_keys=False))
    target = float(plan_request["workload"]["slo"]["throughput_per_sec"])
    scenario = {
        "name": f"{wid}-slicewise", "description": f"{wid}: OnEdge 1-1 -> SliceWise planner",
        "policyRef": str(PLANNER_APP / "mock" / "policies" / "migrant-default.yaml"),
        "migRulesRef": str(PLANNER_APP / "mock" / "mig-rules" / "a100-40gb.yaml"),
        "sourceStateRef": str(out / "gpu-state.yaml"), "targetStateRef": "target0",
        "workloadOrder": ["resnet50_image"],
        "workloadRefs": {"resnet50_image": str(PLANNER_APP / "manifests" / "examples" / "workloadrequests" / "resnet50_image.yaml")},
        "profileCatalogRefs": {"resnet50_image": str(catalog)},
        "sourceArrival": {"resnet50_image": 0}, "targetArrival": {"resnet50_image": target},
        "transition": {"from": "source0", "to": "target0", "kind": "bootstrap"},
    }
    (out / "scenario.yaml").write_text(yaml.safe_dump(scenario, sort_keys=False, allow_unicode=True))
    log = sh("plan_scenario.py", str(out / "scenario.yaml"), "--out", str(out / "plan.json"))
    status = json.loads((out / "plan.json").read_text())["status"]
    lat = {(r["partition"], r["batchsize"]): r["latency_p95"] for r in plan_request["partition_predictions"]}
    placements, mu, instances = [], 0.0, []
    for gpu in status["targetState"]["gpus"]:
        for inst in gpu["instances"]:
            if inst.get("workload"):
                instances.append({"partition": inst["profile"], "slot": inst["start"], "batchsize": inst["batch"],
                                  "mu": float(inst.get("mu", 0.0))})
                placements.append({"node": NODE, "device": f"GPU{gpu['gpuId']}", "partition": inst["profile"],
                                   "partition_size_gib": A100_GIB.get(inst["profile"]), "slot": inst["start"],
                                   "batchsize": inst["batch"]})
                mu += float(inst.get("mu", 0.0))
    p95 = max((lat.get((p["partition"], p["batchsize"])) or 0) for p in placements) if placements else None
    slo = plan_request["workload"]["slo"]
    plans = [{"plan_id": f"{wid}-plan-1", "placements": placements, "expected_latency_p95": p95,
              "expected_throughput_per_sec": round(mu, 3),
              "slo": bool(placements) and mu >= slo["throughput_per_sec"] and p95 <= slo["latency_p95"],
              "reconfig_required": True}] if placements else []
    response = {"request_id": plan_request["request_id"], "workload_id": wid,
            "profile_version": plan_request["profile_version"], "planned_at": _now(),
            "status": "ok" if plans else "no_feasible_plan", "plans": plans,
            "planner": {"phase": status.get("phase"), "milp": (status.get("milp") or {}).get("status"),
                        "target_rps": target, "instances": instances,   # 배치마다 처리량 mu (명세 placements 밖)
                        "log": log.strip().splitlines()}}
    # 연세대 gRPC 서버가 이 워크로드의 2-2 plans 에 그대로 싣는다 (server.py Sample)
    (out / "response.json").write_text(json.dumps(response, ensure_ascii=False, indent=2))
    return response


class Run:
    def __init__(self, run_id: str, image: Path, model: str, grpc_target: str, store, device: str = "gpu"):
        self.id, self.image, self.model, self.grpc_target, self.store = run_id, image, model, grpc_target, store
        self.device = device                   # 사용자가 고른 장치: gpu (MIG) / npu (PE 파티션)
        self.steps = [{"key": k, "who": who, "title": t, "status": "pending"} for k, who, t in STEPS]
        self.result: dict = {}
        self.error = None
        self.started, self.enqueued = False, time.time()
        self.req11: dict | None = None

    def view(self) -> dict:
        return {"id": self.id, "model": self.model, "device": self.device, "image": f"/uploads/{self.image.name}", "steps": self.steps,
                "result": self.result or None, "error": self.error}   # 끝나기 전엔 null (빈 {} 는 화면이 "끝남" 으로 읽음)

    def _step(self, key: str, fn):
        s = next(x for x in self.steps if x["key"] == key)
        s.update(status="running", at=_now())
        t0 = time.time()
        try:
            s["detail"] = fn()
            s.update(status="done", ms=round((time.time() - t0) * 1000))
            return s["detail"]
        except Exception as exc:
            s.update(status="failed", ms=round((time.time() - t0) * 1000), detail={"error": str(exc)[-600:]})
            raise

    def go(self) -> None:
        self.started = True
        try:
            self._go()
        except Exception as exc:
            self.error = str(exc)[-600:]

    def _go(self) -> None:
        wid, stamp = self.id, datetime.now().strftime("%Y%m%d-%H%M%S")
        npu = self.device == "npu"
        workload = {"workload_id": wid, "kind": "INFER", "input_shape": [1, 3, 224, 224],
                    "precision": "bf16" if npu else "fp32",            # RNGD 는 bf16
                    "slo": {"latency_p95": "100", "throughput_per_sec": "100"}}
        req11 = {"request_id": f"keti-{stamp}-{wid}-p", "request_type": "profile", "model_id": self.model,
                 "model_type": "cv", "workload": workload}
        self.req11 = req11                     # 실행 중 화면 (app.Scenario.run_partial) 이 씀
        rid_s = f"keti-{stamp}-{wid}-s"

        q = next(x for x in self.steps if x["key"] == "queue")          # Runner 가 대기열에 넣을 때 시작
        q.update(status="done", ms=round((time.time() - self.enqueued) * 1000),
                 detail={**q.get("detail", {}), "started_at": _now()})
        resp12 = self._step("profile", lambda: client.send(req11, self.grpc_target, 600))
        stored = self.store.latest(wid) or {}
        if npu:   # SliceWise 는 GPU MIG 만 계획 -> 성균관대 단계 없음, KETI 가 PE 파티션 1 개를 그대로 할당
            plan_req = skku = None
            for key in ("skku_req", "skku_plan"):
                st = next(x for x in self.steps if x["key"] == key)
                st.update(status="skipped", at=_now(), ms=0,
                          detail={"note": "해당 없음: 성균관대 SliceWise planner 는 GPU MIG 만 (NPU 는 PE 파티션 1 개)"})
            chosen, a100, gpumem = {"plan_id": None}, None, None
        else:
            plan_req = self._step("skku_req", lambda: build_plan_request(req11, stored.get("profile_version", 1)))
            skku = self._step("skku_plan", lambda: slicewise_plan(plan_req, pod_requests.RUNTIME / "skku" / wid))
            if not skku["plans"]:
                raise RuntimeError("성균관대 계획안 없음 (no_feasible_plan)")
            chosen = skku["plans"][0]
            a100 = chosen["placements"][0]["partition"]
            _, gpumem = to_cluster(a100)          # 계획 (A100 카탈로그) -> 이 클러스터 PRO 6000 프로파일

        a = pod_requests.prepare(pod_requests.parser().parse_args(["--iters", "50", "--model", self.model]))
        manifest = pod_requests.manifest(a, self.device, wid=wid, gpumem=gpumem,
                                         run_args=f"--image-file {self.image}",
                                         request_args=f"--sample-only --request-id {rid_s}",
                                         cpu_samples=False)   # COZ 는 GPU/NPU 기록만 -> perf.data 안 만듦

        def approve():
            pod_requests.kubectl("delete", "pod", "-n", pod_requests.NS, wid, "--ignore-not-found", "--wait=true")
            pod_requests.kubectl("apply", "-f", "-", inp=json.dumps(manifest))
            for _ in range(120):
                pod = json.loads(pod_requests.kubectl("get", "pod", "-n", pod_requests.NS, wid, "-o", "json"))
                if npu and pod["status"].get("phase") in ("Running", "Succeeded"):
                    # 파티션 플러그인 (scripts/k8s/npu_plugin) 이 파드에 넣어 준 환경 변수 = 받은 PE 파티션
                    env = pod_requests.kubectl("exec", "-n", pod_requests.NS, wid, "--", "printenv", "FURIOSA_PARTITION").strip() \
                        if pod["status"]["phase"] == "Running" else "?"
                    return {"pod": wid, "partition": env, "resource": "furiosa.ai/rngd-4pe", "mem_gib": 24}
                alloc = pod["metadata"].get("annotations", {}).get("hami.io/vgpu-mig-allocations")
                if pod["status"].get("phase") in ("Running", "Succeeded") and alloc:
                    a0 = json.loads(alloc)[0]
                    return {"plan_id": chosen["plan_id"], "pod": wid, "gpumem_mib": gpumem, "planned": a100,
                            "mig": a0["profile"], "partition": f"MIG {a0['profile']}", "mem_gib": int(a0["profile"].split(".")[1].rstrip("gb")),
                            "slice_start": a0["placement"]["start"], "mig_uuid": a0["migUUID"]}
                if pod["status"].get("phase") == "Failed":
                    raise RuntimeError(self._events(wid))
                time.sleep(1)
            raise RuntimeError("파드가 120 초 안에 시작하지 않음: " + self._events(wid))

        self._step("approve", approve)

        def run():
            st, t0 = next(x for x in self.steps if x["key"] == "run"), time.time()
            for _ in range(1800):   # NPU 첫 컴파일 (CPU 8) 이 10 분을 넘을 수 있음
                m, sec = divmod(int(time.time() - t0), 60)
                st["detail"] = {"progress": f"RNGD 컴파일 · 추론 중 {m}분 {sec}초 (처음 한 번은 컴파일 약 13 분, 다음부터 캐시)"
                                if self.device == "npu" else f"추론 중 {m}분 {sec}초"}
                phase = json.loads(pod_requests.kubectl("get", "pod", "-n", pod_requests.NS, wid, "-o", "json"))["status"].get("phase")
                run_file = Path(a.results) / f"{wid}.run.json"
                if run_file.exists() and phase in ("Running", "Succeeded"):
                    return json.loads(run_file.read_text())
                if phase == "Failed":
                    raise RuntimeError(pod_requests.kubectl("logs", "-n", pod_requests.NS, wid)[-600:])
                time.sleep(1)
            raise RuntimeError("추론이 30 분 안에 끝나지 않음")

        run_out = self._step("run", run)

        def coz():
            res_file = Path(a.results) / f"{wid}.json"
            for _ in range(300):
                phase = json.loads(pod_requests.kubectl("get", "pod", "-n", pod_requests.NS, wid, "-o", "json"))["status"].get("phase")
                if phase == "Succeeded" and res_file.exists():
                    break
                if phase == "Failed":
                    raise RuntimeError(pod_requests.kubectl("logs", "-n", pod_requests.NS, wid)[-600:])
                time.sleep(1)
            out = json.loads(res_file.read_text())
            # 실행 전에 KETI 가 보낸 1-1 · 1-2 와 성균관대 계획을 같은 결과에 합친다 (다른 화면이 이 워크로드로)
            out["requests"]["1-1"] = req11
            out["responses"]["1-2"] = resp12
            out.update(plan_request=plan_req, plan=skku, image=self.image.name, top5=run_out.get("top5"))
            res_file.write_text(json.dumps(out, ensure_ascii=False, indent=2))
            if "2-2" not in out["responses"]:
                raise RuntimeError(out["errors"].get("2-2", "2-2 없음"))
            return {"request_id": rid_s, "coz_lines": out["responses"]["2-2"]["coz"].count("experiment")}

        self._step("coz", coz)
        # 정리: 끝난 파드 지우기, 기록은 COZ (records · launches · npu_counters) 와 화면 (npu_graphs) 이 읽는 것만 남김
        pod_requests.kubectl("delete", "pod", "-n", pod_requests.NS, wid, "--ignore-not-found", "--wait=false")
        for f in Path(a.samples).glob(f"{wid}*.perf.data"):
            f.unlink(missing_ok=True)
        prune_recording(Path(a.samples) / wid)
        ap = next(s for s in self.steps if s["key"] == "approve")["detail"]
        self.result = {"workload_id": wid, "top5": run_out.get("top5"), "ms_per_iter": run_out.get("ms_per_iter"),
                       "device": self.device, "partition": ap.get("partition"), "mig": ap.get("mig")}

    @staticmethod
    def _events(wid: str) -> str:
        return pod_requests.kubectl("get", "events", "-n", pod_requests.NS, "--field-selector",
                                    f"involvedObject.name={wid}", "-o", "custom-columns=REASON:.reason,MESSAGE:.message")


class Runner:
    """KETI 대기열 대신 가장 단순한 FIFO: 요청은 받는 대로 줄에 서고, 워커 하나가 도착 순서대로 하나씩 끝까지 돌린다
    (GPU 0 의 MIG 를 HAMi 가 만들고 지우므로 동시에 하나)."""

    def __init__(self, grpc_target: str, store):
        import queue
        self.grpc_target, self.store = grpc_target, store
        self.runs: dict[str, Run] = {}
        self.queue: "queue.Queue[Run]" = queue.Queue()
        threading.Thread(target=self._worker, daemon=True).start()

    def _worker(self) -> None:
        while True:
            self.queue.get().go()

    def start(self, data: bytes, filename: str, model: str, device: str = "gpu") -> Run:
        UPLOADS.mkdir(parents=True, exist_ok=True)
        run_id = "img-" + datetime.now().strftime("%H%M%S")
        while run_id in self.runs:                                       # 같은 초에 두 번
            run_id += "b"
        ext = Path(filename).suffix.lower() if Path(filename).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
        image = UPLOADS / f"{run_id}{ext}"
        image.write_bytes(data)
        run = Run(run_id, image, model, self.grpc_target, self.store, device if device in ("gpu", "npu") else "gpu")
        ahead = self.queue.qsize() + sum(1 for r in self.runs.values() if r.started and not r.result and not r.error)
        run.enqueued = time.time()
        run.steps[0].update(status="running", at=_now(),
                            detail={"workload_id": run_id, "model": model, "image": image.name, "ahead": ahead,
                                    "note": "FIFO 대기열 (KETI 스케줄러 대신, 도착 순서 · 한 번에 하나)"})
        self.runs[run_id] = run
        self.queue.put(run)
        return run
