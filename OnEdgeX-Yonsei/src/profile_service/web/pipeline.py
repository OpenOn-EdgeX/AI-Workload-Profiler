"""웹 실제 실행: 이미지 한 장 -> KETI · 연세대 · 성균관대 흐름을 실제로 한 번 돈다.

  1 KETI       대기열 등록                (대체: 이 클러스터엔 Kueue 가 없어 웹 앱이 대기열)
  2 KETI       -> 연세대 1-1 -> 1-2        gRPC Profile (그래프 분석: 메모리 · 연산량)
  3 연세대     -> 성균관대 1-1              skku_request.build_plan_request (배치별 그래프 분석 + fit_mem)
  4 성균관대   -> 연세대 1-2 계획안         (대체: 규칙 기반) fit_mem 이고 SLO 를 지키는 가장 작은 MIG
  5 KETI       승인 -> k8s 파드             HAMi 가 계획안의 MIG 프로파일을 만들어 붙임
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

UPLOADS = ROOT / "outputs" / "uploads"
NODE, DEVICE = "l40s-s3", "GPU0"
# 성균관대 카탈로그(A100) 의 파티션 -> 이 클러스터(PRO 6000)의 MIG 프로파일 · HAMi gpumem 요청 (그 프로파일을 고르는 크기)
MIG = {"1g": ("1g.24gb", 24, 20000), "2g": ("2g.48gb", 48, 40000), "4g": ("4g.96gb", 96, 90000)}
STEPS = [
    ("queue", "KETI", "대기열 등록"),
    ("profile", "KETI → 연세대", "1-1 → 1-2 연산량 프로파일 (그래프 분석)"),
    ("skku_req", "연세대 → 성균관대", "1-1 계획안 요청 (배치별 필요 메모리 · fit_mem)"),
    ("skku_plan", "성균관대 → 연세대", "1-2 파티션 계획안"),
    ("approve", "KETI", "승인 → k8s 파드 생성 (HAMi MIG)"),
    ("run", "파드", "이미지 분류 + xpu_perf 기록"),
    ("coz", "파드 → 연세대", "2-1 → 2-2 성능 향상 예측 (COZ)"),
]


def _now() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def plan(plan_request: dict) -> dict:
    """성균관대 1-2 대체 (규칙 기반): 요청 배치 행 중 이 클러스터에 있는 MIG 프로파일로,
    fit_mem 이고 SLO(지연 · 처리량)를 지키는 것 먼저, 그 안에서 작은 파티션 순."""
    slo = plan_request["workload"]["slo"]
    batch = plan_request["workload"]["input_shape"][0]
    plans = []
    for row in plan_request["partition_predictions"]:
        if row["batchsize"] != batch or row["partition"] not in MIG or not row["fit_mem"]:
            continue
        profile, gib, _ = MIG[row["partition"]]
        ok = row["latency_p95"] <= slo["latency_p95"] and row["throughput_per_sec"] >= slo["throughput_per_sec"]
        plans.append({"placements": [{"node": NODE, "device": DEVICE, "partition": profile, "partition_size_gib": gib,
                                      "slot": None, "batchsize": batch}],
                      "expected_latency_p95": row["latency_p95"],
                      "expected_throughput_per_sec": row["throughput_per_sec"],
                      "slo": ok, "reconfig_required": True})
    plans.sort(key=lambda p: (not p["slo"], p["placements"][0]["partition_size_gib"]))
    for i, p in enumerate(plans, 1):
        p["plan_id"] = f"{plan_request['workload']['workload_id']}-plan-{i}"
    return {"request_id": plan_request["request_id"], "workload_id": plan_request["workload"]["workload_id"],
            "profile_version": plan_request["profile_version"], "planned_at": _now(),
            "status": "ok" if plans else "no_feasible_plan",
            "plans": [{k: p[k] for k in ("plan_id", "placements", "expected_latency_p95",
                                         "expected_throughput_per_sec", "slo", "reconfig_required")} for p in plans]}


class Run:
    def __init__(self, run_id: str, image: Path, model: str, grpc_target: str, store):
        self.id, self.image, self.model, self.grpc_target, self.store = run_id, image, model, grpc_target, store
        self.steps = [{"key": k, "who": who, "title": t, "status": "pending"} for k, who, t in STEPS]
        self.result: dict = {}
        self.error = None

    def view(self) -> dict:
        return {"id": self.id, "model": self.model, "image": f"/uploads/{self.image.name}", "steps": self.steps,
                "result": self.result, "error": self.error}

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
        try:
            self._go()
        except Exception as exc:
            self.error = str(exc)[-600:]

    def _go(self) -> None:
        wid, stamp = self.id, datetime.now().strftime("%Y%m%d-%H%M%S")
        workload = {"workload_id": wid, "kind": "INFER", "input_shape": [1, 3, 224, 224], "precision": "fp32",
                    "slo": {"latency_p95": "100", "throughput_per_sec": "100"}}
        req11 = {"request_id": f"keti-{stamp}-{wid}-p", "request_type": "profile", "model_id": self.model,
                 "model_type": "cv", "workload": workload}
        rid_s = f"keti-{stamp}-{wid}-s"

        self._step("queue", lambda: {"workload_id": wid, "model": self.model, "image": self.image.name,
                                     "note": "대체: 클러스터에 Kueue 가 없어 웹 앱 대기열"})
        resp12 = self._step("profile", lambda: client.send(req11, self.grpc_target, 600))
        stored = self.store.latest(wid) or {}
        plan_req = self._step("skku_req", lambda: build_plan_request(req11, stored.get("profile_version", 1)))
        skku = self._step("skku_plan", lambda: {**plan(plan_req), "note": "대체: 성균관대 planner 대신 규칙 기반"})
        if not skku["plans"]:
            raise RuntimeError("성균관대 계획안 없음 (no_feasible_plan)")
        chosen = skku["plans"][0]
        part = chosen["placements"][0]["partition"]
        gpumem = next(v[2] for v in MIG.values() if v[0] == part)

        a = pod_requests.prepare(pod_requests.parser().parse_args(["--iters", "50", "--model", self.model]))
        manifest = pod_requests.manifest(a, "gpu", wid=wid, gpumem=gpumem,
                                         run_args=f"--image-file {self.image}",
                                         request_args=f"--sample-only --request-id {rid_s}")

        def approve():
            pod_requests.kubectl("delete", "pod", "-n", pod_requests.NS, wid, "--ignore-not-found", "--wait=true")
            pod_requests.kubectl("apply", "-f", "-", inp=json.dumps(manifest))
            for _ in range(120):
                pod = json.loads(pod_requests.kubectl("get", "pod", "-n", pod_requests.NS, wid, "-o", "json"))
                alloc = pod["metadata"].get("annotations", {}).get("hami.io/vgpu-mig-allocations")
                if pod["status"].get("phase") in ("Running", "Succeeded") and alloc:
                    a0 = json.loads(alloc)[0]
                    return {"plan_id": chosen["plan_id"], "pod": wid, "gpumem_mib": gpumem,
                            "mig": a0["profile"], "slice_start": a0["placement"]["start"], "mig_uuid": a0["migUUID"]}
                if pod["status"].get("phase") == "Failed":
                    raise RuntimeError(self._events(wid))
                time.sleep(1)
            raise RuntimeError("파드가 120 초 안에 시작하지 않음: " + self._events(wid))

        self._step("approve", approve)

        def run():
            for _ in range(600):
                phase = json.loads(pod_requests.kubectl("get", "pod", "-n", pod_requests.NS, wid, "-o", "json"))["status"].get("phase")
                run_file = Path(a.results) / f"{wid}.run.json"
                if run_file.exists() and phase in ("Running", "Succeeded"):
                    return json.loads(run_file.read_text())
                if phase == "Failed":
                    raise RuntimeError(pod_requests.kubectl("logs", "-n", pod_requests.NS, wid)[-600:])
                time.sleep(1)
            raise RuntimeError("추론이 10 분 안에 끝나지 않음")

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
        self.result = {"workload_id": wid, "top5": run_out.get("top5"), "ms_per_iter": run_out.get("ms_per_iter"),
                       "mig": next(s for s in self.steps if s["key"] == "approve")["detail"]["mig"]}

    @staticmethod
    def _events(wid: str) -> str:
        return pod_requests.kubectl("get", "events", "-n", pod_requests.NS, "--field-selector",
                                    f"involvedObject.name={wid}", "-o", "custom-columns=REASON:.reason,MESSAGE:.message")


class Runner:
    """한 번에 하나 (GPU 0 MIG 를 HAMi 가 만들고 지운다)."""

    def __init__(self, grpc_target: str, store):
        self.grpc_target, self.store = grpc_target, store
        self.runs: dict[str, Run] = {}
        self._lock = threading.Lock()

    def start(self, data: bytes, filename: str, model: str) -> Run:
        if any(r.error is None and not r.result for r in self.runs.values()):
            raise RuntimeError("이미 실행 중인 요청이 있음")
        UPLOADS.mkdir(parents=True, exist_ok=True)
        run_id = "img-" + datetime.now().strftime("%H%M%S")
        ext = Path(filename).suffix.lower() if Path(filename).suffix.lower() in (".jpg", ".jpeg", ".png", ".webp") else ".jpg"
        image = UPLOADS / f"{run_id}{ext}"
        image.write_bytes(data)
        run = Run(run_id, image, model, self.grpc_target, self.store)
        self.runs[run_id] = run
        threading.Thread(target=run.go, daemon=True).start()
        return run
