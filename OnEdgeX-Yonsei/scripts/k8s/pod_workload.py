#!/usr/bin/env python3
"""워크로드 파드 안에서 도는 것: KETI 파드가 연세대에 요청하는 흐름 그대로.

  run      resnet50 추론을 --iters 번 (xpuperf record 아래에서 돌아 기록이 <sample-root>/<workload_id> 에 남는다)
             cpu : torch CPU (파드에 준 CPU 코어 수만큼 스레드)
             gpu : HAMi 가 붙인 MIG 인스턴스 (cuda) 에서 fp32
             npu : device plugin 이 준 PE 파티션 (FURIOSA_TORCH_DEVICE, 예 furiosa:1 = npu0 pe4-7) 에서 bf16
             --image-file 을 주면 그 이미지를 ImageNet 사전학습 가중치로 분류 (top-5 를 결과에 남김, gpu / npu / cpu)
  request  기록이 끝난 뒤 연세대 서버로 1-1 (Profile) · 2-1 (Sample) 을 보내고 응답을 파드 로그 · <out> 에 남긴다
             --sample-only: 1-1 은 KETI 가 실행 전에 이미 보낸 경우 (웹 실제 실행 흐름) 2-1 만

pod_requests.py 가 이 스크립트로 파드를 만든다.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def _coz_progress():
    """coz run (COZ 인과 프로파일러) 아래면 추론 1회마다 올릴 진행점 카운터, 아니면 None.

    coz.h 의 COZ_PROGRESS_NAMED("iteration") 와 같다: libcoz 의 _coz_get_counter(1 = throughput, 이름) 가
    돌려주는 {count, backoff} 의 count 를 올린다. coz 없이 돌면 심볼이 없어 None (OFF 에선 아무 일도 안 함).
    """
    import ctypes
    try:
        get = ctypes.CDLL(None)._coz_get_counter
    except AttributeError:
        return None
    get.restype = ctypes.POINTER(ctypes.c_size_t * 2)
    get.argtypes = [ctypes.c_int, ctypes.c_char_p]
    return get(1, b"iteration")


def run(a) -> None:
    import torch
    t0 = time.time()
    if a.device == "npu":
        import importlib.util
        spec = importlib.util.spec_from_file_location("bench", ROOT / "src" / "furiosa" / "bench.py")
        bench = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(bench)
        dev = os.environ.get("FURIOSA_TORCH_DEVICE", "furiosa:0")
        fusion = int(os.environ.get("FURIOSA_PE_GROUP", "4"))
        # 컴파일 결과는 레포 outputs/furiosa_artifacts/cv/<model>/compiler 에 둔다 (~/.cache 아님): 있으면 컴파일 없이 그대로 씀.
        # summary (xpuperf 가 켬) 는 캐시 키의 일부라 그대로 유지
        from furiosa.torch import config as fcfg
        fcfg.set_cache_config(fcfg.CacheConfig(
            root_dir=str(ROOT / "outputs" / "furiosa_artifacts" / "cv" / a.model / "compiler"),
            summary=fcfg.get_cache_config().summary))
        if a.image_file:   # 사전학습 가중치 + 그 이미지 (RNGD 는 bf16)
            import torchvision
            model, x0 = _model_and_input(a, torchvision)
            model = bench.prepare_for_rngd(model).to(torch.bfloat16)
            example = (x0.to(torch.bfloat16),)
        else:
            model, example = bench.build_model(a.model, a.image, "bf16")
        runnable, _ = bench.compile_for_rngd(model, example, dev, fusion)
        x = [t.to(dev) for t in example]
        step = lambda: runnable(*x)  # noqa: E731
        sync = lambda r: (r[0] if isinstance(r, (list, tuple)) else r).to("cpu")  # noqa: E731
        where = f"{os.environ.get('FURIOSA_PARTITION', '?')} ({dev}, fusion {fusion})"
    elif a.device == "gpu":
        import torchvision
        model, x = _model_and_input(a, torchvision)
        model, x = model.cuda(), x.cuda()
        step = lambda: model(x)  # noqa: E731
        sync = lambda r: torch.cuda.synchronize()  # noqa: E731
        where = f"{torch.cuda.get_device_name(0)} ({os.environ.get('NVIDIA_VISIBLE_DEVICES', '?')})"
    else:
        import torchvision
        torch.set_num_threads(a.threads)
        model, x = _model_and_input(a, torchvision)
        step = lambda: model(x)  # noqa: E731
        sync = lambda r: r  # noqa: E731
        where = f"cpu ({a.threads} threads)"
    if a.e2e:   # 요청 1건 = CPU 전처리 + 장치 추론 + CPU 후처리 (실제 추론 서비스처럼)
        step = _e2e_step(a, torch, step, x, sync if a.device == "npu" else (lambda r: r))
        where += ", 요청 단위 (전처리 + 추론 + 후처리)"
    coz = _coz_progress()
    print(f"[run] {a.model} on {where}, 준비 {time.time() - t0:.1f}s"
          + (", COZ 진행점 iteration 사용" if coz else ""), flush=True)
    with torch.no_grad():
        r = step()
        sync(r)
        t1 = time.time()
        for _ in range(a.iters):
            r = step()
            if coz:
                coz.contents[0] += 1
        sync(r)
    dt = (time.time() - t1) / a.iters * 1e3
    print(f"[run] {a.iters} 회, {dt:.2f} ms/회", flush=True)
    top5 = _top5(a, sync(r) if a.device == "npu" else r) if a.image_file else None
    if top5:
        print("[run] top-5: " + ", ".join(f"{c} {p:.1%}" for c, p in top5), flush=True)
    if a.out:   # request 단계가 결과에 합친다 (현황 화면의 현재 값)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).with_suffix(".run.json").write_text(json.dumps(
            {"where": where, "iters": a.iters, "ms_per_iter": dt, "setup_s": t1 - t0, "top5": top5},
            ensure_ascii=False))


def _e2e_step(a, torch, step, x, to_host):
    """--e2e: 추론 1회를 요청 1건으로. 매번 같은 원본 이미지 (무작위, 480x640 RGB) 를
    CPU 에서 전처리 (Resize 256 -> CenterCrop -> 텐서 -> ImageNet 정규화) 해 장치 입력에 넣고,
    추론한 logits 를 CPU 로 가져와 softmax -> top-5 (후처리). 장치 입력 모양 · 정밀도는 그대로.
    CPU 처리는 스레드 1개 (작은 텐서라 충분, 공유 서버에서 다른 작업과의 CPU 경합에 덜 흔들림)."""
    torch.set_num_threads(1)
    import numpy as np
    from PIL import Image
    from torchvision import transforms as T
    img = Image.fromarray(np.random.default_rng(0).integers(0, 256, (480, 640, 3), dtype=np.uint8))
    pre = T.Compose([T.Resize(256), T.CenterCrop(a.image), T.ToTensor(),
                     T.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])])

    def e2e():
        if isinstance(x, list):   # NPU: step 이 읽는 입력 목록의 첫 텐서를 새 입력으로 바꾼다
            t = x[0]
            x[0] = pre(img).unsqueeze(0).expand(t.shape).to(t.dtype).to(t.device)
        else:                     # GPU / CPU: 입력 버퍼에 복사
            x.copy_(pre(img).unsqueeze(0).expand_as(x))
        r = to_host(step())
        r = r[0] if isinstance(r, (list, tuple)) else r
        return torch.softmax(r.float().cpu(), dim=-1).topk(5)
    return e2e


def _model_and_input(a, torchvision):
    """--image-file 이 있으면 ImageNet 사전학습 가중치 + 그 이미지 (가중치의 전처리), 없으면 무작위 가중치 · 입력."""
    import torch
    if not a.image_file:
        return getattr(torchvision.models, a.model)().eval(), torch.randn(a.batch, 3, a.image, a.image)
    from PIL import Image
    weights = torchvision.models.get_model_weights(a.model).DEFAULT
    model = getattr(torchvision.models, a.model)(weights=weights).eval()
    x = weights.transforms()(Image.open(a.image_file).convert("RGB")).unsqueeze(0)
    return model, x


def _top5(a, logits):
    import torch
    import torchvision
    cats = torchvision.models.get_model_weights(a.model).DEFAULT.meta["categories"]
    prob = torch.softmax(logits.float().cpu()[0], dim=0)
    p, i = prob.topk(5)
    return [(cats[k], float(v)) for v, k in zip(p, i)]


def request(a) -> None:
    sys.path.insert(0, str(ROOT / "src" / "profile_service"))
    import client
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    workload = {"workload_id": a.workload_id, "kind": "INFER", "input_shape": [a.batch, 3, a.image, a.image],
                "precision": "bf16" if a.device == "npu" else "fp32",
                "slo": {"latency_p95": str(a.slo_ms), "throughput_per_sec": str(a.slo_rps)}}
    base = {"model_id": a.model, "model_type": "cv", "workload": workload}
    reqs = {"1-1": {"request_id": f"keti-{stamp}-{a.workload_id}-p", "request_type": "profile", **base},
            "2-1": {"request_id": a.request_id or f"keti-{stamp}-{a.workload_id}-s", **base}}
    partition = os.environ.get("FURIOSA_PARTITION")
    if a.device == "gpu":   # HAMi 가 붙인 MIG 인스턴스 이름 (예: MIG 1g.24gb)
        import re
        import subprocess
        smi = subprocess.run(["nvidia-smi", "-L"], text=True, capture_output=True).stdout
        m = re.search(r"MIG (\S+)", smi)
        partition = f"MIG {m.group(1)}" if m else "GPU"
    out = {"workload_id": a.workload_id, "device": a.device, "partition": partition,
           "pod": os.environ.get("HOSTNAME"), "requests": reqs, "responses": {}, "errors": {}}
    for sec, res in ((("2-1", "2-2"),) if a.sample_only else (("1-1", "1-2"), ("2-1", "2-2"))):
        try:
            out["responses"][res] = client.send(reqs[sec], a.server, 600)
            print(f"[request] {sec} -> {res} OK ({reqs[sec]['request_id']})", flush=True)
        except Exception as exc:  # 사유를 그대로 남긴다 (예: CPU 만 쓴 기록 -> 2-2 NOT_FOUND)
            code = exc.code().name if hasattr(exc, "code") else type(exc).__name__
            out["errors"][res] = f"{code}: {exc.details() if hasattr(exc, 'details') else exc}"
            print(f"[request] {sec} -> {res} 실패: {out['errors'][res]}", flush=True)
    run_file = Path(a.out).with_suffix(".run.json")
    if run_file.exists():
        out["run"] = json.loads(run_file.read_text())
    out["sent_at"] = datetime.now().astimezone().isoformat(timespec="seconds")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(f"[request] 결과 {a.out}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("phase", choices=["run", "request"])
    ap.add_argument("--device", choices=["cpu", "gpu", "npu"], required=True)
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--image", type=int, default=224)
    ap.add_argument("--iters", type=int, default=100)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--workload-id", default="")
    ap.add_argument("--server", default="localhost:50051")
    ap.add_argument("--slo-ms", type=int, default=100)
    ap.add_argument("--slo-rps", type=int, default=100)
    ap.add_argument("--out", default="")
    ap.add_argument("--image-file", default="", help="분류할 이미지 (ImageNet 사전학습 가중치)")
    ap.add_argument("--e2e", action="store_true",
                    help="run: 추론 1회 = 요청 1건 (CPU 전처리 + 장치 추론 + CPU 후처리 top-5)")
    ap.add_argument("--sample-only", action="store_true", help="request: 2-1 만 (1-1 은 KETI 가 이미 보냄)")
    ap.add_argument("--request-id", default="", help="request: 2-1 의 request_id (기본: 시각으로 만듦)")
    a = ap.parse_args()
    (run if a.phase == "run" else request)(a)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
