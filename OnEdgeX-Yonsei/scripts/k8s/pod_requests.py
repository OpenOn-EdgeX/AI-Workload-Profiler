#!/usr/bin/env python3
"""KETI 흐름 테스트: 워크로드 파드 (GPU MIG 1 개 / NPU 파티션 1 개 / CPU 코어만) 를 띄우고, 파드가 연세대 서버에 요청한다.

  infer-gpu  HAMi: nvidia.com/gpu 1 + gpumem 20000 MiB -> PRO 6000 MIG 1g.24gb 를 만들어 붙임 + CPU 4
  infer-npu  furiosa.ai/rngd-4pe 1 개 (npu_plugin: npu0 pe0-3 또는 pe4-7) + CPU 4
  infer-cpu  CPU 4 코어만

파드마다: xpuperf record 아래에서 resnet50 추론 (기록 -> outputs/samples/<workload_id>) ->
          pod_workload.py request 로 1-1 · 2-1 을 gRPC 서버(노드 IP:50051)에 보냄 -> outputs/pod_requests/<workload_id>.json

    python src/profile_service/server.py --port 50051 --http-port 8061 &     # 호스트에서
    python scripts/k8s/pod_requests.py                                       # 세 파드
    python scripts/k8s/pod_requests.py --only npu
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
# 요청마다 생기는 데이터 (기록 · 결과 · 업로드 · 계획) 위치. 홈 폴더 밖으로 빼려면 ONEDGEX_RUNTIME=/var/tmp/onedgex
RUNTIME = Path(os.environ.get("ONEDGEX_RUNTIME", ROOT / "outputs"))
NS = "default"
WORKLOADS = {
    "gpu": {"workload_id": "infer-gpu", "limits": {"nvidia.com/gpu": "1", "nvidia.com/gpumem": "20000",
                                                   "cpu": "4", "memory": "16Gi"}},
    # NPU: CPU 8 = furiosa 컴파일 (4 개면 resnet50 컴파일만 27 분, 16 개는 서버가 느려짐)
    "npu": {"workload_id": "infer-npu", "limits": {"furiosa.ai/rngd-4pe": "1", "cpu": "8", "memory": "32Gi"}},
    "cpu": {"workload_id": "infer-cpu", "limits": {"cpu": "4", "memory": "8Gi"}},
}


def kubectl(*args, inp: str | None = None) -> str:
    return subprocess.run(["kubectl", *args], input=inp, text=True, capture_output=True, check=True).stdout


def node_ip() -> str:
    for a in json.loads(kubectl("get", "nodes", "-o", "json"))["items"][0]["status"]["addresses"]:
        if a["type"] == "InternalIP":
            return a["address"]
    raise SystemExit("노드 IP 없음")


def perf_bundle(dest: Path) -> Path:
    """호스트 perf (커널 버전용) + ubuntu 이미지에 없는 공유 라이브러리를 한 폴더로 (파드 안 CPU 샘플링용)."""
    perf = Path(f"/usr/lib/linux-tools/{os.uname().release}/perf").resolve()
    if (dest / "perf").exists():
        return dest
    (dest / "lib").mkdir(parents=True, exist_ok=True)
    skip = ("linux-vdso", "libc.so", "libm.so", "ld-linux", "libgcc_s")
    for line in subprocess.run(["ldd", str(perf)], text=True, capture_output=True, check=True).stdout.splitlines():
        parts = line.split()
        if "=>" in parts and not parts[0].startswith(skip):
            lib = Path(parts[parts.index("=>") + 1])
            (dest / "lib" / lib.name).write_bytes(lib.read_bytes())
    (dest / "perf").write_bytes(perf.read_bytes())
    (dest / "perf").chmod(0o755)
    return dest


CROSS_DIRS = ["/usr/aarch64-linux-gnu", "/usr/lib/gcc-cross", "/usr/libexec/gcc-cross"]


def cross_toolchain(bundle: Path) -> list[str]:
    """furiosa 컴파일러가 NPU 의 ARM 코어용 코드를 aarch64-linux-gnu-gcc 로 빌드한다 (호스트에만 있음).
    호스트의 크로스 컴파일러를 같은 경로로 읽기 전용 마운트하고, 그 x86 공유 라이브러리는 bundle/lib 로 복사.
    마운트할 파일 경로 목록을 돌려준다 (폴더는 CROSS_DIRS)."""
    bins = sorted(str(p) for p in Path("/usr/bin").glob("aarch64-linux-gnu-*"))
    tools = bins + [str(p) for d in CROSS_DIRS[1:] for p in Path(d).rglob("*")
                    if p.is_file() and os.access(p, os.X_OK)]
    skip = ("linux-vdso", "libc.so", "libm.so", "ld-linux", "libgcc_s")
    for t in tools:
        out = subprocess.run(["ldd", os.path.realpath(t)], text=True, capture_output=True).stdout
        for line in out.splitlines():
            parts = line.split()
            if "=>" in parts and len(parts) > 2 and parts[2].startswith("/") and not parts[0].startswith(skip):
                lib = Path(parts[2])
                if not (bundle / "lib" / lib.name).exists():
                    (bundle / "lib" / lib.name).write_bytes(lib.read_bytes())
    return bins


def manifest(a, device: str, wid: str | None = None, gpumem: int | None = None,
             run_args: str = "", request_args: str = "", cpu_samples: bool = True) -> dict:
    """워크로드 파드. wid / gpumem / 추가 인자는 웹 실제 실행 흐름(web/pipeline.py)이 바꿔 쓴다.

    NPU warm-up (xpuperf 없이 먼저 컴파일) 은 두지 않는다: xpuperf 아래 컴파일은 설정이 달라 캐시를 못 써서 컴파일만 두 번 된다.
    cpu_samples=False 면 파드에 perf 를 안 넣어 CPU 샘플링 (perf.data) 을 끈다 (COZ 는 GPU/NPU 기록만 씀)."""
    w = WORKLOADS[device]
    wid, py = wid or w["workload_id"], f"{a.pyenv}/bin/python"
    limits = dict(w["limits"])
    if gpumem:   # HAMi 는 이 크기를 담는 가장 작은 MIG 프로파일을 만든다 (성균관대 계획안의 파티션)
        limits["nvidia.com/gpumem"] = str(gpumem)
    script = f"{ROOT}/scripts/k8s/pod_workload.py"
    common = f"--device {device} --model {a.model} --workload-id {wid}"
    cmd = (f"rm -rf {a.samples}/{wid} && "
           f"{a.xpuperf}/bin/xpuperf record -o {a.samples}/{wid} -- {py} {script} run {common} --iters {a.iters} "
           f"--out {a.results}/{wid}.json {run_args} && "
           f"{py} {script} request {common} --server {a.server} --out {a.results}/{wid}.json {request_args}")
    mounts_ro = [("pyenv", a.pyenv), ("repo", str(ROOT)), ("xpuperf", a.xpuperf), ("perf", str(a.perf)),
                 ("torchhome", a.torch_home)]   # torchvision 사전학습 가중치 (hub/checkpoints)
    mounts_rw = [("samples", a.samples), ("results", a.results), ("fcache", a.furiosa_cache)]
    files_ro = []
    if device == "npu":   # NPU 컴파일러가 쓰는 aarch64 크로스 컴파일러
        mounts_ro += [(f"cross{i}", d) for i, d in enumerate(CROSS_DIRS)]
        files_ro = [(f"xbin{i}", f) for i, f in enumerate(a.cross_bins)]
    return {
        "apiVersion": "v1", "kind": "Pod",
        "metadata": {"name": wid, "namespace": NS, "labels": {"app": "onedgex-workload", "device": device},
                     # HAMi: GPU 요청을 MIG 인스턴스로 (gpumem 을 담는 가장 작은 프로파일)
                     "annotations": {"nvidia.com/vgpu-mode": "mig"} if device == "gpu" else {}},
        "spec": {
            "restartPolicy": "Never",
            # libxpuperf 가 libcuda 에 링크돼 있어 GPU 없는 파드에도 드라이버 라이브러리만 넣는다 (GPU 는 안 줌)
            "runtimeClassName": "nvidia",
            "securityContext": {"runAsUser": os.getuid(), "runAsGroup": os.getgid()},
            "containers": [{
                "name": "workload", "image": a.image, "command": ["sh", "-c", cmd],
                "env": [{"name": k, "value": v} for k, v in {
                    "HOME": "/tmp", "USER": os.environ.get("USER", "user"), "LOGNAME": os.environ.get("USER", "user"),
                    "PYTHONUNBUFFERED": "1", "OMP_NUM_THREADS": "4",
                    # furiosa 컴파일 캐시는 호스트 것을 같이 쓴다 (resnet50 재컴파일 생략)
                    "XDG_CACHE_HOME": str(Path(a.furiosa_cache).parent), "TORCH_HOME": a.torch_home,
                    # xpuperf: CPU 샘플은 perf (perf_bundle), GPU 트레이서는 edge env 의 libcupti
                    "PATH": f"{a.perf + ':' if cpu_samples else ''}/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin",
                    "LD_LIBRARY_PATH": f"{a.perf}/lib:{a.cupti_dir}",
                    "NVIDIA_DRIVER_CAPABILITIES": "compute,utility",
                    # GPU 파드는 HAMi 가 MIG 장치를 정하고, 나머지는 드라이버 라이브러리만 (GPU 안 줌)
                    **({} if device == "gpu" else {"NVIDIA_VISIBLE_DEVICES": "none"}),
                }.items()],
                "resources": {"limits": limits, "requests": {k: v for k, v in limits.items() if k in ("cpu", "memory")}},
                "volumeMounts": [{"name": n, "mountPath": p, "readOnly": True} for n, p in mounts_ro + files_ro]
                              + [{"name": n, "mountPath": p} for n, p in mounts_rw],
            }],
            "volumes": [{"name": n, "hostPath": {"path": p, "type": "Directory"}} for n, p in mounts_ro + mounts_rw]
                     + [{"name": n, "hostPath": {"path": p, "type": "File"}} for n, p in files_ro],
        },
    }


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--only", choices=list(WORKLOADS))
    ap.add_argument("--model", default="resnet50")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--image", default="ubuntu:24.04")
    ap.add_argument("--pyenv", default=str(Path.home() / "miniconda3" / "envs" / "edge"))
    ap.add_argument("--xpuperf", default=str(Path.home() / "Edge" / "xpu_perf"))
    ap.add_argument("--samples", default=str(RUNTIME / "samples"))
    ap.add_argument("--results", default=str(RUNTIME / "pod_requests"))
    ap.add_argument("--furiosa-cache", default=str(Path.home() / ".cache" / "furiosa"))
    ap.add_argument("--torch-home", default=str(Path.home() / ".cache" / "torch"))
    ap.add_argument("--server", default=None, help="gRPC 서버 (기본: 노드 IP:50051)")
    ap.add_argument("--perf-bundle", default=str(Path.home() / ".cache" / "onedgex-perf"))
    ap.add_argument("--timeout", type=int, default=1200)
    return ap


def prepare(a: argparse.Namespace) -> argparse.Namespace:
    """파드에 넣을 것 준비: 서버 주소, perf · 크로스 컴파일러 번들, libcupti, 출력 폴더."""
    a.server = a.server or f"{node_ip()}:50051"
    a.perf = perf_bundle(Path(a.perf_bundle))
    a.cross_bins = cross_toolchain(a.perf)
    a.cupti_dir = next(Path(a.pyenv).glob("lib/python3*/site-packages/nvidia/cuda_cupti/lib")).as_posix()
    for d in (a.samples, a.results):
        os.makedirs(d, exist_ok=True)   # hostPath 를 kubelet 이 만들면 root 소유가 됨
    return a


def main() -> int:
    a = prepare(parser().parse_args())

    devices = [a.only] if a.only else list(WORKLOADS)
    for d in devices:
        name = WORKLOADS[d]["workload_id"]
        kubectl("delete", "pod", "-n", NS, name, "--ignore-not-found", "--wait=true")
        kubectl("apply", "-f", "-", inp=json.dumps(manifest(a, d)))
        print(f"파드 {name} 생성 ({d}, 서버 {a.server})", flush=True)

    t0, left = time.time(), set(WORKLOADS[d]["workload_id"] for d in devices)
    while left and time.time() - t0 < a.timeout:
        for name in sorted(left):
            phase = json.loads(kubectl("get", "pod", "-n", NS, name, "-o", "json"))["status"].get("phase")
            if phase in ("Succeeded", "Failed"):
                try:
                    tail = kubectl("logs", "-n", NS, name)[-3000:]
                except subprocess.CalledProcessError:   # 컨테이너가 못 뜬 경우 (예: MIG 할당 실패) -> 이벤트
                    tail = kubectl("get", "events", "-n", NS, "--field-selector", f"involvedObject.name={name}",
                                   "-o", "custom-columns=REASON:.reason,MESSAGE:.message")
                print(f"\n=== {name}: {phase}\n" + tail, flush=True)
                left.discard(name)
        time.sleep(3)
    if left:
        print(f"시간 초과: {sorted(left)}")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
