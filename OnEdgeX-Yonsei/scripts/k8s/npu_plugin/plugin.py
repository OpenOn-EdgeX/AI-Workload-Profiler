#!/usr/bin/env python3
"""RNGD PE 파티션 device plugin (kubelet device plugin API v1beta1).

공식 furiosa-device-plugin 2026.x 는 카드 단위만 내놓고, PE 파티션을 지원하던 2025.x 는 펌웨어 2026.4 의
버전 문자열을 못 읽어 죽는다. 그래서 RNGD 한 장을 PE 4 개 파티션 2 개로 직접 내놓는다
(resnet 계열은 PE 2 개 이하로는 컴파일이 안 됨: 타일이 u16 한도를 넘음).

  자원 이름  furiosa.ai/rngd-4pe
  장치       npu0pe0-3, npu0pe4-7   (NPU / PE_GROUP 로 바꿈)
  할당       그 파티션의 PE 장치 노드(묶음 + 낱개) + 카드 공용 노드(mgmt, bar, ch, dmar, p2pmem)
  환경 변수  FURIOSA_PARTITION=npu0pe4-7, FURIOSA_TORCH_DEVICE=furiosa:1  (furiosa.torch 장치 = PE 묶음 번호)

kubelet 이 다시 시작해 소켓이 지워지면 프로세스를 끝내고 DaemonSet 이 다시 띄운다 (재등록).
"""
from __future__ import annotations

import os
import re
import sys
import time
from concurrent import futures
from pathlib import Path

import grpc

sys.path.insert(0, str(Path(__file__).resolve().parent))
import api_pb2 as pb  # noqa: E402
import api_pb2_grpc as rpc  # noqa: E402

KUBELET_DIR = Path(os.environ.get("KUBELET_DIR", "/var/lib/kubelet/device-plugins"))
DEV_DIR = Path("/dev/rngd")
RESOURCE = os.environ.get("RESOURCE", "furiosa.ai/rngd-4pe")
NPU = os.environ.get("NPU", "npu0")
PE_GROUP = int(os.environ.get("PE_GROUP", "4"))
PES = 8
SOCK = KUBELET_DIR / f"furiosa-{NPU}-{PE_GROUP}pe.sock"


def partitions() -> dict[str, tuple[int, int]]:
    return {f"{NPU}pe{lo}-{lo + PE_GROUP - 1}": (lo, lo + PE_GROUP - 1) for lo in range(0, PES, PE_GROUP)}


def device_nodes(lo: int, hi: int) -> list[str]:
    """파티션 [lo, hi] 안에 드는 PE 노드 + 카드 공용 노드."""
    out = []
    for name in sorted(os.listdir(DEV_DIR)):
        if not name.startswith(NPU):
            continue
        m = re.fullmatch(rf"{NPU}pe(\d+)(?:-(\d+))?", name)
        if m:
            a = int(m.group(1))
            b = int(m.group(2) or a)
            if lo <= a and b <= hi:
                out.append(name)
        elif re.fullmatch(rf"{NPU}(mgmt|bar\d+|ch\d+r?|dmar|p2pmem)", name):
            out.append(name)
    return out


class Plugin(rpc.DevicePluginServicer):
    def GetDevicePluginOptions(self, request, context):
        return pb.DevicePluginOptions()

    def ListAndWatch(self, request, context):
        devs = [pb.Device(ID=pid, health="Healthy" if (DEV_DIR / pid).exists() else "Unhealthy")
                for pid in partitions()]
        yield pb.ListAndWatchResponse(devices=devs)
        while context.is_active():
            time.sleep(5)

    def GetPreferredAllocation(self, request, context):
        return pb.PreferredAllocationResponse(container_responses=[
            pb.ContainerPreferredAllocationResponse(deviceIDs=list(r.available_deviceIDs)[:r.allocation_size])
            for r in request.container_requests])

    def Allocate(self, request, context):
        parts, out = partitions(), []
        for creq in request.container_requests:
            specs, envs = [], {}
            for pid in creq.devices_ids:
                lo, hi = parts[pid]
                specs += [pb.DeviceSpec(container_path=f"/dev/rngd/{n}", host_path=f"/dev/rngd/{n}", permissions="rw")
                          for n in device_nodes(lo, hi)]
                envs = {"FURIOSA_PARTITION": pid, "FURIOSA_TORCH_DEVICE": f"furiosa:{lo // PE_GROUP}",
                        "FURIOSA_PE_GROUP": str(PE_GROUP)}
            print(f"allocate {list(creq.devices_ids)}: {len(specs)} 장치 노드", flush=True)
            out.append(pb.ContainerAllocateResponse(devices=specs, envs=envs))
        return pb.AllocateResponse(container_responses=out)

    def PreStartContainer(self, request, context):
        return pb.PreStartContainerResponse()


def main() -> int:
    if SOCK.exists():
        SOCK.unlink()
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=4))
    rpc.add_DevicePluginServicer_to_server(Plugin(), server)
    server.add_insecure_port(f"unix://{SOCK}")
    server.start()
    with grpc.insecure_channel(f"unix://{KUBELET_DIR / 'kubelet.sock'}") as ch:
        rpc.RegistrationStub(ch).Register(pb.RegisterRequest(
            version="v1beta1", endpoint=SOCK.name, resource_name=RESOURCE,
            options=pb.DevicePluginOptions(get_preferred_allocation_available=True)))
    print(f"{RESOURCE} 등록: {', '.join(partitions())} ({SOCK})", flush=True)
    while SOCK.exists():
        time.sleep(5)
    print("소켓이 지워짐 (kubelet 재시작) -> 종료, DaemonSet 이 다시 띄움", flush=True)
    server.stop(0)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
