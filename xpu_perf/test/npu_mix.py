"""CPU + GPU + NPU demo for `xpuperf record`.

resnet18 compiled for one FuriosaAI RNGD device, run N times; when there is a
GPU the same model also runs on it in between (the L40S if present, else the
first GPU), so one trace holds host stacks, GPU kernels and NPU device ops of a
single process.

    xpuperf record -o outputs/npu_mix -- python test/npu_mix.py [--iters 50] [--no-gpu]
    xpuperf report -i outputs/npu_mix

Needs the furiosa-torch SDK (2026.3 or 2026.4) and, for the GPU half, a CUDA
build of torch. Do not open a furiosa.torch.profiler.Profiler here: xpuperf
opens one for its op samples and the SDK allows only one.
"""
import argparse
import os
import sys
import time

# cuda:N = nvidia-smi's GPU N; without this CUDA numbers the fastest GPU first
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
if "--no-gpu" in sys.argv:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # keep furiosa-torch off CUDA

import torch
import torchvision
from torch.export.graph_signature import InputKind
from torch.fx.experimental.optimization import fuse

import furiosa.torch as ft


def compile_for_rngd(model, example, device, fusion):
    """Runnable on `device` plus its lifted parameters, in the order it wants."""
    ft.set_fusion(fusion)  # once per process; 4 PEs fit resnet18's 3x3 convs
    with torch.no_grad():
        ep = torch.export.export(model, example)
        if not hasattr(ft.DfgModule, "lower"):
            # furiosa-torch 2026.4: CompileModule carries the weights itself and
            # submits through Runnable.forward, so it takes the inputs alone
            return ft.CompileModule.from_exported(ep).to(device), []
        runnable = ft.DfgModule.from_exported(ep).lower().compile_to_runnable().to(device)
    tensors = {**dict(ep.state_dict), **dict(getattr(ep, "constants", {}) or {})}
    lifted = [tensors[s.target].to(device) for s in ep.graph_signature.input_specs
              if s.kind != InputKind.USER_INPUT]
    return runnable, lifted


def pick_gpu():
    """Make the L40S, if there is one, the current CUDA device; False without a GPU."""
    if not torch.cuda.is_available():
        return False
    for i in range(torch.cuda.device_count()):
        if "L40S" in torch.cuda.get_device_name(i):
            torch.cuda.set_device(i)
            break
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--fusion", type=int, default=4)
    ap.add_argument("--no-gpu", action="store_true", help="NPU only, even with a GPU")
    a = ap.parse_args()
    gpu = not a.no_gpu and pick_gpu()

    # RNGD computes in bf16; BatchNorm is folded because torch.export keeps the
    # mutable batch-norm op even in eval mode and the SDK rejects it
    model = fuse(torchvision.models.resnet18().eval()).to(torch.bfloat16)
    x = torch.randn(1, 3, 224, 224, dtype=torch.bfloat16)
    runnable, lifted = compile_for_rngd(model, (x,), a.device, a.fusion)
    npu_args = (*lifted, x.to(a.device))
    if gpu:
        gmodel, gx = model.to("cuda"), x.to("cuda")

    with torch.no_grad():
        runnable(*npu_args)  # warm-up
        if gpu:
            gmodel(gx)
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(a.iters):
            if gpu:
                gmodel(gx)
            out = runnable(*npu_args)
        if gpu:
            torch.cuda.synchronize()
        out[0].cpu()  # the NPU runs asynchronously too
        dt = time.perf_counter() - t
    where = f"GPU ({torch.cuda.get_device_name()}) + " if gpu else ""
    print(f"{a.iters} iterations ({where}NPU): "
          f"{dt * 1e3 / a.iters:.3f} ms each")


if __name__ == "__main__":
    main()
