"""CPU + GPU + NPU demo for `gpuperf record --npu`.

resnet18 compiled for one FuriosaAI RNGD device, run N times; with --gpu the
same model also runs on CUDA device 0 in between, so one trace holds host
stacks, GPU kernels and NPU device ops of a single process.

    gpuperf record --npu [--with-perf] -o outputs/npu_mix -- \
        python test/npu_mix.py [--iters 50] [--device furiosa:0] [--gpu]
    gpuperf report -i outputs/npu_mix

Needs the furiosa-torch SDK (2026.3.0) and, for --gpu, a CUDA build of torch.
Do not open a furiosa.torch.profiler.Profiler here: record --npu runs one for
the whole process and the SDK allows only one.
"""
import argparse
import time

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--device", default="furiosa:0")
    ap.add_argument("--fusion", type=int, default=4)
    ap.add_argument("--gpu", action="store_true", help="also run the model on cuda:0")
    a = ap.parse_args()

    # RNGD computes in bf16; BatchNorm is folded because torch.export keeps the
    # mutable batch-norm op even in eval mode and the SDK rejects it
    model = fuse(torchvision.models.resnet18().eval()).to(torch.bfloat16)
    x = torch.randn(1, 3, 224, 224, dtype=torch.bfloat16)
    runnable, lifted = compile_for_rngd(model, (x,), a.device, a.fusion)
    npu_args = (*lifted, x.to(a.device))
    if a.gpu:
        gmodel, gx = model.to("cuda"), x.to("cuda")

    with torch.no_grad():
        runnable(*npu_args)  # warm-up
        if a.gpu:
            gmodel(gx)
            torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(a.iters):
            if a.gpu:
                gmodel(gx)
            out = runnable(*npu_args)
        if a.gpu:
            torch.cuda.synchronize()
        out[0].cpu()  # the NPU runs asynchronously too
        dt = time.perf_counter() - t
    print(f"{a.iters} iterations ({'GPU + ' if a.gpu else ''}NPU): "
          f"{dt * 1e3 / a.iters:.3f} ms each")


if __name__ == "__main__":
    main()
