#!/usr/bin/env python3
"""One forward pass for a model, wrapped in an NVTX 'MEASURE' range so Nsight
Compute can profile only the measured forward (not warmup or input setup).

Invoked under ncu by measure.py --profiler ncu:
    ncu --nvtx --nvtx-include MEASURE --csv --metrics ... python _ncu_runner.py <kind> <name>
"""

import sys

import torch

CV_SIZE = 224
LLM_SEQ = 128

LLM_HF = {
    "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen2.5-1.5b": "Qwen/Qwen2.5-1.5B-Instruct",
    "qwen2.5-3b": "Qwen/Qwen2.5-3B-Instruct",
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B-Instruct",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "tinyllama-1.1b-chat": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "llama-3.2-1b": "meta-llama/Llama-3.2-1B",
    "exaone-4.0-1.2b": "LGAI-EXAONE/EXAONE-4.0-1.2B",
}


def build(kind: str, name: str):
    if kind == "cv":
        import torchvision.models as tvm
        model = getattr(tvm, name)(weights=None).eval().cuda().to(torch.bfloat16)
        x = torch.randn(1, 3, CV_SIZE, CV_SIZE, device="cuda", dtype=torch.bfloat16)
        return model, (x,)
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(LLM_HF[name], dtype=torch.bfloat16).eval().cuda()
    ids = torch.randint(0, model.config.vocab_size, (1, LLM_SEQ), device="cuda")
    return model, (ids,)


def main() -> int:
    kind, name = sys.argv[1], sys.argv[2]
    torch.backends.cudnn.benchmark = False  # deterministic kernels, no autotune replay
    model, args = build(kind, name)

    with torch.no_grad():
        model(*args)            # warm: allocations + cuDNN algo selection (not profiled)
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_push("MEASURE")
        model(*args)            # the one forward ncu profiles
        torch.cuda.synchronize()
        torch.cuda.nvtx.range_pop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
