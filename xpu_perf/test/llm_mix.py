"""CPU + GPU + NPU demo with a small LLM, for `xpuperf record`.

The same model -- Qwen2.5-0.5B-Instruct by default -- answers the same prompts
on a FuriosaAI RNGD (furiosa-llm, from a pre-built artifact) and, when there is
a GPU, on it too (Hugging Face transformers; the L40S if present, else the first
GPU), one after the other, so one trace holds both devices' work with the host
stacks that drove it.

    xpuperf record -o outputs/llm_mix -- \\
        python test/llm_mix.py --artifact <furiosa-llm artifact dir> [--no-gpu]
    xpuperf report -i outputs/llm_mix

Needs furiosa-llm and, for the GPU half, a CUDA build of torch with the Hugging
Face weights in the local cache (HF_HUB_OFFLINE is honoured).
"""
import argparse
import os
import sys
import time

# cuda:N = nvidia-smi's GPU N; without this CUDA numbers the fastest GPU first
os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
if "--no-gpu" in sys.argv:
    os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")  # keep furiosa-torch off CUDA

import torch  # before furiosa: furiosa.torch links against torch's libc10

PROMPTS = [
    "Explain what a GPU is in one paragraph.",
    "Write a haiku about neural processing units.",
    "List three uses of a small language model.",
    "What is the capital of France? Answer briefly.",
]


def load_npu(artifact, devices):
    import furiosa.torch as ft
    # furiosa-models 2026.2 still imports TacticKernelModule, which
    # furiosa-torch 2026.3 removed; it is MoE-only, so a dense model never uses it
    if not hasattr(ft, "TacticKernelModule"):
        ft.TacticKernelModule = None
    from furiosa_llm import LLM, SamplingParams
    return LLM(artifact, devices=devices), SamplingParams


def chat(tok, prompt):
    """The prompt in the model's chat template, as text -- both devices get the same."""
    return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                   add_generation_prompt=True, tokenize=False)


def pick_gpu():
    """Make the L40S, if there is one, the current CUDA device; False without a GPU."""
    if not torch.cuda.is_available():
        return False
    for i in range(torch.cuda.device_count()):
        if "L40S" in torch.cuda.get_device_name(i):
            torch.cuda.set_device(i)
            break
    return True


def load_gpu(model_id):
    from transformers import AutoModelForCausalLM
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda")
    return model.eval()


def gpu_generate(tok, model, text, max_tokens):
    ids = tok(text, return_tensors="pt")["input_ids"].to("cuda")
    with torch.no_grad():
        out = model.generate(ids, max_new_tokens=max_tokens, min_new_tokens=max_tokens,
                             do_sample=False)
    torch.cuda.synchronize()
    return tok.decode(out[0, ids.shape[1]:], skip_special_tokens=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--artifact", required=True, help="furiosa-llm artifact directory")
    ap.add_argument("--devices", default="npu:0:*", help="furiosa-llm devices (default npu:0:*)")
    ap.add_argument("--hf-model", default="Qwen/Qwen2.5-0.5B-Instruct")
    ap.add_argument("--no-gpu", action="store_true", help="NPU only, even with a GPU")
    ap.add_argument("--rounds", type=int, default=2, help="passes over the prompts")
    ap.add_argument("--max-tokens", type=int, default=32)
    a = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.hf_model)
    llm, SamplingParams = load_npu(a.artifact, a.devices)
    sp = SamplingParams(max_tokens=a.max_tokens, min_tokens=a.max_tokens, temperature=0.0)
    model = load_gpu(a.hf_model) if not a.no_gpu and pick_gpu() else None

    llm.generate(chat(tok, "hello"), sp)  # warm-up
    if model is not None:
        gpu_generate(tok, model, chat(tok, "hello"), 4)
    t_npu = t_gpu = 0.0
    try:
        for r in range(a.rounds):
            for p in PROMPTS:
                t = time.perf_counter()
                out = llm.generate(chat(tok, p), sp)
                t_npu += time.perf_counter() - t
                text = (out[0] if isinstance(out, list) else out).outputs[0].text
                if model is not None:
                    t = time.perf_counter()
                    gtext = gpu_generate(tok, model, chat(tok, p), a.max_tokens)
                    t_gpu += time.perf_counter() - t
                if r == 0:
                    print(f"[NPU] {p!r} -> {text.strip()[:60]!r}")
                    if model is not None:
                        print(f"[GPU] {p!r} -> {gtext.strip()[:60]!r}")
    finally:
        llm.shutdown()  # also flushes furiosa-llm's EDF profile
    n = a.rounds * len(PROMPTS)
    print(f"{n} generates x {a.max_tokens} tokens: NPU {t_npu / n * 1e3:.1f} ms each"
          + (f", GPU {t_gpu / n * 1e3:.1f} ms each" if model is not None else ""))


if __name__ == "__main__":
    main()
