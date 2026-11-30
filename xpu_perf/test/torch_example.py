#!/usr/bin/env python3
"""xpuperf PyTorch example: transformer-block inference loop.

Distinct Python functions (attention_block / mlp_block / forward_layer) make
the native callchains in `xpuperf report` easy to read, and a COZ progress
point is marked every iteration so `xpuperf coz` works too.

    xpuperf record -- python test/torch_example.py --iters 50
    xpuperf report --min-pct 2
    xpuperf whatif
    xpuperf flamegraph -o torch_flame.svg

    # online causal profiling (which kernel family is worth optimizing?)
    XPUPERF_COZ="kernel:cutlass" xpuperf record -- \
        python test/torch_example.py --iters 2000
    xpuperf coz

(Note: this example is forward-only; the torch 2.10.0+cu128 build on this
machine has a broken autograd stream assert, unrelated to xpuperf.)
"""
import argparse
import time
import ctypes

import torch


def make_progress():
    """Bind xpuperf's COZ progress point; no-op when not running under xpuperf."""
    try:
        fn = ctypes.CDLL(None).xpuperf_progress
        fn.argtypes = [ctypes.c_char_p]
        return lambda: fn(b"iter")
    except Exception:
        return lambda: None


def attention_block(x, wq, wk, wv):
    q, k, v = x @ wq, x @ wk, x @ wv
    scores = torch.softmax(q @ k.transpose(-1, -2) / (x.shape[-1] ** 0.5), dim=-1)
    return scores @ v


def mlp_block(x, w1, w2):
    return torch.relu(x @ w1) @ w2


def forward_layer(x, layer):
    x = x + attention_block(torch.layer_norm(x, x.shape[-1:]),
                            layer["wq"], layer["wk"], layer["wv"])
    x = x + mlp_block(torch.layer_norm(x, x.shape[-1:]), layer["w1"], layer["w2"])
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=50)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--dim", type=int, default=1024)
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    layers = [{"wq": torch.randn(args.dim, args.dim, device=dev),
               "wk": torch.randn(args.dim, args.dim, device=dev),
               "wv": torch.randn(args.dim, args.dim, device=dev),
               "w1": torch.randn(args.dim, 4 * args.dim, device=dev),
               "w2": torch.randn(4 * args.dim, args.dim, device=dev)}
              for _ in range(args.layers)]
    x = torch.randn(args.batch, args.seq, args.dim, device=dev)
    progress = make_progress()

    torch.cuda.synchronize()
    t_compute = time.monotonic()      # setup/import excluded — wall drifts with I/O, this does not
    with torch.inference_mode():
        for it in range(args.iters):
            out = x
            for layer in layers:
                out = forward_layer(out, layer)
            if it % 8 == 7:
                torch.cuda.synchronize()
            progress()

    torch.cuda.synchronize()
    print(f"torch_example done: {args.iters} iters, out[0,0,0]={out[0, 0, 0].item():.4f} "
          f"compute_s={time.monotonic() - t_compute:.3f}")


if __name__ == "__main__":
    main()
