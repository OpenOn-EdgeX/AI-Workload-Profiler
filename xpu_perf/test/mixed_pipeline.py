#!/usr/bin/env python3
"""Mixed CPU/GPU pipeline — does code that never calls CUDA show up in a profile?

The CUDA callback path can only fire where CUDA is called, so a serving
pipeline's CPU stages (tokenize, feature build, post-process) are invisible to
it by construction. This workload makes those stages large and gives each one a
distinct, nested call path so it is obvious whether either sampling path --
the CUPTI callback or `perf record --with-perf` -- recovers them.

    ./bin/gpuperf record --with-perf -o /tmp/mix.data -- python test/mixed_pipeline.py

Stages, by what they exercise:
    tokenize_batch  -> normalize_text -> fold_case    pure Python, GIL held
    build_ngram_index                                 pure Python, dict churn
    numpy_features  -> project_dense                  native CPU (BLAS), no CUDA
    gpu_forward     -> attention_block / mlp_block    CUDA
    postprocess     -> topk_decode                    pure Python over CPU tensors
"""
import argparse
import ctypes
import gc
import time

import numpy as np
import torch


def make_progress():
    """Bind gpuperf's COZ progress point; no-op when not running under gpuperf."""
    try:
        fn = ctypes.CDLL(None).gpuperf_progress
        fn.argtypes = [ctypes.c_char_p]
        return lambda: fn(b"iter")
    except Exception:
        return lambda: None


def make_mark():
    """Bind gpuperf_mark(). Phase marks are the only way a CPU-only stage gets a
    name: the CUPTI callback never fires there, and perf unwinds native frames
    only, so `tokenize` is otherwise just anonymous interpreter time."""
    try:
        fn = ctypes.CDLL(None).gpuperf_mark
        fn.argtypes = [ctypes.c_char_p]
        return lambda s: fn(s.encode())
    except Exception:
        return lambda s: None


# ------------------------------------------------------------ CPU-only stages

def fold_case(word):
    out = []
    for ch in word:
        o = ord(ch)
        out.append(chr(o + 32) if 65 <= o <= 90 else ch)
    return "".join(out)


def normalize_text(line):
    words = []
    for w in line.split():
        w = fold_case(w)
        w = "".join(c for c in w if c.isalnum())
        if w:
            words.append(w)
    return words


def tokenize_batch(lines):
    return [normalize_text(l) for l in lines]


def build_ngram_index(docs, n=3):
    idx = {}
    for d, words in enumerate(docs):
        for i in range(len(words) - n + 1):
            key = " ".join(words[i:i + n])
            idx.setdefault(key, []).append(d)
    return idx


def project_dense(feats, proj):
    return np.tanh(feats @ proj)


def numpy_features(docs, proj, dim):
    feats = np.zeros((len(docs), dim), dtype=np.float32)
    for d, words in enumerate(docs):
        for w in words:
            feats[d, hash(w) % dim] += 1.0
    return project_dense(feats, proj)


def topk_decode(row, k=5):
    pairs = sorted(enumerate(row), key=lambda p: -p[1])
    return [i for i, _ in pairs[:k]]


def postprocess(logits):
    rows = logits.tolist()
    return [topk_decode(r) for r in rows]


# ---------------------------------------------------------------- GPU stages

def attention_block(x, wq, wk, wv):
    q, k, v = x @ wq, x @ wk, x @ wv
    scores = torch.softmax(q @ k.transpose(-1, -2) / (x.shape[-1] ** 0.5), dim=-1)
    return scores @ v


def mlp_block(x, w1, w2):
    return torch.relu(x @ w1) @ w2


def gpu_forward(x, layer):
    x = x + attention_block(torch.layer_norm(x, x.shape[-1:]),
                            layer["wq"], layer["wk"], layer["wv"])
    x = x + mlp_block(torch.layer_norm(x, x.shape[-1:]), layer["w1"], layer["w2"])
    return x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=30)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--seq", type=int, default=512)
    ap.add_argument("--dim", type=int, default=1024)
    ap.add_argument("--docs", type=int, default=400)
    ap.add_argument("--doclen", type=int, default=120)
    ap.add_argument("--no-gc", action="store_true",
                    help="disable cyclic GC for the loop; the grid attributes "
                         "72%% of the ngram phase to it and nothing here cycles")
    args = ap.parse_args()

    dev = "cuda"
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    vocab = [f"Token{i:04d}" for i in range(2000)]
    corpus = [" ".join(rng.choice(vocab, args.doclen)) for _ in range(args.docs)]
    proj = rng.standard_normal((args.dim, 256), dtype=np.float32)

    layers = [{"wq": torch.randn(args.dim, args.dim, device=dev),
               "wk": torch.randn(args.dim, args.dim, device=dev),
               "wv": torch.randn(args.dim, args.dim, device=dev),
               "w1": torch.randn(args.dim, 4 * args.dim, device=dev),
               "w2": torch.randn(4 * args.dim, args.dim, device=dev)}
              for _ in range(args.layers)]
    x = torch.randn(args.batch, args.seq, args.dim, device=dev)
    progress = make_progress()
    mark = make_mark()

    if args.no_gc:
        gc.disable()

    torch.cuda.synchronize()
    t0 = time.monotonic()
    t_cpu = t_gpu = 0.0
    with torch.inference_mode():
        for _ in range(args.iters):
            a = time.monotonic()
            mark("phase:tokenize")
            docs = tokenize_batch(corpus)
            mark("phase:ngram")
            build_ngram_index(docs)
            mark("phase:features")
            numpy_features(docs, proj, args.dim)
            b = time.monotonic()

            mark("phase:gpu_forward")
            out = x
            for layer in layers:
                out = gpu_forward(out, layer)
            torch.cuda.synchronize()
            c = time.monotonic()

            mark("phase:postprocess")
            postprocess(out[0, :64, :128].float().cpu())
            d = time.monotonic()

            t_cpu += (b - a) + (d - c)
            t_gpu += c - b
            progress()

    # Marked after the loop, not inside it: a phase label holds until the next
    # mark, so a per-iteration "idle" mark would have relabelled all of teardown
    # as idle and hidden 0.7 s of exit-time GC inside the loop's own budget.
    mark("phase:teardown")
    torch.cuda.synchronize()
    total = time.monotonic() - t0
    print(f"mixed_pipeline done: {args.iters} iters  total={total:.2f}s  "
          f"cpu_stages={t_cpu:.2f}s ({100 * t_cpu / total:.0f}%)  "
          f"gpu_stage={t_gpu:.2f}s ({100 * t_gpu / total:.0f}%)")


if __name__ == "__main__":
    main()
