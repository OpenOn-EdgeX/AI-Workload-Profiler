#!/usr/bin/env python3
"""FLOPs of a compiled CV artifact, computed from the artifact's own record.

Input is the artifact directory produced by the CV build (format
"furiosa-cv-edf"): artifact.json gives the graph input shape (input_shape, or
[1,3,image_size,image_size]) and torch_export_graph_after_decompose.txt is the
decomposed aten graph the compiler actually consumed. FLOPs are computed by
propagating tensor shapes op by op from the recorded input -- i.e. every op is
priced from its actual inputs and outputs, not from a generic model formula.

The FX text does not record parameter shapes, so placeholder shapes are
resolved from the torchvision state_dict of the model named in artifact.json
(the artifact's build source).

Usage:
    from artifact_flops import cv_artifact_flops
    total, detail = cv_artifact_flops("outputs/furiosa_artifacts/cv/squeezenet1_1")
"""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

_CALL_RE = re.compile(
    r"%(\w+)\s*:\s*\[num_users=\d+\]\s*=\s*"
    r"(placeholder\[target=(\w+)\]|call_function\[target=([\w.]+)\]"
    r"\(args = \((.*)\), kwargs)"
)


def _split_args(s: str) -> List[str]:
    """Split an FX args string on top-level commas."""
    out, depth, cur = [], 0, []
    for ch in s:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth -= 1
        if ch == "," and depth == 0:
            out.append("".join(cur).strip())
            cur = []
        else:
            cur.append(ch)
    if cur:
        out.append("".join(cur).strip())
    return out


def _parse_arg(tok: str) -> Any:
    tok = tok.strip()
    if tok.startswith("%"):
        return ("node", tok[1:])
    if tok.startswith("["):
        return [_parse_arg(t) for t in _split_args(tok[1:-1])] if tok != "[]" else []
    if tok in ("True", "False"):
        return tok == "True"
    if tok == "None":
        return None
    try:
        return int(tok)
    except ValueError:
        try:
            return float(tok)
        except ValueError:
            return tok


def _numel(shape: List[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _weight_shapes(model_name: str) -> Dict[str, List[int]]:
    """state_dict shapes keyed by FX placeholder normalization (dots -> _)."""
    import torchvision.models as tvm

    model = getattr(tvm, model_name)(weights=None)
    out: Dict[str, List[int]] = {}
    for key, tensor in model.state_dict().items():
        out[key.replace(".", "_")] = list(tensor.shape)
    return out


# elementwise aten ops: output shape = first tensor input, flops = numel
_ELEMENTWISE = {
    "relu", "relu_", "hardswish", "hardswish_", "hardsigmoid", "hardtanh",
    "hardtanh_", "sigmoid", "silu", "gelu", "clamp", "clamp_min", "clamp_max",
    "add", "add_", "sub", "mul", "mul_", "div", "neg", "exp", "sqrt", "rsqrt",
    "pow", "erf", "tanh", "maximum", "minimum", "_softmax", "softmax",
}
# shape-preserving, no math worth counting
_PASSTHROUGH = {
    "clone", "dropout", "detach", "contiguous", "alias", "to", "_to_copy",
    "getitem", "expand", "slice", "select", "constant_pad_nd",
}


def cv_artifact_flops(artifact_dir: str | Path) -> Tuple[int, Dict[str, Any]]:
    art = Path(artifact_dir)
    meta = json.loads((art / "artifact.json").read_text())

    graph_path = art / "torch_export_graph_after_decompose.txt"
    if not graph_path.exists():
        cand = Path(meta.get("graph_after", ""))
        graph_path = cand if cand.exists() else graph_path
    text = graph_path.read_text()

    if meta.get("input_shape"):
        in_shape = [int(d) for d in meta["input_shape"]]
    else:
        size = int(meta.get("image_size", 224))
        in_shape = [1, 3, size, size]

    # Whole-model artifacts record their source model; split-block artifacts
    # (resnet50_split_i32/layer1_0, ...) don't, but the parent dir name encodes
    # it and the block name prefixes the state_dict keys (layer1_0 -> layer1.0.*).
    model_name = meta.get("model")
    key_prefix = ""
    if not model_name and art.parent.name.split("_split")[0] != art.parent.name:
        model_name = art.parent.name.split("_split")[0]
        if art.name != "head":
            key_prefix = art.name + "_"
    weights = _weight_shapes(model_name) if model_name else {}

    # Shapes the build recorded for every node (graph_shapes.json). When present they
    # are authoritative: no op-by-op propagation that one unhandled op can break.
    shapes_path = art / "graph_shapes.json"
    recorded: Dict[str, List[int]] = json.loads(shapes_path.read_text()) if shapes_path.exists() else {}
    shapes: Dict[str, List[int]] = dict(recorded)
    total = 0
    by_op: Dict[str, Dict[str, int]] = {}
    unknown: Dict[str, int] = {}

    def first_node_shape(args: List[Any]) -> Optional[List[int]]:
        for a in args:
            if isinstance(a, tuple) and a[0] == "node" and a[1] in shapes:
                return shapes[a[1]]
        return None

    def broadcast_node_shapes(args: List[Any]) -> Optional[List[int]]:
        """Elementwise result shape = broadcast over ALL tensor args. Taking just
        the first arg is wrong: SE-style mul([1,C,1,1], [N,C,H,W]) would collapse
        the spatial dims of everything downstream."""
        found = [shapes[a[1]] for a in args
                 if isinstance(a, tuple) and a[0] == "node" and a[1] in shapes]
        if not found:
            return None
        rank = max(len(s) for s in found)
        padded = [[1] * (rank - len(s)) + list(s) for s in found]
        return [max(dims) for dims in zip(*padded)]

    for m in _CALL_RE.finditer(text):
        name = m.group(1)
        if m.group(2).startswith("placeholder"):
            target = m.group(3)
            # parameters/buffers carry a p_/b_/c_ prefix; anything else
            # (x, source, arg0, ...) is the graph input
            if name in recorded:
                continue
            if not target.startswith(("p_", "b_", "c_")):
                shapes[name] = in_shape
            else:
                key = re.sub(r"^(p_|b_|c_)", "", target)
                # prefixed lookup first: in split-block artifacts a local name
                # like conv1_weight must resolve to layer1_0_conv1_weight, not
                # to the model's top-level conv1 (the 7x7 stem)
                if key_prefix and key_prefix + key in weights:
                    shapes[name] = weights[key_prefix + key]
                elif key in weights:
                    shapes[name] = weights[key]
            continue

        op_full = m.group(4)
        if op_full.startswith("torch.ops."):
            op_full = op_full.split(".", 2)[2]  # aten.convolution.default -> convolution.default
            op = op_full.split(".")[1] if op_full.count(".") >= 1 else op_full
        else:
            op = op_full.split(".")[-1]  # operator.getitem -> getitem
        args = [_parse_arg(t) for t in _split_args(m.group(5))]
        flops = 0
        out_shape: Optional[List[int]] = None

        if op == "convolution":
            inp = shapes.get(args[0][1]) if isinstance(args[0], tuple) else None
            w = shapes.get(args[1][1]) if isinstance(args[1], tuple) else None
            if inp and w and len(inp) == 4 and len(w) == 4:
                stride, padding, dilation = args[3], args[4], args[5]
                groups = args[8] if len(args) > 8 else 1
                n, _, h, wd = inp
                c_out, c_in_g, kh, kw = w
                h_out = math.floor((h + 2 * padding[0] - dilation[0] * (kh - 1) - 1) / stride[0]) + 1
                w_out = math.floor((wd + 2 * padding[1] - dilation[1] * (kw - 1) - 1) / stride[1]) + 1
                out_shape = [n, c_out, h_out, w_out]
                flops = 2 * n * c_out * c_in_g * kh * kw * h_out * w_out

        elif op in ("addmm", "mm", "linear"):
            if op == "addmm":  # addmm(bias, input, weight_t)
                a = shapes.get(args[1][1]) if isinstance(args[1], tuple) else None
                b = shapes.get(args[2][1]) if isinstance(args[2], tuple) else None
            else:
                a = shapes.get(args[0][1]) if isinstance(args[0], tuple) else None
                b = shapes.get(args[1][1]) if isinstance(args[1], tuple) else None
            if a and b:
                mdim, k = a[-2], a[-1]
                ndim = b[-1] if b[-2] == k else b[-2]
                out_shape = [mdim, ndim]
                flops = 2 * mdim * k * ndim

        elif op == "bmm":  # [b, m, k] @ [b, k, n]
            a = shapes.get(args[0][1]) if isinstance(args[0], tuple) else None
            b = shapes.get(args[1][1]) if isinstance(args[1], tuple) else None
            if a and b and len(a) == 3 and len(b) == 3:
                out_shape = [a[0], a[1], b[2]]
                flops = 2 * a[0] * a[1] * a[2] * b[2]

        elif op in ("max_pool2d", "max_pool2d_with_indices", "avg_pool2d"):
            inp = first_node_shape(args)
            if inp and len(inp) == 4 and isinstance(args[1], list):
                kh = args[1][0]
                kw = args[1][1] if len(args[1]) > 1 else kh
                stride = args[2] if len(args) > 2 and isinstance(args[2], list) and args[2] else [kh, kw]
                padding = args[3] if len(args) > 3 and isinstance(args[3], list) else [0, 0]
                h_out = math.floor((inp[2] + 2 * padding[0] - kh) / stride[0]) + 1
                w_out = math.floor((inp[3] + 2 * padding[1] - kw) / stride[1]) + 1
                out_shape = [inp[0], inp[1], h_out, w_out]
                flops = _numel(out_shape) * kh * kw

        elif op in ("adaptive_avg_pool2d", "_adaptive_avg_pool2d"):
            inp = first_node_shape(args)
            if inp and len(inp) == 4:
                osz = args[1] if len(args) > 1 and isinstance(args[1], list) else [1, 1]
                out_shape = [inp[0], inp[1], osz[0], osz[1]]
                flops = _numel(inp)

        elif op == "mean":
            inp = first_node_shape(args)
            if inp:
                dims = args[1] if len(args) > 1 and isinstance(args[1], list) else None
                keep = bool(args[2]) if len(args) > 2 and isinstance(args[2], bool) else False
                if dims:
                    out_shape = [1 if (i in dims or i - len(inp) in dims) and keep else d
                                 for i, d in enumerate(inp)
                                 if keep or not (i in dims or i - len(inp) in dims)]
                else:
                    out_shape = [1]
                flops = _numel(inp)

        elif op == "cat":
            parts = [shapes[a[1]] for a in (args[0] if isinstance(args[0], list) else [])
                     if isinstance(a, tuple) and a[1] in shapes]
            dim = args[1] if len(args) > 1 and isinstance(args[1], int) else 0
            if parts:
                out_shape = list(parts[0])
                out_shape[dim] = sum(p[dim] for p in parts)

        elif op in ("view", "reshape", "flatten", "squeeze", "unsqueeze", "permute"):
            inp = first_node_shape(args)
            if inp:
                if op in ("view", "reshape") and len(args) > 1 and isinstance(args[1], list):
                    tgt = [d if isinstance(d, int) else -1 for d in args[1]]
                    known = 1
                    for d in tgt:
                        if d > 0:
                            known *= d
                    out_shape = [d if d > 0 else _numel(inp) // max(1, known) for d in tgt]
                elif op == "flatten":
                    out_shape = [inp[0], _numel(inp) // inp[0]]
                elif op == "unsqueeze" and len(args) > 1 and isinstance(args[1], int):
                    dim = args[1] if args[1] >= 0 else args[1] + len(inp) + 1
                    out_shape = list(inp)
                    out_shape.insert(dim, 1)
                elif op == "squeeze" and len(args) > 1 and isinstance(args[1], int):
                    dim = args[1] if args[1] >= 0 else args[1] + len(inp)
                    out_shape = [d for i, d in enumerate(inp) if not (i == dim and d == 1)]
                else:
                    out_shape = list(inp)

        elif op in _ELEMENTWISE:
            inp = broadcast_node_shapes(args)
            if inp:
                out_shape = list(inp)
                flops = _numel(inp)

        elif op in _PASSTHROUGH:
            inp = first_node_shape(args)
            if inp:
                out_shape = list(inp)

        else:
            inp = first_node_shape(args)
            if inp:
                out_shape = list(inp)  # shape passthrough so the chain survives
            unknown[op] = unknown.get(op, 0) + 1

        if name in recorded:
            shapes[name] = recorded[name]
        elif out_shape:
            shapes[name] = out_shape
        total += flops
        rec = by_op.setdefault(op, {"count": 0, "flops": 0})
        rec["count"] += 1
        rec["flops"] += flops

    return total, {"by_op": by_op, "unknown_ops": unknown,
                   "input_shape": in_shape, "graph": str(graph_path),
                   "shapes": "recorded" if recorded else "propagated"}


if __name__ == "__main__":
    import os
    import sys
    # Running this file directly puts src/furiosa/ on sys.path, where profile.py
    # shadows the stdlib module cProfile needs (breaks torch's furiosa extension
    # autoload). Scrub the script dir and skip backend autoload for CPU analysis.
    os.environ.setdefault("TORCH_DEVICE_BACKEND_AUTOLOAD", "0")
    _here = Path(__file__).resolve().parent
    sys.path = [p for p in sys.path if p and Path(p).resolve() != _here]
    total, detail = cv_artifact_flops(sys.argv[1])
    print(f"total: {total / 1e9:.3f} GFLOPs  (input {detail['input_shape']})")
    for op, r in sorted(detail["by_op"].items(), key=lambda x: -x[1]["flops"]):
        if r["flops"]:
            print(f"  {op:24s} x{r['count']:4d}  {r['flops'] / 1e9:8.4f}G")
    if detail["unknown_ops"]:
        print("  unknown (flops=0):", detail["unknown_ops"])
