#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
RNGD (Furiosa) target analysis for ONNX graphs.

The Furiosa 2026.x SDK has no ONNX frontend: artifacts are built through
torch.export, not ONNX. This module therefore does not compile anything. It
reuses the ONNX graph purely as a static description of the model and answers
two questions the GPU-oriented analysis cannot:

  1. Operator coverage -- which nodes lower onto the NPU and which fall back to
     the host, based on the aten op set the installed compiler reports.
  2. Roofline placement -- whether each node is compute- or bandwidth-bound on
     RNGD, which differs from a GPU because RNGD pairs very high BF16 throughput
     with comparatively modest HBM bandwidth.

Op support comes from rngd_supported_ops.json, generated from the installed SDK
via furiosa.torch._db.aten_config. Regenerate it with --refresh-ops when the SDK
changes.
"""

from __future__ import annotations

import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import onnx

from onnx_analyzer import (
    DTYPE_SIZE_MAP,
    build_tensor_shapes,
    calculate_node_flops,
    get_dtype_size,
)

SUPPORTED_OPS_PATH = Path(__file__).with_name("rngd_supported_ops.json")

BYTES_PER_MB = 1024 ** 2
BYTES_PER_GB = 1024 ** 3


# RNGD hardware characteristics.
#
# core_num is read back from furiosa-smi as 8 PEs. The dense throughput and HBM
# figures are Furiosa's published RNGD specifications. `efficiency` scales peak
# numbers toward what a real compiled artifact sustains; it is the one knob here
# that is an estimate rather than a datasheet value.
RNGD_SPEC: Dict[str, Any] = {
    "name": "RNGD",
    "arch": "rngd",
    "pe_count": 8,
    "memory_gb": 48.0,
    "memory_bandwidth_gbps": 1500.0,
    "host_link_gbps": 63.0,
    "tdp_w": 150.0,
    "peak_tflops": {
        "bf16": 256.0,
        "fp16": 256.0,
        "fp8": 512.0,
        "int8": 512.0,
    },
    "efficiency": {
        "matmul": 0.70,
        "conv": 0.60,
        "elementwise": 0.35,
        "default": 0.50,
    },
}

# Ops whose cost is dominated by moving bytes rather than doing math. They are
# priced against bandwidth even when the roofline would call them compute-bound.
MEMORY_BOUND_OPS: Set[str] = {
    "Add", "Sub", "Mul", "Div", "Relu", "Sigmoid", "Tanh", "Gelu", "Erf",
    "Exp", "Log", "Sqrt", "Pow", "Neg", "Abs", "Reciprocal", "Sin", "Cos",
    "Clip", "Cast", "Concat", "Slice", "Split", "Transpose", "Expand", "Tile",
    "Where", "Softmax", "LayerNormalization", "BatchNormalization",
    "InstanceNormalization", "GroupNormalization", "ReduceMean", "ReduceSum",
    "Resize", "MaxPool", "AveragePool", "GlobalAveragePool", "Pad", "Gather",
}

COMPUTE_BOUND_OPS: Set[str] = {"Conv", "ConvTranspose", "MatMul", "Gemm", "Einsum"}

# CV compiled-path (furiosa.torch CompileModule, SDK 2026.4) time model. The whole graph runs as
# one NPU task; per compute op it pays a fixed cost plus max(weight load, compute), and
# elementwise ops are fused away. Weight loading, not FLOPs, bounds most convs: a kxk conv's
# weights arrive at ~23 GB/s, a 1x1 conv's ~173 GB/s (an isolated 512->512 3x3 conv takes 368 us
# for 4.6 MB vs 25 us for a 72 KB one at the same FLOPs).
# Calibrated (2026-10-27, npu0, fusion=4) on prefix runs -- the model compiled up to block k,
# 49 prefixes of resnet50 / vit_b_16 / mobilenet_v2; the 1x1 weight rate is the isolated-op
# measurement (in-model is not slower). Held-out whole models: resnet101 -17%,
# mobilenet_v3_large +12%, regnet_y_800mf -21%, efficientnet_b7 +41% (its depthwise layers
# hide more weight loading than this per-op max allows).
CV_COMPILED_T0_US = 16.9          # per forward (one task)
CV_COMPILED_OP_US = 4.59          # per Conv / Gemm / MatMul
CV_COMPILED_CLASSES = {           # op class -> (weight GB/s, compute TFLOPS)
    "convk": (23.2, 9.87),
    "conv1x1": (173.0, 549.0),
    "dw": (2.7, 1.05),
    "linear": (98.4, 19.5),
    "matmul": (40.0, 45.5),        # activation x activation (attention); no weights
}

# LLM serving-path (furiosa-llm) memory model, from the runtime's own load-plan
# log across 5 artifacts (qwen2.5-0.5b/1.5b/3b, qwen3-0.6b, llama-3.2-3b):
#   resident = weights (tied) + reserved IO + compiled binary
# Reserved IO was a fixed 2048 MiB in SDK 2026.3.0 regardless of model size or
# bucket set; the binary is 5-21 MiB. (SDK 2026.4 makes the IO reservation a
# LLM(max_io_memory_mb=...) option; these numbers are the 2026.3 legacy-artifact
# measurements.) The KV pool then greedily reserves all remaining HBM -- that is
# occupancy, not requirement, so it is deliberately NOT part of this estimate.
LLM_SERVING_IO_RESERVED_MB = 2048.0
LLM_SERVING_BINARY_MB = 13.0

_VOCAB_MIN_ROWS = 32000


def llm_serving_memory_bytes(onnx_path: str | Path, tied_embeddings: bool = True,
                             serving_float_bytes: int = 2) -> int:
    """Predict furiosa-llm resident memory (weights+IO+binary) for a model.

    Weights come from the ONNX initializers, with float-like tensors priced at
    the serving dtype (bf16 = 2 bytes) regardless of the export dtype -- exports
    are often fp32 while the artifact always runs bf16. Exports of tied-embedding
    models often materialise the vocab matrix twice (embedding + lm_head); the
    compiled artifact keeps them tied, so with tied_embeddings=True the duplicate
    copy is subtracted (detected as a second >=32k-row 2D initializer).
    """
    model = onnx.load(str(onnx_path), load_external_data=False)
    float_like = {"FLOAT", "FLOAT16", "BFLOAT16", "DOUBLE"}
    total = 0
    vocab_mats = []
    for init in model.graph.initializer:
        dims = list(init.dims)
        n = 1
        for d in dims:
            n *= int(d)
        name = onnx.TensorProto.DataType.Name(init.data_type)
        per = serving_float_bytes if name in float_like else DTYPE_SIZE_MAP.get(name, 2)
        nbytes = n * per
        total += nbytes
        if len(dims) == 2 and max(dims) >= _VOCAB_MIN_ROWS and min(dims) < _VOCAB_MIN_ROWS:
            vocab_mats.append(nbytes)
    if tied_embeddings and len(vocab_mats) >= 2:
        total -= sorted(vocab_mats)[0]  # drop the duplicated (tied) copy
    return int(total + (LLM_SERVING_IO_RESERVED_MB + LLM_SERVING_BINARY_MB) * BYTES_PER_MB)

# Ops the compiler folds at build time. They occupy no NPU cycles and must not
# be counted as host fallback -- doing so would understate coverage badly on
# graphs that carry a lot of shape plumbing.
HOST_FOLDED_OPS: Set[str] = {
    "Shape", "Size", "Constant", "ConstantOfShape", "Range", "Identity",
}

# ONNX op_type -> aten op name(s) as they appear in rngd_supported_ops.json.
# A node counts as supported when any listed alternative is supported, since
# lowering may pick either form (e.g. MatMul -> mm or bmm by rank).
ONNX_TO_ATEN: Dict[str, Tuple[str, ...]] = {
    "Abs": ("abs",),
    "Acos": ("acos",),
    "Add": ("add",),
    "And": ("bitwise_and", "logical_and"),
    "ArgMax": ("argmax",),
    "ArgMin": ("argmin",),
    "Asin": ("asin",),
    "Atan": ("atan",),
    "AveragePool": ("avg_pool2d",),
    "BatchNormalization": ("_native_batch_norm_legit", "native_batch_norm"),
    "Cast": ("_to_copy",),
    "Ceil": ("ceil",),
    "Clip": ("clamp",),
    "Concat": ("cat",),
    "Conv": ("convolution",),
    "ConvTranspose": ("convolution",),
    "Cos": ("cos",),
    "CumSum": ("cumsum",),
    "Div": ("div",),
    "Dropout": ("clone",),
    "Einsum": ("tensordot", "matmul", "bmm"),
    "Elu": ("elu",),
    "Equal": ("eq",),
    "Erf": ("erf",),
    "Exp": ("exp",),
    "Expand": ("expand",),
    "Flatten": ("view",),
    "Floor": ("floor",),
    "Gather": ("index_select", "embedding", "gather"),
    "GatherElements": ("gather",),
    "Gelu": ("gelu",),
    "Gemm": ("addmm", "mm"),
    "GlobalAveragePool": ("_adaptive_avg_pool2d", "mean"),
    "Greater": ("gt",),
    "GreaterOrEqual": ("ge",),
    "GroupNormalization": ("native_group_norm",),
    "HardSigmoid": ("hardsigmoid",),
    "HardSwish": ("hardswish",),
    "InstanceNormalization": ("native_group_norm", "native_layer_norm"),
    "IsInf": ("isinf",),
    "IsNaN": ("isnan",),
    "LayerNormalization": ("native_layer_norm", "layer_norm"),
    "LeakyRelu": ("leaky_relu",),
    "Less": ("lt",),
    "LessOrEqual": ("le",),
    "Log": ("log",),
    "LogSoftmax": ("_log_softmax",),
    "MatMul": ("mm", "bmm", "matmul"),
    "Max": ("maximum",),
    "MaxPool": ("max_pool2d_with_indices", "max_pool2d"),
    "Mean": ("mean",),
    "Min": ("minimum",),
    "Mod": ("remainder",),
    "Mul": ("mul",),
    "Neg": ("neg",),
    "Not": ("bitwise_not", "logical_not"),
    "Or": ("bitwise_or", "logical_or"),
    "PRelu": ("prelu", "_prelu_kernel"),
    "Pad": ("constant_pad_nd",),
    "Pow": ("pow",),
    "ReduceMax": ("amax",),
    "ReduceMean": ("mean",),
    "ReduceMin": ("amin",),
    "ReduceProd": ("prod",),
    "ReduceSum": ("sum",),
    "Relu": ("relu",),
    "Reshape": ("view", "_unsafe_view"),
    "Resize": ("upsample_nearest2d", "upsample_bilinear2d"),
    "Round": ("round",),
    "ScatterElements": ("scatter",),
    "ScatterND": ("scatter",),
    "Selu": ("elu",),
    "Sigmoid": ("sigmoid",),
    "Sign": ("sign",),
    "Sin": ("sin",),
    "Slice": ("slice",),
    "Softmax": ("_softmax",),
    "Softplus": ("softplus",),
    "Split": ("split", "split_with_sizes"),
    "Sqrt": ("sqrt",),
    "Squeeze": ("squeeze",),
    "Sub": ("sub",),
    "Tanh": ("tanh",),
    "Tile": ("repeat",),
    "TopK": ("topk",),
    "Transpose": ("permute",),
    "Trilu": ("tril", "triu"),
    "Unsqueeze": ("unsqueeze",),
    "Where": ("where",),
    "Xor": ("bitwise_xor",),
}

# Ops with no NPU lowering path. Data-dependent output shapes and control flow
# cannot be compiled into a static EDF, so these force a host round trip.
KNOWN_UNSUPPORTED_OPS: Dict[str, str] = {
    "NonZero": "data-dependent output shape",
    "NonMaxSuppression": "data-dependent output shape",
    "Compress": "data-dependent output shape",
    "If": "control flow",
    "Loop": "control flow",
    "Scan": "control flow",
    "SequenceAt": "sequence type",
    "SequenceInsert": "sequence type",
    "LSTM": "fused recurrent op, no direct lowering",
    "GRU": "fused recurrent op, no direct lowering",
    "RNN": "fused recurrent op, no direct lowering",
    "RoiAlign": "no lowering in current SDK",
    "GridSample": "no lowering in current SDK",
    "DFT": "no lowering in current SDK",
    "STFT": "no lowering in current SDK",
}


@dataclass
class NodeCost:
    name: str
    op_type: str
    placement: str            # "npu" | "host" | "folded"
    reason: str
    flops: int
    bytes_moved: int
    arithmetic_intensity: float
    bound: str                # "compute" | "memory" | "none"
    time_s: float


@dataclass
class RNGDReport:
    model_path: str
    model_type: str
    dtype: str
    pe_count: int
    total_nodes: int
    npu_nodes: int
    host_nodes: int
    folded_nodes: int
    coverage_pct: float
    flops_coverage_pct: float
    total_flops: int
    hw_effective_flops: int
    npu_flops: int
    host_flops: int
    weight_bytes: int
    activation_bytes: int
    total_bytes: int
    fits_in_memory: bool
    compute_bound_time_s: float
    memory_bound_time_s: float
    estimated_time_s: float
    estimated_throughput: float
    ridge_point: float
    arithmetic_intensity: float
    bound: str
    energy_j: float
    unsupported: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    per_op: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    nodes: List[NodeCost] = field(default_factory=list)


def load_supported_ops(path: Optional[Path] = None) -> Dict[str, Any]:
    """Load the aten op set extracted from the installed Furiosa SDK."""
    target = Path(path) if path else SUPPORTED_OPS_PATH
    if not target.exists():
        raise FileNotFoundError(
            f"{target} not found. Regenerate it with: python rngd_analyzer.py --refresh-ops"
        )
    with target.open("r", encoding="utf-8") as fp:
        return json.load(fp)


def refresh_supported_ops(path: Optional[Path] = None) -> Dict[str, Any]:
    """
    Re-extract the supported aten op set from the installed SDK.

    Must run in an environment where furiosa-torch is importable; torch has to
    be imported first so furiosa.torch._C can resolve libc10.
    """
    import importlib.metadata as md

    import torch  # noqa: F401  (loads libc10 for furiosa.torch._C)
    import furiosa.torch  # noqa: F401
    from furiosa.torch._db import aten_config as ac

    native, _importable = ac.collect_supported_aten_ops()
    expanded = ac.expand_decomposition_rules(
        set(native), ac.analyze_decomp_table(), ac.analyze_dispatch_table()
    )

    def base(op: Any) -> str:
        text = str(op)
        return text[len("aten."):].rsplit(".", 1)[0] if text.startswith("aten.") else text

    payload = {
        "generated_by": "furiosa.torch._db.aten_config.collect_supported_aten_ops"
                        " + expand_decomposition_rules",
        "sdk_version": md.version("furiosa-torch"),
        "arch": "rngd",
        "native_overloads": sorted(str(x) for x in native),
        "expanded_overloads": sorted(str(x) for x in expanded),
        "native_ops": sorted({base(x) for x in native}),
        "expanded_ops": sorted({base(x) for x in expanded}),
    }

    target = Path(path) if path else SUPPORTED_OPS_PATH
    with target.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=1)
    return payload


def classify_node(op_type: str, supported: Set[str]) -> Tuple[str, str]:
    """
    Decide where a node runs.

    Returns (placement, reason) with placement in {"npu", "folded", "host"}.
    """
    if op_type in HOST_FOLDED_OPS:
        return "folded", "constant-folded at compile time"

    if op_type in KNOWN_UNSUPPORTED_OPS:
        return "host", KNOWN_UNSUPPORTED_OPS[op_type]

    aten_names = ONNX_TO_ATEN.get(op_type)
    if aten_names is None:
        return "host", "no ONNX->aten mapping known"

    for name in aten_names:
        if name in supported:
            return "npu", f"aten.{name}"

    return "host", f"aten.{'/'.join(aten_names)} not in SDK op set"


def _dtype_bytes(dtype: str) -> int:
    return {"bf16": 2, "fp16": 2, "fp8": 1, "int8": 1, "fp32": 4}.get(dtype, 2)


def _inferred_shapes(model: onnx.ModelProto) -> Dict[str, List[int]]:
    """
    Shapes from ONNX's own shape inference, keeping only fully static ones.

    build_tensor_shapes falls back to heuristics that mis-propagate some graphs
    (ViT's token dimension, for one). Official inference is exact wherever the
    graph has static dims, so it takes priority and the heuristic only fills the
    dynamic remainder.
    """
    try:
        inferred = onnx.shape_inference.infer_shapes(
            model, check_type=False, strict_mode=False, data_prop=True
        )
    except Exception:
        return {}

    shapes: Dict[str, List[int]] = {}
    groups = (inferred.graph.value_info, inferred.graph.input, inferred.graph.output)
    for group in groups:
        for vi in group:
            dims: List[int] = []
            static = True
            for dim in vi.type.tensor_type.shape.dim:
                if dim.dim_value > 0:
                    dims.append(int(dim.dim_value))
                else:
                    static = False
                    break
            if static and dims:
                shapes[vi.name] = dims
    return shapes


def _node_bytes(
    node: onnx.NodeProto,
    tensor_shapes: Dict[str, List[int]],
    elem_bytes: int,
) -> int:
    """Bytes read and written by a node, assuming no cache reuse across nodes."""
    seen: Set[str] = set()
    total = 0
    for name in list(node.input) + list(node.output):
        if not name or name in seen:
            continue
        seen.add(name)
        shape = tensor_shapes.get(name)
        if not shape:
            continue
        elements = 1
        for dim in shape:
            if isinstance(dim, int) and dim > 0:
                elements *= dim
        total += elements * elem_bytes
    return total


def _efficiency_for(op_type: str) -> float:
    eff = RNGD_SPEC["efficiency"]
    if op_type in {"MatMul", "Gemm", "Einsum"}:
        return eff["matmul"]
    if op_type in {"Conv", "ConvTranspose"}:
        return eff["conv"]
    if op_type in MEMORY_BOUND_OPS:
        return eff["elementwise"]
    return eff["default"]


def _tile_padded_flops(
    node: onnx.NodeProto,
    tensor_shapes: Dict[str, List[int]],
    tile: int = 32,
    mma_k: int = 16,
) -> Optional[int]:
    """
    Hardware-effective FLOPs for one node, modelling tensor-core tile padding.

    cuBLAS/cutlass run convs and matmuls as tensor-op GEMM kernels whose output
    tile is `tile` (32 or 64 in the observed kernel names) and whose contraction
    steps in `mma_k` (16). Dimensions that do not fill a tile are rounded up and
    the padded MACs are actually executed, so real FLOPs exceed the theoretical
    count -- more so when channels are small and misaligned (MobileNet 2.4x,
    ResNet ~1.15x). Depthwise convs run on CUDA cores, not tensor cores, so they
    are not padded.

    Returns padded FLOPs for Conv/Gemm/MatMul, or None for op types not modelled
    here (the caller keeps their theoretical count). Note this models GPU tensor
    cores; RNGD's PE tile geometry differs and would use different constants.
    """
    ru = lambda x, T: (math.ceil(x / T) * T if x and x > 0 else 0)  # noqa: E731
    op = node.op_type

    if op == "Conv":
        w = tensor_shapes.get(node.input[1]) if len(node.input) > 1 else None
        out = tensor_shapes.get(node.output[0]) if node.output else None
        if not (w and out and len(w) >= 2 and len(out) >= 4):
            return None
        groups = 1
        for attr in node.attribute:
            if attr.name == "group":
                groups = int(attr.i)
        c_out, c_in_g = w[0], w[1]
        k_h = w[2]
        k_w = w[3] if len(w) > 3 else 1
        m_spatial = out[0] * out[2] * out[3]
        k = c_in_g * k_h * k_w
        theoretical = 2 * m_spatial * c_out * k
        if groups > 1:  # depthwise / grouped -> CUDA cores, no tensor-core padding
            return theoretical
        return 2 * ru(m_spatial, tile) * ru(c_out, tile) * ru(k, mma_k)

    if op in ("Gemm", "MatMul"):
        a = tensor_shapes.get(node.input[0])
        b = tensor_shapes.get(node.input[1]) if len(node.input) > 1 else None
        if not (a and b and len(a) >= 2 and len(b) >= 2):
            return None
        m, k, n = a[-2], a[-1], b[-1]
        batch = 1
        for d in a[:-2]:
            batch *= d
        return 2 * batch * ru(m, tile) * ru(k, mma_k) * ru(n, tile)

    return None


def _cv_compiled_time_s(model: onnx.ModelProto, tensor_shapes: Dict[str, Any],
                        initializer_names: Set[str], elem_bytes: int,
                        batch_size: int, seq_len: int) -> float:
    """CV forward time on the 2026.4 compiled path (CV_COMPILED_* constants)."""
    dims = {i.name: list(i.dims) for i in model.graph.initializer}
    total_us, ops = CV_COMPILED_T0_US, 0
    for node in model.graph.node:
        if node.op_type not in ("Conv", "Gemm", "MatMul") or len(node.input) < 2:
            continue
        w_dims = dims.get(node.input[1])
        if node.op_type == "Conv" and w_dims and len(w_dims) == 4:
            groups = next((a.i for a in node.attribute if a.name == "group"), 1)
            cls = "dw" if (groups > 1 and w_dims[1] == 1) else \
                ("conv1x1" if w_dims[2] == 1 and w_dims[3] == 1 else "convk")
        elif w_dims:
            cls = "linear"
        else:
            cls = "matmul"
        weight_b = (math.prod(w_dims) * elem_bytes) if w_dims else 0
        flops, _ = calculate_node_flops(node, tensor_shapes, batch_size=batch_size, seq_len=seq_len,
                                        initializer_names=initializer_names, model_type="cv")
        bw_gbps, tflops = CV_COMPILED_CLASSES[cls]
        total_us += CV_COMPILED_OP_US + max(weight_b / (bw_gbps * 1e3), flops / (tflops * 1e6))
        ops += 1
    return total_us * 1e-6


def analyze_for_rngd(
    model_path: str,
    model_type: str = "cv",
    batch_size: int = 1,
    seq_len: int = 1024,
    img_height: int = 224,
    img_width: int = 224,
    latent_height: int = 128,
    latent_width: int = 128,
    hidden_size: int = 2048,
    dtype: str = "bf16",
    pe_count: int = RNGD_SPEC["pe_count"],
    host_fallback_penalty_s: float = 50e-6,
    supported_ops_path: Optional[Path] = None,
    hw_tile: int = 32,
) -> RNGDReport:
    """
    Analyze an ONNX graph as if it were compiled for RNGD.

    host_fallback_penalty_s charges each host-executed node a fixed round-trip
    cost. It models the PCIe hop and synchronization, which usually dominates
    the host compute itself for the small ops that fall back.

    pe_count scales peak throughput and bandwidth. It matters because a device
    selector like "furiosa:0" is a single PE, not the whole 8-PE chip -- pass
    pe_count=1 to compare against a single-PE measurement from bench.py.
    """
    model = onnx.load(model_path)
    ops_db = load_supported_ops(supported_ops_path)
    supported = set(ops_db["expanded_ops"])

    tensor_shapes = build_tensor_shapes(
        model,
        batch_size=batch_size,
        seq_len=seq_len,
        img_height=img_height,
        img_width=img_width,
        latent_height=latent_height,
        latent_width=latent_width,
        hidden_size=hidden_size,
        model_type=model_type,
    )
    tensor_shapes.update(_inferred_shapes(model))

    initializer_names = {init.name for init in model.graph.initializer}
    elem_bytes = _dtype_bytes(dtype)

    pe_scale = max(1, int(pe_count)) / RNGD_SPEC["pe_count"]
    peak_flops = RNGD_SPEC["peak_tflops"].get(dtype, 256.0) * 1e12 * pe_scale
    bandwidth = RNGD_SPEC["memory_bandwidth_gbps"] * 1e9 * pe_scale
    ridge_point = peak_flops / bandwidth

    weight_bytes = 0
    for init in model.graph.initializer:
        elements = 1
        for dim in init.dims:
            elements *= dim
        dtype_name = onnx.TensorProto.DataType.Name(init.data_type)
        # Weights are re-typed to the target dtype at build time; integer
        # tensors (indices, shapes) keep their own width.
        if dtype_name in {"FLOAT", "FLOAT16", "BFLOAT16", "DOUBLE"}:
            weight_bytes += elements * elem_bytes
        else:
            weight_bytes += elements * get_dtype_size(dtype_name)

    nodes: List[NodeCost] = []
    per_op: Dict[str, Dict[str, Any]] = defaultdict(
        lambda: {"count": 0, "flops": 0, "bytes": 0, "time_s": 0.0, "placement": "npu"}
    )
    unsupported: Dict[str, Dict[str, Any]] = {}

    total_flops = npu_flops = host_flops = 0
    hw_effective_flops = 0
    compute_time = memory_time = 0.0
    activation_bytes = 0

    for node in model.graph.node:
        placement, reason = classify_node(node.op_type, supported)

        flops, _ = calculate_node_flops(
            node,
            tensor_shapes,
            batch_size=batch_size,
            seq_len=seq_len,
            initializer_names=initializer_names,
            model_type=model_type,
        )
        bytes_moved = _node_bytes(node, tensor_shapes, elem_bytes)

        for name in node.output:
            shape = tensor_shapes.get(name)
            if not shape:
                continue
            elements = 1
            for dim in shape:
                if isinstance(dim, int) and dim > 0:
                    elements *= dim
            activation_bytes += elements * elem_bytes

        intensity = (flops / bytes_moved) if bytes_moved > 0 else 0.0
        total_flops += flops

        padded = _tile_padded_flops(node, tensor_shapes, tile=hw_tile)
        hw_effective_flops += padded if padded is not None else flops

        if placement == "folded":
            bound, node_time = "none", 0.0
        elif placement == "host":
            host_flops += flops
            bound, node_time = "none", host_fallback_penalty_s
        else:
            npu_flops += flops
            eff = _efficiency_for(node.op_type)
            t_compute = flops / (peak_flops * eff) if flops > 0 else 0.0
            t_memory = bytes_moved / bandwidth if bytes_moved > 0 else 0.0

            if node.op_type in COMPUTE_BOUND_OPS and intensity >= ridge_point:
                bound = "compute"
            elif node.op_type in MEMORY_BOUND_OPS or intensity < ridge_point:
                bound = "memory"
            else:
                bound = "compute"

            node_time = max(t_compute, t_memory)
            compute_time += t_compute
            memory_time += t_memory

        if placement == "host" and node.op_type not in unsupported:
            unsupported[node.op_type] = {"reason": reason, "count": 0}
        if placement == "host":
            unsupported[node.op_type]["count"] += 1

        stats = per_op[node.op_type]
        stats["count"] += 1
        stats["flops"] += flops
        stats["bytes"] += bytes_moved
        stats["time_s"] += node_time
        stats["placement"] = placement

        nodes.append(
            NodeCost(
                name=node.name or f"{node.op_type}_{len(nodes)}",
                op_type=node.op_type,
                placement=placement,
                reason=reason,
                flops=flops,
                bytes_moved=bytes_moved,
                arithmetic_intensity=intensity,
                bound=bound,
                time_s=node_time,
            )
        )

    npu_nodes = sum(1 for n in nodes if n.placement == "npu")
    host_nodes = sum(1 for n in nodes if n.placement == "host")
    folded_nodes = sum(1 for n in nodes if n.placement == "folded")

    schedulable = npu_nodes + host_nodes
    coverage = (npu_nodes / schedulable * 100.0) if schedulable else 0.0
    flops_coverage = (npu_flops / total_flops * 100.0) if total_flops else 100.0

    estimated_time = sum(n.time_s for n in nodes)

    if model_type == "cv":   # replaces the roofline sum: see CV_COMPILED_* above
        estimated_time = _cv_compiled_time_s(model, tensor_shapes, initializer_names, elem_bytes,
                                             batch_size, seq_len)
    total_bytes = weight_bytes + activation_bytes
    overall_intensity = (total_flops / total_bytes) if total_bytes else 0.0

    return RNGDReport(
        model_path=model_path,
        model_type=model_type,
        dtype=dtype,
        pe_count=max(1, int(pe_count)),
        total_nodes=len(nodes),
        npu_nodes=npu_nodes,
        host_nodes=host_nodes,
        folded_nodes=folded_nodes,
        coverage_pct=coverage,
        flops_coverage_pct=flops_coverage,
        total_flops=total_flops,
        hw_effective_flops=hw_effective_flops,
        npu_flops=npu_flops,
        host_flops=host_flops,
        weight_bytes=weight_bytes,
        activation_bytes=activation_bytes,
        total_bytes=total_bytes,
        fits_in_memory=(weight_bytes / BYTES_PER_GB) < RNGD_SPEC["memory_gb"],
        compute_bound_time_s=compute_time,
        memory_bound_time_s=memory_time,
        estimated_time_s=estimated_time,
        estimated_throughput=(1.0 / estimated_time) if estimated_time > 0 else 0.0,
        ridge_point=ridge_point,
        arithmetic_intensity=overall_intensity,
        bound="compute" if overall_intensity >= ridge_point else "memory",
        energy_j=estimated_time * RNGD_SPEC["tdp_w"],
        unsupported=unsupported,
        per_op=dict(per_op),
        nodes=nodes,
    )


def format_report(report: RNGDReport, verbose: bool = False, top_n: int = 10) -> List[str]:
    """Render a report as printable lines."""
    out: List[str] = []
    spec = RNGD_SPEC

    out.append(f"Target: {spec['name']} ({spec['arch']}, {spec['pe_count']} PE, "
               f"{spec['memory_gb']:.0f}GB HBM @ {spec['memory_bandwidth_gbps']:.0f}GB/s)")
    scale = report.pe_count / spec["pe_count"]
    out.append(f"dtype: {report.dtype} | PEs: {report.pe_count}/{spec['pe_count']} "
               f"(peak {spec['peak_tflops'].get(report.dtype, 0) * scale:.0f} TFLOPS, "
               f"{spec['memory_bandwidth_gbps'] * scale:.0f} GB/s)")
    out.append("")

    out.append("Op coverage:")
    out.append(f"  NPU:    {report.npu_nodes} nodes")
    out.append(f"  host:   {report.host_nodes} nodes")
    out.append(f"  folded: {report.folded_nodes} nodes (compile-time)")
    out.append(f"  node coverage:  {report.coverage_pct:.1f}%")
    out.append(f"  FLOPs coverage: {report.flops_coverage_pct:.1f}%")

    if report.unsupported:
        out.append("")
        out.append("Host fallback:")
        for op_type, info in sorted(
            report.unsupported.items(), key=lambda kv: -kv[1]["count"]
        ):
            out.append(f"  {op_type} x{info['count']}: {info['reason']}")

    out.append("")
    out.append("Memory:")
    out.append(f"  weight:     {report.weight_bytes / BYTES_PER_MB:.2f} MB")
    out.append(f"  activation: {report.activation_bytes / BYTES_PER_MB:.2f} MB")
    out.append(f"  total:      {report.total_bytes / BYTES_PER_MB:.2f} MB")
    fit = "fits" if report.fits_in_memory else "EXCEEDS"
    out.append(f"  weights {fit} in {spec['memory_gb']:.0f}GB HBM")

    out.append("")
    out.append("Roofline:")
    out.append(f"  FLOPs: {report.total_flops / 1e9:.2f} GFLOPs (theoretical)")
    hw_ratio = (report.hw_effective_flops / report.total_flops) if report.total_flops else 1.0
    out.append(f"  HW-effective: {report.hw_effective_flops / 1e9:.2f} GFLOPs "
               f"({hw_ratio:.2f}x, tensor-core tile padding)")
    out.append(f"  arithmetic intensity: {report.arithmetic_intensity:.2f} FLOP/byte")
    out.append(f"  ridge point:          {report.ridge_point:.2f} FLOP/byte")
    out.append(f"  -> {report.bound}-bound")

    out.append("")
    out.append("Estimate (static, not measured on device):")
    out.append(f"  compute-limited: {report.compute_bound_time_s * 1e3:.3f} ms")
    out.append(f"  memory-limited:  {report.memory_bound_time_s * 1e3:.3f} ms")
    out.append(f"  estimated:       {report.estimated_time_s * 1e3:.3f} ms")
    out.append(f"  throughput:      {report.estimated_throughput:.1f} inf/s")
    out.append(f"  energy:          {report.energy_j:.4f} J @ {spec['tdp_w']:.0f}W TDP")

    if verbose:
        out.append("")
        out.append(f"Top {top_n} ops by time:")
        ranked = sorted(report.per_op.items(), key=lambda kv: -kv[1]["time_s"])[:top_n]
        header = f"  {'op':<24} {'place':<7} {'count':>6} {'GFLOPs':>10} {'ms':>9}  {'%':>5}"
        out.append(header)
        out.append("  " + "-" * (len(header) - 2))
        for op_type, stats in ranked:
            share = (stats["time_s"] / report.estimated_time_s * 100.0
                     if report.estimated_time_s > 0 else 0.0)
            out.append(
                f"  {op_type:<24} {stats['placement']:<7} {stats['count']:>6} "
                f"{stats['flops'] / 1e9:>10.2f} {stats['time_s'] * 1e3:>9.3f}  {share:>5.1f}"
            )

    return out


def report_to_dict(report: RNGDReport) -> Dict[str, Any]:
    """Serializable form, node list excluded to keep output compact."""
    payload = {
        k: v for k, v in report.__dict__.items() if k != "nodes"
    }
    payload["target"] = RNGD_SPEC["name"]
    return payload


def main() -> int:
    import argparse

    parser = argparse.ArgumentParser(
        description="RNGD (Furiosa) target analysis for ONNX graphs",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python rngd_analyzer.py -model_name ../../outputs/gpu_artifacts/cv/resnet50/model_224x224.onnx
  python rngd_analyzer.py -model_name model.onnx -model_type llm -seq_len 512 --verbose
  python rngd_analyzer.py --refresh-ops     # re-extract op set from installed SDK
        """,
    )
    parser.add_argument("-model_name", type=str, help="Path to an ONNX model")
    parser.add_argument("-model_type", type=str, default="cv",
                        choices=["cv", "llm", "diffusion", "rnn", "text-to-audio"])
    parser.add_argument("-batch_size", type=int, default=1)
    parser.add_argument("-seq_len", type=int, default=1024)
    parser.add_argument("-img_height", type=int, default=224)
    parser.add_argument("-img_width", type=int, default=224)
    parser.add_argument("-latent_height", type=int, default=128)
    parser.add_argument("-latent_width", type=int, default=128)
    parser.add_argument("-hidden_size", type=int, default=2048)
    parser.add_argument("--pe", type=int, default=RNGD_SPEC["pe_count"],
                        help="PEs to model; use 1 to match a furiosa:N single-PE measurement")
    parser.add_argument("--dtype", type=str, default="bf16",
                        choices=["bf16", "fp16", "fp8", "int8", "fp32"])
    parser.add_argument("--tile", type=int, default=32,
                        help="GEMM output-tile size for HW-effective FLOPs (GPU tensor cores "
                             "observed at 32/64; predicts real FLOPs within ~10%% for aligned "
                             "models, under-predicts small-bottleneck nets like SqueezeNet)")
    parser.add_argument("--verbose", action="store_true", help="Show per-op breakdown")
    parser.add_argument("--json", action="store_true", help="Emit JSON instead of text")
    parser.add_argument("--refresh-ops", action="store_true",
                        help="Re-extract the supported op set from the installed SDK")

    args = parser.parse_args()

    if args.refresh_ops:
        payload = refresh_supported_ops()
        print(f"Wrote {SUPPORTED_OPS_PATH.name}: "
              f"{len(payload['native_ops'])} native, {len(payload['expanded_ops'])} expanded ops "
              f"(SDK {payload['sdk_version']})")
        return 0

    if not args.model_name:
        parser.error("-model_name is required unless --refresh-ops is given")

    report = analyze_for_rngd(
        model_path=args.model_name,
        model_type=args.model_type,
        batch_size=args.batch_size,
        seq_len=args.seq_len,
        img_height=args.img_height,
        img_width=args.img_width,
        latent_height=args.latent_height,
        latent_width=args.latent_width,
        hidden_size=args.hidden_size,
        dtype=args.dtype,
        pe_count=args.pe,
        hw_tile=args.tile,
    )

    if args.json:
        print(json.dumps(report_to_dict(report), indent=2))
    else:
        for line in format_report(report, verbose=args.verbose):
            print(line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
