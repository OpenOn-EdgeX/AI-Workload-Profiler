#!/usr/bin/env python3
"""실측 + 대조. Profile the 5 CV + 5 LLM models on GPU and RNGD NPU.

Two responsibilities (예측은 여기 없음 -- 그건 estimate.py의 '내 기법'):
  1) MEASURE (--device, HW 필요): 하드웨어 카운터/런타임이 실제로 내는 값만 저장.
  2) REPORT  (--report, CPU-only): estimate.py의 예측을 받아 실측(results.json)과
     대조하고, NPU는 roofline 예측 시간으로 시간 역검증까지 한다.

측정되는 것:
  GPU  - FLOPs  : Nsight Compute HW counters (tensor + FP), real DRAM traffic
         memory : torch.cuda peak allocation
  NPU  - time   : PE cycle counter (host time excluded)
         memory : device payload actually copied (CV) / runtime load-plan + smi
                  DRAM in_use delta (LLM)
         FLOPs  : NOT measured -- NPU엔 FLOP 카운터가 없음. 예측은 estimate.py가 내고,
                  실측 PE-cycle 시간으로 --report에서 역검증한다.

Results go to outputs/measurements/results.json keyed by "<model>|<device>", so
GPU and NPU passes accumulate independently. NPU holds furiosa:0 exclusively, so
run it as its own pass:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    python src/profiler/measure.py --device gpu          # 실측 (L40S, OnEdgeX 기준 GPU)
    python src/profiler/measure.py --device npu          # 실측 (NPU 단독 점유)
    python src/profiler/measure.py --report              # 예측(estimate.py) + 역검증
"""

from __future__ import annotations

import argparse
import contextlib
import importlib.util
import json
import os
import sys
import time
import unicodedata
from pathlib import Path
from typing import Any, Optional

import model_set

# Keep the native runtime at INFO: the memory allocation plan (weights / IO / KV)
# we parse for the memory breakdown is emitted at INFO. We must NOT drop it to warn
# (that zeroes the breakdown). Terminal noise is handled by fd redirects instead --
# the load plan is captured to a temp file, and generate/shutdown are fd-silenced
# (see _quiet_stderr). setdefault so an explicit RUST_LOG from the shell still wins.
os.environ.setdefault("RUST_LOG", "info")

# Drop the noisy "LTW Backend is provided temporarily..." UserWarning at import.
import warnings  # noqa: E402
warnings.filterwarnings("ignore", message=".*LTW Backend.*")

ROOT = Path(__file__).resolve().parents[2]
BENCH_PATH = ROOT / "src" / "furiosa" / "bench.py"
RESULTS_PATH = ROOT / "outputs" / "measurements" / "results.json"
TRACE_DIR = ROOT / "outputs" / "measurements" / "npu_trace"
MB = 1024 ** 2

# All CV models compile at fusion=4 (one uniform group -> one process, no
# write-once set_fusion headaches). fusion=1 is NOT an option for the resnets
# (3x3 convs fail to tile in a single PE's SRAM), so 4 is the uniform choice.
CV_FUSION = 4
CV_MODELS = {name: CV_FUSION for name in model_set.CV_MODELS}   # README 모델 세트 (model_set.py)
LLM_MODELS = model_set.LLM_MODELS
NPU_UNSUPPORTED = model_set.NPU_UNSUPPORTED


def _load_module(name: str, path: Path) -> Any:
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


# Nsight Compute metrics. Tensor path (bf16) already reports FLOPs directly
# (calibrated: a 1024^3 matmul reads exactly 2*1024^3). Non-tensor FP ops are
# thread-instruction counts, so FFMA is doubled. DRAM sums give real memory
# traffic (bytes actually moved), distinct from peak allocation.
NCU_METRICS = ",".join([
    "dram__bytes_read.sum",
    "dram__bytes_write.sum",
    "sm__ops_path_tensor_src_bf16_dst_fp32.sum",
    "sm__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "sm__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "sm__sass_thread_inst_executed_op_fmul_pred_on.sum",
])
NCU_RUNNER = ROOT / "src" / "profiler" / "_ncu_runner.py"


def measure_ncu_gpu(kind: str, name: str, python: str) -> dict:
    """Profile one forward on GPU with Nsight Compute, aggregating over kernels.

    Isolates the measured forward via the NVTX 'MEASURE' range so warmup and
    input setup are excluded. Reports real DRAM traffic and hardware-executed
    FLOPs (tensor-core padding included), which run higher than the theoretical
    op count on shapes that do not fill tensor-core tiles.
    """
    import csv
    import io
    import subprocess

    cmd = ["ncu", "--nvtx", "--nvtx-include", "MEASURE/", "--csv",
           "--metrics", NCU_METRICS, "--target-processes", "all",
           python, str(NCU_RUNNER), kind, name]
    # ncu takes its lock at $TMPDIR/nsight-compute-lock (default /tmp). Once another
    # user has created /tmp/nsight-compute-lock, fs.protected_regular=2 forbids us
    # from opening it (sticky /tmp, even at mode 666) -> InterprocessLockFailed and
    # zero kernels profiled. Keep the lock in a directory we own.
    env = dict(os.environ)
    env["TMPDIR"] = str(Path.home() / ".cache" / "ncu-tmp")
    Path(env["TMPDIR"]).mkdir(parents=True, exist_ok=True)
    cp = subprocess.run(cmd, capture_output=True, text=True, timeout=3600, env=env)
    out = cp.stdout
    lines = [l for l in out.splitlines() if not l.startswith("==")]
    rows = [r for r in csv.DictReader(io.StringIO("\n".join(lines))) if r.get("Metric Name")]

    agg: dict[str, float] = {}
    for r in rows:
        try:
            agg[r["Metric Name"]] = agg.get(r["Metric Name"], 0.0) + float(r["Metric Value"].replace(",", ""))
        except (ValueError, KeyError):
            pass
    if not rows:
        errs = [l for l in (cp.stdout + cp.stderr).splitlines() if l.startswith("==ERROR==")]
        raise RuntimeError("ncu produced no kernel rows: "
                           + ("; ".join(errs[:2]) if errs else "NVTX range not captured?"))

    dram = agg.get("dram__bytes_read.sum", 0) + agg.get("dram__bytes_write.sum", 0)
    tensor = agg.get("sm__ops_path_tensor_src_bf16_dst_fp32.sum", 0)
    fp = (2 * agg.get("sm__sass_thread_inst_executed_op_ffma_pred_on.sum", 0)
          + agg.get("sm__sass_thread_inst_executed_op_fadd_pred_on.sum", 0)
          + agg.get("sm__sass_thread_inst_executed_op_fmul_pred_on.sum", 0))
    return {
        "profiler": "ncu",
        "kernels": len({r["ID"] for r in rows if r.get("ID")}),
        "dram_traffic_mb": dram / MB,
        "flops_g": (tensor + fp) / 1e9,
        "tensor_flops_g": tensor / 1e9,
        "nontensor_flops_g": fp / 1e9,
        "note": "hardware-executed via Nsight Compute (tensor-core padding included)",
    }


def save_result(key: str, entry: dict) -> None:
    RESULTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    results = json.loads(RESULTS_PATH.read_text()) if RESULTS_PATH.exists() else {}
    results[key] = entry
    RESULTS_PATH.write_text(json.dumps(results, indent=2, ensure_ascii=False))


def _params_bytes(model: Any) -> int:
    return sum(p.numel() * p.element_size() for p in model.parameters())


def _profiler_flops(run, activities) -> int:
    """Sum FLOPs counted by torch.profiler over one call of `run`."""
    from torch.profiler import profile
    with profile(activities=activities, with_flops=True) as prof:
        run()
    return int(sum(max(0, e.flops) for e in prof.key_averages()))


# --------------------------------------------------------------------------- GPU

def measure_cv_gpu(name: str, image_size: int = 224, dtype: str = "bf16") -> dict:
    import torch
    import torchvision.models as tvm
    from torch.profiler import ProfilerActivity

    td = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}[dtype]
    model = getattr(tvm, name)(weights=None).eval().to("cuda", td)
    x = torch.randn(1, 3, image_size, image_size, dtype=td, device="cuda")
    weight_b = _params_bytes(model)

    with torch.no_grad():
        model(x)  # warm/alloc
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        model(x)
        torch.cuda.synchronize()
        peak_b = torch.cuda.max_memory_allocated()
        flops = _profiler_flops(lambda: model(x),
                                [ProfilerActivity.CPU, ProfilerActivity.CUDA])

    return {"weight_mb": weight_b / MB, "peak_mem_mb": peak_b / MB,
            "activation_mb": max(0, peak_b - weight_b) / MB,
            "flops_g": flops / 1e9, "dtype": dtype, "image_size": image_size}


def measure_llm_gpu(hf_id: str, seq_len: int = 128, dtype: str = "bf16") -> dict:
    import torch
    from torch.profiler import ProfilerActivity
    from transformers import AutoModelForCausalLM

    td = {"bf16": torch.bfloat16, "fp16": torch.float16}[dtype]
    model = AutoModelForCausalLM.from_pretrained(hf_id, dtype=td).eval().to("cuda")
    ids = torch.randint(0, model.config.vocab_size, (1, seq_len), device="cuda")
    weight_b = _params_bytes(model)

    with torch.no_grad():
        model(ids)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        model(ids)
        torch.cuda.synchronize()
        peak_b = torch.cuda.max_memory_allocated()
        flops = _profiler_flops(lambda: model(ids),
                                [ProfilerActivity.CPU, ProfilerActivity.CUDA])

    return {"weight_mb": weight_b / MB, "peak_mem_mb": peak_b / MB,
            "activation_mb": max(0, peak_b - weight_b) / MB,
            "flops_g": flops / 1e9, "dtype": dtype, "seq_len": seq_len,
            "note": "single forward (prefill), not full generation"}


# --------------------------------------------------------------------------- NPU

def _npu_used_bytes(smi, device_index: int = 0) -> int:
    """NPU DRAM bytes in use, summed over the device's per-PE memory blocks.

    furiosa-smi (2026.4) exposes memory_usage() as {PE range: MemoryInfo}, each with
    in_use_bytes() / total_bytes(). This is the NPU analogue of
    torch.cuda.max_memory_allocated -- the only hardware-measured resource on the
    NPU (there is no FLOP counter; PE counters report cycles, not ops).
    """
    dev = smi.list_devices()[device_index]
    try:
        return int(sum(m.in_use_bytes() for m in dev.memory_usage().values()))
    except Exception:
        return -1


@contextlib.contextmanager
def _quiet_stderr():
    """Redirect fd 1 AND fd 2 to /dev/null for the block. The Furiosa native (Rust)
    runtime writes its INFO tracing to stdout (fd 1), not stderr, so a Python-level
    filter can't catch it and an fd-2-only redirect misses it -- both fds must go."""
    saved1, saved2 = os.dup(1), os.dup(2)
    devnull = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(devnull, 1); os.dup2(devnull, 2)
        yield
    finally:
        os.dup2(saved1, 1); os.dup2(saved2, 2)
        os.close(saved1); os.close(saved2); os.close(devnull)


def _pe_exec_cycles(smi, device_index: int = 0) -> list:
    pcs = smi.list_devices()[device_index].performance_counter().values()   # {PE 번호: 카운터}
    return [int(pc.task_execution_cycle()) for pc in pcs]


def measure_cv_npu(name: str, fusion: int, bench: Any, device_index: int = 0,
                   image_size: int = 224, warmup: int = 10, repeat: int = 100) -> dict:
    """CV NPU measurement -- MEASURED quantities only (time + memory).

    - time   : PE cycle counter around the repeat loop (host time excluded).
    - memory : bytes of every tensor actually copied to the NPU (lifted weights/
               consts + inputs + outputs). smi's DRAM in_use does NOT track the
               eager furiosa.torch path (verified: stays 0 through compile+run;
               it only counts furiosa-runtime/LLM allocations), so the device
               payload is the measurable ground truth here.

    FLOPs are deliberately NOT computed here: the NPU has no FLOP counter, so any
    FLOPs number would be a graph estimate, not a measurement. FLOPs are produced
    in estimate.py by the graph technique.
    device_index picks the physical NPU (npu0, npu1, ...).
    """
    import furiosa_smi as smi

    # furiosa:K indexes groups of `fusion` PEs (8 PEs per NPU), so at fusion=4
    # furiosa:1 is npu0 PE4-7, not npu1 -- map the physical NPU to its first group.
    dev = f"furiosa:{device_index * 8 // fusion}"
    model, example = bench.build_model(name, image_size, "bf16")
    runnable, lifted = bench.compile_for_rngd(model, example, dev, fusion)
    inputs = [t.to(dev) for t in example]
    call = tuple(inputs)   # SDK 2026.4: 모듈이 가중치를 들고 있어 입력만 넘긴다 (lifted 는 payload 계산용)

    result = runnable(*call)  # first run: weights/IO land on the NPU
    outs = result if isinstance(result, (list, tuple)) else [result]
    payload_b = sum(t.numel() * t.element_size() for t in lifted) \
        + sum(t.numel() * t.element_size() for t in inputs) \
        + sum(t.numel() * t.element_size() for t in outs if hasattr(t, "numel"))
    device_payload_mb = payload_b / MB

    def _sync(r):   # runs are queued on the stream (up to 32 in flight); copying out waits for them
        (r[0] if isinstance(r, (list, tuple)) else r).to("cpu")

    for _ in range(max(0, warmup - 1)):
        r = runnable(*call)
    _sync(r if warmup > 1 else result)
    freq_hz = smi.list_devices()[device_index].core_frequency()[0] * 1e6   # PE 주파수 MHz
    before = _pe_exec_cycles(smi, device_index)
    for _ in range(repeat):
        r = runnable(*call)
    _sync(r)   # without this the last runs are still in flight and their cycles are missed
    after = _pe_exec_cycles(smi, device_index)

    deltas = [a - b for a, b in zip(after, before)]
    peak_cyc = max(deltas) if deltas else 0
    busy_pe = sum(1 for d in deltas if d > peak_cyc * 0.1) if peak_cyc else 0  # actually-active PEs
    npu_time_s = (peak_cyc / freq_hz) if freq_hz > 0 else 0.0
    return {"npu_time_ms": (npu_time_s / repeat) * 1e3 if repeat else None,  # MEASURED (PE cycles)
            "npu_cycles": (peak_cyc / repeat) if repeat else None,  # MEASURED raw PE cycles / forward
            "device_payload_mb": device_payload_mb,      # MEASURED: bytes copied to NPU
            "busy_pe": busy_pe, "fusion": fusion,
            "note": "MEASURED only. npu_time_ms from the PE cycle counter (host time excluded); "
                    "device_payload_mb = weights/consts + IO tensors actually copied to the NPU "
                    "(smi in_use does not track the eager torch path, so the payload is ground "
                    "truth). FLOPs are not measurable on the NPU (no HW counter); they are "
                    "produced in estimate.py by the graph technique"}


def measure_llm_npu_split(name: str, device_index: int = 0, fusion: int = 4, repeat: int = 3) -> dict:
    """LLM NPU measurement for models furiosa-llm cannot build (model_set.NPU_SPLIT):
    prefill only, CPU part (embedding/mask/RoPE) + per-layer NPU modules (src/furiosa/split_llm.py).

      - time   : PE cycle counter over one prefill of LLM_SEQ tokens (NPU work only; the
                 host<->NPU hops between layers are not in it)
      - memory : bytes copied to the NPU = weights of the NPU modules + IO tensors (smi in_use
                 does not track furiosa.torch modules, same as the CV path)
      - accuracy: last-position logits vs the same model on CPU (bf16)
    """
    import furiosa_smi as smi
    import torch

    split = _load_module("split_llm", ROOT / "src" / "furiosa" / "split_llm.py")
    from transformers import AutoTokenizer
    from transformers.utils import logging as hf_logging
    hf_logging.disable_progress_bar()   # 표 사이에 "Loading weights" 진행 표시줄이 끼지 않게

    hf_id = LLM_MODELS[name]
    tok = AutoTokenizer.from_pretrained(hf_id)
    ids = tok("The quick brown fox jumps over the lazy dog. " * 32, return_tensors="pt",
              add_special_tokens=False).input_ids[:, :LLM_SEQ]
    run = split.SplitPrefill(hf_id, LLM_SEQ, fusion=fusion, device=f"furiosa:{device_index}")
    with torch.no_grad():
        ref = run.model(ids, attention_mask=run.mask, use_cache=False).logits[0, -1].float()

    t0 = time.time()
    run.build(ids)
    compile_s = time.time() - t0
    out = run(ids)   # warm

    freq_hz = smi.list_devices()[device_index].core_frequency()[0] * 1e6
    before = _pe_exec_cycles(smi, device_index)
    for _ in range(repeat):
        out = run(ids)
    after = _pe_exec_cycles(smi, device_index)
    deltas = [a - b for a, b in zip(after, before)]
    peak = max(deltas) if deltas else 0
    busy_pe = sum(1 for d in deltas if d > peak * 0.1) if peak else 0
    last = out[0, -1].float()
    return {"prefill_tokens": int(ids.shape[1]),
            "prefill_time_ms": (peak / freq_hz / repeat) * 1e3 if freq_hz > 0 else None,
            "prefill_cycles": peak / repeat if repeat else None,
            "busy_pe": busy_pe, "fusion": fusion,
            # smi in_use does not track furiosa.torch modules (as for CV) -> bytes copied to the NPU
            "device_payload_mb": (run.npu_weight_bytes() + run.io_bytes(ids)) / MB,
            "npu_weights_mb": run.npu_weight_bytes() / MB,
            "compile_s": compile_s,
            "last_top1_agree": bool(last.argmax() == ref.argmax()),
            "last_logits_rel_err": float((last - ref).norm() / ref.norm()),
            "runner": f"split_llm: CPU = {split.CPU_PARTS}; NPU = decoder layers + norm/lm_head",
            "note": "MEASURED only. prefill only (no KV cache -> no decode). time: PE cycle counter. "
                    "device_payload_mb: weights of the NPU modules + IO tensors copied to the NPU "
                    "(smi does not track furiosa.torch, as for CV)"}


def measure_llm_npu(name: str, artifact_dir: Path, device_index: Optional[int] = None,
                    gen_tokens: int = 32, repeat: int = 3) -> dict:
    """LLM NPU measurement -- MEASURED quantities only (time + memory + tokens).

    SDK 2026.4: artifact_dir holds the FXB from build_artifact.py (model.fxb + fxb_source.json +
    source/, the HF checkout fixed for the registry fallback) -> LLM(source/, fxb=model.fxb) on the
    chips the build used (model_set.npu_llm_load). Multi-chip builds sum HBM / PE counters over them.

      - memory : real HBM occupancy, measured two ways that cross-check:
                 (a) furiosa-smi DRAM in_use_bytes delta across load (actual bytes
                     the runtime reserves on the chip), and
                 (b) the runtime's allocation plan from its load log
                     (weights / binary / IO / KV breakdown).
      - time   : NPU-only execution time from the PE cycle counter, split into
                 prefill (compute-bound) and decode (memory-bound) phases.
      - tokens : prompt / generated counts read back from the generation output.

    FLOPs are deliberately NOT computed here: the NPU has no FLOP counter, so any
    FLOPs number is a graph estimate, not a measurement. FLOPs are produced in
    estimate.py by the graph technique.

    Generation needs preset (or decode+extend) buckets; small-bucket artifacts
    crash it (os error -110 / Hang), which is a build issue, not measurement.
    """
    import os
    import re
    import tempfile

    import furiosa_smi as smi

    from furiosa_llm import LLM, SamplingParams

    ci = device_index if device_index is not None else 0
    source, fxb, devices = model_set.npu_llm_load(artifact_dir, ci)
    chips = sorted({int(d.split(":")[1]) for d in devices})
    # HBM in use before the model is on-device (multi-chip builds: summed over their chips)
    dram_before = sum(_npu_used_bytes(smi, c) for c in chips)

    def _pe_cycles() -> list:   # every PE of every chip the model runs on
        return [c for chip in chips for c in _pe_exec_cycles(smi, chip)]

    # Load with fd-level capture to also read the runtime's allocation plan.
    saved_err, saved_out = os.dup(2), os.dup(1)
    tmp = tempfile.NamedTemporaryFile(mode="w+", suffix=".log", delete=False)
    try:
        os.dup2(tmp.fileno(), 2); os.dup2(tmp.fileno(), 1)
        try:
            # Pin load + counters to the chips the FXB was built for ("npu:<chip>:<pe>").
            # The runtime reserves all free HBM for the KV pool, so kv_pool_mb below is
            # occupancy as-measured, not a requirement.
            llm = LLM(source, fxb=fxb, devices=devices)
        finally:
            os.dup2(saved_err, 2); os.dup2(saved_out, 1)
            os.close(saved_err); os.close(saved_out)
    finally:
        tmp.flush(); tmp.seek(0); log = tmp.read(); tmp.close(); os.unlink(tmp.name)

    # HBM in use with weights + KV resident. smi refreshes a few seconds after the load, so wait
    # until the reading has moved off the pre-load value and holds for 1 s.
    dram_after, prev = -1, None
    for _ in range(60):
        dram_after = sum(_npu_used_bytes(smi, c) for c in chips)
        if dram_after > dram_before and dram_after == prev:
            break
        prev = dram_after
        time.sleep(1)
    dram_used_mb = ((dram_after - dram_before) / MB) if (dram_before >= 0 and dram_after >= 0) else None

    def _mib(p):   # summed over PP ranks / chips (multi-chip loads log one line each)
        ms = re.findall(p, log)
        return sum(float(v) * (1024 if u.lower().startswith("gi") else 1) for v, u in ms) if ms else None
    # SDK 2026.4 load log: weights are printed to 0.1 GiB, the kernel binary is not printed
    weights = _mib(r"Total size of parameters loaded: ([\d.]+)\s*(MiB|GiB)")
    binary = None
    io_mem = _mib(r"target_io_reserve=([\d.]+)\s*(MB|MiB|GiB)")
    kv = _mib(r"kv_cache_budget=([\d.]+)\s*(MB|MiB|GiB)")
    # model footprint = HBM the load took (smi) minus the KV pool the runtime reserves greedily:
    # weights + kernel binary + IO, all measured. Falls back to the log sum without smi.
    model_footprint = (dram_used_mb - kv) if (dram_used_mb is not None and kv is not None) \
        else (sum(v for v in (weights, io_mem) if v) or None)

    # Two separated phases so the measured time actually validates something:
    #   prefill (long prompt, 1 new token)  -> compute-bound -> checks the FLOPs estimate
    #   decode  (2-token prompt, N tokens)  -> memory-bound  -> checks bytes/token
    # prefill = exactly LLM_SEQ tokens, the length estimate.py counts the graph FLOPs at
    from transformers import BatchEncoding
    prefill_prompt = ("The quick brown fox jumps over the lazy dog. " * 32).strip()
    ids = llm.tokenizer(prefill_prompt, add_special_tokens=False)["input_ids"][:LLM_SEQ]
    prefill_ids = BatchEncoding({"input_ids": ids, "attention_mask": [1] * len(ids)})
    sp_prefill = SamplingParams(max_tokens=1, temperature=0.0)
    sp_decode = SamplingParams(max_tokens=gen_tokens, temperature=0.0)
    try:
        with _quiet_stderr():
            warm_p = llm.generate(prefill_prompt, sp_prefill, prompt_token_ids=prefill_ids)  # warm prefill bucket
            warm_d = llm.generate("hello", sp_decode)          # warm decode path
        outp = warm_p[0] if isinstance(warm_p, (list, tuple)) else warm_p
        n_prefill = len(getattr(outp, "prompt_token_ids", []) or [])
        out = warm_d[0] if isinstance(warm_d, (list, tuple)) else warm_d
        n_prompt = len(getattr(out, "prompt_token_ids", []) or [])
        comp = getattr(out, "outputs", None)
        n_gen = len(comp[0].token_ids) if comp else gen_tokens
        total_tokens = n_prompt + n_gen

        freq_hz = smi.list_devices()[ci].core_frequency()[0] * 1e6   # PE 주파수 MHz

        # phase A: prefill-dominated (the single decode step is ~1/n_prefill noise)
        before = _pe_cycles()
        with _quiet_stderr():
            for _ in range(repeat):
                llm.generate(prefill_prompt, sp_prefill, prompt_token_ids=prefill_ids)
        after = _pe_cycles()
        d_p = [a - b for a, b in zip(after, before)]
        peak_p = max(d_p) if d_p else 0
        prefill_time_s = (peak_p / freq_hz / repeat) if freq_hz > 0 else 0.0

        # phase B: decode-dominated
        before = _pe_cycles()
        with _quiet_stderr():
            for _ in range(repeat):
                llm.generate("hello", sp_decode)
        after = _pe_cycles()
    finally:
        # release the NPU so the next model can allocate it (the weakref finalizer
        # is non-deterministic; without this the next load hits "No available devices")
        with _quiet_stderr():
            with contextlib.suppress(Exception):
                llm.shutdown()
        # shutdown returns before the HBM is handed back; wait for it so the next model's
        # "before" reading is not taken with this model's KV pool still resident
        for _ in range(120):
            if sum(_npu_used_bytes(smi, c) for c in chips) <= dram_before + 64 * MB:
                break
            time.sleep(0.5)

    deltas = [a - b for a, b in zip(after, before)]
    peak_cyc = max(deltas) if deltas else 0
    busy_pe = sum(1 for d in deltas if d > peak_cyc * 0.1) if peak_cyc else 0  # actually-active PEs
    decode_run_s = (peak_cyc / freq_hz / repeat) if freq_hz > 0 else 0.0
    # the 2-token prompt pass costs ~one weights sweep, count it as one extra step
    decode_s_per_token = (decode_run_s / (n_gen + 1)) if n_gen else None

    # decode-side: effective HBM bandwidth implied by one weights sweep per token.
    # Both inputs are measured (weights from the runtime load plan, time from the PE
    # cycle counter), so this is a measured bandwidth -- no FLOP estimate involved.
    weights_bytes = (weights or 0) * MB
    decode_eff_bw_gbps = (weights_bytes / decode_s_per_token / 1e9) \
        if (weights_bytes and decode_s_per_token and decode_s_per_token > 0) else None

    npu_time_s = decode_run_s
    return {"prompt_tokens": n_prompt,                  # MEASURED (from generation output)
            "gen_tokens": n_gen, "total_tokens": total_tokens,
            # --- phase-separated timings (MEASURED, PE cycle counter) ---
            "prefill_tokens": n_prefill,
            "prefill_time_ms": prefill_time_s * 1e3,
            "prefill_cycles": (peak_p / repeat) if repeat else None,  # MEASURED raw cycles / prefill
            "decode_ms_per_token": (decode_s_per_token * 1e3) if decode_s_per_token else None,
            "decode_eff_bw_gbps": decode_eff_bw_gbps,   # weights(meas)/decode-time(meas)
            "npu_time_ms": npu_time_s * 1e3, "busy_pe": busy_pe,
            # --- memory (MEASURED) ---
            "memory_mb": model_footprint,               # smi DRAM delta - KV pool = weights+binary+IO
            "weights_mb": weights, "io_mb": io_mem, "binary_mb": binary,
            "dram_used_mb": dram_used_mb, "kv_pool_mb": kv,  # smi DRAM delta / runtime reservation
            "note": "MEASURED only. time: PE cycle counter (prefill / decode phases). "
                    "memory: runtime load-plan log (weights+binary+IO) + smi DRAM in_use delta "
                    "(KV pool = runtime greedy reservation, uncappable in SDK). "
                    "FLOPs are not measurable on the NPU (no HW counter); they are produced "
                    "in estimate.py by the graph technique"}


# ============================================================================
# REPORT MODE: 실측 + 대조(역검증). CPU-only, no hardware.
#
# 관심사 분리: 예측(내 기법)은 estimate.py가 담당한다. 이 파일은 estimate.py를
# 호출해 예측을 받고 실측(results.json)과 대조만 한다. 여기에 더해, NPU 시간
# 역검증을 위한 roofline 예측 시간을 rngd_analyzer로 계산한다 -- 이건 대조용
# 참조 모델이지 estimate의 '내 기법'이 아니라 measure의 대조 machinery다.
# 옛 compare_npu.py의 시간 역검증이 여기로 흡수됨.
#
#     python src/profiler/measure.py --device npu      # 실측 -> results.json
#     python src/profiler/measure.py --report          # estimate.py 예측 + 역검증
#
# NPU FLOPs가 실측이 아니라 예측인 이유: NPU엔 FLOP 카운터가 없다. 하지만 그 예측은
# 실제로 컴파일되어 돌아간 아티팩트의 정확한 op 카운트이고, 실측 PE-cycle 시간이
# 그걸 역검증한다: NPU엔 FLOP 카운터가 없으므로
#
#     achieved TFLOPS = 재구성 FLOPs / 실측 시간(PE cycle counter)
#     utilization     = achieved TFLOPS / peak(=32 TFLOPS/PE x busy_pe)
#
# 로 "실측 실행이 낸 실효 연산율"을 낸다. peak 대비 낮으면 그만큼 utilization이 낮은 것
# (문서상 bf16 최악 1/32까지 가능). 예측 시간(roofline)은 쓰지 않는다.
# ============================================================================

ONNX_DIR = ROOT / "src" / "onnx"
ESTIMATE_PATH = ROOT / "src" / "profiler" / "estimate.py"
NPU_PEAK_TFLOPS_PER_PE = 32.0    # 256 TFLOPS bf16 / 8 PE (datasheet)
NPU_PE_COUNT = 8
# Two clocks: the tensor units run at tcp_frequency 1000 MHz (the 32 TFLOPS/PE peak and the
# roofline cycles are on this clock), the PE cycle counter ticks at core_frequency 2000 MHz
# (measured: task_execution_cycle / (utilization x wall) = 2.000 GHz). FLOP/cycle uses TCP cycles.
NPU_TCP_GHZ = 1.0
NPU_COUNTER_GHZ = 2.0
LLM_SEQ = 128                    # prefill length for the roofline reference


def _roofline_npu_fpc(rngd: Any, flops_g: float, kind: str, name: str,
                      subdir: Optional[str], fusion: int) -> Optional[float]:
    """'아닐때(not full)' 예측 FLOP/cycle = 재구성 FLOPs / rngd_analyzer 예측 시간(@1.0GHz TCP cycle).
    CV = 2026.4 컴파일 경로 시간 모델(연산마다 고정 비용 + max(가중치 로드, 계산), 1 forward),
    LLM = roofline (prefill)."""
    if kind == "cv":
        onnx = ROOT / "outputs" / "gpu_artifacts" / "cv" / name / "model_224x224.onnx"
        if onnx.exists():
            t_ms = rngd.analyze_for_rngd(str(onnx), model_type="cv", pe_count=fusion,
                                         dtype="bf16").estimated_time_s * 1e3
        else:
            return None
    else:
        onnx = ROOT / "outputs" / "gpu_artifacts" / "llm" / (subdir or name) / "model.onnx"
        if onnx.exists():
            t_ms = rngd.analyze_for_rngd(str(onnx), model_type="llm", seq_len=LLM_SEQ, pe_count=fusion,
                                         dtype="bf16").estimated_time_s * 1e3
        else:
            return None
    # FLOP/cycle = FLOPs / (roofline_time_ms x 1e6 cycles/ms @1.0GHz)
    return (flops_g * 1e9) / (t_ms * 1e6) if t_ms > 0 else None


def _load_measured() -> dict:
    """Measured values from results.json, keyed by (model, device).

    GPU: flops_g = ncu HW counter (<name>|gpu-ncu), memory = torch peak (<name>|gpu).
         ncu DRAM traffic 은 읽고 쓴 바이트 총량이라 메모리 크기와 비교하지 않는다.
    NPU: memory (device payload / load plan) + time (PE cycle); NO FLOPs
    (no hardware counter). LLM time uses the prefill phase (compute-bound).
    """
    if not RESULTS_PATH.exists():
        return {}
    results = json.loads(RESULTS_PATH.read_text())

    def entry(prefix: str):   # newest ok run among <name>|npu, <name>|npu0, <name>|npu1, ...
        runs = [v for k, v in results.items()
                if (k == prefix or (k.startswith(prefix) and k[len(prefix):].isdigit())) and v.get("ok")]
        return max(runs, key=lambda v: v.get("ts", ""))["metric"] if runs else None

    out: dict = {}
    for name in list(CV_MODELS) + list(LLM_MODELS):
        ncu = results.get(f"{name}|gpu-ncu")
        ncu = ncu["metric"] if ncu and ncu.get("ok") else None
        torch_gpu = results.get(f"{name}|gpu")
        torch_gpu = torch_gpu["metric"] if torch_gpu and torch_gpu.get("ok") else None
        if ncu or torch_gpu:
            out[(name, "gpu")] = {
                "flops_g": (ncu or {}).get("flops_g"),
                "memory_mb": (torch_gpu or {}).get("peak_mem_mb"),
                "time_ms": None,
            }
        n = entry(f"{name}|npu")
        if n:
            out[(name, "npu")] = {
                "flops_g": None,  # no NPU FLOP counter
                "memory_mb": n.get("device_payload_mb") or n.get("memory_mb"),
                # LLM: prefill phase is compute-bound (validates FLOPs); CV: the forward
                "time_ms": n.get("prefill_time_ms") or n.get("npu_time_ms"),
                "cycles": n.get("prefill_cycles") or n.get("npu_cycles"),  # MEASURED raw PE cycles
                "busy_pe": n.get("busy_pe"),  # actually-active PEs (for peak normalisation)
                "fusion": n.get("fusion"),    # PEs per logical device (CV, split LLM)
            }
    return out


def run_report(devices: list) -> int:
    """실측(results.json) vs 예측(estimate.py 내 기법) 대조 표.

    예측은 estimate.py가 낸다 (여기서 재구현하지 않음). measure는 그걸 받아 실측과
    대조한다. NPU FLOPs는 HW 카운터가 없어 실측 불가 -> 재구성 FLOPs(그래프 op 카운트)를
    실측 시간(PE cycle)으로 나눠 achieved TFLOPS를 내고, peak 대비 utilization으로 본다.
    """
    est = _load_module("estimate_report", ESTIMATE_PATH)
    sys.path.insert(0, str(ONNX_DIR))
    rngd = _load_module("rngd_report", ONNX_DIR / "rngd_analyzer.py")
    measured = _load_measured()

    rows = []
    for dev in devices:
        rows += est.estimate(dev)   # 내 기법 호출 (예측 전용)

    for r in rows:
        m = measured.get((r["model"], r["device"])) or {}
        r["meas_flops_g"] = m.get("flops_g")
        r["meas_memory_mb"] = m.get("memory_mb")
        r["meas_time_ms"] = m.get("time_ms")
        r["flops_err"] = (100 * (m["flops_g"] / r["flops_g"] - 1)
                          if m.get("flops_g") and r.get("flops_g") else None)
        r["memory_err"] = (100 * (m["memory_mb"] / r["memory_mb"] - 1)
                           if m.get("memory_mb") and r.get("memory_mb") else None)
        # NPU FLOPs, 단위 FLOP/cycle. 예측 두 개 + 실측 + 오차:
        #   full(peak)  = util 100% 이상치 = 32,000 FLOP/cycle/PE x busy_pe (32 TFLOPS/PE ÷ 1.0GHz)
        #   아닐때(rf)  = roofline 예측(효율/DMA 반영) = 재구성 FLOPs / roofline 예측 cycle
        #   실측        = 재구성 FLOPs / 실측 TCP cycle (= 실측 시간 x 1.0GHz; PE 카운터는 2GHz)
        #   오차        = 실측/아닐때(rf) - 1  (현실적 예측 대비 얼마나 맞나)
        r["full_fpc"] = r["rf_fpc"] = r["achieved_fpc"] = r["fpc_err"] = r["cycles"] = None
        if r["device"] == "npu" and r.get("flops_g"):
            cyc = (m["time_ms"] * 1e6 * NPU_TCP_GHZ) if m.get("time_ms") else \
                (m["cycles"] * NPU_TCP_GHZ / NPU_COUNTER_GHZ if m.get("cycles") else None)
            if cyc:
                r["cycles"] = cyc
                r["achieved_fpc"] = r["flops_g"] * 1e9 / cyc
            r["full_fpc"] = NPU_PEAK_TFLOPS_PER_PE * 1e3 * (m.get("busy_pe") or NPU_PE_COUNT)
            # PEs the run used: CV / split LLM = fusion, FXB LLM = all 8
            pe = CV_MODELS[r["model"]] if r["model"] in CV_MODELS else (m.get("fusion") or NPU_PE_COUNT)
            r["rf_fpc"] = _roofline_npu_fpc(rngd, r["flops_g"], r["kind"], r["model"],
                                            model_set.gpu_onnx_dir(r["model"]) if r["model"] in LLM_MODELS else None,
                                            pe)
            if r["achieved_fpc"] and r["rf_fpc"]:
                r["fpc_err"] = 100 * (r["achieved_fpc"] / r["rf_fpc"] - 1)

    def f(v, w, p, pct=False):   # 숫자 칸 (빈 값 = 공백)
        if v is None:
            return " " * w
        return f"{v:>{w - 1}.{p}f}%" if pct else f"{v:>{w},.{p}f}"

    def h(s, w):   # 한글 2칸 폭을 고려한 오른쪽 정렬
        dw = sum(2 if unicodedata.east_asian_width(c) in "WF" else 1 for c in s)
        return " " * max(0, w - dw) + s

    for dev in devices:
        drows = [r for r in rows if r["device"] == dev]
        if not drows:
            continue
        if dev == "gpu":
            print("\n[GPU] 예측 vs 실측")
            print(f"{'모델' + ' ' * 18}|{h('FLOPs(G) 예측', 15)}{h('실측', 9)}{h('오차', 8)}"
                  f"  |{h('메모리(MB) 예측', 16)}{h('실측', 9)}{h('오차', 8)}")
            print("-" * 91)
            for r in drows:
                print(f"{r['model']:22}|{f(r['flops_g'], 15, 2)}{f(r['meas_flops_g'], 9, 2)}"
                      f"{f(r['flops_err'], 8, 1, True)}  |"
                      f"{f(r['memory_mb'], 16, 1)}{f(r['meas_memory_mb'], 9, 1)}{f(r['memory_err'], 8, 1, True)}")
        else:
            print("\n[NPU] 예측 vs 실측")
            print(f"{'모델' + ' ' * 18}|{h('메모리(MB) 예측', 16)}{h('실측', 9)}{h('오차', 8)}"
                  f"  |{h('FLOP/cycle 상한', 16)}{h('예측', 9)}{h('실측', 9)}{h('오차', 8)}")
            print("-" * 101)
            for r in drows:
                print(f"{r['model']:22}|{f(r['memory_mb'], 16, 1)}{f(r['meas_memory_mb'], 9, 1)}"
                      f"{f(r['memory_err'], 8, 1, True)}  |"
                      f"{f(r['full_fpc'], 16, 0)}{f(r['rf_fpc'], 9, 0)}{f(r['achieved_fpc'], 9, 0)}"
                      f"{f(r['fpc_err'], 8, 1, True)}")
    print("\n오차 = 실측 / 예측 - 1   (빈 칸 = 미측정, 예측 = estimate.py)")
    if "gpu" in devices:
        print("GPU  FLOPs 실측 = ncu 하드웨어 카운터, 메모리 실측 = torch 최대 할당량")
    if "npu" in devices:
        print("NPU  FLOPs 카운터가 없어 cycle 당 연산량 (FLOP/cycle) 으로 비교. FLOPs 는 컴파일된 그래프의 연산량")
        print("       상한 = PE 당 32,000 x 사용 PE 수 (활용률 100% 일 때의 이론값)")
        print("       예측 = FLOPs / 예측 실행 시간   (CV: 컴파일 결과 기준 시간 모델, LLM: roofline)")
        print("       실측 = FLOPs / 실측 실행 시간   (1.0 GHz 기준 cycle 로 환산)")
        print("       실측이 상한보다 한참 낮고 예측 근처면 정상 (cycle 에 데이터 이동 시간 포함)")
    return 0


# --------------------------------------------------------------------------- main

def main() -> int:
    p = argparse.ArgumentParser(
        description="실측 + 대조. Default: MEASURE (needs HW) -- GPU FLOPs+memory (Nsight), "
                    "NPU memory + time (PE cycle); no NPU FLOPs (no HW counter). "
                    "--report (CPU-only): estimate.py의 예측(내 기법)을 받아 실측과 대조하고, "
                    "NPU는 roofline 예측 시간 vs 실측 PE-cycle 시간으로 시간 역검증. "
                    "(예측 로직은 estimate.py에만; 옛 compare_npu.py 시간 역검증만 흡수)")
    p.add_argument("--report", action="store_true",
                   help="예측(그래프)+실측 역검증 리포트. 하드웨어 불필요; results.json을 읽어 대조.")
    p.add_argument("--device", default="both",
                   help="gpu | npu | both | npuN (pick a physical NPU, e.g. npu1). Default both.")
    p.add_argument("--kind", choices=["cv", "llm", "both"], default="both")
    p.add_argument("--models", default=None, help="comma-separated subset")
    p.add_argument("--profiler", choices=["ncu", "torch"], default="ncu",
                   help="GPU tool: ncu (Nsight, real HW FLOPs + DRAM) or torch (allocated mem "
                        "+ theoretical FLOPs). NPU always uses the cycle counter.")
    args = p.parse_args()

    import re
    npu_index, npu_explicit, dev_arg = 0, False, args.device
    m_npu = re.fullmatch(r"npu(\d+)", dev_arg)
    if m_npu:
        npu_index, npu_explicit, dev_arg = int(m_npu.group(1)), True, "npu"
    if dev_arg not in ("gpu", "npu", "both"):
        p.error("--device must be gpu, npu, both, or npuN (e.g. npu1)")

    want = set(args.models.split(",")) if args.models else None
    devices = ["gpu", "npu"] if dev_arg == "both" else [dev_arg]

    if args.report:                       # CPU-only: estimate.py 예측 + 실측 대조
        return run_report(devices)

    kinds = ["cv", "llm"] if args.kind == "both" else [args.kind]
    bench = _load_module("furiosa_bench", BENCH_PATH) if "npu" in devices else None

    # 표 머리 (열 이름 + NPU 안내 줄) 는 실행 1 회에 1 번만: 하위 프로세스(_MEASURE_SUB)는 찍지 않고,
    # 하위 프로세스를 띄우기 전에 부모가 한 번 찍는다. 끝의 "Saved:" 도 부모만.
    sub = os.environ.get("_MEASURE_SUB") == "1"
    sub_env = {**os.environ, "_MEASURE_SUB": "1"}
    printed_headers: set = set()

    def header(dev: str) -> None:
        if sub or dev in printed_headers:
            return
        printed_headers.add(dev)
        if dev == "npu":
            print(f"{'model':22} {'device':>6} {'time(ms)':>10} {'PE cycles':>14} {'memory(MB)':>12}", flush=True)
            print("-" * 68, flush=True)
            print(f"(NPU 실측: time = PE cycle 카운터 실행 시간 (CV: 추론 1회, LLM: prefill {LLM_SEQ} 토큰), "
                  "memory = NPU 메모리 요구량. FLOPs는 HW 카운터가 없어 estimate.py에서 산출)", flush=True)
        else:
            print(f"{'model':22} {'device':>6} {'FLOPs(G)':>10} {'memory(MB)':>12}", flush=True)
            print("-" * 54, flush=True)

    for kind in kinds:
        table = CV_MODELS if kind == "cv" else LLM_MODELS

        # set_fusion is write-once per process (SDK constraint), so CV models
        # with different fusion values cannot share a process. When one NPU
        # invocation spans multiple fusion groups, re-run each group as its own
        # subprocess (each lands in results.json independently) and skip the
        # in-process CV loop.
        # Also when LLMs follow in the same invocation: the furiosa.torch runtime keeps
        # the PE group open until this process exits, so the LLM subprocesses below
        # would get EBUSY on npuNpe0-3. The CV pass then runs in a subprocess too.
        if kind == "cv" and devices == ["npu"]:
            sel = {n: f for n, f in CV_MODELS.items() if not want or n in want}
            groups: dict[int, list] = {}
            for n, f in sel.items():
                groups.setdefault(f, []).append(n)
            llm_follows = "llm" in kinds and any(not want or n in want for n in LLM_MODELS)
            if sel and (len(groups) > 1 or llm_follows):
                import subprocess
                header("npu")
                for f, names in groups.items():
                    subprocess.run([sys.executable, __file__, "--device", args.device,
                                    "--kind", "cv", "--models", ",".join(names)],
                                   check=False, env=sub_env)
                continue

        # A second furiosa-llm engine in the same process reads 0 HBM in use from smi after
        # its load, so each NPU LLM is measured in its own process.
        if kind == "llm" and devices == ["npu"]:
            sel = [n for n in LLM_MODELS if not want or n in want]
            if len(sel) > 1:
                import subprocess
                header("npu")
                for n in sel:
                    subprocess.run([sys.executable, __file__, "--device", args.device,
                                    "--kind", "llm", "--models", n], check=False, env=sub_env)
                continue

        for name, meta in table.items():
            if want and name not in want:
                continue
            for dev in devices:
                key = f"{name}|{dev}{npu_index if (dev == 'npu' and npu_explicit) else ''}"
                if dev == "gpu" and args.profiler == "ncu":
                    key = f"{name}|gpu-ncu"  # ncu(FLOPs) 와 torch(최대 메모리) 가 서로 덮어쓰지 않게
                try:
                    if dev == "npu":  # NPU measurement = MEASURED time + memory only
                        if kind == "cv":
                            m = measure_cv_npu(name, meta, bench, device_index=npu_index)
                        else:
                            if name in NPU_UNSUPPORTED:
                                raise RuntimeError(f"NPU unsupported: {NPU_UNSUPPORTED[name]}")
                            if name in model_set.NPU_SPLIT:
                                m = measure_llm_npu_split(name, device_index=npu_index)
                            else:
                                art = ROOT / "outputs" / "furiosa_artifacts" / "llm" / name
                                m = measure_llm_npu(name, art,
                                                    device_index=npu_index if npu_explicit else None)
                    elif args.profiler == "ncu":  # GPU measurement = Nsight
                        m = measure_ncu_gpu(kind, name, sys.executable)
                    else:
                        m = measure_cv_gpu(name) if kind == "cv" else measure_llm_gpu(meta)
                    entry = {"model": name, "kind": kind, "device": dev, "ok": True,
                             "metric": m, "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                    header(dev)
                    if dev == "npu":
                        # CV: device payload; LLM: runtime load-plan memory. both MEASURED.
                        # time: PE cycle counter (CV: one forward, LLM: prefill) -- same values --report uses.
                        mem = m.get("device_payload_mb") or m.get("memory_mb") or 0
                        t_ms = m.get("prefill_time_ms") or m.get("npu_time_ms")
                        cyc = m.get("prefill_cycles") or m.get("npu_cycles")
                        t_s = f"{t_ms:>10.3f}" if t_ms is not None else f"{'-':>10}"
                        c_s = f"{int(cyc):>14,}" if cyc is not None else f"{'-':>14}"
                        print(f"{name:22} {'NPU':>6} {t_s} {c_s} {mem:>12.1f}", flush=True)
                    else:
                        mem = m.get("peak_mem_mb") or m.get("dram_traffic_mb") or 0
                        print(f"{name:22} {'GPU':>6} {m.get('flops_g', 0):>10.2f} {mem:>12.1f}",
                              flush=True)
                except Exception as exc:  # noqa: BLE001
                    entry = {"model": name, "kind": kind, "device": dev, "ok": False,
                             "error": f"{type(exc).__name__}: {exc}".splitlines()[0][:200],
                             "ts": time.strftime("%Y-%m-%d %H:%M:%S")}
                    print(f"{name:20} [{dev}] FAILED  {entry['error']}", flush=True)
                save_result(key, entry)

    if not sub:
        print(f"\nSaved: {RESULTS_PATH}")
    return 0


if __name__ == "__main__":
    rc = main()
    # The furiosa native runtime crashes in its C++ destructors during normal
    # interpreter shutdown ("terminate called without an active exception",
    # exit 134) after NPU runs. All results are already flushed to disk at this
    # point, so skip the teardown entirely and exit with the real status.
    sys.stdout.flush()
    sys.stderr.flush()
    os._exit(rc)
