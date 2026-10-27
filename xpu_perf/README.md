# xpu_perf

A `perf record -g`-style sampling profiler for **CPU, GPU and NPU** in one trace.
Every sample is a callchain that runs from your Python line, through the native
frames, down to the device work it caused:

```
main (model.py:80) → forward (model.py:45) → at::native::matmul → cuLaunchKernel → [GPU] cutlass::Kernel2<...>
main (npu_mix.py:87) → _call_impl → Runnable.forward → [NPU] pe0-3 task
```

- **CPU**: `perf` samples (task-clock).
- **GPU** (CUDA): every kernel, memcpy and memset via CUPTI, tied to the launch site.
- **NPU** (FuriosaAI RNGD): every task via the PE hardware counters, tied to the
  submitting Python call.

All three use one period `-c` (ns of time per sample), so their percentages add up
on one scale.

## Quick start

```bash
make                                   # bin/xpuperf, lib/libxpuperf.so, CUDA demos
ln -s $PWD/bin/xpuperf ~/.local/bin/   # optional: use it like perf from anywhere

xpuperf record -- python app.py        # CPU + GPU + NPU, no flags needed
xpuperf report                         # flat profile + callchain tree
xpuperf view                           # interactive HTML viewer on localhost:8123
```

Try it on the bundled demo, which runs resnet18 on the NPU and on the GPU in the same loop:

```bash
xpuperf record -o outputs/mix -- python test/npu_mix.py
xpuperf report -i outputs/mix
```

```
# xpuperf report — 12467 GPU + 101 NPU records, 69 unique launch stacks, 1 process(es)
# GPU 1: busy 35.78 ms / window 527.16 ms (6.8% util)
# NPU 0: busy 162.98 ms / window 573.98 ms (28.4% util)

# Overhead    Time(ms)  Launches  GPU Symbol
    82.00%     162.976       101  [NPU] pe0-3 task
     4.44%       8.818      3333  [GPU] void cudnn::engines_precompiled::nchwToNhwcKernel<...>
     3.03%       6.013       909  [GPU] sm80_xmma_fprop_implicit_gemm_bf16bf16_bf16f32_...
```

The NPU time lands on `npu_mix.py:87` (`out = runnable(...)`), and the GPU time
lands on line 86 (`gmodel(gx)`).

**Requirements:**
- CUDA toolkit with CUPTI (tested with 12.8), g++ with C++17, and ncursesw.
- Optional: `perf` for CPU samples, `addr2line`, and `py-spy`. Each is used when
  present, and only its feature is lost without it.
- For the NPU: furiosa-torch 2026.3.0 or 2026.4.0, or furiosa-llm.
- The CUDA demos build for `ARCH=sm_120` by default; use `make ARCH=sm_89` for an L40S.

## What it measures

| | Timing | Callchain | Finest level |
|---|---|---|---|
| CPU | `perf` task-clock samples | frame-pointer unwind, symbolized to `file:line` | function / line |
| GPU | CUPTI Activity: start and end of every kernel, memcpy and memset | CUPTI launch callback: native stack plus CPython frames, joined to the kernel by correlation ID | kernel; instruction with `XPUPERF_PC` |
| NPU | PE counters: start, end and length of every task | wrapped submit call (`Runnable.forward`, `LLM.generate`, …) matched to the task by time | task (one run of a compiled graph) |

Each device also reports busy time and utilization. For each NPU graph compiled
with furiosa-torch, the report also gives its FLOPs, run count, achieved FLOP/s
and the DRAM the compiler laid it out in:

```
# NPU graph 1 (npu_mix.py:41): 3.632 GFLOP/run x 101 runs = 366.8 GFLOP in 162.98 ms busy -> 2.251 TFLOP/s
#   compiler plan: 5.916 GFLOP/run with tile padding, DRAM 28.85 MB (io 23.67, weight 3.34, stack 1.84, inter-chip 0.00)
```

**Not measured yet:** GPU FLOPs, GPU memory, and NPU graphs from furiosa-llm.

## How each device is sampled

**CPU.** `perf record -e task-clock -c P -k CLOCK_MONOTONIC_RAW`. The tracer stores
a pair of clock readings, so perf samples and CUPTI timestamps share one timeline.
CPU samples taken inside a CUDA sync call are charged to the kernel running at that
moment and tagged `[G-w]`.

**GPU.**
- `lib/libxpuperf.so` is loaded with `LD_PRELOAD`. It records every kernel through
  the CUPTI Activity API.
- It subscribes to driver-level launch, memcpy and memset callbacks to capture the
  launch-site stack: a native backtrace plus the CPython frames.
- The analyzer joins kernel and stack by correlation ID and turns each kernel into
  samples weighted `duration / period`.

**NPU.**
- Each RNGD PE exposes two counters in `/sys/class/rngd_mgmt/rngd!npu<c>pe<p>/metrics`:
  - `CycleCount`: a free-running 2 GHz clock.
  - `TaskCycleCount`: cycles spent running tasks.
- Both are written only when a task finishes. A tracer thread reads them every
  20 µs (`--npu-period`) and rebuilds each task:
  - end = the new `CycleCount`
  - length = Δ`TaskCycleCount`
  - start = end − length
- The host side is joined by wrapping furiosa-torch's submit path from
  `python/npu_site/sitecustomize.py`. No code changes are needed.
- For furiosa-llm, each task is also named after its program
  (e.g. `Tokenwise(TokenwiseBucket { input_size: 128 })`), taken from the runtime's
  EDF profiler CSV.
- **FLOPs and DRAM per graph.** The NPU has no FLOP counter, so `record` turns on
  furiosa-torch's compiler summary, which the compiler writes into each cache
  entry (`~/.cache/furiosa/compiler/<key>/summary/`):
  - The graph's FLOPs are the sum of its operators' `effective_mac_count`, which
    counts 2 per multiply-accumulate. For resnet18 this is 3.632 GFLOP; PyTorch's
    `FlopCounterMode` gives 3.628.
  - The DRAM plan is split into io, weight, stack and inter-chip stack.
  - Each submission is tagged with its graph. Run count × FLOPs ÷ the graph's busy
    time gives the achieved FLOP/s.
  - The summary flag is part of the cache key, so a graph cached without it
    compiles once more on its first recording. `XPUPERF_NPU_SUMMARY=0` turns
    this off.

## Sample and trace modes

`record --mode sample|trace -c P` picks how often the expensive host-side work runs.
Device timing is complete in both modes.

| | `sample` (default) | `trace` |
|---|---|---|
| CPU | perf, one sample per P ns | same |
| GPU kernels | all | all |
| GPU callchains | launch callbacks switched on once per P; kernels in between take the stack of the nearest sampled launch of the same kernel | every launch unwound |
| NPU tasks | all, from PE counters | all |
| NPU ops | op mix from the SDK profiler on 5 tasks per program, projected onto the rest | every op from the SDK profiler (2026.3 only) |

Overhead (RTX PRO 6000 + RNGD, median of 3–5 runs, vs no profiler):

| Workload | sample | trace |
|---|---|---|
| resnet18 on NPU, 1000 runs | +2.0% | +17.1% |
| resnet18 alternating GPU and NPU | +2.2% | +84.3% |
| Qwen2.5-0.5B HF `generate` on GPU (~32k launches per call) | +18.4% | +271.7% |
| Qwen2.5-0.5B on furiosa-llm (NPU) | within ±3% noise | within ±3% noise |

On HF `generate`, sample-mode callchains agree with trace mode on 93% of GPU time.
The +18% that remains is CUPTI's per-kernel activity record. `--gpu-duty ON:PERIOD`
(e.g. `20:200`) records kernels only ON ms of every PERIOD ms. That brings it to
about +8%, but GPU totals then cover only that share and deep callchains get coarse,
so it is off by default.

## Commands

```bash
xpuperf record [-o DIR] [--mode sample|trace] [-c NS] -- <cmd> [args...]
xpuperf report     [-c NS] [--min-pct 0.5] [--idle]   # flat profile + callchain tree
xpuperf tui        [--topdown]                        # perf-report-style terminal browser
xpuperf view       [-p 8123] [-o view.html]           # interactive HTML viewer
xpuperf folded     -o out.folded                      # for flamegraph.pl / speedscope
xpuperf flamegraph -o flame.svg
xpuperf script     [--limit N]                        # one line per sample
xpuperf grid       -c NS                              # CPU, GPU and NPU read at the same instants
xpuperf requests   [--kernels N]                      # per-request GPU time (servers)
xpuperf whatif     [--target SPEC]                    # offline virtual-speedup analysis
xpuperf coz                                           # online causal-profiling results
xpuperf export     [--partition NAME] -o s.json       # OnEdgeX KETI 2-2 `raw_sample` (below)
xpuperf import     s.json -o DIR                      # raw_sample back into a trace for report / view
```

- Every analysis command takes `-i DIR` (default `outputs/xpuperf.data`), `-c NS`,
  `--request ID` and `--by-request`.
- A bare trace name such as `-i qwen3-1.7b` is looked up under `outputs/serving/`.
- Run `xpuperf` with no arguments for the full option list.

Frame tags in `report`, `tui` and `view`:

| Tag | Frame |
|---|---|
| `[.]` | native |
| `[k]` | OS kernel |
| `[py]` | Python |
| `[G-k]` | GPU kernel |
| `[G-io]` | memcpy / memset |
| `[G-w]` | CPU waiting on the GPU |
| `[N-k]` / `[N-io]` | NPU compute / NPU DMA |
| `[idle]` | device idle (`--idle`) |

## Recording options

| Option | Effect |
|---|---|
| `--npu-period US` | PE counter read period (default 20). Two tasks that finish within one period merge into one. |
| `--npu-detail N` | Tasks per NPU program traced by the SDK profiler for the op mix (default 5, `0` = tasks only). |
| `--npu-trace` | Full per-op NPU timeline from the SDK profiler (+18% on resnet18). |
| `--with-py` | Also sample Python stacks with py-spy (non-blocking, 1 kHz). Covers Python code that never calls CUDA. |
| `--call-graph dwarf` | perf DWARF unwinding for binaries built without frame pointers. |
| `XPUPERF_PC=12` | CUPTI warp PC sampling every 2^12 cycles: time inside a kernel down to the SASS line (needs `-lineinfo`). |
| `XPUPERF_PYTHON=0` | Native-only GPU callchains (skip CPython frames). |

## Profiling a server per request

Servers do not exit, so turn on periodic dumps and mark request boundaries:

```bash
LD_PRELOAD=lib/libxpuperf.so XPUPERF_OUT=out XPUPERF_FLUSH_SEC=5 PYTHONPATH=python \
  vllm serve MODEL --enforce-eager --middleware xpuperf_asgi.XpuperfASGI
# FastAPI: app.add_middleware(XpuperfASGI)

xpuperf requests -i out --kernels 3       # GPU time per request + top kernels
xpuperf report   -i out --request <id>    # one request's callchains
```

- The ASGI middleware calls `xpuperf_mark("req:<id>:B")` and `xpuperf_mark("req:<id>:E")`.
  Marks use the CUPTI clock, so they join across processes (vLLM's API server and
  engine core).
- `gpu-window` counts the GPU time overlapping a request.
- `gpu-share` splits each kernel evenly among the requests open at that moment.
- Use `--enforce-eager`: CUDA graphs merge kernels, so their correlation IDs no
  longer match the launches.

`setup.sh` deploys 12 models (LLM, CV, SDXL) on a MIG-split GPU under k3s with this
per-request profiling on by default:

```bash
./setup.sh download
HF_TOKEN=hf_xxx sudo -E ./setup.sh all    # MIG split → k3s → deploy (k8s/models.yaml)
./setup.sh status
./setup.sh profile <deployment> off       # turn profiling off for one pod
```

## Causal profiling

**`whatif` (offline).** Replays the recorded GPU timeline with per-stream FIFO
order and launch times as lower bounds. It answers "if this kernel were p% faster,
how much faster is the program?" with no re-run. It suits workloads whose CPU runs
ahead of the GPU.

**`coz` (online).** A GPU port of COZ for loops that sync with the GPU:
- When the target kernel runs, every other stream gets a spin kernel and every CPU
  thread a delay.
- The progress rate is then measured with `XPUPERF_PROGRESS("iter")` from
  `include/xpuperf.h`.

```bash
XPUPERF_COZ="kernel:attention" xpuperf record -- ./app   # or stream:<id>
xpuperf coz
```

Checked against real speedups:

| Case | Actual speedup | `coz` estimate |
|---|---|---|
| Attention 2× faster, one stream | +45.7% | +43.7% ± 0.7 |
| PyTorch cutlass GEMM | ~+38% (analytic) | +40.4% ± 2.4 |
| Kernel off the critical path | 0% | +0.2% ± 0.7 |

Known gap: two kernels running at once on the same GPU can come out in the wrong
order (see Limitations).

## Environment variables

| Variable | Meaning |
|---|---|
| `XPUPERF_OUT` | Output directory used by the preload library (`record -o` sets it). |
| `XPUPERF_FLUSH_SEC` | Dump every N seconds (long-running servers); `SIGUSR2` dumps at once. |
| `XPUPERF_PYTHON=0` | Skip CPython frames in GPU callchains. |
| `XPUPERF_PC=N` | Warp PC sampling every 2^N cycles (N = 5–31). |
| `XPUPERF_NPU_HOOK=wrap\|profile` | NPU host hook: wrap the submit methods (default) or a CPython profile hook for other frameworks (+5%). |
| `XPUPERF_NPU_EDF=0` | Do not turn on furiosa-llm's EDF CSV for program names. |
| `XPUPERF_NPU_SUMMARY=0` | Do not turn on furiosa-torch's compiler summary (no NPU FLOPs or DRAM plan). |
| `XPUPERF_COZ`, `XPUPERF_COZ_PS`, `XPUPERF_COZ_ROUND_MS` | Online causal profiling target, speedup list and round length. |
| `XPUPERF_CRASH_BT=1` | Print a native backtrace on SIGSEGV or SIGABRT. |
| `XPUPERF_NO_CUPTI=1`, `XPUPERF_NO_ACTIVITY=1` | Diagnostics: run without CUPTI, or without activity records. |

`record` sets the mode-related variables (`XPUPERF_CB_TICK_US`, `XPUPERF_MAX_OVERHEAD`,
`XPUPERF_SITE_CACHE`, `XPUPERF_NPU*`) itself.

## Output files

`record` writes one set of JSONL files per process into the output directory:

| File | Contents |
|---|---|
| `<pid>.records.jsonl` | GPU activity records |
| `<pid>.stacks.jsonl`, `<pid>.corr2stack.txt` | launch stacks and the correlation-ID → stack map |
| `<pid>.meta.json` | clock pairs and settings |
| `<pid>.npu_counters.jsonl` | NPU counter changes |
| `<pid>.npu_calls.jsonl` | NPU submit calls, each tagged with its graph |
| `<pid>.npu_graphs.jsonl` | one line per compiled NPU graph: FLOPs and DRAM plan from the compiler summary |
| `perf.data`, `cpu_samples.jsonl` | perf samples, raw and converted |
| `record.json` | mode and period |

After the run, `npu-import` turns the NPU data into a pseudo-process `npu<pid>.*`
in the same format as the GPU records. Every command reads it like GPU data, with
device id 1000 + chip.

## OnEdgeX sampling response (`export`)

`export` writes one recording as the `raw_sample` list of the OnEdgeX spec's KETI 2-2
response ("연세대 모델 정의 및 메트릭_v6"): one row per `k*P` grid instant per thing running
then -- every on-CPU thread (perf), every GPU activity and every NPU task covering the
instant (`b <= t < e`), told apart by `source`. Field names and units as in the spec:

| Field | Value |
|---|---|
| `t_ns` | grid instant, ns on the CUPTI epoch clock (CPU samples mapped onto it) |
| `source`, `device` | `cpu` / `gpu` / `npu`; `CPU`, `GPU0`, `NPU0` |
| `partition` | NPU PE group (`pe0-3`); for GPU the `--partition` value (a MIG profile), else `""` |
| `pid`, `tid`, `stream` | `tid` on CPU rows, `stream` on GPU rows, else null |
| `kind`, `name` | `kernel` / `memcpy` / `npu_op` / `cpu`; kernel, NPU task or `function [module]` |
| `bytes` | memcpy size, else null |
| `py_stack` | Python launch site of a GPU/NPU row, `;`-joined, leaf first |

`P` is `record.json`'s period unless `-c` is given. NPU data is run through `npu-import`
first if needed. The OnEdgeX gRPC service (`src/profile_service` in OnEdgeX-Yonsei, `Sample`
RPC) calls this on `<sample root>/<workload_id>`.

`import` turns a `raw_sample` JSON (a 2-2 response or `export`'s output) back into a trace
directory, so `report`, `view`, `flamegraph` and `tui` read it: each GPU / NPU row becomes a
`P`-long activity whose launch stack is its `py_stack`, each CPU row a one-frame perf sample.
On a 6.8 s LLM trace the round trip keeps the device-time shares within 1.1 points of the
original (GPU 12.4 -> 12.9 % busy, NPU 26.2 -> 26.3 %). What it cannot give back: launch
counts (the `Launches` column counts samples), native frames below Python (the spec has only
`py_stack`) and CPU callchains (a CPU row names its leaf function only).

## Repository layout

```
src/xpuperf_preload.cpp   tracer (LD_PRELOAD): CUPTI activity + callbacks, PC sampling, NPU counter thread
src/xpuperf_coz.cpp       online causal profiling (delay injection)
src/xpuperf_analyze.cpp   analyzer, one translation unit including the .inc files below
src/xpuperf_cmds.inc      argument parsing, report / folded / script
src/xpuperf_record.inc    record, perf and py-spy integration
src/xpuperf_npu.inc       npu-import
src/xpuperf_grid.inc      common-instant sampling, py-spy alignment
src/xpuperf_export.inc    export: the OnEdgeX 2-2 raw_sample list
src/xpuperf_more.inc      requests / whatif / coz / flamegraph
src/xpuperf_view.inc      HTML viewer and server
src/xpuperf_tui.inc       terminal browser
bin/xpuperf.py            Python version of the analyzer, kept as a byte-for-byte reference
include/xpuperf.h         XPUPERF_MARK / XPUPERF_PROGRESS for applications
python/npu_site/          sitecustomize that hooks the NPU submit path
python/xpuperf_asgi.py    per-request ASGI middleware
k8s/, setup.sh            MIG + k3s serving setup
test/                     demos: vecadd, fa_transformer, npu_mix.py, llm_mix.py, ...
```

## Limitations

- **NPU depth.**
  - The NPU stops at the task level. The hardware gives no PC samples.
  - Op-level detail comes only from the furiosa-torch 2026.3 SDK profiler; 2026.4
    no longer emits op events.
  - A whole compiled graph is one task, so NPU callchains end at the submitting
    call rather than at each layer.
- **NPU matching.**
  - Tasks are matched to submit calls by time.
  - A process that drives several NPUs at once cannot tell them apart.
  - Tasks that finish within ~20 ms of opening the device can be missed.
- **Other CUPTI tools.** nsys and ncu cannot run alongside xpu_perf (CUPTI
  subscriber conflict).
- **Stripped libraries.** Frames inside stripped libraries resolve to the nearest
  exported symbol, the same as with perf.
- **Analysis gaps.**
  - `whatif` ignores NPU records and does not model cross-stream events such as NCCL.
  - `coz` can get the order wrong for two kernels running at once on the same GPU.
