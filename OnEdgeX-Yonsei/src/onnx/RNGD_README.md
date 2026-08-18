# RNGD target analysis

Static analysis of ONNX graphs against Furiosa RNGD.

## Why this is not a conversion path

The Furiosa 2026.x SDK has **no ONNX frontend**. Grepping the installed
packages (including compiled `.so` files) finds `onnx` in exactly one place,
`furiosa_llm/cli/collect_env.py`, where it is a package name in a version
report. The real entrypoints are:

| entrypoint | input |
|---|---|
| `furiosa-llm build` | HuggingFace model id or local path |
| `furiosa-tcc` | TC-DSL source -> EDF |
| `furiosa.torch` | `torch.export` `ExportedProgram` |

So ONNX cannot be compiled for RNGD, and `src/furiosa/build_artifact.py`
correctly goes through `torch.export` instead. (Older Furiosa 0.x SDKs for
Warboy did have an ONNX toolchain — `furiosa-quantizer` / `furiosa-optimizer`.
Those docs do not apply to RNGD.)

This module uses the ONNX graph only as a **static description** of the model.
It compiles nothing and executes nothing.

## What it reports

Two things the GPU-oriented analysis in `onnx_analyzer.py` cannot give:

**Operator coverage** — which nodes lower onto the NPU and which fall back to
the host. Support is checked against `rngd_supported_ops.json`, extracted from
the installed SDK via `furiosa.torch._db.aten_config`: 84 ops the compiler
implements natively, expanded to 314 through the SDK's own decomposition rules.
This is the SDK's own answer, not a hand-maintained guess.

**Roofline placement** — whether each node is compute- or bandwidth-bound.
RNGD's ridge point is ~171 FLOP/byte (256 TFLOPS BF16 over 1.5 TB/s HBM), high
enough that most CV models land on the memory-bound side.

## Usage

```bash
# standalone
python rngd_analyzer.py -model_name ../../outputs/gpu_artifacts/cv/resnet50/model_224x224.onnx
python rngd_analyzer.py -model_name model.onnx -model_type llm -seq_len 512 --verbose
python rngd_analyzer.py -model_name model.onnx --json

# through the existing entrypoint
python main.py -model_type cv -model_name model.onnx --target rngd --verbose

# re-extract the op set after an SDK upgrade
python rngd_analyzer.py --refresh-ops
```

`--refresh-ops` must run in an environment where `furiosa-torch` imports.

## Reading the output

`node coverage` counts nodes that must be scheduled somewhere. Constant-folded
ops (`Shape`, `Constant`, `Identity`, …) are reported separately and excluded
from the denominator — counting them as host fallback badly understates
coverage on graphs with a lot of shape plumbing.

`FLOPs coverage` matters more than node coverage for throughput. A graph can
sit at 98% node coverage while the 2% costs nothing, or vice versa — ViT-B/16
shows the interesting case, where 12 zero-FLOP `Mod` nodes drive ~43% of
estimated time purely through host round trips.

The timing figures are a **static roofline estimate, not a measurement**. They
ignore layer-to-layer dependency stalls, so they are optimistic in absolute
terms. Use them to compare models and to find bottleneck ops, not as predicted
device throughput. For real numbers run `src/furiosa/trace.py` on hardware.

## Measuring on real hardware

`src/furiosa/bench.py` compiles a torch model through the current SDK and times
it on device, so static estimates can be calibrated against measurements:

```bash
python src/furiosa/bench.py --model mobilenet_v2 --repeat 50
python src/furiosa/bench.py --model mobilenet_v2 --profile-dir /tmp/prof --json
```

Note that `src/furiosa/trace.py` does **not** run against SDK 2026.3.0. It
targets an older API on three counts: `furiosa.native_torch` (module gone),
`RNGDProfiler` / `RNGDRecordFunction` (renamed to `Profiler` / `RecordFunction`),
and `EdfModule` / `ir.Edf` (EDF deserialization is no longer exposed in Python).
The pre-built EDFs under `outputs/furiosa_artifacts/cv/` are therefore not loadable
with the installed SDK. `bench.py` compiles fresh instead of replaying an EDF.

### Measured vs estimated

MobileNetV2 @ 224x224, bf16, one PE (`furiosa:0`, fusion=1):

| | throughput | latency |
|---|---|---|
| measured (`bench.py`) | ~2650 inf/s | 0.372-0.395 ms |
| estimated (`--pe 1`) | 3140 inf/s | 0.319 ms |

The estimate is about **1.2x optimistic** against the warm-cache steady state,
which is a good result for a static roofline that ignores dependency stalls and
per-call host dispatch.

Measure with a warm compiler cache and discard the first run. A cold first
compile reported 0.493 ms; repeated runs settle at 0.372-0.395 ms mean, with
per-iteration minimums near 0.22 ms and occasional outliers past 1.9 ms. Use
`--warmup 20 --repeat 50` and read the median rather than the mean.

The `--pe` flag matters here. A device selector like `furiosa:0` is a **single
PE**, not the whole 8-PE chip, so the default full-chip estimate (0.040 ms) is
~12x off against a single-PE measurement. Match `--pe` to how many PEs the
measurement actually used before comparing.

## Compiler limits found while benchmarking

### Conv tiling, and what fusion does about it

At the SDK default of one PE, ResNet50 and even ResNet18 fail to compile:

```
TransposedLower[bf16]([]|[Broadcast=1]|[0_1=512:4608, ...])
Caused by: LowLevelTailCrop
```

The offending tensor is the 6 MB `[512, 512, 3, 3]` conv weight, and it fails
independently of image size — an SRAM tiling limit on large 3x3 convs, not an
activation-size problem.

**`set_fusion(8)` fixes exactly this.** Fusing 8 PEs into one logical device
multiplies the SRAM a single operator can use, and the `TransposedLower` error
disappears — which is why the video_runtime stack passes `--furiosa-fusion 8`
("use the whole chip") everywhere and compiles Conv3d cores happily.

### But fusion trips a different bug here

On whole torchvision models, fusion=8 gets past conv tiling and then dies in
the tactic solver:

```
EdgeIndex(32) has empty transition cost table
```

Measured on this SDK build (2026.3.0):

| model | mode | fusion | result |
|---|---|---|---|
| mobilenet_v2 | export | 1 | works, 0.451 ms |
| mobilenet_v2 | export | 8 | `EdgeIndex(8) empty transition cost table` |
| resnet18 | export | 1 | `TransposedLower` (conv tiling) |
| resnet18 | export | 8 | `EdgeIndex(32) empty transition cost table` |
| resnet50 | export | 1 | `TransposedLower` (conv tiling) |
| resnet50 | export | 8 | `EdgeIndex(31) empty transition cost table` |

Note the first two rows: fusion=8 breaks a model that compiles fine at
fusion=1, so this is a compiler defect rather than a resource limit. The two
failures are independent — fusion is genuinely the right answer for conv, but
it is not sufficient for whole-model compilation on this build.

This is why video_runtime compiles **components**, not whole models: per-DiT-block
artifacts, and VAE pieces like `--vae-component post_quant_conv` that "export the
raw Conv3d core with a pre-padded input shape recorded in the JSON metadata". The
same reason the repo here only carries *split* ResNet50 artifacts.

### torch.compile as an alternative front door

`bench.py --mode compile` uses `torch.compile` with
`furiosa.torch.backend.with_config(...)`, the path video_runtime uses. It
partitions the graph instead of requiring one monolithic DFG, but on whole
torchvision models it did not help here:

- `eager_fallback=True` (default) **silently runs op-by-op in eager mode**:
  correct results, 2550 ms per MobileNetV2 inference against 0.45 ms compiled —
  a ~5000x cliff with no error. video_runtime's `rngd_only` mode exists to make
  this fail loudly instead.
- `--no-eager-fallback` fails outright with "failed to compile the graph".

So for whole-model timing, `--mode export --fusion 1` remains the path that
actually produces NPU numbers today.

Two more things `bench.py` has to do that are easy to trip over:

- **Conv-BN fusion is mandatory.** Even in eval mode `torch.export` emits the
  mutable `aten._native_batch_norm_legit`, which the Furiosa decomposition pass
  rejects outright. Folding BN into the preceding Conv removes it.
- **bf16, not fp32.** fp32 convolutions fail to lower with the same
  `TransposedLower` error.
- **Lifted parameters must be passed positionally.** `torch.export` lifts
  weights into graph inputs and the compiled `Runnable` does not bundle them, so
  every parameter and buffer has to be passed ahead of the user inputs in
  graph-signature order.

## Calibration knobs

`RNGD_SPEC["efficiency"]` in `rngd_analyzer.py` scales peak throughput toward
what compiled artifacts sustain (matmul 0.70, conv 0.60, elementwise 0.35).
These are the only estimated values in the spec — everything else is a
datasheet figure or read back from `furiosa-smi`. Once you have measured
numbers from `trace.py`, tune these against them.

`host_fallback_penalty_s` (default 50us) charges each host-executed node a
fixed round-trip cost, modelling the PCIe hop and sync rather than the host
compute itself.

## Verification

FLOPs were checked against published figures:

| model | reported | published (MACs x2) |
|---|---|---|
| MobileNetV3-Large 224 | 0.44 GFLOPs | 0.44 |
| ResNet50 224 | 8.20 GFLOPs | 8.2 |
| ResNet101 224 | 15.63 GFLOPs | 15.6 |
| ViT-B/16 224 | 35.22 GFLOPs | 35.2 |
| EfficientNet-B7 600 | 76.17 GFLOPs | ~76 |

Getting there required fixes to the shared `onnx_analyzer.py` shape
propagation — see the note below.

## Fixes made to onnx_analyzer.py

These were pre-existing bugs that also affected the GPU path:

- `HardSwish` / `HardSigmoid` and other activations were missing from the
  elementwise shape-propagation list, so propagation died after the first Conv
  in MobileNetV3. Reported FLOPs were 0.01 GFLOPs against an actual 0.44.
- `Flatten` passed its input shape through unchanged instead of collapsing to
  `[outer, inner]`, so a following `Gemm` read the channel count as a batch
  dimension. This inflated MobileNetV3 to 3.58 GFLOPs.
- `GlobalAveragePool` / `AveragePool` had no shape or FLOPs handler.

`rngd_analyzer.py` additionally overlays `onnx.shape_inference` results on top
of `build_tensor_shapes`, since the heuristic propagation still mangles ViT's
token dimension (it produced 119.61 GFLOPs against an actual 35.22). Official
inference is exact wherever the graph has static dims; the heuristic then only
fills the dynamic remainder, which is what LLM graphs need.

Note that `main_analyzer_only.py` carries its own copy of the same shape
propagation code and still has the `Flatten` bug at line 869. It is not
imported anywhere, so it was left alone.
