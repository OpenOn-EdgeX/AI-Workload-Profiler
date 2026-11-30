# AI Model Resource Profiler & Hardware Recommendation

A tool for analyzing AI model resource usage (memory, FLOPs) and recommending optimal hardware configurations.

## Supported Models

### Computer Vision Models
- **ResNet50** (`resnet50`)
- **ResNet101** (`resnet101`)
- **EfficientNet-B7** (`efficientnet_b7`)
- **ViT-B/16** (`vit_b_16`)
- **MobileNetV3-Large** (`mobilenet_v3_large`)
- **MobileNetV2** (`mobilenet_v2`)
- **RegNetY-800MF** (`regnet_y_800mf`)

### Large Language Models (≤3B, RNGD-buildable)

Small models whose architecture the Furiosa SDK supports, so they can be
compiled into an RNGD artifact with `src/furiosa/build_artifact.py`, not just
statically analyzed.

- **Qwen2.5-0.5B-Instruct** (`Qwen/Qwen2.5-0.5B-Instruct`) — qwen2
- **Qwen3-0.6B** (`Qwen/Qwen3-0.6B`) — qwen3
- **Qwen3-1.7B** (`Qwen/Qwen3-1.7B`) — qwen3
- **TinyLlama-1.1B-Chat** (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`) — llama
- **Llama-3.2-1B** (`meta-llama/Llama-3.2-1B`) — llama
- **Llama-3.2-3B** (`meta-llama/Llama-3.2-3B`) — llama
- **EXAONE-4.0-1.2B** (`LGAI-EXAONE/EXAONE-4.0-1.2B`) — exaone4

SDK-supported architecture families: `llama`, `qwen2`, `qwen3`, `qwen3_moe`,
`mistral`, `phi3`, `exaone4`, `gpt_oss`. Note that `gpt2`, `phi`
(Phi-1/Phi-2) and EXAONE 3.x (`exaone`) are **not** supported for building — use
a Phi-3 or EXAONE 4 model instead.
GPT-2 can still be statically analyzed via the ONNX path below.

### Diffusion Models
- **Stable Diffusion 1.x / SDXL / SD3/SD3.5** (HF repo id, e.g. `stabilityai/stable-diffusion-3.5-large`)

### Text-to-Audio (Voice) Models
- **MusicGen Large** (`facebook/musicgen-large`)
- **MusicGen Medium** (`facebook/musicgen-medium`)

## Installation

```bash
pip install torch transformers onnx torchvision pandas diffusers safetensors
```

## Usage

### Basic Command

```bash
python src/onnx/main.py -model_type <cv|llm|diffusion|rnn|lstm|text-to-audio> -model_name <model_name> [options]
```

### Examples

**CV Models:**
```bash
python src/onnx/main.py -model_type cv -model_name resnet50
python src/onnx/main.py -model_type cv -model_name mobilenet_v3_large -img_height 224 -img_width 224
python src/onnx/main.py -model_type cv -model_name resnet101 -img_height 320 -img_width 320
```

**LLM Models:**
```bash
python src/onnx/main.py -model_type llm -model_name Qwen/Qwen2.5-0.5B-Instruct -seq_len 1024
python src/onnx/main.py -model_type llm -model_name Qwen/Qwen3-0.6B -seq_len 1024
python src/onnx/main.py -model_type llm -model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 -seq_len 512
python src/onnx/main.py -model_type llm -model_name meta-llama/Llama-3.2-1B -seq_len 512
```

**Diffusion Models:**
```bash
python src/onnx/main.py -model_type diffusion -model_name stabilityai/stable-diffusion-3.5-large --sd_components \
  -seq_len 77 -latent_height 64 -latent_width 64 -hidden_size 4096 --num_inference_steps 50
```

**Text-to-Audio (Voice) Models:**
```bash
python src/onnx/main.py -model_type text-to-audio -model_name facebook/musicgen-large -seq_len 512
python src/onnx/main.py -model_type text-to-audio -model_name facebook/musicgen-medium -seq_len 512
```

### Building RNGD artifacts (LLM) — Furiosa SDK 2026.4 (FXB)

The commands above only *analyze*. SDK 2026.4 compiles an LLM into an FXB kernel bundle with
`fxb build`; `build_artifact.py --type llm` wraps it (edge env). A finished `model.fxb` is
skipped on re-run; pass `--force` to rebuild.

```bash
conda activate edge
python src/furiosa/build_artifact.py --type llm --model llama-3.2-1b \
  --output outputs/furiosa_artifacts/llm/llama-3.2-1b --max-model-len 2048   # -> model.fxb + source/ + fxb_source.json
python src/furiosa/build_artifact.py --type llm --model llama-3.2-1b --dry-run  # buckets only
```

`--model` is a README name (settings in `src/profiler/model_set.py` `NPU_BUILD`) or an HF id.
The FXB registry only has 4B+ models (Llama-3.1-8B, Qwen3-4B/8B-FP8, EXAONE-4.0-32B-FP8, ...), so
the README models build against the nearest entry; `src/furiosa/fxb_compat.py` makes the config /
`lm_head` fixes that needs and writes them to `source/` (weights are symlinks to the HF cache).
Qwen3 has no bf16 entry and builds from the official FP8 checkpoints (GPU runs bf16).
Qwen2.5-0.5B (no Qwen2 entry, no QKV-bias decoder kernel) and EXAONE-4.0-1.2B (the EXAONE-32B-FP8
kernels do not compile on 2 chips) have no FXB; they run through `src/furiosa/split_llm.py`
(`model_set.NPU_SPLIT`): embedding, causal mask and RoPE on the CPU, each decoder layer and the
lm_head as its own furiosa.torch module on the NPU (bf16, prefill only — no KV cache). Load with `model_set.npu_llm_load(<dir>)` ->
`furiosa_llm.LLM(<dir>/source, fxb=<dir>/model.fxb, devices=[...])`. furiosa-llm does not add a
BOS token to a text prompt (HF tokenizers do), so compare outputs on the same token ids.

### Options

| Option | Description | Default |
|--------|-------------|---------|
| `-model_type` | Model type: `cv`, `llm`, `diffusion`, `rnn`, `lstm`, or `text-to-audio` | Required |
| `-model_name` | Model name | Required |
| `-batch_size` | Batch size | `1` |
| `-img_height` | Image height (CV only) | `224` |
| `-img_width` | Image width (CV only) | `224` |
| `-seq_len` | Sequence length (LLM or diffusion text encoders) | `1024` |
| `-latent_height` | Latent height (diffusion only) | `128` |
| `-latent_width` | Latent width (diffusion only) | `128` |
| `-hidden_size` | Text encoder hidden size (diffusion only) | `2048` |
| `--num_inference_steps` | Denoiser step multiplier (diffusion only) | `1` |
| `--sd_components` | Analyze diffusion components and aggregate | `False` |
| `--export_device` | Device for ONNX export | `cuda` if available |
| `--skip_flops` | Skip FLOPs calculation | `False` |

## How It Works

1. **Model Analysis**: Converts models to ONNX format and analyzes memory usage and FLOPs.
2. **Resource Calculation**: Calculates weight memory, activation memory, and KV cache (for LLMs).
3. **Hardware Recommendation**: Recommends optimal hardware configuration based on virtual resource pool (vCPU, vGPU, vNPU).
   - Considers memory and compute constraints
   - Selects optimal option by combining time (60%) and power (40%) scores

## Output Example

```
Memory:
  weight: 25.10 GB
  kv cache: 1.00 GB
  total: 26.22 GB
FLOPs:
  flops: 15735.79 GFLOPs
HW Recommendation:
  HW Mapping: 4x vNPU-medium
```
