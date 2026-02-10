# AI Model Resource Profiler & Hardware Recommendation

A tool for analyzing AI model resource usage (memory, FLOPs) and recommending optimal hardware configurations.

## Supported Models

### Computer Vision Models
- **ResNet50** (`resnet50`)
- **ResNet101** (`resnet101`)
- **EfficientNet-B7** (`efficientnet_b7`)
- **ViT-B/16** (`vit_b_16`)
- **MobileNetV3-Large** (`mobilenet_v3_large`)

### Large Language Models
- **GPT-2** (`openai-community/gpt2`)
- **Qwen3-0.6B** (`Qwen/Qwen3-0.6B`)
- **Llama-2-7B** (`meta-llama/Llama-2-7b-hf`)
- **TinyLlama-1.1B-Chat** (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`)
- **Phi-2** (`microsoft/phi-2`)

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
python src/onnx/main.py -model_type llm -model_name gpt2 -seq_len 512
python src/onnx/main.py -model_type llm -model_name Qwen/Qwen3-0.6B -seq_len 1024
python src/onnx/main.py -model_type llm -model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 -seq_len 512
python src/onnx/main.py -model_type llm -model_name microsoft/phi-2 -seq_len 512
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
