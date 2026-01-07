# AI Model Resource Profiler & Hardware Recommendation

A comprehensive tool for profiling AI model resource usage (memory, FLOPs) and recommending optimal hardware configurations for both Computer Vision (CV) and Large Language Models (LLM).

## Features

- ✅ **Memory Profiling**: Detailed analysis of weight memory, activation buffers, and KV cache (for LLMs)
- ✅ **FLOPs Measurement**: Accurate computation complexity analysis
- ✅ **Hardware Recommendation**: Intelligent mapping to virtual CPU/GPU/NPU resources
- ✅ **Multiple Model Support**: 3 CV models and 3 LLM models out of the box
- ✅ **ONNX Integration**: Automatic conversion and analysis via ONNX format

## Supported Models

### Computer Vision Models (3)
1. **ResNet50** (`resnet50`) - Classic CNN architecture for image classification
2. **ResNet101** (`resnet101`) - Deeper variant of ResNet with improved accuracy
3. **EfficientNet-B7** (`efficientnet_b7`) - Efficient CNN with compound scaling

### Large Language Models (3)
1. **GPT-2** (`gpt2`) - Small transformer-based language model
2. **Qwen3-0.6B** (`Qwen/Qwen3-0.6B`) - Lightweight efficient LLM
3. **Llama-2-7B** (`meta-llama/Llama-2-7b-hf`) - Large-scale LLM with 7B parameters

## Installation

```bash
pip install torch transformers onnx torchvision pandas
```

Optional dependencies for DeepSpeed profiling:
```bash
pip install deepspeed
```

## Usage

### Basic Command Structure

```bash
python src/onnx/main.py -model_type <cv|llm> -model_name <model_name> [options]
```

### CV Model Examples

```bash
# ResNet50 with default image size (224x224)
python src/onnx/main.py -model_type cv -model_name resnet50

# ResNet101 with custom image size
python src/onnx/main.py -model_type cv -model_name resnet101 -img_height 320 -img_width 320

# EfficientNet-B7
python src/onnx/main.py -model_type cv -model_name efficientnet_b7 -img_height 224 -img_width 224
```

### LLM Model Examples

```bash
# GPT-2 with sequence length 512
python src/onnx/main.py -model_type llm -model_name gpt2 -seq_len 512

# Qwen3-0.6B with sequence length 1024
python src/onnx/main.py -model_type llm -model_name Qwen/Qwen3-0.6B -seq_len 1024

# Llama-2-7B with sequence length 1024
python src/onnx/main.py -model_type llm -model_name meta-llama/Llama-2-7b-hf -seq_len 1024
```

### Command Line Options

| Option | Description | Default | Example |
|--------|-------------|---------|---------|
| `-model_type` | Model type: `cv` or `llm` | Required | `-model_type cv` |
| `-model_name` | Model name or path | Required | `-model_name resnet50` |
| `-batch_size` | Batch size | `1` | `-batch_size 4` |
| `-img_height` | Image height (CV only) | `224` | `-img_height 320` |
| `-img_width` | Image width (CV only) | `224` | `-img_width 320` |
| `-seq_len` | Sequence length (LLM only) | `1024` | `-seq_len 512` |
| `--skip_flops` | Skip FLOPs calculation | `False` | `--skip_flops` |

## Hardware Mapping Algorithm

The tool uses an intelligent hardware recommendation system based on a virtual resource pool:

### Resource Pool Structure

1. **vCPU**: Virtual CPU cores with configurable performance per core
2. **vGPU**: Virtual GPU variants (small, medium, large, xlarge, xxlarge) with FP16 TFLOPs
3. **vNPU**: Virtual NPU variants (small, medium, large, xlarge) with BF16 TFLOPs

### Mapping Process

1. **Resource Requirement Calculation**:
   - Memory: `Total Memory = Weight Memory + Activation Memory + KV Cache (LLM only)`
   - Computation: `Total FLOPs` from model profiling
   
2. **Option Generation**:
   - For each resource type (vCPU, vGPU, vNPU), calculate required units
   - Consider both memory and compute constraints
   - Apply `num_cores` constraint (maximum available units per variant)

3. **Selection Criteria**:
   - **Memory Filtering**: Only consider variants that can satisfy memory requirements
   - **Unit Constraint**: Respect `num_cores` limit (e.g., if `num_cores: 1`, only 1 unit can be used)
   - **Compute Power**: Calculate required units based on TFLOPs requirements

4. **Scoring System**:
   - **Time Score (60% weight)**: Normalized inference time (lower is better)
   - **Power Score (40% weight)**: Normalized power consumption (lower is better)
   - **Final Score**: Weighted combination of time and power scores
   - **Selection**: Choose option with highest overall score

5. **Time Calculation**:
   - **Load Time**: Model weight transfer from storage to accelerator
   - **Transfer Time**: Activation buffer transfer (GPU/NPU only)
   - **Inference Time**: Computation time based on FLOPs and compute power
   - **Total Time**: Sum of all time components

### Example Mapping

For a model requiring 26.22 GB memory and 15.74 TFLOPs:

```
vNPU-medium: 8GB memory, 500 TFLOPs, max 1 unit
  → Memory: ceil(26.22 / 8) = 4 units needed
  → Compute: ceil(15.74 / 500) = 1 unit needed
  → Required: max(4, 1) = 4 units
  → Constraint: max_units = 1
  → Result: REJECTED (cannot satisfy memory requirement)

vNPU-xlarge: 10GB memory, 1836 TFLOPs, max 1 unit
  → Memory: ceil(26.22 / 10) = 3 units needed
  → Compute: ceil(15.74 / 1836) = 1 unit needed
  → Required: max(3, 1) = 3 units
  → Constraint: max_units = 1
  → Result: REJECTED

[System selects alternative that satisfies constraints...]
```

## Output Example

```
Memory:
  weight: 25.10 GB
  kv cache: 1.00 GB
  input: 0.02 MB
  output: 125.00 MB
  total: 26.22 GB
FLOPs:
  flops: 15735.79 GFLOPs
HW Recommendation:
  HW Mapping: 4x vNPU-medium
```

## Project Structure

```
EdgeAI/OnEdgeX-Yonsei/
├── src/
│   └── onnx/
│       ├── main.py                    # Main CLI entry point
│       ├── onnx_analyzer.py           # ONNX model analysis (memory, FLOPs)
│       ├── hw_recommend.py            # Hardware recommendation engine
│       └── virtual_resource_pool.json # Resource pool configuration
├── test/
│   ├── profiling/
│   │   └── deepspeed_profling.py      # DeepSpeed-based profiling
│   ├── pytorch_cv_test.py             # CV model testing
│   └── pytorch_llm_test.py            # LLM model testing
└── README.md
```

## Hardware Resource Pool Configuration

The virtual resource pool is defined in `src/onnx/virtual_resource_pool.json`:

- **vCPU**: Configurable cores with GFLOPs per core
- **vGPU**: 5 variants with FP16 TFLOPs, memory, and power specifications
- **vNPU**: 4 variants with BF16 TFLOPs, memory, and power specifications
- **Bandwidth**: Data transfer rates between components

Each variant includes:
- `memory_gb`: Available memory per unit
- `*_tflops`: Compute power (FP16 for GPU, BF16 for NPU)
- `power_w`: Power consumption per unit
- `num_cores`: Maximum number of units that can be used together

## Advanced Usage

### Custom Resource Pool

You can specify a custom resource pool configuration:

```python
from hw_recommend import recommend_hardware

device_type, scores, messages, power_w, energy_j = recommend_hardware(
    model_params=0,
    total_flops=1.5e12,  # 1.5 TFLOPs
    activation_mem=1e9,  # 1 GB
    weight_mem=2e9,      # 2 GB
    seq_len=1024,
    kv_cache_mem=0,
    model_type="llm",
    verbose=True  # Detailed output
)
```

### Memory Profiling Only

Skip FLOPs calculation for faster analysis:

```bash
python src/onnx/main.py -model_type cv -model_name resnet50 --skip_flops
```

## Limitations

- ONNX conversion required for analysis (automatic for supported models)
- Memory calculations are approximations based on tensor shapes
- Hardware recommendations assume ideal parallel processing
- Bandwidth and latency variations not fully modeled

## Contributing

When adding new models:
1. Add model loading logic in `onnx_analyzer.py`
2. Update supported model list in documentation
3. Test with various input sizes/configurations

## License

[Specify your license here]
