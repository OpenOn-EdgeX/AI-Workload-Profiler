import torch
import pandas as pd
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig
import torch.utils.hooks as hooks
import argparse

# =========================
# Parse command line arguments
# =========================
parser = argparse.ArgumentParser(description='Profile LLM memory and FLOPs usage')
parser.add_argument('--seq_len', '-s', type=int, default=1,
                    help='Input sequence length (default: 1)')
parser.add_argument('--model', '-m', type=str, default="Qwen/Qwen3-0.6B",
                    help='HuggingFace model name (default: Qwen/Qwen3-0.6B)')
parser.add_argument('--dtype', '-d', type=str, default="fp16", choices=["fp16", "fp32"],
                    help='Data type (default: fp16)')
args = parser.parse_args()

# =========================
# User parameters
# =========================
MODEL_NAME = args.model
DTYPE_BYTES = 2 if args.dtype == "fp16" else 4
SEQ_LEN = args.seq_len
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

print(f"Configuration:")
print(f"  Model: {MODEL_NAME}")
print(f"  Sequence Length: {SEQ_LEN}")
print(f"  Data Type: {args.dtype} ({DTYPE_BYTES} bytes)")
print(f"  Device: {DEVICE}")
print()

# =========================
# Load model
# =========================
config = AutoConfig.from_pretrained(MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
model = AutoModelForCausalLM.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float16 if DTYPE_BYTES == 2 else torch.float32,
    device_map={"": 0} if DEVICE == "cuda" else "cpu"
).eval()

tokenizer.add_special_tokens({'pad_token': '[PAD]'})

H = config.hidden_size
L = config.num_hidden_layers
V = config.vocab_size

# =========================
# Global records for all operations
# =========================
records = []
operation_counter = 0

# =========================
# Calculate FLOPs for various operations
# =========================
def calculate_flops(op_name, *args, **kwargs):
    """Calculate FLOPs for different operations"""
    flops = 0

    if op_name in ['matmul', 'mm', 'bmm', 'addmm', 'baddbmm']:
        # Matrix multiplication: 2*M*N*K for (M,K) @ (K,N)
        if len(args) >= 2:
            a, b = args[0], args[1]
            if hasattr(a, 'shape') and hasattr(b, 'shape'):
                # Handle different matmul variants
                if len(a.shape) >= 2 and len(b.shape) >= 2:
                    # Get actual dimensions
                    *batch_a, m, k = a.shape
                    *batch_b, k2, n = b.shape

                    batch_size = 1
                    for dim in batch_a:
                        batch_size *= dim

                    flops = 2 * batch_size * m * k * n

    elif op_name == 'addmm':
        # addmm: beta*input + alpha*(mat1 @ mat2)
        if len(args) >= 3:
            mat1, mat2 = args[1], args[2]
            if hasattr(mat1, 'shape') and hasattr(mat2, 'shape'):
                m, k = mat1.shape[-2:]
                n = mat2.shape[-1]
                flops = 2 * m * k * n

    elif op_name in ['softmax', 'log_softmax']:
        # Softmax: 3 ops per element (exp, sum, div)
        if len(args) >= 1 and hasattr(args[0], 'numel'):
            flops = 3 * args[0].numel()

    elif op_name == 'layer_norm':
        # LayerNorm: mean, var, normalize
        if len(args) >= 1 and hasattr(args[0], 'numel'):
            flops = 4 * args[0].numel()

    elif op_name in ['gelu', 'relu', 'silu', 'gelu_new']:
        # Activation functions: ~1 op per element
        if len(args) >= 1 and hasattr(args[0], 'numel'):
            flops = args[0].numel()

    elif op_name in ['add', 'sub', 'mul', 'div']:
        # Element-wise operations
        if len(args) >= 1 and hasattr(args[0], 'numel'):
            flops = args[0].numel()

    return flops

def calculate_memory(tensor):
    """Calculate memory usage of a tensor in bytes"""
    if tensor is None or not hasattr(tensor, 'numel'):
        return 0
    return tensor.numel() * DTYPE_BYTES

# =========================
# Hook into torch operations
# =========================
original_functions = {}

def wrap_function(module, func_name):
    """Wrap a torch function to record its execution"""
    original_func = getattr(module, func_name)
    original_functions[func_name] = original_func

    def wrapped_func(*args, **kwargs):
        global operation_counter

        # Execute original function
        result = original_func(*args, **kwargs)

        # Calculate metrics
        flops = calculate_flops(func_name, *args, **kwargs)

        # Calculate memory
        input_memory = 0
        output_memory = 0

        for arg in args:
            if torch.is_tensor(arg):
                input_memory += calculate_memory(arg)

        if torch.is_tensor(result):
            output_memory = calculate_memory(result)
        elif isinstance(result, tuple):
            for r in result:
                if torch.is_tensor(r):
                    output_memory += calculate_memory(r)

        # Record operation
        if flops > 0 or input_memory > 0:  # Only record meaningful operations
            operation_counter += 1
            records.append({
                "operation_id": operation_counter,
                "operation": func_name,
                "op_type": "TensorOp",
                "input_shapes": str([arg.shape for arg in args if torch.is_tensor(arg)])[:100],
                "output_shape": str(result.shape if torch.is_tensor(result) else "N/A")[:100],
                "FLOPs": flops,
                "activation_memory_bytes": input_memory + output_memory,
                "weight_memory_bytes": 0
            })

        return result

    setattr(module, func_name, wrapped_func)

# =========================
# Module-level hooks (for nn.Module operations)
# =========================
module_records = []

def module_hook_fn(name, module):
    def hook(module, inp, out):
        # Skip if no children (leaf modules)
        if len(list(module.children())) > 0:
            return

        # Get shapes
        inp_shape = None
        out_shape = None

        if isinstance(inp, tuple) and len(inp) > 0:
            if torch.is_tensor(inp[0]):
                inp_shape = tuple(inp[0].shape)

        if torch.is_tensor(out):
            out_shape = tuple(out.shape)

        # Calculate memory
        activation_memory = 0
        if inp_shape:
            activation_memory += torch.tensor(inp_shape).prod().item() * DTYPE_BYTES
        if out_shape:
            activation_memory += torch.tensor(out_shape).prod().item() * DTYPE_BYTES

        weight_memory = sum(p.numel() for p in module.parameters()) * DTYPE_BYTES

        # Calculate FLOPs for nn.Module
        flops = 0
        if isinstance(module, torch.nn.Linear):
            # Linear: y = xW^T + b
            if inp_shape and out_shape:
                batch_size = torch.tensor(inp_shape[:-1]).prod().item()
                in_features = inp_shape[-1]
                out_features = out_shape[-1]
                flops = 2 * batch_size * in_features * out_features

        elif isinstance(module, torch.nn.Embedding):
            # Embedding: lookup operation (minimal compute)
            flops = 0

        elif isinstance(module, torch.nn.LayerNorm):
            # LayerNorm
            if inp_shape:
                flops = 4 * torch.tensor(inp_shape).prod().item()

        # Classify operation
        op_type = "Other"
        cname = module.__class__.__name__
        lname = name.lower()

        if "linear" in cname.lower():
            op_type = "Linear"
        elif "embed" in lname:
            op_type = "Embedding"
        elif "norm" in lname:
            op_type = "LayerNorm"
        elif "attn" in lname or "attention" in lname:
            op_type = "Attention-Module"
        elif "mlp" in lname or "ffn" in lname:
            op_type = "MLP-Module"

        module_records.append({
            "layer": name,
            "module_type": cname,
            "op_type": op_type,
            "input_shape": inp_shape,
            "output_shape": out_shape,
            "FLOPs": flops,
            "activation_memory_bytes": activation_memory,
            "weight_memory_bytes": weight_memory
        })

    return hook

# =========================
# Wrap torch functions
# =========================
print("Wrapping torch operations...")
ops_to_wrap = [
    'matmul', 'mm', 'bmm', 'addmm', 'baddbmm',
    'softmax', 'log_softmax',
    'add', 'mul', 'sub', 'div',
]

for op in ops_to_wrap:
    if hasattr(torch, op):
        wrap_function(torch, op)
    if hasattr(torch.Tensor, op):
        wrap_function(torch.Tensor, op)

# Wrap functional operations
if hasattr(torch.nn.functional, 'softmax'):
    wrap_function(torch.nn.functional, 'softmax')
if hasattr(torch.nn.functional, 'gelu'):
    wrap_function(torch.nn.functional, 'gelu')
if hasattr(torch.nn.functional, 'silu'):
    wrap_function(torch.nn.functional, 'silu')
if hasattr(torch.nn.functional, 'layer_norm'):
    wrap_function(torch.nn.functional, 'layer_norm')

# =========================
# Register module hooks
# =========================
print("Registering module hooks...")
module_hooks = []
for name, module in model.named_modules():
    module_hooks.append(module.register_forward_hook(module_hook_fn(name, module)))

# =========================
# Forward pass
# =========================
print("Running forward pass...")

# Create dummy input with exact SEQ_LEN tokens
# Use repeated tokens to avoid position embedding issues
dummy_text = " ".join(["test"] * SEQ_LEN)  # Create text with enough tokens
dummy = tokenizer(dummy_text, return_tensors="pt", truncation=True, max_length=SEQ_LEN)

# If still shorter than SEQ_LEN, pad properly
if dummy['input_ids'].shape[1] < SEQ_LEN:
    # Manually pad to exact length
    pad_length = SEQ_LEN - dummy['input_ids'].shape[1]
    dummy['input_ids'] = torch.nn.functional.pad(
        dummy['input_ids'],
        (0, pad_length),
        value=tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    )
    dummy['attention_mask'] = torch.nn.functional.pad(
        dummy['attention_mask'],
        (0, pad_length),
        value=0
    )

# Move to device
dummy = {k: v.to(DEVICE) for k, v in dummy.items()}

print(f"Input shape: {dummy['input_ids'].shape}")

with torch.no_grad():
    model(**dummy)

# =========================
# Cleanup hooks
# =========================
for h in module_hooks:
    h.remove()

# Restore original functions
for func_name, original_func in original_functions.items():
    if hasattr(torch, func_name):
        setattr(torch, func_name, original_func)
    if hasattr(torch.Tensor, func_name):
        setattr(torch.Tensor, func_name, original_func)
    if hasattr(torch.nn.functional, func_name):
        setattr(torch.nn.functional, func_name, original_func)

# =========================
# Create DataFrames
# =========================
print("\n" + "="*80)
print("PROCESSING RESULTS")
print("="*80)

# Tensor operations DataFrame
df_ops = pd.DataFrame(records)
if len(df_ops) > 0:
    df_ops["FLOPs_M"] = df_ops["FLOPs"] / 1e6
    df_ops["activation_memory_KB"] = df_ops["activation_memory_bytes"] / 1024
    df_ops.to_csv("tensor_operations.csv", index=False)

# Module operations DataFrame
df_modules = pd.DataFrame(module_records)
if len(df_modules) > 0:
    df_modules["FLOPs_M"] = df_modules["FLOPs"] / 1e6
    df_modules["activation_memory_KB"] = df_modules["activation_memory_bytes"] / 1024
    df_modules["weight_memory_KB"] = df_modules["weight_memory_bytes"] / 1024
    df_modules.to_csv("module_operations.csv", index=False)

# =========================
# Summary
# =========================
print("\n===== MODEL SUMMARY =====")
print(f"Model: {MODEL_NAME}")
print(f"Layers: {L}, Hidden size: {H}")
print(f"Sequence length: {SEQ_LEN}")
print("="*50)

if len(df_ops) > 0:
    print(f"\n📊 TENSOR OPERATIONS:")
    print(f"  Total tensor operations: {len(df_ops)}")
    print(f"  Total FLOPs: {df_ops['FLOPs'].sum()/1e6:.1f} MFLOPs")
    print(f"  Total activation memory: {df_ops['activation_memory_bytes'].sum()/1024:.1f} KB")

    print(f"\n  Top operations by FLOPs:")
    top_ops = df_ops.groupby('operation')['FLOPs_M'].sum().sort_values(ascending=False).head(10)
    for op, flops in top_ops.items():
        print(f"    {op:20s}: {flops:10.2f} MFLOPs")

if len(df_modules) > 0:
    print(f"\n📦 MODULE OPERATIONS:")
    print(f"  Total modules: {len(df_modules)}")
    print(f"  Total FLOPs: {df_modules['FLOPs'].sum()/1e6:.1f} MFLOPs")
    print(f"  Total weight memory: {df_modules['weight_memory_bytes'].sum()/1024/1024:.1f} MB")

    print(f"\n  By operation type:")
    module_summary = df_modules.groupby('op_type')[['FLOPs_M', 'activation_memory_KB', 'weight_memory_KB']].sum()
    print(module_summary)

# =========================
# Detailed output
# =========================
print("\n" + "="*80)
print("DETAILED TENSOR OPERATIONS (first 50)")
print("="*80)
pd.set_option('display.max_rows', 50)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', None)
pd.set_option('display.max_colwidth', 40)

if len(df_ops) > 0:
    print(df_ops[["operation_id", "operation", "input_shapes", "output_shape", "FLOPs_M", "activation_memory_KB"]].head(50))

print("\n" + "="*80)
print("DETAILED MODULE OPERATIONS (first 50)")
print("="*80)

if len(df_modules) > 0:
    print(df_modules[["layer", "module_type", "op_type", "input_shape", "output_shape", "FLOPs_M", "weight_memory_KB"]].head(50))

print("\n" + "="*80)
print("TOTAL MEMORY REQUIREMENTS")
print("="*80)

# Calculate total memory from both sources
total_activation_memory = 0
total_weight_memory = 0

# From tensor operations (activation memory only)
if len(df_ops) > 0:
    total_activation_memory += df_ops['activation_memory_bytes'].sum()

# From modules (both activation and weight memory)
if len(df_modules) > 0:
    # For modules, we want the maximum activation memory (not sum, as they're reused)
    # But for analysis, we'll show the peak
    module_activation = df_modules['activation_memory_bytes'].max() if len(df_modules) > 0 else 0
    total_weight_memory = df_modules['weight_memory_bytes'].sum()

# Calculate KV cache memory
# Formula: 2 (K and V) × num_layers × seq_len × hidden_size × dtype_bytes
kv_cache_memory = 2 * L * SEQ_LEN * H * DTYPE_BYTES

# Note: Activation memory from tensor ops already includes intermediate computations
# Weight memory is the actual model parameters

total_memory_without_kv = total_activation_memory + total_weight_memory
total_memory_with_kv = total_memory_without_kv + kv_cache_memory

print(f"\n📊 Memory Breakdown:")
print(f"  Activation Memory (from tensor ops): {total_activation_memory/1024/1024:>10.2f} MB")
print(f"  Weight Memory (model parameters):    {total_weight_memory/1024/1024:>10.2f} MB")
print(f"  KV Cache Memory (for generation):    {kv_cache_memory/1024/1024:>10.2f} MB")
print(f"  " + "-"*50)
print(f"  TOTAL (without KV cache):             {total_memory_without_kv/1024/1024:>10.2f} MB")
print(f"  TOTAL (with KV cache):                {total_memory_with_kv/1024/1024:>10.2f} MB")
print(f"                                         {total_memory_with_kv/1024/1024/1024:>10.2f} GB")

print(f"\n📐 KV Cache Formula:")
print(f"  KV_cache = 2 × num_layers × seq_len × hidden_size × dtype_bytes")
print(f"           = 2 × {L} × {SEQ_LEN} × {H} × {DTYPE_BYTES}")
print(f"           = {kv_cache_memory:,} bytes")
print(f"           = {kv_cache_memory/1024/1024:.2f} MB")

print(f"\n📌 Note:")
print(f"  - Activation memory includes all intermediate tensors during forward pass")
print(f"  - Weight memory is the total size of all model parameters")
print(f"  - KV cache is needed during autoregressive generation (grows with sequence)")
print(f"  - Actual GPU memory usage may be higher due to gradients, optimizer states, etc.")
print(f"  - This analysis is for SEQ_LEN={SEQ_LEN}, memory scales linearly with sequence length")

# =========================
# Hardware Recommendation
# =========================
def recommend_hardware(model_params, total_flops, activation_mem, weight_mem, seq_len, kv_cache_mem):
    """
    Recommend optimal hardware for inference based on model characteristics

    Returns:
        recommended_device (str): 'CPU', 'NPU', or 'GPU'
        scores (dict): Score breakdown for each device
        reasoning (list): Human-readable reasons for the recommendation
    """

    # Calculate metrics
    total_memory_access = activation_mem + weight_mem
    arithmetic_intensity = total_flops / total_memory_access if total_memory_access > 0 else 0

    score = {
        'CPU': 0,
        'NPU': 0,
        'GPU': 0
    }

    reasoning = []

    # 1. Model size scoring
    if model_params < 100_000_000:  # < 100M
        score['CPU'] += 3
        reasoning.append(f"Small model ({model_params/1e6:.1f}M params) → CPU friendly")
    elif model_params < 1_000_000_000:  # 100M - 1B
        score['NPU'] += 2
        score['GPU'] += 1
        reasoning.append(f"Medium model ({model_params/1e6:.1f}M params) → NPU/GPU suitable")
    else:  # > 1B
        score['GPU'] += 3
        reasoning.append(f"Large model ({model_params/1e6:.1f}M params) → GPU recommended")

    # 2. Arithmetic Intensity scoring
    if arithmetic_intensity < 10:
        score['CPU'] += 2
        score['NPU'] += 1
        reasoning.append(f"Low compute intensity ({arithmetic_intensity:.1f}) → Memory-bound, CPU/NPU efficient")
    elif arithmetic_intensity > 50:
        score['GPU'] += 3
        reasoning.append(f"High compute intensity ({arithmetic_intensity:.1f}) → Compute-bound, GPU efficient")
    else:
        score['NPU'] += 2
        reasoning.append(f"Medium compute intensity ({arithmetic_intensity:.1f}) → NPU balanced")

    # 3. Sequence length scoring
    if seq_len < 128:
        score['CPU'] += 1
        score['NPU'] += 1
        reasoning.append(f"Short sequence ({seq_len}) → CPU/NPU overhead minimal")
    elif seq_len > 512:
        score['GPU'] += 2
        reasoning.append(f"Long sequence ({seq_len}) → GPU parallelism beneficial")

    # 4. Total FLOPs scoring
    total_flops_m = total_flops / 1e6
    if total_flops_m < 100:  # < 100 MFLOPs
        score['CPU'] += 2
        reasoning.append(f"Low FLOPs ({total_flops_m:.1f}M) → CPU sufficient")
    elif total_flops_m > 1000:  # > 1 GFLOPs
        score['GPU'] += 2
        reasoning.append(f"High FLOPs ({total_flops_m:.1f}M) → GPU acceleration needed")

    # 5. Memory footprint scoring
    total_mem_mb = (weight_mem + activation_mem + kv_cache_mem) / 1024 / 1024
    if total_mem_mb < 500:  # < 500 MB
        score['CPU'] += 1
        score['NPU'] += 1
        reasoning.append(f"Small memory footprint ({total_mem_mb:.1f}MB) → CPU/NPU manageable")
    elif total_mem_mb > 4000:  # > 4 GB
        score['GPU'] += 2
        reasoning.append(f"Large memory footprint ({total_mem_mb:.1f}MB) → GPU memory needed")

    # 6. KV cache consideration (indicates generation model)
    if kv_cache_mem > 100 * 1024 * 1024:  # > 100 MB
        score['GPU'] += 2
        reasoning.append(f"Large KV cache ({kv_cache_mem/1024/1024:.1f}MB) → Generation model, GPU preferred")

    # Get recommendation
    recommended = max(score, key=score.get)

    return recommended, score, reasoning

# Calculate model parameters
model_params = sum(p.numel() for p in model.parameters())
total_flops = df_ops['FLOPs'].sum() if len(df_ops) > 0 else 0
total_flops += df_modules['FLOPs'].sum() if len(df_modules) > 0 else 0

# Get hardware recommendation
recommended_hw, hw_scores, hw_reasoning = recommend_hardware(
    model_params=model_params,
    total_flops=total_flops,
    activation_mem=total_activation_memory,
    weight_mem=total_weight_memory,
    seq_len=SEQ_LEN,
    kv_cache_mem=kv_cache_memory
)

print("\n" + "="*80)
print("HARDWARE RECOMMENDATION")
print("="*80)

print(f"\n🎯 Recommended Hardware: {recommended_hw}")
print(f"\n📊 Device Scores:")
for device, score in sorted(hw_scores.items(), key=lambda x: x[1], reverse=True):
    bar = "█" * score + "░" * (10 - score)
    print(f"  {device:8s}: {bar} ({score}/10)")

print(f"\n💡 Reasoning:")
for i, reason in enumerate(hw_reasoning, 1):
    print(f"  {i}. {reason}")

print(f"\n🔍 Key Metrics:")
print(f"  Model Parameters:        {model_params:>15,} ({model_params/1e6:.1f}M)")
print(f"  Total FLOPs:             {total_flops:>15,.0f} ({total_flops/1e6:.1f}M)")
print(f"  Arithmetic Intensity:    {total_flops/max(total_activation_memory + total_weight_memory, 1):>15.2f} FLOPs/byte")
print(f"  Total Memory (w/ KV):    {total_memory_with_kv/1024/1024:>15.2f} MB")
print(f"  Sequence Length:         {SEQ_LEN:>15,}")

print("\n✅ Analysis complete!")
print(f"   - Tensor operations saved to: tensor_operations.csv")
print(f"   - Module operations saved to: module_operations.csv")
