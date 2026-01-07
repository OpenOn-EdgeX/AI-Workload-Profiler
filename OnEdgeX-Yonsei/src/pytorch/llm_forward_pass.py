import torch
import json
import os
from transformers import AutoTokenizer, AutoModelForCausalLM, AutoConfig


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


def calculate_memory(tensor, dtype_bytes):
    """Calculate memory usage of a tensor in bytes"""
    if tensor is None or not hasattr(tensor, 'numel'):
        return 0
    return tensor.numel() * dtype_bytes


def run_profiled_forward_pass(model_name, seq_len, dtype_bytes, device):
    """
    모델을 로드하고 forward pass를 실행하여 프로파일링 데이터를 수집합니다.
    
    Args:
        model_name (str): HuggingFace 모델 이름
        seq_len (int): 입력 시퀀스 길이
        dtype_bytes (int): 데이터 타입 바이트 수 (2 for fp16, 4 for fp32)
        device (str): 디바이스 ('cuda' or 'cpu')
    
    Returns:
        tuple: (records, module_records, model, config, tokenizer)
            - records: 텐서 연산 레코드 리스트
            - module_records: 모듈 레코드 리스트
            - model: 로드된 모델
            - config: 모델 설정
            - tokenizer: 토크나이저
    """
    # =========================
    # Load model
    # =========================
    config = AutoConfig.from_pretrained(model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    # Set pad_token if it doesn't exist (needed for models like GPT-2)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=torch.float16 if dtype_bytes == 2 else torch.float32,
        device_map={"": 0} if device == "cuda" else "cpu"
    ).eval()

    # =========================
    # Global records for all operations
    # =========================
    records = []
    operation_counter = 0
    module_records = []
    original_functions = {}

    # =========================
    # Hook into torch operations
    # =========================
    def wrap_function(module, func_name, records, operation_counter_ref, dtype_bytes):
        """Wrap a torch function to record its execution"""
        original_func = getattr(module, func_name)
        original_functions[func_name] = original_func

        def wrapped_func(*args, **kwargs):
            nonlocal operation_counter_ref
            operation_counter_ref[0] += 1

            # Execute original function
            result = original_func(*args, **kwargs)

            # Calculate metrics
            flops = calculate_flops(func_name, *args, **kwargs)

            # Calculate memory
            input_memory = 0
            output_memory = 0

            for arg in args:
                if torch.is_tensor(arg):
                    input_memory += calculate_memory(arg, dtype_bytes)

            if torch.is_tensor(result):
                output_memory = calculate_memory(result, dtype_bytes)
            elif isinstance(result, tuple):
                for r in result:
                    if torch.is_tensor(r):
                        output_memory += calculate_memory(r, dtype_bytes)

            # Record operation
            if flops > 0 or input_memory > 0:  # Only record meaningful operations
                records.append({
                    "operation_id": operation_counter_ref[0],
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
    def module_hook_fn(name, module, module_records, dtype_bytes):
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
                activation_memory += torch.tensor(inp_shape).prod().item() * dtype_bytes
            if out_shape:
                activation_memory += torch.tensor(out_shape).prod().item() * dtype_bytes

            weight_memory = sum(p.numel() for p in module.parameters()) * dtype_bytes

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
                # Embedding: lookup operation
                # 각 토큰마다 vocab_size 중 하나를 선택하고 embedding_dim 크기의 벡터를 복사
                # FLOPs = num_tokens * embedding_dim (메모리 읽기 연산)
                if inp_shape and out_shape:
                    num_tokens = torch.tensor(inp_shape).prod().item()
                    embedding_dim = out_shape[-1]
                    flops = num_tokens * embedding_dim

            elif isinstance(module, torch.nn.LayerNorm) or 'norm' in module.__class__.__name__.lower():
                # LayerNorm / RMSNorm
                # 연산: mean, variance, normalize, scale, shift
                # RMSNorm은 mean 없이 RMS만 사용하므로 약간 더 적지만 비슷하게 계산
                if inp_shape:
                    flops = 5 * torch.tensor(inp_shape).prod().item()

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
    operation_counter_ref = [0]  # Use list to allow modification in nested function
    ops_to_wrap = [
        'matmul', 'mm', 'bmm', 'addmm', 'baddbmm',
        'softmax', 'log_softmax',
        'add', 'mul', 'sub', 'div',
    ]

    for op in ops_to_wrap:
        if hasattr(torch, op):
            wrap_function(torch, op, records, operation_counter_ref, dtype_bytes)
        if hasattr(torch.Tensor, op):
            wrap_function(torch.Tensor, op, records, operation_counter_ref, dtype_bytes)

    # Wrap functional operations
    if hasattr(torch.nn.functional, 'softmax'):
        wrap_function(torch.nn.functional, 'softmax', records, operation_counter_ref, dtype_bytes)
    if hasattr(torch.nn.functional, 'gelu'):
        wrap_function(torch.nn.functional, 'gelu', records, operation_counter_ref, dtype_bytes)
    if hasattr(torch.nn.functional, 'silu'):
        wrap_function(torch.nn.functional, 'silu', records, operation_counter_ref, dtype_bytes)
    if hasattr(torch.nn.functional, 'layer_norm'):
        wrap_function(torch.nn.functional, 'layer_norm', records, operation_counter_ref, dtype_bytes)

    # =========================
    # Register module hooks
    # =========================
    module_hooks = []
    for name, module in model.named_modules():
        module_hooks.append(module.register_forward_hook(module_hook_fn(name, module, module_records, dtype_bytes)))

    # =========================
    # Forward pass
    # =========================
    dummy = tokenizer("hi", return_tensors="pt", padding="max_length", max_length=seq_len, truncation=True)
    dummy = {k: v.to(device) for k, v in dummy.items()}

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

    return records, module_records, model, config, tokenizer


def calculate_llm_kv_cache_memory(num_layers, seq_len, hidden_size, dtype_bytes):
    """
    LLM의 KV cache 메모리 계산
    
    Args:
        num_layers (int): Transformer 레이어 수
        seq_len (int): 시퀀스 길이
        hidden_size (int): Hidden dimension 크기
        dtype_bytes (int): 데이터 타입 바이트 수 (2 for fp16, 4 for fp32)
    
    Returns:
        int: KV cache 메모리 (bytes)
    """
    # Formula: 2 (K and V) × num_layers × seq_len × hidden_size × dtype_bytes
    return 2 * num_layers * seq_len * hidden_size * dtype_bytes


def calculate_llm_memory_and_flops(config, df_ops, df_modules, model, seq_len, dtype_bytes):
    """
    LLM의 메모리와 FLOPs를 계산 (실제 실행 데이터 기반)
    
    Args:
        config: 모델 설정 객체
        df_ops: 텐서 연산 DataFrame
        df_modules: 모듈 레코드 DataFrame
        model: 모델 객체
        seq_len (int): 시퀀스 길이
        dtype_bytes (int): 데이터 타입 바이트 수
    
    Returns:
        dict: 메모리 및 FLOPs 정보
    """
    H = config.hidden_size
    L = config.num_hidden_layers
    
    # Activation memory 계산
    total_activation_memory = 0
    if len(df_ops) > 0:
        total_activation_memory += df_ops['activation_memory_bytes'].sum()
    
    # Weight memory 계산
    total_weight_memory = 0
    if len(df_modules) > 0:
        total_weight_memory = df_modules['weight_memory_bytes'].sum()
    
    # KV cache memory 계산
    kv_cache_memory = calculate_llm_kv_cache_memory(L, seq_len, H, dtype_bytes)
    
    # Total memory
    total_memory_without_kv = total_activation_memory + total_weight_memory
    total_memory_with_kv = total_memory_without_kv + kv_cache_memory
    
    # FLOPs 계산
    model_params = sum(p.numel() for p in model.parameters())
    total_flops = df_ops['FLOPs'].sum() if len(df_ops) > 0 else 0
    total_flops += df_modules['FLOPs'].sum() if len(df_modules) > 0 else 0
    
    return {
        'weight_memory': total_weight_memory,
        'activation_memory': total_activation_memory,
        'kv_cache_memory': kv_cache_memory,
        'total_memory_without_kv': total_memory_without_kv,
        'total_memory_with_kv': total_memory_with_kv,
        'total_flops': total_flops,
        'model_params': model_params
    }


def get_llm_profile_filename(model_name, dtype):
    """LLM 프로파일링 데이터 파일명 생성"""
    safe_model_name = model_name.replace("/", "_").replace("-", "_")
    return f"{safe_model_name}_{dtype}_seq1.json"


def save_llm_profile_data(model_name, dtype, config, df_ops, df_modules, model_params, 
                         total_weight_memory, activation_memory_per_token, flops_per_token, log_dir="log"):
    """LLM의 sequence length 1일 때 프로파일링 데이터를 JSON으로 저장"""
    os.makedirs(log_dir, exist_ok=True)
    
    filename = get_llm_profile_filename(model_name, dtype)
    filepath = os.path.join(log_dir, filename)
    
    # Config 정보 저장
    config_dict = {
        'hidden_size': config.hidden_size,
        'num_hidden_layers': config.num_hidden_layers,
        'vocab_size': config.vocab_size,
        'model_type': getattr(config, 'model_type', 'unknown')
    }
    
    # Module records 저장 (per token 기준)
    module_data = []
    if len(df_modules) > 0:
        for _, row in df_modules.iterrows():
            module_data.append({
                'layer': row['layer'],
                'module_type': row['module_type'],
                'op_type': row['op_type'],
                'flops_per_token': float(row['FLOPs']),
                'activation_memory_per_token': float(row['activation_memory_bytes']),
                'weight_memory': float(row['weight_memory_bytes'])
            })
    
    # Operation records 저장 (per token 기준)
    ops_data = []
    if len(df_ops) > 0:
        for _, row in df_ops.iterrows():
            ops_data.append({
                'operation': row['operation'],
                'op_type': row['op_type'],
                'flops_per_token': float(row['FLOPs']),
                'activation_memory_per_token': float(row['activation_memory_bytes'])
            })
    
    profile_data = {
        'model_name': model_name,
        'dtype': dtype,
        'sequence_length': 1,
        'config': config_dict,
        'model_params': int(model_params),
        'weight_memory_bytes': int(total_weight_memory),
        'activation_memory_per_token_bytes': int(activation_memory_per_token),
        'flops_per_token': int(flops_per_token),
        'module_records': module_data,
        'operation_records': ops_data
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(profile_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 LLM 프로파일링 데이터 저장됨: {filepath}")
    return filepath


def load_llm_profile_data(model_name, dtype, log_dir="log"):
    """저장된 LLM 프로파일링 데이터 로드"""
    filename = get_llm_profile_filename(model_name, dtype)
    filepath = os.path.join(log_dir, filename)
    
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        profile_data = json.load(f)
    
    return profile_data


def calculate_from_llm_profile(profile_data, seq_len, dtype_bytes):
    """
    저장된 LLM 프로파일링 데이터로부터 주어진 seq_len에 대한 메모리와 FLOPs 계산
    
    저장된 seq_len=1 데이터를 기반으로 요청한 seq_len에 비례하여 계산합니다.
    - Activation memory: seq_len에 비례 (per_token * seq_len)
    - FLOPs: seq_len에 비례 (per_token * seq_len)
    - KV cache memory: seq_len에 비례
    - Weight memory: seq_len과 무관 (동일)
    """
    if profile_data is None:
        return None
    
    config = profile_data['config']
    H = config['hidden_size']
    L = config['num_hidden_layers']
    
    # Weight memory는 seq_len과 무관
    weight_memory = profile_data['weight_memory_bytes']
    
    # Activation memory는 seq_len에 비례 (seq_len=1 데이터를 seq_len 배로 확장)
    activation_memory_per_token = profile_data['activation_memory_per_token_bytes']
    activation_memory = activation_memory_per_token * seq_len
    
    # FLOPs도 seq_len에 비례 (seq_len=1 데이터를 seq_len 배로 확장)
    flops_per_token = profile_data['flops_per_token']
    total_flops = flops_per_token * seq_len
    
    # KV cache memory 계산 (seq_len에 비례)
    kv_cache_memory = calculate_llm_kv_cache_memory(L, seq_len, H, dtype_bytes)
    
    total_memory_without_kv = activation_memory + weight_memory
    total_memory_with_kv = total_memory_without_kv + kv_cache_memory
    
    return {
        'weight_memory': weight_memory,
        'activation_memory': activation_memory,
        'kv_cache_memory': kv_cache_memory,
        'total_memory_without_kv': total_memory_without_kv,
        'total_memory_with_kv': total_memory_with_kv,
        'total_flops': total_flops,
        'model_params': profile_data['model_params'],
        'config': config
    }


