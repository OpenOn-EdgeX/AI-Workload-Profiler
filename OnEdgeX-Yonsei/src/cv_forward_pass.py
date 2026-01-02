import torch
import json
import os
from ultralytics import YOLO
from llm_forward_pass import calculate_flops, calculate_memory


def run_cv_profiled_forward_pass(model_name, img_size, dtype_bytes, device):
    """
    CV 모델을 로드하고 forward pass를 실행하여 프로파일링 데이터를 수집합니다.
    
    Args:
        model_name (str): YOLOv8 모델 이름 (예: "yolov8n.pt", "yolov8s.pt")
        img_size (int): 입력 이미지 크기 (예: 640)
        dtype_bytes (int): 데이터 타입 바이트 수 (2 for fp16, 4 for fp32)
        device (str): 디바이스 ('cuda' or 'cpu')
    
    Returns:
        tuple: (records, module_records, model, config, None)
            - records: 텐서 연산 레코드 리스트
            - module_records: 모듈 레코드 리스트
            - model: 로드된 모델
            - config: 모델 설정 정보 (dict)
            - None: tokenizer는 없음
    """
    # Load YOLOv8 model
    model = YOLO(model_name)
    model.model.eval()
    
    # Move model to device and set dtype
    dtype = torch.float16 if dtype_bytes == 2 else torch.float32
    model.model = model.model.to(device).to(dtype)
    
    # Create dummy input
    dummy_input = torch.randn(1, 3, img_size, img_size, dtype=dtype, device=device)
    
    # Config 정보 (CV 모델용)
    config = {
        'model_type': 'yolo',
        'input_size': img_size,
        'channels': 3,
        'num_classes': model.model.nc if hasattr(model.model, 'nc') else 80
    }
    
    # Global records
    records = []
    operation_counter = 0
    module_records = []
    original_functions = {}
    
    # Hook functions (llm_forward_pass.py와 동일한 로직)
    def wrap_function(module, func_name, records, operation_counter_ref, dtype_bytes):
        original_func = getattr(module, func_name)
        original_functions[func_name] = original_func

        def wrapped_func(*args, **kwargs):
            nonlocal operation_counter_ref
            operation_counter_ref[0] += 1
            result = original_func(*args, **kwargs)
            flops = calculate_flops(func_name, *args, **kwargs)
            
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

            if flops > 0 or input_memory > 0:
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

    def module_hook_fn(name, module, module_records, dtype_bytes):
        def hook(module, inp, out):
            if len(list(module.children())) > 0:
                return

            inp_shape = None
            out_shape = None
            if isinstance(inp, tuple) and len(inp) > 0:
                if torch.is_tensor(inp[0]):
                    inp_shape = tuple(inp[0].shape)
            if torch.is_tensor(out):
                out_shape = tuple(out.shape)

            activation_memory = 0
            if inp_shape:
                activation_memory += torch.tensor(inp_shape).prod().item() * dtype_bytes
            if out_shape:
                activation_memory += torch.tensor(out_shape).prod().item() * dtype_bytes

            weight_memory = sum(p.numel() for p in module.parameters()) * dtype_bytes

            flops = 0
            if isinstance(module, torch.nn.Linear):
                if inp_shape and out_shape:
                    batch_size = torch.tensor(inp_shape[:-1]).prod().item()
                    in_features = inp_shape[-1]
                    out_features = out_shape[-1]
                    flops = 2 * batch_size * in_features * out_features
            elif isinstance(module, torch.nn.Conv2d):
                if inp_shape and out_shape:
                    batch_size = torch.tensor(inp_shape[:-3]).prod().item() if len(inp_shape) > 3 else 1
                    out_h, out_w = out_shape[-2], out_shape[-1]
                    kernel_h, kernel_w = module.kernel_size
                    in_channels = module.in_channels
                    out_channels = module.out_channels
                    groups = module.groups
                    flops = batch_size * out_h * out_w * kernel_h * kernel_w * in_channels * out_channels / groups
            elif isinstance(module, torch.nn.LayerNorm):
                if inp_shape:
                    flops = 4 * torch.tensor(inp_shape).prod().item()

            op_type = "Other"
            cname = module.__class__.__name__
            lname = name.lower()
            if "conv" in cname.lower():
                op_type = "Conv2d"
            elif "linear" in cname.lower():
                op_type = "Linear"
            elif "norm" in lname:
                op_type = "LayerNorm"
            elif "pool" in lname:
                op_type = "Pooling"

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

    # Wrap torch functions
    operation_counter_ref = [0]
    ops_to_wrap = ['matmul', 'mm', 'bmm', 'addmm', 'baddbmm', 'softmax', 'log_softmax', 'add', 'mul', 'sub', 'div']
    for op in ops_to_wrap:
        if hasattr(torch, op):
            wrap_function(torch, op, records, operation_counter_ref, dtype_bytes)
        if hasattr(torch.Tensor, op):
            wrap_function(torch.Tensor, op, records, operation_counter_ref, dtype_bytes)

    # Register module hooks
    module_hooks = []
    for name, module in model.model.named_modules():
        module_hooks.append(module.register_forward_hook(module_hook_fn(name, module, module_records, dtype_bytes)))

    # Forward pass
    with torch.no_grad():
        _ = model.model(dummy_input)

    # Cleanup
    for h in module_hooks:
        h.remove()
    for func_name, original_func in original_functions.items():
        if hasattr(torch, func_name):
            setattr(torch, func_name, original_func)
        if hasattr(torch.Tensor, func_name):
            setattr(torch.Tensor, func_name, original_func)

    return records, module_records, model, config, None


def calculate_cv_memory_and_flops(config, df_ops, df_modules, model, img_size, dtype_bytes):
    """
    CV 모델의 메모리와 FLOPs를 계산
    
    Args:
        config: 모델 설정 dict
        df_ops: 텐서 연산 DataFrame
        df_modules: 모듈 레코드 DataFrame
        model: 모델 객체
        img_size (int): 이미지 크기
        dtype_bytes (int): 데이터 타입 바이트 수
    
    Returns:
        dict: 메모리 및 FLOPs 정보
    """
    total_activation_memory = 0
    if len(df_ops) > 0:
        total_activation_memory += df_ops['activation_memory_bytes'].sum()
    
    total_weight_memory = 0
    if len(df_modules) > 0:
        total_weight_memory = df_modules['weight_memory_bytes'].sum()
    
    total_memory = total_activation_memory + total_weight_memory
    
    model_params = sum(p.numel() for p in model.parameters())
    total_flops = df_ops['FLOPs'].sum() if len(df_ops) > 0 else 0
    total_flops += df_modules['FLOPs'].sum() if len(df_modules) > 0 else 0
    
    return {
        'weight_memory': total_weight_memory,
        'activation_memory': total_activation_memory,
        'kv_cache_memory': 0,  # CV 모델은 KV cache 없음
        'total_memory_without_kv': total_memory,
        'total_memory_with_kv': total_memory,
        'total_flops': total_flops,
        'model_params': model_params
    }


def get_cv_profile_filename(model_name, dtype, img_size):
    """CV 프로파일링 데이터 파일명 생성"""
    safe_name = model_name.replace("/", "_").replace("-", "_").replace(".pt", "").replace(".pth", "")
    return f"{safe_name}_{dtype}_img{img_size}.json"


def save_cv_profile_data(model_name, dtype, img_size, config, df_ops, df_modules, 
                        model_params, total_weight_memory, activation_memory, flops, log_dir="log"):
    """CV 모델 프로파일링 데이터 저장"""
    os.makedirs(log_dir, exist_ok=True)
    
    filename = get_cv_profile_filename(model_name, dtype, img_size)
    filepath = os.path.join(log_dir, filename)
    
    module_data = []
    if len(df_modules) > 0:
        for _, row in df_modules.iterrows():
            module_data.append({
                'layer': row['layer'],
                'module_type': row['module_type'],
                'op_type': row['op_type'],
                'flops': float(row['FLOPs']),
                'activation_memory': float(row['activation_memory_bytes']),
                'weight_memory': float(row['weight_memory_bytes'])
            })
    
    ops_data = []
    if len(df_ops) > 0:
        for _, row in df_ops.iterrows():
            ops_data.append({
                'operation': row['operation'],
                'op_type': row['op_type'],
                'flops': float(row['FLOPs']),
                'activation_memory': float(row['activation_memory_bytes'])
            })
    
    profile_data = {
        'model_name': model_name,
        'dtype': dtype,
        'image_size': img_size,
        'config': config,
        'model_params': int(model_params),
        'weight_memory_bytes': int(total_weight_memory),
        'activation_memory_bytes': int(activation_memory),
        'total_flops': int(flops),
        'module_records': module_data,
        'operation_records': ops_data
    }
    
    with open(filepath, 'w', encoding='utf-8') as f:
        json.dump(profile_data, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 CV 프로파일링 데이터 저장됨: {filepath}")
    return filepath


def load_cv_profile_data(model_name, dtype, img_size, log_dir="log"):
    """CV 프로파일링 데이터 로드"""
    filename = get_cv_profile_filename(model_name, dtype, img_size)
    filepath = os.path.join(log_dir, filename)
    
    if not os.path.exists(filepath):
        return None
    
    with open(filepath, 'r', encoding='utf-8') as f:
        return json.load(f)


def calculate_from_cv_profile(profile_data, img_size, dtype_bytes):
    """CV 프로파일링 데이터로부터 계산"""
    if profile_data is None:
        return None
    
    weight_memory = profile_data['weight_memory_bytes']
    activation_memory = profile_data['activation_memory_bytes']
    total_flops = profile_data['total_flops']
    
    # CV 모델은 이미지 크기에 따라 activation memory가 변할 수 있음
    # 간단히 비례한다고 가정 (실제로는 더 복잡할 수 있음)
    if profile_data['image_size'] != img_size:
        scale = (img_size / profile_data['image_size']) ** 2
        activation_memory = int(activation_memory * scale)
        total_flops = int(total_flops * scale)
    
    return {
        'weight_memory': weight_memory,
        'activation_memory': activation_memory,
        'kv_cache_memory': 0,
        'total_memory_without_kv': weight_memory + activation_memory,
        'total_memory_with_kv': weight_memory + activation_memory,
        'total_flops': total_flops,
        'model_params': profile_data['model_params'],
        'config': profile_data['config']
    }

