#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONNX model memory usage and FLOPs analysis tool
Supports both CV and LLM models
"""

import struct
import onnx
import numpy as np
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional

MB_CONVERSION_FACTOR = 1024 ** 2
GB_CONVERSION_FACTOR = 1024 ** 3
DEFAULT_DTYPE_SIZE = 4

DTYPE_SIZE_MAP: Dict[str, int] = {
    'FLOAT': 4,
    'FLOAT16': 2,
    'BFLOAT16': 2,
    'INT32': 4,
    'INT64': 8,
    'INT8': 1,
    'UINT8': 1,
    'DOUBLE': 8,
}

def get_tensor_size(shape: List[int], dtype: str) -> int:
    """Calculate tensor memory size in bytes"""
    if not shape:
        return 0
    total_elements = 1
    for dim in shape:
        if isinstance(dim, (int, np.integer)) and dim > 0:
            total_elements *= dim
    bytes_per_element = DTYPE_SIZE_MAP.get(dtype, DEFAULT_DTYPE_SIZE)
    return total_elements * bytes_per_element

def broadcast_shapes(shape1: List[int], shape2: List[int]) -> List[int]:
    """Combine two shapes following broadcasting rules"""
    if not shape1:
        return shape2
    if not shape2:
        return shape1
    
    max_len = max(len(shape1), len(shape2))
    s1 = [1] * (max_len - len(shape1)) + list(shape1)
    s2 = [1] * (max_len - len(shape2)) + list(shape2)
    
    result = []
    for d1, d2 in zip(s1, s2):
        if d1 == d2:
            result.append(d1)
        elif d1 == 1:
            result.append(d2)
        elif d2 == 1:
            result.append(d1)
        else:
            result.append(max(d1, d2))
    
    return result

def build_tensor_shapes(model: onnx.ModelProto, batch_size: int = 1, seq_len: int = 1024, 
                        img_height: int = 224, img_width: int = 224, channels: int = 3,
                        latent_height: int = 128, latent_width: int = 128, hidden_size: int = 2048,
                        model_type: str = "llm") -> Dict[str, List[int]]:
    """Build dictionary tracking all tensor shapes in the model"""
    tensor_shapes = {}
    audio_seq_len = 4 if model_type == "text-to-audio" else None
    
    if model_type == "llm":
        # Extract LLM architecture info
        hidden_dim = 0
        num_heads = 0
        for init in model.graph.initializer:
            if 'embed_tokens.weight' in init.name and len(init.dims) == 2:
                hidden_dim = int(init.dims[1])
                num_heads = max(hidden_dim // 128, 8)
                break
            elif len(init.dims) == 2 and init.dims[0] == 1024:
                hidden_dim = int(init.dims[0])
                num_heads = max(hidden_dim // 128, 8)
        
        if num_heads == 0:
            num_heads = 8
            hidden_dim = 1024
    else:
        hidden_dim = 0
        num_heads = 0
    
    # Store initializer (weight) shapes
    for init in model.graph.initializer:
        tensor_shapes[init.name] = list(init.dims)
    
    # Store input shapes
    for input_tensor in model.graph.input:
        if input_tensor.name not in tensor_shapes:
            shape = []
            input_name_lower = input_tensor.name.lower()
            
            for i, dim in enumerate(input_tensor.type.tensor_type.shape.dim):
                if dim.dim_value > 0:
                    shape.append(dim.dim_value)
                elif dim.dim_param:
                    if model_type == "llm":
                        if 'batch' in dim.dim_param.lower():
                            shape.append(batch_size)
                        else:
                            shape.append(seq_len)
                    elif model_type == "text-to-audio":
                        if 'decoder_input_ids' in input_name_lower:
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(audio_seq_len)
                            elif i == 2:
                                shape.append(4)  # num_codebooks (MusicGen)
                            else:
                                shape.append(1)
                        elif 'audio' in input_name_lower or 'audio_outputs' in input_name_lower:
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(audio_seq_len)
                            else:
                                shape.append(1)
                        else:
                            shape.append(batch_size if i == 0 else seq_len)
                    elif model_type == "diffusion":
                        # Diffusion 모델 입력 처리
                        if 'sample' in input_name_lower or 'latent' in input_name_lower:
                            # latent: (B, 4, H, W)
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(4)  # latent channels
                            elif i == 2:
                                shape.append(latent_height)
                            elif i == 3:
                                shape.append(latent_width)
                            else:
                                shape.append(1)
                        elif 'timestep' in input_name_lower:
                            # timestep: (B,)
                            shape.append(batch_size)
                        elif 'encoder_hidden_states' in input_name_lower or 'text_embeddings' in input_name_lower:
                            # encoder_hidden_states: (B, seq_len, hidden_size)
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(seq_len)
                            elif i == 2:
                                shape.append(hidden_size)
                            else:
                                shape.append(1)
                        else:
                            shape.append(batch_size if i == 0 else 1)
                    else:  # CV model
                        if i == 0:
                            shape.append(batch_size)
                        elif i == 1:
                            shape.append(channels)
                        elif i == 2:
                            shape.append(img_height)
                        elif i == 3:
                            shape.append(img_width)
                        else:
                            shape.append(1)
                else:
                    if model_type == "llm":
                        shape.append(batch_size if i == 0 else seq_len)
                    elif model_type == "text-to-audio":
                        if 'decoder_input_ids' in input_name_lower:
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(audio_seq_len)
                            elif i == 2:
                                shape.append(4)
                            else:
                                shape.append(1)
                        elif 'audio' in input_name_lower or 'audio_outputs' in input_name_lower:
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(audio_seq_len)
                            else:
                                shape.append(1)
                        else:
                            shape.append(batch_size if i == 0 else seq_len)
                    elif model_type == "diffusion":
                        # Diffusion 모델 기본 shape 추론
                        if 'sample' in input_name_lower or 'latent' in input_name_lower:
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(4)
                            elif i == 2:
                                shape.append(latent_height)
                            elif i == 3:
                                shape.append(latent_width)
                            else:
                                shape.append(1)
                        elif 'timestep' in input_name_lower:
                            shape.append(batch_size)
                        elif 'encoder_hidden_states' in input_name_lower or 'text_embeddings' in input_name_lower:
                            if i == 0:
                                shape.append(batch_size)
                            elif i == 1:
                                shape.append(seq_len)
                            elif i == 2:
                                shape.append(hidden_size)
                            else:
                                shape.append(1)
                        else:
                            shape.append(batch_size if i == 0 else 1)
                    else:  # CV model
                        if i == 0:
                            shape.append(batch_size)
                        elif i == 1:
                            shape.append(channels)
                        elif i == 2:
                            shape.append(img_height)
                        elif i == 3:
                            shape.append(img_width)
                        else:
                            shape.append(1)
            tensor_shapes[input_tensor.name] = shape
    
    # Iterate multiple times to infer maximum tensor shapes
    max_iterations = 15
    for iteration in range(max_iterations):
        prev_count = len(tensor_shapes)
        
        for node in model.graph.node:
            try:
                input_shapes = [tensor_shapes.get(inp) for inp in node.input if inp]
                
                if node.op_type == 'Gather':
                    data_shape = tensor_shapes.get(node.input[0])
                    if data_shape and len(node.input) > 1:
                        indices_shape = tensor_shapes.get(node.input[1])
                        if indices_shape:
                            output_shape = indices_shape + data_shape[1:]
                        else:
                            output_shape = data_shape[1:] if len(data_shape) > 1 else data_shape
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                
                elif node.op_type == 'MatMul':
                    input0_shape = tensor_shapes.get(node.input[0])
                    input1_shape = tensor_shapes.get(node.input[1])
                    
                    if input0_shape and input1_shape and len(input0_shape) >= 2 and len(input1_shape) >= 2:
                        output_shape = input0_shape[:-1] + [input1_shape[-1]]
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                
                elif node.op_type in ['Add', 'Sub', 'Mul', 'Div', 'And', 'Or', 'Xor']:
                    input0_shape = tensor_shapes.get(node.input[0])
                    input1_shape = tensor_shapes.get(node.input[1]) if len(node.input) > 1 else None
                    
                    if input0_shape and input1_shape:
                        output_shape = broadcast_shapes(input0_shape, input1_shape)
                    elif input0_shape:
                        output_shape = input0_shape
                    else:
                        output_shape = input1_shape
                    
                    if output_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                
                elif node.op_type == 'Cast':
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = input0_shape
                
                elif node.op_type == 'Transpose':
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        perm = None
                        for attr in node.attribute:
                            if attr.name == 'perm':
                                perm = list(attr.ints)
                        
                        if perm and len(perm) == len(input0_shape):
                            output_shape = [input0_shape[i] for i in perm]
                        else:
                            output_shape = input0_shape[::-1] if len(input0_shape) == 2 else input0_shape
                        
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                
                elif node.op_type == 'Reshape':
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape and len(node.input) > 1:
                        shape_tensor_name = node.input[1]
                        new_shape = None
                        for init in model.graph.initializer:
                            if init.name == shape_tensor_name:
                                if init.data_type == onnx.TensorProto.INT64:
                                    shape_data = list(init.int64_data) if init.int64_data else \
                                                [struct.unpack('<q', init.raw_data[i:i+8])[0] 
                                                 for i in range(0, len(init.raw_data), 8)]
                                    
                                    total_elements = 1
                                    for d in input0_shape:
                                        total_elements *= d
                                    
                                    new_shape = []
                                    unknown_idx = -1
                                    known_elements = 1
                                    for i, s in enumerate(shape_data):
                                        if s == -1:
                                            unknown_idx = i
                                            new_shape.append(-1)
                                        elif s == 0:
                                            new_shape.append(input0_shape[i] if i < len(input0_shape) else (batch_size if model_type == "llm" else img_height))
                                            known_elements *= new_shape[-1]
                                        else:
                                            new_shape.append(int(s))
                                            known_elements *= int(s)
                                    
                                    if unknown_idx >= 0 and known_elements > 0:
                                        new_shape[unknown_idx] = total_elements // known_elements
                                break
                        
                        if new_shape:
                            for output_name in node.output:
                                tensor_shapes[output_name] = new_shape
                        else:
                            for output_name in node.output:
                                tensor_shapes[output_name] = input0_shape
                
                elif node.op_type in ['Softmax', 'Sqrt', 'Exp', 'Log', 'Pow', 'Sigmoid', 'Tanh', 
                                     'Relu', 'Gelu', 'Neg', 'Abs', 'Erf', 'Reciprocal', 'Sin', 'Cos']:
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = input0_shape
                
                elif node.op_type == 'ReduceMean':
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = input0_shape
                
                elif node.op_type == 'LayerNormalization':
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = input0_shape

                elif node.op_type == 'InstanceNormalization':
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = input0_shape

                elif node.op_type in ['Unsqueeze', 'Squeeze']:
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = input0_shape
                
                elif node.op_type == 'Concat':
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        axis = 0
                        for attr in node.attribute:
                            if attr.name == 'axis':
                                axis = attr.i
                        
                        output_shape = list(input0_shape)
                        if 0 <= axis < len(output_shape):
                            total_size = output_shape[axis]
                            for inp_name in node.input[1:]:
                                inp_shape = tensor_shapes.get(inp_name)
                                if inp_shape and len(inp_shape) > axis:
                                    total_size += inp_shape[axis]
                            output_shape[axis] = total_size
                        
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                
                elif node.op_type in ['Where', 'Equal', 'Greater', 'Less', 'Not', 'IsNaN', 'LessOrEqual']:
                    input0_shape = tensor_shapes.get(node.input[0])
                    if node.op_type == 'Where' and len(node.input) >= 3:
                        input1_shape = tensor_shapes.get(node.input[1])
                        input2_shape = tensor_shapes.get(node.input[2])
                        
                        if input0_shape and input1_shape and input2_shape:
                            output_shape = broadcast_shapes(input0_shape, 
                                                          broadcast_shapes(input1_shape, input2_shape))
                        elif input1_shape and input2_shape:
                            output_shape = broadcast_shapes(input1_shape, input2_shape)
                        elif input1_shape:
                            output_shape = input1_shape
                        elif input2_shape:
                            output_shape = input2_shape
                        else:
                            output_shape = input0_shape
                    else:
                        output_shape = input0_shape
                    
                    if output_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                
                elif node.op_type in ['Slice', 'Split']:
                    input0_shape = tensor_shapes.get(node.input[0])
                    if input0_shape:
                        for output_name in node.output:
                            tensor_shapes[output_name] = input0_shape
                
                elif node.op_type in ['Expand', 'Flatten']:
                    if len(node.input) > 1:
                        shape_tensor_name = node.input[1]
                        new_shape = tensor_shapes.get(shape_tensor_name)
                        if new_shape:
                            for output_name in node.output:
                                tensor_shapes[output_name] = new_shape
                        else:
                            input0_shape = tensor_shapes.get(node.input[0])
                            if input0_shape:
                                for output_name in node.output:
                                    tensor_shapes[output_name] = input0_shape
                    else:
                        input0_shape = tensor_shapes.get(node.input[0])
                        if input0_shape:
                            for output_name in node.output:
                                tensor_shapes[output_name] = input0_shape
                
                elif node.op_type == 'Constant':
                    for attr in node.attribute:
                        if attr.name == 'value':
                            tensor = attr.t
                            shape = list(tensor.dims)
                            for output_name in node.output:
                                tensor_shapes[output_name] = shape
                
                elif node.op_type == 'Shape':
                    input0_shape = tensor_shapes.get(node.input[0]) if node.input else None
                    if input0_shape:
                        output_shape = [len(input0_shape)]
                    else:
                        output_shape = [1]
                    
                    for output_name in node.output:
                        tensor_shapes[output_name] = output_shape
                
                elif node.op_type == 'Size':
                    for output_name in node.output:
                        tensor_shapes[output_name] = []
                
                elif node.op_type == 'Conv':
                    # Conv 연산의 출력 shape 계산
                    input_shape = tensor_shapes.get(node.input[0])
                    weight_shape = tensor_shapes.get(node.input[1]) if len(node.input) > 1 else None
                    
                    if input_shape and weight_shape and len(input_shape) >= 4 and len(weight_shape) >= 4:
                        import math
                        
                        batch = input_shape[0]
                        C_out = weight_shape[0]
                        kernel_h = weight_shape[2]
                        kernel_w = weight_shape[3]
                        H_in = input_shape[2]
                        W_in = input_shape[3]
                        
                        # Attributes 읽기
                        strides = [1, 1]
                        pads = [0, 0, 0, 0]
                        dilations = [1, 1]
                        
                        for attr in node.attribute:
                            if attr.name == 'strides':
                                strides = list(attr.ints) if attr.ints else [1, 1]
                            elif attr.name == 'pads':
                                pads = list(attr.ints) if attr.ints else [0, 0, 0, 0]
                            elif attr.name == 'dilations':
                                dilations = list(attr.ints) if attr.ints else [1, 1]
                        
                        stride_h = strides[0] if len(strides) > 0 else 1
                        stride_w = strides[1] if len(strides) > 1 else stride_h
                        pad_h = pads[0] + pads[2] if len(pads) >= 4 else (pads[0] * 2 if pads else 0)
                        pad_w = pads[1] + pads[3] if len(pads) >= 4 else (pads[1] * 2 if len(pads) > 1 else pad_h)
                        dilation_h = dilations[0] if len(dilations) > 0 else 1
                        dilation_w = dilations[1] if len(dilations) > 1 else dilation_h
                        
                        # 출력 크기 계산
                        H_out = math.floor((H_in + pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h) + 1
                        W_out = math.floor((W_in + pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w) + 1
                        
                        output_shape = [batch, C_out, H_out, W_out]
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                
                elif node.op_type == 'Resize':
                    # Resize 연산의 출력 shape 추론
                    # Resize has inputs: X, [roi], [scales], [sizes]
                    # Output shape = input_shape * scales OR sizes (if provided)
                    input_shape = tensor_shapes.get(node.input[0])
                    if input_shape and len(input_shape) == 4:
                        output_shape = list(input_shape)

                        # Try to read scales or sizes from initializers
                        scales = None
                        sizes = None

                        # Check for scales (3rd input) or sizes (4th input)
                        if len(node.input) >= 3 and node.input[2]:
                            scales_name = node.input[2]
                            for init in model.graph.initializer:
                                if init.name == scales_name:
                                    if init.data_type == onnx.TensorProto.FLOAT:
                                        scales = list(init.float_data) if init.float_data else \
                                                [struct.unpack('<f', init.raw_data[i:i+4])[0]
                                                 for i in range(0, len(init.raw_data), 4)]
                                    break

                        if len(node.input) >= 4 and node.input[3]:
                            sizes_name = node.input[3]
                            for init in model.graph.initializer:
                                if init.name == sizes_name:
                                    if init.data_type == onnx.TensorProto.INT64:
                                        sizes = list(init.int64_data) if init.int64_data else \
                                               [struct.unpack('<q', init.raw_data[i:i+8])[0]
                                                for i in range(0, len(init.raw_data), 8)]
                                    break

                        # Apply sizes (priority) or scales
                        if sizes and len(sizes) == 4:
                            output_shape = [int(s) for s in sizes]
                        elif scales and len(scales) == 4:
                            output_shape = [int(input_shape[i] * scales[i]) for i in range(4)]

                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
                    elif input_shape:
                        # Fallback: keep input shape
                        for output_name in node.output:
                            tensor_shapes[output_name] = input_shape

                elif node.op_type == 'MaxPool':
                    # MaxPool 연산의 출력 shape 계산
                    input_shape = tensor_shapes.get(node.input[0])

                    if input_shape and len(input_shape) >= 4:
                        import math

                        batch = input_shape[0]
                        C = input_shape[1]
                        H_in = input_shape[2]
                        W_in = input_shape[3]

                        # Attributes 읽기
                        kernel_shape = [1, 1]
                        strides = [1, 1]
                        pads = [0, 0, 0, 0]

                        for attr in node.attribute:
                            if attr.name == 'kernel_shape':
                                kernel_shape = list(attr.ints) if attr.ints else [1, 1]
                            elif attr.name == 'strides':
                                strides = list(attr.ints) if attr.ints else [1, 1]
                            elif attr.name == 'pads':
                                pads = list(attr.ints) if attr.ints else [0, 0, 0, 0]

                        kernel_h = kernel_shape[0] if len(kernel_shape) > 0 else 1
                        kernel_w = kernel_shape[1] if len(kernel_shape) > 1 else kernel_h
                        stride_h = strides[0] if len(strides) > 0 else 1
                        stride_w = strides[1] if len(strides) > 1 else stride_h
                        pad_h = pads[0] + pads[2] if len(pads) >= 4 else (pads[0] * 2 if pads else 0)
                        pad_w = pads[1] + pads[3] if len(pads) >= 4 else (pads[1] * 2 if len(pads) > 1 else pad_h)

                        # 출력 크기 계산
                        H_out = math.floor((H_in + pad_h - kernel_h) / stride_h) + 1
                        W_out = math.floor((W_in + pad_w - kernel_w) / stride_w) + 1

                        output_shape = [batch, C, H_out, W_out]
                        for output_name in node.output:
                            tensor_shapes[output_name] = output_shape
            
            except Exception as e:
                pass
        
        if len(tensor_shapes) == prev_count:
            break
    
    # Text-to-audio: adjust decoder-side sequence lengths
    if model_type == "text-to-audio":
        for name, shape in list(tensor_shapes.items()):
            if not shape or len(shape) < 2:
                continue
            name_lower = name.lower()
            if "decoder" in name_lower and "encoder" not in name_lower:
                new_shape = list(shape)
                if len(new_shape) >= 1 and new_shape[0] != batch_size:
                    new_shape[0] = batch_size
                if len(new_shape) >= 2 and "encoder_attn" not in name_lower:
                    if new_shape[1] != audio_seq_len and new_shape[1] != 1:
                        new_shape[1] = audio_seq_len
                tensor_shapes[name] = new_shape

    # Architecture-aware fallback for attention MatMul nodes with failed shape inference
    if model_type == "llm" and hidden_dim > 0 and num_heads > 0:
        head_dim = hidden_dim // num_heads if num_heads > 0 else 128
        for node in model.graph.node:
            # Find self_attn MatMul nodes
            if 'self_attn' in (node.name or '') and node.op_type == 'MatMul':
                if len(node.input) >= 2:
                    inp0_name = node.input[0]
                    inp1_name = node.input[1]
                    
                    # Apply fallback if input shape is missing or 1D
                    inp0_shape = tensor_shapes.get(inp0_name)
                    inp1_shape = tensor_shapes.get(inp1_name)
                    
                    if not inp0_shape or len(inp0_shape) < 2:
                        tensor_shapes[inp0_name] = [batch_size, seq_len, hidden_dim]
                    
                    if not inp1_shape or len(inp1_shape) < 2:
                        if 'Mul_9' in inp1_name or 'Transpose' in inp1_name:
                            tensor_shapes[inp1_name] = [batch_size, num_heads, head_dim, seq_len]
                        else:
                            tensor_shapes[inp1_name] = [batch_size, seq_len, hidden_dim]
                    
                    if node.output:
                        out_name = node.output[0]
                        if out_name not in tensor_shapes:
                            tensor_shapes[out_name] = [batch_size, num_heads, seq_len, seq_len]
    
    return tensor_shapes

def calculate_node_flops(node: onnx.NodeProto, tensor_shapes: Dict[str, List[int]],
                         batch_size: int = 1, seq_len: int = 512,
                         initializer_names: Optional[Set[str]] = None,
                         matmul_weight_only: bool = False) -> Tuple[int, bool]:
    """Calculate FLOPs for an ONNX node

    Returns:
        Tuple[int, bool]: (flops, is_supported)
    """
    op_type = node.op_type
    flops = 0
    is_supported = True

    def get_elements(shape: List[int]) -> int:
        """Calculate total number of elements from shape"""
        if not shape:
            return 0
        elements = 1
        for dim in shape:
            elements *= dim
        return elements

    try:
        if op_type == 'MatMul' and len(node.input) >= 2:
            input0_shape = tensor_shapes.get(node.input[0])
            input1_shape = tensor_shapes.get(node.input[1])

            if input0_shape and input1_shape and len(input0_shape) >= 2 and len(input1_shape) >= 2:
                if matmul_weight_only and initializer_names is not None:
                    if node.input[0] not in initializer_names and node.input[1] not in initializer_names:
                        return 0, True
                batch_dims = 1
                for dim in input0_shape[:-2]:
                    batch_dims *= dim

                M = input0_shape[-2]
                K = input0_shape[-1]
                N = input1_shape[-1]
                flops = 2 * batch_dims * M * K * N

        elif op_type == 'Gemm' and len(node.input) >= 2:
            input0_shape = tensor_shapes.get(node.input[0])
            input1_shape = tensor_shapes.get(node.input[1])

            if input0_shape and input1_shape:
                M = input0_shape[-2] if len(input0_shape) >= 2 else 1
                K = input0_shape[-1]
                N = input1_shape[-1] if len(input1_shape) >= 2 else input1_shape[0]

                batch_dims = 1
                for dim in input0_shape[:-2]:
                    batch_dims *= dim

                flops = 2 * batch_dims * M * K * N

        elif op_type == 'Conv' and len(node.input) >= 2:
            input_shape = tensor_shapes.get(node.input[0])
            weight_shape = tensor_shapes.get(node.input[1])
            # 출력 shape을 직접 가져오기 (stride/padding이 반영된 정확한 크기)
            output_shape = tensor_shapes.get(node.output[0]) if node.output else None

            if input_shape and weight_shape and len(input_shape) >= 3 and len(weight_shape) >= 4:
                batch = input_shape[0]
                C_in = weight_shape[1]  # groups > 1인 경우 C_in/groups
                C_out = weight_shape[0]
                kernel_h = weight_shape[2]
                kernel_w = weight_shape[3] if len(weight_shape) > 3 else 1

                # 출력 크기는 shape inference 결과에서 가져오기 (권장)
                if output_shape and len(output_shape) >= 4:
                    H_out = output_shape[2]
                    W_out = output_shape[3]
                else:
                    # Fallback: stride/padding을 읽어서 계산
                    H_in = input_shape[2]
                    W_in = input_shape[3] if len(input_shape) > 3 else 1

                    # Attributes에서 stride, padding, dilation 읽기
                    strides = [1, 1]
                    pads = [0, 0, 0, 0]  # [pad_top, pad_left, pad_bottom, pad_right]
                    dilations = [1, 1]

                    for attr in node.attribute:
                        if attr.name == 'strides':
                            strides = list(attr.ints) if attr.ints else [1, 1]
                        elif attr.name == 'pads':
                            pads = list(attr.ints) if attr.ints else [0, 0, 0, 0]
                        elif attr.name == 'dilations':
                            dilations = list(attr.ints) if attr.ints else [1, 1]

                    stride_h = strides[0] if len(strides) > 0 else 1
                    stride_w = strides[1] if len(strides) > 1 else stride_h
                    pad_h = pads[0] + pads[2] if len(pads) >= 4 else (pads[0] * 2 if pads else 0)
                    pad_w = pads[1] + pads[3] if len(pads) >= 4 else (pads[1] * 2 if len(pads) > 1 else pad_h)
                    dilation_h = dilations[0] if len(dilations) > 0 else 1
                    dilation_w = dilations[1] if len(dilations) > 1 else dilation_h

                    # 출력 크기 계산
                    import math
                    H_out = math.floor((H_in + pad_h - dilation_h * (kernel_h - 1) - 1) / stride_h) + 1
                    W_out = math.floor((W_in + pad_w - dilation_w * (kernel_w - 1) - 1) / stride_w) + 1

                # FLOPs = 2 × batch × C_out × H_out × W_out × (C_in × kernel_h × kernel_w)
                flops = 2 * batch * C_out * C_in * kernel_h * kernel_w * H_out * W_out

        
        elif op_type == 'MaxPool':
            # MaxPool: 각 출력 픽셀마다 kernel_size 개의 비교 연산
            output_shape = tensor_shapes.get(node.output[0]) if node.output else None
            
            if output_shape and len(output_shape) >= 4:
                # Attributes 읽기
                kernel_shape = [1, 1]
                
                for attr in node.attribute:
                    if attr.name == 'kernel_shape':
                        kernel_shape = list(attr.ints) if attr.ints else [1, 1]
                
                kernel_h = kernel_shape[0] if len(kernel_shape) > 0 else 1
                kernel_w = kernel_shape[1] if len(kernel_shape) > 1 else kernel_h
                
                # FLOPs = batch × channels × H_out × W_out × (kernel_h × kernel_w - 1)
                # 각 출력 픽셀마다 (kernel_size - 1)번의 비교 연산 필요
                batch = output_shape[0]
                channels = output_shape[1]
                H_out = output_shape[2]
                W_out = output_shape[3]
                
                comparisons_per_pixel = kernel_h * kernel_w - 1
                flops = batch * channels * H_out * W_out * comparisons_per_pixel

        elif op_type in ['Add', 'Sub', 'Mul', 'Div', 'And', 'Or', 'Xor', 'Equal',
                         'Greater', 'Less', 'GreaterOrEqual', 'LessOrEqual']:
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = get_elements(input_shape)

        elif op_type in ['Relu', 'Tanh', 'Sigmoid', 'Gelu', 'Exp', 'Log', 'Sqrt',
                         'Abs', 'Neg', 'Reciprocal', 'Sin', 'Cos', 'Tan',
                         'Erf', 'Ceil', 'Floor', 'Round', 'Sign', 'Not',
                         'Selu', 'Elu', 'LeakyRelu', 'PRelu', 'Softplus']:
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = get_elements(input_shape)

        elif op_type == 'Pow':
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = 2 * get_elements(input_shape)

        elif op_type == 'Softmax':
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = 3 * get_elements(input_shape)

        elif op_type == 'LayerNormalization':
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = 5 * get_elements(input_shape)

        elif op_type == 'InstanceNormalization':
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                # InstanceNorm: mean, variance, subtract, divide, scale, shift
                # For each instance (N) and channel (C), compute mean/var over H×W
                # FLOPs ≈ 5 * total_elements (similar to LayerNorm)
                flops = 5 * get_elements(input_shape)

        elif op_type in ['ReduceMean', 'ReduceSum', 'ReduceMax', 'ReduceMin']:
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = get_elements(input_shape)

        elif op_type == 'Gather':
            data_shape = tensor_shapes.get(node.input[0]) if node.input else None
            indices_shape = tensor_shapes.get(node.input[1]) if len(node.input) > 1 else None
            if data_shape and indices_shape:
                num_indices = get_elements(indices_shape)
                elements_per_index = data_shape[-1] if data_shape else 1
                flops = num_indices * elements_per_index

        elif op_type == 'Transpose':
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = int(get_elements(input_shape) * 0.1)

        elif op_type in ['Reshape', 'Flatten', 'Squeeze', 'Unsqueeze', 'Identity']:
            flops = 0

        elif op_type in ['Concat', 'Split', 'Slice']:
            output_shape = tensor_shapes.get(node.output[0]) if node.output else None
            if output_shape:
                flops = int(get_elements(output_shape) * 0.1)

        elif op_type in ['Expand', 'Tile']:
            output_shape = tensor_shapes.get(node.output[0]) if node.output else None
            if output_shape:
                flops = int(get_elements(output_shape) * 0.1)

        elif op_type == 'Where':
            output_shape = tensor_shapes.get(node.output[0]) if node.output else None
            if output_shape:
                flops = 2 * get_elements(output_shape)

        elif op_type == 'Cast':
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = int(get_elements(input_shape) * 0.1)

        elif op_type in ['Shape', 'Size', 'Constant', 'ConstantOfShape', 'Range']:
            flops = 0

        elif op_type in ['IsNaN', 'IsInf']:
            input_shape = tensor_shapes.get(node.input[0]) if node.input else None
            if input_shape:
                flops = get_elements(input_shape)

        elif op_type == 'Resize':
            # Resize (upsample/downsample): interpolation FLOPs
            output_shape = tensor_shapes.get(node.output[0]) if node.output else None
            if output_shape:
                # For bilinear/nearest interpolation: approximately 1 FLOP per output element
                flops = get_elements(output_shape)

        else:
            # Unsupported operation
            is_supported = False

    except Exception as e:
        pass

    return flops, is_supported

def calculate_total_flops(model: onnx.ModelProto, batch_size: int = 1, seq_len: int = 1024,
                          img_height: int = 224, img_width: int = 224, channels: int = 3,
                          latent_height: int = 128, latent_width: int = 128, hidden_size: int = 2048,
                          model_type: str = "llm",
                          matmul_weight_only: bool = False) -> Tuple[int, Dict]:
    """Calculate total FLOPs for an ONNX model"""
    tensor_shapes = build_tensor_shapes(model, batch_size, seq_len, img_height, img_width, channels,
                                        latent_height, latent_width, hidden_size, model_type)

    total_flops = 0
    flops_by_op = {}
    unsupported_ops = []  # Track unsupported operations

    initializer_names = {init.name for init in model.graph.initializer}

    for node in model.graph.node:
        node_flops, is_supported = calculate_node_flops(
            node,
            tensor_shapes,
            batch_size,
            seq_len,
            initializer_names=initializer_names,
            matmul_weight_only=matmul_weight_only
        )
        total_flops += node_flops

        op_type = node.op_type
        if op_type not in flops_by_op:
            flops_by_op[op_type] = {'count': 0, 'flops': 0}
        flops_by_op[op_type]['count'] += 1
        flops_by_op[op_type]['flops'] += node_flops

        # Track unsupported operations
        if not is_supported:
            node_name = node.name if node.name else f"<unnamed_{op_type}>"
            unsupported_ops.append({
                'op_type': op_type,
                'node_name': node_name
            })
            print(f"⚠️  Unsupported operation: {op_type} (node: {node_name})")

    # Print summary of unsupported operations
    if unsupported_ops:
        print("\n" + "="*70)
        print("📊 Unsupported Operations Summary")
        print("="*70)

        # Count by operation type
        op_type_counts = {}
        for op_info in unsupported_ops:
            op_type = op_info['op_type']
            op_type_counts[op_type] = op_type_counts.get(op_type, 0) + 1

        print(f"Total unsupported operation nodes: {len(unsupported_ops)}")
        print(f"\nBreakdown by operation type:")
        for op_type, count in sorted(op_type_counts.items(), key=lambda x: x[1], reverse=True):
            print(f"  - {op_type}: {count} node(s)")
        print("="*70 + "\n")

    return total_flops, flops_by_op


def get_tensor_shape_from_value_info_cv(
    model: onnx.ModelProto, 
    tensor_name: str,
    batch_size: int = 1,
    img_height: int = 224,
    img_width: int = 224,
    channels: int = 3,
    input_shape_ref: Optional[List[int]] = None
) -> Optional[List[int]]:
    """Extract tensor shape from value_info for CV models"""
    all_value_infos = list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)
    
    for value_info in all_value_infos:
        if value_info.name == tensor_name:
            shape = []
            has_dynamic = False
            
            for i, dim in enumerate(value_info.type.tensor_type.shape.dim):
                if dim.dim_value > 0:
                    shape.append(dim.dim_value)
                elif dim.dim_param or dim.dim_value == 0:
                    has_dynamic = True
                    if i == 0:
                        shape.append(batch_size)
                    elif i == 1:
                        shape.append(channels)
                    elif i == 2:
                        shape.append(img_height)
                    elif i == 3:
                        shape.append(img_width)
                    else:
                        shape.append(1)
            
            # Scale using input shape reference
            if input_shape_ref and len(shape) >= 4 and len(input_shape_ref) >= 4:
                is_input = tensor_name in [inp.name for inp in model.graph.input]
                if not is_input and not has_dynamic:
                    ref_h, ref_w = input_shape_ref[2], input_shape_ref[3]
                    if len(shape) >= 4 and shape[2] > 0 and shape[3] > 0:
                        h_ratio = img_height / ref_h if ref_h > 0 else 1.0
                        w_ratio = img_width / ref_w if ref_w > 0 else 1.0
                        shape[2] = max(1, int(shape[2] * h_ratio))
                        shape[3] = max(1, int(shape[3] * w_ratio))
            
            return shape
    return None

def get_tensor_dtype_from_value_info(model: onnx.ModelProto, tensor_name: str) -> Optional[str]:
    """Extract tensor data type from value_info"""
    all_value_infos = list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output)
    
    for value_info in all_value_infos:
        if value_info.name == tensor_name:
            return onnx.TensorProto.DataType.Name(value_info.type.tensor_type.elem_type)
    return None

def calculate_output_shape_from_op(
    op_type: str,
    input_shape: List[int],
    node: Optional[onnx.NodeProto] = None,
    model: Optional[onnx.ModelProto] = None
) -> Optional[List[int]]:
    if len(input_shape) < 4:
        return None
    
    batch, channels, h, w = input_shape[0], input_shape[1], input_shape[2], input_shape[3]
    
    if op_type == "Conv":
        stride_h, stride_w = 1, 1
        pad_h, pad_w = 0, 0
        kernel_h, kernel_w = 1, 1
        out_channels = channels
        
        if node:
            for attr in node.attribute:
                if attr.name == "strides":
                    if len(attr.ints) >= 2:
                        stride_h, stride_w = attr.ints[0], attr.ints[1]
                elif attr.name == "pads":
                    if len(attr.ints) >= 4:
                        pad_h, pad_w = attr.ints[0], attr.ints[2]
                elif attr.name == "kernel_shape":
                    if len(attr.ints) >= 2:
                        kernel_h, kernel_w = attr.ints[0], attr.ints[1]
            
            if model and len(node.input) >= 2:
                weight_name = node.input[1]
                for init in model.graph.initializer:
                    if init.name == weight_name:
                        if len(init.dims) > 0:
                            out_channels = init.dims[0]
                        break
        
        out_h = (h + 2 * pad_h - kernel_h) // stride_h + 1
        out_w = (w + 2 * pad_w - kernel_w) // stride_w + 1
        return [batch, out_channels, out_h, out_w]
    
    elif op_type in ["MaxPool", "AveragePool", "GlobalAveragePool"]:
        stride_h, stride_w = 1, 1
        pad_h, pad_w = 0, 0
        kernel_h, kernel_w = 2, 2
        
        if node:
            for attr in node.attribute:
                if attr.name == "strides":
                    if len(attr.ints) >= 2:
                        stride_h, stride_w = attr.ints[0], attr.ints[1]
                elif attr.name == "pads":
                    if len(attr.ints) >= 4:
                        pad_h, pad_w = attr.ints[0], attr.ints[2]
                elif attr.name == "kernel_shape":
                    if len(attr.ints) >= 2:
                        kernel_h, kernel_w = attr.ints[0], attr.ints[1]
        
        if op_type == "GlobalAveragePool":
            return [batch, channels, 1, 1]
        
        out_h = (h + 2 * pad_h - kernel_h) // stride_h + 1
        out_w = (w + 2 * pad_w - kernel_w) // stride_w + 1
        return [batch, channels, out_h, out_w]
    
    elif op_type in ["Relu", "Add", "Mul"]:
        return input_shape.copy()
    
    elif op_type == "Concat":
        return input_shape.copy()
    
    return None

def calculate_activation_buffer_size_cv(
    model: onnx.ModelProto,
    batch_size: int = 1,
    img_height: int = 224,
    img_width: int = 224,
    channels: int = 3,
    bytes_per_elem: int = 4
) -> Dict:
    initializer_names = {init.name for init in model.graph.initializer}
    graph_input_names = {inp.name for inp in model.graph.input}
    graph_output_names = {out.name for out in model.graph.output}
    
    input_shape_ref = None
    for inp in model.graph.input:
        if inp.name not in initializer_names:
            for dim in inp.type.tensor_type.shape.dim:
                if dim.dim_value > 0:
                    if input_shape_ref is None:
                        input_shape_ref = []
                    input_shape_ref.append(dim.dim_value)
            if input_shape_ref and len(input_shape_ref) >= 4:
                break
    
    if input_shape_ref is None or len(input_shape_ref) < 4:
        input_shape_ref = [batch_size, channels, 224, 224]
    
    tensor_consumers: Dict[str, List[int]] = defaultdict(list)
    tensor_sizes: Dict[str, int] = {}
    tensor_dtypes: Dict[str, str] = {}
    tensor_shapes: Dict[str, List[int]] = {}
    
    for inp in model.graph.input:
        if inp.name not in initializer_names:
            shape = [batch_size, channels, img_height, img_width]
            tensor_shapes[inp.name] = shape
            dtype = get_tensor_dtype_from_value_info(model, inp.name) or "FLOAT"
            total_elements = batch_size * channels * img_height * img_width
            dtype_size = DTYPE_SIZE_MAP.get(dtype, bytes_per_elem)
            tensor_sizes[inp.name] = total_elements * dtype_size
            tensor_dtypes[inp.name] = dtype
    
    for node_idx, node in enumerate(model.graph.node):
        for inp in node.input:
            if inp and inp not in initializer_names:
                tensor_consumers[inp].append(node_idx)
        
        input_shapes = []
        for inp in node.input:
            if inp and inp not in initializer_names and inp in tensor_shapes:
                input_shapes.append(tensor_shapes[inp])
            elif inp and inp not in initializer_names:
                shape = get_tensor_shape_from_value_info_cv(
                    model, inp, batch_size, img_height, img_width, channels, input_shape_ref
                )
                if shape:
                    input_shapes.append(shape)
                    tensor_shapes[inp] = shape
        
        for out in node.output:
            if not out:
                continue
            
            output_shape = None
            if input_shapes:
                primary_input_shape = input_shapes[0]
                
                if node.op_type == "Add" and len(input_shapes) >= 2:
                    shape1 = input_shapes[0]
                    shape2 = input_shapes[1]
                    if len(shape1) == len(shape2) == 4:
                        size1 = shape1[2] * shape1[3]
                        size2 = shape2[2] * shape2[3]
                        primary_input_shape = shape1 if size1 >= size2 else shape2
                
                output_shape = calculate_output_shape_from_op(node.op_type, primary_input_shape, node, model)
            
            if output_shape is None:
                output_shape = get_tensor_shape_from_value_info_cv(
                    model, out, batch_size, img_height, img_width, channels, input_shape_ref
                )
            
            if output_shape is None:
                continue
            
            tensor_shapes[out] = output_shape
            
            dtype = get_tensor_dtype_from_value_info(model, out)
            if dtype is None:
                dtype = "FLOAT"
            
            total_elements = 1
            for dim in output_shape:
                if dim > 0:
                    total_elements *= dim
            
            dtype_size = DTYPE_SIZE_MAP.get(dtype, bytes_per_elem)
            tensor_sizes[out] = total_elements * dtype_size
            tensor_dtypes[out] = dtype
    
    for out in model.graph.output:
        if out.name not in tensor_sizes:
            shape = tensor_shapes.get(out.name)
            if shape is None:
                shape = get_tensor_shape_from_value_info_cv(
                    model, out.name, batch_size, img_height, img_width, channels, input_shape_ref
                )
            if shape:
                tensor_shapes[out.name] = shape
                dtype = get_tensor_dtype_from_value_info(model, out.name) or "FLOAT"
                total_elements = 1
                for dim in shape:
                    if dim > 0:
                        total_elements *= dim
                dtype_size = DTYPE_SIZE_MAP.get(dtype, bytes_per_elem)
                tensor_sizes[out.name] = total_elements * dtype_size
                tensor_dtypes[out.name] = dtype
    
    active_tensors: Set[str] = set()
    active_memory = 0
    max_active_memory = 0
    tensor_ref_count: Dict[str, int] = defaultdict(int)
    
    for inp_name in graph_input_names:
        if inp_name not in initializer_names and inp_name in tensor_sizes:
            active_tensors.add(inp_name)
            active_memory += tensor_sizes[inp_name]
            tensor_ref_count[inp_name] = len(tensor_consumers[inp_name])
    
    max_active_memory = max(max_active_memory, active_memory)
    
    for node_idx, node in enumerate(model.graph.node):
        for out in node.output:
            if out and out in tensor_sizes:
                if out not in active_tensors:
                    active_tensors.add(out)
                    active_memory += tensor_sizes[out]
        
        for inp in node.input:
            if inp and inp not in initializer_names and inp in tensor_ref_count:
                tensor_ref_count[inp] -= 1
                if tensor_ref_count[inp] == 0 and inp in active_tensors:
                    if inp not in graph_output_names:
                        active_tensors.remove(inp)
                        active_memory -= tensor_sizes[inp]
        
        for out in node.output:
            if out and out in tensor_consumers:
                tensor_ref_count[out] = len(tensor_consumers[out])
            else:
                tensor_ref_count[out] = 0
        
        max_active_memory = max(max_active_memory, active_memory)
    
    sorted_tensors = sorted(tensor_sizes.items(), key=lambda x: x[1], reverse=True)
    
    return {
        'max_activation_buffer_bytes': max_active_memory,
        'max_activation_buffer_mb': max_active_memory / MB_CONVERSION_FACTOR,
        'peak_active_tensors': len(active_tensors),
        'total_intermediate_tensors': len(tensor_sizes) - len(graph_input_names) - len(model.graph.output),
        'tensor_sizes': tensor_sizes,
        'top_tensors': sorted_tensors[:10],
    }

def analyze_cv_model(
    model: onnx.ModelProto,
    onnx_path: str = "",
    batch_size: int = 1,
    img_height: int = 224,
    img_width: int = 224,
    channels: int = 3,
    bytes_per_elem: int = 4
) -> Dict:
    initializer_names = {init.name for init in model.graph.initializer}
    
    # Calculate weight memory
    total_weight_memory = 0
    for initializer in model.graph.initializer:
        shape = list(initializer.dims)
        dtype_str = onnx.TensorProto.DataType.Name(initializer.data_type)
        total_weight_memory += get_tensor_size(shape, dtype_str)
    
    # Calculate input memory
    total_input_memory = 0
    for input_tensor in model.graph.input:
        if input_tensor.name not in initializer_names:
            shape = [batch_size, channels, img_height, img_width]
            dtype = onnx.TensorProto.DataType.Name(
                input_tensor.type.tensor_type.elem_type
            )
            total_input_memory += get_tensor_size(shape, dtype)
    
    # Calculate output memory
    total_output_memory = 0
    for output_tensor in model.graph.output:
        shape = None
        for value_info in list(model.graph.value_info) + list(model.graph.output):
            if value_info.name == output_tensor.name:
                shape = []
                for dim in value_info.type.tensor_type.shape.dim:
                    if dim.dim_value > 0:
                        shape.append(dim.dim_value)
                    else:
                        shape.append(1)
                break
        
        if shape is None:
            shape = [batch_size, 1000]
        
        dtype = onnx.TensorProto.DataType.Name(
            output_tensor.type.tensor_type.elem_type
        )
        total_output_memory += get_tensor_size(shape, dtype)
    
    # Calculate activation buffer size
    activation_result = calculate_activation_buffer_size_cv(
        model,
        batch_size=batch_size,
        img_height=img_height,
        img_width=img_width,
        channels=channels,
        bytes_per_elem=bytes_per_elem
    )
    
    # Calculate total memory
    total_memory = (
        total_weight_memory + 
        total_input_memory + 
        total_output_memory + 
        activation_result['max_activation_buffer_bytes']
    )
    
    return {
        'weight_memory_mb': total_weight_memory / MB_CONVERSION_FACTOR,
        'weight_memory_bytes': total_weight_memory,
        'input_memory_mb': total_input_memory / MB_CONVERSION_FACTOR,
        'input_memory_bytes': total_input_memory,
        'output_memory_mb': total_output_memory / MB_CONVERSION_FACTOR,
        'output_memory_bytes': total_output_memory,
        'activation_buffer_mb': activation_result['max_activation_buffer_mb'],
        'activation_buffer_bytes': activation_result['max_activation_buffer_bytes'],
        'peak_active_tensors': activation_result['peak_active_tensors'],
        'total_intermediate_tensors': activation_result['total_intermediate_tensors'],
        'total_memory_mb': total_memory / MB_CONVERSION_FACTOR,
        'total_memory_bytes': total_memory,
        'activation_details': activation_result,
    }

def analyze_llm_model(
    model: onnx.ModelProto,
    onnx_path: str = "",
    batch_size: int = 1,
    seq_len: int = 1024,
    bytes_per_elem: int = 4
) -> Dict:
    hidden_dim = 0
    for initializer in model.graph.initializer:
        name_lower = initializer.name.lower()
        shape = list(initializer.dims)
        
        if 'embed' in name_lower and len(shape) == 2:
            hidden_dim = shape[1]
            break

    total_weight_memory = 0
    for initializer in model.graph.initializer:
        shape = list(initializer.dims)
        dtype_str = onnx.TensorProto.DataType.Name(initializer.data_type)
        total_weight_memory += get_tensor_size(shape, dtype_str)
    
    total_input_memory = 0
    for input_tensor in model.graph.input:
        if input_tensor.name not in [init.name for init in model.graph.initializer]:
            shape = [dim.dim_value if dim.dim_value > 0 else (batch_size if i == 0 else seq_len) 
                    for i, dim in enumerate(input_tensor.type.tensor_type.shape.dim)]
            dtype = onnx.TensorProto.DataType.Name(input_tensor.type.tensor_type.elem_type)
            total_input_memory += get_tensor_size(shape, dtype)
    
    total_output_memory = 0
    for output_tensor in model.graph.output:
        shape = [dim.dim_value if dim.dim_value > 0 else (batch_size if i == 0 else seq_len)
                for i, dim in enumerate(output_tensor.type.tensor_type.shape.dim)]
        dtype = onnx.TensorProto.DataType.Name(output_tensor.type.tensor_type.elem_type)
        total_output_memory += get_tensor_size(shape, dtype)
    
    num_layers = 0
    if hidden_dim > 0:
        layer_names = set()
        for initializer in model.graph.initializer:
            name_lower = initializer.name.lower()
            patterns = [
                r'layer[._](\d+)',
                r'layers[._](\d+)',
                r'h[._](\d+)',
                r'blocks[._](\d+)',
            ]
            for pattern in patterns:
                match = re.search(pattern, name_lower)
                if match:
                    layer_idx = int(match.group(1))
                    layer_names.add(layer_idx)
        
        if layer_names:
            num_layers = max(layer_names) + 1
        else:
            attn_count = sum(1 for init in model.graph.initializer 
                           if 'attn' in init.name.lower() or 'attention' in init.name.lower())
            if attn_count > 0:
                num_layers = max(1, attn_count // 4)

    kv_cache = 0
    if hidden_dim > 0 and num_layers > 0:
        bytes_per_element = 4
        kv_cache = num_layers * 2 * seq_len * hidden_dim * bytes_per_element

    total_memory = (
        total_weight_memory + 
        total_input_memory + 
        total_output_memory + 
        kv_cache
    )
    
    return {
        'weight_memory_gb': total_weight_memory / (1024**3),
        'input_memory_mb': total_input_memory / (1024**2),
        'output_memory_mb': total_output_memory / (1024**2),
        'kv_cache_gb': kv_cache / (1024**3),
        'total_memory_gb': total_memory / (1024**3),
        'num_layers': num_layers,
        'hidden_dim': hidden_dim,
        'total_nodes': len(model.graph.node)
    }

def analyze_rnn_model(
    model: onnx.ModelProto,
    onnx_path: str = "",
    batch_size: int = 1,
    seq_len: int = 1024,
    bytes_per_elem: int = 4
) -> Dict:
    """Analyze memory usage for RNN model (RWKV)"""
    hidden_dim = 0
    for initializer in model.graph.initializer:
        name_lower = initializer.name.lower()
        shape = list(initializer.dims)

        if 'embed' in name_lower and len(shape) == 2:
            hidden_dim = shape[1]
            break

    total_weight_memory = 0
    for initializer in model.graph.initializer:
        shape = list(initializer.dims)
        dtype_str = onnx.TensorProto.DataType.Name(initializer.data_type)
        total_weight_memory += get_tensor_size(shape, dtype_str)

    total_input_memory = 0
    for input_tensor in model.graph.input:
        if input_tensor.name not in [init.name for init in model.graph.initializer]:
            shape = [dim.dim_value if dim.dim_value > 0 else (batch_size if i == 0 else seq_len)
                    for i, dim in enumerate(input_tensor.type.tensor_type.shape.dim)]
            dtype = onnx.TensorProto.DataType.Name(input_tensor.type.tensor_type.elem_type)
            total_input_memory += get_tensor_size(shape, dtype)

    total_output_memory = 0
    for output_tensor in model.graph.output:
        shape = [dim.dim_value if dim.dim_value > 0 else (batch_size if i == 0 else seq_len)
                for i, dim in enumerate(output_tensor.type.tensor_type.shape.dim)]
        dtype = onnx.TensorProto.DataType.Name(output_tensor.type.tensor_type.elem_type)
        total_output_memory += get_tensor_size(shape, dtype)

    num_layers = 0
    if hidden_dim > 0:
        layer_names = set()
        for initializer in model.graph.initializer:
            name_lower = initializer.name.lower()
            patterns = [
                r'layer[._](\d+)',
                r'layers[._](\d+)',
                r'blocks[._](\d+)',
            ]
            for pattern in patterns:
                match = re.search(pattern, name_lower)
                if match:
                    layer_idx = int(match.group(1))
                    layer_names.add(layer_idx)

        if layer_names:
            num_layers = max(layer_names) + 1
        else:
            # Fallback: count blocks
            block_count = sum(1 for init in model.graph.initializer
                           if 'block' in init.name.lower())
            if block_count > 0:
                num_layers = max(1, block_count // 4)

    # RNN state memory: for RWKV, state is typically (num_layers, hidden_dim)
    state_memory = 0
    if hidden_dim > 0 and num_layers > 0:
        bytes_per_element = 4
        # RWKV state: each layer has a fixed-size state (independent of sequence length)
        state_memory = num_layers * hidden_dim * bytes_per_element

    total_memory = (
        total_weight_memory +
        total_input_memory +
        total_output_memory +
        state_memory
    )

    return {
        'weight_memory_gb': total_weight_memory / (1024**3),
        'input_memory_mb': total_input_memory / (1024**2),
        'output_memory_mb': total_output_memory / (1024**2),
        'state_memory_mb': state_memory / (1024**2),
        'total_memory_gb': total_memory / (1024**3),
        'num_layers': num_layers,
        'hidden_dim': hidden_dim,
        'total_nodes': len(model.graph.node)
    }


def analyze_text_to_audio_model(
    model: onnx.ModelProto,
    onnx_path: str = "",
    batch_size: int = 1,
    seq_len: int = 1024,
    bytes_per_elem: int = 4
) -> Dict:
    """Analyze memory usage for Text-to-Audio model (MusicGen)"""
    audio_seq_len = 4
    initializer_names = {init.name for init in model.graph.initializer}

    total_weight_memory = 0
    for initializer in model.graph.initializer:
        shape = list(initializer.dims)
        dtype_str = onnx.TensorProto.DataType.Name(initializer.data_type)
        total_weight_memory += get_tensor_size(shape, dtype_str)

    total_input_memory = 0
    for input_tensor in model.graph.input:
        if input_tensor.name in initializer_names:
            continue
        shape = []
        for i, dim in enumerate(input_tensor.type.tensor_type.shape.dim):
            if dim.dim_value > 0:
                shape.append(dim.dim_value)
            else:
                if i == 0:
                    shape.append(batch_size)
                elif i == 1:
                    shape.append(seq_len)
                else:
                    shape.append(1)
        dtype = onnx.TensorProto.DataType.Name(input_tensor.type.tensor_type.elem_type)
        total_input_memory += get_tensor_size(shape, dtype)

    total_output_memory = 0
    for output_tensor in model.graph.output:
        output_name_lower = output_tensor.name.lower()
        shape = []
        for i, dim in enumerate(output_tensor.type.tensor_type.shape.dim):
            if dim.dim_value > 0:
                shape.append(dim.dim_value)
            else:
                if i == 0:
                    shape.append(batch_size)
                elif i == 1:
                    shape.append(audio_seq_len if 'audio' in output_name_lower else seq_len)
                else:
                    shape.append(1)
        dtype = onnx.TensorProto.DataType.Name(output_tensor.type.tensor_type.elem_type)
        total_output_memory += get_tensor_size(shape, dtype)

    total_memory = total_weight_memory + total_input_memory + total_output_memory

    return {
        'weight_memory_gb': total_weight_memory / (1024**3),
        'input_memory_mb': total_input_memory / (1024**2),
        'output_memory_mb': total_output_memory / (1024**2),
        'total_memory_gb': total_memory / (1024**3),
        'total_nodes': len(model.graph.node)
    }


def analyze_diffusion_model(
    model: onnx.ModelProto,
    onnx_path: str = "",
    batch_size: int = 1,
    latent_height: int = 128,
    latent_width: int = 128,
    seq_len: int = 77,
    hidden_size: int = 2048,
    bytes_per_elem: int = 2  # float16 for SD XL
) -> Dict:
    """Analyze memory usage for diffusion model (UNet)"""
    initializer_names = {init.name for init in model.graph.initializer}
    
    # Calculate weight memory
    total_weight_memory = 0
    for initializer in model.graph.initializer:
        shape = list(initializer.dims)
        dtype_str = onnx.TensorProto.DataType.Name(initializer.data_type)
        total_weight_memory += get_tensor_size(shape, dtype_str)
    
    # Calculate input memory (latent, timestep, encoder_hidden_states)
    total_input_memory = 0
    latent_channels = 4
    
    for input_tensor in model.graph.input:
        if input_tensor.name not in initializer_names:
            input_name_lower = input_tensor.name.lower()
            dtype = onnx.TensorProto.DataType.Name(input_tensor.type.tensor_type.elem_type)
            
            if 'sample' in input_name_lower or 'latent' in input_name_lower:
                # latent: (B, 4, H, W)
                shape = [batch_size, latent_channels, latent_height, latent_width]
            elif 'timestep' in input_name_lower:
                # timestep: (B,)
                shape = [batch_size]
            elif 'encoder_hidden_states' in input_name_lower or 'text_embeddings' in input_name_lower:
                # encoder_hidden_states: (B, seq_len, hidden_size)
                shape = [batch_size, seq_len, hidden_size]
            else:
                # Fallback: try to infer from shape
                shape = []
                for dim in input_tensor.type.tensor_type.shape.dim:
                    if dim.dim_value > 0:
                        shape.append(dim.dim_value)
                    else:
                        shape.append(batch_size if len(shape) == 0 else 1)
            
            total_input_memory += get_tensor_size(shape, dtype)
    
    # Calculate output memory (noise_pred)
    total_output_memory = 0
    for output_tensor in model.graph.output:
        output_name_lower = output_tensor.name.lower()
        dtype = onnx.TensorProto.DataType.Name(output_tensor.type.tensor_type.elem_type)
        
        # Output is typically same shape as latent input
        if 'noise_pred' in output_name_lower or 'sample' in output_name_lower:
            shape = [batch_size, latent_channels, latent_height, latent_width]
        else:
            # Try to infer from value_info
            shape = []
            for dim in output_tensor.type.tensor_type.shape.dim:
                if dim.dim_value > 0:
                    shape.append(dim.dim_value)
                else:
                    shape.append(batch_size if len(shape) == 0 else latent_height if len(shape) == 2 else latent_width if len(shape) == 3 else latent_channels)
        
        total_output_memory += get_tensor_size(shape, dtype)
    
    # Calculate activation buffer (similar to CV, but using latent dimensions)
    # For simplicity, use a similar approach to CV but with latent dimensions
    activation_result = calculate_activation_buffer_size_cv(
        model,
        batch_size=batch_size,
        img_height=latent_height,
        img_width=latent_width,
        channels=latent_channels,
        bytes_per_elem=bytes_per_elem
    )
    
    # Calculate total memory
    total_memory = (
        total_weight_memory + 
        total_input_memory + 
        total_output_memory + 
        activation_result['max_activation_buffer_bytes']
    )
    
    return {
        'weight_memory_mb': total_weight_memory / MB_CONVERSION_FACTOR,
        'weight_memory_bytes': total_weight_memory,
        'input_memory_mb': total_input_memory / MB_CONVERSION_FACTOR,
        'input_memory_bytes': total_input_memory,
        'output_memory_mb': total_output_memory / MB_CONVERSION_FACTOR,
        'output_memory_bytes': total_output_memory,
        'activation_buffer_mb': activation_result['max_activation_buffer_mb'],
        'activation_buffer_bytes': activation_result['max_activation_buffer_bytes'],
        'peak_active_tensors': activation_result['peak_active_tensors'],
        'total_intermediate_tensors': activation_result['total_intermediate_tensors'],
        'total_memory_mb': total_memory / MB_CONVERSION_FACTOR,
        'total_memory_bytes': total_memory,
        'activation_details': activation_result,
    }

def find_onnx_model_path(model_type: str, model_name: str) -> Optional[Path]:
    """Find ONNX model file path"""
    if model_type == "cv":
        # For CV models, don't look for cached models here
        # Let export_cv_to_onnx handle caching with image dimensions in filename
        if Path(model_name).exists():
            return Path(model_name)
        return None  # Force export with correct dimensions
    elif model_type == "llm":
        model_basename = model_name.split("/")[-1].lower()
        possible_paths = [
            Path("./onnx_models/llm") / model_basename / "model.onnx",
            Path("./onnx_models/llm") / model_basename / "decoder_model.onnx",
            Path("./onnx_models/llm") / model_basename / f"{model_basename}.onnx",
        ]
        for path in possible_paths:
            if path.exists():
                return path
        if Path(model_name).exists():
            return Path(model_name)
    elif model_type == "diffusion":
        model_basename = model_name.split("/")[-1].lower().replace("/", "_").replace(".onnx", "")
        possible_paths = [
            Path("./onnx_models/diffusion") / model_basename / "unet" / "model.onnx",
            Path("./onnx_models/diffusion") / model_basename / "unet.onnx",
            Path("./onnx_models/diffusion") / model_basename / "model.onnx",
        ]
        for path in possible_paths:
            if path.exists():
                return path
        if Path(model_name).exists():
            return Path(model_name)
    
    return None


def export_llm_to_onnx(model_name: str) -> Path:
    """
    Download LLM from Hugging Face Hub and export to ONNX.
    Uses existing exported model if available.
    """
    from optimum.exporters.onnx import main_export
    import torch

    # Extract base name from model name (e.g., meta-llama/Llama-2-7b-hf -> llama-2-7b-hf)
    model_basename = model_name.split("/")[-1].lower()

    # Save to ./onnx_models/llm/{model_name}/ directory
    output_dir = Path("./onnx_models/llm") / model_basename
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = output_dir / "model.onnx"
    if onnx_path.exists():
        return onnx_path

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"ONNX model not found. Downloading from Hugging Face and converting to ONNX: {model_name}")
    print(f"Starting ONNX conversion (using optimum, device={device})...")

    # Use optimum main_export
    main_export(
        model_name_or_path=model_name,
        output=str(output_dir),
        task="text-generation",
        device=device,
    )

    if not onnx_path.exists():
        raise FileNotFoundError(f"Exported ONNX model not found at: {onnx_path}")

    return onnx_path

def export_text_to_audio_to_onnx(model_name: str, seq_len: int = 1024, batch_size: int = 1) -> Path:
    """
    Download Text-to-Audio model from Hugging Face Hub and export to ONNX.
    Uses existing exported model if available.
    """
    from transformers import MusicgenForConditionalGeneration, AutoProcessor
    import torch

    # Extract base name from model name (e.g., facebook/musicgen-large -> musicgen-large)
    model_basename = model_name.split("/")[-1].lower()

    # Save to ./onnx_models/text_to_audio/{model_name}/ directory
    output_dir = Path("./onnx_models/text_to_audio") / model_basename
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = output_dir / "model.onnx"
    if onnx_path.exists():
        return onnx_path

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"ONNX model not found. Attempting to convert Text-to-Audio model to ONNX: {model_name}")
    print(f"Starting ONNX conversion (device={device}, seq_len={seq_len})...")

    # Load Text-to-Audio model and processor
    model = MusicgenForConditionalGeneration.from_pretrained(
        model_name,
        dtype=torch.float32,
    )
    model.eval()
    model = model.to(device)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if hasattr(model, "generation_config"):
        model.generation_config.use_cache = False

    processor = AutoProcessor.from_pretrained(model_name)

    # Create dummy text input using processor
    dummy_texts = ["instrumental music"] * batch_size
    inputs = processor(text=dummy_texts, padding=True, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"]
    attention_mask = inputs["attention_mask"]

    # MusicGen uses EnCodec with multiple codebooks for decoder
    num_codebooks = model.decoder.config.num_codebooks
    decoder_input_ids = torch.zeros(
        (batch_size, 4, num_codebooks),
        dtype=torch.long,
        device=device
    )

    class MusicgenOnnxWrapper(torch.nn.Module):
        def __init__(self, base_model: torch.nn.Module):
            super().__init__()
            self.base_model = base_model

        def forward(self, input_ids, attention_mask, decoder_input_ids):
            outputs = self.base_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                decoder_input_ids=decoder_input_ids,
                use_cache=False,
                return_dict=False,
            )
            return outputs[0]

    wrapped_model = MusicgenOnnxWrapper(model)
    wrapped_model.eval()

    # Export to ONNX with proper input structure
    print("  Exporting Text-to-Audio model to ONNX...")
    torch.onnx.export(
        wrapped_model,
        (input_ids, attention_mask, decoder_input_ids),
        str(onnx_path),
        input_names=['input_ids', 'attention_mask', 'decoder_input_ids'],
        output_names=['audio_outputs'],
        dynamic_axes={
            'input_ids': {0: 'batch_size', 1: 'seq_len'},
            'attention_mask': {0: 'batch_size', 1: 'seq_len'},
            'decoder_input_ids': {0: 'batch_size', 1: 'audio_seq_len'},
            'audio_outputs': {0: 'batch_size', 1: 'audio_seq_len'}
        },
        opset_version=18,
        do_constant_folding=True,
        dynamo=False,
    )

    if not onnx_path.exists():
        raise FileNotFoundError(f"Exported ONNX model not found at: {onnx_path}")

    print(f"  ONNX model saved to: {onnx_path}")
    return onnx_path

def export_rnn_to_onnx(model_name: str, seq_len: int = 1024, batch_size: int = 1) -> Path:
    """
    Download RNN (RWKV) from Hugging Face Hub and export to ONNX.
    Uses existing exported model if available.

    Note: RWKV models with custom CUDA kernels cannot be exported to ONNX.
    This function will raise an error with instructions for manual ONNX conversion.
    """
    from transformers import RwkvForCausalLM
    import torch

    # Extract base name from model name (e.g., RWKV/rwkv-4-169m-pile -> rwkv-4-169m-pile)
    model_basename = model_name.split("/")[-1].lower()

    # Save to ./onnx_models/rnn/{model_name}/ directory
    output_dir = Path("./onnx_models/rnn") / model_basename
    output_dir.mkdir(parents=True, exist_ok=True)

    onnx_path = output_dir / "model.onnx"
    if onnx_path.exists():
        return onnx_path

    device = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"ONNX model not found. Attempting to convert RNN model to ONNX: {model_name}")
    print(f"Starting ONNX conversion (device={device}, seq_len={seq_len})...")
    print("WARNING: RWKV models with custom CUDA kernels cannot be directly exported to ONNX.")

    # Load RNN model
    try:
        model = RwkvForCausalLM.from_pretrained(
            model_name,
            torch_dtype=torch.float32,
        )
        model.eval()
        model = model.to(device)

        # Create dummy input
        vocab_size = model.config.vocab_size
        dummy_input = torch.randint(
            low=0,
            high=vocab_size,
            size=(batch_size, seq_len),
            device=device
        )

        # Export to ONNX
        print("  Exporting RNN model to ONNX...")
        torch.onnx.export(
            model,
            dummy_input,
            str(onnx_path),
            input_names=['input_ids'],
            output_names=['logits'],
            dynamic_axes={
                'input_ids': {0: 'batch_size', 1: 'seq_len'},
                'logits': {0: 'batch_size', 1: 'seq_len'}
            },
            opset_version=14,
            do_constant_folding=True,
        )

        if not onnx_path.exists():
            raise FileNotFoundError(f"Exported ONNX model not found at: {onnx_path}")

        print(f"  ONNX model saved to: {onnx_path}")
        return onnx_path

    except Exception as e:
        error_msg = f"""
Failed to export RNN model to ONNX: {str(e)}

RWKV models use custom CUDA kernels (pybind11) that cannot be traced by torch.export.

Options:
1. Use a pre-converted ONNX model: Place your ONNX file at {onnx_path}
2. Use the PyTorch model directly with deepspeed_profiling.py instead
3. Convert using a pure PyTorch implementation of RWKV (without custom kernels)

For analysis, you can:
- Run: python test/profiling/deepspeed_profling.py (with TASK="rnn")
- Or provide a direct path to an already-converted ONNX file
"""
        raise RuntimeError(error_msg) from e


def export_cv_to_onnx(model_name: str, img_height: int = 224, img_width: int = 224) -> Path:
    """
    Export CV model to ONNX using torchvision.models.
    
    Supported models: resnet50, resnet101, efficientnet_b7, vit_b_16
    """
    import torch
    from torchvision.models import (
        resnet50,
        ResNet50_Weights,
        resnet101,
        ResNet101_Weights,
        efficientnet_b7,
        EfficientNet_B7_Weights,
        vit_b_16,
        ViT_B_16_Weights,
    )

    model_basename = model_name.lower().replace("/", "_")

    # Save to ./onnx_models/cv/{model_name}/ directory
    output_dir = Path("./onnx_models/cv") / model_basename
    output_dir.mkdir(parents=True, exist_ok=True)

    # Include image dimensions in the filename to cache different sizes separately
    onnx_path = output_dir / f"model_{img_height}x{img_width}.onnx"
    if onnx_path.exists():
        return onnx_path

    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    # Load torchvision model
    print(f"[export_cv_to_onnx] Converting torchvision model to ONNX: {model_name}")
    print(f"  device={device}, img_size=({img_height}, {img_width})")
    
    if model_name == "resnet50":
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
    elif model_name == "resnet101":
        weights = ResNet101_Weights.DEFAULT
        model = resnet101(weights=weights)
    elif model_name == "efficientnet_b7":
        weights = EfficientNet_B7_Weights.DEFAULT
        model = efficientnet_b7(weights=weights)
    elif model_name == "vit_b_16":
        weights = ViT_B_16_Weights.DEFAULT
        model = vit_b_16(weights=weights)
    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Supported models: 'resnet50', 'resnet101', 'efficientnet_b7', 'vit_b_16'"
        )
    
    model.eval()
    model = model.to(device)

    # Create dummy input
    dummy_input = torch.randn(1, 3, img_height, img_width, device=device)

    # Export to ONNX
    print("  Starting ONNX export...")
    torch.onnx.export(
        model,
        dummy_input,
        str(onnx_path),
        export_params=True,
        opset_version=15,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes=None,  # Use static shape
    )

    if not onnx_path.exists():
        raise FileNotFoundError(f"Exported CV ONNX model not found at: {onnx_path}")

    print(f"[export_cv_to_onnx] ONNX export completed: {onnx_path}")
    return onnx_path

def export_diffusion_to_onnx(
    model_name: str,
    latent_height: int = 128,
    latent_width: int = 128,
    batch_size: int = 1,
    seq_len: int = 77,
    hidden_size: int = 2048
) -> Path:
    """
    Export Stable Diffusion XL UNet to ONNX using diffusers.
    
    Args:
        model_name: Hugging Face model name (e.g., "stabilityai/stable-diffusion-xl-base-1.0")
        latent_height: Latent height (default: 128)
        latent_width: Latent width (default: 128)
        batch_size: Batch size for export (default: 1)
        seq_len: Sequence length for encoder_hidden_states (default: 77)
        hidden_size: Hidden size for encoder_hidden_states (default: 2048)
    """
    from diffusers import DiffusionPipeline, UNet2DConditionModel
    import torch
    
    model_basename = model_name.split("/")[-1].lower().replace("/", "_")
    
    # Save to ./onnx_models/diffusion/{model_name}/unet/ directory
    output_dir = Path("./onnx_models/diffusion") / model_basename / "unet"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    onnx_path = output_dir / "model.onnx"
    if onnx_path.exists():
        return onnx_path
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.float16 if device == "cuda" else torch.float32
    
    print(f"[export_diffusion_to_onnx] Downloading and converting diffusion model to ONNX: {model_name}")
    print(f"  device={device}, dtype={dtype}, latent_size=({latent_height}, {latent_width})")
    
    # Load pipeline and extract UNet
    print("  Loading pipeline...")
    pipe = DiffusionPipeline.from_pretrained(
        model_name,
        torch_dtype=dtype,
        use_safetensors=True,
        variant="fp16" if dtype == torch.float16 else None,
    )
    pipe.to(device)
    
    unet = pipe.unet
    unet.eval()
    
    # Create dummy inputs
    latent_channels = 4
    latent = torch.randn(batch_size, latent_channels, latent_height, latent_width, device=device, dtype=dtype)
    timestep = torch.randint(low=0, high=1000, size=(batch_size,), device=device, dtype=torch.long)
    encoder_hidden_states = torch.randn(batch_size, seq_len, hidden_size, device=device, dtype=dtype)
    
    # SD XL 추가 조건
    text_embeds = torch.randn(batch_size, 1280, device=device, dtype=dtype)
    time_ids = torch.randn(batch_size, 6, device=device, dtype=dtype)
    added_cond_kwargs = {
        "text_embeds": text_embeds,
        "time_ids": time_ids,
    }
    
    # Export to ONNX
    # SD XL UNet은 added_cond_kwargs를 필요로 하므로 wrapper를 사용
    print("  Creating wrapper model for added_cond_kwargs...")
    
    class UNetWrapper(torch.nn.Module):
        def __init__(self, unet):
            super().__init__()
            self.unet = unet
        
        def forward(self, sample, timestep, encoder_hidden_states, text_embeds, time_ids):
            added_cond_kwargs = {
                "text_embeds": text_embeds,
                "time_ids": time_ids,
            }
            return self.unet(
                sample,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs=added_cond_kwargs,
            )
    
    wrapped_unet = UNetWrapper(unet)
    wrapped_unet.eval()
    
    print("  Starting ONNX export...")
    torch.onnx.export(
        wrapped_unet,
        (latent, timestep, encoder_hidden_states, text_embeds, time_ids),
        str(onnx_path),
        export_params=True,
        opset_version=14,
        do_constant_folding=True,
        input_names=['sample', 'timestep', 'encoder_hidden_states', 'text_embeds', 'time_ids'],
        output_names=['noise_pred'],
        dynamic_axes={
            'sample': {0: 'batch_size'},
            'timestep': {0: 'batch_size'},
            'encoder_hidden_states': {0: 'batch_size'},
            'text_embeds': {0: 'batch_size'},
            'time_ids': {0: 'batch_size'},
            'noise_pred': {0: 'batch_size'},
        },
    )
    
    if not onnx_path.exists():
        raise FileNotFoundError(f"Exported diffusion ONNX model not found at: {onnx_path}")
    
    print(f"[export_diffusion_to_onnx] ONNX export completed: {onnx_path}")
    return onnx_path

def analyze_onnx_model(
    model_path: str,
    model_type: str,
    batch_size: int = 1,
    seq_len: int = 1024,
    img_height: int = 224,
    img_width: int = 224,
    latent_height: int = 128,
    latent_width: int = 128,
    hidden_size: int = 2048,
    skip_flops: bool = False
) -> Dict:
    """
    Analyze memory usage and FLOPs of an ONNX model
    
    Args:
        model_path: ONNX model file path or model name (HF repo id or local path)
        model_type: Model type ("cv", "llm", or "diffusion")
        batch_size: Batch size (default: 1)
        seq_len: Sequence length for LLM/diffusion models (default: 1024 for LLM, 77 for diffusion)
        img_height: Image height for CV models (default: 224)
        img_width: Image width for CV models (default: 224)
        latent_height: Latent height for diffusion models (default: 128)
        latent_width: Latent width for diffusion models (default: 128)
        hidden_size: Hidden size for diffusion encoder_hidden_states (default: 2048)
        skip_flops: Skip FLOPs calculation (default: False)
    
    Returns:
        Analysis result dictionary:
        - CV models: weight_memory_mb, input_memory_mb, output_memory_mb, 
                     total_memory_mb, flops (GFLOPs, if skip_flops=False)
        - LLM models: weight_memory_gb, kv_cache_gb, input_memory_mb, 
                      output_memory_mb, total_memory_gb, flops (GFLOPs, if skip_flops=False)
        - Diffusion models: weight_memory_mb, input_memory_mb, output_memory_mb,
                            total_memory_mb, flops (GFLOPs, if skip_flops=False)
    
    Raises:
        FileNotFoundError: If model file not found (includes HF export failure for LLMs)
        Exception: If error occurs during model loading or analysis
    """
    onnx_path = find_onnx_model_path(model_type, model_path)
    
    # Auto-export if ONNX not found locally
    if onnx_path is None:
        if model_type == "llm":
            onnx_path = export_llm_to_onnx(model_path)
        elif model_type == "cv":
            onnx_path = export_cv_to_onnx(model_path, img_height=img_height, img_width=img_width)
        elif model_type == "diffusion":
            # Try to export from Hugging Face model name
            if "/" in model_path or Path(model_path).exists():
                if Path(model_path).exists():
                    onnx_path = Path(model_path)
                else:
                    # Assume it's a Hugging Face model name, try to export
                    onnx_path = export_diffusion_to_onnx(
                        model_path,
                        latent_height=latent_height,
                        latent_width=latent_width,
                        batch_size=batch_size,
                        seq_len=seq_len,
                        hidden_size=hidden_size
                    )
            else:
                raise FileNotFoundError(f"ONNX model not found: {model_path}. Please provide Hugging Face model name or direct path.")
        elif model_type == "rnn":
            onnx_path = export_rnn_to_onnx(model_path, seq_len=seq_len, batch_size=batch_size)
        elif model_type == "lstm":
            pass
        elif model_type == "text-to-audio":
            onnx_path = export_text_to_audio_to_onnx(model_path, seq_len=seq_len, batch_size=batch_size)
        elif Path(model_path).exists():
            onnx_path = Path(model_path)
        else:
            raise FileNotFoundError(f"ONNX model not found: {model_path}")
    
    onnx_path_absolute = onnx_path.resolve()
    model = onnx.load(str(onnx_path_absolute))
    
    result = {
        'model_path': str(onnx_path_absolute),
        'model_type': model_type,
        'batch_size': batch_size,
    }
    
    # Memory analysis
    if model_type == "cv":
        memory_result = analyze_cv_model(
            model=model,
            onnx_path=str(onnx_path_absolute),
            batch_size=batch_size,
            img_height=img_height,
            img_width=img_width,
            channels=3,
            bytes_per_elem=4
        )
        result.update({
            'weight_memory_mb': memory_result['weight_memory_mb'],
            'input_memory_mb': memory_result['input_memory_mb'],
            'output_memory_mb': memory_result['output_memory_mb'],
            'total_memory_mb': memory_result['total_memory_mb'],
        })
        
    elif model_type == "llm":
        memory_result = analyze_llm_model(
            model=model,
            onnx_path=str(onnx_path_absolute),
            batch_size=batch_size,
            seq_len=seq_len,
            bytes_per_elem=4
        )
        result.update({
            'weight_memory_gb': memory_result['weight_memory_gb'],
            'kv_cache_gb': memory_result['kv_cache_gb'],
            'input_memory_mb': memory_result['input_memory_mb'],
            'output_memory_mb': memory_result['output_memory_mb'],
            'total_memory_gb': memory_result['total_memory_gb'],
            'num_layers': memory_result['num_layers'],
            'hidden_dim': memory_result['hidden_dim'],
        })
    
    elif model_type == "diffusion":
        memory_result = analyze_diffusion_model(
            model=model,
            onnx_path=str(onnx_path_absolute),
            batch_size=batch_size,
            latent_height=latent_height,
            latent_width=latent_width,
            seq_len=seq_len,
            hidden_size=hidden_size,
            bytes_per_elem=2  # float16
        )
        result.update({
            'weight_memory_mb': memory_result['weight_memory_mb'],
            'input_memory_mb': memory_result['input_memory_mb'],
            'output_memory_mb': memory_result['output_memory_mb'],
            'total_memory_mb': memory_result['total_memory_mb'],
        })

    elif model_type == "rnn":
        memory_result = analyze_rnn_model(
            model=model,
            onnx_path=str(onnx_path_absolute),
            batch_size=batch_size,
            seq_len=seq_len,
            bytes_per_elem=4
        )
        result.update({
            'weight_memory_gb': memory_result['weight_memory_gb'],
            'state_memory_mb': memory_result['state_memory_mb'],
            'input_memory_mb': memory_result['input_memory_mb'],
            'output_memory_mb': memory_result['output_memory_mb'],
            'total_memory_gb': memory_result['total_memory_gb'],
            'num_layers': memory_result['num_layers'],
            'hidden_dim': memory_result['hidden_dim'],
        })

    elif model_type == "text-to-audio":
        memory_result = analyze_text_to_audio_model(
            model=model,
            onnx_path=str(onnx_path_absolute),
            batch_size=batch_size,
            seq_len=seq_len,
            bytes_per_elem=4
        )
        result.update({
            'weight_memory_gb': memory_result['weight_memory_gb'],
            'input_memory_mb': memory_result['input_memory_mb'],
            'output_memory_mb': memory_result['output_memory_mb'],
            'total_memory_gb': memory_result['total_memory_gb'],
        })

    # FLOPs analysis
    if not skip_flops:
        if model_type == "cv":
            total_flops, flops_by_op = calculate_total_flops(
                model,
                batch_size=batch_size,
                seq_len=seq_len,
                img_height=img_height,
                img_width=img_width,
                channels=3,
                model_type="cv"
            )
        elif model_type == "diffusion":
            total_flops, flops_by_op = calculate_total_flops(
                model,
                batch_size=batch_size,
                seq_len=seq_len,
                img_height=0,
                img_width=0,
                channels=3,
                latent_height=latent_height,
                latent_width=latent_width,
                hidden_size=hidden_size,
                model_type="diffusion"
            )
        elif model_type == "rnn":
            total_flops, flops_by_op = calculate_total_flops(
                model,
                batch_size=batch_size,
                seq_len=seq_len,
                img_height=0,
                img_width=0,
                channels=3,
                model_type="rnn"
            )
        elif model_type == "text-to-audio":
            total_flops, flops_by_op = calculate_total_flops(
                model,
                batch_size=batch_size,
                seq_len=seq_len,
                img_height=0,
                img_width=0,
                channels=3,
                model_type="text-to-audio",
                matmul_weight_only=True
            )
        else:  # llm
            total_flops, flops_by_op = calculate_total_flops(
                model,
                batch_size=batch_size,
                seq_len=seq_len,
                img_height=0,
                img_width=0,
                channels=3,
                model_type="llm"
            )
        
        result.update({
            'flops': total_flops / 1e9,  # GFLOPs
            'flops_by_op': flops_by_op,
        })
    
    return result

