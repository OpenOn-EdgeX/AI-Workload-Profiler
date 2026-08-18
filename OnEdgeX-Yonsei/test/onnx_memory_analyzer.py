#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import onnx
import numpy as np
import re
from pathlib import Path
from collections import defaultdict
from typing import Dict, List, Set, Tuple, Optional
from onnx import shape_inference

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
    if not shape:
        return 0
    total_elements = 1
    for dim in shape:
        if isinstance(dim, (int, np.integer)) and dim > 0:
            total_elements *= dim
    bytes_per_element = DTYPE_SIZE_MAP.get(dtype, DEFAULT_DTYPE_SIZE)
    return total_elements * bytes_per_element

def get_tensor_shape_from_value_info_cv(
    model: onnx.ModelProto, 
    tensor_name: str,
    batch_size: int = 1,
    img_height: int = 224,
    img_width: int = 224,
    channels: int = 3,
    input_shape_ref: Optional[List[int]] = None
) -> Optional[List[int]]:
    for value_info in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        if value_info.name == tensor_name:
            shape = []
            inferred_shape = []
            has_dynamic = False
            
            for i, dim in enumerate(value_info.type.tensor_type.shape.dim):
                if dim.dim_value > 0:
                    inferred_shape.append(dim.dim_value)
                    shape.append(dim.dim_value)
                elif dim.dim_param:
                    has_dynamic = True
                    if i == 0:
                        shape.append(batch_size)
                        inferred_shape.append(1)
                    elif i == 1:
                        shape.append(channels)
                        inferred_shape.append(channels)
                    elif i == 2:
                        shape.append(img_height)
                        inferred_shape.append(224)
                    elif i == 3:
                        shape.append(img_width)
                        inferred_shape.append(224)
                    else:
                        shape.append(1)
                        inferred_shape.append(1)
                else:
                    has_dynamic = True
                    if i == 0:
                        shape.append(batch_size)
                        inferred_shape.append(1)
                    elif i == 1:
                        shape.append(channels)
                        inferred_shape.append(channels)
                    elif i == 2:
                        shape.append(img_height)
                        inferred_shape.append(224)
                    elif i == 3:
                        shape.append(img_width)
                        inferred_shape.append(224)
                    else:
                        shape.append(1)
                        inferred_shape.append(1)
            
            if input_shape_ref and len(shape) >= 4 and len(input_shape_ref) >= 4:
                is_input = tensor_name in [inp.name for inp in model.graph.input]
                if not is_input and not has_dynamic:
                    ref_h, ref_w = input_shape_ref[2], input_shape_ref[3]
                    if len(shape) >= 4:
                        h_ratio = img_height / ref_h if ref_h > 0 else 1.0
                        w_ratio = img_width / ref_w if ref_w > 0 else 1.0
                        if shape[2] > 0 and shape[3] > 0:
                            shape[2] = max(1, int(shape[2] * h_ratio))
                            shape[3] = max(1, int(shape[3] * w_ratio))
            
            return shape
    return None

def get_tensor_dtype_from_value_info(model: onnx.ModelProto, tensor_name: str) -> Optional[str]:
    for value_info in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        if value_info.name == tensor_name:
            dtype = onnx.TensorProto.DataType.Name(value_info.type.tensor_type.elem_type)
            return dtype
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
        
        for out_idx, out in enumerate(node.output):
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
    
    # 1. 가중치 메모리 계산
    total_weight_memory = 0
    for initializer in model.graph.initializer:
        shape = list(initializer.dims)
        dtype_str = onnx.TensorProto.DataType.Name(initializer.data_type)
        total_weight_memory += get_tensor_size(shape, dtype_str)
    
    # 2. 입력 메모리 계산
    total_input_memory = 0
    for input_tensor in model.graph.input:
        if input_tensor.name not in initializer_names:
            shape = [batch_size, channels, img_height, img_width]
            dtype = onnx.TensorProto.DataType.Name(
                input_tensor.type.tensor_type.elem_type
            )
            total_input_memory += get_tensor_size(shape, dtype)
    
    # 3. 출력 메모리 계산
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
    
    # 4. Activation 버퍼 크기 계산
    activation_result = calculate_activation_buffer_size_cv(
        model,
        batch_size=batch_size,
        img_height=img_height,
        img_width=img_width,
        channels=channels,
        bytes_per_elem=bytes_per_elem
    )
    
    # 5. 종합 결과 계산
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

def get_tensor_shape_from_value_info_llm(model, tensor_name, batch_size, seq_len, hidden_dim):
    for value_info in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
        if value_info.name == tensor_name:
            shape = []
            for i, dim in enumerate(value_info.type.tensor_type.shape.dim):
                if dim.dim_value > 0:
                    shape.append(dim.dim_value)
                elif dim.dim_param:
                    # 동적 차원 처리: LLM은 [batch, seq_len, hidden] 또는 [batch, seq_len] 형태
                    if i == 0:
                        shape.append(batch_size)
                    elif i == 1:
                        shape.append(seq_len)
                    elif i == 2 and hidden_dim > 0:
                        shape.append(hidden_dim)
                    else:
                        shape.append(1)
                else:
                    # dim_value가 0 이하인 경우
                    if i == 0:
                        shape.append(batch_size)
                    elif i == 1:
                        shape.append(seq_len)
                    elif i == 2 and hidden_dim > 0:
                        shape.append(hidden_dim)
                    else:
                        shape.append(1)
            return shape
    return None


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
    from collections import defaultdict
    from typing import Dict, List, Set, Optional
    from onnx import shape_inference
    
    try:
        model_with_shapes = shape_inference.infer_shapes(model)
    except:
        model_with_shapes = model
    
    def get_tensor_shape_from_value_info(model, tensor_name, batch_size, seq_len, hidden_dim):
        for value_info in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
            if value_info.name == tensor_name:
                shape = []
                for i, dim in enumerate(value_info.type.tensor_type.shape.dim):
                    if dim.dim_value > 0:
                        shape.append(dim.dim_value)
                    elif dim.dim_param:
                        if i == 0:
                            shape.append(batch_size)
                        elif i == 1:
                            shape.append(seq_len)
                        elif i == 2 and hidden_dim > 0:
                            shape.append(hidden_dim)
                        else:
                            shape.append(1)
                    else:
                        if i == 0:
                            shape.append(batch_size)
                        elif i == 1:
                            shape.append(seq_len)
                        elif i == 2 and hidden_dim > 0:
                            shape.append(hidden_dim)
                        else:
                            shape.append(1)
                return shape
        return None
    
    def get_tensor_dtype_from_value_info(model, tensor_name):
        for value_info in list(model.graph.value_info) + list(model.graph.input) + list(model.graph.output):
            if value_info.name == tensor_name:
                dtype = onnx.TensorProto.DataType.Name(value_info.type.tensor_type.elem_type)
                return dtype
        return None
    
    def calculate_llm_activation_buffer_size(model_with_shapes, batch_size, seq_len, hidden_dim, bytes_per_elem=4):
        dtype_map = {
            'FLOAT': 4, 'FLOAT16': 2, 'BFLOAT16': 2,
            'INT32': 4, 'INT64': 8, 'INT8': 1, 'UINT8': 1,
            'DOUBLE': 8
        }
        
        initializer_names = {init.name for init in model_with_shapes.graph.initializer}
        graph_input_names = {inp.name for inp in model_with_shapes.graph.input}
        graph_output_names = {out.name for out in model_with_shapes.graph.output}
        
        tensor_consumers: Dict[str, List[int]] = defaultdict(list)
        tensor_sizes: Dict[str, int] = {}
        tensor_shapes: Dict[str, List[int]] = {}
        
        for inp in model_with_shapes.graph.input:
            if inp.name not in initializer_names:
                shape = get_tensor_shape_from_value_info(model_with_shapes, inp.name, batch_size, seq_len, hidden_dim)
                if shape is None:
                    shape = [batch_size, seq_len]
                tensor_shapes[inp.name] = shape
                dtype = get_tensor_dtype_from_value_info(model_with_shapes, inp.name) or "FLOAT"
                total_elements = 1
                for dim in shape:
                    if dim > 0:
                        total_elements *= dim
                dtype_size = dtype_map.get(dtype, bytes_per_elem)
                tensor_sizes[inp.name] = total_elements * dtype_size
        
        nodes_processed = 0
        tensors_found = 0
        
        for node_idx, node in enumerate(model_with_shapes.graph.node):
            for inp in node.input:
                if inp and inp not in initializer_names:
                    tensor_consumers[inp].append(node_idx)
            
            input_shapes = []
            for inp in node.input:
                if inp and inp not in initializer_names:
                    if inp in tensor_shapes:
                        input_shapes.append(tensor_shapes[inp])
                    else:
                        shape = get_tensor_shape_from_value_info(model_with_shapes, inp, batch_size, seq_len, hidden_dim)
                        if shape:
                            input_shapes.append(shape)
                            tensor_shapes[inp] = shape
                            tensors_found += 1
            
            # 각 output 텐서의 크기 계산
            for out in node.output:
                if not out:
                    continue
                
                output_shape = get_tensor_shape_from_value_info(model_with_shapes, out, batch_size, seq_len, hidden_dim)
                
                if output_shape is None:
                    if input_shapes:
                        output_shape = input_shapes[0].copy()
                    else:
                        if len(input_shapes) > 0:
                            output_shape = input_shapes[0].copy()
                        else:
                            output_shape = [batch_size, seq_len, hidden_dim] if hidden_dim > 0 else [batch_size, seq_len]
                
                tensor_shapes[out] = output_shape
                nodes_processed += 1
                
                dtype = get_tensor_dtype_from_value_info(model_with_shapes, out)
                if dtype is None:
                    dtype = "FLOAT"
                
                total_elements = 1
                for dim in output_shape:
                    if dim > 0:
                        total_elements *= dim
                
                dtype_size = dtype_map.get(dtype, bytes_per_elem)
                tensor_sizes[out] = total_elements * dtype_size
                tensors_found += 1
        
        for out in model_with_shapes.graph.output:
            if out.name not in tensor_sizes:
                shape = tensor_shapes.get(out.name)
                if shape is None:
                    shape = get_tensor_shape_from_value_info(model_with_shapes, out.name, batch_size, seq_len, hidden_dim)
                if shape:
                    tensor_shapes[out.name] = shape
                    dtype = get_tensor_dtype_from_value_info(model_with_shapes, out.name) or "FLOAT"
                    total_elements = 1
                    for dim in shape:
                        if dim > 0:
                            total_elements *= dim
                    dtype_size = dtype_map.get(dtype, bytes_per_elem)
                    tensor_sizes[out.name] = total_elements * dtype_size
        
        if len(tensor_sizes) <= len(graph_input_names):
            estimated_count = 0
            for node_idx, node in enumerate(model_with_shapes.graph.node):
                for out in node.output:
                    if out and out not in initializer_names:
                        if out not in tensor_sizes:
                            estimated_shape = None
                            for inp in node.input:
                                if inp in tensor_shapes:
                                    estimated_shape = tensor_shapes[inp].copy()
                                    break
                            
                            if estimated_shape is None:
                                estimated_shape = [batch_size, seq_len, hidden_dim] if hidden_dim > 0 else [batch_size, seq_len]
                            
                            tensor_shapes[out] = estimated_shape
                            dtype = get_tensor_dtype_from_value_info(model_with_shapes, out) or "FLOAT"
                            total_elements = 1
                            for dim in estimated_shape:
                                if dim > 0:
                                    total_elements *= dim
                            dtype_size = dtype_map.get(dtype, bytes_per_elem)
                            tensor_sizes[out] = total_elements * dtype_size
                            estimated_count += 1
                            
                            if out not in tensor_consumers:
                                tensor_consumers[out] = []
                            for next_node_idx in range(node_idx + 1, len(model_with_shapes.graph.node)):
                                next_node = model_with_shapes.graph.node[next_node_idx]
                                if out in next_node.input:
                                    tensor_consumers[out].append(next_node_idx)
        
    num_layers = 0
    if hidden_dim > 0:
        layer_names = set()
        import re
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

    bytes_per_element = 4
    kv_cache = (num_layers * 2 * seq_len * hidden_dim * bytes_per_element) if hidden_dim > 0 and num_layers > 0 else 0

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

def find_onnx_model_path(model_type: str, model_name: str) -> Optional[Path]:
    if model_type == "cv":
        # CV 모델: ./outputs/gpu_artifacts/cv/{model_name}/{model_name}.onnx
        model_basename = model_name.replace(".pt", "").replace(".onnx", "")
        onnx_path = Path("./outputs/gpu_artifacts/cv") / model_basename / f"{model_basename}.onnx"
        if onnx_path.exists():
            return onnx_path
        # 직접 경로로 시도
        if Path(model_name).exists():
            return Path(model_name)
    elif model_type == "llm":
        # LLM 모델: ./outputs/gpu_artifacts/llm/{model_name}/model.onnx 또는 decoder_model.onnx
        model_basename = model_name.split("/")[-1].lower()
        possible_paths = [
            Path("../src/onnx/onnx_models/llm") / model_basename / "model.onnx",
            Path("../src/onnx/onnx_models/llm") / model_basename / "decoder_model.onnx",
            Path("../src/onnx/onnx_models/llm") / model_basename / f"{model_basename}.onnx",
        ]
        for path in possible_paths:
            if path.exists():
                return path
        # 직접 경로로 시도
        if Path(model_name).exists():
            return Path(model_name)
    
    return None

def main():
    parser = argparse.ArgumentParser(
        description="ONNX 모델 메모리 사용량 분석",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
사용 예시:
  # CV 모델 분석
  python onnx_memory_analyzer.py -model_type cv -model_name microsoft_resnet_50
  
  # LLM 모델 분석
  python onnx_memory_analyzer.py -model_type llm -model_name Qwen/Qwen3-0.6B
  
  # 직접 경로 지정
  python onnx_memory_analyzer.py -model_type cv -model_name ./path/to/model.onnx
        """
    )
    parser.add_argument(
        "-model_type",
        type=str,
        required=True,
        choices=["cv", "llm"],
        help="모델 타입 선택: cv (컴퓨터 비전) 또는 llm (언어 모델)",
    )
    parser.add_argument(
        "-model_name",
        type=str,
        required=True,
        help="모델 이름 또는 경로 (cv: microsoft_resnet_50 등 / llm: Qwen/Qwen3-0.6B 등)",
    )
    parser.add_argument(
        "-batch_size",
        type=int,
        default=1,
        help="배치 크기 (기본값: 1)",
    )
    parser.add_argument(
        "-img_height",
        type=int,
        default=224,
        help="이미지 높이 (CV 모델용, 기본값: 224)",
    )
    parser.add_argument(
        "-img_width",
        type=int,
        default=224,
        help="이미지 너비 (CV 모델용, 기본값: 224)",
    )
    parser.add_argument(
        "-seq_len",
        type=int,
        default=1024,
        help="시퀀스 길이 (LLM 모델용, 기본값: 1024)",
    )
    
    args = parser.parse_args()
    
    onnx_path = find_onnx_model_path(args.model_type, args.model_name)
    
    if onnx_path is None:
        print(f"❌ ONNX 모델을 찾을 수 없습니다: {args.model_name}")
        return 1
    
    onnx_path_absolute = onnx_path.resolve()
    
    try:
        model = onnx.load(str(onnx_path_absolute))
        if args.model_type == "cv":
            result = analyze_cv_model(
                model=model,
                onnx_path=str(onnx_path_absolute),
                batch_size=args.batch_size,
                img_height=args.img_height,
                img_width=args.img_width,
                channels=3,
                bytes_per_elem=4
            )
            
            print("="*60)
            print("CV 모델 메모리 사용량 분석 결과")
            print("="*60)
            print(f"   모델 가중치:        {result['weight_memory_mb']:8.2f} MB")
            print(f"   입력 메모리:        {result['input_memory_mb']:8.2f} MB")
            print(f"   출력 메모리:        {result['output_memory_mb']:8.2f} MB")
            print(f"   Activation 버퍼:    {result['activation_buffer_mb']:8.2f} MB")
            print(f"   " + "-" * 60)
            print(f"   총 메모리:          {result['total_memory_mb']:8.2f} MB")
            print(f"   Peak Active Tensors: {result['peak_active_tensors']}")
            print(f"   Intermediate Tensors: {result['total_intermediate_tensors']}")
            print("="*60)
            
        elif args.model_type == "llm":
            result = analyze_llm_model(
                model=model,
                onnx_path=str(onnx_path_absolute),
                batch_size=args.batch_size,
                seq_len=args.seq_len,
                bytes_per_elem=4
            )
            
            print("="*60)
            print("LLM 모델 메모리 사용량 분석 결과")
            print("="*60)
            print(f"   모델 가중치:        {result['weight_memory_gb']:8.2f} GB ")
            print(f"   입력 텐서:          {result['input_memory_mb']:8.2f} MB")
            print(f"   출력 텐서:          {result['output_memory_mb']:8.2f} MB")
            print(f"   KV cache:           {result['kv_cache_gb']:8.2f} GB")
            print(f"   " + "-" * 60)
            print(f"   총 메모리:          {result['total_memory_gb']:8.2f} GB")
            print(f"   Hidden Dim:         {result['hidden_dim']}")
            print(f"   Num Layers:         {result['num_layers']}")
            print(f"   Total Nodes:        {result['total_nodes']}")
            print("="*60)
        
        return 0
        
    except Exception as e:
        print(f"\n❌ 분석 실패: {e}")
        import traceback
        traceback.print_exc()
        return 1

if __name__ == "__main__":
    exit(main())

