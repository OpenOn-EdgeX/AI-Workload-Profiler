#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONNX model memory usage and FLOPs analysis tool
Supports both CV and LLM models
"""

import struct
import hashlib
import json
import math
import os
import shutil
import onnx
import numpy as np 
import re 
from pathlib import Path 
from collections import defaultdict 
from typing import Any ,Dict ,List ,Set ,Tuple ,Optional 

MB_CONVERSION_FACTOR =1024 **2
GB_CONVERSION_FACTOR =1024 **3
DEFAULT_DTYPE_SIZE =4

# Tensor-core execution model for Conv, calibrated against Nsight Compute
# (tensor-core path, bf16) on 5 torchvision CV models on L40S. cuDNN's implicit-GEMM
# kernel pads the Conv-as-GEMM dims -- contraction K=(C_in/groups)*kh*kw and output
# channels M=C_out -- up to its tile granularity, so grouped/depthwise/1x1 convs
# (small K) and narrow layers (small C_out, e.g. squeezenet's 16/32/48-channel
# squeeze/expand convs) run far more MMA work than the ideal formula counts.
# CONV_TENSOR_CORE_OVERHEAD is the residual multiplier after K/M-padding, fit so the
# 7 README CV models land within +-9% of their ncu-measured FLOPs (see
# outputs/measurements/results.json). Depthwise convs are not on this path (CUDA cores).
CONV_TENSOR_CORE_K_TILE =64
CONV_TENSOR_CORE_M_TILE =16
CONV_TENSOR_CORE_OVERHEAD =1.21

# Tensor-core GEMM tiles pad the output dims (M rows, N cols) of a MatMul. ViT's 197 tokens run
# as 256 rows/cols (ncu: vit_b_16 49.1 GFLOPs vs 35.3 unpadded, 46.1 with 64-padding). Applied to
# CV graphs only: LLM shapes at the calibrated lengths are already tile multiples, and small-M
# LLM GEMMs (decode) run as GEMV kernels without the padding.
MATMUL_TILE =64


def _matmul_tile_pad (x :int )->int :
    return math .ceil (x /MATMUL_TILE )*MATMUL_TILE

# GPU peak-memory execution model, calibrated against torch.cuda.max_memory_allocated
# (bf16, one forward, L40S). CV: cuDNN runs bf16 convs in NHWC, so every conv layer
# holds an extra channels-last copy of its activations alongside the NCHW tensors
# (CV_ACTIVATION_LAYOUT_FACTOR on the liveness peak); on top of that the caching
# allocator holds cuDNN workspace + cuBLAS handles, a near-constant residual
# (GPU_RUNTIME_MARGIN). LLM margin is the same residual for attention/matmul
# workspaces. Fit on 5 CV + 5 LLM reference models (outputs/measurements/results.json).
CV_ACTIVATION_LAYOUT_FACTOR =1.5
CV_GPU_RUNTIME_MARGIN_MB =7.0
LLM_GPU_RUNTIME_MARGIN_MB =8.0

DTYPE_SIZE_MAP :Dict [str ,int ]={
'FLOAT':4 ,
'FLOAT16':2 ,
'BFLOAT16':2 ,
'INT32':4 ,
'INT64':8 ,
'INT8':1 ,
'UINT8':1 ,
'DOUBLE':8 ,
}

FLOAT_LIKE_DTYPES :Set [str ]={
'FLOAT',
'FLOAT16',
'BFLOAT16',
'DOUBLE',
}


def _project_root_dir ()->Path :

    return Path (__file__ ).resolve ().parents [2 ]


def _onnx_models_root ()->Path :
    """
    Shared ONNX output directory for both Python and C entrypoints.
    Default: <project_root>/outputs/gpu_artifacts
    Override with ONEDGEX_ONNX_MODELS_DIR if needed.
    """
    root =Path (os .environ .get ("ONEDGEX_ONNX_MODELS_DIR",_project_root_dir ()/"outputs"/"gpu_artifacts"))
    root .mkdir (parents =True ,exist_ok =True )
    return root 


def _runtime_cache_root ()->Path :
    """
    Runtime cache root for this analyzer.
    Override with ONEDGEX_CACHE_DIR if needed.
    """
    cache_root =Path (os .environ .get ("ONEDGEX_CACHE_DIR",Path .home ()/".cache"/"onedgex_onnx"))
    cache_root .mkdir (parents =True ,exist_ok =True )
    return cache_root 


def _temp_export_dir (model_kind :str ,model_basename :str )->Path :
    safe_name =re .sub (r"[^a-zA-Z0-9._-]+","_",model_basename .lower ())
    path =_runtime_cache_root ()/"tmp_exports"/model_kind /safe_name 
    path .mkdir (parents =True ,exist_ok =True )
    return path 


def _find_exported_onnx (export_dir :Path )->Optional [Path ]:
    preferred =[
    export_dir /"model.onnx",
    export_dir /"decoder_model.onnx",
    ]
    for path in preferred :
        if path .exists ():
            return path 
    for path in sorted (export_dir .rglob ("*.onnx")):
        if path .exists ():
            return path 
    return None 


def _is_loadable_onnx (onnx_path :Path )->bool :
    """
    Check whether ONNX file and its external data are accessible.
    """
    if not onnx_path .exists ():
        return False 
    try :
    
        model =onnx .load (str (onnx_path ),load_external_data =False )
        for rel_loc in _get_external_data_locations_from_model (model ):
            rel =Path (rel_loc )
            if rel .is_absolute ():
                continue 
            if not (onnx_path .parent /rel ).exists ():
                return False 
        return True 
    except Exception :
        return False 


def _get_external_data_locations_from_model (model :onnx .ModelProto )->Set [str ]:
    locations :Set [str ]=set ()
    for tensor in model .graph .initializer :
        if tensor .data_location !=onnx .TensorProto .EXTERNAL :
            continue 
        for kv in tensor .external_data :
            if kv .key =="location"and kv .value :
                locations .add (kv .value )
    return locations 


def _get_external_data_locations (onnx_path :Path )->Set [str ]:
    """
    Read external tensor file locations referenced by the ONNX graph.
    """
    locations :Set [str ]=set ()
    try :
        model =onnx .load (str (onnx_path ),load_external_data =False )
    except Exception :
        return locations 

    return _get_external_data_locations_from_model (model )


def _copy_onnx_artifacts (src_onnx :Path ,dst_dir :Path )->Path :
    """
    Copy ONNX file and sibling external-data sidecars (e.g., model.onnx_data).
    """
    dst_dir .mkdir (parents =True ,exist_ok =True )
    dst_onnx =dst_dir /src_onnx .name 
    shutil .copy2 (src_onnx ,dst_onnx )

    external_locations =_get_external_data_locations (src_onnx )
    for location in sorted (external_locations ):
        rel =Path (location )
        if rel .is_absolute ():
            continue 
        src_external =src_onnx .parent /rel 
        dst_external =dst_dir /rel 
        if not src_external .exists ():
            continue 
        dst_external .parent .mkdir (parents =True ,exist_ok =True )
        shutil .copy2 (src_external ,dst_external )

        
    for sibling in src_onnx .parent .iterdir ():
        if not sibling .is_file ():
            continue 
        if sibling .name .startswith (f"{src_onnx .name }_")or sibling .name .startswith (f"{src_onnx .stem }.onnx_"):
            shutil .copy2 (sibling ,dst_dir /sibling .name )

    if not _is_loadable_onnx (dst_onnx ):
        raise FileNotFoundError (f"Copied ONNX is incomplete: {dst_onnx }")
    return dst_onnx 


def _analysis_cache_dir ()->Path :
    cache_dir =_runtime_cache_root ()/"analysis_cache"
    cache_dir .mkdir (parents =True ,exist_ok =True )
    return cache_dir 


def _analysis_cache_key (payload :Dict )->str :
    data =json .dumps (payload ,sort_keys =True ,separators =(",",":"),ensure_ascii =True )
    return hashlib .sha256 (data .encode ("utf-8")).hexdigest ()


def _load_analysis_cache (cache_key :str )->Optional [Dict ]:
    cache_path =_analysis_cache_dir ()/f"{cache_key }.json"
    if not cache_path .exists ():
        return None 
    try :
        with cache_path .open ("r",encoding ="utf-8")as fp :
            return json .load (fp )
    except Exception :
        return None 


def _save_analysis_cache (cache_key :str ,payload :Dict )->None :
    cache_path =_analysis_cache_dir ()/f"{cache_key }.json"
    try :
        with cache_path .open ("w",encoding ="utf-8")as fp :
            json .dump (payload ,fp ,ensure_ascii =True )
    except Exception :
        return None 


def _get_initializer_ints (model :onnx .ModelProto ,name :str )->Optional [List [int ]]:
    """Return initializer values as a list of ints (for Reshape shape tensors etc.)."""
    for init in model .graph .initializer :
        if init .name !=name :
            continue 
        if init .int64_data :
            return [int (x )for x in init .int64_data ]
        if init .int32_data :
            return [int (x )for x in init .int32_data ]
        try :
            if init .raw_data :
                if init .data_type ==onnx .TensorProto .INT64 :
                    arr =np .frombuffer (init .raw_data ,dtype =np .int64 )
                    return [int (x )for x in arr .tolist ()]
                if init .data_type ==onnx .TensorProto .INT32 :
                    arr =np .frombuffer (init .raw_data ,dtype =np .int32 )
                    return [int (x )for x in arr .tolist ()]
        except Exception :
            return None 
    return None 


def _propagate_tensor_shapes_basic (model :onnx .ModelProto ,tensor_shapes :Dict [str ,List [int ]])->Dict [str ,List [int ]]:
    """
    Basic shape propagation for ONNX graphs (no execution).
    Intended as a fallback for SD3/3.5 transformer graphs where value_info may be incomplete,
    to avoid FLOPs=0 due to missing MatMul/Gemm input shapes.
    """
    initializer_names ={init .name for init in model .graph .initializer }

    def _broadcast (a :Optional [List [int ]],b :Optional [List [int ]])->Optional [List [int ]]:
        if not a :
            return b 
        if not b :
            return a 
        return broadcast_shapes (a ,b )

    def _set_shape (name :str ,shape :Optional [List [int ]])->bool :
        if not name or not shape :
            return False 
        cur =tensor_shapes .get (name )
        if cur !=shape :
            tensor_shapes [name ]=shape 
            return True 
        return False 

    max_iterations =10 
    for _ in range (max_iterations ):
        changed =False 
        for node in model .graph .node :
            op =node .op_type 

            in0 =tensor_shapes .get (node .input [0 ])if len (node .input )>0 else None 
            in1 =tensor_shapes .get (node .input [1 ])if len (node .input )>1 else None 

            if op in {"Add","Sub","Mul","Div","And","Or","Xor","Equal","Greater","Less"}:
                out_shape =_broadcast (in0 ,in1 )
                if out_shape :
                    for out in node .output :
                        changed |=_set_shape (out ,out_shape )
                continue 

            if op in {"Cast","Softmax","Sqrt","Exp","Log","Pow","Sigmoid","Tanh","Relu",
            "Gelu","Neg","Abs","Erf","Reciprocal","Sin","Cos",
            "ReduceMean","LayerNormalization","BatchNormalization",
            "InstanceNormalization","GroupNormalization","Identity"}and in0 :
                for out in node .output :
                    changed |=_set_shape (out ,list (in0 ))
                continue 

            if op =="Transpose"and in0 :
                perm =None 
                for attr in node .attribute :
                    if attr .name =="perm"and attr .ints :
                        perm =list (attr .ints )
                        break 
                out_shape =[in0 [i ]for i in perm ]if perm and len (perm )==len (in0 )else list (in0 )
                for out in node .output :
                    changed |=_set_shape (out ,out_shape )
                continue 

            if op in {"Squeeze","Unsqueeze"}and in0 :
                for out in node .output :
                    changed |=_set_shape (out ,list (in0 ))
                continue 

            if op =="Concat":
                axis =0 
                for attr in node .attribute :
                    if attr .name =="axis":
                        axis =int (attr .i )
                base =None 
                total =None 
                for inp in node .input :
                    s =tensor_shapes .get (inp )
                    if not s :
                        continue 
                    if base is None :
                        base =list (s )
                        total =s [axis ]if 0 <=axis <len (s )else None 
                    elif base is not None and 0 <=axis <len (s )and total is not None :
                        total +=s [axis ]
                if base is not None and total is not None and 0 <=axis <len (base ):
                    base [axis ]=total 
                    for out in node .output :
                        changed |=_set_shape (out ,base )
                continue 

            if op in {"Slice","Split","Expand","Flatten"}and in0 :
                for out in node .output :
                    changed |=_set_shape (out ,list (in0 ))
                continue 

            if op =="Reshape"and in0 and len (node .input )>1 :
                shape_vec =None 
                if node .input [1 ]in initializer_names :
                    shape_vec =_get_initializer_ints (model ,node .input [1 ])
                if shape_vec :
                    new_shape :List [int ]=[]
                    known =1 
                    minus_one_idx =None 
                    for i ,d in enumerate (shape_vec ):
                        d =int (d )
                        if d ==0 :
                            d =int (in0 [i ])if i <len (in0 )else 1 
                        if d ==-1 :
                            minus_one_idx =i 
                            new_shape .append (1 )
                        else :
                            new_shape .append (max (1 ,d ))
                            known *=max (1 ,d )
                    if minus_one_idx is not None :
                        total =1 
                        for d in in0 :
                            total *=int (d )if int (d )>0 else 1 
                        if known >0 :
                            new_shape [minus_one_idx ]=max (1 ,total //known )
                    for out in node .output :
                        changed |=_set_shape (out ,new_shape )
                else :
                
                    if len (in0 )==4 :
                        b ,c ,h ,w =in0 
                        out_shape =[b ,max (1 ,h *w ),c ]
                    else :
                        out_shape =list (in0 )
                    for out in node .output :
                        changed |=_set_shape (out ,out_shape )
                continue 

            if op =="MatMul"and in0 and in1 and len (in0 )>=2 and len (in1 )>=2 :
                batch =_broadcast (in0 [:-2 ],in1 [:-2 ])or []
                out_shape =list (batch )+[in0 [-2 ],in1 [-1 ]]
                for out in node .output :
                    changed |=_set_shape (out ,out_shape )
                continue 

            if op =="Gemm"and in0 and in1 :
                M =in0 [-2 ]if len (in0 )>=2 else 1 
                N =in1 [-1 ]if len (in1 )>=2 else (in1 [0 ]if len (in1 )==1 else 1 )
                out_shape =list (in0 [:-2 ])+[M ,N ]if len (in0 )>=2 else [M ,N ]
                for out in node .output :
                    changed |=_set_shape (out ,out_shape )
                continue 

            if op =="Conv"and in0 and in1 and len (in0 )>=4 and len (in1 )>=4 :
            
                batch =in0 [0 ]
                c_out =in1 [0 ]
                k_h =in1 [2 ]
                k_w =in1 [3 ]if len (in1 )>3 else 1 
                h_in =in0 [2 ]
                w_in =in0 [3 ]

                strides =[1 ,1 ]
                pads =[0 ,0 ,0 ,0 ]
                dilations =[1 ,1 ]

                for attr in node .attribute :
                    if attr .name =="strides":
                        strides =list (attr .ints )if attr .ints else [1 ,1 ]
                    elif attr .name =="pads":
                        pads =list (attr .ints )if attr .ints else [0 ,0 ,0 ,0 ]
                    elif attr .name =="dilations":
                        dilations =list (attr .ints )if attr .ints else [1 ,1 ]

                stride_h =strides [0 ]if len (strides )>0 else 1 
                stride_w =strides [1 ]if len (strides )>1 else stride_h 
                pad_h =pads [0 ]+pads [2 ]if len (pads )>=4 else (pads [0 ]*2 if pads else 0 )
                pad_w =pads [1 ]+pads [3 ]if len (pads )>=4 else (pads [1 ]*2 if len (pads )>1 else pad_h )
                dilation_h =dilations [0 ]if len (dilations )>0 else 1 
                dilation_w =dilations [1 ]if len (dilations )>1 else dilation_h 

                import math 
                h_out =math .floor ((h_in +pad_h -dilation_h *(k_h -1 )-1 )/stride_h )+1 
                w_out =math .floor ((w_in +pad_w -dilation_w *(k_w -1 )-1 )/stride_w )+1 
                out_shape =[batch ,c_out ,h_out ,w_out ]
                for out in node .output :
                    changed |=_set_shape (out ,out_shape )
                continue 

        if not changed :
            break 

    return tensor_shapes 


def normalize_dtype_hint (dtype :Optional [str ])->str :
    if dtype is None :
        return "auto"
    key =str (dtype ).strip ().lower ()
    if key not in {"auto","fp16","bf16","fp32"}:
        raise ValueError (f"Unsupported dtype: {dtype }. Choose from auto|fp16|bf16|fp32.")
    return key 


def dtype_hint_to_bytes (dtype :str )->Optional [int ]:
    key =normalize_dtype_hint (dtype )
    if key in {"fp16","bf16"}:
        return 2 
    if key =="fp32":
        return 4 
    return None 


def get_dtype_size (
dtype :str ,
fallback_bytes :int =DEFAULT_DTYPE_SIZE ,
float_dtype_size_override :Optional [int ]=None ,
)->int :
    if float_dtype_size_override is not None and dtype in FLOAT_LIKE_DTYPES :
        return int (float_dtype_size_override )
    return DTYPE_SIZE_MAP .get (dtype ,fallback_bytes )


def get_tensor_size (
shape :List [int ],
dtype :str ,
fallback_bytes :int =DEFAULT_DTYPE_SIZE ,
float_dtype_size_override :Optional [int ]=None ,
)->int :
    """Calculate tensor memory size in bytes"""
    if not shape :
        return 0 
    total_elements =1 
    for dim in shape :
        if isinstance (dim ,(int ,np .integer ))and dim >0 :
            total_elements *=dim 
    bytes_per_element =get_dtype_size (
    dtype =dtype ,
    fallback_bytes =fallback_bytes ,
    float_dtype_size_override =float_dtype_size_override ,
    )
    return total_elements *bytes_per_element 

def broadcast_shapes (shape1 :List [int ],shape2 :List [int ])->List [int ]:
    """Combine two shapes following broadcasting rules"""
    if not shape1 :
        return shape2 
    if not shape2 :
        return shape1 

    max_len =max (len (shape1 ),len (shape2 ))
    s1 =[1 ]*(max_len -len (shape1 ))+list (shape1 )
    s2 =[1 ]*(max_len -len (shape2 ))+list (shape2 )

    result =[]
    for d1 ,d2 in zip (s1 ,s2 ):
        if d1 ==d2 :
            result .append (d1 )
        elif d1 ==1 :
            result .append (d2 )
        elif d2 ==1 :
            result .append (d1 )
        else :
            result .append (max (d1 ,d2 ))

    return result 

def build_tensor_shapes (model :onnx .ModelProto ,batch_size :int =1 ,seq_len :int =1024 ,
img_height :int =224 ,img_width :int =224 ,channels :int =3 ,
latent_height :int =128 ,latent_width :int =128 ,hidden_size :int =2048 ,
model_type :str ="llm")->Dict [str ,List [int ]]:
    """Build dictionary tracking all tensor shapes in the model"""
    tensor_shapes ={}
    audio_seq_len =4 if model_type =="text-to-audio"else None 

    if model_type =="llm":
    
        hidden_dim =0 
        num_heads =0 
        for init in model .graph .initializer :
            name_lower =init .name .lower ()
            if (
            ('embed_tokens.weight'in name_lower or 'wte.weight'in name_lower or 'word_embeddings'in name_lower )
            and len (init .dims )==2 
            ):
                hidden_dim =int (init .dims [1 ])
                num_heads =max (hidden_dim //128 ,8 )
                break 
            elif len (init .dims )==2 and init .dims [0 ]==1024 :
            
                hidden_dim =int (init .dims [1 ])
                num_heads =max (hidden_dim //128 ,8 )

        if num_heads ==0 :
            num_heads =8 
            hidden_dim =1024 
    else :
        hidden_dim =0 
        num_heads =0 

        
    for init in model .graph .initializer :
        tensor_shapes [init .name ]=list (init .dims )

        
    for input_tensor in model .graph .input :
        if input_tensor .name not in tensor_shapes :
            shape =[]
            input_name_lower =input_tensor .name .lower ()

            for i ,dim in enumerate (input_tensor .type .tensor_type .shape .dim ):
                if dim .dim_value >0 :
                    shape .append (dim .dim_value )
                elif dim .dim_param :
                    if model_type =="llm":
                        if 'batch'in dim .dim_param .lower ():
                            shape .append (batch_size )
                        else :
                            shape .append (seq_len )
                    elif model_type =="text-to-audio":
                        if 'decoder_input_ids'in input_name_lower :
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (audio_seq_len )
                            elif i ==2 :
                                shape .append (4 )
                            else :
                                shape .append (1 )
                        elif 'audio'in input_name_lower or 'audio_outputs'in input_name_lower :
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (audio_seq_len )
                            else :
                                shape .append (1 )
                        else :
                            shape .append (batch_size if i ==0 else seq_len )
                    elif model_type =="diffusion":

                        if 'sample'in input_name_lower or 'latent'in input_name_lower :
                        
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (4 )
                            elif i ==2 :
                                shape .append (latent_height )
                            elif i ==3 :
                                shape .append (latent_width )
                            else :
                                shape .append (1 )
                        elif 'timestep'in input_name_lower :
                        
                            shape .append (batch_size )
                        elif 'encoder_hidden_states'in input_name_lower or 'text_embeddings'in input_name_lower :
                        
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (seq_len )
                            elif i ==2 :
                                shape .append (hidden_size )
                            else :
                                shape .append (1 )
                        else :
                            shape .append (batch_size if i ==0 else 1 )
                    else :
                        if i ==0 :
                            shape .append (batch_size )
                        elif i ==1 :
                            shape .append (channels )
                        elif i ==2 :
                            shape .append (img_height )
                        elif i ==3 :
                            shape .append (img_width )
                        else :
                            shape .append (1 )
                else :
                    if model_type =="llm":
                        shape .append (batch_size if i ==0 else seq_len )
                    elif model_type =="text-to-audio":
                        if 'decoder_input_ids'in input_name_lower :
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (audio_seq_len )
                            elif i ==2 :
                                shape .append (4 )
                            else :
                                shape .append (1 )
                        elif 'audio'in input_name_lower or 'audio_outputs'in input_name_lower :
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (audio_seq_len )
                            else :
                                shape .append (1 )
                        else :
                            shape .append (batch_size if i ==0 else seq_len )
                    elif model_type =="diffusion":

                        if 'sample'in input_name_lower or 'latent'in input_name_lower :
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (4 )
                            elif i ==2 :
                                shape .append (latent_height )
                            elif i ==3 :
                                shape .append (latent_width )
                            else :
                                shape .append (1 )
                        elif 'timestep'in input_name_lower :
                            shape .append (batch_size )
                        elif 'encoder_hidden_states'in input_name_lower or 'text_embeddings'in input_name_lower :
                            if i ==0 :
                                shape .append (batch_size )
                            elif i ==1 :
                                shape .append (seq_len )
                            elif i ==2 :
                                shape .append (hidden_size )
                            else :
                                shape .append (1 )
                        else :
                            shape .append (batch_size if i ==0 else 1 )
                    else :
                        if i ==0 :
                            shape .append (batch_size )
                        elif i ==1 :
                            shape .append (channels )
                        elif i ==2 :
                            shape .append (img_height )
                        elif i ==3 :
                            shape .append (img_width )
                        else :
                            shape .append (1 )
            tensor_shapes [input_tensor .name ]=shape 

            
    max_iterations =15 
    for iteration in range (max_iterations ):
        prev_count =len (tensor_shapes )

        for node in model .graph .node :
            try :
                if node .op_type =='Gather':
                    data_shape =tensor_shapes .get (node .input [0 ])
                    if data_shape and len (node .input )>1 :
                        indices_shape =tensor_shapes .get (node .input [1 ])
                        if indices_shape :
                            output_shape =indices_shape +data_shape [1 :]
                        else :
                            output_shape =data_shape [1 :]if len (data_shape )>1 else data_shape 
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type =='MatMul':
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    input1_shape =tensor_shapes .get (node .input [1 ])

                    if input0_shape and input1_shape and len (input0_shape )>=2 and len (input1_shape )>=2 :
                        output_shape =input0_shape [:-1 ]+[input1_shape [-1 ]]
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type =='Gemm':
                
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    input1_shape =tensor_shapes .get (node .input [1 ])

                    if input0_shape and input1_shape :
                    
                        if len (input0_shape )>=2 and len (input1_shape )>=2 :
                            output_shape =input0_shape [:-1 ]+[input1_shape [-1 ]]
                        elif len (input0_shape )==2 and len (input1_shape )==2 :
                            output_shape =[input0_shape [0 ],input1_shape [1 ]]
                        else :
                            output_shape =input0_shape 

                            
                        if len (node .input )>2 :
                            input2_shape =tensor_shapes .get (node .input [2 ])
                            if input2_shape :
                                output_shape =broadcast_shapes (output_shape ,input2_shape )

                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type in ['Add','Sub','Mul','Div','Mod','And','Or','Xor']:
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    input1_shape =tensor_shapes .get (node .input [1 ])if len (node .input )>1 else None 

                    if input0_shape and input1_shape :
                        output_shape =broadcast_shapes (input0_shape ,input1_shape )
                    elif input0_shape :
                        output_shape =input0_shape 
                    else :
                        output_shape =input1_shape 

                    if output_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type =='Cast':
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input0_shape 

                elif node .op_type =='Transpose':
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        perm =None 
                        for attr in node .attribute :
                            if attr .name =='perm':
                                perm =list (attr .ints )

                        if perm and len (perm )==len (input0_shape ):
                            output_shape =[input0_shape [i ]for i in perm ]
                        else :
                            output_shape =input0_shape [::-1 ]if len (input0_shape )==2 else input0_shape 

                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type =='Reshape':
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape and len (node .input )>1 :
                        shape_tensor_name =node .input [1 ]
                        new_shape =None 
                        for init in model .graph .initializer :
                            if init .name ==shape_tensor_name :
                                if init .data_type ==onnx .TensorProto .INT64 :
                                    shape_data =list (init .int64_data )if init .int64_data else [struct .unpack ('<q',init .raw_data [i :i +8 ])[0 ]
                                    for i in range (0 ,len (init .raw_data ),8 )]

                                    total_elements =1 
                                    for d in input0_shape :
                                        total_elements *=d 

                                    new_shape =[]
                                    unknown_idx =-1 
                                    known_elements =1 
                                    for i ,s in enumerate (shape_data ):
                                        if s ==-1 :
                                            unknown_idx =i 
                                            new_shape .append (-1 )
                                        elif s ==0 :
                                            new_shape .append (input0_shape [i ]if i <len (input0_shape )else (batch_size if model_type =="llm"else img_height ))
                                            known_elements *=new_shape [-1 ]
                                        else :
                                            new_shape .append (int (s ))
                                            known_elements *=int (s )

                                    if unknown_idx >=0 and known_elements >0 :
                                        new_shape [unknown_idx ]=total_elements //known_elements 
                                break 

                        if new_shape :
                            for output_name in node .output :
                                tensor_shapes [output_name ]=new_shape 
                        else :
                            for output_name in node .output :
                                tensor_shapes [output_name ]=input0_shape 

                elif node .op_type in ['Softmax','Sqrt','Exp','Log','Pow','Sigmoid','Tanh',
                'Relu','Gelu','Neg','Abs','Erf','Reciprocal','Sin','Cos',
                'HardSwish','HardSigmoid','HardTanh','Clip','Elu','Selu',
                'LeakyRelu','PRelu','Softplus','Mish','Swish','Sign',
                'Floor','Ceil','Round','Not','LogSoftmax']:
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input0_shape 

                elif node .op_type =='ReduceMean':
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input0_shape 

                elif node .op_type =='LayerNormalization':
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input0_shape 

                elif node .op_type in ['BatchNormalization','InstanceNormalization','GroupNormalization']:
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input0_shape 

                elif node .op_type in ['Unsqueeze','Squeeze']:
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input0_shape 

                elif node .op_type =='Concat':
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        axis =0 
                        for attr in node .attribute :
                            if attr .name =='axis':
                                axis =attr .i 

                        output_shape =list (input0_shape )
                        if 0 <=axis <len (output_shape ):
                            total_size =output_shape [axis ]
                            for inp_name in node .input [1 :]:
                                inp_shape =tensor_shapes .get (inp_name )
                                if inp_shape and len (inp_shape )>axis :
                                    total_size +=inp_shape [axis ]
                            output_shape [axis ]=total_size 

                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type in ['Where','Equal','Greater','Less','Not','IsNaN','LessOrEqual']:
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if node .op_type =='Where'and len (node .input )>=3 :
                        input1_shape =tensor_shapes .get (node .input [1 ])
                        input2_shape =tensor_shapes .get (node .input [2 ])

                        if input0_shape and input1_shape and input2_shape :
                            output_shape =broadcast_shapes (input0_shape ,
                            broadcast_shapes (input1_shape ,input2_shape ))
                        elif input1_shape and input2_shape :
                            output_shape =broadcast_shapes (input1_shape ,input2_shape )
                        elif input1_shape :
                            output_shape =input1_shape 
                        elif input2_shape :
                            output_shape =input2_shape 
                        else :
                            output_shape =input0_shape 
                    else :
                        output_shape =input0_shape 

                    if output_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type in ['Slice','Split']:
                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input0_shape 

                elif node .op_type =='Flatten':

                    input0_shape =tensor_shapes .get (node .input [0 ])
                    if input0_shape :

                        axis =1
                        for attr in node .attribute :
                            if attr .name =='axis':
                                axis =int (attr .i )

                        rank =len (input0_shape )
                        if axis <0 :
                            axis +=rank
                        axis =max (0 ,min (axis ,rank ))

                        outer =1
                        for d in input0_shape [:axis ]:
                            outer *=int (d )if int (d )>0 else 1
                        inner =1
                        for d in input0_shape [axis :]:
                            inner *=int (d )if int (d )>0 else 1

                        for output_name in node .output :
                            tensor_shapes [output_name ]=[outer ,inner ]

                elif node .op_type =='Expand':
                    if len (node .input )>1 :
                        shape_tensor_name =node .input [1 ]
                        new_shape =tensor_shapes .get (shape_tensor_name )
                        if new_shape :
                            for output_name in node .output :
                                tensor_shapes [output_name ]=new_shape 
                        else :
                            input0_shape =tensor_shapes .get (node .input [0 ])
                            if input0_shape :
                                for output_name in node .output :
                                    tensor_shapes [output_name ]=input0_shape 
                    else :
                        input0_shape =tensor_shapes .get (node .input [0 ])
                        if input0_shape :
                            for output_name in node .output :
                                tensor_shapes [output_name ]=input0_shape 

                elif node .op_type =='Constant':
                    for attr in node .attribute :
                        if attr .name =='value':
                            tensor =attr .t 
                            shape =list (tensor .dims )
                            for output_name in node .output :
                                tensor_shapes [output_name ]=shape 

                elif node .op_type =='Shape':
                    input0_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
                    if input0_shape :
                        output_shape =[len (input0_shape )]
                    else :
                        output_shape =[1 ]

                    for output_name in node .output :
                        tensor_shapes [output_name ]=output_shape 

                elif node .op_type =='Size':
                    for output_name in node .output :
                        tensor_shapes [output_name ]=[]

                elif node .op_type =='Conv':

                    input_shape =tensor_shapes .get (node .input [0 ])
                    weight_shape =tensor_shapes .get (node .input [1 ])if len (node .input )>1 else None 

                    if input_shape and weight_shape and len (input_shape )>=4 and len (weight_shape )>=4 :
                        import math 

                        batch =input_shape [0 ]
                        C_out =weight_shape [0 ]
                        kernel_h =weight_shape [2 ]
                        kernel_w =weight_shape [3 ]
                        H_in =input_shape [2 ]
                        W_in =input_shape [3 ]


                        strides =[1 ,1 ]
                        pads =[0 ,0 ,0 ,0 ]
                        dilations =[1 ,1 ]

                        for attr in node .attribute :
                            if attr .name =='strides':
                                strides =list (attr .ints )if attr .ints else [1 ,1 ]
                            elif attr .name =='pads':
                                pads =list (attr .ints )if attr .ints else [0 ,0 ,0 ,0 ]
                            elif attr .name =='dilations':
                                dilations =list (attr .ints )if attr .ints else [1 ,1 ]

                        stride_h =strides [0 ]if len (strides )>0 else 1 
                        stride_w =strides [1 ]if len (strides )>1 else stride_h 
                        pad_h =pads [0 ]+pads [2 ]if len (pads )>=4 else (pads [0 ]*2 if pads else 0 )
                        pad_w =pads [1 ]+pads [3 ]if len (pads )>=4 else (pads [1 ]*2 if len (pads )>1 else pad_h )
                        dilation_h =dilations [0 ]if len (dilations )>0 else 1 
                        dilation_w =dilations [1 ]if len (dilations )>1 else dilation_h 


                        H_out =math .floor ((H_in +pad_h -dilation_h *(kernel_h -1 )-1 )/stride_h )+1 
                        W_out =math .floor ((W_in +pad_w -dilation_w *(kernel_w -1 )-1 )/stride_w )+1 

                        output_shape =[batch ,C_out ,H_out ,W_out ]
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

                elif node .op_type =='Resize':

                
                
                    input_shape =tensor_shapes .get (node .input [0 ])
                    if input_shape and len (input_shape )==4 :
                        output_shape =list (input_shape )

                        
                        scales =None 
                        sizes =None 

                        
                        if len (node .input )>=3 and node .input [2 ]:
                            scales_name =node .input [2 ]
                            for init in model .graph .initializer :
                                if init .name ==scales_name :
                                    if init .data_type ==onnx .TensorProto .FLOAT :
                                        scales =list (init .float_data )if init .float_data else [struct .unpack ('<f',init .raw_data [i :i +4 ])[0 ]
                                        for i in range (0 ,len (init .raw_data ),4 )]
                                    break 

                        if len (node .input )>=4 and node .input [3 ]:
                            sizes_name =node .input [3 ]
                            for init in model .graph .initializer :
                                if init .name ==sizes_name :
                                    if init .data_type ==onnx .TensorProto .INT64 :
                                        sizes =list (init .int64_data )if init .int64_data else [struct .unpack ('<q',init .raw_data [i :i +8 ])[0 ]
                                        for i in range (0 ,len (init .raw_data ),8 )]
                                    break 

                                    
                        if sizes and len (sizes )==4 :
                            output_shape =[int (s )for s in sizes ]
                        elif scales and len (scales )==4 :
                            output_shape =[int (input_shape [i ]*scales [i ])for i in range (4 )]

                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 
                    elif input_shape :
                    
                        for output_name in node .output :
                            tensor_shapes [output_name ]=input_shape 

                elif node .op_type in ['GlobalAveragePool','GlobalMaxPool']:

                    input_shape =tensor_shapes .get (node .input [0 ])
                    if input_shape and len (input_shape )>=4 :

                        output_shape =[input_shape [0 ],input_shape [1 ]]+[1 ]*(len (input_shape )-2 )
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape

                elif node .op_type =='AveragePool':

                    input_shape =tensor_shapes .get (node .input [0 ])

                    if input_shape and len (input_shape )>=4 :
                        import math

                        kernel_shape =[1 ,1 ]
                        strides =[1 ,1 ]
                        pads =[0 ,0 ,0 ,0 ]

                        for attr in node .attribute :
                            if attr .name =='kernel_shape':
                                kernel_shape =list (attr .ints )if attr .ints else [1 ,1 ]
                            elif attr .name =='strides':
                                strides =list (attr .ints )if attr .ints else [1 ,1 ]
                            elif attr .name =='pads':
                                pads =list (attr .ints )if attr .ints else [0 ,0 ,0 ,0 ]

                        kernel_h =kernel_shape [0 ]if len (kernel_shape )>0 else 1
                        kernel_w =kernel_shape [1 ]if len (kernel_shape )>1 else kernel_h
                        stride_h =strides [0 ]if len (strides )>0 else 1
                        stride_w =strides [1 ]if len (strides )>1 else stride_h
                        pad_h =pads [0 ]+pads [2 ]if len (pads )>=4 else (pads [0 ]*2 if pads else 0 )
                        pad_w =pads [1 ]+pads [3 ]if len (pads )>=4 else (pads [1 ]*2 if len (pads )>1 else pad_h )

                        H_out =math .floor ((input_shape [2 ]+pad_h -kernel_h )/stride_h )+1
                        W_out =math .floor ((input_shape [3 ]+pad_w -kernel_w )/stride_w )+1

                        output_shape =[input_shape [0 ],input_shape [1 ],H_out ,W_out ]
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape

                elif node .op_type =='MaxPool':

                    input_shape =tensor_shapes .get (node .input [0 ])

                    if input_shape and len (input_shape )>=4 :
                        import math 

                        batch =input_shape [0 ]
                        C =input_shape [1 ]
                        H_in =input_shape [2 ]
                        W_in =input_shape [3 ]


                        kernel_shape =[1 ,1 ]
                        strides =[1 ,1 ]
                        pads =[0 ,0 ,0 ,0 ]

                        for attr in node .attribute :
                            if attr .name =='kernel_shape':
                                kernel_shape =list (attr .ints )if attr .ints else [1 ,1 ]
                            elif attr .name =='strides':
                                strides =list (attr .ints )if attr .ints else [1 ,1 ]
                            elif attr .name =='pads':
                                pads =list (attr .ints )if attr .ints else [0 ,0 ,0 ,0 ]

                        kernel_h =kernel_shape [0 ]if len (kernel_shape )>0 else 1 
                        kernel_w =kernel_shape [1 ]if len (kernel_shape )>1 else kernel_h 
                        stride_h =strides [0 ]if len (strides )>0 else 1 
                        stride_w =strides [1 ]if len (strides )>1 else stride_h 
                        pad_h =pads [0 ]+pads [2 ]if len (pads )>=4 else (pads [0 ]*2 if pads else 0 )
                        pad_w =pads [1 ]+pads [3 ]if len (pads )>=4 else (pads [1 ]*2 if len (pads )>1 else pad_h )


                        H_out =math .floor ((H_in +pad_h -kernel_h )/stride_h )+1 
                        W_out =math .floor ((W_in +pad_w -kernel_w )/stride_w )+1 

                        output_shape =[batch ,C ,H_out ,W_out ]
                        for output_name in node .output :
                            tensor_shapes [output_name ]=output_shape 

            except Exception :
                pass 

        if len (tensor_shapes )==prev_count :
            break 

            
    if model_type =="text-to-audio":
        for name ,shape in list (tensor_shapes .items ()):
            if not shape or len (shape )<2 :
                continue 
            name_lower =name .lower ()
            if "decoder"in name_lower and "encoder"not in name_lower :
                new_shape =list (shape )
                if len (new_shape )>=1 and new_shape [0 ]!=batch_size :
                    new_shape [0 ]=batch_size 
                if len (new_shape )>=2 and "encoder_attn"not in name_lower :
                    if new_shape [1 ]!=audio_seq_len and new_shape [1 ]!=1 :
                        new_shape [1 ]=audio_seq_len 
                tensor_shapes [name ]=new_shape 

                
    if model_type =="llm"and hidden_dim >0 and num_heads >0 :
        head_dim =hidden_dim //num_heads if num_heads >0 else 128 
        for node in model .graph .node :
        
            if 'self_attn'in (node .name or '')and node .op_type =='MatMul':
                if len (node .input )>=2 :
                    inp0_name =node .input [0 ]
                    inp1_name =node .input [1 ]

                    
                    inp0_shape =tensor_shapes .get (inp0_name )
                    inp1_shape =tensor_shapes .get (inp1_name )

                    if not inp0_shape or len (inp0_shape )<2 :
                        tensor_shapes [inp0_name ]=[batch_size ,seq_len ,hidden_dim ]

                    if not inp1_shape or len (inp1_shape )<2 :
                        if 'Mul_9'in inp1_name or 'Transpose'in inp1_name :
                            tensor_shapes [inp1_name ]=[batch_size ,num_heads ,head_dim ,seq_len ]
                        else :
                            tensor_shapes [inp1_name ]=[batch_size ,seq_len ,hidden_dim ]

                    if node .output :
                        out_name =node .output [0 ]
                        if out_name not in tensor_shapes :
                            tensor_shapes [out_name ]=[batch_size ,num_heads ,seq_len ,seq_len ]

    return tensor_shapes 

def calculate_node_flops (node :onnx .NodeProto ,tensor_shapes :Dict [str ,List [int ]],
batch_size :int =1 ,seq_len :int =512 ,
initializer_names :Optional [Set [str ]]=None ,
matmul_weight_only :bool =False ,
model_type :str ="llm",
gpu_execution_model :bool =False )->Tuple [int ,bool ]:
    """Calculate FLOPs for an ONNX node

    gpu_execution_model=True applies the GPU (cuDNN/HF) execution corrections:
    tensor-core tile padding for Conv, and full-sequence logits for vocab-sized
    projections. Leave False for ideal graph FLOPs (e.g. NPU analysis).

    Returns:
        Tuple[int, bool]: (flops, is_supported)
    """
    op_type =node .op_type 
    flops =0 
    is_supported =True 

    def get_elements (shape :List [int ])->int :
        """Calculate total number of elements from shape"""
        if not shape :
            return 0 
        elements =1 
        for dim in shape :
            elements *=dim 
        return elements 

    try :
        if op_type =='MatMul'and len (node .input )>=2 :
            input0_shape =tensor_shapes .get (node .input [0 ])
            input1_shape =tensor_shapes .get (node .input [1 ])

            if input0_shape and input1_shape and len (input0_shape )>=2 and len (input1_shape )>=2 :
            
            
            
                node_name =(node .name or "").lower ()
                if (
                model_type in ("llm","diffusion")
                and "attn"in node_name 
                and len (input0_shape )==3 
                and len (input1_shape )==3 
                and input0_shape [0 ]==input1_shape [0 ]
                and input0_shape [1 ]==input1_shape [1 ]
                and input0_shape [2 ]==input1_shape [2 ]
                ):
                    b =input0_shape [0 ]
                    s =input0_shape [1 ]
                    d =input0_shape [2 ]
                    
                    
                    h =d 
                    if model_type =="llm"and d %3 ==0 :
                        h =d //3 
                    flops =2 *b *s *s *h 
                    return flops ,True 

                if matmul_weight_only and initializer_names is not None :
                    if node .input [0 ]not in initializer_names and node .input [1 ]not in initializer_names :
                        return 0 ,True

                # Weight (linear-projection) matmuls: take K and N from the 2D weight
                # initializer, which is exact, instead of trusting the propagated
                # activation shape (shape propagation can mis-size attention outputs,
                # e.g. qwen3 o_proj input is heads*head_dim=2048, not hidden=1024).
                # M = all leading dims of the activation, which propagation gets right.
                if (
                initializer_names is not None
                and node .input [1 ]in initializer_names
                and len (input1_shape )==2
                ):
                    K =input1_shape [0 ]
                    N =input1_shape [1 ]
                    M =1
                    for dim in input0_shape [:-1 ]:
                        M *=dim
                    # Vocab-sized projection (lm_head): many ONNX exports slice to the
                    # last token before lm_head, but the measured GPU forward computes
                    # logits for every position -- model the full-sequence projection.
                    if gpu_execution_model and model_type =="llm"and N >=32000 and M <batch_size *seq_len :
                        M =batch_size *seq_len
                    if gpu_execution_model and model_type =="cv":
                        M ,N =_matmul_tile_pad (M ),_matmul_tile_pad (N )
                    return 2 *M *K *N ,True

                batch_dims =1
                for dim in input0_shape [:-2 ]:
                    batch_dims *=dim

                M =input0_shape [-2 ]
                K =input0_shape [-1 ]
                N =input1_shape [-1 ]
                if gpu_execution_model and model_type =="cv":
                    M ,N =_matmul_tile_pad (M ),_matmul_tile_pad (N )
                flops =2 *batch_dims *M *K *N

        elif op_type =='Gemm' and len (node .input )>=2 :
            input0_shape =tensor_shapes .get (node .input [0 ])
            input1_shape =tensor_shapes .get (node .input [1 ])

            if input0_shape and input1_shape :
                M =input0_shape [-2 ]if len (input0_shape )>=2 else 1 
                K =input0_shape [-1 ]
                N =input1_shape [-1 ]if len (input1_shape )>=2 else input1_shape [0 ]

                batch_dims =1 
                for dim in input0_shape [:-2 ]:
                    batch_dims *=dim 

                    
                    
                    
                node_name =(node .name or "").lower ()
                if (
                model_type =="llm"
                and "attn"in node_name 
                and "c_proj"in node_name 
                and len (input1_shape )>=2 
                and K !=input1_shape [0 ]
                and K ==input1_shape [0 ]*3 
                ):
                    K =input1_shape [0 ]

                flops =2 *batch_dims *M *K *N 

        elif op_type =='Conv'and len (node .input )>=2 :
            input_shape =tensor_shapes .get (node .input [0 ])
            weight_shape =tensor_shapes .get (node .input [1 ])

            output_shape =tensor_shapes .get (node .output [0 ])if node .output else None 

            if input_shape and weight_shape and len (input_shape )>=3 and len (weight_shape )>=4 :
                batch =input_shape [0 ]
                C_in =weight_shape [1 ]
                C_out =weight_shape [0 ]
                kernel_h =weight_shape [2 ]
                kernel_w =weight_shape [3 ]if len (weight_shape )>3 else 1 


                if output_shape and len (output_shape )>=4 :
                    H_out =output_shape [2 ]
                    W_out =output_shape [3 ]
                else :

                    H_in =input_shape [2 ]
                    W_in =input_shape [3 ]if len (input_shape )>3 else 1 


                    strides =[1 ,1 ]
                    pads =[0 ,0 ,0 ,0 ]
                    dilations =[1 ,1 ]

                    for attr in node .attribute :
                        if attr .name =='strides':
                            strides =list (attr .ints )if attr .ints else [1 ,1 ]
                        elif attr .name =='pads':
                            pads =list (attr .ints )if attr .ints else [0 ,0 ,0 ,0 ]
                        elif attr .name =='dilations':
                            dilations =list (attr .ints )if attr .ints else [1 ,1 ]

                    stride_h =strides [0 ]if len (strides )>0 else 1 
                    stride_w =strides [1 ]if len (strides )>1 else stride_h 
                    pad_h =pads [0 ]+pads [2 ]if len (pads )>=4 else (pads [0 ]*2 if pads else 0 )
                    pad_w =pads [1 ]+pads [3 ]if len (pads )>=4 else (pads [1 ]*2 if len (pads )>1 else pad_h )
                    dilation_h =dilations [0 ]if len (dilations )>0 else 1 
                    dilation_w =dilations [1 ]if len (dilations )>1 else dilation_h 


                    H_out =math .floor ((H_in +pad_h -dilation_h *(kernel_h -1 )-1 )/stride_h )+1
                    W_out =math .floor ((W_in +pad_w -dilation_w *(kernel_w -1 )-1 )/stride_w )+1


                if gpu_execution_model and C_in ==1 and input_shape [1 ]>1 :
                    # depthwise: cuDNN/ATen run it on CUDA cores (fp32 FFMA), not as an
                    # implicit GEMM, so there is no K/M tile padding (ncu: mobilenet_v2's
                    # depthwise kernels are all FFMA, zero tensor-core ops)
                    flops =2 *batch *C_out *kernel_h *kernel_w *H_out *W_out 
                elif gpu_execution_model :
                    k_padded =math .ceil (C_in *kernel_h *kernel_w /CONV_TENSOR_CORE_K_TILE )*CONV_TENSOR_CORE_K_TILE
                    m_padded =math .ceil (C_out /CONV_TENSOR_CORE_M_TILE )*CONV_TENSOR_CORE_M_TILE
                    flops =int (2 *batch *m_padded *k_padded *H_out *W_out *CONV_TENSOR_CORE_OVERHEAD )
                else :
                    flops =2 *batch *C_out *C_in *kernel_h *kernel_w *H_out *W_out


        elif op_type in ['GlobalAveragePool','GlobalMaxPool']:

            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None
            if input_shape :

                flops =get_elements (input_shape )

        elif op_type =='AveragePool':

            output_shape =tensor_shapes .get (node .output [0 ])if node .output else None

            if output_shape and len (output_shape )>=4 :
                kernel_shape =[1 ,1 ]
                for attr in node .attribute :
                    if attr .name =='kernel_shape':
                        kernel_shape =list (attr .ints )if attr .ints else [1 ,1 ]

                kernel_h =kernel_shape [0 ]if len (kernel_shape )>0 else 1
                kernel_w =kernel_shape [1 ]if len (kernel_shape )>1 else kernel_h

                flops =get_elements (output_shape )*kernel_h *kernel_w

        elif op_type =='MaxPool':

            output_shape =tensor_shapes .get (node .output [0 ])if node .output else None 

            if output_shape and len (output_shape )>=4 :

                kernel_shape =[1 ,1 ]

                for attr in node .attribute :
                    if attr .name =='kernel_shape':
                        kernel_shape =list (attr .ints )if attr .ints else [1 ,1 ]

                kernel_h =kernel_shape [0 ]if len (kernel_shape )>0 else 1 
                kernel_w =kernel_shape [1 ]if len (kernel_shape )>1 else kernel_h 



                batch =output_shape [0 ]
                channels =output_shape [1 ]
                H_out =output_shape [2 ]
                W_out =output_shape [3 ]

                comparisons_per_pixel =kernel_h *kernel_w -1 
                flops =batch *channels *H_out *W_out *comparisons_per_pixel 

        elif op_type in ['Add','Sub','Mul','Div','Mod','And','Or','Xor','Equal',
        'Greater','Less','GreaterOrEqual','LessOrEqual']:
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =get_elements (input_shape )

        elif op_type in ['Relu','Tanh','Sigmoid','Gelu','Exp','Log','Sqrt',
        'Abs','Neg','Reciprocal','Sin','Cos','Tan',
        'Erf','Ceil','Floor','Round','Sign','Not',
        'Selu','Elu','LeakyRelu','PRelu','Softplus',
        'HardSwish','HardSigmoid','HardTanh','Clip','Mish','Swish']:
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =get_elements (input_shape )

        elif op_type =='Pow':
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =2 *get_elements (input_shape )

        elif op_type =='Softmax':
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =3 *get_elements (input_shape )

        elif op_type =='LayerNormalization':
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =5 *get_elements (input_shape )

        elif op_type =='InstanceNormalization':
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
            


                flops =5 *get_elements (input_shape )

        elif op_type in ['ReduceMean','ReduceSum','ReduceMax','ReduceMin']:
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =get_elements (input_shape )

        elif op_type =='Gather':
            data_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            indices_shape =tensor_shapes .get (node .input [1 ])if len (node .input )>1 else None 
            if data_shape and indices_shape :
                num_indices =get_elements (indices_shape )
                elements_per_index =data_shape [-1 ]if data_shape else 1 
                flops =num_indices *elements_per_index 

        elif op_type =='Transpose':
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =int (get_elements (input_shape )*0.1 )

        elif op_type in ['Reshape','Flatten','Squeeze','Unsqueeze','Identity']:
            flops =0 

        elif op_type in ['Concat','Split','Slice']:
            output_shape =tensor_shapes .get (node .output [0 ])if node .output else None 
            if output_shape :
                flops =int (get_elements (output_shape )*0.1 )

        elif op_type in ['Expand','Tile']:
            output_shape =tensor_shapes .get (node .output [0 ])if node .output else None 
            if output_shape :
                flops =int (get_elements (output_shape )*0.1 )

        elif op_type =='Where':
            output_shape =tensor_shapes .get (node .output [0 ])if node .output else None 
            if output_shape :
                flops =2 *get_elements (output_shape )

        elif op_type =='Cast':
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =int (get_elements (input_shape )*0.1 )

        elif op_type in ['Shape','Size','Constant','ConstantOfShape','Range']:
            flops =0 

        elif op_type in ['IsNaN','IsInf']:
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :
                flops =get_elements (input_shape )

        elif op_type in ['InstanceNormalization','BatchNormalization','GroupNormalization']:
            input_shape =tensor_shapes .get (node .input [0 ])if node .input else None 
            if input_shape :


                flops =4 *get_elements (input_shape )

        elif op_type =='Resize':
        
            output_shape =tensor_shapes .get (node .output [0 ])if node .output else None 
            if output_shape :
            
                flops =get_elements (output_shape )

        else :
        
            is_supported =False 

    except Exception :
        pass 

    return flops ,is_supported 

def calculate_total_flops (model :onnx .ModelProto ,batch_size :int =1 ,seq_len :int =1024 ,
img_height :int =224 ,img_width :int =224 ,channels :int =3 ,
latent_height :int =128 ,latent_width :int =128 ,hidden_size :int =2048 ,
model_type :str ="llm",
matmul_weight_only :bool =False ,
gpu_execution_model :bool =False )->Tuple [int ,Dict ]:
    """Calculate total FLOPs for an ONNX model

    Default: ideal graph FLOPs (pure op count from the graph, no hardware model).
    gpu_execution_model=True additionally models what a GPU actually executes
    (tensor-core tile padding for Conv, full-sequence logits / lm_head
    reconstruction for body-only LLM exports) -- use it when comparing against
    GPU hardware measurements (Nsight Compute).
    """


    input_names ={inp .name for inp in model .graph .input }
    is_sd3_transformer =(model_type =="diffusion"and "pooled_projections"in input_names )

    if is_sd3_transformer :
        try :
            import onnx .shape_inference 
            
            model_with_shapes =onnx .shape_inference .infer_shapes (model ,check_type =False ,strict_mode =False )
            
            if len (model_with_shapes .graph .node )==0 :
                model_with_shapes =model 
        except Exception :
            model_with_shapes =model 

        def _shape_from_vi (vi )->List [int ]:
            shape :List [int ]=[]
            for dim in vi .type .tensor_type .shape .dim :
                if dim .dim_value and dim .dim_value >0 :
                    shape .append (int (dim .dim_value ))
                elif dim .dim_param :
                    p =dim .dim_param .lower ()
                    if "batch"in p :
                        shape .append (batch_size )
                    elif "seq"in p or "length"in p :
                        shape .append (seq_len )
                    else :
                        shape .append (1 )
                else :
                    shape .append (1 )
            return shape 

        tensor_shapes :Dict [str ,List [int ]]={}
        
        for init in model .graph .initializer :
            tensor_shapes [init .name ]=list (init .dims )
        for vi in list (model_with_shapes .graph .input )+list (model_with_shapes .graph .value_info )+list (model_with_shapes .graph .output ):
            if vi .name not in tensor_shapes :
                tensor_shapes [vi .name ]=_shape_from_vi (vi )



        hs =tensor_shapes .get ("hidden_states",[])
        in_ch =int (hs [1 ])if len (hs )>=2 and hs [1 ]>1 else 16 
        ehs =tensor_shapes .get ("encoder_hidden_states",[])
        joint_dim =int (ehs [2 ])if len (ehs )>=3 and ehs [2 ]>1 else 4096 
        pp =tensor_shapes .get ("pooled_projections",[])
        pooled_dim =int (pp [1 ])if len (pp )>=2 and pp [1 ]>1 else 2048 

        tensor_shapes ["hidden_states"]=[batch_size ,in_ch ,latent_height ,latent_width ]
        tensor_shapes ["encoder_hidden_states"]=[batch_size ,seq_len ,joint_dim ]
        tensor_shapes ["pooled_projections"]=[batch_size ,pooled_dim ]
        tensor_shapes ["timestep"]=[batch_size ]
        
        tensor_shapes =_propagate_tensor_shapes_basic (model_with_shapes ,tensor_shapes )

        
        
        max_tokens =max (1 ,int (latent_height )*int (latent_width ))
        for node in model_with_shapes .graph .node :
            if node .op_type !="Conv"or not node .input :
                continue 
            if node .input [0 ]!="hidden_states":
                continue 
            out_shape =tensor_shapes .get (node .output [0 ])
            if out_shape and len (out_shape )>=4 :
                max_tokens =max (1 ,int (out_shape [2 ])*int (out_shape [3 ]))
            break 
        max_seq =max (1 ,int (seq_len ))
        for name ,shape in list (tensor_shapes .items ()):
            if not shape or len (shape )<3 :
                continue 
            lname =name .lower ()
            token_cap =max_seq if ("encoder"in lname or "context"in lname )else max_tokens 
            shape =list (shape )
            if len (shape )==3 :
                if shape [1 ]>token_cap :
                    shape [1 ]=token_cap 
            else :
                if shape [-2 ]>token_cap :
                    shape [-2 ]=token_cap 
            tensor_shapes [name ]=shape 
    else :
        if model_type =="cv":
        
        
            try :
                import onnx .shape_inference 
                model_with_shapes =onnx .shape_inference .infer_shapes (model ,check_type =True ,strict_mode =False )
            except Exception :
                model_with_shapes =model 

            def _shape_from_vi_cv (vi )->List [int ]:
                shape :List [int ]=[]
                for i ,dim in enumerate (vi .type .tensor_type .shape .dim ):
                    if dim .dim_value and dim .dim_value >0 :
                        shape .append (int (dim .dim_value ))
                    elif dim .dim_param :
                        p =dim .dim_param .lower ()
                        if "batch"in p :
                            shape .append (batch_size )
                        elif "channel"in p :
                            shape .append (channels )
                        elif "height"in p :
                            shape .append (img_height )
                        elif "width"in p :
                            shape .append (img_width )
                        else :
                            shape .append (1 )
                    else :
                        if i ==0 :
                            shape .append (batch_size )
                        else :
                            shape .append (1 )
                return shape 

            if model_with_shapes is model :
                tensor_shapes =build_tensor_shapes (
                model ,
                batch_size ,
                seq_len ,
                img_height ,
                img_width ,
                channels ,
                latent_height ,
                latent_width ,
                hidden_size ,
                model_type ,
                )
            else :
                tensor_shapes ={}
                for init in model .graph .initializer :
                    tensor_shapes [init .name ]=list (init .dims )
                for vi in list (model_with_shapes .graph .input )+list (model_with_shapes .graph .value_info )+list (model_with_shapes .graph .output ):
                    if vi .name not in tensor_shapes :
                        tensor_shapes [vi .name ]=_shape_from_vi_cv (vi )
        else :
            tensor_shapes =build_tensor_shapes (
            model ,
            batch_size ,
            seq_len ,
            img_height ,
            img_width ,
            channels ,
            latent_height ,
            latent_width ,
            hidden_size ,
            model_type ,
            )


    NO_FLOP_OPS ={
    'Constant','ConstantOfShape','Shape','Size','Identity',
    'Reshape','Flatten','Squeeze','Unsqueeze','Cast',
    'Concat','Split','Slice','Gather','Transpose',
    'Expand','Tile','Where','Range'
    }


    output_to_node ={}
    for node in model .graph .node :
        for output_name in node .output :
            output_to_node [output_name ]=node 


    total_flops =0 
    flops_by_op ={}
    unsupported_ops =[]

    initializer_names ={init .name for init in model .graph .initializer }

    count =0 

    for node in model .graph .node :
    
    
    

        op_type =node .op_type 


        if op_type in NO_FLOP_OPS :
            continue 


        node_flops ,is_supported =calculate_node_flops (node ,tensor_shapes ,batch_size ,seq_len ,initializer_names =initializer_names ,model_type =model_type ,gpu_execution_model =gpu_execution_model )
        total_flops +=node_flops 

        if op_type not in flops_by_op :
            flops_by_op [op_type ]={'count':0 ,'flops':0 }
        flops_by_op [op_type ]['count']+=1 
        flops_by_op [op_type ]['flops']+=node_flops 

        
        if not is_supported :
            node_name =node .name if node .name else f"<unnamed_{op_type }>"
            unsupported_ops .append ({
            'op_type':op_type ,
            'node_name':node_name 
            })
            print (f"⚠️  Unsupported operation: {op_type } (node: {node_name })")

            
    if unsupported_ops :
        print ("\n"+"="*70 )
        print ("📊 Unsupported Operations Summary")
        print ("="*70 )

        
        op_type_counts ={}
        for op_info in unsupported_ops :
            op_type =op_info ['op_type']
            op_type_counts [op_type ]=op_type_counts .get (op_type ,0 )+1 

        print (f"Total unsupported operation nodes: {len (unsupported_ops )}")
        print ("\nBreakdown by operation type:")
        for op_type ,count in sorted (op_type_counts .items (),key =lambda x :x [1 ],reverse =True ):
            print (f"  - {op_type }: {count } node(s)")
        print ("="*70 +"\n")

    # Transformer-body-only exports (graph output = last_hidden_state, no lm_head,
    # e.g. tied-embedding optimum exports of qwen2.5-1.5b/3b, llama-3.2) miss the
    # vocab projection entirely, while the measured GPU forward runs the full
    # ForCausalLM incl. logits for every position. If no vocab-sized output exists,
    # reconstruct lm_head analytically from the (tied) embedding initializer.
    if gpu_execution_model and model_type =="llm":
        _VOCAB_MIN =32000
        has_vocab_output =False
        for out in model .graph .output :
            out_shape =tensor_shapes .get (out .name )
            if not out_shape :
                out_shape =[int (d .dim_value )for d in out .type .tensor_type .shape .dim if d .dim_value >0 ]
            if out_shape and out_shape [-1 ]>=_VOCAB_MIN :
                has_vocab_output =True
                break
        if not has_vocab_output :
            vocab_size ,embed_hidden =0 ,0
            for init in model .graph .initializer :
                dims =list (init .dims )
                if len (dims )==2 and dims [0 ]>=_VOCAB_MIN and dims [1 ]<dims [0 ]:
                    vocab_size ,embed_hidden =int (dims [0 ]),int (dims [1 ])
                    break
            if vocab_size >0 and embed_hidden >0 :
                lm_head_flops =2 *batch_size *seq_len *embed_hidden *vocab_size
                total_flops +=lm_head_flops
                if 'MatMul'not in flops_by_op :
                    flops_by_op ['MatMul']={'count':0 ,'flops':0 }
                flops_by_op ['MatMul']['count']+=1
                flops_by_op ['MatMul']['flops']+=lm_head_flops






    if model_type =="diffusion"and total_flops >0 :


        op_ratios ={}
        for op_type in flops_by_op :
            op_ratios [op_type ]=flops_by_op [op_type ]['flops']/total_flops 



        fused_ops ={'Add','Mul','Relu','Gelu','Sigmoid','InstanceNormalization','BatchNormalization'}






        corrected_total =0 
        for op_type in flops_by_op :
            op_flops =flops_by_op [op_type ]['flops']


            if op_type in fused_ops :
                corrected_total +=op_flops 
                continue 




            if op_type =='Conv':


                efficiency =0.8 
            elif op_type =='MatMul':


                efficiency =0.745 if is_sd3_transformer else 0.7 
            elif op_type =='Gemm':


                efficiency =0.75 
            elif op_type in ['Softmax','LayerNormalization']:


                efficiency =0.5 
            else :

                efficiency =1.0 

            corrected_flops =int (op_flops *efficiency )
            corrected_total +=corrected_flops 
            flops_by_op [op_type ]['flops']=corrected_flops 

        total_flops =corrected_total 

    return total_flops ,flops_by_op 


def get_tensor_shape_from_value_info_cv (
model :onnx .ModelProto ,
tensor_name :str ,
batch_size :int =1 ,
img_height :int =224 ,
img_width :int =224 ,
channels :int =3 ,
input_shape_ref :Optional [List [int ]]=None 
)->Optional [List [int ]]:
    """Extract tensor shape from value_info for CV models"""
    all_value_infos =list (model .graph .value_info )+list (model .graph .input )+list (model .graph .output )

    for value_info in all_value_infos :
        if value_info .name ==tensor_name :
            shape =[]
            has_dynamic =False 

            for i ,dim in enumerate (value_info .type .tensor_type .shape .dim ):
                if dim .dim_value >0 :
                    shape .append (dim .dim_value )
                elif dim .dim_param or dim .dim_value ==0 :
                    has_dynamic =True 
                    if i ==0 :
                        shape .append (batch_size )
                    elif i ==1 :
                        shape .append (channels )
                    elif i ==2 :
                        shape .append (img_height )
                    elif i ==3 :
                        shape .append (img_width )
                    else :
                        shape .append (1 )

                        
            if input_shape_ref and len (shape )>=4 and len (input_shape_ref )>=4 :
                is_input =tensor_name in [inp .name for inp in model .graph .input ]
                if not is_input and not has_dynamic :
                    ref_h ,ref_w =input_shape_ref [2 ],input_shape_ref [3 ]
                    if len (shape )>=4 and shape [2 ]>0 and shape [3 ]>0 :
                        h_ratio =img_height /ref_h if ref_h >0 else 1.0 
                        w_ratio =img_width /ref_w if ref_w >0 else 1.0 
                        shape [2 ]=max (1 ,int (shape [2 ]*h_ratio ))
                        shape [3 ]=max (1 ,int (shape [3 ]*w_ratio ))

            return shape 
    return None 

def get_tensor_dtype_from_value_info (model :onnx .ModelProto ,tensor_name :str )->Optional [str ]:
    """Extract tensor data type from value_info"""
    all_value_infos =list (model .graph .value_info )+list (model .graph .input )+list (model .graph .output )

    for value_info in all_value_infos :
        if value_info .name ==tensor_name :
            return onnx .TensorProto .DataType .Name (value_info .type .tensor_type .elem_type )
    return None 

def calculate_output_shape_from_op (
op_type :str ,
input_shape :List [int ],
node :Optional [onnx .NodeProto ]=None ,
model :Optional [onnx .ModelProto ]=None 
)->Optional [List [int ]]:
    if len (input_shape )<4 :
        return None 

    batch ,channels ,h ,w =input_shape [0 ],input_shape [1 ],input_shape [2 ],input_shape [3 ]

    if op_type =="Conv":
        stride_h ,stride_w =1 ,1 
        pad_h ,pad_w =0 ,0 
        kernel_h ,kernel_w =1 ,1 
        out_channels =channels 

        if node :
            for attr in node .attribute :
                if attr .name =="strides":
                    if len (attr .ints )>=2 :
                        stride_h ,stride_w =attr .ints [0 ],attr .ints [1 ]
                elif attr .name =="pads":
                    if len (attr .ints )>=4 :
                        pad_h ,pad_w =attr .ints [0 ],attr .ints [2 ]
                elif attr .name =="kernel_shape":
                    if len (attr .ints )>=2 :
                        kernel_h ,kernel_w =attr .ints [0 ],attr .ints [1 ]

            if model and len (node .input )>=2 :
                weight_name =node .input [1 ]
                for init in model .graph .initializer :
                    if init .name ==weight_name :
                        if len (init .dims )>0 :
                            out_channels =init .dims [0 ]
                        break 

        out_h =(h +2 *pad_h -kernel_h )//stride_h +1 
        out_w =(w +2 *pad_w -kernel_w )//stride_w +1 
        return [batch ,out_channels ,out_h ,out_w ]

    elif op_type in ["MaxPool","AveragePool","GlobalAveragePool"]:
        stride_h ,stride_w =1 ,1 
        pad_h ,pad_w =0 ,0 
        kernel_h ,kernel_w =2 ,2 

        if node :
            for attr in node .attribute :
                if attr .name =="strides":
                    if len (attr .ints )>=2 :
                        stride_h ,stride_w =attr .ints [0 ],attr .ints [1 ]
                elif attr .name =="pads":
                    if len (attr .ints )>=4 :
                        pad_h ,pad_w =attr .ints [0 ],attr .ints [2 ]
                elif attr .name =="kernel_shape":
                    if len (attr .ints )>=2 :
                        kernel_h ,kernel_w =attr .ints [0 ],attr .ints [1 ]

        if op_type =="GlobalAveragePool":
            return [batch ,channels ,1 ,1 ]

        out_h =(h +2 *pad_h -kernel_h )//stride_h +1 
        out_w =(w +2 *pad_w -kernel_w )//stride_w +1 
        return [batch ,channels ,out_h ,out_w ]

    elif op_type in ["Relu","Add","Mul"]:
        return input_shape .copy ()

    elif op_type =="Concat":
        return input_shape .copy ()

    return None 

def calculate_activation_buffer_size_cv (
model :onnx .ModelProto ,
batch_size :int =1 ,
img_height :int =224 ,
img_width :int =224 ,
channels :int =3 ,
bytes_per_elem :int =4 ,
float_dtype_size_override :Optional [int ]=None ,
)->Dict :

    try :
        import onnx .shape_inference 
        model_with_shapes =onnx .shape_inference .infer_shapes (model ,check_type =True ,strict_mode =False )
    except Exception :
        model_with_shapes =model 

    initializer_names ={init .name for init in model_with_shapes .graph .initializer }
    graph_input_names ={inp .name for inp in model_with_shapes .graph .input }
    graph_output_names ={out .name for out in model_with_shapes .graph .output }


    all_output_tensors =set ()
    for node in model_with_shapes .graph .node :
        for output in node .output :
            all_output_tensors .add (output )


    activation_names =all_output_tensors -graph_input_names -graph_output_names -initializer_names 


    value_info_map ={}
    for vi in model_with_shapes .graph .value_info :
        value_info_map [vi .name ]=vi 


    for inp in model_with_shapes .graph .input :
        value_info_map [inp .name ]=inp 
    for out in model_with_shapes .graph .output :
        value_info_map [out .name ]=out 


    tensor_sizes :Dict [str ,int ]={}
    tensor_dtypes :Dict [str ,str ]={}
    tensor_shapes :Dict [str ,List [int ]]={}


    for inp in model_with_shapes .graph .input :
        if inp .name not in initializer_names :
            shape =[]
            for dim in inp .type .tensor_type .shape .dim :
                if dim .dim_value >0 :
                    shape .append (dim .dim_value )
                elif dim .dim_param :
                    if len (shape )==0 :
                        shape .append (batch_size )
                    elif len (shape )==1 :
                        shape .append (channels )
                    elif len (shape )==2 :
                        shape .append (img_height )
                    elif len (shape )==3 :
                        shape .append (img_width )
                    else :
                        shape .append (1 )
                else :
                    if len (shape )==0 :
                        shape .append (batch_size )
                    elif len (shape )==1 :
                        shape .append (channels )
                    elif len (shape )==2 :
                        shape .append (img_height )
                    elif len (shape )==3 :
                        shape .append (img_width )
                    else :
                        shape .append (1 )

            if not shape :
                shape =[batch_size ,channels ,img_height ,img_width ]

            tensor_shapes [inp .name ]=shape 
            dtype =onnx .TensorProto .DataType .Name (inp .type .tensor_type .elem_type )
            tensor_dtypes [inp .name ]=dtype 
            tensor_sizes [inp .name ]=get_tensor_size (
            shape ,
            dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )


    for act_name in activation_names :
        if act_name in value_info_map :
            vi =value_info_map [act_name ]
            shape =[]
            for dim in vi .type .tensor_type .shape .dim :
                if dim .HasField ('dim_value')and dim .dim_value >0 :
                    shape .append (dim .dim_value )
                elif dim .HasField ('dim_param'):

                    if graph_input_names and len (model_with_shapes .graph .input )>0 :
                        input_shape =model_with_shapes .graph .input [0 ].type .tensor_type .shape .dim 
                        if len (input_shape )>0 and input_shape [0 ].HasField ('dim_value'):
                            shape .append (input_shape [0 ].dim_value )
                        else :
                            shape .append (batch_size )
                    else :
                        shape .append (batch_size )
                else :
                    shape .append (1 )

            if not shape :
                shape =[1 ]

            tensor_shapes [act_name ]=shape 
            dtype =onnx .TensorProto .DataType .Name (vi .type .tensor_type .elem_type )
            tensor_dtypes [act_name ]=dtype 
            tensor_sizes [act_name ]=get_tensor_size (
            shape ,
            dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )


    for out in model_with_shapes .graph .output :
        if out .name not in tensor_sizes :
            shape =[]
            for dim in out .type .tensor_type .shape .dim :
                if dim .dim_value >0 :
                    shape .append (dim .dim_value )
                elif dim .dim_param :
                    if len (shape )==0 :
                        shape .append (batch_size )
                    else :
                        shape .append (1 )
                else :
                    shape .append (1 )

            if not shape :
                shape =[batch_size ,1000 ]

            tensor_shapes [out .name ]=shape 
            dtype =onnx .TensorProto .DataType .Name (out .type .tensor_type .elem_type )
            tensor_dtypes [out .name ]=dtype 
            tensor_sizes [out .name ]=get_tensor_size (
            shape ,
            dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )


    tensor_producer ={}
    tensor_consumers :Dict [str ,List [int ]]=defaultdict (list )

    for i ,node in enumerate (model_with_shapes .graph .node ):
        for output in node .output :
            if output in activation_names :
                tensor_producer [output ]=i 
        for input_tensor in node .input :
            if input_tensor in activation_names :
                tensor_consumers [input_tensor ].append (i )


    active_tensors :Set [str ]=set ()
    max_active_memory =0 
    current_activation_memory =0 


    for inp_name in graph_input_names :
        if inp_name not in initializer_names and inp_name in tensor_sizes :
            active_tensors .add (inp_name )
            current_activation_memory +=tensor_sizes [inp_name ]


    for i ,node in enumerate (model_with_shapes .graph .node ):


        temp_output_memory =0 
        for output in node .output :
            if output in activation_names and output in tensor_sizes :
                if output not in active_tensors :
                    temp_output_memory +=tensor_sizes [output ]


        temp_memory =current_activation_memory +temp_output_memory 
        max_active_memory =max (max_active_memory ,temp_memory )


        for output in node .output :
            if output in activation_names and output in tensor_sizes :
                if output not in active_tensors :
                    active_tensors .add (output )
                    current_activation_memory +=tensor_sizes [output ]


        for input_tensor in node .input :
            if input_tensor in activation_names :

                remaining_uses =[idx for idx in tensor_consumers [input_tensor ]if idx >i ]
                if not remaining_uses and input_tensor in active_tensors :

                    if input_tensor not in graph_output_names :
                        active_tensors .remove (input_tensor )
                        current_activation_memory -=tensor_sizes [input_tensor ]
                        if current_activation_memory <0 :
                            current_activation_memory =0 


        max_active_memory =max (max_active_memory ,current_activation_memory )

    sorted_tensors =sorted (tensor_sizes .items (),key =lambda x :x [1 ],reverse =True )

    return {
    'max_activation_buffer_bytes':max_active_memory ,
    'max_activation_buffer_mb':max_active_memory /MB_CONVERSION_FACTOR ,
    'peak_active_tensors':len (active_tensors ),
    'total_intermediate_tensors':len (activation_names ),
    'tensor_sizes':tensor_sizes ,
    'top_tensors':sorted_tensors [:10 ],
    }

def calculate_activation_buffer_size_diffusion (
model :onnx .ModelProto ,
batch_size :int =1 ,
latent_height :int =128 ,
latent_width :int =128 ,
seq_len :int =77 ,
hidden_size :int =2048 ,
bytes_per_elem :int =2 ,
float_dtype_size_override :Optional [int ]=None ,
)->Dict :
    """Calculate activation buffer size for diffusion models using build_tensor_shapes"""
    initializer_names ={init .name for init in model .graph .initializer }
    graph_input_names ={inp .name for inp in model .graph .input }
    graph_output_names ={out .name for out in model .graph .output }




    is_sd3_transformer =("pooled_projections"in graph_input_names )

    if is_sd3_transformer :
        try :
            import onnx .shape_inference 
            model_with_shapes =onnx .shape_inference .infer_shapes (model ,check_type =False ,strict_mode =False )
        except Exception :
            model_with_shapes =model 

        def _shape_from_vi (vi )->List [int ]:
            shape :List [int ]=[]
            for dim in vi .type .tensor_type .shape .dim :
                if dim .dim_value and dim .dim_value >0 :
                    shape .append (int (dim .dim_value ))
                elif dim .dim_param :
                    p =dim .dim_param .lower ()
                    if "batch"in p :
                        shape .append (batch_size )
                    elif "seq"in p or "length"in p :
                        shape .append (seq_len )
                    else :
                        shape .append (1 )
                else :
                    shape .append (1 )
            return shape 

        tensor_shapes ={}
        
        for init in model .graph .initializer :
            tensor_shapes [init .name ]=list (init .dims )
            
        for vi in list (model_with_shapes .graph .input )+list (model_with_shapes .graph .value_info )+list (model_with_shapes .graph .output ):
            if vi .name not in tensor_shapes :
                tensor_shapes [vi .name ]=_shape_from_vi (vi )


        hs =tensor_shapes .get ("hidden_states",[])
        in_ch =int (hs [1 ])if len (hs )>=2 and hs [1 ]>1 else 16 
        ehs =tensor_shapes .get ("encoder_hidden_states",[])
        joint_dim =int (ehs [2 ])if len (ehs )>=3 and ehs [2 ]>1 else 4096 
        pp =tensor_shapes .get ("pooled_projections",[])
        pooled_dim =int (pp [1 ])if len (pp )>=2 and pp [1 ]>1 else 2048 

        tensor_shapes ["hidden_states"]=[batch_size ,in_ch ,latent_height ,latent_width ]
        tensor_shapes ["encoder_hidden_states"]=[batch_size ,seq_len ,joint_dim ]
        tensor_shapes ["pooled_projections"]=[batch_size ,pooled_dim ]
        tensor_shapes ["timestep"]=[batch_size ]
    else :
    
        tensor_shapes =build_tensor_shapes (
        model ,
        batch_size =batch_size ,
        seq_len =seq_len ,
        latent_height =latent_height ,
        latent_width =latent_width ,
        hidden_size =hidden_size ,
        model_type ="diffusion"
        )

    tensor_consumers :Dict [str ,List [int ]]=defaultdict (list )
    tensor_sizes :Dict [str ,int ]={}
    tensor_dtypes :Dict [str ,str ]={}

    
    for node_idx ,node in enumerate (model .graph .node ):
        for inp in node .input :
            if inp and inp not in initializer_names :
                tensor_consumers [inp ].append (node_idx )

                
    for tensor_name ,shape in tensor_shapes .items ():
        if tensor_name not in initializer_names :
            dtype =get_tensor_dtype_from_value_info (model ,tensor_name )or "FLOAT16"
            dtype_size =get_dtype_size (
            dtype =dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )
            total_elements =1 
            for dim in shape :
                if isinstance (dim ,(int ,np .integer ))and dim >0 :
                    total_elements *=dim 
            if total_elements >0 :
                tensor_sizes [tensor_name ]=total_elements *dtype_size 
                tensor_dtypes [tensor_name ]=dtype 

                
    for value_info in list (model .graph .value_info )+list (model .graph .output ):
        tensor_name =value_info .name 
        if tensor_name not in initializer_names and tensor_name not in tensor_sizes :
            shape =[]
            for dim in value_info .type .tensor_type .shape .dim :
                if dim .dim_value >0 :
                    shape .append (dim .dim_value )
                elif dim .dim_param :
                    if 'batch'in dim .dim_param .lower ():
                        shape .append (batch_size )
                    elif 'seq'in dim .dim_param .lower ()or 'length'in dim .dim_param .lower ():
                        shape .append (seq_len )
                    else :
                        shape .append (1 )
                else :
                    shape .append (1 )

            if shape :
                dtype =get_tensor_dtype_from_value_info (model ,tensor_name )or "FLOAT16"
                dtype_size =get_dtype_size (
                dtype =dtype ,
                fallback_bytes =bytes_per_elem ,
                float_dtype_size_override =float_dtype_size_override ,
                )
                total_elements =1 
                for dim in shape :
                    if isinstance (dim ,(int ,np .integer ))and dim >0 :
                        total_elements *=dim 
                if total_elements >0 :
                    tensor_sizes [tensor_name ]=total_elements *dtype_size 
                    tensor_dtypes [tensor_name ]=dtype 

                    
    active_tensors :Set [str ]=set ()
    active_memory =0 
    max_active_memory =0 
    tensor_ref_count :Dict [str ,int ]=defaultdict (int )

    
    for inp_name in graph_input_names :
        if inp_name not in initializer_names and inp_name in tensor_sizes :
            active_tensors .add (inp_name )
            active_memory +=tensor_sizes [inp_name ]
            tensor_ref_count [inp_name ]=len (tensor_consumers [inp_name ])

    max_active_memory =max (max_active_memory ,active_memory )

    
    
    for node_idx ,node in enumerate (model .graph .node ):
    
    
        for inp in node .input :
            if inp and inp not in initializer_names and inp in tensor_ref_count :
                tensor_ref_count [inp ]-=1 
                
                if tensor_ref_count [inp ]==0 and inp in active_tensors :
                
                    if inp not in graph_output_names :
                        active_tensors .remove (inp )
                        active_memory -=tensor_sizes [inp ]

                        
                        
        for out in node .output :
            if out and out in tensor_sizes :
                if out not in active_tensors :
                    active_tensors .add (out )
                    active_memory +=tensor_sizes [out ]

                    
                    
        for out in node .output :
            if out and out in tensor_consumers :
            
                tensor_ref_count [out ]=len (tensor_consumers [out ])
            else :
            
                if out in graph_output_names :
                
                    tensor_ref_count [out ]=1 
                else :
                
                    tensor_ref_count [out ]=0 

                    
        for out in node .output :
            if out and tensor_ref_count .get (out ,1 )==0 and out not in graph_output_names :
                if out in active_tensors :
                    active_tensors .remove (out )
                    active_memory -=tensor_sizes [out ]

        max_active_memory =max (max_active_memory ,active_memory )

    sorted_tensors =sorted (tensor_sizes .items (),key =lambda x :x [1 ],reverse =True )

    return {
    'max_activation_buffer_bytes':max_active_memory ,
    'max_activation_buffer_mb':max_active_memory /MB_CONVERSION_FACTOR ,
    'peak_active_tensors':len (active_tensors ),
    'total_intermediate_tensors':len (tensor_sizes )-len (graph_input_names )-len (model .graph .output ),
    'tensor_sizes':tensor_sizes ,
    'top_tensors':sorted_tensors [:10 ],
    }

def analyze_cv_model (
model :onnx .ModelProto ,
onnx_path :str ="",
batch_size :int =1 ,
img_height :int =224 ,
img_width :int =224 ,
channels :int =3 ,
bytes_per_elem :int =4 ,
float_dtype_size_override :Optional [int ]=None ,
gpu_execution_model :bool =False ,
)->Dict :
    initializer_names ={init .name for init in model .graph .initializer }

    
    total_weight_memory =0 
    for initializer in model .graph .initializer :
        shape =list (initializer .dims )
        dtype_str =onnx .TensorProto .DataType .Name (initializer .data_type )
        total_weight_memory +=get_tensor_size (
        shape ,
        dtype_str ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

        
    total_input_memory =0 
    for input_tensor in model .graph .input :
        if input_tensor .name not in initializer_names :
            shape =[batch_size ,channels ,img_height ,img_width ]
            dtype =onnx .TensorProto .DataType .Name (
            input_tensor .type .tensor_type .elem_type 
            )
            total_input_memory +=get_tensor_size (
            shape ,
            dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )

            
    total_output_memory =0 
    for output_tensor in model .graph .output :
        shape =None 
        for value_info in list (model .graph .value_info )+list (model .graph .output ):
            if value_info .name ==output_tensor .name :
                shape =[]
                for dim in value_info .type .tensor_type .shape .dim :
                    if dim .dim_value >0 :
                        shape .append (dim .dim_value )
                    else :
                        shape .append (1 )
                break 

        if shape is None :
            shape =[batch_size ,1000 ]

        dtype =onnx .TensorProto .DataType .Name (
        output_tensor .type .tensor_type .elem_type 
        )
        total_output_memory +=get_tensor_size (
        shape ,
        dtype ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

        
    activation_result =calculate_activation_buffer_size_cv (
    model ,
    batch_size =batch_size ,
    img_height =img_height ,
    img_width =img_width ,
    channels =channels ,
    bytes_per_elem =bytes_per_elem ,
    float_dtype_size_override =float_dtype_size_override ,
    )

    
    # Default: the pure graph-liveness activation peak. GPU execution model adds
    # the channels-last copies cuDNN keeps live for bf16 convs plus the
    # near-constant workspace margin (calibrated vs torch.cuda peak on L40S).
    activation_bytes =activation_result ['max_activation_buffer_bytes']
    if gpu_execution_model :
        activation_bytes =int (
        activation_bytes *CV_ACTIVATION_LAYOUT_FACTOR +
        CV_GPU_RUNTIME_MARGIN_MB *MB_CONVERSION_FACTOR
        )
    total_memory =(
    total_weight_memory +
    total_input_memory +
    total_output_memory +
    activation_bytes
    )

    return {
    'weight_memory_mb':total_weight_memory /MB_CONVERSION_FACTOR ,
    'weight_memory_bytes':total_weight_memory ,
    'input_memory_mb':total_input_memory /MB_CONVERSION_FACTOR ,
    'input_memory_bytes':total_input_memory ,
    'output_memory_mb':total_output_memory /MB_CONVERSION_FACTOR ,
    'output_memory_bytes':total_output_memory ,
    'activation_buffer_mb':activation_bytes /MB_CONVERSION_FACTOR ,
    'activation_buffer_bytes':activation_bytes ,
    'peak_active_tensors':activation_result ['peak_active_tensors'],
    'total_intermediate_tensors':activation_result ['total_intermediate_tensors'],
    'total_memory_mb':total_memory /MB_CONVERSION_FACTOR ,
    'total_memory_bytes':total_memory ,
    'activation_details':activation_result ,
    }

def _tied_lm_head_initializer (model :onnx .ModelProto ,onnx_path :str )->Optional [str ]:
    """Name of the lm_head initializer that is a transposed copy of the embedding, else None.

    HF exports of tie_word_embeddings models write lm_head as its own [hidden, vocab] initializer,
    but the runtime holds one tensor for both. Shapes alone cannot tell (TinyLlama is untied with
    the same shapes), so a few elements are compared: embed[i, 0] == lm_head[0, i].
    """
    inits ={i .name :i for i in model .graph .initializer }
    embed =next ((i for i in inits .values ()if 'embed'in i .name .lower ()and len (i .dims )==2 ),None )
    if embed is None or not onnx_path :
        return None 
    vocab ,hidden =embed .dims 
    base =Path (onnx_path ).parent 

    def location (init ):
        info ={e .key :e .value for e in init .external_data }
        return (base /info ["location"],int (info .get ("offset",0 )))if "location"in info else None 

    elem ={onnx .TensorProto .FLOAT :("<f",4 ),onnx .TensorProto .FLOAT16 :("<e",2 )}.get (embed .data_type )
    emb_loc =location (embed )
    if elem is None or emb_loc is None :
        return None 
    fmt ,size =elem 

    def read (path ,offset ,stride ,count ):
        with open (path ,"rb")as f :
            vals =[]
            for k in range (count ):
                f .seek (offset +k *stride *size )
                vals .append (struct .unpack (fmt ,f .read (size ))[0 ])
            return vals 

    probe =min (16 ,vocab )
    emb_col =read (emb_loc [0 ],emb_loc [1 ],hidden ,probe )
    for init in inits .values ():
        if init is embed or list (init .dims )!=[hidden ,vocab ]or init .data_type !=embed .data_type :
            continue 
        loc =location (init )
        if loc is not None and read (loc [0 ],loc [1 ],1 ,probe )==emb_col :
            return init .name 
    return None 


def analyze_llm_model (
model :onnx .ModelProto ,
onnx_path :str ="",
batch_size :int =1 ,
seq_len :int =1024 ,
bytes_per_elem :int =4 ,
float_dtype_size_override :Optional [int ]=None ,
gpu_execution_model :bool =False ,
)->Dict :
    hidden_dim =0 
    for initializer in model .graph .initializer :
        name_lower =initializer .name .lower ()
        shape =list (initializer .dims )

        if 'embed'in name_lower and len (shape )==2 :
            hidden_dim =shape [1 ]
            break 

    tied =_tied_lm_head_initializer (model ,onnx_path )# same tensor as the embedding at runtime
    total_weight_memory =0 
    for initializer in model .graph .initializer :
        if initializer .name ==tied :
            continue 
        shape =list (initializer .dims )
        dtype_str =onnx .TensorProto .DataType .Name (initializer .data_type )
        total_weight_memory +=get_tensor_size (
        shape ,
        dtype_str ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

    total_input_memory =0 
    for input_tensor in model .graph .input :
        if input_tensor .name not in [init .name for init in model .graph .initializer ]:
            shape =[dim .dim_value if dim .dim_value >0 else (batch_size if i ==0 else seq_len )
            for i ,dim in enumerate (input_tensor .type .tensor_type .shape .dim )]
            dtype =onnx .TensorProto .DataType .Name (input_tensor .type .tensor_type .elem_type )
            total_input_memory +=get_tensor_size (
            shape ,
            dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )

    total_output_memory =0 
    for output_tensor in model .graph .output :
        shape =[dim .dim_value if dim .dim_value >0 else (batch_size if i ==0 else seq_len )
        for i ,dim in enumerate (output_tensor .type .tensor_type .shape .dim )]
        dtype =onnx .TensorProto .DataType .Name (output_tensor .type .tensor_type .elem_type )
        total_output_memory +=get_tensor_size (
        shape ,
        dtype ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

    num_layers =0 
    if hidden_dim >0 :
        layer_names =set ()
        for initializer in model .graph .initializer :
            name_lower =initializer .name .lower ()
            patterns =[
            r'layer[._](\d+)',
            r'layers[._](\d+)',
            r'h[._](\d+)',
            r'blocks[._](\d+)',
            ]
            for pattern in patterns :
                match =re .search (pattern ,name_lower )
                if match :
                    layer_idx =int (match .group (1 ))
                    layer_names .add (layer_idx )

        if layer_names :
            num_layers =max (layer_names )+1 
        else :
            attn_count =sum (1 for init in model .graph .initializer 
            if 'attn'in init .name .lower ()or 'attention'in init .name .lower ())
            if attn_count >0 :
                num_layers =max (1 ,attn_count //4 )

    bytes_per_element =float_dtype_size_override if float_dtype_size_override is not None else bytes_per_elem

    # --- Analytic transformer peak-memory model (calibrated against
    # torch.cuda.max_memory_allocated of one bf16 prefill forward on L40S).
    # The old graph-liveness simulation silently returned 0 for >2GB external-data
    # models (shape inference fails) and grossly overestimated otherwise; the peak
    # of a real HF forward is instead dominated by a handful of analytic terms:
    #   logits  : b*s*vocab -- the single largest activation. Body-only exports
    #             (output = last_hidden_state) don't contain it, so it is added
    #             from the tied embedding's vocab size.
    #   kv      : per-layer K/V at the true GQA width (k_proj output dim), NOT
    #             hidden_dim -- hidden_dim overestimates GQA models by up to 8x.
    #   work    : transient per-layer working set (residual streams + mlp
    #             intermediate), b*s*(3h + inter).
    #   margin  : CUDA/cuBLAS workspace + allocator rounding, near-constant.
    _VOCAB_MIN =32000

    vocab_size =0
    for init in model .graph .initializer :
        dims =list (init .dims )
        if len (dims )==2 and dims [0 ]>=_VOCAB_MIN and dims [1 ]<dims [0 ]:
            vocab_size =int (dims [0 ])
            break

    kv_dim =hidden_dim
    for init in model .graph .initializer :
        if 'k_proj'in init .name .lower ()and len (init .dims )==2 :
            kv_dim =int (min (init .dims ))
            break

    inter_dim =0
    if hidden_dim >0 :
        for init in model .graph .initializer :
            dims =list (init .dims )
            if len (dims )==2 and hidden_dim in dims :
                other =dims [1 ]if dims [0 ]==hidden_dim else dims [0 ]
                if hidden_dim <other <_VOCAB_MIN :
                    inter_dim =max (inter_dim ,int (other ))

    kv_cache =0
    if kv_dim >0 and num_layers >0 :
        kv_cache =num_layers *2 *batch_size *seq_len *kv_dim *bytes_per_element

    has_vocab_output =total_output_memory >=batch_size *seq_len *_VOCAB_MIN *1
    logits_bytes =0
    if gpu_execution_model and vocab_size >0 and not has_vocab_output :
        # body-only export: the measured GPU forward still materialises full logits
        logits_bytes =batch_size *seq_len *vocab_size *bytes_per_element

    work_bytes =batch_size *seq_len *(3 *hidden_dim +inter_dim )*bytes_per_element if hidden_dim >0 else 0

    activation_buffer_bytes =logits_bytes +work_bytes
    if gpu_execution_model :
        activation_buffer_bytes +=int (LLM_GPU_RUNTIME_MARGIN_MB *MB_CONVERSION_FACTOR )
    activation_buffer_mb =activation_buffer_bytes /MB_CONVERSION_FACTOR

    total_memory =(
    total_weight_memory +
    total_input_memory +
    total_output_memory +
    kv_cache +
    activation_buffer_bytes
    )

    return {
    'weight_memory_gb':total_weight_memory /(1024 **3 ),
    'input_memory_mb':total_input_memory /(1024 **2 ),
    'output_memory_mb':total_output_memory /(1024 **2 ),
    'kv_cache_gb':kv_cache /(1024 **3 ),
    'activation_buffer_mb':activation_buffer_mb ,
    'activation_buffer_bytes':activation_buffer_bytes ,
    'total_memory_gb':total_memory /(1024 **3 ),
    'num_layers':num_layers ,
    'hidden_dim':hidden_dim ,
    'total_nodes':len (model .graph .node )
    }

def analyze_rnn_model (
model :onnx .ModelProto ,
onnx_path :str ="",
batch_size :int =1 ,
seq_len :int =1024 ,
bytes_per_elem :int =4 ,
float_dtype_size_override :Optional [int ]=None ,
)->Dict :
    """Analyze memory usage for RNN model (RWKV)"""
    hidden_dim =0 
    for initializer in model .graph .initializer :
        name_lower =initializer .name .lower ()
        shape =list (initializer .dims )

        if 'embed'in name_lower and len (shape )==2 :
            hidden_dim =shape [1 ]
            break 

    total_weight_memory =0 
    for initializer in model .graph .initializer :
        shape =list (initializer .dims )
        dtype_str =onnx .TensorProto .DataType .Name (initializer .data_type )
        total_weight_memory +=get_tensor_size (
        shape ,
        dtype_str ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

    total_input_memory =0 
    for input_tensor in model .graph .input :
        if input_tensor .name not in [init .name for init in model .graph .initializer ]:
            shape =[dim .dim_value if dim .dim_value >0 else (batch_size if i ==0 else seq_len )
            for i ,dim in enumerate (input_tensor .type .tensor_type .shape .dim )]
            dtype =onnx .TensorProto .DataType .Name (input_tensor .type .tensor_type .elem_type )
            total_input_memory +=get_tensor_size (
            shape ,
            dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )

    total_output_memory =0 
    for output_tensor in model .graph .output :
        shape =[dim .dim_value if dim .dim_value >0 else (batch_size if i ==0 else seq_len )
        for i ,dim in enumerate (output_tensor .type .tensor_type .shape .dim )]
        dtype =onnx .TensorProto .DataType .Name (output_tensor .type .tensor_type .elem_type )
        total_output_memory +=get_tensor_size (
        shape ,
        dtype ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

    num_layers =0 
    if hidden_dim >0 :
        layer_names =set ()
        for initializer in model .graph .initializer :
            name_lower =initializer .name .lower ()
            patterns =[
            r'layer[._](\d+)',
            r'layers[._](\d+)',
            r'blocks[._](\d+)',
            ]
            for pattern in patterns :
                match =re .search (pattern ,name_lower )
                if match :
                    layer_idx =int (match .group (1 ))
                    layer_names .add (layer_idx )

        if layer_names :
            num_layers =max (layer_names )+1 
        else :
        
            block_count =sum (1 for init in model .graph .initializer 
            if 'block'in init .name .lower ())
            if block_count >0 :
                num_layers =max (1 ,block_count //4 )

                
    state_memory =0 
    if hidden_dim >0 and num_layers >0 :
        bytes_per_element =float_dtype_size_override if float_dtype_size_override is not None else bytes_per_elem 
        
        state_memory =num_layers *hidden_dim *bytes_per_element 

    total_memory =(
    total_weight_memory +
    total_input_memory +
    total_output_memory +
    state_memory 
    )

    return {
    'weight_memory_gb':total_weight_memory /(1024 **3 ),
    'input_memory_mb':total_input_memory /(1024 **2 ),
    'output_memory_mb':total_output_memory /(1024 **2 ),
    'state_memory_mb':state_memory /(1024 **2 ),
    'total_memory_gb':total_memory /(1024 **3 ),
    'num_layers':num_layers ,
    'hidden_dim':hidden_dim ,
    'total_nodes':len (model .graph .node )
    }


def analyze_text_to_audio_model (
model :onnx .ModelProto ,
onnx_path :str ="",
batch_size :int =1 ,
seq_len :int =1024 ,
bytes_per_elem :int =4 ,
float_dtype_size_override :Optional [int ]=None ,
)->Dict :
    """Analyze memory usage for Text-to-Audio model (MusicGen)"""
    audio_seq_len =4 
    initializer_names ={init .name for init in model .graph .initializer }

    total_weight_memory =0 
    for initializer in model .graph .initializer :
        shape =list (initializer .dims )
        dtype_str =onnx .TensorProto .DataType .Name (initializer .data_type )
        total_weight_memory +=get_tensor_size (
        shape ,
        dtype_str ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

    total_input_memory =0 
    for input_tensor in model .graph .input :
        if input_tensor .name in initializer_names :
            continue 
        shape =[]
        for i ,dim in enumerate (input_tensor .type .tensor_type .shape .dim ):
            if dim .dim_value >0 :
                shape .append (dim .dim_value )
            else :
                if i ==0 :
                    shape .append (batch_size )
                elif i ==1 :
                    shape .append (seq_len )
                else :
                    shape .append (1 )
        dtype =onnx .TensorProto .DataType .Name (input_tensor .type .tensor_type .elem_type )
        total_input_memory +=get_tensor_size (
        shape ,
        dtype ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

    total_output_memory =0 
    for output_tensor in model .graph .output :
        output_name_lower =output_tensor .name .lower ()
        shape =[]
        for i ,dim in enumerate (output_tensor .type .tensor_type .shape .dim ):
            if dim .dim_value >0 :
                shape .append (dim .dim_value )
            else :
                if i ==0 :
                    shape .append (batch_size )
                elif i ==1 :
                    shape .append (audio_seq_len if 'audio'in output_name_lower else seq_len )
                else :
                    shape .append (1 )
        dtype =onnx .TensorProto .DataType .Name (output_tensor .type .tensor_type .elem_type )
        total_output_memory +=get_tensor_size (
        shape ,
        dtype ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

    total_memory =total_weight_memory +total_input_memory +total_output_memory 

    return {
    'weight_memory_gb':total_weight_memory /(1024 **3 ),
    'input_memory_mb':total_input_memory /(1024 **2 ),
    'output_memory_mb':total_output_memory /(1024 **2 ),
    'total_memory_gb':total_memory /(1024 **3 ),
    'total_nodes':len (model .graph .node )
    }


def analyze_diffusion_model (
model :onnx .ModelProto ,
onnx_path :str ="",
batch_size :int =1 ,
latent_height :int =128 ,
latent_width :int =128 ,
seq_len :int =77 ,
hidden_size :int =2048 ,
bytes_per_elem :int =2 ,
float_dtype_size_override :Optional [int ]=None ,
)->Dict :
    """Analyze memory usage for diffusion model (UNet)"""
    initializer_names ={init .name for init in model .graph .initializer }

    
    total_weight_memory =0 
    for initializer in model .graph .initializer :
        shape =list (initializer .dims )
        dtype_str =onnx .TensorProto .DataType .Name (initializer .data_type )
        total_weight_memory +=get_tensor_size (
        shape ,
        dtype_str ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

        
    total_input_memory =0 
    latent_channels =4 

    for input_tensor in model .graph .input :
        if input_tensor .name not in initializer_names :
            input_name_lower =input_tensor .name .lower ()
            dtype =onnx .TensorProto .DataType .Name (input_tensor .type .tensor_type .elem_type )

            if 'sample'in input_name_lower or 'latent'in input_name_lower :
            
                shape =[batch_size ,latent_channels ,latent_height ,latent_width ]
            elif 'timestep'in input_name_lower :
            
                shape =[batch_size ]
            elif 'encoder_hidden_states'in input_name_lower or 'text_embeddings'in input_name_lower :
            
                shape =[batch_size ,seq_len ,hidden_size ]
            else :
            
                shape =[]
                for dim in input_tensor .type .tensor_type .shape .dim :
                    if dim .dim_value >0 :
                        shape .append (dim .dim_value )
                    else :
                        shape .append (batch_size if len (shape )==0 else 1 )

            total_input_memory +=get_tensor_size (
            shape ,
            dtype ,
            fallback_bytes =bytes_per_elem ,
            float_dtype_size_override =float_dtype_size_override ,
            )

            
    total_output_memory =0 
    for output_tensor in model .graph .output :
        output_name_lower =output_tensor .name .lower ()
        dtype =onnx .TensorProto .DataType .Name (output_tensor .type .tensor_type .elem_type )

        
        if 'noise_pred'in output_name_lower or 'sample'in output_name_lower :
            shape =[batch_size ,latent_channels ,latent_height ,latent_width ]
        else :
        
            shape =[]
            for dim in output_tensor .type .tensor_type .shape .dim :
                if dim .dim_value >0 :
                    shape .append (dim .dim_value )
                else :
                    shape .append (batch_size if len (shape )==0 else latent_height if len (shape )==2 else latent_width if len (shape )==3 else latent_channels )

        total_output_memory +=get_tensor_size (
        shape ,
        dtype ,
        fallback_bytes =bytes_per_elem ,
        float_dtype_size_override =float_dtype_size_override ,
        )

        
    activation_result =calculate_activation_buffer_size_diffusion (
    model ,
    batch_size =batch_size ,
    latent_height =latent_height ,
    latent_width =latent_width ,
    seq_len =seq_len ,
    hidden_size =hidden_size ,
    bytes_per_elem =bytes_per_elem ,
    float_dtype_size_override =float_dtype_size_override ,
    )

    
    tensor_sizes =activation_result .get ('tensor_sizes',{})
    if tensor_sizes :
    
        all_sizes =list (tensor_sizes .values ())
        total_activation_bytes =sum (all_sizes )

        
        sorted_tensors =sorted (tensor_sizes .items (),key =lambda x :x [1 ],reverse =True )
        largest_tensor =sorted_tensors [0 ]if sorted_tensors else (None ,0 )

        
        if all_sizes :
            min_size =min (all_sizes )
            max_size =max (all_sizes )
            mean_size =sum (all_sizes )/len (all_sizes )
            sorted_sizes =sorted (all_sizes ,reverse =True )
            median_size =sorted_sizes [len (sorted_sizes )//2 ]
        else :
            min_size =max_size =mean_size =median_size =0 

            
        activation_breakdown ={
        'total_tensors':len (tensor_sizes ),
        'total_activation_bytes':total_activation_bytes ,
        'total_activation_mb':total_activation_bytes /MB_CONVERSION_FACTOR ,
        'total_activation_gb':total_activation_bytes /GB_CONVERSION_FACTOR ,
        'largest_tensor':{
        'name':largest_tensor [0 ],
        'size_bytes':largest_tensor [1 ],
        'size_mb':largest_tensor [1 ]/MB_CONVERSION_FACTOR ,
        'size_gb':largest_tensor [1 ]/GB_CONVERSION_FACTOR ,
        },
        'statistics':{
        'min_bytes':min_size ,
        'min_mb':min_size /MB_CONVERSION_FACTOR ,
        'max_bytes':max_size ,
        'max_mb':max_size /MB_CONVERSION_FACTOR ,
        'mean_bytes':mean_size ,
        'mean_mb':mean_size /MB_CONVERSION_FACTOR ,
        'median_bytes':median_size ,
        'median_mb':median_size /MB_CONVERSION_FACTOR ,
        },
        }

        
        activation_result ['detailed_breakdown']=activation_breakdown 
    else :
        activation_result ['detailed_breakdown']=None 

        
    total_memory =(
    total_weight_memory +
    total_input_memory +
    total_output_memory +
    activation_result ['max_activation_buffer_bytes']
    )

    return {
    'weight_memory_mb':total_weight_memory /MB_CONVERSION_FACTOR ,
    'weight_memory_bytes':total_weight_memory ,
    'input_memory_mb':total_input_memory /MB_CONVERSION_FACTOR ,
    'input_memory_bytes':total_input_memory ,
    'output_memory_mb':total_output_memory /MB_CONVERSION_FACTOR ,
    'output_memory_bytes':total_output_memory ,
    'activation_buffer_mb':activation_result ['max_activation_buffer_mb'],
    'activation_buffer_bytes':activation_result ['max_activation_buffer_bytes'],
    'peak_active_tensors':activation_result ['peak_active_tensors'],
    'total_intermediate_tensors':activation_result ['total_intermediate_tensors'],
    'total_memory_mb':total_memory /MB_CONVERSION_FACTOR ,
    'total_memory_bytes':total_memory ,
    'activation_details':activation_result ,
    }

def find_onnx_model_path (model_type :str ,model_name :str )->Optional [Path ]:
    """Find ONNX model file path"""
    onnx_root =_onnx_models_root ()
    if model_type =="cv":
    
    
        if Path (model_name ).exists ():
            return Path (model_name )
        return None 
    elif model_type =="llm":
        if Path (model_name ).exists ():
            return Path (model_name )
        resolved_model_name =resolve_llm_model_name (model_name )
        basename_candidates =[]
        for name in [model_name ,resolved_model_name ]:
            base =name .split ("/")[-1 ].lower ()
            if base not in basename_candidates :
                basename_candidates .append (base )
        possible_paths =[]
        for model_basename in basename_candidates :
            possible_paths .extend ([
            onnx_root /"llm"/model_basename /"model.onnx",
            onnx_root /"llm"/model_basename /"decoder_model.onnx",
            onnx_root /"llm"/model_basename /f"{model_basename }.onnx",
            ])
        for path in possible_paths :
            if path .exists ()and _is_loadable_onnx (path ):
                return path 
    elif model_type =="diffusion":
        model_basename =model_name .split ("/")[-1 ].lower ().replace ("/","_").replace (".onnx","")
        possible_paths =[
        onnx_root /"diffusion"/model_basename /"unet"/"model.onnx",
        onnx_root /"diffusion"/model_basename /"unet.onnx",
        onnx_root /"diffusion"/model_basename /"model.onnx",
        ]
        for path in possible_paths :
            if path .exists ()and _is_loadable_onnx (path ):
                return path 
        if Path (model_name ).exists ():
            return Path (model_name )

    return None 


def resolve_llm_model_name (model_name :str )->str :
    alias_map ={
    "gpt2-medium":"gpt2-medium",
    "llama3.2-3b":"meta-llama/Llama-3.2-3B",
    "llama-3.2-3b":"meta-llama/Llama-3.2-3B",
    "llama3.2-3b-instruct":"meta-llama/Llama-3.2-3B-Instruct",
    "llama-3.2-3b-instruct":"meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/llama3.2-3b":"meta-llama/Llama-3.2-3B",
    "meta-llama/llama3.2-3b-instruct":"meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/llama-3.2-3b-instruct":"meta-llama/Llama-3.2-3B-Instruct",
    "bert-base":"bert-base-uncased",
    "bert-base-uncased":"bert-base-uncased",
    }
    return alias_map .get (model_name .strip ().lower (),model_name )


def _pick_optimum_llm_task (model_name :str )->str :
    from transformers import AutoConfig 

    encoder_model_types ={
    "bert",
    "roberta",
    "distilbert",
    "albert",
    "electra",
    "deberta",
    "deberta-v2",
    "camembert",
    "xlm-roberta",
    "mpnet",
    "mobilebert",
    "funnel",
    "longformer",
    "megatron-bert",
    "ibert",
    "rembert",
    "squeezebert",
    "layoutlm",
    "layoutlmv2",
    "layoutlmv3",
    }
    try :
        config =AutoConfig .from_pretrained (model_name )
        model_type =str (getattr (config ,"model_type","")).lower ()
    except Exception :
        return "text-generation"
    if model_type in encoder_model_types :
        return "feature-extraction"
    return "text-generation"


def _config_value(config: Any, names: Tuple[str, ...], default: Any = None) -> Any:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return default


def analyze_llm_config_model(
    model_name: str,
    batch_size: int = 1,
    seq_len: int = 1024,
    dtype: str = "auto",
    skip_flops: bool = False,
) -> Dict:
    """Estimate an HF causal LM from config when ONNX export support is unavailable."""
    from transformers import AutoConfig

    resolved_model_name = resolve_llm_model_name(model_name)
    config = AutoConfig.from_pretrained(resolved_model_name)
    model_type = str(getattr(config, "model_type", "")).lower()

    hidden_dim = int(_config_value(config, ("hidden_size", "n_embd", "d_model")))
    num_layers = int(_config_value(config, ("num_hidden_layers", "num_layers", "n_layer")))
    num_heads = int(_config_value(config, ("num_attention_heads", "n_head"), 1))
    kv_heads = int(_config_value(config, ("num_key_value_heads",), num_heads))
    head_dim = int(_config_value(config, ("head_dim",), max(1, hidden_dim // max(1, num_heads))))
    intermediate_size = int(_config_value(config, ("intermediate_size", "n_inner"), 4 * hidden_dim))
    vocab_size = int(_config_value(config, ("vocab_size",), 0))

    if hidden_dim <= 0 or num_layers <= 0 or vocab_size <= 0:
        raise ValueError(f"Cannot estimate LLM from config for {resolved_model_name}")

    dtype_bytes = dtype_hint_to_bytes(dtype) or DEFAULT_DTYPE_SIZE
    kv_hidden_dim = kv_heads * head_dim
    gated_mlp_types = {
        "baichuan",
        "falcon",
        "gemma",
        "gemma2",
        "gemma3",
        "llama",
        "mistral",
        "mixtral",
        "phi",
        "phi3",
        "phi4",
        "qwen2",
        "qwen3",
    }
    mlp_factor = 3 if model_type in gated_mlp_types else 2

    embed_params = vocab_size * hidden_dim
    attn_params_per_layer = (2 * hidden_dim * hidden_dim) + (2 * hidden_dim * kv_hidden_dim)
    mlp_params_per_layer = mlp_factor * hidden_dim * intermediate_size
    norm_params = num_layers * hidden_dim * 4
    tie_embeddings = bool(getattr(config, "tie_word_embeddings", True))
    lm_head_params = 0 if tie_embeddings else vocab_size * hidden_dim
    total_params = embed_params + num_layers * (attn_params_per_layer + mlp_params_per_layer) + norm_params + lm_head_params

    total_weight_memory = total_params * dtype_bytes
    total_input_memory = batch_size * seq_len * 8
    total_output_memory = batch_size * seq_len * vocab_size * dtype_bytes
    kv_cache = batch_size * num_layers * 2 * seq_len * kv_hidden_dim * dtype_bytes
    activation_buffer = batch_size * seq_len * hidden_dim * dtype_bytes * 8
    total_memory = total_weight_memory + total_input_memory + total_output_memory + kv_cache + activation_buffer

    result = {
        "model_path": resolved_model_name,
        "model_type": "llm",
        "analysis_source": "hf_config_estimate",
        "batch_size": batch_size,
        "dtype": normalize_dtype_hint(dtype),
        "weight_memory_gb": total_weight_memory / GB_CONVERSION_FACTOR,
        "kv_cache_gb": kv_cache / GB_CONVERSION_FACTOR,
        "input_memory_mb": total_input_memory / MB_CONVERSION_FACTOR,
        "output_memory_mb": total_output_memory / MB_CONVERSION_FACTOR,
        "activation_buffer_mb": activation_buffer / MB_CONVERSION_FACTOR,
        "total_memory_gb": total_memory / GB_CONVERSION_FACTOR,
        "num_layers": num_layers,
        "hidden_dim": hidden_dim,
        "num_attention_heads": num_heads,
        "num_key_value_heads": kv_heads,
        "intermediate_size": intermediate_size,
        "vocab_size": vocab_size,
        "parameter_count": total_params,
    }

    if not skip_flops:
        linear_flops = 2 * batch_size * seq_len * num_layers * (attn_params_per_layer + mlp_params_per_layer)
        attention_flops = 4 * batch_size * num_layers * seq_len * seq_len * hidden_dim
        lm_head_flops = 2 * batch_size * seq_len * hidden_dim * vocab_size
        total_flops = linear_flops + attention_flops + lm_head_flops
        result.update(
            {
                "flops": total_flops / 1e9,
                "flops_by_op": {
                    "ConfigLinear": {"count": num_layers, "flops": linear_flops},
                    "ConfigAttention": {"count": num_layers, "flops": attention_flops},
                    "ConfigLMHead": {"count": 1, "flops": lm_head_flops},
                },
            }
        )

    return result


# Decoder model types optimum-onnx 0.1.0 has no OnnxConfig for.
_LLAMA_IO_MODEL_TYPES ={"exaone4"}


def _llama_io_onnx_configs (model_name :str ,task :str )->Optional [Dict [str ,Any ]]:
    """
    Llama's OnnxConfig for the model types in _LLAMA_IO_MODEL_TYPES (None otherwise).
    It only fixes the inputs/outputs (input_ids, attention_mask, position_ids -> logits);
    the graph is still traced from the real model, so the FLOPs are the model's own
    (EXAONE-4.0-1.2B: exported logits within 5e-5 of PyTorch).
    """
    from transformers import AutoConfig
    config =AutoConfig .from_pretrained (model_name )
    if config .model_type not in _LLAMA_IO_MODEL_TYPES :
        return None
    from optimum .exporters .onnx .model_configs import LlamaOnnxConfig
    return {"model":LlamaOnnxConfig (config ,task =task )}


def export_llm_to_onnx (model_name :str )->Path :
    """
    Download LLM from Hugging Face Hub and export to ONNX.
    Uses existing exported model if available.
    """
    from optimum .exporters .onnx import main_export 
    import torch 

    
    resolved_model_name =resolve_llm_model_name (model_name )
    if resolved_model_name !=model_name :
        print (f"[info] Resolved model alias: {model_name } -> {resolved_model_name }")

    model_basename =resolved_model_name .split ("/")[-1 ].lower ()

    
    output_dir =_onnx_models_root ()/"llm"/model_basename 
    output_dir .mkdir (parents =True ,exist_ok =True )

    existing_onnx_candidates =[
    output_dir /"model.onnx",
    output_dir /"decoder_model.onnx",
    output_dir /f"{model_basename }.onnx",
    ]
    for onnx_path in existing_onnx_candidates :
        if onnx_path .exists ()and _is_loadable_onnx (onnx_path ):
            return onnx_path 

    device ="cuda"if torch .cuda .is_available ()else "cpu"
    tmp_export_dir =_temp_export_dir ("llm",model_basename )

    preferred_task =_pick_optimum_llm_task (resolved_model_name )
    # For a causal LM, feature-extraction exports only the hidden states and
    # drops the lm_head -- a large share of the FLOPs (the vocab projection).
    # Silently falling back to it produces a headless graph that undercounts
    # compute (e.g. Qwen3-0.6B measured 108 vs 152 GFLOPs), so never fall back:
    # if text-generation fails, raise loudly instead of analyzing a partial graph.
    export_tasks =[preferred_task ]if preferred_task =="feature-extraction"else ["text-generation"]

    print (f"ONNX model not found. Downloading from Hugging Face and converting to ONNX: {resolved_model_name }")
    print (f"Starting ONNX conversion (using optimum, device={device }, preferred_task={preferred_task })...")

    last_error =None 
    for task in export_tasks :
        try :
            main_export (
            model_name_or_path =resolved_model_name ,
            output =str (tmp_export_dir ),
            task =task ,
            device =device ,
            custom_onnx_configs =_llama_io_onnx_configs (resolved_model_name ,task ),
            )
            last_error =None
            break 
        except Exception as exc :
            last_error =exc 
            print (f"[warn] ONNX export failed with task='{task }': {exc }")
    if last_error is not None :
        raise RuntimeError (f"Failed to export LLM ONNX for {resolved_model_name }: {last_error }")

    exported_onnx =_find_exported_onnx (tmp_export_dir )
    if exported_onnx is None :
        raise FileNotFoundError (f"Exported ONNX model not found under: {tmp_export_dir }")
    return _copy_onnx_artifacts (exported_onnx ,output_dir )

def export_text_to_audio_to_onnx (model_name :str ,seq_len :int =1024 ,batch_size :int =1 )->Path :
    """
    Download Text-to-Audio model from Hugging Face Hub and export to ONNX.
    Uses existing exported model if available.
    """
    from transformers import MusicgenForConditionalGeneration ,AutoProcessor 
    import torch 

    
    model_basename =model_name .split ("/")[-1 ].lower ()

    
    output_dir =_onnx_models_root ()/"text_to_audio"/model_basename 
    output_dir .mkdir (parents =True ,exist_ok =True )

    onnx_path =output_dir /"model.onnx"
    if onnx_path .exists ():
        return onnx_path 

    device ="cuda"if torch .cuda .is_available ()else "cpu"

    print (f"ONNX model not found. Attempting to convert Text-to-Audio model to ONNX: {model_name }")
    print (f"Starting ONNX conversion (device={device }, seq_len={seq_len })...")

    
    model =MusicgenForConditionalGeneration .from_pretrained (
    model_name ,
    dtype =torch .float32 ,
    )
    model .eval ()
    model =model .to (device )
    if hasattr (model ,"config"):
        model .config .use_cache =False 
    if hasattr (model ,"generation_config"):
        model .generation_config .use_cache =False 

    processor =AutoProcessor .from_pretrained (model_name )

    
    dummy_texts =["instrumental music"]*batch_size 
    inputs =processor (text =dummy_texts ,padding =True ,return_tensors ="pt").to (device )
    input_ids =inputs ["input_ids"]
    attention_mask =inputs ["attention_mask"]

    
    num_codebooks =model .decoder .config .num_codebooks 
    decoder_input_ids =torch .zeros (
    (batch_size ,4 ,num_codebooks ),
    dtype =torch .long ,
    device =device 
    )

    class MusicgenOnnxWrapper (torch .nn .Module ):
        def __init__ (self ,base_model :torch .nn .Module ):
            super ().__init__ ()
            self .base_model =base_model 

        def forward (self ,input_ids ,attention_mask ,decoder_input_ids ):
            outputs =self .base_model (
            input_ids =input_ids ,
            attention_mask =attention_mask ,
            decoder_input_ids =decoder_input_ids ,
            use_cache =False ,
            return_dict =False ,
            )
            return outputs [0 ]

    wrapped_model =MusicgenOnnxWrapper (model )
    wrapped_model .eval ()

    
    print ("  Exporting Text-to-Audio model to ONNX...")
    torch .onnx .export (
    wrapped_model ,
    (input_ids ,attention_mask ,decoder_input_ids ),
    str (onnx_path ),
    input_names =['input_ids','attention_mask','decoder_input_ids'],
    output_names =['audio_outputs'],
    dynamic_axes ={
    'input_ids':{0 :'batch_size',1 :'seq_len'},
    'attention_mask':{0 :'batch_size',1 :'seq_len'},
    'decoder_input_ids':{0 :'batch_size',1 :'audio_seq_len'},
    'audio_outputs':{0 :'batch_size',1 :'audio_seq_len'}
    },
    opset_version =18 ,
    do_constant_folding =True ,
    dynamo =False ,
    )

    if not onnx_path .exists ():
        raise FileNotFoundError (f"Exported ONNX model not found at: {onnx_path }")

    print (f"  ONNX model saved to: {onnx_path }")
    return onnx_path 

def export_rnn_to_onnx (model_name :str ,seq_len :int =1024 ,batch_size :int =1 )->Path :
    """
    Download RNN (RWKV) from Hugging Face Hub and export to ONNX.
    Uses existing exported model if available.

    Note: RWKV models with custom CUDA kernels cannot be exported to ONNX.
    This function will raise an error with instructions for manual ONNX conversion.
    """
    from transformers import RwkvForCausalLM 
    import torch 

    
    model_basename =model_name .split ("/")[-1 ].lower ()

    
    output_dir =_onnx_models_root ()/"rnn"/model_basename 
    output_dir .mkdir (parents =True ,exist_ok =True )

    onnx_path =output_dir /"model.onnx"
    if onnx_path .exists ():
        return onnx_path 

    device ="cuda"if torch .cuda .is_available ()else "cpu"

    print (f"ONNX model not found. Attempting to convert RNN model to ONNX: {model_name }")
    print (f"Starting ONNX conversion (device={device }, seq_len={seq_len })...")
    print ("WARNING: RWKV models with custom CUDA kernels cannot be directly exported to ONNX.")

    
    try :
        model =RwkvForCausalLM .from_pretrained (
        model_name ,
        torch_dtype =torch .float32 ,
        )
        model .eval ()
        model =model .to (device )

        
        vocab_size =model .config .vocab_size 
        dummy_input =torch .randint (
        low =0 ,
        high =vocab_size ,
        size =(batch_size ,seq_len ),
        device =device 
        )

        
        print ("  Exporting RNN model to ONNX...")
        torch .onnx .export (
        model ,
        dummy_input ,
        str (onnx_path ),
        input_names =['input_ids'],
        output_names =['logits'],
        dynamic_axes ={
        'input_ids':{0 :'batch_size',1 :'seq_len'},
        'logits':{0 :'batch_size',1 :'seq_len'}
        },
        opset_version =14 ,
        do_constant_folding =True ,
        dynamo =False ,
        )

        if not onnx_path .exists ():
            raise FileNotFoundError (f"Exported ONNX model not found at: {onnx_path }")

        print (f"  ONNX model saved to: {onnx_path }")
        return onnx_path 

    except Exception as e :
        error_msg =f"""
Failed to export RNN model to ONNX: {str (e )}

RWKV models use custom CUDA kernels (pybind11) that cannot be traced by torch.export.

Options:
1. Use a pre-converted ONNX model: Place your ONNX file at {onnx_path }
2. Convert using a pure PyTorch implementation of RWKV (without custom kernels)
"""
        raise RuntimeError (error_msg )from e 


def export_cv_to_onnx (model_name :str ,img_height :int =224 ,img_width :int =224 )->Path :
    """
    Export CV model to ONNX using torchvision.models.
    
    Supported models: vgg16, resnet50, resnet101, densenet121, inception_v3,
    convnext_base, efficientnet_b7, vit(vit_b_16), mobilenet_v3_large,
    mobilenet_v2, regnet_y_800mf
    """
    import torch 
    from torchvision .models import (
    convnext_base ,
    ConvNeXt_Base_Weights ,
    densenet121 ,
    DenseNet121_Weights ,
    inception_v3 ,
    Inception_V3_Weights ,
    resnet50 ,
    ResNet50_Weights ,
    resnet101 ,
    ResNet101_Weights ,
    vgg16 ,
    VGG16_Weights ,
    efficientnet_b7 ,
    EfficientNet_B7_Weights ,
    vit_b_16 ,
    ViT_B_16_Weights ,
    mobilenet_v3_large ,
    MobileNet_V3_Large_Weights ,
    mobilenet_v2 ,
    MobileNet_V2_Weights ,
    regnet_y_800mf ,
    RegNet_Y_800MF_Weights ,
    )

    model_name_norm =model_name .lower ().replace ("-","_")
    if model_name_norm =="efficientnetb7":
        model_name_norm ="efficientnet_b7"
    elif model_name_norm =="vit_b16":
        model_name_norm ="vit_b_16"
    elif model_name_norm in ("vit","vit_base"):
        model_name_norm ="vit_b_16"
    elif model_name_norm =="inceptionv3":
        model_name_norm ="inception_v3"
    elif model_name_norm =="convnextbase":
        model_name_norm ="convnext_base"
    elif model_name_norm =="densenet_121":
        model_name_norm ="densenet121"
    elif model_name_norm =="mobilenetv3_large":
        model_name_norm ="mobilenet_v3_large"
    elif model_name_norm =="mobilenetv2":
        model_name_norm ="mobilenet_v2"
    elif model_name_norm =="regnety_800mf":
        model_name_norm ="regnet_y_800mf"

    model_basename =model_name_norm .replace ("/","_")

    
    output_dir =_onnx_models_root ()/"cv"/model_basename 
    output_dir .mkdir (parents =True ,exist_ok =True )

    
    onnx_path =output_dir /f"model_{img_height }x{img_width }.onnx"
    if onnx_path .exists ():
        return onnx_path 

    device ="cuda"if torch .cuda .is_available ()else "cpu"

    
    print (f"[export_cv_to_onnx] Converting torchvision model to ONNX: {model_name_norm }")
    print (f"  device={device }, img_size=({img_height }, {img_width })")

    ctor_kwargs ={}
    if model_name_norm =="resnet50":
        ctor =resnet50 
        default_weights =ResNet50_Weights .DEFAULT 
    elif model_name_norm =="resnet101":
        ctor =resnet101 
        default_weights =ResNet101_Weights .DEFAULT 
    elif model_name_norm =="vgg16":
        ctor =vgg16 
        default_weights =VGG16_Weights .DEFAULT 
    elif model_name_norm =="densenet121":
        ctor =densenet121 
        default_weights =DenseNet121_Weights .DEFAULT 
    elif model_name_norm =="inception_v3":
        ctor =inception_v3 
        default_weights =Inception_V3_Weights .DEFAULT 

    elif model_name_norm =="convnext_base":
        ctor =convnext_base 
        default_weights =ConvNeXt_Base_Weights .DEFAULT 
    elif model_name_norm =="efficientnet_b7":
        ctor =efficientnet_b7 
        default_weights =EfficientNet_B7_Weights .DEFAULT 
    elif model_name_norm =="vit_b_16":
        ctor =vit_b_16 
        default_weights =ViT_B_16_Weights .DEFAULT 
    elif model_name_norm =="mobilenet_v3_large":
        ctor =mobilenet_v3_large 
        default_weights =MobileNet_V3_Large_Weights .DEFAULT
    elif model_name_norm =="mobilenet_v2":
        ctor =mobilenet_v2
        default_weights =MobileNet_V2_Weights .DEFAULT
    elif model_name_norm =="regnet_y_800mf":
        ctor =regnet_y_800mf
        default_weights =RegNet_Y_800MF_Weights .DEFAULT
    else :
        raise ValueError (
        f"Unknown model: {model_name }. "
        f"Supported models: 'vgg16', 'resnet50', 'resnet101', 'densenet121', "
        f"'inception_v3', 'convnext_base', 'efficientnet_b7', 'vit'(or 'vit_b_16'), 'mobilenet_v3_large', "
        f"'mobilenet_v2', 'regnet_y_800mf'"
        )

    try :
        model =ctor (weights =default_weights ,**ctor_kwargs )
    except Exception as e :
        print (f"[export_cv_to_onnx] Warning: pretrained weights load failed ({e }). Falling back to random weights.")
        model =ctor (weights =None ,**ctor_kwargs )

    model .eval ()
    model =model .to (device )

    
    dummy_input =torch .randn (1 ,3 ,img_height ,img_width ,device =device )

    
    print ("  Starting ONNX export...")
    torch .onnx .export (
    model ,
    dummy_input ,
    str (onnx_path ),
    export_params =True ,
    opset_version =15 ,
    do_constant_folding =True ,
    input_names =['input'],
    output_names =['output'],
    dynamic_axes =None ,
    dynamo =False ,
    )

    if not onnx_path .exists ():
        raise FileNotFoundError (f"Exported CV ONNX model not found at: {onnx_path }")

    print (f"[export_cv_to_onnx] ONNX export completed: {onnx_path }")
    return onnx_path 

def export_diffusion_to_onnx (
model_name :str ,
latent_height :int =128 ,
latent_width :int =128 ,
batch_size :int =1 ,
seq_len :int =77 ,
hidden_size :int =2048 ,
export_device :Optional [str ]=None ,
)->Path :
    """
    Export Stable Diffusion denoiser to ONNX using diffusers.
    - SD1.x/SDXL: `pipe.unet`
    - SD3/SD3.5:  `pipe.transformer` (SD3Transformer2DModel)
    
    Args:
        model_name: Hugging Face model name (e.g., "stabilityai/stable-diffusion-xl-base-1.0",
                    "runwayml/stable-diffusion-v1-5")
        latent_height: Latent height (default: 128)
        latent_width: Latent width (default: 128)
        batch_size: Batch size for export (default: 1)
        seq_len: Sequence length for encoder_hidden_states (default: 77)
        hidden_size: Hidden size for encoder_hidden_states (default: 2048 for SDXL).
                     For SD1.5 models, this is automatically overridden by the UNet config.
    """
    from diffusers import DiffusionPipeline 
    import torch 

    model_basename =model_name .split ("/")[-1 ].lower ().replace ("/","_")


    onnx_diffusion_root =_onnx_models_root ()/"diffusion"/model_basename 
    unet_path =onnx_diffusion_root /"unet"/"model.onnx"
    transformer_path =onnx_diffusion_root /"transformer"/"model.onnx"
    if transformer_path .exists ():
        return transformer_path 
    if unet_path .exists ():
        return unet_path 

    device =export_device or ("cuda"if torch .cuda .is_available ()else "cpu")
    dtype =torch .float16 if device =="cuda"else torch .float32 

    print (f"[export_diffusion_to_onnx] Downloading and converting diffusion model to ONNX: {model_name }")
    print (f"  device={device }, dtype={dtype }, latent_size=({latent_height }, {latent_width })")

    
    print ("  Loading pipeline...")
    pipe =DiffusionPipeline .from_pretrained (
    model_name ,
    torch_dtype =dtype ,
    use_safetensors =True ,
    variant ="fp16"if dtype ==torch .float16 else None ,
    )

    denoiser_type =None 
    if hasattr (pipe ,"unet")and getattr (pipe ,"unet")is not None :
        denoiser =pipe .unet 
        denoiser_type ="unet"
        output_dir =onnx_diffusion_root /"unet"
    elif hasattr (pipe ,"transformer")and getattr (pipe ,"transformer")is not None :
        denoiser =pipe .transformer 
        denoiser_type ="transformer"
        output_dir =onnx_diffusion_root /"transformer"
    else :
        raise AttributeError (
        f"Diffusion pipeline has no denoiser module. Expected `unet` or `transformer`. "
        f"model={model_name }, type={type (pipe )}"
        )

    output_dir .mkdir (parents =True ,exist_ok =True )
    onnx_path =output_dir /"model.onnx"
    if onnx_path .exists ():
        return onnx_path 

    denoiser =denoiser .to (device =device ,dtype =dtype )
    denoiser .eval ()

    if denoiser_type =="transformer":
    
    
        cfg =getattr (denoiser ,"config",None )
        in_channels =int (getattr (cfg ,"in_channels",16 ))
        joint_attention_dim =int (getattr (cfg ,"joint_attention_dim",4096 ))
        pooled_projection_dim =int (getattr (cfg ,"pooled_projection_dim",2048 ))

        hidden_states =torch .randn (batch_size ,in_channels ,latent_height ,latent_width ,device =device ,dtype =dtype )
        timestep =torch .randint (low =0 ,high =1000 ,size =(batch_size ,),device =device ,dtype =torch .long )
        encoder_hidden_states =torch .randn (batch_size ,seq_len ,joint_attention_dim ,device =device ,dtype =dtype )
        pooled_projections =torch .randn (batch_size ,pooled_projection_dim ,device =device ,dtype =dtype )

        class SD3TransformerWrapper (torch .nn .Module ):
            def __init__ (self ,transformer ):
                super ().__init__ ()
                self .transformer =transformer 

            def forward (self ,hidden_states ,encoder_hidden_states ,pooled_projections ,timestep ):
                out =self .transformer (
                hidden_states =hidden_states ,
                encoder_hidden_states =encoder_hidden_states ,
                pooled_projections =pooled_projections ,
                timestep =timestep ,
                return_dict =False ,
                )
                return out [0 ]

        wrapped =SD3TransformerWrapper (denoiser ).eval ()

        print ("  Detected SD3/SD3.5-style transformer denoiser")
        print ("  Starting ONNX export (SD3 transformer)...")
        torch .onnx .export (
        wrapped ,
        (hidden_states ,encoder_hidden_states ,pooled_projections ,timestep ),
        str (onnx_path ),
        export_params =True ,
        opset_version =14 ,
        do_constant_folding =True ,
        input_names =["hidden_states","encoder_hidden_states","pooled_projections","timestep"],
        output_names =["noise_pred"],
        dynamic_axes ={
        "hidden_states":{0 :"batch_size"},
        "encoder_hidden_states":{0 :"batch_size"},
        "pooled_projections":{0 :"batch_size"},
        "timestep":{0 :"batch_size"},
        "noise_pred":{0 :"batch_size"},
        },
        dynamo =False ,
        )
    else :
    
        cross_attn_dim =getattr (getattr (denoiser ,"config",None ),"cross_attention_dim",None )
        if cross_attn_dim is not None and hidden_size ==2048 and cross_attn_dim !=hidden_size :
            print (f"  Detected UNet cross_attention_dim={cross_attn_dim }, overriding hidden_size={hidden_size } -> {cross_attn_dim }")
            hidden_size =int (cross_attn_dim )

        latent_channels =4 
        latent =torch .randn (batch_size ,latent_channels ,latent_height ,latent_width ,device =device ,dtype =dtype )
        timestep =torch .randint (low =0 ,high =1000 ,size =(batch_size ,),device =device ,dtype =torch .long )
        encoder_hidden_states =torch .randn (batch_size ,seq_len ,hidden_size ,device =device ,dtype =dtype )

        addition_time_embed_dim =getattr (getattr (denoiser ,"config",None ),"addition_time_embed_dim",None )
        needs_added_cond =addition_time_embed_dim not in (None ,0 )

        if needs_added_cond :
            text_embeds =torch .randn (batch_size ,1280 ,device =device ,dtype =dtype )
            time_ids =torch .randn (batch_size ,6 ,device =device ,dtype =dtype )

            print ("  Detected SDXL-style UNet (addition_time_embed_dim set)")
            print ("  Creating wrapper model for added_cond_kwargs...")

            class UNetWrapper (torch .nn .Module ):
                def __init__ (self ,unet ):
                    super ().__init__ ()
                    self .unet =unet 

                def forward (self ,sample ,timestep ,encoder_hidden_states ,text_embeds ,time_ids ):
                    added_cond_kwargs ={
                    "text_embeds":text_embeds ,
                    "time_ids":time_ids ,
                    }
                    out =self .unet (
                    sample ,
                    timestep ,
                    encoder_hidden_states =encoder_hidden_states ,
                    added_cond_kwargs =added_cond_kwargs ,
                    return_dict =False ,
                    )
                    return out [0 ]

            wrapped_unet =UNetWrapper (denoiser ).eval ()

            print ("  Starting ONNX export (SDXL UNet, with added_cond_kwargs)...")
            torch .onnx .export (
            wrapped_unet ,
            (latent ,timestep ,encoder_hidden_states ,text_embeds ,time_ids ),
            str (onnx_path ),
            export_params =True ,
            opset_version =14 ,
            do_constant_folding =True ,
            input_names =['sample','timestep','encoder_hidden_states','text_embeds','time_ids'],
            output_names =['noise_pred'],
            dynamic_axes ={
            'sample':{0 :'batch_size'},
            'timestep':{0 :'batch_size'},
            'encoder_hidden_states':{0 :'batch_size'},
            'text_embeds':{0 :'batch_size'},
            'time_ids':{0 :'batch_size'},
            'noise_pred':{0 :'batch_size'},
            },
            dynamo =False ,
            )
        else :
            print ("  Detected SD1.x-style UNet (no addition_time_embed_dim)")
            print ("  Creating wrapper model to ensure tensor output...")

            class UNetBasicWrapper (torch .nn .Module ):
                def __init__ (self ,unet ):
                    super ().__init__ ()
                    self .unet =unet 

                def forward (self ,sample ,timestep ,encoder_hidden_states ):
                    out =self .unet (
                    sample ,
                    timestep ,
                    encoder_hidden_states =encoder_hidden_states ,
                    return_dict =False ,
                    )
                    return out [0 ]

            wrapped_unet =UNetBasicWrapper (denoiser ).eval ()

            print ("  Starting ONNX export (SD1.x UNet)...")
            torch .onnx .export (
            wrapped_unet ,
            (latent ,timestep ,encoder_hidden_states ),
            str (onnx_path ),
            export_params =True ,
            opset_version =14 ,
            do_constant_folding =True ,
            input_names =['sample','timestep','encoder_hidden_states'],
            output_names =['noise_pred'],
            dynamic_axes ={
            'sample':{0 :'batch_size'},
            'timestep':{0 :'batch_size'},
            'encoder_hidden_states':{0 :'batch_size'},
            'noise_pred':{0 :'batch_size'},
            },
            dynamo =False ,
            )

    if not onnx_path .exists ():
        raise FileNotFoundError (f"Exported diffusion ONNX model not found at: {onnx_path }")

    if device .startswith ("cuda"):
        denoiser .to ("cpu")
        torch .cuda .empty_cache ()

    print (f"[export_diffusion_to_onnx] ONNX export completed: {onnx_path }")
    return onnx_path 


def export_diffusion_text_encoder_to_onnx (
model_name :str ,
seq_len :int =77 ,
batch_size :int =1 ,
text_encoder_attr :str ="text_encoder",
tokenizer_attr :str ="tokenizer",
output_subdir :str ="text_encoder",
export_device :Optional [str ]=None ,
)->Path :
    """
    Export a Stable Diffusion text encoder to ONNX.
    """
    from diffusers import DiffusionPipeline 
    import torch 

    model_basename =model_name .split ("/")[-1 ].lower ().replace ("/","_")
    output_dir =_onnx_models_root ()/"diffusion"/model_basename /output_subdir 
    output_dir .mkdir (parents =True ,exist_ok =True )

    onnx_path =output_dir /"model.onnx"
    if onnx_path .exists ():
        return onnx_path 

    device =export_device or ("cuda"if torch .cuda .is_available ()else "cpu")
    dtype =torch .float16 if device =="cuda"else torch .float32 

    print (f"[export_diffusion_text_encoder_to_onnx] Loading pipeline: {model_name }")
    pipe =DiffusionPipeline .from_pretrained (
    model_name ,
    torch_dtype =dtype ,
    use_safetensors =True ,
    variant ="fp16"if dtype ==torch .float16 else None ,
    )
    text_encoder =getattr (pipe ,text_encoder_attr ,None )
    tokenizer =getattr (pipe ,tokenizer_attr ,None )
    if text_encoder is None or tokenizer is None :
        raise ValueError (f"Missing {text_encoder_attr } or {tokenizer_attr } in pipeline for export.")
    text_encoder =text_encoder .to (device =device ,dtype =dtype )
    text_encoder .eval ()


    max_pos =getattr (getattr (text_encoder ,"config",None ),"max_position_embeddings",None )
    if isinstance (max_pos ,int )and max_pos >0 and seq_len >max_pos :
        print (f"[warn] {text_encoder_attr } max_position_embeddings={max_pos }, requested seq_len={seq_len }. Clamping seq_len -> {max_pos } for export.")
        seq_len =max_pos 

    vocab_size =getattr (tokenizer ,"vocab_size",49408 )
    input_ids =torch .randint (
    low =0 ,
    high =vocab_size ,
    size =(batch_size ,seq_len ),
    device =device ,
    dtype =torch .long ,
    )

    print (f"  Starting ONNX export for {text_encoder_attr }...")
    torch .onnx .export (
    text_encoder ,
    input_ids ,
    str (onnx_path ),
    export_params =True ,
    opset_version =14 ,
    do_constant_folding =True ,
    input_names =["input_ids"],
    output_names =["last_hidden_state"],
    dynamic_axes ={
    "input_ids":{0 :"batch_size",1 :"seq_len"},
    "last_hidden_state":{0 :"batch_size",1 :"seq_len"},
    },
    dynamo =False ,
    )

    if not onnx_path .exists ():
        raise FileNotFoundError (f"Exported diffusion text encoder ONNX model not found at: {onnx_path }")

    if device .startswith ("cuda"):
        text_encoder .to ("cpu")
        torch .cuda .empty_cache ()

    print (f"[export_diffusion_text_encoder_to_onnx] ONNX export completed: {onnx_path }")
    return onnx_path 


def export_diffusion_text_encoders_to_onnx (
model_name :str ,
seq_len :int =77 ,
batch_size :int =1 ,
export_device :Optional [str ]=None ,
)->List [Tuple [str ,Path ]]:
    """
    Export all available text encoders in the pipeline to ONNX.
    Returns a list of (text_encoder_attr, onnx_path).
    """
    pairs =[
    ("text_encoder","tokenizer","text_encoder"),
    ("text_encoder_2","tokenizer_2","text_encoder_2"),
    ("text_encoder_3","tokenizer_3","text_encoder_3"),
    ]
    results :List [Tuple [str ,Path ]]=[]
    model_basename =model_name .split ("/")[-1 ].lower ().replace ("/","_")
    missing_pairs =[]
    for enc_attr ,tok_attr ,subdir in pairs :
        onnx_path =_onnx_models_root ()/"diffusion"/model_basename /subdir /"model.onnx"
        if onnx_path .exists ():
            results .append ((enc_attr ,onnx_path ))
        else :
            missing_pairs .append ((enc_attr ,tok_attr ,subdir ,onnx_path ))

    if results and not missing_pairs :
        return results 

    from diffusers import DiffusionPipeline 
    import torch 

    device =export_device or ("cuda"if torch .cuda .is_available ()else "cpu")
    dtype =torch .float16 if device =="cuda"else torch .float32 

    print (f"[export_diffusion_text_encoders_to_onnx] Loading pipeline: {model_name }")
    pipe =DiffusionPipeline .from_pretrained (
    model_name ,
    torch_dtype =dtype ,
    use_safetensors =True ,
    variant ="fp16"if dtype ==torch .float16 else None ,
    )
    for enc_attr ,tok_attr ,subdir ,onnx_path in missing_pairs :
        if getattr (pipe ,enc_attr ,None )is None or getattr (pipe ,tok_attr ,None )is None :
            continue 
        output_dir =_onnx_models_root ()/"diffusion"/model_basename /subdir 
        output_dir .mkdir (parents =True ,exist_ok =True )

        text_encoder =getattr (pipe ,enc_attr )
        tokenizer =getattr (pipe ,tok_attr )
        text_encoder =text_encoder .to (device =device ,dtype =dtype )
        text_encoder .eval ()

        max_pos =getattr (getattr (text_encoder ,"config",None ),"max_position_embeddings",None )
        if isinstance (max_pos ,int )and max_pos >0 and seq_len >max_pos :
            print (f"[warn] {enc_attr } max_position_embeddings={max_pos }, requested seq_len={seq_len }. Clamping seq_len -> {max_pos } for export.")
            export_seq_len =max_pos 
        else :
            export_seq_len =seq_len 

        vocab_size =getattr (tokenizer ,"vocab_size",49408 )
        input_ids =torch .randint (
        low =0 ,
        high =vocab_size ,
        size =(batch_size ,export_seq_len ),
        device =device ,
        dtype =torch .long ,
        )

        print (f"  Starting ONNX export for {enc_attr }...")
        torch .onnx .export (
        text_encoder ,
        input_ids ,
        str (onnx_path ),
        export_params =True ,
        opset_version =14 ,
        do_constant_folding =True ,
        input_names =["input_ids"],
        output_names =["last_hidden_state"],
        dynamic_axes ={
        "input_ids":{0 :"batch_size",1 :"seq_len"},
        "last_hidden_state":{0 :"batch_size",1 :"seq_len"},
        },
        dynamo =False ,
        )
        if not onnx_path .exists ():
            raise FileNotFoundError (f"Exported diffusion text encoder ONNX model not found at: {onnx_path }")

        if device .startswith ("cuda"):
            text_encoder .to ("cpu")
            torch .cuda .empty_cache ()

        results .append ((enc_attr ,onnx_path ))

    if not results :
        raise ValueError ("No text encoder/tokenizer pairs found in pipeline for export.")
    return results 


def export_diffusion_vae_decoder_to_onnx (
model_name :str ,
latent_height :int =64 ,
latent_width :int =64 ,
batch_size :int =1 ,
export_device :Optional [str ]=None ,
)->Path :
    """
    Export Stable Diffusion VAE decoder to ONNX.
    """
    from diffusers import DiffusionPipeline 
    import torch 

    model_basename =model_name .split ("/")[-1 ].lower ().replace ("/","_")
    output_dir =_onnx_models_root ()/"diffusion"/model_basename /"vae_decoder"
    output_dir .mkdir (parents =True ,exist_ok =True )

    onnx_path =output_dir /"model.onnx"
    if onnx_path .exists ():
        return onnx_path 

    device =export_device or ("cuda"if torch .cuda .is_available ()else "cpu")
    dtype =torch .float16 if device =="cuda"else torch .float32 

    print (f"[export_diffusion_vae_decoder_to_onnx] Loading pipeline: {model_name }")
    pipe =DiffusionPipeline .from_pretrained (
    model_name ,
    torch_dtype =dtype ,
    use_safetensors =True ,
    variant ="fp16"if dtype ==torch .float16 else None ,
    )
    vae =pipe .vae 
    vae =vae .to (device =device ,dtype =dtype )
    vae .eval ()

    latent_channels =getattr (getattr (vae ,"config",None ),"latent_channels",4 )
    latents =torch .randn (
    batch_size ,
    latent_channels ,
    latent_height ,
    latent_width ,
    device =device ,
    dtype =dtype ,
    )

    class VAEDecoderWrapper (torch .nn .Module ):
        def __init__ (self ,vae_module ):
            super ().__init__ ()
            self .vae =vae_module 

        def forward (self ,latents ):

            out =self .vae .decode (latents )
            if isinstance (out ,dict )and "sample"in out :
                return out ["sample"]
            if hasattr (out ,"sample"):
                return out .sample 
            return out 

    wrapped_vae =VAEDecoderWrapper (vae )
    wrapped_vae .eval ()

    print ("  Starting ONNX export for VAE decoder...")
    torch .onnx .export (
    wrapped_vae ,
    latents ,
    str (onnx_path ),
    export_params =True ,
    opset_version =14 ,
    do_constant_folding =True ,
    input_names =["latents"],
    output_names =["images"],
    dynamic_axes ={
    "latents":{0 :"batch_size"},
    "images":{0 :"batch_size"},
    },
    dynamo =False ,
    )

    if not onnx_path .exists ():
        raise FileNotFoundError (f"Exported diffusion VAE decoder ONNX model not found at: {onnx_path }")

    if device .startswith ("cuda"):
        vae .to ("cpu")
        torch .cuda .empty_cache ()

    print (f"[export_diffusion_vae_decoder_to_onnx] ONNX export completed: {onnx_path }")
    return onnx_path 

def analyze_onnx_model (
model_path :str ,
model_type :str ,
batch_size :int =1 ,
seq_len :int =1024 ,
img_height :int =224 ,
img_width :int =224 ,
latent_height :int =128 ,
latent_width :int =128 ,
hidden_size :int =2048 ,
dtype :str ="auto",
skip_flops :bool =False ,
gpu_execution_model :bool =False
)->Dict :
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
        dtype: Assumed runtime floating-point dtype for memory formulas (auto|fp16|bf16|fp32)
        skip_flops: Skip FLOPs calculation (default: False)
        gpu_execution_model: False (default) = ideal graph numbers. True = model what
                             a GPU actually executes/allocates (tensor-core padding,
                             lm_head reconstruction, cuDNN workspace margins) for
                             comparison against GPU measurements.
    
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
    dtype =normalize_dtype_hint (dtype )
    dtype_bytes =dtype_hint_to_bytes (dtype )

    onnx_path =find_onnx_model_path (model_type ,model_path )

    
    if onnx_path is None :
        if model_type =="llm":
            try :
                onnx_path =export_llm_to_onnx (model_path )
            except ModuleNotFoundError as exc :
                if str (exc ).startswith ("No module named 'optimum.exporters.onnx'"):
                    return analyze_llm_config_model (
                    model_name =model_path ,
                    batch_size =batch_size ,
                    seq_len =seq_len ,
                    dtype =dtype ,
                    skip_flops =skip_flops ,
                    )
                raise 
        elif model_type =="cv":
            onnx_path =export_cv_to_onnx (model_path ,img_height =img_height ,img_width =img_width )
        elif model_type =="diffusion":
        
            if "/"in model_path or Path (model_path ).exists ():
                if Path (model_path ).exists ():
                    onnx_path =Path (model_path )
                else :
                
                    onnx_path =export_diffusion_to_onnx (
                    model_path ,
                    latent_height =latent_height ,
                    latent_width =latent_width ,
                    batch_size =batch_size ,
                    seq_len =seq_len ,
                    hidden_size =hidden_size 
                    )
            else :
                raise FileNotFoundError (f"ONNX model not found: {model_path }. Please provide Hugging Face model name or direct path.")
        elif model_type =="rnn":
            onnx_path =export_rnn_to_onnx (model_path ,seq_len =seq_len ,batch_size =batch_size )
        elif model_type =="lstm":
            pass 
        elif model_type =="text-to-audio":
            onnx_path =export_text_to_audio_to_onnx (model_path ,seq_len =seq_len ,batch_size =batch_size )
        elif Path (model_path ).exists ():
            onnx_path =Path (model_path )
        else :
            raise FileNotFoundError (f"ONNX model not found: {model_path }")

    onnx_path_absolute =onnx_path .resolve ()
    try :
        onnx_stat =onnx_path_absolute .stat ()
    except FileNotFoundError :
        onnx_stat =None 

    cache_key =_analysis_cache_key ({
    "result_schema_version":9 ,
    "kind":"onnx_model",
    "onnx_path":str (onnx_path_absolute ),
    "onnx_mtime_ns":onnx_stat .st_mtime_ns if onnx_stat else None ,
    "onnx_size":onnx_stat .st_size if onnx_stat else None ,
    "model_type":model_type ,
    "batch_size":batch_size ,
    "seq_len":seq_len ,
    "img_height":img_height ,
    "img_width":img_width ,
    "latent_height":latent_height ,
    "latent_width":latent_width ,
    "hidden_size":hidden_size ,
    "dtype":dtype ,
    "skip_flops":skip_flops ,
    "gpu_execution_model":gpu_execution_model ,
    })
    cached =_load_analysis_cache (cache_key )
    if cached is not None :
        return cached 

        
    model =onnx .load (str (onnx_path_absolute ),load_external_data =False )

    result ={
    'model_path':str (onnx_path_absolute ),
    'model_type':model_type ,
    'batch_size':batch_size ,
    'dtype':dtype ,
    }

    
    if model_type =="cv":
        memory_result =analyze_cv_model (
        model =model ,
        onnx_path =str (onnx_path_absolute ),
        batch_size =batch_size ,
        img_height =img_height ,
        img_width =img_width ,
        channels =3 ,
        bytes_per_elem =4 ,
        float_dtype_size_override =dtype_bytes ,
        gpu_execution_model =gpu_execution_model ,
        )
        result .update ({
        'weight_memory_mb':memory_result ['weight_memory_mb'],
        'input_memory_mb':memory_result ['input_memory_mb'],
        'output_memory_mb':memory_result ['output_memory_mb'],
        'activation_buffer_mb':memory_result ['activation_buffer_mb'],
        'total_memory_mb':memory_result ['total_memory_mb'],
        })

    elif model_type =="llm":
        memory_result =analyze_llm_model (
        model =model ,
        onnx_path =str (onnx_path_absolute ),
        batch_size =batch_size ,
        seq_len =seq_len ,
        bytes_per_elem =4 ,
        float_dtype_size_override =dtype_bytes ,
        gpu_execution_model =gpu_execution_model ,
        )
        result .update ({
        'weight_memory_gb':memory_result ['weight_memory_gb'],
        'kv_cache_gb':memory_result ['kv_cache_gb'],
        'input_memory_mb':memory_result ['input_memory_mb'],
        'output_memory_mb':memory_result ['output_memory_mb'],
        'total_memory_gb':memory_result ['total_memory_gb'],
        'num_layers':memory_result ['num_layers'],
        'hidden_dim':memory_result ['hidden_dim'],
        })

    elif model_type =="diffusion":
        memory_result =analyze_diffusion_model (
        model =model ,
        onnx_path =str (onnx_path_absolute ),
        batch_size =batch_size ,
        latent_height =latent_height ,
        latent_width =latent_width ,
        seq_len =seq_len ,
        hidden_size =hidden_size ,
        bytes_per_elem =2 ,
        float_dtype_size_override =dtype_bytes ,
        )
        result .update ({
        'weight_memory_mb':memory_result ['weight_memory_mb'],
        'input_memory_mb':memory_result ['input_memory_mb'],
        'output_memory_mb':memory_result ['output_memory_mb'],
        'activation_buffer_mb':memory_result ['activation_buffer_mb'],
        'total_memory_mb':memory_result ['total_memory_mb'],
        })

    elif model_type =="rnn":
        memory_result =analyze_rnn_model (
        model =model ,
        onnx_path =str (onnx_path_absolute ),
        batch_size =batch_size ,
        seq_len =seq_len ,
        bytes_per_elem =4 ,
        float_dtype_size_override =dtype_bytes ,
        )
        result .update ({
        'weight_memory_gb':memory_result ['weight_memory_gb'],
        'state_memory_mb':memory_result ['state_memory_mb'],
        'input_memory_mb':memory_result ['input_memory_mb'],
        'output_memory_mb':memory_result ['output_memory_mb'],
        'total_memory_gb':memory_result ['total_memory_gb'],
        'num_layers':memory_result ['num_layers'],
        'hidden_dim':memory_result ['hidden_dim'],
        })

    elif model_type =="text-to-audio":
        memory_result =analyze_text_to_audio_model (
        model =model ,
        onnx_path =str (onnx_path_absolute ),
        batch_size =batch_size ,
        seq_len =seq_len ,
        bytes_per_elem =4 ,
        float_dtype_size_override =dtype_bytes ,
        )
        result .update ({
        'weight_memory_gb':memory_result ['weight_memory_gb'],
        'input_memory_mb':memory_result ['input_memory_mb'],
        'output_memory_mb':memory_result ['output_memory_mb'],
        'total_memory_gb':memory_result ['total_memory_gb'],
        })

        
    if not skip_flops :
        if model_type =="cv":
            total_flops ,flops_by_op =calculate_total_flops (
            model ,
            batch_size =batch_size ,
            seq_len =seq_len ,
            img_height =img_height ,
            img_width =img_width ,
            channels =3 ,
            model_type ="cv",
            gpu_execution_model =gpu_execution_model
            )
        elif model_type =="diffusion":
            total_flops ,flops_by_op =calculate_total_flops (
            model ,
            batch_size =batch_size ,
            seq_len =seq_len ,
            img_height =0 ,
            img_width =0 ,
            channels =3 ,
            latent_height =latent_height ,
            latent_width =latent_width ,
            hidden_size =hidden_size ,
            model_type ="diffusion",
            gpu_execution_model =gpu_execution_model
            )
        elif model_type =="rnn":
            total_flops ,flops_by_op =calculate_total_flops (
            model ,
            batch_size =batch_size ,
            seq_len =seq_len ,
            img_height =0 ,
            img_width =0 ,
            channels =3 ,
            model_type ="rnn"
            )
        elif model_type =="text-to-audio":
            total_flops ,flops_by_op =calculate_total_flops (
            model ,
            batch_size =batch_size ,
            seq_len =seq_len ,
            img_height =0 ,
            img_width =0 ,
            channels =3 ,
            model_type ="text-to-audio",
            matmul_weight_only =True 
            )
        else :
            total_flops ,flops_by_op =calculate_total_flops (
            model ,
            batch_size =batch_size ,
            seq_len =seq_len ,
            img_height =0 ,
            img_width =0 ,
            channels =3 ,
            model_type ="llm",
            gpu_execution_model =gpu_execution_model
            )

        result .update ({
        'flops':total_flops /1e9 ,
        'flops_by_op':flops_by_op ,
        })

    _save_analysis_cache (cache_key ,result )
    return result 


def analyze_stable_diffusion_components (
model_name :str ,
batch_size :int =1 ,
img_height :int =512 ,
img_width :int =512 ,
latent_height :int =64 ,
latent_width :int =64 ,
seq_len :int =77 ,
hidden_size :int =2048 ,
num_inference_steps :int =1 ,
dtype :str ="auto",
export_device :Optional [str ]=None ,
skip_flops :bool =False ,
)->Dict :
    """
    Export Stable Diffusion components (Text Encoder, UNet, VAE Decoder) to ONNX,
    analyze memory/FLOPs per component, and return the aggregated result.
    """
    dtype =normalize_dtype_hint (dtype )
    dtype_bytes =dtype_hint_to_bytes (dtype )

    cache_key =_analysis_cache_key ({
    "kind":"sd_components",
    "model_name":model_name ,
    "batch_size":batch_size ,
    "img_height":img_height ,
    "img_width":img_width ,
    "latent_height":latent_height ,
    "latent_width":latent_width ,
    "seq_len":seq_len ,
    "hidden_size":hidden_size ,
    "num_inference_steps":num_inference_steps ,
    "dtype":dtype ,
    "skip_flops":skip_flops ,
    "export_device":export_device ,
    })
    cached =_load_analysis_cache (cache_key )
    if cached is not None :
        return cached 


    text_onnx_list =export_diffusion_text_encoders_to_onnx (
    model_name =model_name ,
    seq_len =seq_len ,
    batch_size =batch_size ,
    export_device =export_device ,
    )
    denoiser_onnx =export_diffusion_to_onnx (
    model_name =model_name ,
    latent_height =latent_height ,
    latent_width =latent_width ,
    batch_size =batch_size ,
    seq_len =seq_len ,
    hidden_size =hidden_size ,
    export_device =export_device ,
    )
    vae_onnx =export_diffusion_vae_decoder_to_onnx (
    model_name =model_name ,
    latent_height =latent_height ,
    latent_width =latent_width ,
    batch_size =batch_size ,
    export_device =export_device ,
    )




    text_encoder_results =[]
    for enc_attr ,text_onnx in text_onnx_list :
        text_model =onnx .load (str (text_onnx ),load_external_data =False )
        text_res =analyze_llm_model (
        model =text_model ,
        onnx_path =str (text_onnx ),
        batch_size =batch_size ,
        seq_len =seq_len ,
        bytes_per_elem =4 ,
        float_dtype_size_override =dtype_bytes ,
        )

        if not skip_flops :
            text_total_flops ,_ =calculate_total_flops (
            text_model ,
            batch_size =batch_size ,
            seq_len =seq_len ,
            img_height =0 ,
            img_width =0 ,
            channels =1 ,
            model_type ="llm",
            )

            text_res ["flops"]=text_total_flops /1e9 
        text_res ["name"]=enc_attr 
        text_encoder_results .append (text_res )


    denoiser_type ="unet"
    try :
    
        parent =Path (str (denoiser_onnx )).parent .name .lower ()
        if parent in ("transformer","unet"):
            denoiser_type =parent 
    except Exception :
        pass 

    denoiser_res =analyze_onnx_model (
    model_path =str (denoiser_onnx ),
    model_type ="diffusion",
    batch_size =batch_size ,
    seq_len =seq_len ,
    latent_height =latent_height ,
    latent_width =latent_width ,
    hidden_size =hidden_size ,
    dtype =dtype ,
    skip_flops =skip_flops ,
    )
    vae_res =analyze_onnx_model (
    model_path =str (vae_onnx ),
    model_type ="diffusion",
    batch_size =batch_size ,
    seq_len =seq_len ,
    latent_height =latent_height ,
    latent_width =latent_width ,
    hidden_size =hidden_size ,
    dtype =dtype ,
    skip_flops =skip_flops ,
    )


    def mb_to_bytes (mb :float )->float :
        return mb *1024 **2 

    def gb_to_bytes (gb :float )->float :
        return gb *1024 **3 

        
    text_weight_bytes =0.0 
    text_act_bytes =0.0 
    text_flops_g =0.0 
    for text_res in text_encoder_results :
        text_weight_bytes +=gb_to_bytes (text_res .get ("weight_memory_gb",0.0 ))

        text_act_bytes +=mb_to_bytes (text_res .get ("activation_buffer_mb",0.0 ))
        text_flops_g +=float (text_res .get ("flops",0.0 ))


    denoiser_weight_bytes =mb_to_bytes (denoiser_res .get ("weight_memory_mb",0.0 ))
    denoiser_act_bytes =mb_to_bytes (denoiser_res .get ("activation_buffer_mb",0.0 ))

    vae_weight_bytes =mb_to_bytes (vae_res .get ("weight_memory_mb",0.0 ))
    vae_act_bytes =mb_to_bytes (vae_res .get ("activation_buffer_mb",0.0 ))

    total_weight_bytes =text_weight_bytes +denoiser_weight_bytes +vae_weight_bytes 




    component_activations =[text_act_bytes ,denoiser_act_bytes ,vae_act_bytes ]
    total_act_bytes_sum =sum (component_activations )

    total_weight_mb =total_weight_bytes /MB_CONVERSION_FACTOR 
    total_act_mb =total_act_bytes_sum /MB_CONVERSION_FACTOR 
    total_memory_mb =total_weight_mb +total_act_mb 

    total_flops_g =0.0 
    if not skip_flops :
        steps =max (1 ,int (num_inference_steps ))
        denoiser_per_step =float (denoiser_res .get ("flops",0.0 ))
        denoiser_total =denoiser_per_step *steps 
        denoiser_res ["flops_total_gflops"]=denoiser_total 
        total_flops_g =text_flops_g +denoiser_total +float (vae_res .get ("flops",0.0 ))

    result ={
    "model_name":model_name ,
    "batch_size":batch_size ,
    "img_height":img_height ,
    "img_width":img_width ,
    "latent_height":latent_height ,
    "latent_width":latent_width ,
    "seq_len":seq_len ,
    "hidden_size":hidden_size ,
    "num_inference_steps":num_inference_steps ,
    "dtype":dtype ,
    "text_encoder":{
    "weight_memory_gb":text_weight_bytes /GB_CONVERSION_FACTOR ,
    "activation_buffer_mb":text_act_bytes /MB_CONVERSION_FACTOR ,
    "flops":text_flops_g ,
    },
    "text_encoders":text_encoder_results ,
    
    "denoiser_type":denoiser_type ,
    "denoiser":denoiser_res ,

    "unet":denoiser_res ,
    "vae_decoder":vae_res ,
    "total":{
    "weight_memory_mb":total_weight_mb ,
    "activation_memory_mb":total_act_mb ,
    "total_memory_mb":total_memory_mb ,
    "flops_gflops":total_flops_g ,
    },
    }
    _save_analysis_cache (cache_key ,result )
    return result 
