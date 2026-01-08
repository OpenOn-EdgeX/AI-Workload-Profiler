#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONNX model analysis main script
"""

import argparse
import sys

from onnx_analyzer import analyze_onnx_model
from hw_recommend import recommend_hardware


def main():
    """Command line interface"""
    parser = argparse.ArgumentParser(
        description="ONNX model memory usage and FLOPs analysis + HW recommendation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # CV model analysis
  python main.py -model_type cv -model_name resnet50
  
  # LLM model analysis
  python main.py -model_type llm -model_name Qwen/Qwen3-0.6B -seq_len 512
  
  # Direct path specification
  python main.py -model_type cv -model_name ./path/to/model.onnx
        """
    )
    parser.add_argument(
        "-model_type",
        type=str,
        required=True,
        choices=["cv", "llm"],
        help="Model type: cv (computer vision) or llm (language model)",
    )
    parser.add_argument(
        "-model_name",
        type=str,
        required=True,
        help="Model name or path (cv: resnet50, etc. / llm: Qwen/Qwen3-0.6B, etc.)",
    )
    parser.add_argument(
        "-batch_size",
        type=int,
        default=1,
        help="Batch size (default: 1)",
    )
    parser.add_argument(
        "-img_height", "--image_height",
        dest="img_height",
        type=int,
        default=224,
        help="Image height for CV models (default: 224)",
    )
    parser.add_argument(
        "-img_width", "--image_width",
        dest="img_width",
        type=int,
        default=224,
        help="Image width for CV models (default: 224)",
    )
    parser.add_argument(
        "-seq_len",
        type=int,
        default=1024,
        help="Sequence length for LLM models (default: 1024)",
    )
    parser.add_argument(
        "--skip_flops",
        action="store_true",
        help="Skip FLOPs calculation (memory analysis only)",
    )
    
    args = parser.parse_args()
    
    try:
        result = analyze_onnx_model(
            model_path=args.model_name,
            model_type=args.model_type,
            batch_size=args.batch_size,
            seq_len=args.seq_len,
            img_height=args.img_height,
            img_width=args.img_width,
            skip_flops=args.skip_flops
        )
        
        print("Memory:")
        if args.model_type == "cv":
            print(f"  weight: {result['weight_memory_mb']:.2f} MB")
            print(f"  input: {result['input_memory_mb']:.2f} MB")
            print(f"  output: {result['output_memory_mb']:.2f} MB")
            print(f"  total: {result['total_memory_mb']:.2f} MB")
        else:
            print(f"  weight: {result['weight_memory_gb']:.2f} GB")
            print(f"  kv cache: {result['kv_cache_gb']:.2f} GB")
            print(f"  input: {result['input_memory_mb']:.2f} MB")
            print(f"  output: {result['output_memory_mb']:.2f} MB")
            print(f"  total: {result['total_memory_gb']:.2f} GB")
        
        if not args.skip_flops:
            print("FLOPs:")
            print(f"  flops: {result['flops']:.2f} GFLOPs")

            total_flops = result["flops"] * 1e9
            if args.model_type == "cv":
                weight_bytes = result["weight_memory_mb"] * 1024**2
                activation_bytes = result["output_memory_mb"] * 1024**2
                kv_cache_bytes = 0
            else:
                weight_bytes = result["weight_memory_gb"] * 1024**3
                activation_bytes = result["output_memory_mb"] * 1024**2
                kv_cache_bytes = result["kv_cache_gb"] * 1024**3


            device_type, scores, messages, power_w, energy_j = recommend_hardware(
                model_params=0,
                total_flops=total_flops,
                activation_mem=activation_bytes,
                weight_mem=weight_bytes,
                seq_len=args.seq_len if args.model_type == "llm" else args.img_height,
                kv_cache_mem=kv_cache_bytes,
                model_type=args.model_type,
                verbose=False,
            )

            print("HW Recommendation:")
            for line in messages:
                print(f"  {line}")
        
        return 0
        
    except Exception as e:
        print(f"Error: {e}")
        return 1


if __name__ == "__main__":
    sys.exit(main())
