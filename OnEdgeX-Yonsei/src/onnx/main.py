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
  
  # Diffusion model analysis
  python main.py -model_type diffusion -model_name ./path/to/unet.onnx -latent_height 128 -latent_width 128 -seq_len 77
  
  # Direct path specification
  python main.py -model_type cv -model_name ./path/to/model.onnx
        """
    )
    parser.add_argument(
        "-model_type",
        type=str,
        required=True,
        choices=["cv", "llm", "diffusion", "rnn", "lstm", "text-to-audio"],
        help="Model type: cv (computer vision), llm (language model), diffusion (diffusion model), or rnn (recurrent neural network)",
    )
    parser.add_argument(
        "-model_name",
        type=str,
        required=True,
        help="Model name or path (cv: resnet50, etc. / llm: Qwen/Qwen3-0.6B, etc. / diffusion: path to ONNX model)",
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
        help="Sequence length for LLM models (default: 1024) or diffusion encoder_hidden_states (default: 77)",
    )
    parser.add_argument(
        "-latent_height",
        type=int,
        default=128,
        help="Latent height for diffusion models (default: 128, corresponds to 1024x1024 image)",
    )
    parser.add_argument(
        "-latent_width",
        type=int,
        default=128,
        help="Latent width for diffusion models (default: 128, corresponds to 1024x1024 image)",
    )
    parser.add_argument(
        "-hidden_size",
        type=int,
        default=2048,
        help="Hidden size for diffusion encoder_hidden_states (default: 2048 for SD XL)",
    )
    parser.add_argument(
        "--skip_flops",
        action="store_true",
        help="Skip FLOPs calculation (memory analysis only)",
    )
    
    args = parser.parse_args()
    
    try:
        # Set default seq_len for diffusion models
        if args.model_type == "diffusion" and args.seq_len == 1024:
            seq_len = 77  # Default for diffusion encoder_hidden_states
        else:
            seq_len = args.seq_len
        
        result = analyze_onnx_model(
            model_path=args.model_name,
            model_type=args.model_type,
            batch_size=args.batch_size,
            seq_len=seq_len,
            img_height=args.img_height,
            img_width=args.img_width,
            latent_height=args.latent_height,
            latent_width=args.latent_width,
            hidden_size=args.hidden_size,
            skip_flops=args.skip_flops
        )
        
        print("Memory:")
        if args.model_type == "cv":
            print(f"  weight: {result['weight_memory_mb']:.2f} MB")
            print(f"  input: {result['input_memory_mb']:.2f} MB")
            print(f"  output: {result['output_memory_mb']:.2f} MB")
            print(f"  total: {result['total_memory_mb']:.2f} MB")
        elif args.model_type == "diffusion":
            print(f"  weight: {result['weight_memory_mb']:.2f} MB")
            print(f"  input: {result['input_memory_mb']:.2f} MB")
            print(f"  output: {result['output_memory_mb']:.2f} MB")
            print(f"  total: {result['total_memory_mb']:.2f} MB")
        elif args.model_type == "rnn":
            print(f"  weight: {result['weight_memory_gb']:.2f} GB")
            print(f"  state: {result['state_memory_mb']:.2f} MB")
            print(f"  input: {result['input_memory_mb']:.2f} MB")
            print(f"  output: {result['output_memory_mb']:.2f} MB")
            print(f"  total: {result['total_memory_gb']:.2f} GB")
        elif args.model_type == "text-to-audio":
            print(f"  weight: {result['weight_memory_gb']:.2f} GB")
            # print(f"  kv cache: {result['kv_cache_gb']:.2f} GB")
            print(f"  input: {result['input_memory_mb']:.2f} MB")
            print(f"  output: {result['output_memory_mb']:.2f} MB")
            print(f"  total: {result['total_memory_gb']:.2f} GB")
        else:  # llm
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
            elif args.model_type == "diffusion":
                weight_bytes = result["weight_memory_mb"] * 1024**2
                activation_bytes = result["output_memory_mb"] * 1024**2
                kv_cache_bytes = 0
            elif args.model_type == "rnn":
                weight_bytes = result["weight_memory_gb"] * 1024**3
                activation_bytes = result["output_memory_mb"] * 1024**2
                kv_cache_bytes = result["state_memory_mb"] * 1024**2  # Use state instead of KV cache
            elif args.model_type == "text-to-audio":
                weight_bytes = result["weight_memory_gb"] * 1024**3
                activation_bytes = result["output_memory_mb"] * 1024**2
                kv_cache_bytes = 0
            else:  # llm
                weight_bytes = result["weight_memory_gb"] * 1024**3
                activation_bytes = result["output_memory_mb"] * 1024**2
                kv_cache_bytes = result["kv_cache_gb"] * 1024**3


            device_type, scores, messages, power_w, energy_j = recommend_hardware(
                model_params=0,
                total_flops=total_flops,
                activation_mem=activation_bytes,
                weight_mem=weight_bytes,
                seq_len=seq_len if args.model_type in ["llm", "diffusion", "rnn"] else args.img_height,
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
