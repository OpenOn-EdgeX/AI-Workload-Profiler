#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ONNX model analysis main script
"""

import argparse
import sys

from onnx_analyzer import analyze_onnx_model, analyze_stable_diffusion_components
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
        "--text_seq_len",
        dest="seq_len",
        type=int,
        help="Alias for -seq_len (diffusion text encoder length)",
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
        "--num_inference_steps",
        type=int,
        default=1,
        help="For diffusion: multiply denoiser FLOPs by this many steps (default: 1)",
    )
    parser.add_argument(
        "--export_device",
        type=str,
        default=None,
        help="Device for ONNX export (e.g., cpu, cuda, cuda:0, cuda:1). Default: cuda if available",
    )
    parser.add_argument(
        "--skip_flops",
        action="store_true",
        help="Skip FLOPs calculation (memory analysis only)",
    )
    parser.add_argument(
        "--gpu",
        action="store_true",
        help="Model actual GPU execution (tensor-core padding, lm_head reconstruction, "
             "cuDNN workspace margins) instead of ideal graph numbers. Use when "
             "comparing against GPU measurements (ncu / torch.cuda peak).",
    )
    parser.add_argument(
        "--sd_components",
        action="store_true",
        help="For model_type=diffusion: analyze text encoder, UNet, VAE decoder separately and aggregate",
    )
    parser.add_argument(
        "--target",
        type=str,
        default="generic",
        choices=["generic", "rngd"],
        help="Analysis target: generic (virtual resource pool) or rngd (Furiosa NPU)",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bf16",
        choices=["bf16", "fp16", "fp8", "int8", "fp32"],
        help="Target dtype for --target rngd (default: bf16)",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Show per-op breakdown (--target rngd)",
    )

    args = parser.parse_args()
    
    try:
        # Set default/derived shapes for diffusion models
        if args.model_type == "diffusion":
            # Seq len: 사용자가 입력으로 조절할 수 있게 둔다.
            # (단, 실제 export 단계에서는 모델 text encoder의 max_position_embeddings를 넘으면 실패하므로,
            #  onnx_analyzer 쪽에서 모델 config 기반으로 검증/클램프한다.)
            if args.seq_len == 1024:
                seq_len = 77
            else:
                seq_len = args.seq_len
            if seq_len > 77:
                print(f"[warn] diffusion seq_len={seq_len} requested. Many SD text encoders cap at 77; export may clamp to model limit.")

            # Image size default: diffusion은 통상 512x512 기준이므로, 사용자가 안 줬으면 512로 가정
            img_height = args.img_height
            img_width = args.img_width
            if "-img_height" not in sys.argv and "--image_height" not in sys.argv:
                img_height = 512
            if "-img_width" not in sys.argv and "--image_width" not in sys.argv:
                img_width = 512

            # Latent size default: 사용자가 latent를 안 줬으면 img/8로 계산
            latent_height = args.latent_height
            latent_width = args.latent_width
            if "-latent_height" not in sys.argv:
                latent_height = img_height // 8
            if "-latent_width" not in sys.argv:
                latent_width = img_width // 8
        else:
            seq_len = args.seq_len
            img_height = args.img_height
            img_width = args.img_width
            latent_height = args.latent_height
            latent_width = args.latent_width
        
        if args.target == "rngd":
            # RNGD has no ONNX frontend; the graph is used only as a static
            # description, so this path reports coverage and a roofline
            # estimate instead of a virtual-resource recommendation.
            from rngd_analyzer import analyze_for_rngd, format_report

            report = analyze_for_rngd(
                model_path=args.model_name,
                model_type=args.model_type,
                batch_size=args.batch_size,
                seq_len=seq_len,
                img_height=img_height,
                img_width=img_width,
                latent_height=latent_height,
                latent_width=latent_width,
                hidden_size=args.hidden_size,
                dtype=args.dtype,
            )
            for line in format_report(report, verbose=args.verbose):
                print(line)
            return 0

        if args.model_type == "diffusion" and args.sd_components:
            # Stable Diffusion 전체 구성요소(Text encoder / UNet / VAE decoder) 분리 분석
            sd_res = analyze_stable_diffusion_components(
                model_name=args.model_name,
                batch_size=args.batch_size,
                img_height=img_height,
                img_width=img_width,
                latent_height=latent_height,
                latent_width=latent_width,
                seq_len=seq_len,
                hidden_size=args.hidden_size,
                num_inference_steps=args.num_inference_steps,
                export_device=args.export_device,
                skip_flops=args.skip_flops,
            )

            total_res = sd_res["total"]

            print("Memory:")
            print(f"  weight: {total_res['weight_memory_mb']:.2f} MB")
            print(f"  activation: {total_res['activation_memory_mb']:.2f} MB")
            print(f"  total: {total_res['total_memory_mb']:.2f} MB")

            if not args.skip_flops:
                print("FLOPs:")
                print(f"  flops: {total_res['flops_gflops']:.2f} GFLOPs")

            # HW 추천은 전체 합산 FLOPs/메모리 기준으로 한 번만 수행
            if not args.skip_flops and total_res["flops_gflops"] > 0:
                total_flops = total_res["flops_gflops"] * 1e9
                # weight/activation 메모리만 합산 기준으로 사용
                weight_bytes = total_res["weight_memory_mb"] * 1024**2
                activation_bytes = total_res["activation_memory_mb"] * 1024**2
                kv_cache_bytes = 0

                device_type, scores, messages, power_w, energy_j = recommend_hardware(
                    model_params=0,
                    total_flops=total_flops,
                    activation_mem=activation_bytes,
                    weight_mem=weight_bytes,
                    seq_len=seq_len,
                    kv_cache_mem=kv_cache_bytes,
                    model_type="diffusion",
                    verbose=False,
                )

                print("HW Recommendation (based on total SD components):")
                for line in messages:
                    print(f"  {line}")
            
            # --sd_components를 사용할 때는 여기서 종료
            return 0
        else:
            # 기존 단일 ONNX 모델 분석 경로
            result = analyze_onnx_model(
                model_path=args.model_name,
                model_type=args.model_type,
                batch_size=args.batch_size,
                seq_len=seq_len,
                img_height=img_height,
                img_width=img_width,
                latent_height=latent_height,
                latent_width=latent_width,
                hidden_size=args.hidden_size,
                skip_flops=args.skip_flops,
                gpu_execution_model=args.gpu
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
            print(f"  activation: {result['activation_buffer_mb']:.2f} MB")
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
