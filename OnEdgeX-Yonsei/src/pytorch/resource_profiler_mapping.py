import torch
import pandas as pd
import argparse
import json
import os
from pathlib import Path
from llm_forward_pass import (
    run_profiled_forward_pass,
    calculate_llm_memory_and_flops,
    save_llm_profile_data,
    load_llm_profile_data,
    calculate_from_llm_profile
)
from cv_forward_pass import (
    run_cv_profiled_forward_pass,
    calculate_cv_memory_and_flops,
    save_cv_profile_data,
    load_cv_profile_data,
    calculate_from_cv_profile
)
from hw_recommend import recommend_hardware


def main():
    # =========================
    # Parse command line arguments
    # =========================
    parser = argparse.ArgumentParser(description='Profile model memory and FLOPs usage')
    parser.add_argument('--model', '-m', type=str, default="Qwen/Qwen3-0.6B",
                        help='Model name (LLM: HuggingFace name, CV: YOLOv8 path like yolov8n.pt)')
    parser.add_argument('--dtype', '-d', type=str, default="fp16", choices=["fp16", "fp32"],
                        help='Data type (default: fp16)')
    parser.add_argument('--model_type', '-t', type=str, default="llm", choices=["llm", "cv"],
                        help='Model type: llm or cv (default: llm)')
    parser.add_argument('--seq_len', '-s', type=int, default=1,
                        help='LLM: sequence length (default: 1)')
    parser.add_argument('--img_size', '-i', type=int, default=640,
                        help='CV: image size (default: 640)')
    parser.add_argument('--verbose', '-v', action='store_true',
                        help='Show detailed hardware recommendation (default: show only best option)')
    args = parser.parse_args()

    # =========================
    # User parameters
    # =========================
    MODEL_NAME = args.model
    DTYPE_BYTES = 2 if args.dtype == "fp16" else 4
    MODEL_TYPE = args.model_type
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # =========================
    # LLM or CV 분기 처리
    # =========================
    if MODEL_TYPE == "llm":
        SEQ_LEN = args.seq_len
        profile_data = load_llm_profile_data(MODEL_NAME, args.dtype, log_dir="log")
    else:  # CV
        IMG_SIZE = args.img_size
        profile_data = load_cv_profile_data(MODEL_NAME, args.dtype, IMG_SIZE, log_dir="log")
    
    # 모델 타입별 처리
    if MODEL_TYPE == "llm":
        need_to_run = profile_data is None
        run_seq_len = 1
        
        if need_to_run:
            print(f"🔄 LLM 프로파일링 실행 중... (seq_len=1)")
            records, module_records, model, config, tokenizer = run_profiled_forward_pass(
                model_name=MODEL_NAME, seq_len=run_seq_len, dtype_bytes=DTYPE_BYTES, device=DEVICE
            )
        else:
            print(f"📂 저장된 LLM 데이터 사용 중 (seq_len=1 → {SEQ_LEN})")
            records, module_records, model, config, tokenizer = None, None, None, None, None
    else:  # CV
        need_to_run = profile_data is None
        run_img_size = IMG_SIZE
        
        if need_to_run:
            print(f"🔄 CV 프로파일링 실행 중... (img_size={IMG_SIZE})")
            records, module_records, model, config, tokenizer = run_cv_profiled_forward_pass(
                model_name=MODEL_NAME, img_size=run_img_size, dtype_bytes=DTYPE_BYTES, device=DEVICE
            )
        else:
            print(f"📂 저장된 CV 데이터 사용 중 (img_size={IMG_SIZE})")
            records, module_records, model, config, tokenizer = None, None, None, None, None
    
    if need_to_run:
        # DataFrame 생성
        df_ops = pd.DataFrame(records)
        if len(df_ops) > 0:
            df_ops["FLOPs_M"] = df_ops["FLOPs"] / 1e6
            df_ops["activation_memory_KB"] = df_ops["activation_memory_bytes"] / 1024

        df_modules = pd.DataFrame(module_records)
        if len(df_modules) > 0:
            df_modules["FLOPs_M"] = df_modules["FLOPs"] / 1e6
            df_modules["activation_memory_KB"] = df_modules["activation_memory_bytes"] / 1024
            df_modules["weight_memory_KB"] = df_modules["weight_memory_bytes"] / 1024

        if MODEL_TYPE == "llm":
            # LLM 계산 및 저장
            results = calculate_llm_memory_and_flops(
                config=config, df_ops=df_ops, df_modules=df_modules,
                model=model, seq_len=run_seq_len, dtype_bytes=DTYPE_BYTES
            )
            
            total_weight_memory = results['weight_memory']
            total_activation_memory = results['activation_memory']
            kv_cache_memory = results['kv_cache_memory']
            total_memory_without_kv = results['total_memory_without_kv']
            total_memory_with_kv = results['total_memory_with_kv']
            total_flops = results['total_flops']
            model_params = results['model_params']
            
            save_llm_profile_data(
                model_name=MODEL_NAME, dtype=args.dtype, config=config,
                df_ops=df_ops, df_modules=df_modules, model_params=model_params,
                total_weight_memory=total_weight_memory,
                activation_memory_per_token=total_activation_memory,
                flops_per_token=total_flops, log_dir="log"
            )
            
            if SEQ_LEN != 1:
                profile_data = load_llm_profile_data(MODEL_NAME, args.dtype, log_dir="log")
                if profile_data:
                    calc = calculate_from_llm_profile(profile_data, SEQ_LEN, DTYPE_BYTES)
                    if calc:
                        total_weight_memory = calc['weight_memory']
                        total_activation_memory = calc['activation_memory']
                        kv_cache_memory = calc['kv_cache_memory']
                        total_memory_without_kv = calc['total_memory_without_kv']
                        total_memory_with_kv = calc['total_memory_with_kv']
                        total_flops = calc['total_flops']
                        model_params = calc['model_params']
        else:
            # CV 계산 및 저장
            results = calculate_cv_memory_and_flops(
                config=config, df_ops=df_ops, df_modules=df_modules,
                model=model, img_size=run_img_size, dtype_bytes=DTYPE_BYTES
            )
            
            total_weight_memory = results['weight_memory']
            total_activation_memory = results['activation_memory']
            kv_cache_memory = 0
            total_memory_without_kv = results['total_memory_without_kv']
            total_memory_with_kv = results['total_memory_with_kv']
            total_flops = results['total_flops']
            model_params = results['model_params']
            
            save_cv_profile_data(
                model_name=MODEL_NAME, dtype=args.dtype, img_size=run_img_size,
                config=config, df_ops=df_ops, df_modules=df_modules,
                model_params=model_params, total_weight_memory=total_weight_memory,
                activation_memory=total_activation_memory, flops=total_flops, log_dir="log"
            )
    else:
        # 저장된 데이터 사용
        if MODEL_TYPE == "llm":
            calculated = calculate_from_llm_profile(profile_data, SEQ_LEN, DTYPE_BYTES)
            if calculated is None:
                print("❌ LLM 프로파일링 데이터 계산 실패")
                return
        else:
            calculated = calculate_from_cv_profile(profile_data, IMG_SIZE, DTYPE_BYTES)
            if calculated is None:
                print("❌ CV 프로파일링 데이터 계산 실패")
                return
        
        total_weight_memory = calculated['weight_memory']
        total_activation_memory = calculated['activation_memory']
        kv_cache_memory = calculated.get('kv_cache_memory', 0)
        total_memory_without_kv = calculated['total_memory_without_kv']
        total_memory_with_kv = calculated['total_memory_with_kv']
        total_flops = calculated['total_flops']
        model_params = calculated['model_params']

    # Get hardware recommendation
    seq_len_for_hw = SEQ_LEN if MODEL_TYPE == "llm" else IMG_SIZE
    recommended_hw, hw_scores, hw_reasoning, power_w, energy_j = recommend_hardware(
        model_params=model_params,
        total_flops=total_flops,
        activation_mem=total_activation_memory,
        weight_mem=total_weight_memory,
        seq_len=seq_len_for_hw,
        kv_cache_mem=kv_cache_memory,
        model_type=MODEL_TYPE,
        verbose=args.verbose
    )

    # =========================
    # 핵심 결과 출력
    # =========================
    if args.verbose:
        # Verbose 모드: 메모리 정보 + 상세 하드웨어 추천
        print(f"\n📊 Memory Requirements:")
        print(f"  Weight Memory:     {total_weight_memory/1024/1024:>10.2f} MB")
        print(f"  Activation Memory: {total_activation_memory/1024/1024:>10.2f} MB")
        print(f"  KV Cache Memory:   {kv_cache_memory/1024/1024:>10.2f} MB")
        print(f"  TOTAL (w/ KV):     {total_memory_with_kv/1024/1024:>10.2f} MB ({total_memory_with_kv/1024/1024/1024:.2f} GB)")

        print("\n" + "="*100)
        print("🔧 HARDWARE RECOMMENDATION")
        print("="*100)
        for line in hw_reasoning:
            print(line)
        print("="*100)

        print(f"\n🔍 Key Metrics:")
        print(f"  Model Parameters:     {model_params/1e6:>8.1f}M")
        print(f"  Total FLOPs:           {total_flops/1e6:>8.1f}M")
        if MODEL_TYPE == "llm":
            print(f"  Sequence Length:       {SEQ_LEN:>8,}")
        else:
            print(f"  Image Size:           {IMG_SIZE:>8,}x{IMG_SIZE}")
        print(f"  Power Consumption:    {power_w:>8.0f}W")
        print(f"  Energy Consumption:   {energy_j*1000:>8.3f}mJ")
    else:
        # 간단 모드: 하드웨어 추천만 한 줄로
        for line in hw_reasoning:
            print(line)


if __name__ == "__main__":
    main()
