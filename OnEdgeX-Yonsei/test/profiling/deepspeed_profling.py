import torch
from transformers import (
    AutoModelForCausalLM,
)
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
from deepspeed.profiling.flops_profiler import get_model_profile


def load_llm(model_name: str, device: str = "cpu", dtype=torch.float16):
    """LLM (CausalLM) 로드"""
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    model.eval()
    model.to(device)
    return model


def load_cv(model_name: str, device: str = "cpu", dtype=torch.float32):
    """CV 분류 모델 로드 (torchvision.models 사용)"""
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
    model = model.to(device=device, dtype=dtype)
    return model


def profile_prefill(
    model,
    seq_len: int,
    batch_size: int = 1,
    device="cpu",
):
    """
    Prefill stage:
    - input: (B, L)
    - attention cost ~ O(L^2)
    """
    vocab_size = model.config.vocab_size

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device
    )

    # 메모리 측정 준비 (CUDA인 경우)
    peak_memory_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # FLOPs/MACs 프로파일링
    flops, macs, params = get_model_profile(
        model=model,
        args=(input_ids,),
        print_profile=True,
        detailed=True
    )

    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = model(input_ids, use_cache=True)
        
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)

    return {
        "stage": "prefill",
        "seq_len": seq_len,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
    }


def profile_cv_forward(
    model,
    img_size: int,
    batch_size: int = 1,
    device: str = "cpu",
    channels: int = 3,
):
    """
    CV forward:
    - input: (B, C, H, W)
    - image classification / vision transformer 등 공통으로 사용 가능
    """
    # 더미 이미지 텐서 생성
    inputs = torch.randn(
        batch_size,
        channels,
        img_size,
        img_size,
        device=device,
    )

    # 메모리 측정 준비 (CUDA인 경우)
    peak_memory_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # FLOPs/MACs 프로파일링
    flops, macs, params = get_model_profile(
        model=model,
        args=(inputs,),
        print_profile=True,
        detailed=True,
    )

    # 실제 forward pass를 별도로 실행하여 메모리 측정 (pytorch_cv_test.py 방식)
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = model(inputs)
        
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)

    return {
        "stage": "cv_forward",
        "img_size": img_size,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
    }


def profile_decode(
    model,
    past_seq_len: int,
    batch_size: int = 1,
    device="cpu",
):
    """
    Decode stage (1 token):
    - input: (B, 1)
    - KV cache enabled
    - attention cost ~ O(L)
    """
    vocab_size = model.config.vocab_size

    # 1️⃣ Build KV cache using prefill
    prefill_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, past_seq_len),
        device=device
    )

    with torch.no_grad():
        outputs = model(
            prefill_ids,
            use_cache=True
        )
        past_key_values = outputs.past_key_values

    # 2️⃣ Decode 1 token
    decode_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, 1),
        device=device
    )

    # 메모리 측정 준비 (CUDA인 경우)
    peak_memory_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # FLOPs/MACs 프로파일링
    flops, macs, params = get_model_profile(
        model=model,
        args=(decode_ids,),
        kwargs={
            "past_key_values": past_key_values,
            "use_cache": True
        },
        print_profile=True,
        detailed=True
    )

    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = model(decode_ids, past_key_values=past_key_values, use_cache=True)
        
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)

    return {
        "stage": "decode",
        "past_seq_len": past_seq_len,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
    }


def main():
    # TASK 설정: "llm" 또는 "cv"
    TASK = "cv"  # "cv" 로 바꾸면 CV 모델 프로파일링

    if TASK == "llm":
        # model_name = "Qwen/Qwen3-0.6B"
        # model_name = "gpt2"
        model_name = "meta-llama/Llama-2-7b-hf"
        # model_name = "meta-llama/Llama-3.2-3B"

        device = "cpu"  # or "cuda"
        dtype = torch.float32

        model = load_llm(model_name, device=device, dtype=dtype)

        print("\n================ Prefill =================")
        prefill_result = profile_prefill(
            model,
            seq_len=1024,
            batch_size=1,
            device=device,
        )

        print("\n================ Decode =================")
        decode_result = profile_decode(
            model,
            past_seq_len=1024,
            batch_size=1,
            device=device,
        )

        print("\n================ Summary =================")
        for r in [prefill_result, decode_result]:
            # flops와 macs가 숫자인지 문자열인지 확인
            flops_str = f"{float(r['flops']):.2e}" if isinstance(r['flops'], (int, float)) else str(r['flops'])
            macs_str = f"{float(r['macs']):.2e}" if isinstance(r['macs'], (int, float)) else str(r['macs'])
            memory_str = f" | Peak Memory={r['peak_memory_gb']:.2f} GB" if r['peak_memory_gb'] is not None else ""
            print(
                f"[{r['stage']}] "
                f"FLOPs={flops_str}FLOPs | "
                f"MACs={macs_str}"
                f"{memory_str}"
            )

    elif TASK == "cv":
        # CV 모델용 (torchvision.models 사용)
        # model_name = "resnet101"
        # model_name = "efficientnet_b7"
        model_name = "vit_b_16"

        device = "cuda"  # or "cpu" (memory measurement only works with "cuda")
        dtype = torch.float32

        # 다양한 이미지 크기와 배치 사이즈 테스트
        test_configs = [
            {"img_size": 224, "batch_size": 1, "channels": 3},
        ]

        model = load_cv(model_name, device=device, dtype=dtype)

        results = []
        for i, config in enumerate(test_configs, 1):
            # print(f"\n================ CV Forward [{i}/{len(test_configs)}] =================")
            # print(
            #     f"img_size={config['img_size']}, "
            #     f"batch_size={config['batch_size']}, "
            #     f"channels={config['channels']}"
            # )
            
            cv_result = profile_cv_forward(
                model,
                img_size=config["img_size"],
                batch_size=config["batch_size"],
                device=device,
                channels=config["channels"],
            )
            results.append(cv_result)

        print("\n================ CV Summary =================")
        print(f"Model: {model_name}")
        print(f"Device: {device}, Dtype: {dtype}")
        if device.startswith("cpu"):
            print("Note: Memory measurement is only available for CUDA device.")
        print("-" * 80)
        for r in results:
            # flops와 macs가 숫자인지 문자열인지 확인
            flops_str = f"{float(r['flops']):.2e}" if isinstance(r['flops'], (int, float)) else str(r['flops'])
            macs_str = f"{float(r['macs']):.2e}" if isinstance(r['macs'], (int, float)) else str(r['macs'])
            memory_str = f" | Peak Memory={r['peak_memory_gb']:.2f} GB" if r['peak_memory_gb'] is not None else ""
            print(
                f"[{r['stage']}] "
                f"img_size={r['img_size']} "
                f"batch_size={r['batch_size']} | "
                f"FLOPs={flops_str}FLOPs | "
                f"MACs={macs_str}"
                f"{memory_str}"
            )


if __name__ == "__main__":
    main()
