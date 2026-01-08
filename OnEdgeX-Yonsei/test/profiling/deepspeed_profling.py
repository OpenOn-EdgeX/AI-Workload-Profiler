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
from diffusers import DiffusionPipeline, UNet2DConditionModel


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


def load_diffusion(model_name: str, device: str = "cpu", dtype=torch.float16):
    """Stable Diffusion XL 모델 로드 (Pipeline 사용, UNet만 반환)"""
    if model_name == "stabilityai/stable-diffusion-xl-base-1.0":
        # Pipeline을 사용하여 로드 (표준 방식)
        pipe = DiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if dtype == torch.float16 else None,
        )
        pipe.to(device)
        
        # UNet만 추출하여 프로파일링 (가장 계산 집약적)
        unet = pipe.unet
        unet.eval()
        return unet, pipe
    else:
        raise ValueError(
            f"Unknown diffusion model: {model_name}. "
            f"Supported models: 'stabilityai/stable-diffusion-xl-base-1.0'"
        )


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


def profile_diffusion_forward(
    model,
    latent_height: int = 128,
    latent_width: int = 128,
    batch_size: int = 1,
    device: str = "cpu",
    seq_len: int = 77,
    hidden_size: int = 2048,
):
    """
    Stable Diffusion XL UNet forward:
    - latent: (B, 4, H, W) - VAE latent space
    - timestep: (B,)
    - encoder_hidden_states: (B, seq_len, hidden_size) - text encoder output
    - added_cond_kwargs: dict with text_embeds and time_ids (for SD XL)
    """
    latent_channels = 4
    dtype = next(model.parameters()).dtype
    
    # Latent 입력 (VAE latent space, 1024x1024 이미지 -> 128x128 latent)
    latent = torch.randn(
        batch_size,
        latent_channels,
        latent_height,
        latent_width,
        device=device,
        dtype=dtype
    )
    
    # Timestep (diffusion step)
    timestep = torch.randint(
        low=0,
        high=1000,
        size=(batch_size,),
        device=device,
        dtype=torch.long
    )
    
    # Text encoder hidden states (CLIP text encoder output)
    encoder_hidden_states = torch.randn(
        batch_size,
        seq_len,
        hidden_size,
        device=device,
        dtype=dtype
    )
    
    # SD XL 추가 조건 (added_cond_kwargs)
    # text_embeds: pooled text embeddings (B, 1280 for SD XL)
    # time_ids: time conditioning embeddings (B, 6)
    text_embeds = torch.randn(batch_size, 1280, device=device, dtype=dtype)
    time_ids = torch.randn(batch_size, 6, device=device, dtype=dtype)
    added_cond_kwargs = {
        "text_embeds": text_embeds,
        "time_ids": time_ids,
    }
    
    # 메모리 측정 준비 (CUDA인 경우)
    peak_memory_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    
    # FLOPs/MACs 프로파일링
    # get_model_profile은 kwargs를 지원하지 않으므로, 
    # wrapper 클래스를 만들어서 호출
    class UNetWrapper(torch.nn.Module):
        def __init__(self, unet, added_cond_kwargs):
            super().__init__()
            self.unet = unet
            self.added_cond_kwargs = added_cond_kwargs
        
        def forward(self, sample, timestep, encoder_hidden_states):
            return self.unet(
                sample,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs=self.added_cond_kwargs,
            )
    
    wrapped_model = UNetWrapper(model, added_cond_kwargs)
    
    flops, macs, params = get_model_profile(
        model=wrapped_model,
        args=(latent, timestep, encoder_hidden_states),
        print_profile=True,
        detailed=True,
    )
    
    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = model(
                latent,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs=added_cond_kwargs,
            )
        
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
    
    return {
        "stage": "diffusion_forward",
        "latent_height": latent_height,
        "latent_width": latent_width,
        "batch_size": batch_size,
        "seq_len": seq_len,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
    }


def main():
    # TASK 설정: "llm", "cv", 또는 "diffusion"
    TASK = "diffusion"  # "cv" 로 바꾸면 CV 모델 프로파일링, "diffusion"으로 변경 시 Stable Diffusion 프로파일링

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
        model_name = "resnet101"
        # model_name = "efficientnet_b7"
        # model_name = "vit_b_16"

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
    
    elif TASK == "diffusion":
        # Stable Diffusion XL 모델용
        model_name = "stabilityai/stable-diffusion-xl-base-1.0"
        
        device = "cuda"  # or "cpu" (memory measurement only works with "cuda")
        dtype = torch.float16  # SD XL은 일반적으로 float16 사용
        
        # Pipeline 방식으로 로드 (사용자 제시 방식)
        unet, pipe = load_diffusion(model_name, device=device, dtype=dtype)
        
        # 다양한 latent 크기와 배치 사이즈 테스트
        # latent 128x128은 원본 이미지 1024x1024에 해당
        test_configs = [
            {"latent_height": 128, "latent_width": 128, "batch_size": 1, "seq_len": 77},
        ]
        
        results = []
        for i, config in enumerate(test_configs, 1):
            # UNet만 프로파일링 (가장 계산 집약적)
            diffusion_result = profile_diffusion_forward(
                unet,
                latent_height=config["latent_height"],
                latent_width=config["latent_width"],
                batch_size=config["batch_size"],
                device=device,
                seq_len=config["seq_len"],
            )
            results.append(diffusion_result)
        
        print("\n================ Diffusion Summary =================")
        print(f"Model: {model_name}")
        print(f"Device: {device}, Dtype: {dtype}")
        print("Note: Only UNet is profiled (most compute-intensive component)")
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
                f"latent_size={r['latent_height']}x{r['latent_width']} "
                f"batch_size={r['batch_size']} "
                f"seq_len={r['seq_len']} | "
                f"FLOPs={flops_str}FLOPs | "
                f"MACs={macs_str}"
                f"{memory_str}"
            )


if __name__ == "__main__":
    main()
