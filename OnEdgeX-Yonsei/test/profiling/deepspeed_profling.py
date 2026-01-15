import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    RwkvForCausalLM,
    AutoProcessor,
    MusicgenForConditionalGeneration,
    AutoModelForTextToWaveform,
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

def load_lstm(model_name: str, device: str = "cuda", dtype=torch.float32):
    """LSTM 모델 로드 (Tacotron2 + WaveGlow)"""
    # Tacotron2: Encoder-Decoder with attention for text-to-mel
    tacotron2 = torch.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_tacotron2', model_math='fp16')
    tacotron2 = tacotron2.to(device)
    tacotron2.eval()

    # WaveGlow: Flow-based generative model for mel-to-audio
    waveglow = torch.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_waveglow', model_math='fp16')
    waveglow = waveglow.remove_weightnorm(waveglow)
    waveglow = waveglow.to(device)  # Use passed device parameter
    waveglow.eval()

    return tacotron2, waveglow

def load_rnn(model_name: str, device: str = "cuda", dtype=torch.float32):
    """RNN 모델 로드 (RWKV 등)"""
    model = RwkvForCausalLM.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    model.eval()
    model.to(device)
    return model

def load_text_to_audio(model_name: str, device: str = "cuda", dtype=torch.float16):
    """Text-to-Audio 모델 로드 (MusicGen)"""
    model = MusicgenForConditionalGeneration.from_pretrained(
        model_name,
        torch_dtype=dtype,
    )
    processor = AutoProcessor.from_pretrained(model_name)
    model.eval()
    model.to(device)
    return model, processor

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

def profile_text_to_audio(
    model,
    processor,
    text_seq_len: int = 256,
    batch_size: int = 1,
    device: str = "cuda",
):
    """
    Text-to-Audio forward (MusicGen):
    - input: text descriptions
    - generates audio waveform from text using MusicGen
    - MusicGen uses text encoder + audio decoder architecture
    """
    # 텍스트 입력 생성
    texts = ["upbeat electronic dance music with heavy bass"] * batch_size

    # MusicGen processor는 텍스트를 직접 처리
    inputs = processor(
        text=texts,
        padding="max_length",
        max_length=text_seq_len,
        truncation=True,
        return_tensors="pt",
    ).to(device)

    input_ids = inputs["input_ids"]
    attention_mask = inputs.get("attention_mask")

    # 메모리 측정 준비 (CUDA인 경우)
    peak_memory_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # FLOPs/MACs 프로파일링 - forward pass만 (generate는 autoregressive이므로)
    # MusicGen의 경우 decoder_input_ids도 필요
    # MusicGen uses EnCodec with 4 codebooks
    num_codebooks = model.decoder.config.num_codebooks  # Usually 4 for MusicGen
    decoder_input_ids = torch.zeros(
        (batch_size, 4, num_codebooks),  # (B, audio_seq_len, num_codebooks) to match ONNX export
        dtype=torch.long,
        device=device
    )

    profile_kwargs = {
        "input_ids": input_ids,
        "decoder_input_ids": decoder_input_ids,
    }
    if attention_mask is not None:
        profile_kwargs["attention_mask"] = attention_mask

    flops, macs, params = get_model_profile(
        model=model,
        kwargs=profile_kwargs,
        print_profile=True,
        detailed=True,
    )

    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        with torch.no_grad():
            # Single forward pass (not full generation)
            _ = model(input_ids=input_ids, attention_mask=attention_mask, decoder_input_ids=decoder_input_ids)

        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)

    return {
        "stage": "text_to_audio_forward",
        "text_seq_len": text_seq_len,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
    }

def profile_rnn_forward(
    model,
    seq_len: int,
    batch_size: int = 1,
    device: str = "cpu",
):
    """
    RNN forward (RWKV):
    - input: (B, L)
    - Linear complexity O(L) - processes sequence sequentially with state
    - No attention, uses recurrent state instead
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
            _ = model(input_ids)

        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)

    return {
        "stage": "rnn_forward",
        "seq_len": seq_len,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
    }


def profile_rnn_single_step(
    model,
    past_seq_len: int,
    batch_size: int = 1,
    device: str = "cpu",
):
    """
    RNN single step (RWKV with state):
    - input: (B, 1)
    - state-based: uses recurrent state instead of KV cache
    - Constant complexity O(1) per token
    """
    vocab_size = model.config.vocab_size

    # 1️⃣ Build state using forward pass on past sequence
    past_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, past_seq_len),
        device=device
    )

    with torch.no_grad():
        outputs = model(past_ids)
        state = outputs.state if hasattr(outputs, 'state') else None

    # 2️⃣ Process single token with state
    single_token = torch.randint(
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
    if state is not None:
        flops, macs, params = get_model_profile(
            model=model,
            args=(single_token,),
            kwargs={"state": state},
            print_profile=True,
            detailed=True
        )
    else:
        # state가 없는 경우 기본 forward
        flops, macs, params = get_model_profile(
            model=model,
            args=(single_token,),
            print_profile=True,
            detailed=True
        )

    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

        with torch.no_grad():
            if state is not None:
                _ = model(single_token, state=state)
            else:
                _ = model(single_token)

        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)

    return {
        "stage": "rnn_single_step",
        "past_seq_len": past_seq_len,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
    }

def profile_lstm_forward(
    tacotron2,
    waveglow,
    seq_len: int,
    batch_size: int = 1,
    device: str = "cuda",
):
    """
    LSTM forward (Tacotron2 + WaveGlow):
    - Tacotron2: Text -> Mel spectrogram (Encoder-Decoder with attention + LSTM)
    - WaveGlow: Mel -> Audio (Flow-based generative model)
    - Sequential processing with LSTM cells
    """
    # Prepare text input
    text = "Hello world, I missed you so much."
    utils = torch.hub.load('NVIDIA/DeepLearningExamples:torchhub', 'nvidia_tts_utils')
    sequences, lengths = utils.prepare_input_sequence([text])
    sequences = sequences.to(device)
    lengths = lengths.to(device)

    # ========== Tacotron2 Profiling ==========
    print("\n[Tacotron2: Text-to-Mel]")

    # 메모리 측정 준비 (CUDA인 경우)
    peak_memory_tacotron_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # FLOPs/MACs 프로파일링 for Tacotron2
    flops_tacotron, macs_tacotron, params_tacotron = get_model_profile(
        model=tacotron2,
        args=(sequences, lengths),
        print_profile=True,
        detailed=True
    )

    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    with torch.no_grad():
        mel, mel_lengths, _ = tacotron2.infer(sequences, lengths)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_tacotron_gb = peak_memory_bytes / (1024 ** 3)

    print(f"Generated mel spectrogram shape: {mel.shape}")

    # ========== WaveGlow Profiling ==========
    print("\n[WaveGlow: Mel-to-Audio]")

    # 메모리 측정 준비 (CUDA인 경우)
    peak_memory_waveglow_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # FLOPs/MACs 프로파일링 for WaveGlow
    flops_waveglow, macs_waveglow, params_waveglow = get_model_profile(
        model=waveglow,
        args=(mel,),
        print_profile=True,
        detailed=True
    )

    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    with torch.no_grad():
        audio = waveglow.infer(mel)

    if device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_waveglow_gb = peak_memory_bytes / (1024 ** 3)

    print(f"Generated audio shape: {audio.shape}")

    # 총 FLOPs와 MACs 계산
    total_flops = flops_tacotron + flops_waveglow
    total_macs = macs_tacotron + macs_waveglow
    total_params = params_tacotron + params_waveglow

    # 메모리는 더 큰 값 사용 (두 모델이 순차적으로 실행되므로)
    peak_memory_gb = None
    if peak_memory_tacotron_gb is not None and peak_memory_waveglow_gb is not None:
        peak_memory_gb = max(peak_memory_tacotron_gb, peak_memory_waveglow_gb)

    return {
        "stage": "lstm_forward",
        "seq_len": seq_len,
        "batch_size": batch_size,
        "flops": total_flops,
        "macs": total_macs,
        "params": total_params,
        "peak_memory_gb": peak_memory_gb,
        "tacotron2": {
            "flops": flops_tacotron,
            "macs": macs_tacotron,
            "params": params_tacotron,
            "peak_memory_gb": peak_memory_tacotron_gb,
        },
        "waveglow": {
            "flops": flops_waveglow,
            "macs": macs_waveglow,
            "params": params_waveglow,
            "peak_memory_gb": peak_memory_waveglow_gb,
        }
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
    TASK = "text-to-audio"  # "cv" 로 바꾸면 CV 모델 프로파일링, "diffusion"으로 변경 시 Stable Diffusion 프로파일링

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

    elif TASK == "text-to-audio":
        model_name = "facebook/musicgen-large"
        device = "cuda"  # or "cpu"
        dtype = torch.float32

        model, processor = load_text_to_audio(model_name, device=device, dtype=dtype)

        print("\n================ Text-to-Audio Forward =================")
        result = profile_text_to_audio(
            model,
            processor,
            text_seq_len=256,
            batch_size=1,
            device=device,
        )

        print("\n================ Text-to-Audio Summary =================")
        print(f"Model: {model_name}")
        print(f"Device: {device}, Dtype: {dtype}")
        print("Note: MusicGen uses Transformer encoder-decoder architecture for text-to-audio generation")
        if device.startswith("cpu"):
            print("Note: Memory measurement is only available for CUDA device.")
        print("-" * 80)
        # flops와 macs가 숫자인지 문자열인지 확인
        flops_str = f"{float(result['flops']):.2e}" if isinstance(result['flops'], (int, float)) else str(result['flops'])
        macs_str = f"{float(result['macs']):.2e}" if isinstance(result['macs'], (int, float)) else str(result['macs'])
        memory_str = f" | Peak Memory={result['peak_memory_gb']:.2f} GB" if result['peak_memory_gb'] is not None else ""
        print(
            f"[{result['stage']}] "
            f"text_seq_len={result['text_seq_len']} "
            f"batch_size={result['batch_size']} | "
            f"FLOPs={flops_str}FLOPs | "
            f"MACs={macs_str}"
            f"{memory_str}"
        )

    # 미완성
    elif TASK == "rnn":
        model_name = "RWKV/rwkv-4-169m-pile"
        device = "cuda"  # or "cuda"
        dtype = torch.float32

        model = load_rnn(model_name, device=device, dtype=dtype)

        print("\n================ RNN Forward =================")
        rnn_forward_result = profile_rnn_forward(
            model,
            seq_len=1024,
            batch_size=1,
            device=device,
        )

        print("\n================ RNN Single Step =================")
        rnn_single_step_result = profile_rnn_single_step(
            model,
            past_seq_len=1024,
            batch_size=1,
            device=device,
        )

        print("\n================ RNN Summary =================")
        print(f"Model: {model_name}")
        print(f"Device: {device}, Dtype: {dtype}")
        print("Note: RNN uses linear complexity O(L) with state-based processing")
        if device.startswith("cpu"):
            print("Note: Memory measurement is only available for CUDA device.")
        print("-" * 80)
        for r in [rnn_forward_result, rnn_single_step_result]:
            # flops와 macs가 숫자인지 문자열인지 확인
            flops_str = f"{float(r['flops']):.2e}" if isinstance(r['flops'], (int, float)) else str(r['flops'])
            macs_str = f"{float(r['macs']):.2e}" if isinstance(r['macs'], (int, float)) else str(r['macs'])
            memory_str = f" | Peak Memory={r['peak_memory_gb']:.2f} GB" if r['peak_memory_gb'] is not None else ""

            if r['stage'] == "rnn_forward":
                print(
                    f"[{r['stage']}] "
                    f"seq_len={r['seq_len']} "
                    f"batch_size={r['batch_size']} | "
                    f"FLOPs={flops_str}FLOPs | "
                    f"MACs={macs_str}"
                    f"{memory_str}"
                )
            elif r['stage'] == "rnn_single_step":
                print(
                    f"[{r['stage']}] "
                    f"past_seq_len={r['past_seq_len']} "
                    f"batch_size={r['batch_size']} | "
                    f"FLOPs={flops_str}FLOPs | "
                    f"MACs={macs_str}"
                    f"{memory_str}"
                )

    # 미완성
    elif TASK == 'lstm':
        model_name = "Tacotron2"
        device = 'cuda'
        dtype = torch.float16

        tacotron2, waveglow = load_lstm(model_name, device=device, dtype=dtype)

        print("\n================ Tacotron2 Forward =================")
        lstm_forward_result = profile_lstm_forward(
            tacotron2,
            waveglow,
            seq_len=800,
            batch_size=1,
            device=device,
        )

        print("\n================ LSTM Summary =================")
        print(f"Model: {model_name}")
        print(f"Device: {device}, Dtype: {dtype}")
        print("Note: LSTM-based seq2seq model (Tacotron2) + Flow-based vocoder (WaveGlow)")
        if device.startswith("cpu"):
            print("Note: Memory measurement is only available for CUDA device.")
        print("-" * 80)

        # Total statistics
        flops_str = f"{float(lstm_forward_result['flops']):.2e}" if isinstance(lstm_forward_result['flops'], (int, float)) else str(lstm_forward_result['flops'])
        macs_str = f"{float(lstm_forward_result['macs']):.2e}" if isinstance(lstm_forward_result['macs'], (int, float)) else str(lstm_forward_result['macs'])
        memory_str = f" | Peak Memory={lstm_forward_result['peak_memory_gb']:.2f} GB" if lstm_forward_result['peak_memory_gb'] is not None else ""
        print(
            f"[{lstm_forward_result['stage']}_total] "
            f"FLOPs={flops_str}FLOPs | "
            f"MACs={macs_str}"
            f"{memory_str}"
        )

        # Tacotron2 statistics
        t2 = lstm_forward_result['tacotron2']
        flops_t2_str = f"{float(t2['flops']):.2e}" if isinstance(t2['flops'], (int, float)) else str(t2['flops'])
        macs_t2_str = f"{float(t2['macs']):.2e}" if isinstance(t2['macs'], (int, float)) else str(t2['macs'])
        memory_t2_str = f" | Peak Memory={t2['peak_memory_gb']:.2f} GB" if t2['peak_memory_gb'] is not None else ""
        print(
            f"  [tacotron2] "
            f"FLOPs={flops_t2_str}FLOPs | "
            f"MACs={macs_t2_str}"
            f"{memory_t2_str}"
        )

        # WaveGlow statistics
        wg = lstm_forward_result['waveglow']
        flops_wg_str = f"{float(wg['flops']):.2e}" if isinstance(wg['flops'], (int, float)) else str(wg['flops'])
        macs_wg_str = f"{float(wg['macs']):.2e}" if isinstance(wg['macs'], (int, float)) else str(wg['macs'])
        memory_wg_str = f" | Peak Memory={wg['peak_memory_gb']:.2f} GB" if wg['peak_memory_gb'] is not None else ""
        print(
            f"  [waveglow] "
            f"FLOPs={flops_wg_str}FLOPs | "
            f"MACs={macs_wg_str}"
            f"{memory_wg_str}"
        )


if __name__ == "__main__":
    main()
