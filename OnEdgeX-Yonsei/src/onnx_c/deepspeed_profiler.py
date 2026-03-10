import torch
import psutil
import os
import inspect
from transformers import (
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    RwkvForCausalLM,
    AutoProcessor,
    MusicgenForConditionalGeneration,
    AutoModelForTextToWaveform,
)
from torchvision.models import (
    convnext_base,
    ConvNeXt_Base_Weights,
    densenet121,
    DenseNet121_Weights,
    inception_v3,
    Inception_V3_Weights,
    resnet50,
    ResNet50_Weights,
    resnet101,
    ResNet101_Weights,
    vgg16,
    VGG16_Weights,
    efficientnet_b7,
    EfficientNet_B7_Weights,
    vit_b_16,
    ViT_B_16_Weights,
)
from deepspeed.profiling.flops_profiler import get_model_profile
from diffusers import DiffusionPipeline, StableDiffusionPipeline, UNet2DConditionModel

LLM_MODEL_ALIASES = {
    "gpt2-medium": "gpt2-medium",
    "llama3.2-3b": "meta-llama/Llama-3.2-3B",
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B",
    "llama3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "llama-3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/llama3.2-3b": "meta-llama/Llama-3.2-3B",
    "meta-llama/llama3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "meta-llama/llama-3.2-3b-instruct": "meta-llama/Llama-3.2-3B-Instruct",
    "bert-base": "bert-base-uncased",
    "bert-base-uncased": "bert-base-uncased",
}


def resolve_llm_model_name(model_name: str) -> str:
    return LLM_MODEL_ALIASES.get(model_name.strip().lower(), model_name)


def _forward_with_optional_use_cache(model, input_ids):
    actual_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    supports_use_cache = False
    try:
        supports_use_cache = "use_cache" in inspect.signature(actual_model.forward).parameters
    except (TypeError, ValueError):
        supports_use_cache = False

    if supports_use_cache:
        return model(input_ids, use_cache=True)
    return model(input_ids)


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
    """LLM/Encoder 모델 로드"""
    resolved_model_name = resolve_llm_model_name(model_name)
    if resolved_model_name != model_name:
        print(f"[info] Resolved model alias: {model_name} -> {resolved_model_name}")

    try:
        model = AutoModelForCausalLM.from_pretrained(
            resolved_model_name,
            torch_dtype=dtype,
        )
    except Exception:
        model = AutoModel.from_pretrained(
            resolved_model_name,
            torch_dtype=dtype,
        )
    model.eval()
    
    # Qwen/Qwen1.5-MoE-A2.7B-Chat 모델일 때만 GPU 2개 사용
    if resolved_model_name == "Qwen/Qwen1.5-MoE-A2.7B-Chat" and device.startswith("cuda"):
        if torch.cuda.device_count() >= 2:
            model = torch.nn.DataParallel(model, device_ids=[0, 1])
            print(f"Using {torch.cuda.device_count()} GPUs for {resolved_model_name}")
        else:
            print(f"Warning: {resolved_model_name} requires 2 GPUs but only {torch.cuda.device_count()} available. Using single GPU.")
            model.to(device)
    else:
        model.to(device)
    
    return model

def load_cv(model_name: str, device: str = "cpu", dtype=torch.float32):
    """CV 분류 모델 로드 (torchvision.models 사용)"""
    model_name_norm = model_name.strip().lower().replace("-", "_")
    if model_name_norm in ("vit", "vit_base", "vit_b16"):
        model_name_norm = "vit_b_16"
    elif model_name_norm == "inceptionv3":
        model_name_norm = "inception_v3"
    elif model_name_norm == "convnextbase":
        model_name_norm = "convnext_base"
    elif model_name_norm == "densenet_121":
        model_name_norm = "densenet121"

    if model_name_norm == "resnet50":
        weights = ResNet50_Weights.DEFAULT
        model = resnet50(weights=weights)
    elif model_name_norm == "resnet101":
        weights = ResNet101_Weights.DEFAULT
        model = resnet101(weights=weights)
    elif model_name_norm == "vgg16":
        weights = VGG16_Weights.DEFAULT
        model = vgg16(weights=weights)
    elif model_name_norm == "densenet121":
        weights = DenseNet121_Weights.DEFAULT
        model = densenet121(weights=weights)
    elif model_name_norm == "inception_v3":
        weights = Inception_V3_Weights.DEFAULT
        model = inception_v3(weights=weights)
    elif model_name_norm == "convnext_base":
        weights = ConvNeXt_Base_Weights.DEFAULT
        model = convnext_base(weights=weights)
    elif model_name_norm == "efficientnet_b7":
        weights = EfficientNet_B7_Weights.DEFAULT
        model = efficientnet_b7(weights=weights)
    elif model_name_norm == "vit_b_16":
        weights = ViT_B_16_Weights.DEFAULT
        model = vit_b_16(weights=weights)
    else:
        raise ValueError(
            f"Unknown model: {model_name}. "
            f"Supported models: 'vgg16', 'resnet50', 'resnet101', 'densenet121', "
            f"'inception_v3', 'convnext_base', 'efficientnet_b7', 'vit' (or 'vit_b_16')"
        )
    
    model.eval()
    model = model.to(device=device, dtype=dtype)
    return model


def load_diffusion(model_name: str, device: str = "cpu", dtype=torch.float16):
    """Diffusion(Stable Diffusion) 모델 로드 (Pipeline 사용, UNet만 반환)

    지원:
    - SDXL: stabilityai/stable-diffusion-xl-base-1.0
    - SD1.5: runwayml/stable-diffusion-v1-5 (및 StableDiffusionPipeline으로 로드 가능한 SD 계열)
    """
    # SDXL (DiffusionPipeline)
    if model_name == "stabilityai/stable-diffusion-xl-base-1.0" or "stable-diffusion-xl" in model_name:
        pipe = DiffusionPipeline.from_pretrained(
            model_name,
            torch_dtype=dtype,
            use_safetensors=True,
            variant="fp16" if dtype == torch.float16 else None,
        )
        pipe.to(device)
        unet = pipe.unet
        unet.eval()
        return unet, pipe

    # SD 1.x/2.x (StableDiffusionPipeline)
    pipe = StableDiffusionPipeline.from_pretrained(
        model_name,
        torch_dtype=dtype,
        safety_checker=None,
        requires_safety_checker=False,
    )
    pipe.to(device)
    unet = pipe.unet
    unet.eval()
    return unet, pipe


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
    # DataParallel로 감싸진 경우 실제 모델에 접근
    actual_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    vocab_size = actual_model.config.vocab_size

    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device
    )

    # 메모리 측정 준비
    peak_memory_gb = None
    process = psutil.Process(os.getpid())
    
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        if isinstance(model, torch.nn.DataParallel):
            # DataParallel 사용 시 모든 GPU의 메모리 리셋
            for i in range(torch.cuda.device_count()):
                torch.cuda.set_device(i)
                torch.cuda.reset_peak_memory_stats()
        else:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    else:
        # CPU인 경우 프로세스 메모리 측정 준비
        import gc
        gc.collect()

    # FLOPs/MACs 프로파일링
    # DataParallel 모델을 그대로 사용 (입력은 첫 번째 GPU로)
    if isinstance(model, torch.nn.DataParallel) and device.startswith("cuda"):
        # DataParallel 사용 시 입력은 첫 번째 GPU로
        input_ids = input_ids.to("cuda:0")
    
    flops, macs, params = get_model_profile(
        model=model,
        args=(input_ids,),
        print_profile=True,
        detailed=True
    )

    # 실제 forward pass를 별도로 실행하여 메모리 측정
    if device.startswith("cuda"):
        if isinstance(model, torch.nn.DataParallel):
            # DataParallel 사용 시 모든 GPU의 메모리 합산
            for i in range(torch.cuda.device_count()):
                torch.cuda.set_device(i)
                torch.cuda.reset_peak_memory_stats()
        else:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = _forward_with_optional_use_cache(model, input_ids)
        
        torch.cuda.synchronize()
        if isinstance(model, torch.nn.DataParallel):
            # 모든 GPU의 peak memory 합산
            peak_memory_bytes = sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))
        else:
            peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
    else:
        # CPU인 경우 forward pass 전후 메모리 측정
        import gc
        gc.collect()
        baseline_memory_bytes = process.memory_info().rss
        
        with torch.no_grad():
            _ = _forward_with_optional_use_cache(model, input_ids)
        
        gc.collect()
        peak_memory_bytes = process.memory_info().rss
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
    # DataParallel로 감싸진 경우 실제 모델에 접근
    actual_model = model.module if isinstance(model, torch.nn.DataParallel) else model
    vocab_size = actual_model.config.vocab_size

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

    # 메모리 측정 준비
    peak_memory_gb = None
    process = psutil.Process(os.getpid())
    
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        if isinstance(model, torch.nn.DataParallel):
            # DataParallel 사용 시 모든 GPU의 메모리 리셋
            for i in range(torch.cuda.device_count()):
                torch.cuda.set_device(i)
                torch.cuda.reset_peak_memory_stats()
        else:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    else:
        # CPU인 경우 프로세스 메모리 측정 준비
        import gc
        gc.collect()

    # FLOPs/MACs 프로파일링
    # DataParallel 모델을 그대로 사용 (입력은 첫 번째 GPU로)
    if isinstance(model, torch.nn.DataParallel) and device.startswith("cuda"):
        # DataParallel 사용 시 입력과 past_key_values는 첫 번째 GPU로
        decode_ids = decode_ids.to("cuda:0")
        if past_key_values is not None:
            # past_key_values는 tuple of tuples 형태
            past_key_values = tuple(
                tuple(kv.to("cuda:0") if isinstance(kv, torch.Tensor) else kv 
                      for kv in layer) 
                for layer in past_key_values
            )
    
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
        if isinstance(model, torch.nn.DataParallel):
            # DataParallel 사용 시 모든 GPU의 메모리 합산
            for i in range(torch.cuda.device_count()):
                torch.cuda.set_device(i)
                torch.cuda.reset_peak_memory_stats()
        else:
            torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = model(decode_ids, past_key_values=past_key_values, use_cache=True)
        
        torch.cuda.synchronize()
        if isinstance(model, torch.nn.DataParallel):
            # 모든 GPU의 peak memory 합산
            peak_memory_bytes = sum(torch.cuda.max_memory_allocated(i) for i in range(torch.cuda.device_count()))
        else:
            peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
    else:
        # CPU인 경우 forward pass 전후 메모리 측정
        import gc
        gc.collect()
        baseline_memory_bytes = process.memory_info().rss
        
        with torch.no_grad():
            _ = model(decode_ids, past_key_values=past_key_values, use_cache=True)
        
        gc.collect()
        peak_memory_bytes = process.memory_info().rss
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


def profile_text_encoder_forward(
    model,
    batch_size: int = 1,
    seq_len: int = 77,
    device: str = "cpu",
):
    """
    Text Encoder (CLIP) forward:
    - input_ids: (B, seq_len)
    - output: (B, seq_len, hidden_size)
    """
    dtype = next(model.parameters()).dtype
    vocab_size = model.config.vocab_size
    
    input_ids = torch.randint(
        low=0,
        high=vocab_size,
        size=(batch_size, seq_len),
        device=device,
        dtype=torch.long
    )
    
    # 모델 파라미터 메모리
    model_params_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    model_buffers_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    model_memory_bytes = model_params_bytes + model_buffers_bytes
    model_memory_gb = model_memory_bytes / (1024 ** 3)
    
    # 메모리 측정 준비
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
        detailed=True,
    )
    
    # 실제 forward pass로 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = model(input_ids)
        
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
        activation_memory_gb = max(0, peak_memory_bytes - model_memory_bytes) / (1024 ** 3)
    else:
        activation_memory_gb = None
    
    return {
        "stage": "text_encoder_forward",
        "batch_size": batch_size,
        "seq_len": seq_len,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
        "model_memory_gb": model_memory_gb,
        "activation_memory_gb": activation_memory_gb,
    }


def profile_vae_decoder_forward(
    model,
    latent_height: int = 64,
    latent_width: int = 64,
    batch_size: int = 1,
    device: str = "cpu",
):
    """
    VAE Decoder forward:
    - input: (B, 4, H, W) - latent
    - output: (B, 3, H*8, W*8) - decoded image
    """
    dtype = next(model.parameters()).dtype
    latent_channels = 4
    
    latent = torch.randn(
        batch_size,
        latent_channels,
        latent_height,
        latent_width,
        device=device,
        dtype=dtype
    )
    
    # 모델 파라미터 메모리
    model_params_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    model_buffers_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    model_memory_bytes = model_params_bytes + model_buffers_bytes
    model_memory_gb = model_memory_bytes / (1024 ** 3)
    
    # 메모리 측정 준비
    peak_memory_gb = None
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    
    # VAE는 decode() 메서드를 사용하므로 wrapper 필요
    class VAEDecoderWrapper(torch.nn.Module):
        def __init__(self, vae):
            super().__init__()
            self.vae = vae
        
        def forward(self, latent):
            return self.vae.decode(latent)
    
    wrapped_model = VAEDecoderWrapper(model)
    
    # FLOPs/MACs 프로파일링
    flops, macs, params = get_model_profile(
        model=wrapped_model,
        args=(latent,),
        print_profile=True,
        detailed=True,
    )
    
    # 실제 forward pass로 메모리 측정
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        
        with torch.no_grad():
            _ = model.decode(latent)
        
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
        activation_memory_gb = max(0, peak_memory_bytes - model_memory_bytes) / (1024 ** 3)
    else:
        activation_memory_gb = None
    
    return {
        "stage": "vae_decoder_forward",
        "latent_height": latent_height,
        "latent_width": latent_width,
        "batch_size": batch_size,
        "flops": flops,
        "macs": macs,
        "params": params,
        "peak_memory_gb": peak_memory_gb,
        "model_memory_gb": model_memory_gb,
        "activation_memory_gb": activation_memory_gb,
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
    Stable Diffusion UNet forward (SDXL / SD1.5 모두 지원):
    - latent: (B, 4, H, W) - VAE latent space
    - timestep: (B,)
    - encoder_hidden_states: (B, seq_len, hidden_size) - text encoder output
    - SDXL인 경우 added_cond_kwargs 필요 (text_embeds, time_ids)
    """
    latent_channels = 4
    dtype = next(model.parameters()).dtype

    # 모델 config 기반으로 hidden size 자동 보정 (SD1.5=768, SDXL=2048)
    effective_hidden_size = getattr(getattr(model, "config", None), "cross_attention_dim", hidden_size)
    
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
        effective_hidden_size,
        device=device,
        dtype=dtype
    )
    
    # SDXL 여부 판별: UNet config에 addition_embed_type이 설정되어 있으면 SDXL 계열로 간주
    addition_embed_type = getattr(getattr(model, "config", None), "addition_embed_type", None)
    needs_added_cond = addition_embed_type is not None

    added_cond_kwargs = None
    if needs_added_cond:
        # SDXL 추가 조건 (diffusers SDXL 파이프라인에서 UNet에 전달)
        # - text_embeds: pooled text embeddings (B, 1280)
        # - time_ids: (B, 6) (보통 float로 projection됨)
        text_embeds = torch.randn(batch_size, 1280, device=device, dtype=dtype)
        time_ids = torch.randn(batch_size, 6, device=device, dtype=dtype)
        added_cond_kwargs = {"text_embeds": text_embeds, "time_ids": time_ids}
    
    # 모델 파라미터 및 버퍼 메모리 (모델 자체 크기)
    model_params_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    model_buffers_bytes = sum(b.numel() * b.element_size() for b in model.buffers())
    model_memory_bytes = model_params_bytes + model_buffers_bytes
    model_memory_gb = model_memory_bytes / (1024 ** 3)
    
    # 메모리 측정 준비
    peak_memory_gb = None
    activation_memory_gb = None
    process = psutil.Process(os.getpid())
    
    if device.startswith("cuda"):
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
    else:
        # CPU인 경우 프로세스 메모리 측정 준비
        import gc
        gc.collect()  # 메모리 정리
    
    # FLOPs/MACs 프로파일링
    # get_model_profile은 kwargs를 지원하지 않으므로, 
    # wrapper 클래스를 만들어서 호출
    if needs_added_cond:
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
    else:
        class UNetWrapper(torch.nn.Module):
            def __init__(self, unet):
                super().__init__()
                self.unet = unet

            def forward(self, sample, timestep, encoder_hidden_states):
                return self.unet(
                    sample,
                    timestep,
                    encoder_hidden_states=encoder_hidden_states,
                )

        wrapped_model = UNetWrapper(model)
    
    flops, macs, params = get_model_profile(
        model=wrapped_model,
        args=(latent, timestep, encoder_hidden_states),
        print_profile=True,
        detailed=True,
    )
    
    # 실제 forward pass를 별도로 실행하여 메모리 측정
    activation_breakdown = {}
    # 입력 텐서들의 메모리 크기 계산
    input_tensors_memory = {
        "latent": latent.numel() * latent.element_size(),
        "timestep": timestep.numel() * timestep.element_size(),
        "encoder_hidden_states": encoder_hidden_states.numel() * encoder_hidden_states.element_size(),
    }
    if needs_added_cond:
        input_tensors_memory["text_embeds"] = text_embeds.numel() * text_embeds.element_size()
        input_tensors_memory["time_ids"] = time_ids.numel() * time_ids.element_size()
    total_input_memory = sum(input_tensors_memory.values())
    
    # 메모리 이벤트 추적을 위한 hook 설정
    # 모든 텐서를 추적하기 위해 더 적극적인 방법 사용
    memory_events = []
    seen_tensors = set()  # 중복 계산 방지 (같은 텐서를 여러 번 계산하지 않기 위해)
    
    # 입력 텐서들의 ID를 미리 기록 (중복 계산 방지)
    input_tensor_ids = {
        id(latent),
        id(timestep),
        id(encoder_hidden_states),
    }
    if needs_added_cond:
        input_tensor_ids.add(id(text_embeds))
        input_tensor_ids.add(id(time_ids))
    
    def forward_hook(name):
        def hook(module, input, output):
            # 입력 텐서들도 추적 (특히 attention의 query, key, value 등 중간 텐서)
            if isinstance(input, (tuple, list)):
                for i, inp in enumerate(input):
                    if isinstance(inp, torch.Tensor):
                        tensor_id = id(inp)
                        # 원본 입력 텐서는 제외 (이미 별도 계산)
                        if tensor_id not in input_tensor_ids and tensor_id not in seen_tensors:
                            seen_tensors.add(tensor_id)
                            mem = inp.numel() * inp.element_size()
                            memory_events.append((f"{name}.input[{i}]", inp.shape, mem, tensor_id))
            
            # 출력 텐서들 추적
            if isinstance(output, torch.Tensor):
                tensor_id = id(output)
                if tensor_id not in input_tensor_ids and tensor_id not in seen_tensors:
                    seen_tensors.add(tensor_id)
                    mem = output.numel() * output.element_size()
                    memory_events.append((name, output.shape, mem, tensor_id))
            elif isinstance(output, (tuple, list)):
                for i, out in enumerate(output):
                    if isinstance(out, torch.Tensor):
                        tensor_id = id(out)
                        if tensor_id not in input_tensor_ids and tensor_id not in seen_tensors:
                            seen_tensors.add(tensor_id)
                            mem = out.numel() * out.element_size()
                            memory_events.append((f"{name}[{i}]", out.shape, mem, tensor_id))
        return hook
    
    # 모든 모듈에 hook 등록 (leaf module뿐만 아니라 모든 모듈)
    hooks = []
    for name, module in model.named_modules():
        hook = module.register_forward_hook(forward_hook(name))
        hooks.append(hook)
    
    if device.startswith("cuda"):
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()
        # 모델 파라미터가 올라간 후 기준 메모리 (activation 이전)
        baseline_memory_bytes = torch.cuda.memory_allocated()
    else:
        # CPU인 경우 forward pass 전 메모리 측정
        import gc
        gc.collect()
        baseline_memory_bytes = process.memory_info().rss
    
    with torch.no_grad():
        if needs_added_cond:
            output = model(
                latent,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
                added_cond_kwargs=added_cond_kwargs,
            )
        else:
            output = model(
                latent,
                timestep,
                encoder_hidden_states=encoder_hidden_states,
            )
    
    # 출력 텐서 메모리 및 정보 확인
    output_tensor = None
    if isinstance(output, torch.Tensor):
        output_tensor = output
    elif hasattr(output, "sample") and isinstance(output.sample, torch.Tensor):
        # diffusers UNet2DConditionOutput
        output_tensor = output.sample
    elif isinstance(output, (tuple, list)) and len(output) > 0 and isinstance(output[0], torch.Tensor):
        output_tensor = output[0]

    if output_tensor is not None:
        output_memory = output_tensor.numel() * output_tensor.element_size()
        output_shape = output_tensor.shape
        output_tensor_id = id(output_tensor)
    else:
        output_memory = 0
        output_shape = None
        output_tensor_id = None
    
    # hook 제거
    for hook in hooks:
        hook.remove()
    
    # 출력 텐서가 memory_events에 포함되어 있다면 제외
    if output_tensor_id is not None:
        memory_events = [
            (name, shape, mem, tid) for name, shape, mem, tid in memory_events
            if tid != output_tensor_id
        ]
    
    # memory_events에서 tensor_id 제거 (이제 필요 없음)
    memory_events = [(name, shape, mem) for name, shape, mem, _ in memory_events]
    
    if device.startswith("cuda"):
        torch.cuda.synchronize()
        peak_memory_bytes = torch.cuda.max_memory_allocated()
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
        
        # activation 전용 메모리: 실행 중 추가로 쓰인 메모리에서 모델 크기(파라미터+버퍼)를 제외
        activation_memory_bytes = max(0, peak_memory_bytes - model_memory_bytes)
        activation_memory_gb = activation_memory_bytes / (1024 ** 3)
    else:
        # CPU인 경우 forward pass 후 메모리 측정
        import gc
        gc.collect()
        peak_memory_bytes = process.memory_info().rss
        peak_memory_gb = peak_memory_bytes / (1024 ** 3)
        
        # activation 전용 메모리: 실행 중 추가로 쓰인 메모리에서 모델 크기(파라미터+버퍼)를 제외
        # CPU에서는 프로세스 전체 메모리이므로 정확하지 않을 수 있음
        activation_memory_bytes = max(0, peak_memory_bytes - baseline_memory_bytes)
        activation_memory_gb = activation_memory_bytes / (1024 ** 3)
        
        # 세부 내역 정리
        # 입력 텐서들
        activation_breakdown["inputs"] = {
            "latent": input_tensors_memory["latent"] / (1024 ** 3),
            "encoder_hidden_states": input_tensors_memory["encoder_hidden_states"] / (1024 ** 3),
            "text_embeds": input_tensors_memory["text_embeds"] / (1024 ** 3),
            "time_ids": input_tensors_memory["time_ids"] / (1024 ** 3),
            "timestep": input_tensors_memory["timestep"] / (1024 ** 3),
            "total_inputs": total_input_memory / (1024 ** 3),
        }
        
        # 출력 텐서
        activation_breakdown["output"] = output_memory / (1024 ** 3)
        
        # 중간 activation들 정렬 (메모리 크기 기준)
        sorted_activations = sorted(memory_events, key=lambda x: x[2], reverse=True)
        
        # 모든 텐서 저장 (전체 목록)
        activation_breakdown["all_tensors"] = [
            {
                "name": name,
                "shape": str(shape),
                "memory_gb": mem / (1024 ** 3),
                "memory_bytes": mem
            }
            for name, shape, mem in sorted_activations
        ]
        
        # 상위 100개 표시 (더 많은 정보를 보기 위해)
        activation_breakdown["intermediate_top100"] = [
            {
                "name": name,
                "shape": str(shape),
                "memory_gb": mem / (1024 ** 3)
            }
            for name, shape, mem in sorted_activations[:100]
        ]
        
        # 중간 activation 총합 및 통계
        total_intermediate = sum(mem for _, _, mem in memory_events)
        activation_breakdown["total_intermediate"] = total_intermediate / (1024 ** 3)
        activation_breakdown["num_intermediate_tensors"] = len(memory_events)
        
        # 추적된 텐서들의 통계
        if len(memory_events) > 0:
            mems = [mem for _, _, mem in memory_events]
            sorted_mems = sorted(mems, reverse=True)
            activation_breakdown["tracked_stats"] = {
                "min_gb": min(mems) / (1024 ** 3),
                "max_gb": max(mems) / (1024 ** 3),
                "mean_gb": sum(mems) / len(mems) / (1024 ** 3),
                "median_gb": sorted_mems[len(sorted_mems) // 2] / (1024 ** 3),
                "largest_tensor": {
                    "name": sorted_activations[0][0] if sorted_activations else "N/A",
                    "shape": str(sorted_activations[0][1]) if sorted_activations else "N/A",
                    "memory_gb": sorted_activations[0][2] / (1024 ** 3) if sorted_activations else 0,
                },
                "top10_sum_gb": sum(sorted_mems[:10]) / (1024 ** 3),
                "top10_percentage": (sum(sorted_mems[:10]) / total_intermediate * 100) if total_intermediate > 0 else 0,
            }
        
        # 기타 (총 activation에서 입력/출력/중간을 제외한 나머지)
        # 이는 추적되지 않은 작은 텐서들, PyTorch 내부 버퍼, 임시 메모리 등을 포함
        accounted_memory = total_input_memory + output_memory + total_intermediate
        other_memory = max(0, activation_memory_bytes - accounted_memory)
        activation_breakdown["other"] = other_memory / (1024 ** 3)
        
        # Other의 비율 계산
        if activation_memory_bytes > 0:
            activation_breakdown["other_percentage"] = (other_memory / activation_memory_bytes) * 100
    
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
        "model_memory_gb": model_memory_gb,
        "activation_memory_gb": activation_memory_gb,
        "activation_breakdown": activation_breakdown if device.startswith("cuda") else None,
    }


def _to_float(value):
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str):
        s = value.strip().upper().replace(",", "")
        if not s:
            return None

        try:
            return float(s)
        except ValueError:
            pass

        if s.endswith("FLOPS"):
            s = s[:-5].strip()
        elif s.endswith("FLOP"):
            s = s[:-4].strip()

        parts = s.split()
        if len(parts) == 2:
            num_part, unit_part = parts[0], parts[1]
        else:
            idx = len(s) - 1
            while idx >= 0 and s[idx].isalpha():
                idx -= 1
            num_part = s[: idx + 1].strip()
            unit_part = s[idx + 1 :].strip()

        try:
            base_value = float(num_part)
        except ValueError:
            return None

        if unit_part.endswith("F"):
            unit_part = unit_part[:-1]

        unit_scale = {
            "": 1.0,
            "K": 1e3,
            "M": 1e6,
            "G": 1e9,
            "T": 1e12,
            "P": 1e15,
        }
        scale = unit_scale.get(unit_part)
        if scale is not None:
            return base_value * scale
        return None
    return None


def _format_memory_auto_from_gb(memory_gb: float) -> str:
    memory_mb = memory_gb * 1024.0
    if memory_mb >= 1000.0:
        return f"{memory_gb:.2f} GB"
    return f"{memory_mb:.2f} MB"


def _format_flops_auto(flops_value: float) -> str:
    gflops = flops_value / 1e9
    if gflops >= 1000.0:
        tflops = gflops / 1000.0
        if tflops >= 1000.0:
            return f"{tflops / 1000.0:.2f} PFLOPs"
        return f"{tflops:.2f} TFLOPs"
    return f"{gflops:.2f} GFLOPs"


def print_compact_result(
    model_type: str,
    model_name: str,
    input_desc: str,
    batch_size: int,
    peak_memory_gb,
    flops,
):
    print(f"Model: type={model_type}, name={model_name}, input={input_desc}, batch={batch_size}")

    flops_value = _to_float(flops)
    if flops_value is not None:
        flops_text = _format_flops_auto(flops_value)
    else:
        flops_text = str(flops)

    if peak_memory_gb is None:
        print(f"FLOPs: {flops_text}")
        return

    memory_text = _format_memory_auto_from_gb(peak_memory_gb)

    print(f"Memory: {memory_text}, FLOPs: {flops_text}")


def main():
    # TASK 설정: "llm", "cv", 또는 "diffusion"
    TASK = "llm"  # "cv" 로 바꾸면 CV 모델 프로파일링, "diffusion"으로 변경 시 Stable Diffusion 프로파일링

    if TASK == "llm":
        # model_name = "Qwen/Qwen3-0.6B"
        # model_name = "gpt2-medium"
        # model_name = "meta-llama/Llama-2-7b-hf"
        model_name = "meta-llama/Llama3.2-3b-instruct"
        # model_name = "Qwen/Qwen1.5-MoE-A2.7B-Chat"
        # model_name = "bert-base"

        device = "cuda"  # or "cuda"
        dtype = torch.float32

        model = load_llm(model_name, device=device, dtype=dtype)

        print("\n================ Prefill =================")
        prefill_result = profile_prefill(
            model,
            seq_len=512,
            batch_size=1,
            device=device,
        )


        print("\n================ Summary =================")
        print("deepspeed profiler")
        for r in [prefill_result]:
            print_compact_result(
                model_type="llm",
                model_name=model_name,
                input_desc=f"seq_len={r['seq_len']}",
                batch_size=r["batch_size"],
                peak_memory_gb=r.get("peak_memory_gb"),
                flops=r.get("flops"),
            )

    elif TASK == "cv":
        # CV 모델용 (torchvision.models 사용)
        # model_name = "resnet101"
        # model_name = "efficientnet_b7"
        # model_name = "vit_b_16"
        # model_name = "vgg16"
        # model_name = "resnet50"
        # model_name = "densenet121"
        # model_name = "inception_v3"
        # model_name = "convnext_base"
        # model_name = "vit"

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
        print("deepspeed profiler")
        for r in results:
            print_compact_result(
                model_type="cv",
                model_name=model_name,
                input_desc=f"{r['img_size']}x{r['img_size']}",
                batch_size=r["batch_size"],
                peak_memory_gb=r.get("peak_memory_gb"),
                flops=r.get("flops"),
            )
    
    elif TASK == "diffusion":
        # Stable Diffusion XL 모델용
        # model_name = "stabilityai/stable-diffusion-xl-base-1.0"
        model_name = "runwayml/stable-diffusion-v1-5"
        
        device = "cuda" if torch.cuda.is_available() else "cpu"  # memory measurement only works with CUDA
        dtype = torch.float16 if device.startswith("cuda") else torch.float32
        
        # GPU 개수 확인
        num_gpus = torch.cuda.device_count() if device.startswith("cuda") else 0
        print(f"\n================ GPU Information =================")
        print(f"Available GPUs: {num_gpus}")
        if num_gpus > 0:
            for i in range(num_gpus):
                print(f"  GPU {i}: {torch.cuda.get_device_name(i)}")
        print(f"Using: {device} (single GPU mode)")
        print("-" * 80)
        
        # Pipeline 방식으로 로드 (사용자 제시 방식)
        unet, pipe = load_diffusion(model_name, device=device, dtype=dtype)
        
        # 다양한 latent 크기와 배치 사이즈 테스트
        # SD1.5: 512x512 이미지 -> latent 64x64
        # SDXL : 1024x1024 이미지 -> latent 128x128
        default_latent = 128 if ("stable-diffusion-xl" in model_name or model_name == "stabilityai/stable-diffusion-xl-base-1.0") else 64
        test_configs = [
            {"latent_height": default_latent, "latent_width": default_latent, "batch_size": 1, "seq_len": 77},
        ]
        
        results = []
        
        # 1. Text Encoder 프로파일링
        print("\n================ Text Encoder Profiling =================")
        text_encoder = pipe.text_encoder
        text_encoder.eval()
        text_encoder_result = profile_text_encoder_forward(
            text_encoder,
            batch_size=1,
            seq_len=77,
            device=device,
        )
        results.append(text_encoder_result)
        
        # 2. UNet 프로파일링
        print("\n================ UNet Profiling =================")
        for i, config in enumerate(test_configs, 1):
            diffusion_result = profile_diffusion_forward(
                unet,
                latent_height=config["latent_height"],
                latent_width=config["latent_width"],
                batch_size=config["batch_size"],
                device=device,
                seq_len=config["seq_len"],
            )
            results.append(diffusion_result)
        
        # 3. VAE Decoder 프로파일링
        print("\n================ VAE Decoder Profiling =================")
        vae = pipe.vae
        vae.eval()
        vae_result = profile_vae_decoder_forward(
            vae,
            latent_height=default_latent,
            latent_width=default_latent,
            batch_size=1,
            device=device,
        )
        results.append(vae_result)
        
        print("\n================ Diffusion Summary =================")
        print("deepspeed profiler")
        print(f"Model: {model_name}")
        print(f"Device: {device}, Dtype: {dtype}")
        print(f"GPUs Used: {num_gpus} (single GPU mode)")
        print("Note: All components (Text Encoder, UNet, VAE Decoder) are profiled")
        if device.startswith("cpu"):
            print("Note: Memory measurement is only available for CUDA device.")
        print("-" * 80)
        # 컴포넌트별로 구분해서 출력
        for r in results:
            # flops와 macs가 숫자인지 문자열인지 확인
            flops_str = f"{float(r['flops']):.2e}" if isinstance(r['flops'], (int, float)) else str(r['flops'])
            macs_str = f"{float(r['macs']):.2e}" if isinstance(r['macs'], (int, float)) else str(r['macs'])
            peak_mem_str = f"{r['peak_memory_gb']:.2f} GB" if r['peak_memory_gb'] is not None else "N/A"
            model_mem_str = f"{r['model_memory_gb']:.2f} GB" if r.get('model_memory_gb') is not None else "N/A"
            act_mem_str = f"{r['activation_memory_gb']:.2f} GB" if r.get('activation_memory_gb') is not None else "N/A"
            
            # 컴포넌트별 출력 형식
            if r['stage'] == "text_encoder_forward":
                print(
                        f"[Text Encoder] "
                        f"batch_size={r['batch_size']} "
                        f"seq_len={r['seq_len']} | "
                        f"FLOPs={flops_str}FLOPs | "
                        f"MACs={macs_str} | "
                        f"Peak Memory={peak_mem_str} | "
                        f"Model Memory={model_mem_str} | "
                        f"Activation Memory={act_mem_str}"
                    )
            elif r['stage'] == "vae_decoder_forward":
                print(
                    f"[VAE Decoder] "
                    f"latent_size={r['latent_height']}x{r['latent_width']} "
                    f"batch_size={r['batch_size']} | "
                    f"FLOPs={flops_str}FLOPs | "
                    f"MACs={macs_str} | "
                    f"Peak Memory={peak_mem_str} | "
                    f"Model Memory={model_mem_str} | "
                    f"Activation Memory={act_mem_str}"
                )
            else:  # diffusion_forward (UNet)
                print(
                    f"[UNet] "
                f"latent_size={r['latent_height']}x{r['latent_width']} "
                f"batch_size={r['batch_size']} "
                f"seq_len={r['seq_len']} | "
                f"FLOPs={flops_str}FLOPs | "
                f"MACs={macs_str} | "
                f"Peak Memory={peak_mem_str} | "
                f"Model Memory={model_mem_str} | "
                f"Activation Memory={act_mem_str}"
            )
            
            # Activation Memory 세부 내역 출력 (UNet만)
            if r.get('activation_breakdown') is not None and r['stage'] == "diffusion_forward":
                breakdown = r['activation_breakdown']
                print("\n--- Activation Memory Breakdown ---")
                
                # 입력 텐서들
                if 'inputs' in breakdown:
                    print("Input Tensors:")
                    for key, val in breakdown['inputs'].items():
                        if key != 'total_inputs':
                            print(f"  - {key:25s}: {val:8.4f} GB")
                    print(f"  - {'Total Inputs':25s}: {breakdown['inputs']['total_inputs']:8.4f} GB")
                
                # 출력 텐서
                if 'output' in breakdown:
                    print(f"Output Tensor: {breakdown['output']:8.4f} GB")
                
                # 가장 큰 텐서 정보
                if 'tracked_stats' in breakdown and 'largest_tensor' in breakdown['tracked_stats']:
                    largest = breakdown['tracked_stats']['largest_tensor']
                    print(f"\n=== Largest Tensor ===")
                    print(f"  Name: {largest['name']}")
                    print(f"  Shape: {largest['shape']}")
                    print(f"  Memory: {largest['memory_gb']:8.4f} GB")
                
                # 통계 정보
                if 'tracked_stats' in breakdown:
                    stats = breakdown['tracked_stats']
                    print(f"\n=== Tracked Tensors Statistics ===")
                    print(f"  Total Count: {breakdown.get('num_intermediate_tensors', 0)}")
                    print(f"  Min: {stats['min_gb']:8.4f} GB")
                    print(f"  Max: {stats['max_gb']:8.4f} GB")
                    print(f"  Mean: {stats['mean_gb']:8.4f} GB")
                    print(f"  Median: {stats['median_gb']:8.4f} GB")
                    print(f"  Top 10 Sum: {stats['top10_sum_gb']:8.4f} GB ({stats['top10_percentage']:.1f}% of total)")
                
                # 중간 activation (상위 100개)
                if 'intermediate_top100' in breakdown and len(breakdown['intermediate_top100']) > 0:
                    num_tensors = breakdown.get('num_intermediate_tensors', len(breakdown['intermediate_top100']))
                    print(f"\n=== Top 100 Intermediate Activations (out of {num_tensors} total) ===")
                    for i, item in enumerate(breakdown['intermediate_top100'], 1):
                        print(f"  [{i:3d}] {item['name']:60s} {str(item['shape']):30s}: {item['memory_gb']:8.4f} GB")
                    
                    if 'total_intermediate' in breakdown:
                        print(f"\n  - {'Total Intermediate Activations':60s} {'':30s}: {breakdown['total_intermediate']:8.4f} GB")
                        print(f"  - {'Number of Intermediate Tensors':60s} {'':30s}: {num_tensors}")
                
                # 기타 (추적되지 않은 작은 텐서들)
                if 'other' in breakdown:
                    other_gb = breakdown['other']
                    other_pct = breakdown.get('other_percentage', 0)
                    print(f"\n=== Untracked/Small Tensors ===")
                    print(f"  Memory: {other_gb:8.4f} GB ({other_pct:.1f}% of total activation memory)")
                    print(f"  Note: This includes small tensors not individually tracked,")
                    print(f"        PyTorch internal buffers, and temporary memory allocations.")
                
                # 총합 확인
                total_accounted = (
                    breakdown.get('inputs', {}).get('total_inputs', 0) +
                    breakdown.get('output', 0) +
                    breakdown.get('total_intermediate', 0) +
                    breakdown.get('other', 0)
                )
                print(f"\nTotal Accounted: {total_accounted:8.4f} GB")
                print(f"Measured Activation Memory: {r.get('activation_memory_gb', 0):8.4f} GB")
                print(f"Difference: {abs(total_accounted - r.get('activation_memory_gb', 0)):8.4f} GB")
                print("-" * 80)
        
        # 전체 요약
        print("\n================ Total Summary =================")
        print("deepspeed profiler")
        total_flops = sum(float(r['flops']) if isinstance(r['flops'], (int, float)) else 0 for r in results)
        total_macs = sum(float(r['macs']) if isinstance(r['macs'], (int, float)) else 0 for r in results)
        total_peak_mem = sum(r['peak_memory_gb'] for r in results if r['peak_memory_gb'] is not None)
        total_model_mem = sum(r.get('model_memory_gb', 0) for r in results if r.get('model_memory_gb') is not None)
        total_act_mem = sum(r.get('activation_memory_gb', 0) for r in results if r.get('activation_memory_gb') is not None)
        
        print(f"Total FLOPs: {total_flops:.2e} FLOPs")
        print(f"Total MACs: {total_macs:.2e} MACs")
        print(f"Total Peak Memory: {total_peak_mem:.2f} GB")
        print(f"Total Model Memory: {total_model_mem:.2f} GB")
        print(f"Total Activation Memory: {total_act_mem:.2f} GB")
        print("-" * 80)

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
        print("deepspeed profiler")
        print_compact_result(
            model_type="text-to-audio",
            model_name=model_name,
            input_desc=f"text_seq_len={result['text_seq_len']}",
            batch_size=result["batch_size"],
            peak_memory_gb=result.get("peak_memory_gb"),
            flops=result.get("flops"),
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
        print("deepspeed profiler")
        for r in [rnn_forward_result, rnn_single_step_result]:
            if r['stage'] == "rnn_forward":
                print_compact_result(
                    model_type="rnn",
                    model_name=model_name,
                    input_desc=f"seq_len={r['seq_len']}",
                    batch_size=r["batch_size"],
                    peak_memory_gb=r.get("peak_memory_gb"),
                    flops=r.get("flops"),
                )
            elif r['stage'] == "rnn_single_step":
                print_compact_result(
                    model_type="rnn",
                    model_name=model_name,
                    input_desc=f"past_seq_len={r['past_seq_len']}",
                    batch_size=r["batch_size"],
                    peak_memory_gb=r.get("peak_memory_gb"),
                    flops=r.get("flops"),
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
        print("deepspeed profiler")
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
