import torch
from torch import nn
from diffusers import DiffusionPipeline
from fvcore.nn import FlopCountAnalysis
import subprocess

# =========================================================
# 설정
# =========================================================
# model_id = "runwayml/stable-diffusion-v1-5"
model_id = "stabilityai/stable-diffusion-3.5-large"
device = "cuda" if torch.cuda.is_available() else "cpu"
dtype = torch.float16 if device == "cuda" else torch.float32
num_inference_steps = 50
prompt = "a photo of a pig eating a banana"

# =========================================================
# GPU 메모리 유틸
# =========================================================
def _gb(x_bytes: int) -> float:
    return float(x_bytes) / (1024**3)


def _cuda_peak_allocated_gb() -> float:
    if not torch.cuda.is_available():
        return 0.0
    return _gb(torch.cuda.max_memory_allocated())


def _cuda_reset_peak():
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def _nvidia_smi_used_mb() -> float:
    # 가능한 경우 nvidia-smi 기준 사용량을 함께 표시
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
        # multi-gpu면 첫 번째만
        first = out.splitlines()[0].strip()
        return float(first)
    except Exception:
        return -1.0


# =========================================================
# 파이프라인 로드
# =========================================================
pipe = DiffusionPipeline.from_pretrained(
    model_id,
    torch_dtype=dtype,
    use_safetensors=True,
    variant="fp16" if dtype == torch.float16 else None,
).to(device)

# 구성요소 획득 (모델별로 유무가 다름: SD1.x/SDXL=unet, SD3/3.5=transformer)
vae = getattr(pipe, "vae", None)
unet = getattr(pipe, "unet", None)
transformer = getattr(pipe, "transformer", None)

# diffusers 파이프라인은 nn.Module이 아니라서 pipe.eval() 이 없습니다.
# 실제 모델 모듈들을 eval 모드로 전환합니다.
for name in ["text_encoder", "text_encoder_2", "text_encoder_3", "unet", "transformer", "vae"]:
    m = getattr(pipe, name, None)
    if m is not None:
        m.eval()

# =========================================================
# 1. Text Encoder FLOPs (SD3는 text encoder가 여러 개일 수 있음)
# =========================================================
text_flops_total = 0.0

def _tokenize(tok, max_len: int = 77):
    # tokenizer별 기본 max length가 다르므로 안전하게 클램프
    model_max = getattr(tok, "model_max_length", max_len)
    try:
        model_max = int(model_max)
    except Exception:
        model_max = max_len
    max_len = min(max_len, model_max) if model_max > 0 else max_len
    return tok(prompt, padding="max_length", max_length=max_len, return_tensors="pt")

# (tokenizer, text_encoder) 쌍을 가능한 만큼 수집
text_pairs = []
for tok_attr, enc_attr in [
    ("tokenizer", "text_encoder"),
    ("tokenizer_2", "text_encoder_2"),
    ("tokenizer_3", "text_encoder_3"),
]:
    tok = getattr(pipe, tok_attr, None)
    enc = getattr(pipe, enc_attr, None)
    if tok is not None and enc is not None:
        text_pairs.append((tok_attr, enc_attr, tok, enc))

print("=" * 80)
print("[Text Encoders]")
if not text_pairs:
    print("No text encoder/tokenizer found in pipeline.")
else:
    _cuda_reset_peak()
    for tok_attr, enc_attr, tok, enc in text_pairs:
        text_inputs = _tokenize(tok, max_len=77)
        input_ids = text_inputs.input_ids.to(device)
        with torch.no_grad():
            flops_text = FlopCountAnalysis(enc, input_ids)
            text_flops = flops_text.total()
        text_flops_total += float(text_flops)
        print(f"- {enc_attr} (via {tok_attr}): {text_flops / 1e9:.2f} GFLOPs")

print(f"Text Encoder Total: {text_flops_total / 1e9:.2f} GFLOPs")
print(f"Peak CUDA allocated (Text Encoders): {_cuda_peak_allocated_gb():.2f} GB")

# =========================================================
# 2. Denoiser FLOPs (Diffusion step 1회 기준)
# =========================================================
batch_size = 1
latent_h = latent_w = 64  # 512 / 8
timestep = torch.tensor([500], device=device, dtype=torch.long)

denoiser_step_flops = 0.0
denoiser_name = None

if unet is not None:
    denoiser_name = "unet"
    _cuda_reset_peak()
    latent = torch.randn((batch_size, 4, latent_h, latent_w), device=device, dtype=dtype)

    # encoder_hidden_states는 text_encoder 출력 기반이 가장 자연스럽지만,
    # 모델/파이프라인마다 text encoder 구성이 다르므로 config 기반 더미를 fallback으로 사용
    if getattr(pipe, "text_encoder", None) is not None and text_pairs:
        # 첫 번째 text encoder의 hidden state를 사용
        tok_attr, enc_attr, tok, enc = text_pairs[0]
        text_inputs = _tokenize(tok, max_len=77)
        input_ids = text_inputs.input_ids.to(device)
        with torch.no_grad():
            encoder_hidden_states = enc(input_ids)[0]
    else:
        cross_attn_dim = getattr(getattr(unet, "config", None), "cross_attention_dim", 768)
        encoder_hidden_states = torch.randn(batch_size, 77, int(cross_attn_dim), device=device, dtype=dtype)

    unet_inputs = (latent, timestep, encoder_hidden_states)
    with torch.no_grad():
        flops_denoiser = FlopCountAnalysis(unet, unet_inputs)
        denoiser_step_flops = float(flops_denoiser.total())

elif transformer is not None:
    denoiser_name = "transformer"
    _cuda_reset_peak()
    cfg = getattr(transformer, "config", None)
    in_channels = int(getattr(cfg, "in_channels", 16))
    joint_attention_dim = int(getattr(cfg, "joint_attention_dim", 4096))
    pooled_projection_dim = int(getattr(cfg, "pooled_projection_dim", 2048))

    hidden_states = torch.randn((batch_size, in_channels, latent_h, latent_w), device=device, dtype=dtype)
    encoder_hidden_states = torch.randn((batch_size, 77, joint_attention_dim), device=device, dtype=dtype)
    pooled_projections = torch.randn((batch_size, pooled_projection_dim), device=device, dtype=dtype)

    transformer_inputs = (hidden_states, encoder_hidden_states, pooled_projections, timestep)
    with torch.no_grad():
        flops_denoiser = FlopCountAnalysis(transformer, transformer_inputs)
        denoiser_step_flops = float(flops_denoiser.total())

else:
    denoiser_name = "none"
    denoiser_step_flops = 0.0

total_denoiser_flops = denoiser_step_flops * num_inference_steps

print("=" * 80)
print(f"[Denoiser: {denoiser_name}]")
print(f"FLOPs (per step): {denoiser_step_flops / 1e9:.2f} GFLOPs")
print(f"FLOPs ({num_inference_steps} steps): {total_denoiser_flops / 1e12:.2f} TFLOPs")
print(f"Peak CUDA allocated (Denoiser): {_cuda_peak_allocated_gb():.2f} GB")

# =========================================================
# 3. VAE Decoder FLOPs
# =========================================================
vae_flops = 0.0

if vae is not None:
    _cuda_reset_peak()
    # SD3/3.5는 latent channel이 16인 경우가 있어 config 기반으로 생성
    vae_latent_channels = int(getattr(getattr(vae, "config", None), "latent_channels", 4))
    vae_latent = torch.randn((1, vae_latent_channels, 64, 64), device=device, dtype=dtype)

    # fvcore는 nn.Module을 기대하므로, decode 함수를 감싸는 작은 모듈을 정의


    class VaeDecodeWrapper(nn.Module):
        def __init__(self, vae_module: nn.Module):
            super().__init__()
            self.vae = vae_module

        def forward(self, x):
            # AutoencoderKL.decode(sample=x)를 호출
            return self.vae.decode(x)


    vae_decode_module = VaeDecodeWrapper(vae).to(device)
    vae_decode_module.eval()

    with torch.no_grad():
        flops_vae = FlopCountAnalysis(vae_decode_module, vae_latent)
        vae_flops = float(flops_vae.total())

print("=" * 80)
print("[VAE Decoder]")
print(f"FLOPs: {vae_flops / 1e9:.2f} GFLOPs")
print(f"Peak CUDA allocated (VAE Decoder): {_cuda_peak_allocated_gb():.2f} GB")

# =========================================================
# 4. 전체 FLOPs 요약
# =========================================================
total_flops = text_flops_total + total_denoiser_flops + vae_flops

print("=" * 80)
print("[Total FLOPs Summary]")
print(f"Text Encoders: {text_flops_total / 1e9:.2f} GFLOPs")
print(f"Denoiser Tot : {total_denoiser_flops / 1e12:.2f} TFLOPs")
print(f"VAE Decoder  : {vae_flops / 1e9:.2f} GFLOPs")
print("-" * 80)
print(f"TOTAL        : {total_flops / 1e12:.2f} TFLOPs")
print("=" * 80)

# =========================================================
# 5. 메모리 요약 (참고용)
# =========================================================
if torch.cuda.is_available():
    peak_alloc_gb = _gb(torch.cuda.max_memory_allocated())
    peak_reserved_gb = _gb(torch.cuda.max_memory_reserved())
    used_mb = _nvidia_smi_used_mb()
    print("[Memory Summary]")
    print(f"PyTorch peak allocated: {peak_alloc_gb:.2f} GB")
    print(f"PyTorch peak reserved : {peak_reserved_gb:.2f} GB")
    if used_mb >= 0:
        print(f"nvidia-smi used       : {used_mb/1024:.2f} GB")
