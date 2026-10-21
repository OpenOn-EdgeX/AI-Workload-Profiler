"""시나리오 모델 목록 — 저장소 README "Supported Models" 를 그대로 옮긴 것.

scenario.py(디스패처)와 job.py(파드 안)가 같이 쓴다. 다운로드 순서 = 이 순서
(작은 것부터라 앞쪽 모델로 먼저 시험해 볼 수 있다).

Diffusion 은 README 의 SD 1.x/SDXL/SD3.x 중 SDXL 을 쓴다: SD3.5-large 는 fp16 으로도
~27GB 라 MIG 1g.24gb 슬라이스 하나에 안 들어간다.
"""

# name: (kind, source, hf allow_patterns or None)
#   kind = cv | llm | diffusion | audio
#   cv 의 source 는 torchvision 이름, 나머지는 HF repo id
SDXL_FILES = [
    "model_index.json", "scheduler/*", "tokenizer/*", "tokenizer_2/*",
    "text_encoder/config.json", "text_encoder/model.fp16.safetensors",
    "text_encoder_2/config.json", "text_encoder_2/model.fp16.safetensors",
    "unet/config.json", "unet/diffusion_pytorch_model.fp16.safetensors",
    "vae/config.json", "vae/diffusion_pytorch_model.fp16.safetensors",
]
MUSICGEN_FILES = ["*.json", "*.txt", "*.model", "pytorch_model*.bin"]  # state_dict.bin(audiocraft 형식) 제외
LLM_FILES = ["*.json", "*.safetensors", "*.py", "*.txt", "*.model", "*.tiktoken"]

MODELS = {
    "resnet50":           ("cv", "resnet50", None),
    "resnet101":          ("cv", "resnet101", None),
    "efficientnet_b7":    ("cv", "efficientnet_b7", None),
    "vit_b_16":           ("cv", "vit_b_16", None),
    "mobilenet_v3_large": ("cv", "mobilenet_v3_large", None),
    "mobilenet_v2":       ("cv", "mobilenet_v2", None),
    "regnet_y_800mf":     ("cv", "regnet_y_800mf", None),
    "qwen2.5-0.5b":       ("llm", "Qwen/Qwen2.5-0.5B-Instruct", LLM_FILES),
    "qwen3-0.6b":         ("llm", "Qwen/Qwen3-0.6B", LLM_FILES),
    "tinyllama-1.1b":     ("llm", "TinyLlama/TinyLlama-1.1B-Chat-v1.0", LLM_FILES),
    "llama-3.2-1b":       ("llm", "meta-llama/Llama-3.2-1B", LLM_FILES),
    "qwen3-1.7b":         ("llm", "Qwen/Qwen3-1.7B", LLM_FILES),
    "sdxl":               ("diffusion", "stabilityai/stable-diffusion-xl-base-1.0", SDXL_FILES),
    "llama-3.2-3b":       ("llm", "meta-llama/Llama-3.2-3B", LLM_FILES),
    "musicgen-medium":    ("audio", "facebook/musicgen-medium", MUSICGEN_FILES),
    "exaone-3.5-2.4b":    ("llm", "LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct", LLM_FILES),
    "musicgen-large":     ("audio", "facebook/musicgen-large", MUSICGEN_FILES),
}


def download(names):
    """HF/torch 캐시로 받기 (호스트에서 실행, 파드는 오프라인으로 읽기만 한다)."""
    from huggingface_hub import snapshot_download
    for n in names:
        kind, src, patterns = MODELS[n]
        print(f"==> {n} ({src})", flush=True)
        try:
            if kind == "cv":
                from torchvision.models import get_model_weights
                get_model_weights(src).DEFAULT.get_state_dict(progress=False)
            else:
                snapshot_download(src, allow_patterns=patterns)
            print(f"    ok: {n}", flush=True)
        except Exception as e:  # 게이트 모델(meta-llama) 권한 없음 등 — 나머지는 계속
            print(f"    FAIL: {n}: {type(e).__name__}: {e}", flush=True)


def is_cached(name):
    kind, src, patterns = MODELS[name]
    if kind == "cv":
        from torchvision.models import get_model_weights
        import os
        from torch.hub import get_dir
        url = get_model_weights(src).DEFAULT.url
        return os.path.exists(os.path.join(get_dir(), "checkpoints", os.path.basename(url)))
    from huggingface_hub import snapshot_download
    try:
        snapshot_download(src, allow_patterns=patterns, local_files_only=True)
        return True
    except Exception:
        return False


if __name__ == "__main__":
    import os
    import sys
    # torchvision import 가 CUDA 드라이버를 초기화하면 이 프로세스가 GPU 를 잡고 있게 되고,
    # 그동안 HAMi 의 MIG 인스턴스 생성이 "In use by another client" 로 전부 실패한다.
    # 다운로드에는 GPU 가 필요 없으니 아예 안 보이게 한다.
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    cmd, names = sys.argv[1], sys.argv[2:] or list(MODELS)
    if cmd == "download":
        download(names)
    elif cmd == "check":
        missing = [n for n in names if not is_cached(n)]
        print(" ".join(missing))
