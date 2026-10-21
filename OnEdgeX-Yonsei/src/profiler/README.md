# Runtime Profiler

실제 PyTorch forward 실행으로 FLOPs/메모리를 측정하는 CLI입니다.

## 지원 모델 타입

- `cv`
  - ResNet50 (`resnet50`)
  - ResNet101 (`resnet101`)
  - EfficientNet-B7 (`efficientnet_b7`)
  - ViT-B/16 (`vit_b_16`)
  - MobileNetV3-Large (`mobilenet_v3_large`)
  - MobileNetV2 (`mobilenet_v2`)
  - RegNetY-800MF (`regnet_y_800mf`)
- `llm`
  - GPT-2 (`openai-community/gpt2`)
  - Qwen3-0.6B (`Qwen/Qwen3-0.6B`)
  - Llama-2-7B (`meta-llama/Llama-2-7b-hf`)
  - TinyLlama-1.1B-Chat (`TinyLlama/TinyLlama-1.1B-Chat-v1.0`)
  - Phi-2 (`microsoft/phi-2`)
- `diffusion`
  - SD1.x / SDXL / SD3/SD3.5 (HF repo id)
- `text-to-audio`
  - MusicGen Large (`facebook/musicgen-large`)
  - MusicGen Medium (`facebook/musicgen-medium`)

## 실행 예시

```bash
cd /home/seungwon/EdgeAI/OnEdgeX-Yonsei
```

CV:
```bash
python src/profiler/main.py -model_type cv -model_name resnet50 -img_height 224 -img_width 224
```

LLM:
```bash
python src/profiler/main.py -model_type llm -model_name openai-community/gpt2 -seq_len 512
```

Diffusion:
```bash
python src/profiler/main.py -model_type diffusion -model_name stabilityai/stable-diffusion-3.5-large -seq_len 77 -latent_height 64 -latent_width 64 --num_inference_steps 1
```

Text-to-Audio:
```bash
python src/profiler/main.py -model_type text-to-audio -model_name facebook/musicgen-large -seq_len 256
```

Voice alias:
```bash
python src/profiler/main.py -model_type voice -model_name musicgen-medium -seq_len 256
```

## 오프라인(로컬 캐시만 사용)

```bash
python src/profiler/main.py -model_type llm -model_name openai-community/gpt2 -seq_len 512 --local_files_only
```

## 주요 옵션

- `-model_type`: `cv|llm|diffusion|text-to-audio|voice`
- `-model_name`: 모델 id/이름
- `-batch_size`: 배치 크기
- `-seq_len`: llm/diffusion/text-to-audio 시퀀스 길이
- `-img_size`: cv에서 이미지 한 변(높이/너비 동시 설정)
- `-img_height`, `-img_width`: cv 입력 크기
- `-latent_height`, `-latent_width`: diffusion latent 크기
- `--num_inference_steps`: diffusion denoiser 반복 횟수
- `--dtype`: `auto|fp16|bf16|fp32`
- `--device`: `auto|cpu|cuda`
- `--trace_file`: Chrome trace json 저장 경로
- `--local_files_only`: 허깅페이스 로컬 캐시만 사용
- `--no_pretrained`: cv에서 torchvision pretrained weight 미사용

## 출력 항목

- `Memory`
  - `weight`: 파라미터+버퍼 메모리
  - `input`: 입력 텐서 메모리
  - `output`: 출력 텐서 메모리
  - `activation_peak_est`: 활성화 메모리 추정치
  - `cuda_peak_allocated` (CUDA에서만)
  - `cpu_alloc_sum_profiler`
- `FLOPs`
  - `flops`: profiler 기반 forward FLOPs (GFLOPs)
