# AI Model Resource Profiler & Hardware Recommendation

AI 모델의 리소스 사용량(메모리, FLOPs)을 분석하고 최적 하드웨어 구성을 추천하는 도구입니다.

## 지원 모델

### Computer Vision Models
- **ResNet50** (`resnet50`)
- **ResNet101** (`resnet101`)
- **EfficientNet-B7** (`efficientnet_b7`)

### Large Language Models
- **GPT-2** (`gpt2`)
- **Qwen3-0.6B** (`Qwen/Qwen3-0.6B`)
- **Llama-2-7B** (`meta-llama/Llama-2-7b-hf`)

## 설치

```bash
pip install torch transformers onnx torchvision pandas
```

## 사용 방법

### 기본 명령어

```bash
python src/onnx/main.py -model_type <cv|llm> -model_name <model_name> [options]
```

### 실행 예시

**CV 모델:**
```bash
python src/onnx/main.py -model_type cv -model_name resnet50
python src/onnx/main.py -model_type cv -model_name resnet101 -img_height 320 -img_width 320
```

**LLM 모델:**
```bash
python src/onnx/main.py -model_type llm -model_name gpt2 -seq_len 512
python src/onnx/main.py -model_type llm -model_name Qwen/Qwen3-0.6B -seq_len 1024
```

### 주요 옵션

| Option | Description | Default |
|--------|-------------|---------|
| `-model_type` | 모델 타입: `cv` 또는 `llm` | 필수 |
| `-model_name` | 모델 이름 | 필수 |
| `-batch_size` | 배치 크기 | `1` |
| `-img_height` | 이미지 높이 (CV 전용) | `224` |
| `-img_width` | 이미지 너비 (CV 전용) | `224` |
| `-seq_len` | 시퀀스 길이 (LLM 전용) | `1024` |
| `--skip_flops` | FLOPs 계산 건너뛰기 | `False` |

## 작동 방식

1. **모델 분석**: ONNX 형식으로 변환하여 메모리 사용량과 FLOPs를 분석합니다.
2. **리소스 계산**: 모델의 가중치 메모리, 활성화 메모리, KV 캐시(LLM)를 계산합니다.
3. **하드웨어 추천**: 가상 리소스 풀(vCPU, vGPU, vNPU)을 기반으로 최적 하드웨어 구성을 추천합니다.
   - 메모리 및 계산 제약 조건을 고려
   - 시간(60%)과 전력(40%) 점수를 종합하여 최적 옵션 선택

## 출력 예시

```
Memory:
  weight: 25.10 GB
  kv cache: 1.00 GB
  total: 26.22 GB
FLOPs:
  flops: 15735.79 GFLOPs
HW Recommendation:
  HW Mapping: 4x vNPU-medium
```
