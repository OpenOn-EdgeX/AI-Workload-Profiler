# AI Model Resource Profiler & Hardware Recommendation

LLM 및 CV 모델의 메모리, FLOPs를 측정하고 최적 하드웨어를 추천하는 도구입니다.

## 주요 기능

- ✅ LLM/CV 모델 지원
- ✅ 메모리 프로파일링 (Activation, Weight, KV Cache)
- ✅ FLOPs 측정
- ✅ 하드웨어 추천 (CPU/NPU/GPU)

## 설치

```bash
pip install torch transformers pandas ultralytics
```

## 사용법

### LLM 모델

```bash
# 기본 실행
python3 ./src/resource_profiler_mapping.py -m "gpt2" -s 256 -d fp32

# 다른 모델
python3 ./src/resource_profiler_mapping.py -m "Qwen/Qwen3-0.6B" -s 512 -d fp16
```

### CV 모델 (YOLOv8)

```bash
python3 ./src/resource_profiler_mapping.py -t cv -m "yolov8n.pt" -i 640 -d fp32
```

### 옵션

| 옵션 | 짧은 형태 | 설명 | 기본값 |
|------|----------|------|--------|
| `--model` | `-m` | 모델 이름 (LLM: HuggingFace, CV: yolov8n.pt) | "Qwen/Qwen3-0.6B" |
| `--model_type` | `-t` | 모델 타입 (llm/cv) | "llm" |
| `--seq_len` | `-s` | LLM 시퀀스 길이 | 1 |
| `--img_size` | `-i` | CV 이미지 크기 | 640 |
| `--dtype` | `-d` | 데이터 타입 (fp16/fp32) | "fp16" |

## 출력 예시

```
📊 Memory Requirements:
  Weight Memory:          12.04 MB
  Activation Memory:       4.10 MB
  KV Cache Memory:         0.00 MB
  TOTAL (w/ KV):          16.15 MB

🎯 Recommended Hardware: NPU

🔍 Key Metrics:
  Model Parameters:          3.2M
  Total FLOPs:             4373.6M
  Image Size:                640x640
  Power Consumption:         100W
  Energy Consumption:      247.0mJ
```

## 하드웨어 추천

- **메모리 필터링**: 실행 가능한 하드웨어만 고려
- **종합 점수**: 실행 시간과 전력 소비를 정규화하여 평가
- **CV 모델**: 전력 효율을 고려하여 NPU 우선 고려

## 프로파일링 데이터 저장

- LLM: `log/{model_name}_{dtype}_seq1.json` (seq_len=1 데이터 저장 후 재사용)
- CV: `log/{model_name}_{dtype}_img{img_size}.json`

## 파일 구조

```
src/
├── resource_profiler_mapping.py  # 메인 스크립트
├── llm_forward_pass.py           # LLM forward pass 및 계산
├── cv_forward_pass.py            # CV forward pass 및 계산
└── hw_recommend.py               # 하드웨어 추천 로직
```
