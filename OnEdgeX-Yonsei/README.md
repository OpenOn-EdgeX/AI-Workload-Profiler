<<<<<<< HEAD
# AI Model Resource Profiler & Hardware Mapping

LLM 및 Transformer 모델의 **메모리 사용량**, **FLOPs**, **KV Cache**를 정확하게 측정하고, 최적의 추론 하드웨어(CPU/NPU/GPU)를 자동으로 추천하는 프로파일링 도구입니다.

## 🎯 주요 기능

- ✅ **실시간 연산 추적**: PyTorch 연산(matmul, softmax 등)을 실제로 가로채서 정확한 FLOPs 계산
- ✅ **메모리 프로파일링**: Activation memory, Weight memory, KV cache를 개별 측정
- ✅ **하드웨어 추천**: 모델 특성 분석 후 CPU/NPU/GPU 중 최적 하드웨어 제안
- ✅ **상세 리포트**: 레이어별, 연산별 통계를 CSV로 저장
- ✅ **CLI 지원**: 다양한 모델과 시퀀스 길이를 쉽게 테스트

## 📦 설치

```bash
# 필수 패키지 설치
pip install torch transformers pandas

# Repository 클론
git clone <your-repo-url>
cd ai-profiling
```

## 🚀 사용법

### 기본 실행

```bash
python3 resource_profiler_mapping.py
```

**기본 설정**: Qwen3-0.6B 모델, sequence length 1, fp16

### 커맨드라인 옵션

```bash
# Sequence length 지정
python3 resource_profiler_mapping.py --seq_len 128
python3 resource_profiler_mapping.py -s 512

# 다른 모델 사용
python3 resource_profiler_mapping.py --model "meta-llama/Llama-2-7b-hf"
python3 resource_profiler_mapping.py -m "distilbert-base-uncased"

# 데이터 타입 변경
python3 resource_profiler_mapping.py --dtype fp32
python3 resource_profiler_mapping.py -d fp16

# 복합 사용
python3 resource_profiler_mapping.py -m "gpt2" -s 256 -d fp32
```

### 옵션 상세

| 옵션 | 짧은 형태 | 설명 | 기본값 |
|------|----------|------|--------|
| `--seq_len` | `-s` | 입력 시퀀스 길이 | 1 |
| `--model` | `-m` | HuggingFace 모델 이름 | "Qwen/Qwen3-0.6B" |
| `--dtype` | `-d` | 데이터 타입 (fp16/fp32) | fp16 |

## 📊 출력 결과

### 1. 모델 요약
```
===== MODEL SUMMARY =====
Model: Qwen/Qwen3-0.6B
Layers: 28, Hidden size: 896
Sequence length: 128
```

### 2. Tensor 연산 통계
```
📊 TENSOR OPERATIONS:
  Total tensor operations: 1,234
  Total FLOPs: 1,234.5 MFLOPs
  Total activation memory: 12,345.6 KB

  Top operations by FLOPs:
    matmul              :    1000.50 MFLOPs
    softmax             :     100.25 MFLOPs
    ...
```

### 3. Module 연산 통계
```
📦 MODULE OPERATIONS:
  Total modules: 450
  Total FLOPs: 800.3 MFLOPs
  Total weight memory: 1,200.5 MB

  By operation type:
                    FLOPs_M  activation_memory_KB  weight_memory_KB
  Linear              650.2                 850.3            980.2
  Attention-Module    120.5                 200.1            150.8
  ...
```

### 4. 메모리 요약
```
================================================================================
TOTAL MEMORY REQUIREMENTS
================================================================================

📊 Memory Breakdown:
  Activation Memory (from tensor ops):      125.50 MB
  Weight Memory (model parameters):       1,200.30 MB
  KV Cache Memory (for generation):          12.80 MB
  --------------------------------------------------
  TOTAL (without KV cache):               1,325.80 MB
  TOTAL (with KV cache):                  1,338.60 MB
                                              1.31 GB

📐 KV Cache Formula:
  KV_cache = 2 × num_layers × seq_len × hidden_size × dtype_bytes
           = 2 × 28 × 128 × 896 × 2
           = 12,845,056 bytes
           = 12.25 MB
```

### 5. 하드웨어 추천
```
================================================================================
HARDWARE RECOMMENDATION
================================================================================

🎯 Recommended Hardware: GPU

📊 Device Scores:
  GPU     : ████████░░ (8/10)
  NPU     : ████░░░░░░ (4/10)
  CPU     : ██░░░░░░░░ (2/10)

💡 Reasoning:
  1. Medium model (614.8M params) → NPU/GPU suitable
  2. High compute intensity (125.3) → Compute-bound, GPU efficient
  3. Long sequence (512) → GPU parallelism beneficial
  4. High FLOPs (1234.5M) → GPU acceleration needed

🔍 Key Metrics:
  Model Parameters:          614,800,000 (614.8M)
  Total FLOPs:             1,234,567,890 (1234.6M)
  Arithmetic Intensity:              125.34 FLOPs/byte
  Total Memory (w/ KV):             1,338.60 MB
  Sequence Length:                      128
```

### 6. CSV 출력 파일

실행 후 자동으로 생성되는 파일:

- **`tensor_operations.csv`**: 모든 Tensor 연산(matmul, softmax 등)의 상세 정보
- **`module_operations.csv`**: 모든 nn.Module(Linear, Attention 등)의 상세 정보

## 🧮 측정 항목

### FLOPs (Floating Point Operations)
- **Matmul**: `2 × M × K × N`
- **Softmax**: `3 × numel` (exp, sum, div)
- **LayerNorm**: `4 × numel`
- **Linear**: `2 × batch × in_features × out_features`

### Memory
- **Activation Memory**: 모든 중간 텐서(입출력)의 메모리 사용량
- **Weight Memory**: 모델 파라미터(학습된 가중치)의 총 크기
- **KV Cache**: `2 × num_layers × seq_len × hidden_size × dtype_bytes`

### Arithmetic Intensity
```
Arithmetic Intensity = Total FLOPs / Total Memory Access
```
- **낮음 (< 10)**: Memory-bound → CPU/NPU 효율적
- **높음 (> 50)**: Compute-bound → GPU 효율적

## 🎯 하드웨어 추천 로직

### CPU 추천 조건
- 모델 크기 < 100M params
- FLOPs < 100M
- Sequence length < 128
- 총 메모리 < 500MB

### NPU 추천 조건
- 모델 크기: 100M - 1B params
- 중간 수준의 Arithmetic Intensity (10-50)
- 고정된 입력 크기
- 전력 효율 중요

### GPU 추천 조건
- 모델 크기 > 1B params
- FLOPs > 1 GFLOPs
- Sequence length > 512
- KV cache > 100MB (생성 모델)
- 높은 Arithmetic Intensity (> 50)

## 📝 사용 예시

### 예시 1: 작은 분류 모델
```bash
python3 resource_profiler_mapping.py -m "distilbert-base-uncased" -s 64
# 결과: CPU 또는 NPU 추천
```

### 예시 2: 중간 크기 생성 모델
```bash
python3 resource_profiler_mapping.py -m "Qwen/Qwen3-0.6B" -s 512
# 결과: GPU 추천 (KV cache 증가)
```

### 예시 3: 대형 언어 모델
```bash
python3 resource_profiler_mapping.py -m "meta-llama/Llama-2-7b-hf" -s 2048
# 결과: GPU 필수
```

### 예시 4: Vision 모델
```bash
python3 resource_profiler_mapping.py -m "google/vit-base-patch16-224" -s 196
# 결과: NPU 또는 GPU 추천
```

## 🔬 기술적 세부사항

### 작동 원리

1. **함수 래핑 (Function Wrapping)**
   - PyTorch의 `torch.matmul`, `torch.softmax` 등을 런타임에 가로채기
   - 실제 연산 전후로 FLOPs와 메모리 측정

2. **Module Hooking**
   - `nn.Module`의 `register_forward_hook`을 사용
   - 각 레이어의 입출력 shape 및 파라미터 수 추적

3. **실시간 프로파일링**
   - 실제 forward pass 동안 모든 연산 기록
   - 중복 집계 없이 정확한 측정

### 지원 연산

#### Tensor 연산
- matmul, mm, bmm, addmm, baddbmm
- softmax, log_softmax
- add, sub, mul, div
- gelu, relu, silu

#### Module 연산
- Linear
- Embedding
- LayerNorm
- Attention (전체 블록)
- MLP/FFN

## ⚠️ 주의사항

1. **첫 실행 시**: 모델을 HuggingFace에서 다운로드하므로 시간이 걸릴 수 있습니다.
2. **GPU 메모리**: 대형 모델(> 7B)은 충분한 GPU 메모리가 필요합니다.
3. **Sequence Length**: 긴 시퀀스(> 2048)는 메모리 부족 가능성이 있습니다.
4. **측정 오버헤드**: 함수 래핑으로 인해 실제 추론보다 느릴 수 있습니다.

## 🛠️ 트러블슈팅

### CUDA Out of Memory
```bash
# Sequence length를 줄이거나 CPU 모드로 실행
CUDA_VISIBLE_DEVICES="" python3 resource_profiler_mapping.py -s 64
```

### 모델 다운로드 실패
```bash
# HuggingFace 토큰 설정
huggingface-cli login
```

### Import Error
```bash
# 패키지 재설치
pip install --upgrade torch transformers pandas
```

## 📚 참고 자료

- [PyTorch Profiler](https://pytorch.org/tutorials/recipes/recipes/profiler_recipe.html)
- [Transformer Memory Optimization](https://huggingface.co/docs/transformers/perf_train_gpu_one)
- [FLOPs Calculation Methods](https://github.com/Lyken17/pytorch-OpCounter)

## 📄 라이선스

이 프로젝트는 MIT 라이선스를 따릅니다.

## 🤝 기여

이슈 및 PR은 언제든 환영합니다!

## 📧 문의

질문이나 제안사항은 이슈로 남겨주세요.

---

**Made with ❤️ for AI Infrastructure Optimization**
=======
# OnEdgeX-Yonsei
>>>>>>> 93f11904ccadbae7ba3d8087a16396e5c37a3c73
