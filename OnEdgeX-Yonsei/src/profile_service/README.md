# profile_service

KETI ↔ 연세대 연산량 프로파일링 gRPC 서버.
명세: `연세대 모델 정의 및 메트릭_v5.docx` 1-1 (요청) / 1-2 (응답).
Kueue 대기열이나 실행 중인 워크로드의 Pod 가 요청하면, 그래프 분석으로
메모리 · 연산량(`resource_profile`)을 돌려준다.

| 파일 | 내용 |
|---|---|
| `proto/onedgex_profile.proto` | `onedgex.profile.v1.ProfileService/Profile`. 필드 이름 = 명세 JSON 필드 이름 |
| `graph_profile.py` | 요청 → `resource_profile` (`src/onnx/onnx_analyzer.py` GPU 실행 모델) |
| `profile_store.py` | `profile_id` · `profile_version` · `created_at` 부여, `outputs/profile_store/profiles.jsonl` |
| `server.py` / `client.py` | 서버 / 요청 JSON 을 보내는 클라이언트 |
| `examples/` | 1-1 요청 예시 (cv 추론, cv 학습, llm) |
| `gen_proto.sh` | proto 수정 뒤 `*_pb2*.py` 재생성 |

## 실행

```bash
conda activate edge
python src/profile_service/server.py --port 50051
python src/profile_service/client.py src/profile_service/examples/resnet50_infer1.json
```

## 값을 구하는 방법

| 필드 | cv `[배치, 채널, 높이, 너비]` | llm `[배치, 입력 토큰 수, 생성 토큰 수]` |
|---|---|---|
| `memory_breakdown_gib.model` | 가중치 | 가중치 |
| `memory_breakdown_gib.runtime_data` | (입력 + 출력 + activation) × 배치 + 작업 공간 7 MiB | prefill 피크(입력 토큰) + 생성 토큰만큼 늘어나는 KV 캐시 |
| `memory_breakdown_gib.other` | `runtime` 의 기본 사용량 실측값, 실측 없으면 null | 같음 |
| `flops_per_request` | 배치 1 그래프 × 배치 | 입력 + 생성 토큰 전체 그래프 |

- cv ONNX 는 배치 1 고정으로 export 돼 있어서 배치 1 로 분석하고 곱한다.
- llm 연산량: 선형 연산은 prefill + KV 캐시 decode 의 합과 같고, attention 은 그래프의
  s × s 행렬곱을 그대로 센다 (decode 보다 조금 크게 나옴, qwen3-0.6b [1,128,64] 에서 4% 미만).
- `other`: `torch` = 512 MiB (L40S, torch 2.10.0+cu128, CUDA context + cuBLAS · cuDNN 핸들).
  실측 GPU 는 L40S — `onnx_analyzer` 의 GPU 실행 모델이 L40S 로 보정돼 있어 기준을 맞춤
  (같은 측정이 PRO 6000 에선 692 MiB 로 26% 다름).
  `vllm` · `furiosa-llm` · `onnxruntime` 은 아직 실측 없음 → null. `required_memory_gib` 은 null 을 빼고 더한다.
- 모델 위치: `model_uri` 가 null 이면 cv 는 torchvision 이름, llm 은 Hugging Face repo id 로 찾는다.
  llm ONNX 가 없으면 `.venv-onnx` (setup.sh) 에서 export 한다 (qwen2.5-0.5b 32 초).

## TRAIN (resnet50 만)

학습 1 step (forward + backward + optimizer) 기준. `workload.optimizer` 필수
(`sgd` / `sgd_momentum` / `adam` / `adamw`), fp16 · bf16 은 autocast 혼합 정밀도.

| 필드 | 값 |
|---|---|
| `model` | 가중치 (fp32) |
| `train_state` | gradient + optimizer 상태 = 가중치 × (1 + 0 / 1 / 2 / 2) |
| `runtime_data` | max(act_factor × 그래프 중간 텐서 합(배치 1) × 배치 + const, step_floor × 가중치) |
| `flops_per_request` | (forward + 2 × forward − 첫 conv) × 배치 + optimizer 원소당 연산 × 파라미터 수 |

보정 (`TRAIN_CALIBRATION`): L40S 에서 fp32 / bf16 / fp16 × 4 optimizer × batch 1–128 = 60건,
step 2 · 3 의 `max_memory_allocated` 와 비교해 −2.2 ~ +0.9 % (평균 0.49 %).
backward / forward 연산 비율 1.9711 은 torch `FlopCounterMode` 와 일치.
edge env 에서 CUDA backward 를 돌릴 땐 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 필요
(furiosa-torch 백엔드 자동 로드가 autograd 를 깨뜨림 — 측정 때만 해당, 서버는 GPU 를 쓰지 않음).

## 아직 안 되는 것 (status = "failed" 로 돌려줌)

- `kind = TRAIN` 의 resnet50 외 모델, `precision = int8`
- `model_type` 이 diffusion · text-to-audio
- `model_uri` 가 `hf://` · `file://` 외 (s3 등), `hf://<repo>@<revision>`
- `partition_predictions` 는 빈 배열 (성균관대 연동 단계에서 채움)
- `device_type` 은 `gpu` 만 (NPU 는 컴파일 아티팩트 기반 분석을 붙일 예정)
