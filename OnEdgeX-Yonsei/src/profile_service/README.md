# profile_service

KETI ↔ 연세대 프로파일링 gRPC 서버.
명세: `연세대 모델 정의 및 메트릭_v8.docx` 1-1 / 1-2 (연산량, `Profile`), 2-1 / 2-2 (샘플링, `Sample`).
Kueue 대기열이나 실행 중인 워크로드의 Pod 가 요청하면, 그래프 분석으로
메모리 · 연산량(`resource_profile`)을 돌려준다.

| 파일 | 내용 |
|---|---|
| `proto/onedgex_profile.proto` | `onedgex.profile.v1.ProfileService/Profile`. 필드 이름 · 형식 = 명세 v5 표 그대로 |
| `graph_profile.py` | 요청 → `resource_profile` (`src/onnx/onnx_analyzer.py` GPU 실행 모델) |
| `partition_predictions.py` | 파티션별 예측 (성균관대 SliceWise A100 MIG 실측 카탈로그) |
| `skku_request.py` | 성균관대 1-1 계획안 요청 생성 (배치마다 그래프 분석 → `required_memory_mb`, `fit_mem`) |
| `profile_store.py` | 결과 저장 (내부용: 위즈온텍 YR-2 / YR-3 의 `profile_id` · `created_at`, 성균관대 요청의 `profile_version`), `outputs/profile_store/profiles.jsonl` |
| `server.py` / `client.py` | 서버 / 요청 JSON 을 보내는 클라이언트 |
| `spec_check.py` | 요청 / 응답 JSON 을 명세 v8 표와 필드 하나씩 대조 (`scripts/test_profile_service.sh` 가 씀) |
| `examples/` | 1-1 요청 예시 (cv 추론, cv 학습, llm) |
| `web/` | 통합 화면 데모 (KETI 9월 deck 의 위즈온텍 화면을 localhost 웹으로, 연세대 칸만 실제 서비스 연결) |
| `gen_proto.sh` | proto 수정 뒤 `*_pb2*.py` 재생성 |

## 실행

```bash
conda activate edge
python src/profile_service/server.py --port 50051
python src/profile_service/client.py src/profile_service/examples/resnet50_infer1.json
python src/profile_service/client.py src/profile_service/examples/resnet50_sample1.json -o sample.json
```

전 구간 확인 (resnet50 추론1: 1-1 / 2-1 gRPC, YR-3 HTTP, 기록이 없으면 xpuperf 로 먼저 만든다):

```bash
./scripts/test_profile_service.sh            # --record 로 기록 새로 만들기
```

클라이언트는 요청 JSON 에 `request_type` 이 있으면 1-1 (`Profile`), 없으면 2-1 (`Sample`) 로 보낸다.

## 필드 (명세 v5)

요청 1-1: `request_id`, `request_type`, `model_id`, `model_type`,
`workload` {`workload_id`, `kind`, `input_shape`, `precision`, `slo.latency_p95`, `slo.throughput_per_sec`}.
응답 1-2: `request_id`, `request_type`, `model_id`, `model_type`,
`profile` {`resource_profile` {`required_memory_mb`, `flops_per_request`}, `partition_predictions`}.
분석할 수 없는 요청은 gRPC `INVALID_ARGUMENT` 와 사유 메시지 (명세에 status / error 필드가 없음).

## 값을 구하는 방법

| 필드 | 형식 | cv `[배치, 채널, 높이, 너비]` | llm `[배치, 입력 토큰 수, 생성 토큰 수]` |
|---|---|---|---|
| `required_memory_mb` | int / MB | 가중치 + (입력 + 출력 + activation) × 배치 + 작업 공간 7 MB + torch 기본 512 MB | 가중치 + prefill 피크(입력 토큰) + 생성 토큰만큼 늘어나는 KV 캐시 + torch 기본 512 MB |
| `flops_per_request` | int / FLOPs | 배치 1 그래프 × 배치 | 입력 + 생성 토큰 전체 그래프 |

- 메모리는 MB (1 MB = 1024^2 bytes, 위즈온텍 기준).
- cv ONNX 는 배치 1 고정으로 export 돼 있어서 배치 1 로 분석하고 곱한다.
- llm 연산량: 선형 연산은 prefill + KV 캐시 decode 의 합과 같고, attention 은 그래프의
  s × s 행렬곱을 그대로 센다 (decode 보다 조금 크게 나옴, qwen3-0.6b [1,128,64] 에서 4% 미만).
- torch 기본 사용량 512 MB: L40S, torch 2.10.0+cu128, CUDA context + cuBLAS · cuDNN 핸들 실측.
  명세에 런타임 필드가 없어 KETI 파드는 torch 로 본다.
- 모델 위치: cv 는 torchvision 이름, llm 은 `model_id` 를 Hugging Face repo id 로 찾는다.
  llm ONNX 가 없으면 `.venv-onnx` (setup.sh) 에서 export 한다 (qwen2.5-0.5b 32 초).

## 샘플링 (2-1 / 2-2, `Sample`) = 요청 단위 COZ

- 요청 2-1: `request_id`, `model_id`, `model_type`, `workload` (1-1 과 같은 워크로드 정보).
- 응답 2-2: `request_id`, `model_id`, `model_type`, `coz`, `plans` (`plans` 는 아직 빈 배열).
- 위즈온텍 HTTP (`--http-port`, 명세 v8 위즈온텍 ↔ 연세대):
  - YR-1 `GET /models` → `{items: [{model_id}]}` (결과가 저장된 모델)
  - YR-2 `GET /profiles?model_id=<id>` → `{items: [{profile_id, condition, summary {flops_g, memory_mb, note}, created_at}]}`,
    분석 조건(종류 · 정밀도 · 입력)마다 최신 1 건. 저장소의 결과만 돌려준다 (새로 분석하지 않음).
    `memory_mb` 는 명세대로 10^6 bytes (1-2 의 `required_memory_mb` 는 MiB). `model_id` 가 없으면 400.
  - YR-3 `GET /profiles/{request_id}/coz` → `{request_id, model_id, model_type, coz}`, 2-2 와 같은 파일. 없는 request_id 는 404.

`coz` = 이 요청(request_id, pod 워크로드 하나)의 `.coz` 파일 내용 그대로 (libcoz 텍스트, `coz_request.py`).
COZ 뷰어 ([plasma-umass/coz](https://github.com/plasma-umass/coz) `viewer/`) 를 고치지 않고 그대로 그린다:
문자열을 파일로 저장해 Load Profile 하거나, 뷰어 코드에서 `loadProfileFromText(body.coz)` 로 넘긴다.

```
startup         time=1793241276097223496
experiment      selected=keti-20261023-0004  speedup=0.0000  duration=2191410245  selected-samples=5
progress-point  name=request_latency  type=source  delta=5
experiment      selected=keti-20261023-0004  speedup=0.2500  duration=2105862725  selected-samples=5
progress-point  name=request_latency  type=source  delta=5
...
```
(실제 구분자는 탭, JSON 안에서는 `\t` · `\n` 으로 보인다)

| 필드 | 줄 | 형식 / 단위 | 설명 |
|---|---|---|---|
| `time` | startup | int / ns | 기록 시작 시각 |
| `selected` | experiment | string | request_id |
| `speedup` | experiment | float | 더 주는 자원, 장치 전체 대비 (MIG 슬라이스 1개 = 0.25, NPU PE 1개 = 0.125) |
| `duration` | experiment | int / ns | 요청 `delta` 건 처리 시간 합 |
| `selected-samples` | experiment | int | 요청 수 (= `delta`) |
| `name` | progress-point | string | `request_latency` |
| `delta` | progress-point | int | 처리한 요청 수 (5) |

요청 1건 처리 시간 = `duration / delta`, 뷰어의 y 는 이 값을 `speedup` 0 과 비교한 단축 비율이다.
JSON 응답 파일 통째로는 뷰어가 못 읽는다 (줄마다 레코드여야 함) — `coz` 값만 넘긴다.
값은 워크로드 파드를 xpuperf (`~/Edge/xpu_perf`) 아래에서 `XPUPERF_OUT=<--sample-root>/<workload_id>` 로
돌린 기록에서, 바쁜 쪽 장치(GPU / NPU) 작업을 coupled replay (`scripts/k8s/causal.py`) 로 다시 돌려
파티션을 k 배로 주면 요청 처리 시간이 얼마나 줄어드나를 잰 것이다. 기록이 없으면 `NOT_FOUND`.
COZ 뷰어는 `delta` 가 5 미만인 점을 버리므로 (`MIN_DELTA`) 점마다 replay 결과로 요청 5 건을 쓴다.
Minimum Points 는 뷰어가 점 개수(GPU 4, NPU 2 등)에 맞춰 자동으로 낮춘다. 파일은 ASCII 만 쓴다.

저장: `<--coz-dir>/<request_id>.coz` (= `coz` 값 그대로) + `<request_id>.meta.json` (model_id, model_type;
뷰어는 모르는 줄이 있으면 Invalid Profile 이라 분리). YR-3 는 둘을 합쳐 3-2 JSON 으로 보낸다.

## 통합 화면 데모 (`web/`)

KETI 9월 deck 의 위즈온텍 통합 화면 슬라이드(p.19, 20, 22, 28, 36, 37, 38, 48)를 그대로 웹으로 띄운 것.
`web/slides.py` 가 deck 의 도형을 위치 · 색 · 글꼴 · 글자 그대로 HTML 로 옮기고 (`web/slides/pNN.html`),
`index.html` 은 그 위에서 연세대 칸의 값만 실제 서비스 응답으로 바꾸고 주황 테두리로 강조한다
(1-1 · 2-1 gRPC, YR-3 HTTP). 다른 기관 칸은 deck 의 설계 예시 값 그대로.
deck 에 COZ 그래프는 없어서, p.37 (YR-3 자리) 아래에 plasma-umass/coz 뷰어(수정 없음)로 3-2 의 `coz` 를 띄운다.

```bash
python src/profile_service/server.py --port 50051 --http-port 8061 &
python src/profile_service/web/app.py --port 8090     # http://localhost:8090
# deck 이 바뀌면 다시 옮기기
python src/profile_service/web/slides.py "<KETI deck>.pptx" 19 20 22 28 36 37 38 48
```

**실제 실행** (화면 위 패널, `web/pipeline.py`): 이미지 한 장을 올리면 한 요청이 실제로 끝까지 돈다.
KETI FIFO 대기열 (KETI 스케줄러 대신 가장 단순한 FIFO: 도착 순서, 한 번에 하나) → 1-1 → 1-2 (그래프 분석) →
성균관대 1-1 (`skku_request.build_plan_request`) → 성균관대 1-2 = **SliceWise planner** (`integration/` 그대로:
`profile_to_catalog.py` → 시나리오 (GPU 1 장, 목표 처리량 = SLO) → `plan_scenario.py`, MILP · gurobipy) →
KETI 승인 → k8s 파드 (계획 첫 배치의 A100 프로파일을 PRO 6000 의 같거나 큰 프로파일로, HAMi 가 MIG 생성) →
ImageNet 사전학습 resnet50 으로 분류 (xpu_perf 기록) → 파드가 2-1 → 2-2 (COZ). 끝나면 결과가 워크로드 하나로 남아
모든 화면이 그 값으로 바뀐다. planner 중간 파일은 `outputs/skku/<요청>/`.
SliceWise MILP 는 GPU 수를 먼저 줄이고 GPU 안의 슬라이스 수는 줄이지 않아, GPU 1 장이면 남는 슬라이스를 채운다
(예: 목표 100 req/s 에 4g + 3g). gurobipy 는 pip 휠의 제한 라이선스로 돈다 (이 규모는 충분).

메모리 구성(모델 가중치 / 실행 데이터 / torch 기본)은 `graph_profile.memory_parts` — `required_memory_mb` 와 같은 계산의 항목별 값.

## partition_predictions (성균관대 통합)

`integration/model_map.yaml` 에서 SliceWise 워크로드와 짝이 있는 모델 · 입력 형태만 나온다
(resnet50 · vgg16 · vit_b_16 224×224, Llama-3.2-3B 1024/128 · 2048/64, gpt2-medium 64/64 · 512/512).
값은 SliceWise 가 A100 40GB MIG 에서 잰 카탈로그 그대로, 반올림 없이 (`method = "measured"`):
`latency_p95` = `timeMsP95` (요청 1건 전체, llm 은 생성 끝까지), `throughput_per_sec` = `mu`,
llm 은 `ttft_p95` / `tpot_p95` = `ttftMsP95` / `tpotMsP95` (cv 는 null).

- KETI 1-2: 요청 배치의 행만, 명세 표 필드만 (`device_model`, `partition`, `partition_size_mb`, `batchsize`,
  `latency_p95`, `throughput_per_sec`). 카탈로그가 없거나 TRAIN 이면 빈 배열.
- 성균관대 1-1 (`skku_request.py`): 카탈로그의 모든 배치. 배치마다 그래프 분석을 다시 해서
  `required_memory_mb` 과 `fit_mem` (≤ `partition_size_mb`) 을 채운다. SliceWise 카탈로그의
  `peakMemMb` 는 CV 에서 0 이라 메모리 적합 판정은 이 값이 처음이다.

```bash
python src/profile_service/skku_request.py src/profile_service/examples/resnet50_infer1.json -o plan_request.json
```

카탈로그 변환 · 원본 대조는 `integration/` (`profile_to_catalog.py`, `check_catalog.py`).
계획안(성균관대 1-2)은 성균관대 planner 가 만든다. 이름 통일 기록은 `integration/NAMING.md`.

## TRAIN (resnet50 만)

학습 1 step (forward + backward + optimizer) 기준, fp16 · bf16 은 autocast 혼합 정밀도.
명세에 optimizer 필드가 없어 torchvision resnet50 학습 레시피(SGD, momentum 0.9)로 계산한다
(`TRAIN_OPTIMIZER`).

| 항목 | 값 |
|---|---|
| 가중치 | fp32 |
| gradient + optimizer 상태 | 가중치 × (1 + 1) |
| 작업 메모리 | max(act_factor × 그래프 중간 텐서 합(배치 1) × 배치 + const, step_floor × 가중치) |
| `flops_per_request` | (forward + 2 × forward − 첫 conv) × 배치 + optimizer 원소당 연산 × 파라미터 수 |

보정 (`TRAIN_CALIBRATION`): L40S 에서 fp32 / bf16 / fp16 × 4 optimizer × batch 1–128 = 60건,
step 2 · 3 의 `max_memory_allocated` 와 비교해 −2.2 ~ +0.9 % (평균 0.49 %).
backward / forward 연산 비율 1.9711 은 torch `FlopCounterMode` 와 일치.
edge env 에서 CUDA backward 를 돌릴 땐 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` 필요
(furiosa-torch 백엔드 자동 로드가 autograd 를 깨뜨림 — 측정 때만 해당, 서버는 GPU 를 쓰지 않음).

## 아직 안 되는 것 (INVALID_ARGUMENT)

- `kind = TRAIN` 의 resnet50 외 모델, `precision = int8`
- `model_type` 이 diffusion · text-to-audio
- `partition_predictions`: SliceWise 카탈로그 밖의 모델 · 입력 형태 (연세대 자체 예측 없음)
