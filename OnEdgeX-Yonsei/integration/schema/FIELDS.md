# 연세대 ↔ 성균관대 필드 (명세 v5)

연세대가 성균관대에 넘기는 것은 명세 `연세대 모델 정의 및 메트릭_v5.docx` 의
**성균관대 1-1 계획안 요청**이다 (`src/profile_service/skku_request.py` 가 만든다).
연세대 몫 = 자원 요구량 + 민감도, 성균관대 몫 = 파티셔닝 + 매핑.
이름을 바꾼 이력은 [`../NAMING.md`](../NAMING.md).

## 성균관대 1-1 요청 → SliceWise 카탈로그

`partition_predictions` 한 행이 카탈로그 `options[]` 한 개가 된다 (`profile_to_catalog.py`).
SliceWise 쪽 이름은 성균관대 코드라서 바꾸지 않고 변환만 한다.

| 명세 v5 (연세대) | SliceWise 카탈로그 | 값 / 단위 | 출처 |
|---|---|---|---|
| `partition` | `profile` | `1g` … `7g` | 장치 mig-rules |
| `batchsize` | `batch` | int | |
| `throughput_per_sec` | `mu` | req/s | 민감도 (지금은 SliceWise A100 실측) |
| `latency_p95` | `latencyMsP95` (원본 llm 은 `timeMsP95`) | ms, 요청 1건 전체 | 민감도 |
| `ttft_p95` / `tpot_p95` | `ttftMsP95` / `tpotMsP95` | ms, llm 만 | 민감도 |
| `required_memory_mb` | `peakMemMb` | MB = MiB, 값 그대로 | 연세대 그래프 분석 |
| `fit_mem` | `fitMem` | bool (`required_memory_mb ≤ partition_size_mb`) | 연세대 그래프 분석 |
| `method` | `analysisMethod` (추가 필드) | `measured` / `predicted` | |
| `workload.slo.latency_p95` 와 `latency_p95` 비교 | `fitSlo` | bool | |
| `fit_mem and fitSlo` | `fit` (planner 는 이 값만 봄) | bool | |
| `workload.workload_id` | `analysisWorkloadId` (추가 필드) | | |
| `profile_version` | `analysisVersion` (추가 필드) | | |
| `workload.input_shape` | `metadata.requestShape` | cv `imgHeight` · `imgWidth`, llm `promptLen` · `outputTokens` | |

- 카탈로그 `workload` · `modelMatch` · `placementGroup` 은 `model_map.yaml` 에서 (모델, 입력 형태)로 찾고,
  짝이 없으면 `workload_id` 를 쓴다.
- 추가 필드(`analysis*`)를 붙여도 되는 근거: planner 의 `profile_catalog_from_yaml()` 은 모르는 키를
  버리지 않고 `metrics` 에 담는다 (`mig-gpu-provisioning/k8s-extension-go/planner-engine/app/feasible_options.py`).
- 변환 확인: `check_catalog.py` 가 성능 필드(`mu`, `latencyMsP95`, `ttftMsP95`, `tpotMsP95`)를 SliceWise
  원본과 비교한다. resnet50_image 25행 · llama_p1024_o128 4행 모두 불일치 0 (2026-10-27).
- 카탈로그로 가지 않는 것: NPU 행, `kind = TRAIN` (SliceWise 카탈로그가 추론 실측).

## 단위

- 명세 메모리는 MB (1 MB = 1024^2 bytes, 위즈온텍 기준으로 통일). SliceWise `peakMemMb` · mig-rules `memoryMb` 와
  같은 단위라 변환 없음. 시간 ms, 처리량 req/s.
- GPU 파티션 이름은 SliceWise `mig-rules` 의 `profiles[].name` 과 같게 쓴다 (`1g`, `2g`, ...).
  파티션 메모리는 GPU 모델마다 달라 `partition_size_mb` 로 따로 적는다.
- NPU 파티션은 PE 묶음 범위(`pe0-3`)로 쓴다 (명세 timeline · plans 와 같음).

## 확정이 필요한 항목 (10-1 회의, 10-27 갱신)

| # | 항목 | 현재 안 | 확인 대상 |
|---|---|---|---|
| 1 | `workload_id` 형식 | KETI 가 부여한 문자열 그대로 (`infer1`) — 명세 v5 반영 | KETI |
| 2 | 전송 방식 | KETI ↔ 연세대 gRPC (`onedgex.profile.v1`), 연세대 ↔ 성균관대 미정 | 성균관대 |
| 3 | 연세대가 SliceWise 카탈로그까지 만들지 | 연세대는 성균관대 1-1 요청까지, 카탈로그 변환은 `profile_to_catalog.py` 로 제공 | 성균관대 |
| 4 | 지연 지표 | p95 만 (`latency_p95`, llm 은 `ttft_p95` · `tpot_p95` 추가) | 성균관대 · 위즈온텍 |
| 5 | 시간 분할 예측 | 명세 v5 에 필드 없음 (보류) | KETI (KETRIS) · 성균관대 |
| 6 | 학습 워크로드 지표 | `kind = TRAIN` 은 학습 1 step 기준, 처리량 단위 미정 | KETI · 위즈온텍 |
| 7 | PRO 6000 MIG 프로파일 메모리 | 1g = 24576 MB, 2g = 49152 MB, 4g = 98304 MB | 서버에서 `nvidia-smi mig -lgip` 로 확인 |
| 8 | RNGD PE 묶음별 메모리 | pe4 = 24576 MB (가정) | `furiosa-smi` 로 확인 |
