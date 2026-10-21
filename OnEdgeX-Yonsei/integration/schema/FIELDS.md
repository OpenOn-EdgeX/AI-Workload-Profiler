# 연세대 프로파일 필드 (`profile/v1`)

연세대(OnEdge)가 성균관대 · KETI · 위즈온텍에 넘기는 프로파일 결과의 필드
정의. 스키마는 `profile.schema.json`.

레코드 1개 = 워크로드 1개 × 분석 조건 1개 × 버전 1개.

## 필드 표

| 발표자료 항목 | 필드 | OnEdge 출처 | SliceWise 카탈로그 |
|---|---|---|---|
| 공통 · 워크로드 번호 | `workloadId` | KETI 부여값 | `analysisWorkloadId` (추가 필드) |
| 공통 · 버전 | `profileVersion` | 보정마다 +1 | `analysisVersion` (추가 필드) |
| 공통 · 출처 | `source` | `yonsei/onedge` | `analysisSource` (추가 필드) |
| 공통 · 관측 시각 | `observedAt` | 분석 종료 시각 | `analysisObservedAt` (추가 필드) |
| 학습 / 추론 | `workloadKind` | - | 없음 (SliceWise 는 추론만) |
| 모델 | `model.name`, `model.family` | `-model_name`, `-model_type` | `model_map.yaml` 로 `workload`, `modelMatch` 결정 |
| 정밀도 / Batch | `conditions.precision`, `conditions.batch` | `--dtype`, `-batch_size` | `batch` |
| 입력 크기 | `conditions.imgHeight` 등 | `-img_height`, `-seq_len` 등 | `metadata.requestShape` |
| 메모리 · 모델 | `memory.modelMiB` | `weight_memory_mb` / `weight_memory_gb` | - |
| 메모리 · 실행 데이터 | `memory.runtimeDataMiB` | input + output + activation + kv cache | - |
| 메모리 · 추가 | `memory.extraMiB` | 런타임 여유분 (OnEdge 에 아직 없음) | - |
| 필요 메모리 | `memory.totalMiB` | 위 세 항목 합 | `peakMemMb` |
| 연산량 | `compute.gflopsPerRequest` | `flops` (GFLOPs) | - |
| GPU · NPU 민감도 | `deviceSupport[]` + 장치별 `partitionPredictions[]` | `profiler/main.py` (GPU), `furiosa/bench.py` (NPU) | GPU 항목만 사용 |
| 공간 크기별 p95 | `partitionPredictions[].latencyMsP95` | (3단계에서 추가) | `latencyMsP95` |
| 처리량 | `partitionPredictions[].throughputPerSec` | (3단계에서 추가) | `mu` |
| LLM 지연 | `ttftMsP95`, `tpotMsP95` | (3단계에서 추가) | `ttftMsP95`, `tpotMsP95` |
| 메모리 적합 | `partitionPredictions[].fitMem` | `totalMiB <= partitionMemoryMiB` | `fitMem` |
| 시간 분할 비율 | `partitionPredictions[].timeShare` | - | 없음 (SliceWise 는 공간 분할만) |
| 실측 / 추정 | `partitionPredictions[].method` | - | `analysisMethod` (추가 필드) |
| 신뢰도 | `confidence.score`, `confidence.basis` | 실측 대비 예측 오차 | `analysisConfidence` (추가 필드) |
| 분석 요청 연결 | `analysisRequestId` | 성균관대 요청 번호 | - |
| 보정 이력 | `calibration` | 위즈온텍 실측 | SliceWise `runtimeProfileCorrection` 과 같은 규칙 |

## SliceWise 카탈로그로 바꾸는 규칙

`partitionPredictions[]` 중 `device: gpu` 항목 1개가 카탈로그 `options[]` 1개가 된다.

| 카탈로그 필드 | 값 |
|---|---|
| `workload`, `modelMatch`, `placementGroup` | `model_map.yaml` 에서 찾음 |
| `family` | `model.family` |
| `batch` | `conditions.batch` |
| `profile` | `partition` (1g, 2g, ...) |
| `mu` | `throughputPerSec` |
| `latencyMsP95`, `ttftMsP95`, `tpotMsP95` | 같은 이름 그대로 |
| `peakMemMb` | `memory.totalMiB` |
| `fitMem` | `fitMem` |
| `fitSlo` | 워크로드 요청의 SLO 와 p95 비교 |
| `fit` | `fitMem and fitSlo` (planner 는 이 값만 봄) |
| `analysis*` | 공통 필드 · 신뢰도 · method 를 그대로 붙임 |

추가 필드를 붙여도 되는 근거: planner 의 `profile_catalog_from_yaml()` 은
모르는 키를 버리지 않고 `metrics` 에 그대로 담는다
(`mig-gpu-provisioning/k8s-extension-go/planner-engine/app/feasible_options.py`).
그래서 SliceWise 코드를 고치지 않고 출처 · 버전을 계획안까지 끌고 갈 수 있다.

카탈로그로 가지 않는 것: NPU 항목, `timeShare < 1.0` 항목, `TRAIN` 워크로드.
이 정보는 KETI · 위즈온텍이 연세대 프로파일을 직접 읽어서 쓴다.

## 단위와 이름

- 메모리는 전부 MiB. SliceWise `peakMemMb` 에 넣을 때도 값을 바꾸지 않는다
  (SliceWise 측정값도 MiB 기준).
- GPU 파티션 이름은 SliceWise `mig-rules` 의 `profiles[].name` 과 같게 쓴다
  (`1g`, `2g`, ...). 파티션 메모리는 GPU 모델마다 다르므로 `partitionMemoryMiB`
  로 따로 적는다.
- NPU 파티션은 RNGD 의 PE 묶음 수(`pe1`, `pe2`, `pe4`, `pe8`)로 쓴다.
  `src/furiosa/bench.py --fusion N` 의 N 과 같다.

## 확정이 필요한 항목 (10-1 회의)

| # | 항목 | 현재 안 | 확인 대상 |
|---|---|---|---|
| 1 | `workloadId` 형식 | KETI 가 부여한 문자열 그대로 (`infer1`) | KETI |
| 2 | 전송 방식 | 파일 (JSON) 우선, 이후 API | 4개 기관 |
| 3 | 연세대가 SliceWise 카탈로그까지 만들지 | 연세대가 변환해서 제공 | 성균관대 |
| 4 | 지연 지표 | p95 를 기본, 평균은 선택 | 성균관대 · 위즈온텍 |
| 5 | 시간 분할 예측 | `timeShare` 로 표현, SliceWise 로는 안 넘김 | KETI (KETRIS) · 성균관대 |
| 6 | 학습 워크로드 지표 | `throughputPerSec` 를 초당 step 으로 | KETI · 위즈온텍 |
| 7 | PRO 6000 MIG 프로파일 메모리 | 1g = 24 GiB, 2g = 48 GiB, 4g = 96 GiB | 서버에서 `nvidia-smi mig -lgip` 로 확인 |
| 8 | RNGD PE 묶음별 메모리 | pe4 = 24 GiB (가정) | `furiosa-smi` 로 확인 |
