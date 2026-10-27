# 이름 통일 기록 (2026-10-27)

원칙: **용도가 같으면 이름도 같다.** 기준은 명세 `연세대 모델 정의 및 메트릭_v5.docx` 의 JSON 필드 이름
(snake_case, 단위는 이름 끝: `_mb`, `_ns`, `_p95` = ms). 메모리는 전부 MB (1 MB = 1024^2 bytes). 명세 변경은 docx 에 추적 변경(작성자 "연세대")으로 남아 있다.
성균관대 · KETI 코드 안의 이름은 바꾸지 않고 대응만 적는다.

## 1. 명세 v4 → v5

| 위치 | 변경 전 | 변경 후 | 이유 |
|---|---|---|---|
| 위즈온텍 YR-2 `items[].summary` | `flops_g` (GFLOPs) | `flops_per_request` (FLOPs) | 1-2 `resource_profile.flops_per_request` 와 같은 값 |
| 위즈온텍 YR-2 `items[].summary` | `memory_mb` (MB, 10^6 bytes) | `required_memory_mb` (MB, 1024^2 bytes) | 1-2 `resource_profile.required_memory_mb` 와 같은 값 |
| KETI 2-2 `gpu_raw` | `t` | `t_ns` | timeline 의 `t_ns` 와 같은 샘플 시각 |
| KETI 2-2 `npu_raw` | `t` | `t_ns` | 같음 |
| KETI 2-2 `npu_raw` | `t0` | `t0_ns` | 같은 단위 규칙 |
| 성균관대 1-2 응답 | `planned_at` | `created_at` | 1-2 응답 · YR-2 의 결과 생성 시각과 같은 용도 |

메모리 단위 MB 통일 (위즈온텍이 MB 를 쓰므로 GiB 를 쓰던 곳을 모두 MB 로, 예시 값은 × 1024):

| 위치 | 변경 전 (GiB) | 변경 후 (MB) |
|---|---|---|
| 1-2 `resource_profile` | `required_memory_gib` | `required_memory_mb` |
| 1-2 `resource_profile` | `memory_breakdown_gib.model` · `runtime_data` · `other` | `memory_breakdown_mb.model` · `runtime_data` · `other` |
| 1-2 `partition_predictions` | `partition_size_gib` | `partition_size_mb` |
| 성균관대 1-1 `partition_predictions` | `partition_size_gib`, `required_memory_gib` | `partition_size_mb`, `required_memory_mb` |
| KETI 2-2 · 성균관대 1-2 `plans[].placements[]` | `partition_size_gib` | `partition_size_mb` |

MB 를 1024^2 bytes 로 정한 이유: 연세대 분석기 · SliceWise `peakMemMb` · mig-rules `memoryMb` 가 모두 이 단위라
변환 없이 이어진다. v4 YR-2 예시 메모의 "MB(10^6 bytes)" 와는 4.9% 다르다.

같은 객체인데 필드가 달랐던 곳 (필드 추가로 맞춤):

| 위치 | 추가한 필드 | 맞춘 대상 |
|---|---|---|
| 성균관대 1-1 `workload` | `input_shape`, `precision` | KETI 요청 `workload` (예측 행이 어느 입력 형태 기준인지) |
| KETI 2-1 sample 요청 | `model_uri`, `workload.runtime`, `workload.optimizer` | KETI 1-1 profile 요청 (같은 요청 객체) |
| KETI 1-2 · 성균관대 1-1 `partition_predictions` | `ttft_p95`, `tpot_p95` | `latency_p95` 와 같은 규칙. SliceWise 가 llm SLO 를 이 값으로 판정 |

v5 에서 새로 생긴 필드 전체는 docx 의 추적 변경으로 본다 (`model_uri`, `workload.runtime`, `workload.optimizer`,
1-2 `workload_id` · `profile_id` · `profile_version` · `created_at` · `status` · `error`,
`resource_profile.device_type`, `memory_breakdown_mb.train_state`, `partition_predictions[].method`).

## 2. 연세대 코드

### `integration/` : `profile/v1` (camelCase) → 명세 v5

`profile/v1` 형식은 없앴다. `onedge_profile.py` · `schema/profile.schema.json` 삭제 →
`src/profile_service/graph_profile.py` (그래프 분석) + `skku_request.py` (성균관대 1-1 요청)가 대신한다.
`profile_to_catalog.py` 는 이제 성균관대 1-1 요청을 읽는다.

| `profile/v1` | 명세 v5 | 비고 |
|---|---|---|
| `workloadId` | `workload.workload_id` | |
| `profileVersion` | `profile_version` | |
| `observedAt` | `created_at` | |
| `workloadKind` | `workload.kind` | `INFER` / `TRAIN` |
| `model.name` | `model_id` | |
| `model.family` | `model_type` | |
| `model.version` | `model_version` | |
| `model.graphRef` | `model_uri` | `hf://` · `file://` |
| `conditions.precision` | `workload.precision` | |
| `conditions.batch`, `imgHeight`, `imgWidth`, `promptLen`, `outputTokens` | `workload.input_shape` | cv `[배치, 채널, 높이, 너비]`, llm `[배치, 입력 토큰, 생성 토큰]` |
| `memory.modelMiB` | `memory_breakdown_mb.model` | MiB = MB, 값 그대로 |
| `memory.runtimeDataMiB` | `memory_breakdown_mb.runtime_data` | 값 그대로 |
| `memory.extraMiB` | `memory_breakdown_mb.other` | 값 그대로, 런타임 실측 없으면 null |
| `memory.totalMiB` | `required_memory_mb` | 값 그대로 |
| `compute.gflopsPerRequest` | `flops_per_request` | GFLOPs → FLOPs |
| `partitionPredictions[]` | `partition_predictions[]` | |
| `partitionPredictions[].deviceModel` | `device_model` | |
| `partitionPredictions[].partitionMemoryMiB` | `partition_size_mb` | 값 그대로 |
| `partitionPredictions[].latencyMsP95` | `latency_p95` | ms |
| `partitionPredictions[].ttftMsP95` / `tpotMsP95` | `ttft_p95` / `tpot_p95` | ms |
| `partitionPredictions[].throughputPerSec` | `throughput_per_sec` | |
| `partitionPredictions[].fitMem` | `fit_mem` | |
| `partitionPredictions[].method` | `method` | |
| `partitionPredictions[].device` | `resource_profile.device_type` | |
| `analysisRequestId` | `request_id` | |
| `schemaVersion`, `source` | 없음 | 명세 버전(v5)과 `method` 로 대신 |
| `partitionPredictions[].timeShare`, `latencyMsMean`, `confidence`, `calibration` | 없음 (보류) | 명세 v5 에 필드 없음 |

### `src/profiler/estimate.py`

| 변경 전 | 변경 후 | 이유 |
|---|---|---|
| `--json` 행의 `request_type` (`inference` / `train`) | `workload_kind` (`INFER` / `TRAIN`) | 명세의 `request_type` 은 `profile` / `sample` 이라 같은 이름이 다른 뜻이었음 |
| `--request-type` | `--workload-kind` | 같음 |

`workload_kind` 로 한 이유: 이 파일의 행 키 `kind` 는 이미 `cv` / `llm` (= 명세 `model_type`)이고
`measure.py` 와 저장된 `outputs/measurements/results.json` 이 그 이름을 쓴다 (내부 도구라 그대로 둠).

### `src/profile_service/`

처음부터 명세 v5 이름 그대로 (proto 필드 = JSON 필드).

## 3. 성균관대 SliceWise 카탈로그 (이름 안 바꿈, 변환만)

대응표는 [`schema/FIELDS.md`](schema/FIELDS.md). 요약: `partition`→`profile`, `batchsize`→`batch`,
`throughput_per_sec`→`mu`, `latency_p95`→`latencyMsP95`, `required_memory_mb`→`peakMemMb` (같은 단위), `fit_mem`→`fitMem`.

## 4. 이름은 같지만 용도가 다른 것 (안 바꿈, 읽을 때 주의)

| 이름 | 곳 A | 곳 B |
|---|---|---|
| `slo` | `workload.slo` = 목표값 객체 | `plans[].slo` = 충족 여부 bool |
| `kind` | `workload.kind` = `INFER` / `TRAIN` | `gpu_raw` · `timeline` 의 `kind` = 작업 종류 (`kernel` / `memcpy` …) |
| `kind` | 명세 `workload.kind` | `estimate.py` · `measure.py` 행의 `kind` = `cv` / `llm` (명세 `model_type`) |
| `status` | 1-2 응답 `ok` / `failed` | 성균관대 1-2 `ok` / `no_feasible_plan` |
| `dev` / `device` | `gpu_raw.dev` = CUPTI 장치 번호 int | `timeline.device` = `"GPU0"` 같은 이름 |

## 5. 남은 형식 차이 (이름은 같음)

- `workload.slo.latency_p95` · `throughput_per_sec`: KETI 요청은 문자열(`"100"`), 성균관대 1-1 은 숫자(`100`).
  KETI ↔ 성균관대 연결 쪽이라 연세대는 숫자로 바꿔 옮기기만 한다 (`skku_request.py`).
