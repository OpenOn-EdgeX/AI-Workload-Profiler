# gpuperf

`perf record -g` 스타일의 **GPU 타임라인 샘플링 프로파일러**.
GPU에서 실행된 모든 커널/memcpy를, 그것을 **launch한 CPU 콜체인과 함께** 기록하고,
perf처럼 주기(`-c <ns>`) 기반 샘플로 투영해서 리포트/플레임그래프를 만든다.

각 샘플의 스택 모양:

```
_start → main → forward_pass() → cudaLaunchKernel → cuLaunchKernel → [GPU] vec_add(...)
```

PyTorch 같은 대형 앱도 그대로 동작한다 (Python 인터프리터 → torch dispatcher →
cuBLAS → `[GPU] cutlass::Kernel2<...>` 체인까지 표시). CUDA Graph 런치도
`cuGraphLaunch`의 콜스택으로 귀속된다.

CPython에서 실행하면 CUDA API callback 시점의 interpreted frame도 자동으로 읽어
native 콜체인에 병합한다. 따라서 PyTorch 스크립트는 다음처럼 Python 함수와 정확한
소스 위치부터 GPU 커널까지 한 체인으로 표시된다.

```
main (model.py:80) → forward (model.py:45) → torch::autograd →
at::native::matmul → cuLaunchKernel → [GPU] cutlass::Kernel2<...>
```

PyTorch는 CUDA 연산 중 GIL을 해제하므로 frame 수집 시 callback이 잠시 GIL을 얻는다.
측정 오버헤드를 최소화하거나 Python 콜체인이 필요 없으면
`GPUPERF_PYTHON=0 gpuperf record -- ...`로 비활성화할 수 있다. CPython frame API가
없는 실행 파일에서는 자동으로 native-only 모드로 동작한다.

## 동작 원리

- `lib/libgpuperf.so` (LD_PRELOAD, CUPTI 기반)
  - **Callback API**: 모든 runtime/driver launch·memcpy·memset API 진입 시점에
    `backtrace()`로 CPU 콜스택 캡처, correlation ID → stack 매핑 저장 (스택은 dedup)
  - **Activity API**: `CONCURRENT_KERNEL`/`MEMCPY`/`MEMSET` 레코드로 GPU에서의
    실제 실행 구간(start/end ns)과 correlation ID 수집
  - 프로세스 종료 시 `$GPUPERF_OUT/<pid>.*` JSONL로 덤프 (멀티프로세스 안전)
- `bin/gpuperf` (Python CLI)
  - correlation ID로 GPU 구간 ↔ CPU 스택을 조인
  - GPU 타임라인을 샘플링 주기로 나눠 perf와 같은 의미의 샘플 생성
    (기본 `-c 1000000` = GPU 시간 1ms당 1샘플, 가중치는 duration/period로 정확 계산)
  - 심볼: dladdr(동적 심볼) + addr2line 폴백(static 함수), C++ demangle

## 사용법

```bash
make                                   # lib/libgpuperf.so + test/vecadd 빌드

gpuperf record -- ./my_app args...     # 실행 & 수집 → outputs/gperf.data/
gpuperf record -o outputs/torch.data -- python train.py
gpuperf record --with-perf -- python train.py  # + perf CPU 샘플링 동시 수집(병합 view)

gpuperf report [-c 1000000] [--min-pct 0.5] [--idle]   # flat + 콜체인 트리
gpuperf script [--limit N]             # perf script 스타일 샘플 덤프
gpuperf folded -o out.folded [--idle]  # flamegraph.pl / speedscope 입력 (값 = ns)
gpuperf flamegraph -o flame.svg        # 자체 SVG 플레임그래프
gpuperf view [-p 8123] [-o view.html]  # 인터랙티브 HTML 뷰어 (localhost 서빙)
```

## CPU+GPU 통합 샘플링 (`record --with-perf`)

`perf record`(CPU 주기 샘플링)와 CUPTI(GPU 타임라인)를 동시에 수집해 view에서 병합한다.

- 클록 정렬: preload가 (CUPTI clock, CLOCK_MONOTONIC_RAW) 페어를 meta.json에 기록하고,
  perf는 `-k CLOCK_MONOTONIC_RAW`로 녹화 → 변환 없이 한 타임라인
- 샘플 의미 통일: `-e task-clock -c 1000000` = CPU 시간 1ms당 1샘플
  (GPU 샘플과 동일 단위, `--perf-period`로 조정)
- view의 Flat 탭에 GPU%/CPU% 컬럼이 나뉘어 표시되고 (각자 자기 이벤트 총량 기준),
  Callchain/Flamegraph 탭은 우상단 토글로 GPU time ↔ CPU time 전환
- **GPU-wait 귀속**: `cudaStreamSynchronize` 등 동기화 API 안에서 찍힌 CPU 샘플은
  그 순간 GPU에서 돌던 커널로 귀속되어 `[G-w]` 태그로 표시 (bperf의 [B] 서브클래스와
  같은 구조의 blocking 원인 분석)
- 심볼 태그: `[.]` native / `[k]` OS 커널 / `[py]` Python / `[G-k]` GPU 커널 /
  `[G-io]` memcpy·memset / `[G-w]` GPU-wait
- callgraph 기본 fp — frame pointer 없는 바이너리(conda python 등)는 스택이 얕게
  나올 수 있고, `--call-graph dwarf`로 개선 가능 (오버헤드·용량 증가)

gpuperf whatif                         # COZ 스타일 causal what-if (전 타깃 랭킹)
gpuperf whatif --target kernel:cutlass # 특정 타깃의 virtual speedup 곡선
gpuperf whatif --target stream:0:7     # stream 단위 (dev:streamId)
gpuperf whatif --target gpu:1          # GPU 단위
```

## coz (온라인 causal profiling — 진짜 COZ)

기록·재생이 아니라 **실행 중에 delay를 주입**하는 COZ 원형의 GPU 구현.
타깃(커널 이름 substring 또는 CUPTI stream id)이 GPU에서 `d` ns 실행될 때마다
나머지 실행 주체 전부가 `p%·d`만큼 늦어져야 한다는 불변식을 유지한다:

- **다른 stream**: 비타깃 커널 launch 직전에 `%globaltimer` 기반 spin 커널을
  같은 stream에 선삽입 (클럭 캘리브레이션 불필요). 타깃이 실행되는 stream은
  절대 지연시키지 않는다 (COZ 불변식 — 같은 stream 앞에 넣으면 타깃도 밀림).
- **CPU 스레드**: 실행 중일 때만(다음 launch 제출 직전) 미지불 debt만큼 usleep.
  sync 대기 중 쌓인 debt는 면제 — COZ 논문의 "blocked 중 delay는 이미 겪은 것"
  규칙. 이걸 안 지키면 GPU-bound 워크로드에서 가짜 버블이 생겨 과소평가된다.
- 백그라운드 스레드가 p를 순환(베이스라인 p=0 교차)하며 라운드마다 progress
  rate를 기록. 보정: `virtual_period = 측정 period − (p·target_busy)/progress`.

```bash
# 앱에 progress point 한 줄 삽입 (include/gpuperf.h)
GPUPERF_PROGRESS("iter");   # iteration 경계마다

GPUPERF_COZ="kernel:attention" gpuperf record -- ./app   # 또는 stream:<id>
gpuperf coz                                              # 곡선 출력
# 튜닝: GPUPERF_COZ_PS="0,10,0,25,..." GPUPERF_COZ_ROUND_MS=300
```

**검증** (pipeline_coz, 8-iter마다 sync하는 GPU-bound 루프, L40S 실측):

| 방법 | attention ~50% 가속 시 프로그램 speedup |
|---|---|
| ground truth (커널을 실제로 48.8% 가속한 바이너리) | **+45.7%** |
| online coz (p=50, 인접 baseline 비교) | **+43.7% ±0.7** |
| offline whatif | +0.1% |
| 음성 대조 (critical path 밖 aux 커널, p=75) | +0.2% ±0.7 ✓ |

남는 ~5pp 과소평가의 분해: ~2.5pp는 관측자 효과(활동 타임스탬핑+훅으로 baseline
period 115.5→122.7µs; debt 계산에 커널별 GPU 타임스탬프가 필요해 원리적으로 0이
안 됨 — 원조 COZ도 동일), ~2.5pp는 라운드 경계/flush 지연의 회계 오차. COZ가
답하는 질문은 "계측된 그 프로그램"에 대한 causal 효과이고, 그 세계 기준 이상값
(0.5×106.4/122.7=43.4%)과의 차이는 ~2.7pp다. 리포트는 클럭/열 드리프트 상쇄를
위해 인접 p=0 라운드와 비교한다.

offline whatif가 여기서 실패하는 이유: sync-coupled 루프는 "커널이 빨라지면
sync가 일찍 리턴하고 CPU가 일찍 다음 launch를 넣는" 피드백이 본질인데 offline
모델은 launch 시점을 고정하기 때문. **launch-ahead 워크로드는 offline whatif로
(공짜, 재기록 불필요), sync-coupled 워크로드는 online coz로** — 상호보완이다.
COZ 모드에서는 콜스택 캡처를 꺼서 측정 대상의 교란을 최소화한다.

**멀티 시나리오 검증 매트릭스** (모두 p=50, ground truth는 커널을 실제로 절반
작업량으로 만든 바이너리의 벽시계, 최종 pacer 코드 기준):

| 시나리오 | 타깃 | truth | online coz |
|---|---|---|---|
| 직렬 2-kernel 1-stream (pipeline_coz) | attention (94%) | +45.7% | **+43.7% ±0.7** |
| &nbsp; (multi-kernel: 같은 stream 혼재) | layernorm (5%) | ~+2% | +0.9% ±2.1 ✓ |
| &nbsp; (off-critical-path) | aux 커널 | 0% | +0.2% ±0.7 ✓ |
| **PyTorch** (torch_example.py, ctypes progress) | cutlass gemm (82%) | ~+38% (해석적) | **+40.4% ±2.4** |
| **multi-GPU** (multigpu_coz) | heavy@GPU0 | +42.9% | **+37.1% ±0.5** |
| | light@GPU1 | 0% | +7.6% ±1.4 |
| **multi-event** (eventpipe_coz, EventRecord/StreamWaitEvent 체인) | produce | +32.0% | +26.1% ±1.7 |
| | consume | +15.6% | +6.9% ±1.7 |
| 동일 GPU 동시 2-stream (parallel_coz) | kernel_a | +26.7% | +7.7% (역전⚠) |
| | kernel_b | +3.7% | +14.5% (역전⚠) |

delay 주입 메커니즘에서 잡은 함정들 (src/gpuperf_coz.cpp 주석에도 기록):
1. debt는 flush 주기 덩어리로 도착하고 launch는 버스트 → 그대로 지불하면
   multi-ms spin이 sync 경계 사이에 뭉쳐 타깃과 겹치지 못함 → EMA 토큰 버킷 페이싱
2. stream이 idle일 때 흘린 spin은 공짜로 흡수됨 → launch 시점(일감 직전)에만 지불
3. CUPTI 콜백/스택캡처/cuptiGetStreamIdEx 비용이 baseline을 부풀림 → COZ 모드
   최소 훅 + sid 캐시
4. **강제 flush는 실행 중인 커널의 레코드를 타임스탬프 0으로 뱉는다** — 큐가 깊은
   워크로드(PyTorch ~100ms)에서 target busy의 97%가 증발했다. 주기 flush는
   비강제(0)로, 강제 flush는 GPU 큐가 빈 sync-exit 시점에만 + end≤start 가드

**미해결(⚠)**: parallel_coz 역전 — 지불 executor의 idle에 흡수된 spin은 아무도
밀어내지 않았는데 보정 공식은 이론 debt(p·tbusy) 전액을 빼서 과대보정된다.
COZ의 blocked-면제와 대칭인 "흡수된 GPU delay 제외" 회계가 필요: gpuperf_delay
activity 레코드로 spin별 실효 변위(뒤에 실제 커널이 붙었는지)를 재서 delay_pp를
실측치로 바꾸는 것이 다음 작업. SM 경합 완화 2차 효과(진짜 가속 시 겹친 커널
자체가 빨라지는 것)는 delay 주입으로 원리적으로 재현 불가(원조 COZ의 캐시 경합
한계와 동일). NCCL처럼 GPU 안에서 대기하는 커널을 busy로 세는 문제도 남아 있음.

## whatif (COZ 스타일 causal 분석 — 오프라인 재생)

기록된 타임라인을 의존성 모델로 재생(replay)해서 "타깃을 p% 빠르게 하면
프로그램 전체가 몇 % 빨라지나"를 계산한다 (COZ의 virtual speedup을 오프라인으로).

- 모델: stream별 FIFO 체인 + launch 타임스탬프(CUPTI 클럭)를 CPU측 하한으로 사용.
  `new_start = max(prev_new_end, launch_ts) + (원래의 미설명 지연)`.
  scale=1 재생은 측정 타임라인을 정확히 재현한다 (자기일관성 체크가 헤더에 표시됨).
- queue-bound 커널은 체인 단축을 따라 당겨지고, launch-bound 커널은 CPU launch
  시점에 고정된다 → flat 프로파일과 다른 결론이 나올 수 있다. 실측 예:
  - vecadd 데모: `vec_add`가 GPU 시간 59.9%지만 launch-bound라 causal은 **+0.09%**
  - torch gemm: cutlass가 90.4%, queue-bound라 20% 가속 → **+13.78%** (선형 곡선)
  - 2-GPU: 한가한 GPU1은 20% 가속해도 **+0.00%** (critical path 아님), GPU0은 +9.89%
- 한계: cross-stream/cross-GPU 이벤트 의존(NCCL 등)과 자원 경합 2차 효과는 미모델링.
  CPU launch 시점은 고정으로 취급 (CPU 반응 재모델링은 온라인 지연 주입 방식 필요).

`report` 출력 예시 (test/vecadd):

```
# GPU 0: busy 15.03 ms / window 19.10 ms (78.7% util)
# Overhead    Time(ms)  Launches  GPU Symbol
    57.18%       8.595       600  [GPU] vec_add(float const*, ...)
    21.20%       3.187         2  [GPU] Memcpy HtoD
...
100.00%  main
   39.75%  backward_pass(...)
     39.75%  cudaLaunchKernel
       39.75%  cuLaunchKernel
         39.75%  [GPU] vec_add(...)
```

## 파일 구조

```
src/gpuperf_preload.cpp   CUPTI 트레이서 (LD_PRELOAD)
bin/gpuperf               CLI (record/report/script/folded/flamegraph)
test/vecadd.cu            데모 워크로드
```

## 제약 / 주의

- CPU 콜체인은 launch 시점의 native stack이며, CPython 프로그램에서는 Python
  함수명·파일·라인을 함께 병합한다. `GPUPERF_PYTHON=0`이면
  `_PyEval_EvalFrameDefault` 등 native 인터프리터 프레임만 표시된다.
- stripped 라이브러리(cuBLAS 내부 등)는 가장 가까운 export 심볼로 표시될 수 있다
  (perf와 동일한 한계).
- nsys/ncu 등 다른 CUPTI 클라이언트와 동시 사용 불가 (`cuptiSubscribe` 충돌).
- GPU idle 구간은 `--idle`로 `[GPU N idle]` 의사 샘플로 표시. idle의 *원인*(CPU 측
  블로킹) 귀속은 CPU perf 병합이 필요한 추후 과제 (blocked_samples의 GPU 버전).
