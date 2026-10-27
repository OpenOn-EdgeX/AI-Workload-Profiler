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
  - **launch 지점 캐시**: 캡처 비용의 대부분(콜백당 ~4.5 µs)은 네이티브 unwind 다. Python
    스레드의 launch 는 (Python 콜체인의 code 객체+줄, API, 커널 핸들) 을 키로 이미 본 지점이면
    스택을 재사용하고 처음 보는 지점만 전수 캡처한다. runtime launch 안에서 같은 correlation
    ID 로 다시 오는 driver 콜백은 직전 스택을 그대로 쓴다. 그래서 1-in-N 콜체인 샘플링이 거의
    걸리지 않고 `[unknown launch site]` 가 사라진다 (resnet18 GPU+NPU: 21% → 0%, Qwen2.5-0.5B
    HF generate 289,485 레코드 → 0). launch 만 하는 루프에서 launch 당 +2.2 µs (전수 캡처
    +10.7 µs). Python 이 아닌 호출자는 키가 없어 예전처럼 샘플링한다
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
make                                   # lib/libgpuperf.so + 데모 6종 빌드

gpuperf record -- ./my_app args...     # 실행 & 수집 → outputs/gperf.data/
gpuperf record -o outputs/torch.data -- python train.py
gpuperf record --with-perf -- python train.py  # + perf CPU 샘플링 동시 수집(병합 view)
GPUPERF_PC=12 gpuperf record -- ./my_app       # + 커널 내부 warp PC 샘플링

gpuperf report [-c 1000000] [--min-pct 0.5] [--idle]   # flat + 콜체인 트리
gpuperf tui                            # perf report 스타일 대화형 터미널 브라우저
gpuperf script [--limit N]             # perf script 스타일 샘플 덤프
gpuperf folded -o out.folded [--idle]  # flamegraph.pl / speedscope 입력 (값 = ns)
gpuperf flamegraph -o flame.svg        # 자체 SVG 플레임그래프
gpuperf view [-p 8123] [-o view.html]  # 인터랙티브 HTML 뷰어 (localhost 서빙)
```

모든 분석 명령에 `--by-request` 를 줄 수 있다. 플레임그래프는 스택이 같으면 합치므로
같은 코드 경로를 N 번 반복하면 컬럼 하나에 폭만 N 배로 접힌다. `--by-request` 는 요청
번호를 스택 맨 아래 프레임으로 끼워 넣어 반복을 나란히 세운다.

```bash
gpuperf flamegraph --by-request -o flame.svg
```

`tui`는 `perf report`의 ncurses 브라우저와 같은 조작감이다. 보기 방식이 두 가지:

- **kernel-first** (기본): GPU 커널이 위, 펼치면 그 커널을 부른 **호출자를 거슬러 올라간다**
- **top-down** (`g` 키 또는 `--topdown`): `_start`부터 호출 순서대로 내려가 커널에 닿는다
  — `report`가 찍는 트리를 그대로 돌아다니는 것

키: `enter`/`→` 펼치기, `←` 접기, `*` 커서 아래 핫패스 끝까지 펼치기, `g` 보기 전환,
`s` 정렬 순환(overhead → name → launches), `f` 접기 토글, `/` 검색, `q` 종료.
`--request <id>`로 요청 하나만 볼 수도 있다.

top-down은 루트가 전부 `_start` 같은 네이티브 프레임이라, 시작할 때 **핫패스를 자동으로
펼쳐서** GPU 프레임이 바로 보이게 한다. 또 분기 없이 시간이 그대로 통과하는 프레임 구간은
한 줄로 접는다 (`…13›` = 13개 접힘, `f`로 해제) — 50단 깊이 Python 스택이 심볼 열을
화면 밖으로 밀어내는 걸 막기 위한 것이다.

Class 열이 프레임의 종류를 구분한다 (색도 같이 다르다):
`[.]` CPU 네이티브 · `[py]` Python · `[G-k]` GPU 커널 · `[G-io]` memcpy/memset ·
`[idle]` GPU 유휴. 그래서 한 콜체인 안에서 CPU 코드가 어디서 끝나고 GPU로 넘어가는지
바로 보인다.

`~/.local/bin/gpuperf` 심링크를 걸어두면 아무 디렉토리에서나 `perf`처럼 쓸 수 있고,
`-i` 에 트레이스 이름만 주면 (`-i qwen3-1.7b`) `outputs/serving/` 아래에서 찾는다.

## 요청별 프로파일링 (상시 서빙 프로세스)

서버는 종료하지 않으므로 `GPUPERF_FLUSH_SEC=<초>`로 주기 덤프를 켠다 (비강제
flush라 실행 중 커널의 타임스탬프-0 함정 없음, SIGUSR2로 즉시 덤프).
요청 경계는 `gpuperf_mark("req:<id>:B[:label]")` / `("req:<id>:E")` 마커 쌍으로
기록하고 — HTTP 서버는 `python/gpuperf_asgi.py`의 ASGI 미들웨어가 자동 삽입 —
`gpuperf requests`가 GPU 레코드를 시간축으로 조인해 요청별 GPU 시간을 낸다.

```bash
# vLLM (PYTHONPATH에 python/ 추가)
LD_PRELOAD=lib/libgpuperf.so GPUPERF_OUT=out GPUPERF_FLUSH_SEC=5 GPUPERF_TAG=mymodel \
  vllm serve MODEL --middleware gpuperf_asgi.GpuperfASGI ...
# FastAPI: app.add_middleware(GpuperfASGI)

gpuperf requests -i out --kernels 3      # 요청별 GPU 시간 + 상위 커널
gpuperf report   -i out --request <id>   # 한 요청 구간만 콜체인/플레임그래프
```

- 마커는 CUPTI 클럭이라 **프로세스 간에도 조인됨** — vLLM의 APIServer(마커) ↔
  EngineCore(GPU 레코드) 분리가 자동으로 이어진다. 단 같은 GPU를 공유하는
  서버 여러 개는 서버마다 `GPUPERF_OUT`을 분리할 것 (시간축 조인이 섞인다).
- 두 지표: `gpu-window`(요청 구간과 겹친 GPU 시간 — 배칭 시 중복 계상),
  `gpu-share`(동시 열린 요청 수로 균등 분할 — 총합이 전체 GPU 시간과 일치).
  continuous batching에서 커널 하나가 여러 요청을 처리하는 건 원리적 한계로,
  share는 균등 분할이지 토큰별 비용 모델이 아니다.
- CUDA Graph 모드에선 커널별 correlation이 뭉개지므로 vLLM은 `--enforce-eager`로.
- 트레이스는 메모리에 누적된다 — 상시 켜두는 용도가 아니라 세션 단위로.
- k8s 서빙에 적용하는 법은 아래 "MIG + k8s 서빙" 절 참고 (프로파일링 기본 켜짐).

## MIG + k8s 서빙 (`setup.sh`)

PRO 6000 한 장을 MIG `1g.24gb` x4로 나누고 k3s에 모델 12종(LLM 7 + CV 5 + SDXL)을
띄운다. 모든 파드에 이 저장소가 마운트되어 **요청별 프로파일링이 기본으로 켜진 채**
동작한다 — HTTP 요청 하나하나가 자동으로 마킹되고 GPU 커널이 그 요청에 귀속된다.

```bash
./setup.sh download                  # 모델 가중치 미리 받기 (일반 유저, 최초 1회)
HF_TOKEN=hf_xxx sudo -E ./setup.sh all   # MIG 분할 → k3s/device plugin → 배포
./setup.sh status                    # MIG/노드/파드 상태
./setup.sh off                       # 모델 배포만 내리기 (MIG/k3s 유지)
sudo ./setup.sh unmig                # GPU를 일반(비-MIG) 모드로 원복

curl localhost:30806/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen3-1.7b","messages":[{"role":"user","content":"hi"}]}'
bin/gpuperf requests -i outputs/serving/qwen3-1.7b --kernels 3   # 요청별 GPU 시간
bin/gpuperf report   -i outputs/serving/qwen3-1.7b --request <id>

./setup.sh profile mig-llm-c off     # 특정 파드만 프로파일링 끄기 (on으로 복구)
```

- 매니페스트 `k8s/models.yaml`, 트레이스 `outputs/serving/<모델이름>/`
  (파드가 시작할 때 자기 디렉토리를 비운다).
- 슬라이스 하나에 파드 하나(k8s의 배타 할당)이므로, 한 파드 안에서 vLLM 프로세스를
  여러 개 띄워 슬라이스를 공유한다. 이때 vLLM 함정 둘: 엔진을 **순차 기동**해야 하고
  (동시 기동은 메모리 프로파일링이 충돌), `--gpu-memory-utilization`은 누적이 아니라
  **각자의 몫**으로 줘야 한다 (vLLM은 기동 시 여유 ≥ 전체×util 을 요구).
- 디스크가 90%+ 인 노드에서는 kubelet 기본값이 DiskPressure taint(파드 스케줄 거부)와
  이미지 GC(vLLM 이미지 삭제)를 유발한다 → `setup.sh k8s`가 완화값을 설정한다.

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

오버헤드 비교 실험 (baseline / gpuperf / --with-perf / nsys 풀트레이스):

```bash
python test/bench_overhead.py --iters 2000 --reps 3   # torch 있는 python으로 실행
```

L40S 실측 (2000 iters, ~26만 launch): gpuperf +1.5% (노이즈 수준), --with-perf
end-to-end +27% (실행 중 ~+10%, 나머지는 종료 후 perf script 변환), nsys +45%
(리포트 생성 포함). 짧은 워크로드에선 고정 후처리 비용이 지배하므로 iters를 충분히
키워서 측정할 것.

gpuperf whatif                         # COZ 스타일 causal what-if (전 타깃 랭킹)
gpuperf whatif --target kernel:cutlass # 특정 타깃의 virtual speedup 곡선
gpuperf whatif --target stream:0:7     # stream 단위 (dev:streamId)
gpuperf whatif --target gpu:1          # GPU 단위
```

## CPU+GPU+NPU 통합 (`record --npu`)

FuriosaAI RNGD NPU(furiosa-torch SDK 2026.3.0)의 디바이스 작업을 GPU 레코드와 같은
형식으로 넣는다. 한 프로세스가 GPU 와 NPU 를 같이 쓰면 한 트레이스·한 뷰에 둘 다
나오고, `--with-perf` 를 붙이면 CPU 샘플까지 합쳐진다.

**furiosa-torch 2026.4.0** (resnet18, npu0, 1000 회 × 2): SDK 의 `ProfileScope` 가 없어지고
상세 수준을 `FURIOSA_TORCH_PROFILE`(trace / info / error)로 받는다 — sitecustomize 는 두 버전을
다 지원한다. 달라진 것:
- task 단위(`info`, 기본)가 이제 쓸 만하다: `npu0pe0-3::Task` 1000 개 모두 길이가 있고 중앙값
  1611.8 µs 로 PE 카운터(1613.6 µs)와 0.1% 차이. 단 오버헤드 +13.7% (카운터 0.0%)
- **op·DMA 단위(TuExec, DMA)는 `trace` 로도 나오지 않는다** — 장치 이벤트는 Task / launch /
  profile_d2h / d2h 뿐(+11.1%). 그래서 2026.4 에선 `--npu-detail` 의 op 구성과 `--npu-trace` 의
  op 타임라인이 비고, task 단위(카운터 + 호출 위치)만 남는다
- 컴파일 경로가 `DfgModule…lower().compile_to_runnable()` 에서 `CompileModule.from_exported(ep)` 로
  바뀌었다 (`test/npu_mix.py` 는 둘 다 지원)

아래 측정·설명은 2026.3.0 기준이다.

```bash
gpuperf record --npu --with-perf -o outputs/npu_mix -- python test/npu_mix.py --gpu
gpuperf report -i outputs/npu_mix
```

```
# gpuperf report — 25974 GPU + 80801 NPU records, 532 unique launch stacks, 1 process(es)
# GPU 0: busy 118.42 ms / window 970.30 ms (12.2% util)
# NPU 0: busy 321.67 ms / window 962.74 ms (33.4% util)
# NPU op split: 5 tasks traced by the SDK profiler, 195 more projected from them (...)

    10.03%      61.675       200  [NPU] DMA (651)
     8.98%      55.217     49200  [NPU] Renegade::TuExec
     6.87%      42.245      7035  [GPU] void cudnn::engines_precompiled::nchwToNhwcKernel<...>

main (npu_mix.py:64) → _call_impl → Runnable.forward → [NPU] Renegade::TuExec
main (npu_mix.py:63) → ... → cudaLaunchKernel → [GPU] sm80_xmma_fprop_implicit_gemm_...
```

GPU 처럼 레이어까지 내려가지는 않는다. GPU 는 PyTorch 가 레이어마다 커널을 launch 하니
콜체인이 `forward → layer1 → conv → cudnn → 커널` 로 이어지지만, NPU 는 그래프 전체가 컴파일된
프로그램 하나로 한 번에 제출된다 (호스트 쪽은 `Runnable.forward` 한 번). 디바이스 op 이름도
SDK 가 주는 종류(TuExec / DMA (n) / ParallelCopy / ParallelMemSet / StoTrf)뿐이고, op↔그래프
노드 매핑은 trace 에도 EDF(컴파일 결과물)에도 없다 (2026.3.0).

### 디바이스 쪽: PE 하드웨어 카운터 샘플링 (기본)

RNGD 의 PE 마다 sysfs `rngd_mgmt/rngd!npu<c>pe<p>/metrics` 에 카운터 두 개가 있다 —
`CycleCount`(디바이스 클록, 2 GHz) 와 `TaskCycleCount`(task 를 실행한 사이클). furiosa-smi 의
`device_performance_counter()` 가 읽는 것도 이것이다 (라이브러리 경유 1회 1.07 ms 는 대부분
`/dev/rngd` 탐색 비용이고, 파일 직접 pread 는 0.9 µs).

이 카운터는 타이머가 아니라 **task 가 끝날 때 갱신**된다 (forward 사이에 5 ms 를 쉬게 하면
갱신 간격도 1.64 → 7.4 ms 로 늘고 Δtask 는 1.60 ms 그대로). 그래서 변화를 지켜보는 것만으로
task 마다 [시작, 끝] 이 나온다: 끝 = 갱신 시점의 `CycleCount`, 시작 = 끝 − Δ`TaskCycleCount`.

- tracer 의 폴러 스레드가 이 프로세스가 연 PE 그룹(`/proc/self/fd` 의 `/dev/rngd/npu0pe0-3`)의
  `metrics` 를 `--npu-period`(기본 20 µs, 실제 ~27 µs) 마다 읽어 변화만 `<pid>.npu_counters.jsonl` 에
  남긴다. 스레드의 timer slack 을 1 µs 로 줄이고(기본 50 µs 면 20 µs sleep 이 ~70 µs), 20 ms 동안
  변화가 없으면 1 ms 폴링으로 물러난다. fusion 된 그룹은 PE 들이 같은 값을 내므로 첫 PE 만 읽는다
- 두 카운터는 원자적으로 갱신되지 않아 한쪽만 바뀐 읽기는 한 번 다시 읽는다
- 디바이스 시각 = `CycleCount` 를 변화를 사이에 둔 두 폴링 시각의 중점에 최소제곱으로 맞춘 값
- 한 폴링 주기 안에 끝난 task 두 개는 하나로 합쳐진다. 카운터만으로는 op 단위(TuExec/DMA) 구분이 없다 — 아래 op 샘플링

SDK 트레이스와 같은 실행에서 대조 (`--npu-trace` 는 카운터도 같이 남긴다, resnet18 101 task):
task 101/101 매칭, 시작 차 중앙값 12 µs·끝 8.5 µs, task 길이 1612 vs 1609 µs (0.2%).

**op 단위 (`--npu-detail N`, 기본 5)**: task 안의 op(TuExec, DMA …)는 SDK 프로파일러만 본다
(켜져 있는 동안 +18%). 그래서 프로그램(Runnable)마다 warm-up 다음 N 번의 제출만 SDK
프로파일러(`ProfileScope.Full`)로 받아 `<pid>.npu_sample.<k>.json` 에 남기고, npu-import 가
- 샘플된 task 는 실제 op 들로 바꾸고
- 같은 프로그램(같은 PE 그룹·같은 launch 지점)의 나머지 task 는 마지막 샘플 task 의 op 구성을
  그 task 의 카운터 실측 길이에 맞춰 늘이거나 줄여(offset·길이 × 길이 비) 펼친다
- report 헤더에 `# NPU op split: … traced …, … projected …` 로 투영임을 밝힌다

창을 닫을 때(프로파일러 종료) 한 번 ~32 ms, 프로그램당 1회라 실행이 길수록 0 에 수렴한다.
투영은 "프로그램이 같으면 op 구성 비율도 같다"는 가정이다 — 입력에 따라 op 구성이 바뀌는
프로그램이면 `--npu-trace` 로 전수를 받는다. `--npu-detail 0` 은 task 단위 레코드만.

전수 op 타임라인은 `--npu-trace`: SDK 프로파일러를 furiosa-torch 가 torch 백엔드를 등록한 직후
시작해 `<pid>.npu_trace.json` 으로 받는다 (더 일찍 시작하면 런타임의 전역 tracing 구독자와
충돌해 패닉). 태그 `[N-k]` TuExec / `[N-io]` DMA·ParallelCopy·StoTrf·MemSet. 트레이스가
있으면 npu-import 는 카운터·샘플 대신 트레이스를 쓴다.

### 호스트 쪽: launch 지점

RNGD 런타임은 io_uring SQPOLL 로 제출하고(제출마다의 syscall 없음) Rust 진입점은 export
되지 않아, 훅할 수 있는 곳은 Python 경계뿐이다. `python/npu_site/sitecustomize.py` 가
`PYTHONPATH` 맨 앞에 들어가 둘 중 하나를 건다 (`GPUPERF_NPU_HOOK`):

- `wrap` (기본): furiosa-torch 의 제출 경로 `Runnable.forward`·`TpModule.forward` 를 감싸
  tracer 의 `gpuperf_npu_begin/end` 를 부른다. 제출당 수 µs, 그 밖에는 0
- `profile`: C 프로파일 훅(`PyEval_SetProfile`)으로 furiosa 내장 메서드 호출을 전부 잡는다.
  프레임워크를 몰라도 되지만 CPython 이 프로세스의 모든 호출을 느린 경로로 돌린다
  (GPU+NPU resnet18 루프 +5%). furiosa-torch 가 아닌 경로용

task 와 제출은 시간으로 짝짓는다 — 디바이스 쪽에 호스트 연결 정보가 없다:
카운터는 호출 수가 task 수에 가장 가까운 메서드의 바깥쪽 호출들과 FIFO
(호스트가 앞서 달려 resnet18 은 첫 task 가 끝나기 전에 execute 가 ~15 개 쌓이므로 "직전 호출"
규칙은 한 칸씩 밀린다), 트레이스는 런타임의 `Stream::launch` 구간과 FIFO.

### LLM (furiosa-llm)

```bash
gpuperf record --npu --with-perf -o outputs/llm_mix -- \
    python test/llm_mix.py --artifact <furiosa-llm 아티팩트> --gpu   # 같은 Qwen2.5-0.5B 를 GPU·NPU 에서
```

```
# gpuperf report — 289485 GPU + 28215 NPU records, 454 unique launch stacks, 3 process(es)
# GPU 0: busy 1474.93 ms / window 7198.39 ms (20.5% util)
# NPU 0: busy 1609.34 ms / window 6467.60 ms (24.9% util)

    41.18%  1905.423  13906  [NPU] Tokenwise(TokenwiseBucket { input_size: 128 }) #0
    22.35%  1034.287  13147  [NPU] Attention(AttentionBucket { batch_size: 128, attention_size: 1024, kv_cache_size: 1023 }) #0
    16.30%   754.332  42168  [GPU] internal::gemvx::kernel<int, int, __nv_bfloat16, ...>
     3.14%   145.427    424  [NPU] Tokenwise(TokenwiseBucket { input_size: 1024 }) #0

main (llm_mix.py:83) → LLM.generate → [NPU] Tokenwise(TokenwiseBucket { input_size: 128 }) #0
… → forward (modeling_qwen2.py:46) → forward (linear.py:134) → cuLaunchKernel → [GPU] gemvx::kernel<…>
```

- furiosa-llm 은 네이티브 엔진이 `LLM.generate` 한 번 안에서 prefill·decode 전체를 레이어마다
  프로그램 단위(`Tokenwise`/`Attention` 버킷)로 돌린다. 호스트 쪽 launch 지점은 `LLM.generate`
  (wrap 이 감싼다)이고, 호출 하나가 task 를 수천 개 돌리므로 task 는 FIFO 대신 시작 시각을
  포함하는 호출에 붙는다 (제출 메서드 호출 수가 task 수의 절반 미만이면 이 방식)
- **프로그램 이름**: furiosa-llm 의 EDF 프로파일러가 실행한 프로그램마다 이름과 cycle 을 CSV 로
  남긴다 (`TUC_PROFILE_LEVEL=info`, `EDF_PROFILER_OUTPUT_PATH`; 64토큰 생성 502/520 vs 514/492 ms
  로 비용은 노이즈 안). sitecustomize 가 `<pid>.npu_edf.csv` 로 켜고(`GPUPERF_NPU_EDF=0` 이면 끔,
  프로그램이 직접 설정했으면 건드리지 않음), npu-import 가 CSV 행을 카운터 task 에 순서대로 맞춰
  이름을 붙인다. CSV 엔 시각이 없고 카운터의 Δtask 는 EDF cycle + task 당 3k–25k cycle 이라,
  한 폴링 안에 끝나 합쳐진 변화는 cycle 합으로 다시 쪼개고 어긋나면 재동기한다.
  CSV 에 행이 없는 PE 그룹(텐서 병렬의 pe4-7)은 같은 칩 리더의 행을 빌리되 90% 이상 맞을 때만
- 오버헤드 (`llm_mix.py --gpu --rounds 2`, 32토큰 × 8회): NPU 255.3 vs 259.5 ms (0%),
  GPU 512.5 vs 309.1 ms (+66%) — HF generate 는 생성 1회에 launch ~3.2만 번이고 Python 스택이
  깊어(~60 프레임) launch 마다 콜체인 키(프레임당 code 객체+줄)를 계산하는 비용이 쌓인다

### 공통

- **`gpuperf npu-import`** (record --npu 가 끝나면 자동 실행) 가 둘을 의사 프로세스
  `npu<pid>.*`(records/names/stacks/corr2stack/meta)로 변환 → 모든 명령이 그대로 읽는다.
  디바이스 id = 1000 + chip (`NPU0`), 라벨 `[NPU]`
- **클록**: CLOCK_REALTIME(ns) — meta.json 의 `clk_rt`(CUPTI, realtime) 페어로 CUPTI 타임라인에
  맞춘다. GPU 없는 프로세스도 CUPTI 시계는 돈다
- C++ 분석기와 `bin/gpuperf.py` 의 npu-import·report·folded·view 출력은 바이트 동일

오버헤드 (npu0, resnet18 bf16 fusion 4, 1000회, 반복 2–3회 평균):

| 구성 | 1회 | 증가 |
|---|---|---|
| NPU 만, 없음 | 1.640 ms | — |
| 〃 `--npu --npu-detail 0` (카운터 + wrap) | 1.640 ms | 0% (`--npu-period 20` 도 0%) |
| 〃 `--npu` (+ op 샘플 5 task) | 1.672 ms | +2% = 고정 ~32 ms / 1000회 |
| 〃 `--npu-trace` (SDK 프로파일러) | 1.945 ms | +18.6% |
| GPU+NPU 번갈아 (`npu_mix.py --gpu`, PRO 6000 MIG 1g.24gb), 없음 | 1.640 ms | — |
| 〃 GPU 트레이서만 (`record`) | 1.861 ms | +13.5% |
| 〃 `--npu --npu-detail 0` (카운터 + wrap), launch 지점 캐시 전 | 1.876 ms | +14.4% (NPU 몫 +0.9%) |
| 〃 `--npu` (+ op 샘플), launch 지점 캐시 후 | 1.679 ms | +2.4% |
| 〃 `--npu` + `GPUPERF_NPU_HOOK=profile` | 1.92–1.99 ms | +17–21% |
| 〃 `--npu-trace` | 2.15 ms | +31% |

캐시 전 GPU+NPU 의 +13.5% 는 GPU 쪽 콜체인 캡처(launch 마다 `backtrace()`)였다 — 위 launch 지점
캐시로 +2.4% (op 샘플 포함).

GPU 를 같이 쓸 때 (rngd conda env, torch 2.10+cu128):

```bash
# 휠의 cuDNN 에 libcudnn_engines_tensor_ir 가 없어 conv 가 SUBLIBRARY_VERSION_MISMATCH → 시스템 9.25.1 로 통일
S=/usr/lib/x86_64-linux-gnu
export LD_PRELOAD="$S/libcudnn.so.9:$S/libcudnn_graph.so.9:$S/libcudnn_ops.so.9:$S/libcudnn_cnn.so.9:$S/libcudnn_adv.so.9:$S/libcudnn_heuristic.so.9:$S/libcudnn_engines_precompiled.so.9:$S/libcudnn_engines_runtime_compiled.so.9:$S/libcudnn_engines_tensor_ir.so.9"
# GPU 가 MIG 모드면 MIG 인스턴스를 직접 지정 (nvidia-smi -L)
export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=MIG-<uuid>
```

NPU 만 쓸 때는 `CUDA_VISIBLE_DEVICES=` 로 GPU 를 숨긴다 (furiosa-torch 가 CUDA lazy init 에서 assert).

## 공통 시점 샘플링 (`gpuperf grid`)

`--with-perf`의 두 소스는 같은 *비율*로 샘플링할 뿐 같은 *시점*이 아니다.
perf의 `task-clock -c N`은 **스레드별 CPU 시간** N ns마다 발화하므로 스레드마다
누산기가 따로 돌고(실측: 66개 스레드 중 가장 바쁜 둘이 공유하는 시점 0개),
GPU 쪽은 각 레코드를 `dur/period`로 면적 가중할 뿐 읽는 순간이 없다.
합계를 낼 땐 문제없지만 두 축을 한 순간에 짝지으려면 틀린 기반이다.

`grid`는 시점을 먼저 고정하고 양쪽을 그 시점에서 읽는다.

```bash
gpuperf grid -i DATA -c 250000 --check-nesting
```

- 시점은 실행 시작이 아니라 **CUPTI 타임라인의 절대 원점** `k*period`
  → 주기를 2배로 해도 기존 시점의 진부분집합 (250µs~4ms 전 구간 검증됨)
- 각 t_k에서 GPU는 그 순간 상주 중인 레코드, CPU는 해당 스레드의 최신 perf 샘플
  (유지 창은 격자 주기가 아니라 **perf 자신의 주기**에 묶여 있다 — 격자에 묶으면
  250µs 격자가 CPU를 떠난 적 없는 스레드를 75% off-CPU로 보고한다)
- 주기를 16배 바꿔도 읽는 값이 안 흔들림: GPU busy 4.0~4.1%, on-cpu 99.7%
- `--all-threads`는 BLAS 스핀 풀이 압도하므로(전체 샘플의 93.8%) 기본은 메인 스레드만

격자라서 나오는 값: `gpu_forward` 창 안에서도 GPU 상주는 74%뿐(나머지는 런치 갭),
"CPU와 GPU가 동시에 바쁜 비율"이 "GPU가 바쁜 비율"과 소수점까지 같음(= GPU가 도는
동안 CPU가 논 시점이 없음).

NPU 레코드가 있으면 GPU 와 NPU 를 따로 읽는다 (`NPU busy` 열이 생긴다). 예전엔 둘을 한 열로
합쳐 llm_mix 가 `GPU busy 17.5%` 로 나왔는데, 같은 시점에서 GPU 8.5% · NPU 9.0% 다.
NPU 가 없는 트레이스의 출력은 그대로다.

## trace / sample 모드 (`record --mode`)

CPU·GPU·NPU 를 한 주기 `-c`(ns, 기본 1 ms)로 같이 켜는 스위치. 두 모드 모두 장치 쪽
기록은 빠짐없이 남긴다 — GPU 커널은 CUPTI activity, NPU task 는 PE 카운터로, 하드웨어가
타임스탬프를 거의 공짜로 주기 때문이다. 모드가 정하는 건 비싼 **호스트 쪽 작업을 얼마나
자주 하느냐**다.

| | `--mode trace` | `--mode sample` |
|---|---|---|
| CPU | perf `task-clock -c P` | 같음 |
| GPU 커널 | 전부 | 전부 |
| GPU 콜체인 | launch 마다 전부 unwind (캐시·governor 끔) | launch 콜백을 주기 P 마다 한 번만 켠다 (`GPUPERF_CB_TICK_US`); 사이 커널은 같은 커널의 가장 가까운 샘플 스택 |
| NPU | SDK 프로파일러 Full: op 전부 | PE 카운터 → task 전부, op 구성은 프로그램당 `--npu-detail` 개만 SDK 로 받아 투영 |

```bash
gpuperf record --mode sample --npu -o outputs/mix -- python test/npu_mix.py --gpu
gpuperf record --mode trace  --npu -o outputs/mix_trace -- python test/npu_mix.py --gpu
```

CPU 는 두 모드 모두 perf 샘플링이다 — 실행하는 함수를 전부 싸게 trace 할 방법이 없다.
`record.json` 에 모드와 주기가 남는다. furiosa-llm 은 네이티브 엔진이라 SDK 프로파일러에
빈 트레이스만 남기므로, trace 모드에서도 npu-import 가 PE 카운터(+EDF 이름)로 돌아간다.

오버헤드 (PRO 6000, npu0, 프로파일러 없음 대비, 3~5 회 중앙값):

| 워크로드 | sample | trace |
|---|---|---|
| resnet18 NPU 만 (1000 회, CPU perf 포함) | +2.0% | +17.1% |
| resnet18 GPU+NPU 번갈아 (`npu_mix --gpu`) | +2.2% | +84.3% |
| Qwen2.5-0.5B HF generate, GPU (`llm_mix --gpu`) | +18.4% (아래 표) | +271.7% |
| 〃 furiosa-llm, NPU | ±3% (노이즈) | ±3% |

resnet18 과 furiosa-llm 행은 아래 "GPU launch 고정비 줄이기" 전에 잰 값이다.

sample 의 NPU 결과는 trace 와 같다: resnet18 의 op 별 비중 96 개 항목이 최대 0.32%p, 합 0.91%p
차이 (sample 은 op 구성을 5 task 에서 투영, trace 는 SDK 가 op 전부를 기록).

### GPU launch 고정비 줄이기

launch 가 많은 워크로드(HF generate: generate 1 회에 launch ~3.2 만 번)에선 콜백 비용이
launch 수에 비례한다. 네 단계로 줄였다:

1. **구독 범위.** 콜백이 처리하는 API(이름에 Launch/Memcpy/Memset)만 구독한다. 예전엔
   runtime·driver 도메인 전체를 구독해 PyTorch 가 launch 주변에서 부르는 `cudaGetDevice`·스트림
   조회까지 콜백을 탔다 (`GPUPERF_CB_ALL=1` 이면 예전 방식).
2. **launch 당 콜백 하나.** runtime launch(`cudaLaunchKernel`)는 같은 상관 ID 로 driver
   launch(`cuLaunchKernel`)를 부르므로 driver 쪽만 구독한다. 분석기가 쓰던 것도 늦게 오는
   driver 항목이었다. 스택은 안쪽의 tracer·CUPTI·libcuda·libcudart 프레임을 주소 범위로 떼고
   64 프레임을 채운다 — 그렇지 않으면 driver 지점의 더 깊은 안쪽 프레임이 루트 프레임을 밀어낸다.
   trace 결과가 runtime+driver 구독과 99.98% 같다 (`<module>`~커널 기준; cuBLASLt 가 cudart 를
   정적으로 넣어 그 커널에만 내부 프레임이 하나 더 붙는다).
3. **락 없는 스레드별 로그.** launch 마다의 기록(상관 ID·스택·API·시각)을 스레드별 append-only
   로그에 쓰고 dump 가 모은다. API 이름 ID 와 launch 지점 캐시도 스레드별로 둔다.
4. **주기 사이엔 콜백을 끈다** (`--mode sample` = `GPUPERF_CB_TICK_US=P`). 틱 스레드가 P 마다
   launch 콜백을 켜고 launch 하나를 잡으면 끈다. 커널 activity 는 계속 남으므로 GPU 시간은
   그대로 정확하고, 콜백 없이 지나간 커널은 분석기가 **같은 커널의 가장 가까운 샘플 launch**
   (앞, 없으면 뒤, 같은 커널이 없으면 바로 앞 launch)의 스택에 귀속한다. meta.json 의
   `cb_tick_us` 가 있을 때만 그렇게 하므로 다른 트레이스의 결과는 그대로다.

HF generate (PRO 6000, 프로파일러 없음 285.9 ms, 2~3 회씩 두 번 잰 것의 중앙값):

| 구성 | generate 1 회 | 오버헤드 | trace 와 같은 정도 |
|---|---|---|---|
| 이전 (도메인 전체 구독, 락, 스레드당 스택 주기) | 441.7 ms | +54.5% | 22.0% |
| 1+2+3 (콜백 항상 켬, `GPUPERF_CB_TICK_US=`) | 353.9 ms | +23.8% | 23.2% |
| **1+2+3+4 (`--mode sample`)** | **338.6 ms** | **+18.4%** | **93.0%** |
| 바닥: 첫 launch 뒤로 콜백 끔 (커널 activity 만) | 338.6 ms | +18.4% | — |
| `--mode trace` | 1062.8 ms | +271.7% | 100% (기준) |

"trace 와 같은 정도" 는 같은 워크로드의 trace 결과와 GPU 시간 분포가 겹치는 비율 (스택을
`<module>` 부터 커널까지, cuBLAS 내부 프레임은 빼고 비교). 예전 sample 방식 — 스레드당 주기
안의 launch 를 직전 스택에 붙이기 — 은 오버헤드는 줄였지만 이 워크로드에선 귀속이 틀렸다:
1 ms 에 launch 가 ~100 개라 직전 스택이 다른 op 인 경우가 대부분이다 (gemv 커널에 memcpy 스택).

이제 sample 의 비용은 바닥과 같다 — 콜백 비용은 사실상 0 이고, 남은 +18% 는 CUPTI 가 커널을
전부 기록하는 비용(CONCURRENT_KERNEL activity)이다 (CUPTI 만 붙이고 activity 를 안 켜면 ~0).

### 남은 activity 비용: `--gpu-duty ON:PERIOD`

커널 activity 를 PERIOD ms 중 ON ms 만 켠다 (전환은 CUDA 스레드에서 — `GPUPERF_SAMPLE="cb:ON:PERIOD"`).
켜고 끌 때마다 비용이 있어서 **창이 길어야** 이득이다. HF generate (edge env, sample 대비):

| `--gpu-duty` | 기록된 커널 | sample 대비 | 함수+커널 일치 | 깊은 호출 경로 일치 |
|---|---|---|---|---|
| 없음 (sample) | 전부 | — (약 +17%) | 99.1% | 92.5% |
| 1:10 | 9% | −6 ms | — | 81% |
| 10:100 | 9% | −26 ms (약 +8%) | 90.8% | 13.0% |
| 20:200 | 9.5% | −26 ms (약 +8%) | 95.5% | 11.4% |

그래서 기본값이 아니라 옵션이다: GPU 시간 합계는 켠 창만큼만 남고(report 머리말이 밝힌다), 어느
함수의 어느 커널이 시간을 쓰는지는 맞지만 깊은 호출 경로는 거칠다.

시도했다 접은 것: `GPUPERF_HW_TRACE=1` — Blackwell 의 Hardware Event System 타임스탬프
(`cuptiActivityEnableHWTrace`, triton 이 가진 CUPTI 2025.1 을 `LD_LIBRARY_PATH` 로). 켜지고 커널도
전부 남지만 더 느리다: CUPTI 2025.1 자체가 +27%, HW trace 를 켜면 +30% (지금 쓰는 12.8 은 +18%).
진단용: `GPUPERF_NO_CUPTI=1` (CUPTI 안 붙임), `GPUPERF_NO_ACTIVITY=1` (붙이되 activity 없음).

trace 는 launch 마다 unwind 하므로 2 의 더 깊은 unwind(안쪽 프레임 + 32)만큼 느려졌다
(+239% → +272%).

## Python 콜체인 (`record --with-py`)

perf는 네이티브 프레임만 되감으므로 파이썬 함수는 CUDA 호출 여부와 무관하게 전부
`_PyEval_EvalFrameDefault` 로 뭉개진다. CPython 3.12+ 는 자기 프레임에 perf
트램폴린을 깔 수 있지만(`sys.activate_stack_trampoline`), torch 스택이 여전히 많이
쓰는 3.10 에는 없다. CUPTI 콜백이 잡는 파이썬 프레임은 정확하지만 **CUDA를 부르는
코드에만** 붙는다 — 토크나이즈·피처 생성·후처리는 구조상 안 보인다.

py-spy가 프로세스 밖에서 인터프리터 프레임 체인을 직접 읽어 그 구멍을 메운다.

```bash
gpuperf record --with-perf --with-py -o DATA -- python app.py
gpuperf grid -i DATA -c 1000000
```

- `--nonblocking` 고정: 매 샘플 프로세스를 정지시키는 기본 모드는 50 Hz 에서도
  +87%, non-blocking 1 kHz 는 실행 간 노이즈 안(≈0%)
- 형식은 `chrometrace`. speedscope 는 샘플마다 **공칭** 1/rate 를 찍어서 py-spy 가
  실제로 낸 레이트만큼 시계가 느려진다 — 한 실행의 전반/후반을 따로 맞추면 배율이
  3.7 과 1.4 로 갈렸다. chrometrace 는 실측 마이크로초를 준다.
- 절대 시각 앵커는 우리가 이미 가진 데이터로 푼다: 콜백 스택이 *어떤* 파이썬 함수가
  CUDA 를 쏘는지 알려주고, py-spy 가 *언제* 그 함수가 스택에 있었는지, CUPTI 가
  GPU 가 정확히 언제 바빴는지 알려준다. 세 신호의 상호상관 피크가 오프셋이다.
  `grid` 가 peak/mean 을 같이 찍으므로(정렬 성공 시 17x, 실패하면 1x 근처)
  틀어진 정렬을 조용히 믿는 일이 없다.

줄 단위로 나온다:

```
phase:ngram      py 86%  build_ngram_index (mixed_pipeline.py:78)   " ".join(words[i:i+n])
phase:features   py 87%  numpy_features    (mixed_pipeline.py:91)   feats[d, hash(w)%dim] += 1
phase:tokenize   py 27%  normalize_text    (mixed_pipeline.py:64)   "".join(c for c in w if c.isalnum())
```

## 커널 내부 샘플링 (`GPUPERF_PC`)

Activity 트레이스는 커널에서 멈춘다 — `flash_attn_kernel` 이 789 ms 걸렸다까지고,
왜 걸렸는지는 없다. `GPUPERF_PC=<n>` 은 CUPTI 의 warp PC 샘플링을 **continuous
모드**로 켠다. 커널을 직렬화하지 않으므로 Activity 가 기록한 타이밍이 왜곡되지 않는다.

```bash
GPUPERF_PC=12 gpuperf record -- ./my_app        # 2^12 = 4096 사이클마다 샘플
# → <pid>.pc_samples.jsonl  {"fn": <mangled>, "pc": <오프셋>, "n": <샘플 수>}
```

`n` 은 2^n 사이클 간격이고 5~31 이 유효하다. 작을수록 촘촘하지만 하드웨어 버퍼가
차기 쉽다. 12 정도가 무난하다.

PC 오프셋은 cubin 의 라인 테이블로 소스 줄까지 역매핑된다 (`-lineinfo` 로 빌드한
경우). 데모 워크로드에서는 QK 내적 한 줄이 커널의 59%, 그 안의 FFMA 하나가 34% 로
나온다 — Activity 로는 얻을 수 없는 층이다.

```bash
nvdisasm -g -c <cubin>       # //## File "...", line N 주석이 SASS 와 함께 나온다
```

**콜체인은 PC 가 만들지 않는다.** PC 샘플에는 시각도 correlation ID 도 없다
(continuous 모드는 correlationId 를 0 으로 고정한다). 콜체인은 launch 콜백이 이미
만들어 둔 것이고, PC 샘플은 **커널 이름으로** 거기에 붙어 체인의 끝을 커널 안쪽으로
늘린다. 그래서 한 커널을 여러 호출 지점에서 launch 하면 그 샘플들을 갈라낼 수 없다.

**비용** (PRO 6000, 교차 실행 + 인접 baseline 보정): 정상 상태 0%. 다만 켠 뒤 첫
launch 에서 약 250 ms 를 한 번 낸다 — 1 초짜리 실행에는 end-to-end +20~45% 로 보이고
긴 실행에서는 묻힌다.

**제약 두 가지.** CUDA 컨텍스트는 스레드별이라 계측 스레드에서는 보이지 않는다.
launch 콜백이 앱의 컨텍스트를 잡아 두고 넘긴다. 그리고 `cuptiPCSamplingGetData` 를
앱 스레드 밖에서 부르면 힙이 깨진다 (`malloc_consolidate: unaligned fastbin chunk`,
`cuptiActivityDisable` 을 다른 스레드에서 부를 때와 같은 계열). 그래서 배수는 종료
시 앱 스레드에서 한 번만 한다. 오래 도는 서버는 하드웨어 버퍼가 넘칠 수 있고,
CUPTI 는 넘침을 **에러가 아니라 PC 0개로** 알리므로 종료 시 유실 건수를 보고하고
`meta.json` 의 `pc_dropped` / `pc_buffer_full` 에도 남긴다. 서빙에 쓰려면 앱이
자기 스레드에서 배수 훅을 부르는 형태가 필요하다.

## GPU 주기 샘플링을 시도했다가 접은 기록 (`GPUPERF_SAMPLE`)

CUPTI Activity API 에는 샘플링 비율 knob 이 없다 — kind 단위로 전수 아니면 끔이다.
`GPUPERF_SAMPLE="<on_ms>:<period_ms>"` 는 activity kind 를 껐다 켜서 그걸 흉내낸다.

실측 결과 **시간을 벌지 못한다.** 교차 실행 + 인접 baseline 보정으로 전수 +0.4%,
duty-cycle +0.3% 로 차이가 노이즈 안이다. 줄어드는 건 트레이스 용량뿐이다.
(초기에 "+75%" 가 나왔던 건 구성을 블록으로 돌리는 동안 머신이 드리프트한 것과
`CUDA_DEVICE_ORDER` 를 안 줘서 L40S 에서 돌며 전력·열 스로틀이 걸린 것이 겹친
허상이었다.) 용량이 문제라면 duty-cycle 이 아니라 레코드 필터링이 맞는 답이다.

`cuptiActivityDisable` 을 백그라운드 스레드에서 부르면 libcuda 안에서 SIGSEGV 가
난다. `cb:` 접두를 붙이면 (`GPUPERF_SAMPLE="cb:20:200"`) toggle 을 다음 API 콜백,
즉 CUDA 스레드에서 적용한다.

## 진단 (`GPUPERF_CRASH_BT=1`)

SIGSEGV/SIGABRT 에 네이티브 백트레이스를 stderr 로 찍고 재발생시킨다. 간헐적으로만
터지는 크래시에는 디버거보다 빠르다 — 위의 두 스레드 함정 모두 이걸로 잡았다.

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

## 실행 파일 하나

분석기는 C++ 실행 파일이다. `make` 가 `bin/gpuperf` 를 빌드하며, 분석 경로에 인터프리터가
끼지 않는다. 링크 의존은 ncursesw(`tui` 전용) 하나뿐이고, `addr2line` / `perf` / `py-spy` 는
있으면 쓰고 없으면 그 기능만 빠진다.

파이썬 구현은 `bin/gpuperf.py` 로 남겨두었다. 지우지 않은 이유는 **이식 대조의 기준**이기
때문이다 — 두 구현을 같은 트레이스에 돌려 출력을 바이트 단위로 비교하는 것이 이 포팅의
검증 방법이었고, 앞으로 분석기를 고칠 때도 같은 방법을 쓸 수 있다.

```bash
for c in "report --min-pct 0.2" "folded" "grid -c 1000000" "whatif"; do
    ./bin/gpuperf.py $c -i DATA > /tmp/py.out
    ./bin/gpuperf    $c -i DATA > /tmp/cc.out
    diff -q /tmp/py.out /tmp/cc.out || echo "DIFF in $c"
done
```

포팅 중 이 대조가 잡아낸 것들 — 파이썬 딕셔너리는 삽입 순서인데 `std::map` 은 정렬 순서라
`--with-perf` 로 프로세스가 여럿일 때 격자가 다른 스레드의 스택을 집었고, HTML 템플릿을
파이썬 *소스 텍스트*에서 잘라내면 `\u25be` 같은 이스케이프가 풀리지 않은 채 들어갔다.
둘 다 육안으로는 그럴듯한 출력이 나오는 종류의 오류다.

## 파일 구조

```
src/gpuperf_preload.cpp   CUPTI 트레이서 (LD_PRELOAD): Activity + 콜백 + PC 샘플링
src/gpuperf_coz.cpp       온라인 causal profiling (지연 주입)
src/gpuperf_analyze.cpp   분석기 본체 — 아래 .inc 들을 include 하는 단일 번역 단위
src/json.hpp              JSON 리더 (정수를 int64 로 유지: CUPTI 타임스탬프는
                          1.79e18 이라 double 로 받으면 정밀도가 깨진다)
src/gpuperf_cmds.inc      report / folded / script + 인자 파싱 + 디스패치
src/gpuperf_more.inc      requests / whatif / coz / flamegraph
src/gpuperf_record.inc    record + perf script -> cpu_samples.jsonl 변환
src/gpuperf_npu.inc       npu-import: PE 카운터 / SDK 트레이스 + 호스트 launch 지점 -> NPU 레코드
src/gpuperf_grid.inc      공통 시점 격자 + py-spy 정합
src/gpuperf_view.inc      HTML 뷰어와 localhost 서버
src/gpuperf_tui.inc       curses 브라우저
src/view_html.inc         뷰어 페이지 템플릿
bin/gpuperf               CLI 실행 파일 (make 로 빌드)
bin/gpuperf.py            같은 CLI 의 파이썬 구현 — 이식 대조용 기준으로만 남겨둠
include/gpuperf.h         앱이 쓰는 매크로 (GPUPERF_MARK / GPUPERF_PROGRESS)
python/                   서비스 단위 causal profiling (freezer, service_coz)
python/npu_site/          record --npu 의 sitecustomize (제출 경로 wrap / 프로파일 훅, SDK 프로파일러)
k8s/, setup.sh            MIG + k3s 서빙 배치
test/vecadd.cu            데모 워크로드
test/fa_transformer.cu    손으로 쓴 LayerNorm + flash attention
test/pm_workload.cu       위 + PM 샘플링 (하드웨어 카운터 시계열)
test/pc_workload.cu       위 + PC 샘플링 (커널 내부 warp PC)
test/npu_mix.py           resnet18 을 NPU (+ --gpu 면 GPU) 에서 — record --npu 데모
test/llm_mix.py           Qwen2.5-0.5B 를 NPU(furiosa-llm) (+ --gpu 면 GPU, transformers) 에서
```

## 제약 / 주의

- CPU 콜체인은 launch 시점의 native stack이며, CPython 프로그램에서는 Python
  함수명·파일·라인을 함께 병합한다. `GPUPERF_PYTHON=0`이면
  `_PyEval_EvalFrameDefault` 등 native 인터프리터 프레임만 표시된다.
- stripped 라이브러리(cuBLAS 내부 등)는 가장 가까운 export 심볼로 표시될 수 있다
  (perf와 동일한 한계).
- nsys/ncu 등 다른 CUPTI 클라이언트와 동시 사용 불가 (`cuptiSubscribe` 충돌).
- NPU (`record --npu`): whatif 은 NPU 레코드를 뺀다 — `--npu-trace` 의 op 들은 DMA 최대 6개·
  TuExec 2개가 동시에 돌아 스트림 순차 재생 가정이 성립하지 않는다 (재생 182 ms vs 실측 97.5 ms).
  제출에 디바이스 정보가 없어 한 프로세스가 NPU 여러 개를 동시에 쓰면 task↔제출 FIFO 매칭이
  디바이스를 구분하지 못한다. 카운터 모드는 폴러가 PE 그룹을 찾기 전(장치를 연 직후 ~20 ms
  안)에 끝난 task 를 놓칠 수 있다. `--npu-trace` 에서는 프로그램이 직접
  `furiosa.torch.profiler.Profiler` 를 열면 안 된다 (SDK 는 프로세스당 하나).
  `ProfileScope.TaskOnly` 는 2026.3.0 에서 task 구간 길이가 0 이라 쓰지 않는다.
  furiosa-llm 서빙 경로는 아직 검증 안 함 (`GPUPERF_NPU_HOOK=profile` 로 launch 지점은 잡힌다).
- GPU idle 구간은 `--idle`로 `[GPU N idle]` 의사 샘플로 표시. idle의 *원인*(CPU 측
  블로킹) 귀속은 CPU perf 병합이 필요한 추후 과제 (blocked_samples의 GPU 버전).
