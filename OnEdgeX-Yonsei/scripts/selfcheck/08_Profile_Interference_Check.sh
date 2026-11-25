#!/usr/bin/env bash
# 성능지표 8 성능향상 프로파일링 성능 간섭 시험 — 시험 방법 단계마다 필요한 것만 실행한다.
#
#   bash scripts/selfcheck/08_Profile_Interference_Check.sh check [gpu|npu] [--gpu N] [--npu N]   1단계: 사전 확인 (env.txt)
#   bash scripts/selfcheck/08_Profile_Interference_Check.sh run <gpu|npu> [--gpu N] [--npu N]     2단계: OFF / ON 번갈아 REPEAT 회
#   bash scripts/selfcheck/08_Profile_Interference_Check.sh coz [gpu|npu]                         3단계: ON 기록 (COZ 결과) 확인
#   bash scripts/selfcheck/08_Profile_Interference_Check.sh summary                               4단계: 평균 처리량 · 성능 간섭
#   (항목을 안 주면 gpu npu 둘 다. 모든 단계가 같은 결과 디렉토리 OUT 을 쓴다)
#   --gpu N : nvidia-smi 에 나오는 GPU 번호 그대로 (기본 0). 장치 이름은 서버마다 다르므로 실행 첫 줄에 출력
#   --npu N : furiosa-smi 에 나오는 npuN 의 N 그대로 (기본 0). PE 4개 묶음 (fusion 4) 중 첫 묶음에서 실행
#
#   gpu  CV 추론 요청 (resnet50 fp32, --gpu 로 고른 GPU)
#   npu  CV 추론 요청 (resnet50 bf16, --npu 로 고른 NPU)
#        요청 1건 = CPU 전처리 (이미지 Resize · Crop · 정규화) + 장치 추론 + CPU 후처리 (softmax top-5), pod_workload.py --e2e
#
#   성능향상 프로파일링 = COZ 인과 프로파일링 (coz run, 오픈소스 coz-profiler).
#   run: OFF = 워크로드 명령 그대로, ON = 같은 명령을 coz run 아래에서 (coz run -o <part>_on_<i>.coz.jsonl --- ...).
#        워크로드는 추론 1회마다 COZ 진행점 iteration 을 올린다 (scripts/k8s/pod_workload.py).
#        모델 로드와 첫 실행은 빼고 반복 구간만 잰다.
#        결과 <part>_<off|on>_<i>.run.json (반복 구간 ms/회), 로그 .log, 실행 명령 commands.txt. 같은 항목의 이전 결과는 지우고 시작.
#   처리량(회/s) = 추론 횟수 / 반복 구간 실행 시간
#   성능 간섭(%) = (1 - ON 시 평균 처리량 / OFF 시 평균 처리량) x 100 (0 = 간섭 없음) -> summary.txt / summary.json
#
# 환경변수 (기본값)
#   OUT=outputs/selfcheck/pi8  REPEAT=5  ITERS=1000 (CV 반복 횟수)  GPU=0 NPU=0 (--gpu / --npu 와 같음, 인자가 우선)
#   CV_MODEL=resnet50  COZ=coz  PY=python  FORCE=1 (시험 GPU 에 다른 프로세스가 있어도 run 진행)
#
# NPU 컴파일 결과는 outputs/furiosa_artifacts/cv/<model>/compiler 에 미리 만들어 둘 것 (없으면 첫 실행에서 컴파일, 수 분).
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "$ROOT"
PY="${PY:-python}"
TOOL="scripts/selfcheck/pi8_check.py"
COZ="${COZ:-coz}"
REPEAT="${REPEAT:-5}"
ITERS="${ITERS:-1000}"
GPU="${GPU:-0}"
NPU="${NPU:-0}"
NPU_FUSION=4   # pod_workload.py / measure.py / smoke_run.py 와 같은 CV fusion
CV_MODEL="${CV_MODEL:-resnet50}"
OUT="${OUT:-outputs/selfcheck/pi8}"

die() { printf '[중단] %s\n' "$*" >&2; exit 1; }
usage() { sed -n '2,10p' "${BASH_SOURCE[0]}" | sed 's/^# \{0,1\}//'; exit 2; }

# --gpu N / --npu N 은 어느 자리에 와도 된다: 뽑아내고 나머지 인자만 남긴다
ARGS=()
while [ $# -gt 0 ]; do
    case "$1" in
        --gpu)   [ $# -ge 2 ] || die "--gpu 뒤에 GPU 번호를 주세요 (예: --gpu 0)"; GPU="$2"; shift 2 ;;
        --gpu=*) GPU="${1#--gpu=}"; shift ;;
        --npu)   [ $# -ge 2 ] || die "--npu 뒤에 NPU 번호를 주세요 (예: --npu 0)"; NPU="$2"; shift 2 ;;
        --npu=*) NPU="${1#--npu=}"; shift ;;
        *)       ARGS+=("$1"); shift ;;
    esac
done
case "$GPU" in ''|*[!0-9]*) die "GPU 번호는 숫자: --gpu $GPU" ;; esac
case "$NPU" in ''|*[!0-9]*) die "NPU 번호는 숫자: --npu $NPU" ;; esac
NPU_DEV="furiosa:$((NPU * 8 / NPU_FUSION))"   # furiosa:K = PE fusion 개 묶음 번호 (NPU 하나 = PE 8개)
set -- "${ARGS[@]+"${ARGS[@]}"}"

parts() {   # 인자 검사, 없으면 전부
    [ $# -eq 0 ] && set -- gpu npu
    for p in "$@"; do
        case "$p" in gpu|npu) ;; *) die "알 수 없는 항목: $p (gpu | npu)" ;; esac
    done
    echo "$@"
}

gpu_idle() {   # 시험 GPU 에 다른 프로세스가 없으면 0
    local busy
    busy="$(nvidia-smi -i "$GPU" --query-compute-apps=pid,process_name,used_memory --format=csv,noheader 2>/dev/null)"
    if [ -n "$busy" ]; then
        echo "시험 GPU($GPU) 에서 실행 중인 프로세스:"; echo "$busy"; return 1
    fi
    echo "시험 GPU($GPU): 실행 중인 다른 프로세스 없음"
}

# ------------------------------------------------------------------ check (1단계)
cmd_check() {
    local P; P="$(parts "$@")" || exit 1
    local use_gpu=0 use_npu=0 ok=0 ver
    for p in $P; do [ "$p" = npu ] && use_npu=1 || use_gpu=1; done
    mkdir -p "$OUT"
    {
        echo "시각: $(date '+%F %T %z')  결과 디렉토리: $OUT"
        echo "조건: OFF/ON 각 ${REPEAT}회, CV $CV_MODEL iters $ITERS"
        echo "AI-Workload-Profiler: $(git describe --tags --always 2>/dev/null)"
        if command -v "$COZ" >/dev/null 2>&1; then
            ver="$(dpkg-query -W -f '${Version}' coz-profiler 2>/dev/null || echo '?')"
            echo "성능향상 프로파일링: COZ $(command -v "$COZ") (coz-profiler $ver)"
        else
            echo "성능향상 프로파일링: COZ 없음 ($COZ) — sudo apt install coz-profiler, 또는 COZ=<경로>"; ok=1
        fi
        "$PY" -c "import torch, torchvision; print('torch', torch.__version__, '/ torchvision', torchvision.__version__)" 2>/dev/null
        if [ $use_gpu = 1 ]; then
            nvidia-smi -i "$GPU" --query-gpu=index,name,memory.total --format=csv,noheader | sed 's/^/GPU: /'
            gpu_idle || ok=1
        fi
        if [ $use_npu = 1 ]; then
            furiosa-smi info
            echo "NPU 사용 현황 (furiosa-smi ps):"; furiosa-smi ps || echo "  (furiosa-smi ps 실패)"
        fi
        exit $ok   # 파이프 안 subshell: 문제 있으면 1
    } 2>&1 | tee "$OUT/env.txt"
    return "${PIPESTATUS[0]}"
}

# ------------------------------------------------------------------ run (2단계)
cmd_run() {
    [ $# -eq 1 ] || die "run 은 항목 하나: run <gpu|npu>"
    local part; part="$(parts "$1")" || exit 1
    command -v "$COZ" >/dev/null 2>&1 || die "COZ 없음: $COZ (sudo apt install coz-profiler)"
    if [ "$part" != npu ] && ! gpu_idle; then
        [ "${FORCE:-0}" = 1 ] || die "측정 중 장치는 해당 워크로드만 작업해야 함 (무시하려면 FORCE=1)"
    fi
    mkdir -p "$OUT"
    rm -rf "$OUT/${part}_off_"* "$OUT/${part}_on_"*
    sed -i "/\/${part}_\(off\|on\)_/d" "$OUT/commands.txt" 2>/dev/null
    # 장치는 환경변수로 내보낸다: coz run 은 바로 뒤 실행 파일을 측정 대상으로 잡으므로 env 로 감싸면 안 됨
    local envs
    if [ "$part" = gpu ]; then
        export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$GPU" TORCH_DEVICE_BACKEND_AUTOLOAD=0
        envs="CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU TORCH_DEVICE_BACKEND_AUTOLOAD=0"
        echo "[$part] GPU $GPU: $(nvidia-smi -i "$GPU" --query-gpu=name --format=csv,noheader 2>/dev/null || echo '?')"
    else
        export FURIOSA_TORCH_DEVICE="$NPU_DEV" FURIOSA_PE_GROUP="$NPU_FUSION" FURIOSA_PARTITION="npu$NPU"
        envs="FURIOSA_TORCH_DEVICE=$NPU_DEV FURIOSA_PE_GROUP=$NPU_FUSION FURIOSA_PARTITION=npu$NPU"
        echo "[$part] NPU npu$NPU: $NPU_DEV (PE ${NPU_FUSION}개 묶음)"
    fi
    echo "[$part] 성능향상 프로파일링 (COZ) OFF / ON 번갈아 각 ${REPEAT}회 -> $OUT"
    local failed=0 i cond name cmd rc
    for i in $(seq 1 "$REPEAT"); do
        for cond in off on; do
            name="${part}_${cond}_${i}"
            cmd="$PY scripts/k8s/pod_workload.py run --device $part --model $CV_MODEL --iters $ITERS --e2e --out $OUT/$name"
            [ "$cond" = on ] && cmd="$COZ run -o $OUT/$name.coz.jsonl --- $cmd"
            echo "$envs $cmd" >> "$OUT/commands.txt"
            printf -- '-- %d/%d %s\n' "$i" "$REPEAT" "$(echo "$cond" | tr a-z A-Z)"
            # shellcheck disable=SC2086  # 경로에 공백 없음 (레포 상대 경로)
            $cmd > "$OUT/$name.log" 2>&1
            rc=$?
            grep -E '^\[run\]' "$OUT/$name.log" | sed 's/^/   /'
            if [ "$cond" = on ] && [ -s "$OUT/$name.coz.jsonl" ]; then
                echo "   [coz] 기록 저장: $OUT/$name.coz.jsonl"
            fi
            if [ $rc -ne 0 ] || [ ! -f "$OUT/$name.run.json" ] || { [ "$cond" = on ] && [ ! -s "$OUT/$name.coz.jsonl" ]; }; then
                echo "   실패 (종료 코드 $rc) — 로그: $OUT/$name.log"; tail -n 5 "$OUT/$name.log" | sed 's/^/   | /'
                failed=$((failed + 1))
            fi
        done
    done
    [ $failed -eq 0 ] || die "실패 $failed 건"
}

# ------------------------------------------------------------------ coz (3단계)
cmd_coz() {
    local P; P="$(parts "$@")" || exit 1
    local failed=0 part rec
    for part in $P; do
        rec="$OUT/${part}_on_1.coz.jsonl"
        if [ -s "$rec" ]; then
            "$PY" "$TOOL" coz "$rec" || { echo "[$part] COZ 결과 확인 실패"; failed=$((failed + 1)); }
        else
            echo "[$part] 기록 없음: $rec (먼저 run $part)"; failed=$((failed + 1))
        fi
    done
    [ $failed -eq 0 ]
}

# ------------------------------------------------------------------ summary (4단계)
cmd_summary() {
    "$PY" "$TOOL" summary "$OUT"
}

[ $# -ge 1 ] || usage
sub="$1"; shift
case "$sub" in
    check)   cmd_check "$@" ;;
    run)     cmd_run "$@" ;;
    coz)     cmd_coz "$@" ;;
    summary) cmd_summary ;;
    *)       usage ;;
esac
