#!/usr/bin/env bash
# k8s_setup.sh — KETI 방식(K8s + HAMi + MIG) 실행 환경을 흉내 내고, 그 위에서
# README 모델 15종 x 50건 요청 시나리오를 돌린다. 스케줄링은 FIFO.
#
#   ./scripts/k8s_setup.sh            # 전부: hami → download(빠진 것만) → smoke → run
#   ./scripts/k8s_setup.sh hami       # HAMi 2.10 (dynamic MIG) 설치. GPU 0 MIG 는 HAMi 가 켠다
#   ./scripts/k8s_setup.sh download   # README 모델을 HF/torch 캐시로 받기
#   ./scripts/k8s_setup.sh smoke      # MIG 슬라이스 하나 받는 파드로 확인
#   ./scripts/k8s_setup.sh run        # 시나리오 실행 → outputs/k8s_scenario/<시각>/
#   ./scripts/k8s_setup.sh status     # MIG / HAMi / 시나리오 파드 상태
#   ./scripts/k8s_setup.sh view       # 시나리오 뷰어를 localhost:8800 에 띄움 (--port N)
#   ./scripts/k8s_setup.sh clean      # 시나리오 파드 삭제
#   ./scripts/k8s_setup.sh uninstall  # HAMi 제거 (GPU 0 MIG 모드 해제는 sudo 필요, 안내만 함)
#   sudo ./scripts/k8s_setup.sh k3s   # k3s + NVIDIA container toolkit 이 아예 없을 때만
#
# 시나리오 조절 (환경변수):
#   REQS_PER_MODEL=50   모델당 요청 수
#   ARRIVAL_RATE=0.5    전체 도착률 req/s (포아송, 모델 순서는 랜덤 셔플)
#   SLOTS=4             동시 실행 수 = MIG 인스턴스 수 (PRO 6000 1g.24gb 는 최대 4)
#   GPUMEM=20000        파드당 요청 GPU 메모리 MiB → HAMi 가 이걸 담는 가장 작은 MIG 프로파일 선택
#   MODELS=a,b,c        일부 모델만 (기본: scripts/k8s/models.py 의 15종 전부)
#   GPUMEM_CYCLE=20000,40000,80000  모델별 요청마다 MIG 크기를 1g/2g/4g 로 돌려 가며 (MIG 크기 효과 실측용)
#   SEED=0
#
# 프로파일링 (xpu_perf 연결, all/run 에 적용):
#   ./scripts/k8s_setup.sh --profiler sampling --period 1ms
#   ./scripts/k8s_setup.sh run --profiler sampling --period 1us
#   --profiler none|sampling|coz   기본 none. sampling 이면 요청마다 xpuperf 트레이서(LD_PRELOAD)를 붙인다
#                              coz 면 xpu_perf online COZ 로 "GPU 가 p% 빨라지면" virtual speedup 을 잰다
#                              (MIG 를 더 주면 얼마나 빨라지나 — 결과는 <run>/causal.coz, view 의 COZ 뷰어 링크)
#   --period <n><ns|us|ms|s>   샘플 주기 = xpuperf -c (GPU 시간 몇 ns 마다 샘플 1개). 기본 1ms
#   XPUPERF_DIR=~/Edge/xpu_perf   (make 로 lib/libxpuperf.so 와 bin/xpuperf 를 빌드해 둘 것)
#   PYENV=~/miniconda3/envs/edge  HF_HOME=~/.cache/huggingface  TORCH_HOME=~/.cache/torch  JOB_IMAGE=ubuntu:24.04
#   트레이서는 커널을 전수 기록하고, 주기는 그 타임라인을 샘플로 자를 때 쓰인다 (xpuperf 와 같은 의미).
#   결과: <run>/profile/<파드>/ (raw 트레이스 + report.txt + folded.txt) — 다른 주기로 다시 보려면
#         xpuperf report -i <run>/profile/<파드> -c <ns>
#
# 구조:
#   scenario.py (호스트)  도착 생성 → FIFO 큐 → 빈 슬롯마다 큐 맨 앞을 파드로 생성
#   HAMi scheduler        파드의 gpu/gpumem 요청 → MIG 프로파일·위치 결정
#   HAMi device plugin    그 자리에서 MIG 인스턴스 생성, 파드가 지워지면 회수
#   job.py (파드 안)      모델 로드 → 추론 1회 → 결과 출력 → 종료
#   파드 이미지는 ubuntu 기본 이미지에 호스트 conda env(edge)·HF 캐시를 읽기 전용으로 마운트한다.

set -euo pipefail

REPO="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")/.." && pwd)"
K8S_DIR="$REPO/scripts/k8s"
export KUBECONFIG="${KUBECONFIG:-/etc/rancher/k3s/k3s.yaml}"
PYENV="${PYENV:-$HOME/miniconda3/envs/edge}"          # 파드도 이 env 로 돌린다
HF_HOME_DIR="${HF_HOME:-$HOME/.cache/huggingface}"
TORCH_HOME_DIR="${TORCH_HOME:-$HOME/.cache/torch}"
NS=onedgex
HAMI_VERSION=2.10.0       # RTX PRO 6000 Blackwell dynamic MIG 프로파일이 차트 기본값에 들어간 첫 버전
JOB_IMAGE="${JOB_IMAGE:-ubuntu:24.04}"   # 호스트 conda env 를 마운트해 쓰므로 호스트와 glibc 가 맞는 이미지로
PY="$PYENV/bin/python"

log()  { echo -e "\n\033[1;32m==> $*\033[0m"; }
warn() { echo -e "\033[1;33m$*\033[0m"; }
die()  { echo -e "\033[1;31mERROR: $*\033[0m" >&2; exit 1; }

# ~/.config/helm 이 sudo 로 만들어져 root 소유인 경우가 있어 쓰기 가능한 곳으로 돌린다
helm_env() {
    if ! { [ -w "$HOME/.config/helm" ] || [ ! -e "$HOME/.config/helm" ]; } \
       || ! { [ -w "$HOME/.cache/helm" ] || [ ! -e "$HOME/.cache/helm" ]; }; then
        export HELM_CONFIG_HOME="$HOME/.cache/onedgex-helm/config"
        export HELM_CACHE_HOME="$HOME/.cache/onedgex-helm/cache"
        export HELM_DATA_HOME="$HOME/.cache/onedgex-helm/data"
    fi
}

need_cluster() {
    kubectl get nodes >/dev/null 2>&1 \
        || die "k8s 클러스터에 접근 불가 (KUBECONFIG=$KUBECONFIG). 없으면: sudo $0 k3s"
    kubectl get runtimeclass nvidia >/dev/null 2>&1 \
        || die "RuntimeClass nvidia 없음 — NVIDIA container toolkit 설치 후 k3s 재시작 필요: sudo $0 k3s"
    [ -x "$PY" ] || die "python env 없음: $PY (PYENV=... 로 지정)"
}

# ---------------------------------------------------------------- k3s (root)
do_k3s() {
    [ "$(id -u)" = 0 ] || die "sudo 로 실행: sudo $0 k3s"
    if ! command -v nvidia-ctk >/dev/null 2>&1; then
        log "NVIDIA container toolkit 설치"
        curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey \
            | gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
        curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list \
            | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' \
            > /etc/apt/sources.list.d/nvidia-container-toolkit.list
        apt-get update -qq && apt-get install -y -qq nvidia-container-toolkit
    fi
    if ! command -v k3s >/dev/null 2>&1; then
        log "k3s 설치 (단일 노드)"
        curl -sfL https://get.k3s.io | sh -s - --write-kubeconfig-mode 644
    else
        systemctl restart k3s   # toolkit 을 나중에 깔았으면 containerd 가 nvidia 런타임을 다시 감지
    fi
    for _ in $(seq 60); do kubectl get nodes 2>/dev/null | grep -q ' Ready' && break; sleep 3; done
    kubectl apply -f - <<'EOF'
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: nvidia
handler: nvidia
EOF
    command -v helm >/dev/null 2>&1 \
        || curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
}

# ---------------------------------------------------------------- HAMi
hami_installed() { helm_env; helm status hami -n kube-system >/dev/null 2>&1; }

do_hami() {
    need_cluster
    helm_env
    node=$(kubectl get nodes -o jsonpath='{.items[0].metadata.name}')

    # NVIDIA device plugin 과 HAMi 는 둘 다 nvidia.com/gpu 를 등록하므로 같이 못 둔다
    if helm status nvdp -n nvidia-device-plugin >/dev/null 2>&1; then
        log "기존 NVIDIA device plugin(nvdp) 제거 — HAMi 가 대신한다"
        helm uninstall nvdp -n nvidia-device-plugin --wait
    fi

    # MIG 미지원 GPU(L40S 등)는 HAMi 에 등록하지 않는다 → 시나리오 파드는 PRO 6000 슬라이스에만 간다
    filter=$(nvidia-smi --query-gpu=uuid,mig.mode.current --format=csv,noheader \
             | awk -F', ' '$2 ~ /N\/A/ {printf "%s\"%s\"", (n++ ? "," : ""), $1}')
    kver=$(kubectl version -o json | "$PY" -c 'import json,sys,re; print(re.match(r"v\d+\.\d+\.\d+", json.load(sys.stdin)["serverVersion"]["gitVersion"]).group(0))')
    values="$K8S_DIR/hami-values.generated.yaml"
    cat > "$values" <<EOF
# k8s_setup.sh 가 생성 (노드 이름·GPU UUID 가 들어 있어 머신마다 다름)
scheduler:
  kubeScheduler:
    image:
      registry: registry.k8s.io      # 차트 기본(aliyun 미러) 대신 공식 레지스트리
      repository: kube-scheduler
      tag: "$kver"
devicePlugin:
  runtimeClassName: nvidia           # 플러그인 파드가 NVML 을 쓰려면 nvidia 런타임 필요
  nodeConfiguration:
    config: |
      {"nodeconfig": [{"name": "$node", "operatingmode": "mig",
                       "filterdevices": {"uuid": [$filter], "index": []}}]}
EOF
    log "HAMi $HAMI_VERSION 설치 (dynamic MIG, 제외 GPU: ${filter:-없음})"
    kubectl label node "$node" gpu=on --overwrite >/dev/null
    helm repo add hami-charts https://project-hami.github.io/HAMi/ >/dev/null 2>&1 || true
    helm repo update hami-charts >/dev/null
    helm upgrade -i hami hami-charts/hami --version "$HAMI_VERSION" -n kube-system \
        -f "$values" --wait --timeout 10m

    log "HAMi 가 GPU 를 MIG 모드로 등록할 때까지 대기"
    for _ in $(seq 60); do
        reg=$(kubectl get node "$node" -o jsonpath='{.metadata.annotations.hami\.io/node-nvidia-register}' 2>/dev/null || true)
        [ -n "$reg" ] && break
        sleep 5
    done
    [ -n "$reg" ] || die "HAMi 노드 등록 안 됨: kubectl logs -n kube-system -l app.kubernetes.io/component=hami-device-plugin -c device-plugin"
    nvidia-smi --query-gpu=index,name,mig.mode.current,mig.mode.pending --format=csv
    if nvidia-smi --query-gpu=mig.mode.current,mig.mode.pending --format=csv,noheader | grep -q "Disabled, Enabled"; then
        warn "MIG 모드가 pending — GPU 리셋이 필요합니다:"
        warn "  sudo nvidia-smi --gpu-reset -i 0 && kubectl rollout restart ds -n kube-system -l app.kubernetes.io/component=hami-device-plugin"
    fi
    # 함정: 이 노드처럼 MIG 안 되는 GPU(L40S)가 섞이면 HAMi 는 시작 시 MIG 준비를 건너뛰고
    # 첫 파드 할당 때 MIG 모드를 켠다. 그 전에 CUDA 를 초기화해 둔 프로세스(torch import 만 해도
    # 해당)가 하나라도 살아 있으면 MIG 인스턴스 생성이 "In use by another client" 로 계속 실패한다.
    # → 그 프로세스를 끝내면 바로 풀린다 (sudo fuser -v /dev/nvidia0 으로 확인).
    echo "$reg" | "$PY" -c 'import json,sys
for d in json.load(sys.stdin):
    print("  등록:", d.get("type"), d.get("id"), "mem", d.get("devmem"), "mode", d.get("mode"))' 2>/dev/null || true
}

# ---------------------------------------------------------------- smoke
do_smoke() {
    need_cluster
    ensure_image_pin
    kubectl delete pod -n "$NS" mig-smoke --ignore-not-found --wait=true >/dev/null
    log "스모크: gpumem=$GPUMEM MiB 요청 → HAMi 가 MIG 인스턴스를 만들어 붙이는지"
    kubectl apply -f - <<EOF >/dev/null
apiVersion: v1
kind: Pod
metadata:
  name: mig-smoke
  namespace: $NS
  annotations:
    nvidia.com/vgpu-mode: "mig"
spec:
  restartPolicy: Never
  runtimeClassName: nvidia
  containers:
  - name: smi
    image: $JOB_IMAGE
    command: ["nvidia-smi", "-L"]
    env: [{name: NVIDIA_DRIVER_CAPABILITIES, value: "compute,utility"}]
    resources:
      limits: {nvidia.com/gpu: 1, nvidia.com/gpumem: $GPUMEM}
EOF
    kubectl wait pod/mig-smoke -n "$NS" --for=jsonpath='{.status.phase}'=Succeeded --timeout=300s \
        || { kubectl describe pod -n "$NS" mig-smoke | tail -20; die "스모크 실패"; }
    echo "--- 파드 안에서 보이는 GPU (MIG 1개여야 정상):"
    kubectl logs -n "$NS" mig-smoke
    echo "--- HAMi 할당:"
    kubectl get pod -n "$NS" mig-smoke -o jsonpath='{.metadata.annotations.hami\.io/vgpu-mig-allocations}'; echo
    kubectl delete pod -n "$NS" mig-smoke --wait=false >/dev/null
}

# ---------------------------------------------------------------- download / run
do_download() {
    [ "$(id -u)" = 0 ] && die "download 는 일반 유저로 (캐시가 \$HOME 아래)"
    log "README 모델 다운로드 (빠진 것만, ~56GB, meta-llama 는 HF 토큰 권한 필요)"
    missing=$(cd "$K8S_DIR" && HF_HOME="$HF_HOME_DIR" TORCH_HOME="$TORCH_HOME_DIR" "$PY" models.py check ${MODELS//,/ })
    if [ -z "$missing" ]; then echo "전부 캐시에 있음"; return; fi
    echo "받을 모델: $missing"
    (cd "$K8S_DIR" && HF_HOME="$HF_HOME_DIR" TORCH_HOME="$TORCH_HOME_DIR" HF_HUB_DISABLE_PROGRESS_BARS=1 \
        "$PY" models.py download $missing)
}

# 디스크가 kubelet 이미지 GC 기준(97%)을 넘는 서버라, 파드가 하나도 없는 틈에 잡 이미지가
# 지워지고 다음 파드가 docker.io 에서 다시 받느라 ~60초를 날린다(실측). 이미지를 계속
# "사용 중"으로 두는 빈 파드 하나로 막는다 (CPU/메모리 사실상 0).
ensure_image_pin() {
    kubectl create namespace "$NS" >/dev/null 2>&1 || true
    kubectl apply -f - >/dev/null <<EOF
apiVersion: apps/v1
kind: Deployment
metadata: {name: image-pin, namespace: $NS}
spec:
  replicas: 1
  selector: {matchLabels: {app: image-pin}}
  template:
    metadata: {labels: {app: image-pin}}
    spec:
      terminationGracePeriodSeconds: 0
      containers:
      - name: pin
        image: $JOB_IMAGE
        command: ["sleep", "infinity"]
        resources: {requests: {cpu: 1m, memory: 8Mi}}
EOF
    kubectl rollout status deploy/image-pin -n "$NS" --timeout=300s >/dev/null
}

do_run() {
    need_cluster
    ensure_image_pin
    missing=$(cd "$K8S_DIR" && HF_HOME="$HF_HOME_DIR" TORCH_HOME="$TORCH_HOME_DIR" "$PY" models.py check ${MODELS//,/ })
    [ -z "$missing" ] || die "캐시에 없는 모델: $missing → $0 download 먼저 (또는 MODELS=... 로 제외)"
    out="$REPO/outputs/k8s_scenario/$(date +%Y%m%d-%H%M%S)"
    log "시나리오: 모델당 $REQS_PER_MODEL 건, 도착률 $ARRIVAL_RATE/s, FIFO, 슬롯 $SLOTS → $out"
    args=(--reqs-per-model "$REQS_PER_MODEL" --arrival-rate "$ARRIVAL_RATE" --slots "$SLOTS"
          --gpumem "$GPUMEM" --seed "$SEED" --namespace "$NS" --image "$JOB_IMAGE"
          --pyenv "$PYENV" --hf-home "$HF_HOME_DIR" --torch-home "$TORCH_HOME_DIR" --out "$out")
    [ -n "$MODELS" ] && args+=(--models "$MODELS")
    [ -n "$GPUMEM_CYCLE" ] && args+=(--gpumem-cycle "$GPUMEM_CYCLE")
    if [ "$PROFILER" = sampling ]; then
        log "프로파일러: xpuperf sampling, 주기 $PERIOD (= -c $PERIOD_NS ns) ← $XPUPERF_DIR"
        args+=(--profiler sampling --period-ns "$PERIOD_NS" --xpuperf "$XPUPERF_DIR" --cupti-dir "$CUPTI_DIR")
    elif [ "$PROFILER" = coz ]; then
        log "프로파일러: xpuperf online COZ (virtual speedup, target stream:7) ← $XPUPERF_DIR"
        args+=(--profiler coz --xpuperf "$XPUPERF_DIR" --cupti-dir "$CUPTI_DIR")
    fi
    "$PY" "$K8S_DIR/scenario.py" "${args[@]}"
}

# "1us" / "500ns" / "1.5ms" / "1s" (단위 없으면 ns) → ns 정수
period_ns() {
    awk -v s="$1" 'BEGIN {
        if (s !~ /^[0-9]+(\.[0-9]+)?(ns|us|ms|s)?$/) exit 1
        n = s; u = s; sub(/[a-z]+$/, "", n); sub(/^[0-9.]+/, "", u)
        m = (u == "" || u == "ns") ? 1 : (u == "us") ? 1e3 : (u == "ms") ? 1e6 : 1e9
        v = n * m; if (v < 1) exit 1
        printf "%.0f", v
    }'
}

check_xpuperf() {
    [ -f "$XPUPERF_DIR/lib/libxpuperf.so" ] && [ -x "$XPUPERF_DIR/bin/xpuperf" ] \
        || die "xpu_perf 빌드 산출물 없음: $XPUPERF_DIR/{lib/libxpuperf.so,bin/xpuperf} → make -C $XPUPERF_DIR"
    # torch 휠이 같이 깐 CUPTI (python 버전과 무관하게 찾는다)
    CUPTI_DIR=$(ls -d "$PYENV"/lib/python3*/site-packages/nvidia/cuda_cupti/lib 2>/dev/null | head -1)
    [ -n "$CUPTI_DIR" ] && [ -f "$CUPTI_DIR/libcupti.so.12" ] \
        || die "파드에서 쓸 libcupti 없음: $PYENV/lib/python3*/site-packages/nvidia/cuda_cupti/lib (pip install nvidia-cuda-cupti-cu12)"
}

COZ_DIR="${COZ_DIR:-$HOME/.cache/onedgex-coz/coz}"   # plasma-umass/coz — 공식 COZ 뷰어를 그대로 쓴다

do_view() {
    if [ ! -f "$COZ_DIR/viewer/index.htm" ]; then
        log "COZ 뷰어 받기 (plasma-umass/coz, viewer/ 만)"
        git clone --depth 1 --filter=blob:none --sparse https://github.com/plasma-umass/coz.git "$COZ_DIR" \
            && git -C "$COZ_DIR" sparse-checkout set viewer \
            || warn "COZ 뷰어를 못 받음 — 인과 프로파일 링크만 안 열린다"
    fi
    "$PY" "$K8S_DIR/viewer.py" --port "$PORT" --xpuperf "$XPUPERF_DIR" --coz-viewer "$COZ_DIR/viewer"
}

do_status() {
    nvidia-smi --query-gpu=index,name,mig.mode.current --format=csv
    nvidia-smi mig -lgi 2>/dev/null || true
    kubectl get pods -n kube-system -l app.kubernetes.io/name=hami 2>/dev/null || true
    kubectl get pods -n "$NS" -o wide 2>/dev/null || true
}

do_clean() {
    kubectl delete pods -n "$NS" -l app=onedgex-scenario --wait=false 2>/dev/null || true
    kubectl delete pod -n "$NS" mig-smoke --ignore-not-found --wait=false 2>/dev/null || true
}

do_uninstall() {
    helm_env
    do_clean
    kubectl delete deploy image-pin -n "$NS" --ignore-not-found 2>/dev/null || true
    helm uninstall hami -n kube-system --wait 2>/dev/null || true
    echo "HAMi 제거됨. GPU 0 을 MIG 없는 통짜 GPU 로 되돌리려면:"
    echo "  sudo nvidia-smi -i 0 -mig 0 && sudo nvidia-smi --gpu-reset -i 0"
    echo "이전 NVIDIA device plugin 이 필요하면: sudo ~/Edge/xpu_perf/setup.sh k8s"
}

REQS_PER_MODEL="${REQS_PER_MODEL:-50}"
ARRIVAL_RATE="${ARRIVAL_RATE:-0.5}"
SLOTS="${SLOTS:-4}"
GPUMEM="${GPUMEM:-20000}"
SEED="${SEED:-0}"
MODELS="${MODELS:-}"
GPUMEM_CYCLE="${GPUMEM_CYCLE:-}"
XPUPERF_DIR="${XPUPERF_DIR:-$HOME/Edge/xpu_perf}"
PROFILER=none
PERIOD=1ms
PORT=8800

STEP=all
while [ $# -gt 0 ]; do
    case "$1" in
        --profiler)   PROFILER="${2:-}"; shift 2 ;;
        --profiler=*) PROFILER="${1#*=}"; shift ;;
        --period)     PERIOD="${2:-}"; shift 2 ;;
        --period=*)   PERIOD="${1#*=}"; shift ;;
        --port)       PORT="${2:-}"; shift 2 ;;
        --port=*)     PORT="${1#*=}"; shift ;;
        -h|--help)    sed -n '2,/^set -euo/p' "$0" | sed '$d'; exit 0 ;;
        -*)           die "모르는 옵션: $1" ;;
        *)            STEP="$1"; shift ;;
    esac
done
case "$PROFILER" in
    none) ;;
    sampling) PERIOD_NS=$(period_ns "$PERIOD") || die "--period 형식: 숫자+단위 (ns|us|ms|s), 예: 1us 500us 1ms 1s — 받은 값: '$PERIOD'"
              check_xpuperf ;;
    coz) check_xpuperf ;;
    *) die "--profiler 는 none | sampling | coz (받은 값: '$PROFILER')" ;;
esac

case "$STEP" in
    k3s)       do_k3s ;;
    hami)      do_hami ;;
    download)  do_download ;;
    smoke)     do_smoke ;;
    run)       do_run ;;
    status)    do_status ;;
    view)      do_view ;;
    clean)     do_clean ;;
    uninstall) do_uninstall ;;
    all)       hami_installed || do_hami; do_download; do_smoke; do_run ;;
    *)         die "usage: $0 {all|hami|download|smoke|run|view|status|clean|uninstall|k3s} [--profiler sampling --period 1ms] [--port 8800]" ;;
esac
