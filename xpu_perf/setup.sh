#!/usr/bin/env bash
# setup.sh — RTX PRO 6000 Blackwell을 MIG 1g.24gb x4로 분할하고
# k3s(경량 k8s) + NVIDIA device plugin으로 파드에서 AI 모델을 구동하는 셋업.
#
# 사용법:
#   sudo ./setup.sh all        # mig → k8s → deploy(스모크 + 모델 12종) 전부
#   sudo ./setup.sh mig        # MIG 분할만 (인스턴스는 재부팅 시 사라짐 → 재실행)
#   sudo ./setup.sh k8s        # container toolkit + k3s(+kubelet 디스크 기준선) + device plugin
#   ./setup.sh download        # 모델 12종을 사용자 HF 캐시에 미리 다운로드 (일반 유저로 실행)
#   ./setup.sh deploy          # 스모크 테스트 + manifests/models.yaml 배포
#                              #   (HF_TOKEN=hf_xxx 로 주면 meta-llama 게이트 모델용 secret 생성)
#   ./setup.sh profile mig-llm-c on   # 해당 파드 xpuperf 요청별 프로파일링 켜기 (off로 끔, all 가능)
#   ./setup.sh off             # 모델 배포 전부 내리기 (MIG/k3s는 유지)
#   ./setup.sh status          # MIG/노드/파드 상태 확인
#   sudo ./setup.sh unmig      # 롤백: 인스턴스 삭제 + MIG 모드 해제
#
# 매니페스트는 k8s/, 요청별 트레이스는 outputs/serving/<모델이름>/ 에 쌓인다.
#
# 주의:
#  - MIG를 켜는 순간 해당 GPU의 모든 프로세스가 죽는다. 기본은 GPU 0 하나만 분할.
#    GPU 0/1은 video_runtime 실험용 PRO 6000이므로 실험 중이면 돌리지 말 것.
#  - L40S(GPU 2/3)는 MIG 미지원 → 건드리지 않으며, mixed 전략으로
#    nvidia.com/gpu 자원으로 그대로 파드에 노출된다.
#  - MIG "모드"는 재부팅 후에도 유지되지만 "인스턴스"는 사라진다.
#    재부팅 후 `sudo ./setup.sh mig`만 다시 실행하면 된다.

set -euo pipefail

MIG_GPUS="${MIG_GPUS:-0}"                     # 분할할 GPU 인덱스 (공백 구분, 예: "0 1")
MIG_PROFILE="1g.24gb"
MIG_COUNT=4
HF_MODELS="meta-llama/Llama-3.2-3B meta-llama/Llama-3.2-1B \
LGAI-EXAONE/EXAONE-3.5-2.4B-Instruct Qwen/Qwen2.5-0.5B-Instruct \
Qwen/Qwen3-0.6B Qwen/Qwen3-1.7B TinyLlama/TinyLlama-1.1B-Chat-v1.0"
SD_MODEL="stabilityai/stable-diffusion-xl-base-1.0"
HF_HUB_DIR=/home/seungwon/.cache/huggingface/hub   # models.yaml의 hostPath와 일치해야 함
SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"  # 심링크 실행 지원
MANIFEST_DIR="$SCRIPT_DIR/k8s"
export KUBECONFIG=/etc/rancher/k3s/k3s.yaml

log()  { echo -e "\n\033[1;32m==> $*\033[0m"; }
die()  { echo -e "\033[1;31mERROR: $*\033[0m" >&2; exit 1; }
need_root() { [ "$(id -u)" = 0 ] || die "이 단계는 sudo로 실행해야 합니다"; }

# ---------------------------------------------------------------- MIG 분할
do_mig() {
    need_root
    for i in $MIG_GPUS; do
        name=$(nvidia-smi -i "$i" --query-gpu=name --format=csv,noheader)
        case "$name" in
            *"PRO 6000"*) ;;
            *) echo "GPU $i ($name): MIG 대상 아님, 건너뜀"; continue ;;
        esac

        log "GPU $i ($name): 실행 중 프로세스 확인"
        if nvidia-smi -i "$i" --query-compute-apps=pid --format=csv,noheader | grep -q .; then
            nvidia-smi -i "$i" --query-compute-apps=pid,process_name --format=csv
            die "GPU $i 에 실행 중인 프로세스가 있음. 종료 후 재시도 (MIG 활성화는 프로세스를 죽임)"
        fi

        mode=$(nvidia-smi -i "$i" --query-gpu=mig.mode.current --format=csv,noheader)
        if [ "$mode" != "Enabled" ]; then
            log "GPU $i: MIG 모드 활성화"
            nvidia-smi -i "$i" -mig 1
            mode=$(nvidia-smi -i "$i" --query-gpu=mig.mode.current --format=csv,noheader)
            if [ "$mode" != "Enabled" ]; then
                log "GPU $i: 적용 대기 상태 → GPU 리셋 시도"
                nvidia-smi --gpu-reset -i "$i" \
                    || die "GPU $i 리셋 실패. 재부팅 후 다시 실행하세요"
            fi
        fi

        log "GPU $i: 기존 인스턴스 정리 후 ${MIG_PROFILE} x${MIG_COUNT} 생성"
        nvidia-smi mig -i "$i" -dci >/dev/null 2>&1 || true
        nvidia-smi mig -i "$i" -dgi >/dev/null 2>&1 || true
        profiles="$MIG_PROFILE"
        for _ in $(seq 2 "$MIG_COUNT"); do profiles="$profiles,$MIG_PROFILE"; done
        nvidia-smi mig -i "$i" -cgi "$profiles" -C
    done
    log "MIG 인스턴스 목록"
    nvidia-smi mig -lgi
}

do_unmig() {
    need_root
    for i in $MIG_GPUS; do
        nvidia-smi mig -i "$i" -dci >/dev/null 2>&1 || true
        nvidia-smi mig -i "$i" -dgi >/dev/null 2>&1 || true
        nvidia-smi -i "$i" -mig 0 || true
        nvidia-smi --gpu-reset -i "$i" || echo "GPU $i: 리셋 실패 — 재부팅하면 일반 모드로 복귀"
    done
    nvidia-smi --query-gpu=index,name,mig.mode.current --format=csv
}

# ------------------------------------------- container toolkit + k3s + plugin
do_k8s() {
    need_root

    # kubelet 디스크 기준선: 3.5TB 디스크에서 기본값(가용 5% 미만 → DiskPressure로
    # 전 파드 스케줄 거부, 사용 85% 초과 → 미사용 이미지 GC 삭제)이 과하게 보수적이라
    # 실제로 taint 발동 + vLLM 이미지(~25GB) 증발을 겪었음. 1% / 97%로 완화.
    mkdir -p /etc/rancher/k3s
    if ! grep -q "image-gc-high-threshold" /etc/rancher/k3s/config.yaml 2>/dev/null; then
        log "kubelet 디스크 기준선 설정 (eviction 1%, 이미지 GC 97%)"
        cat >> /etc/rancher/k3s/config.yaml <<'EOF'
kubelet-arg:
  - eviction-hard=nodefs.available<1%,imagefs.available<1%
  - image-gc-high-threshold=97
  - image-gc-low-threshold=96
EOF
    fi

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
        log "k3s 설치 (단일 노드 k8s)"
        curl -sfL https://get.k3s.io | sh -s - --write-kubeconfig-mode 644
    else
        # toolkit을 나중에 깔았을 수 있으므로 containerd가 nvidia runtime을 다시 감지하게 재시작
        systemctl restart k3s
    fi

    log "노드 Ready 대기"
    for _ in $(seq 1 60); do
        kubectl get nodes 2>/dev/null | grep -q ' Ready' && break
        sleep 3
    done
    kubectl get nodes | grep -q ' Ready' || die "k3s 노드가 Ready 상태가 되지 않음"

    # k3s의 containerd는 nvidia-container-runtime 바이너리를 자동 감지해 'nvidia' 핸들러를 만든다.
    # k8s 쪽 RuntimeClass 객체만 만들어주면 됨.
    log "RuntimeClass(nvidia) 생성"
    kubectl apply -f - <<'EOF'
apiVersion: node.k8s.io/v1
kind: RuntimeClass
metadata:
  name: nvidia
handler: nvidia
EOF

    if ! command -v helm >/dev/null 2>&1; then
        log "helm 설치"
        curl -fsSL https://raw.githubusercontent.com/helm/helm/main/scripts/get-helm-3 | bash
    fi

    # migStrategy=mixed: MIG 슬라이스는 nvidia.com/mig-1g.24gb 로,
    # MIG 아닌 L40S는 nvidia.com/gpu 로 각각 노출된다.
    # - privileged: MIG 장치 정보(/dev/nvidia-caps) 접근에 필요 — 없으면
    #   "Insufficient Permissions"로 크래시루프
    # - gpu.present 라벨: 차트 기본 nodeAffinity가 이 라벨을 요구 (NFD 미사용 시 수동)
    log "NVIDIA device plugin 설치 (migStrategy=mixed, privileged)"
    helm repo add nvdp https://nvidia.github.io/k8s-device-plugin >/dev/null 2>&1 || true
    helm repo update >/dev/null
    helm upgrade -i nvdp nvdp/nvidia-device-plugin \
        --namespace nvidia-device-plugin --create-namespace \
        --set migStrategy=mixed \
        --set runtimeClassName=nvidia \
        --set compatWithCPUManager=true \
        --set securityContext.privileged=true
    kubectl label node --all nvidia.com/gpu.present=true --overwrite

    log "GPU 자원이 노드에 잡힐 때까지 대기"
    for _ in $(seq 1 60); do
        alloc=$(kubectl get node -o jsonpath='{.items[0].status.allocatable.nvidia\.com/mig-1g\.24gb}' 2>/dev/null || true)
        [ -n "$alloc" ] && [ "$alloc" != "0" ] && break
        sleep 5
    done
    log "노드 allocatable:"
    kubectl get node -o jsonpath='{.items[0].status.allocatable}' | tr ',' '\n' | grep -i nvidia || true
    echo

    # sudo 하에서 생긴 root 소유 ~/.kube 정리 (kubectl 'kuberc permission denied' 경고 방지)
    if [ -n "${SUDO_USER:-}" ] && [ -d "/home/$SUDO_USER/.kube" ]; then
        chown -R "$SUDO_USER:" "/home/$SUDO_USER/.kube" 2>/dev/null || true
    fi
}

# ------------------------------------------------------------- 모델 다운로드
do_download() {
    [ "$(id -u)" = 0 ] && die "download는 일반 유저로 실행하세요 (캐시가 ~/.cache에 있음): ./setup.sh download"
    command -v hf >/dev/null 2>&1 || die "hf CLI 없음: pip install -U 'huggingface_hub[cli,hf_transfer]'"
    export HF_HUB_ENABLE_HF_TRANSFER=1
    # meta-llama는 게이트 모델: HF_TOKEN 환경변수 또는 'hf auth login' 선행 필요
    for m in $HF_MODELS; do
        log "LLM: $m"
        hf download "$m" --exclude "original/*" --exclude "*.pth" --exclude "*.gguf" \
            || echo "실패: $m (meta-llama면 HF_TOKEN 확인)"
    done
    log "SD: $SD_MODEL (중복 변형 제외)"
    hf download "$SD_MODEL" \
        --exclude "*.onnx*" --exclude "*openvino*" --exclude "*.msgpack" \
        --exclude "*.bin" --exclude "sd_xl_base_1.0*" --exclude "*.fp16.safetensors"
    log "torchvision CV 5종 (~/.cache/torch)"
    python3 - <<'PY'
from torchvision.models import get_model_weights
for n in ["resnet50","resnet101","efficientnet_b7","vit_b_16","mobilenet_v3_large"]:
    get_model_weights(n).DEFAULT.get_state_dict(progress=False); print("ok:", n)
PY
}

# ------------------------------------------------------------- 파드 배포
write_manifests() {
    mkdir -p "$MANIFEST_DIR"

    cat > "$MANIFEST_DIR/smoke.yaml" <<'EOF'
apiVersion: v1
kind: Pod
metadata:
  name: mig-smoke
spec:
  runtimeClassName: nvidia
  restartPolicy: Never
  containers:
  - name: cuda
    image: nvcr.io/nvidia/cuda:12.8.1-base-ubuntu24.04
    command: ["nvidia-smi", "-L"]
    resources:
      limits:
        nvidia.com/mig-1g.24gb: 1
EOF

}

do_deploy() {
    write_manifests

    log "스모크 테스트: MIG 슬라이스 1개를 요청하는 파드"
    kubectl delete pod mig-smoke --ignore-not-found >/dev/null
    kubectl apply -f "$MANIFEST_DIR/smoke.yaml"
    kubectl wait pod/mig-smoke --for=jsonpath='{.status.phase}'=Succeeded --timeout=180s \
        || die "스모크 파드 실패: kubectl describe pod mig-smoke 로 확인"
    echo "--- 파드 안에서 보이는 GPU (MIG 슬라이스 1개만 보여야 정상):"
    kubectl logs mig-smoke

    [ -f "$MANIFEST_DIR/models.yaml" ] \
        || die "$MANIFEST_DIR/models.yaml 없음 — 모델 배치 매니페스트가 필요합니다"

    # 캐시 사전 확인 — 없으면 파드가 회선(~11MB/s)으로 직접 받느라 매우 느리고,
    # 그 사이 디스크/재시작 이슈에 노출된다. 미리 ./setup.sh download 권장.
    missing=""
    for m in $HF_MODELS $SD_MODEL; do
        [ -d "$HF_HUB_DIR/models--$(echo "$m" | sed 's|/|--|')" ] || missing="$missing $m"
    done
    if [ -n "$missing" ]; then
        echo "주의: HF 캐시($HF_HUB_DIR)에 없는 모델:$missing"
        echo "      일반 유저로 './setup.sh download' 먼저 실행을 권장 (계속 진행은 함)"
    fi

    # meta-llama 게이트 모델 다운로드용 HF 토큰 (없어도 나머지 모델은 정상 기동)
    if [ -n "${HF_TOKEN:-}" ]; then
        log "hf-token secret 생성/갱신"
        kubectl create secret generic hf-token --from-literal=token="$HF_TOKEN" \
            --dry-run=client -o yaml | kubectl apply -f -
    elif ! kubectl get secret hf-token >/dev/null 2>&1; then
        echo "주의: hf-token secret 없음 → meta-llama/* (slice A)는 다운로드 실패함."
        echo "      HF_TOKEN=hf_xxx ./setup.sh deploy  로 다시 실행하면 secret이 생성됨."
    fi

    log "모델 12종 배포 (LLM 7 + CV 5 + SD, 슬라이스 4개 균등 배치)"
    kubectl delete deploy vllm-mig --ignore-not-found >/dev/null  # 구버전 데모 정리
    kubectl apply -f "$MANIFEST_DIR/models.yaml"
    echo
    echo "모델 다운로드 후 서빙까지 수 분 소요. 확인:"
    echo "  kubectl get pods -w"
    echo "  kubectl logs -f deploy/mig-llm-a   # (mig-llm-b / mig-llm-c / mig-sd)"
    echo
    echo "엔드포인트 (NodePort):"
    echo "  30801 llama-3.2-3b    30802 llama-3.2-1b     (slice A, vLLM OpenAI API)"
    echo "  30803 exaone-3.5-2.4b 30804 qwen2.5-0.5b  30805 qwen3-0.6b  (slice B)"
    echo "  30806 qwen3-1.7b      30807 tinyllama-1.1b  30808 CV 5종     (slice C)"
    echo "  30809 stable diffusion                                       (slice D)"
    echo
    echo "테스트:"
    echo "  curl localhost:30806/v1/completions -H 'Content-Type: application/json' \\"
    echo "    -d '{\"model\":\"qwen3-1.7b\",\"prompt\":\"hello\",\"max_tokens\":16}'"
    echo "  curl -F file=@cat.jpg localhost:30808/predict/resnet50"
    echo "  curl localhost:30809/generate -H 'Content-Type: application/json' -d '{\"prompt\":\"a cat\"}'"
}

# xpuperf 요청별 프로파일링 토글 — 배선(마운트/미들웨어)은 models.yaml에 상시,
# LD_PRELOAD env만 넣고 빼면 된다 (해당 파드 재시작됨). CUPTI는 vLLM 이미지의
# triton 번들 경로를 쓴다.
CUPTI_DIR=/usr/local/lib/python3.12/dist-packages/triton/backends/nvidia/lib/cupti

do_profile() {
    target="${1:-}"; mode="${2:-}"
    case "$mode" in on|off) ;; *) die "usage: $0 profile {mig-llm-a|mig-llm-b|mig-llm-c|mig-sd|all} {on|off}" ;; esac
    [ "$target" = all ] && target="mig-llm-a mig-llm-b mig-llm-c mig-sd"
    for d in $target; do
        if [ "$mode" = on ]; then
            kubectl set env "deploy/$d" LD_PRELOAD=/xpuperf/lib/libxpuperf.so \
                LD_LIBRARY_PATH="$CUPTI_DIR" XPUPERF_FLUSH_SEC=5
        else
            kubectl set env "deploy/$d" LD_PRELOAD- LD_LIBRARY_PATH- XPUPERF_FLUSH_SEC-
        fi
    done
    echo "적용됨 (해당 파드 재시작). 분석:"
    echo "  $SCRIPT_DIR/bin/xpuperf requests -i $SCRIPT_DIR/outputs/serving/<모델이름> --kernels 3"
    echo "  $SCRIPT_DIR/bin/xpuperf report   -i $SCRIPT_DIR/outputs/serving/<모델이름> --request <id>"
    echo "트레이스는 메모리에 누적되므로 세션 단위로 켰다 끌 것."
}

do_off() {
    log "모델 배포 전부 내리기"
    kubectl delete deploy mig-llm-a mig-llm-b mig-llm-c mig-sd vllm-mig \
        --ignore-not-found 2>/dev/null || true
    kubectl delete pod mig-smoke model-downloader --ignore-not-found >/dev/null 2>&1 || true
    kubectl get pods 2>/dev/null | grep mig- || echo "모델 파드 없음"
    echo "MIG 분할과 k3s는 유지됨 — GPU 0 원복은 'sudo $0 unmig', 재배포는 '$0 deploy'"
}

do_status() {
    nvidia-smi --query-gpu=index,name,mig.mode.current --format=csv
    nvidia-smi mig -lgi 2>/dev/null || true
    echo
    kubectl get nodes 2>/dev/null || { echo "k3s 미설치/미기동"; return; }
    echo "--- allocatable:"
    kubectl get node -o jsonpath='{.items[0].status.allocatable}' | tr ',' '\n' | grep -i nvidia || true
    echo
    echo "--- pods:"
    kubectl get pods -A -o wide | grep -Ev '^kube-system' || true
}

# ---------------------------------------------------------------- main
case "${1:-all}" in
    mig)      do_mig ;;
    unmig)    do_unmig ;;
    k8s)      do_k8s ;;
    download) do_download ;;
    deploy)   do_deploy ;;
    off)      do_off ;;
    profile)  do_profile "${2:-}" "${3:-}" ;;
    status)   do_status ;;
    all)      do_mig; do_k8s; do_deploy ;;
    *)        die "usage: $0 {all|mig|k8s|download|deploy|profile|off|status|unmig}" ;;
esac
