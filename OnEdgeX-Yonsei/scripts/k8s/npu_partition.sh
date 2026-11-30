#!/usr/bin/env bash
# npu_partition.sh — RNGD npu0 을 PE 4 개 파티션 2 개(furiosa.ai/rngd-4pe)로 k3s 에 내놓는다 (npu_plugin/plugin.py).
#
#   ./scripts/k8s/npu_partition.sh install     # 공식 furiosa-device-plugin(카드 단위) 제거 -> 파티션 플러그인 배포
#   ./scripts/k8s/npu_partition.sh status      # 노드 자원 · 플러그인 로그
#   ./scripts/k8s/npu_partition.sh uninstall   # 파티션 플러그인 제거
#
# 공식 플러그인 2026.1.1 은 카드 단위만, 파티션을 지원하는 2025.3 은 펌웨어 2026.4 를 못 읽어서 직접 만든 것.
# 같은 npu0 을 두 플러그인이 동시에 내놓으면 이중 할당이 되므로 공식 플러그인은 지운다.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PLUGIN_DIR="$ROOT/scripts/k8s/npu_plugin"
PYENV="${PYENV:-$HOME/miniconda3/envs/edge}"
export KUBECONFIG="${KUBECONFIG:-/etc/rancher/k3s/k3s.yaml}"
export HELM_CONFIG_HOME="$HOME/.cache/onedgex-helm/config" HELM_CACHE_HOME="$HOME/.cache/onedgex-helm/cache" \
       HELM_DATA_HOME="$HOME/.cache/onedgex-helm/data"

case "${1:-status}" in
  install)
    helm status furiosa-device-plugin -n kube-system >/dev/null 2>&1 \
        && helm uninstall furiosa-device-plugin -n kube-system --wait
    sed -e "s#__PYENV__#$PYENV#g" -e "s#__PLUGIN_DIR__#$PLUGIN_DIR#g" "$PLUGIN_DIR/plugin.yaml" | kubectl apply -f -
    kubectl rollout status ds/furiosa-pe-partition -n kube-system --timeout=120s
    sleep 5; "$0" status ;;
  status)
    kubectl get node -o jsonpath='{range .items[*]}{.metadata.name}{"  "}{.status.allocatable}{"\n"}{end}' \
        | tr ',' '\n' | grep -E "l40s|furiosa" || true
    kubectl logs -n kube-system ds/furiosa-pe-partition --tail=10 2>/dev/null || echo "(파티션 플러그인 없음)" ;;
  uninstall)
    kubectl delete ds furiosa-pe-partition -n kube-system --ignore-not-found ;;
  *) echo "usage: $0 install|status|uninstall"; exit 1 ;;
esac
