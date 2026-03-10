#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-llm}"
NS="${NAMESPACE:-default}"
APP="${APP:-k8s-demo}"
KCFG="${KUBECONFIG:-$HOME/.kube/config}"
TOKENS="${TOKENS:-128}"
COUNT="${COUNT:-10}"

POD="${POD:-$(KUBECONFIG="$KCFG" kubectl -n "$NS" get pod -l app="$APP" --field-selector=status.phase=Running -o jsonpath='{.items[0].metadata.name}')}"
if [[ -z "${POD}" ]]; then
  echo "No running pod found for app=${APP}"
  exit 1
fi

if [[ "$MODE" == "llm" ]]; then
  URL="http://127.0.0.1:8080/generate-llm?tokens=${TOKENS}&prompt=edgeai"
elif [[ "$MODE" == "cv" ]]; then
  URL="http://127.0.0.1:8080/infer-cv10?count=${COUNT}"
else
  echo "Unsupported mode: ${MODE} (use: llm or cv)"
  exit 1
fi

echo "[pod_request] pod=${POD} mode=${MODE}"
KUBECONFIG="$KCFG" kubectl -n "$NS" exec "$POD" -- curl -s "$URL"
echo
