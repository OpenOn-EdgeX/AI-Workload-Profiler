#!/usr/bin/env bash
set -euo pipefail

MODE="${1:-llm}"
NS="${NAMESPACE:-default}"
APP="${APP:-k8s-demo}"
KCFG="${KUBECONFIG:-$HOME/.kube/config}"
TOKENS="${TOKENS:-128}"
COUNT="${COUNT:-10}"
EVENTS="${PERF_EVENTS:-cycles,instructions,cache-misses,branch-misses}"
TIMEOUT_MS="${PERF_TIMEOUT_MS:-8000}"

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

echo "[pod_perf] pod=${POD} mode=${MODE} events=${EVENTS}"
KUBECONFIG="$KCFG" kubectl -n "$NS" exec "$POD" -- sh -lc "
set -e
pids=\$(pgrep -f 'gunicorn -b 0.0.0.0:8080 -w 2 app:app' | paste -sd, -)
if [ -z \"\$pids\" ]; then
  echo 'gunicorn pid not found'
  exit 1
fi
echo \"target_pids=\$pids\"
( perf stat -e '${EVENTS}' -p \"\$pids\" --timeout ${TIMEOUT_MS} 2>/tmp/perf_stat.txt ) &
perf_pid=\$!
sleep 1
curl -s '${URL}' > /tmp/request_output.json
wait \$perf_pid || true
echo '=== request_output ==='
cat /tmp/request_output.json
echo
echo '=== perf_stat ==='
cat /tmp/perf_stat.txt
echo
"
