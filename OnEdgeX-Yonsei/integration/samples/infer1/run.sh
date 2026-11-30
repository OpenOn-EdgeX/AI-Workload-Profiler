#!/usr/bin/env bash
# infer1: KETI 1-1 요청 -> 성균관대 1-1 요청 (연세대 그래프 분석 + SliceWise A100 실측) -> 카탈로그 -> SliceWise 계획안
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
INT="$HERE/../.."
SERVICE="$INT/../src/profile_service"
DEVICE="$INT/devices/a100-40gb.yaml"
cd "$INT"

python "$SERVICE/skku_request.py" "$SERVICE/examples/resnet50_infer1.json" --profile-version 1 \
  -o "$HERE/plan_request.json"
python profile_to_catalog.py "$HERE/plan_request.json" --device "$DEVICE" --out "$HERE/resnet50_image.catalog.yaml"
python check_catalog.py "$HERE/resnet50_image.catalog.yaml"

# 여기부터는 성균관대 기법 (planner, gurobipy 필요)
python plan_scenario.py "$HERE/scenario_integration.yaml" --out "$HERE/plan_integration.json"
python plan_scenario.py "$HERE/scenario_slicewise.yaml" --out "$HERE/plan_slicewise.json"
