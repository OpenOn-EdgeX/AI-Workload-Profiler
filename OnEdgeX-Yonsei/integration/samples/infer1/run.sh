#!/usr/bin/env bash
# infer1: OnEdge 분석 + SliceWise A100 실측 -> 연세대 프로파일 -> 카탈로그 -> SliceWise 계획안
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
INT="$HERE/../.."
DEVICE="$INT/devices/a100-40gb.yaml"
MEASURED="$INT/../mig-gpu-provisioning/k8s-extension-go/planner-engine/app/mock/profile-catalogs/resnet50_image.yaml"
cd "$INT"

for b in 1 4 16 32 64; do
  python onedge_profile.py --workload-id infer1 --model resnet50 --model-type cv \
    --precision fp32 --batch "$b" --device "$DEVICE" --measured-catalog "$MEASURED" \
    --out "$HERE/profile_b$b.json"
done

python profile_to_catalog.py "$HERE"/profile_b*.json --device "$DEVICE" --out "$HERE/resnet50_image.catalog.yaml"

python plan_scenario.py "$HERE/scenario_integration.yaml" --out "$HERE/plan_integration.json"
python plan_scenario.py "$HERE/scenario_slicewise.yaml" --out "$HERE/plan_slicewise.json"
