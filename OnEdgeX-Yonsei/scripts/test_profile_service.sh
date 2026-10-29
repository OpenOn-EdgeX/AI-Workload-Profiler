#!/usr/bin/env bash
# test_profile_service.sh — 명세 v8 시나리오 하나(resnet50 추론1)를 서버에 실제로 보내 확인한다.
#
#   ./scripts/test_profile_service.sh            # 기록이 없으면 xpuperf 로 만들고 → 서버 → 1-1 / 2-1 / YR-3
#   ./scripts/test_profile_service.sh --record   # 기록을 새로 만든다
#
#   1-1 → 1-2  KETI      gRPC Profile
#   2-1 → 2-2  KETI      gRPC Sample    coz = COZ 형식, selected = request_id
#   3-1 → 3-2  위즈온텍  HTTP YR-3      GET /profiles/{request_id}/coz 의 coz == 2-2 coz, 없는 id 는 404
#   YR-1 · YR-2 위즈온텍  HTTP          GET /models, GET /profiles?model_id= (1-2 와 같은 값)
# 요청(입력)과 응답(출력) JSON 을 모두 출력하고, src/profile_service/spec_check.py 로
# 명세 v8 표와 필드 하나씩 대조한다 (명세에 없는 필드 · 빠진 필드 · 형식이 다른 필드 = FAIL).
#
# 결과: r12.json (1-2), r22.json (2-2), r32.json (3-2) = 주고받은 JSON,
#       coz/<request_id>.coz = 서버가 저장한 COZ 원본 (COZ 뷰어 Load Profile 로 바로 열림)
# 워크로드 기록: L40S 에서 resnet50 [1,3,224,224] fp32 추론 100 번을 xpuperf 로 돌린 것
#   → outputs/samples/infer1 (2-1 의 workload_id). 응답은 outputs/test_profile_service/ 에 남는다.
#
# 환경변수: XPUPERF (기본 ~/Edge/xpu_perf/bin/xpuperf), GPU (기본 1 = L40S, PCI 순서),
#           GRPC_PORT=50061, HTTP_PORT=8061, CONDA_ENV=edge
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
XPUPERF="${XPUPERF:-$HOME/Edge/xpu_perf/bin/xpuperf}"
GPU="${GPU:-1}"
GRPC_PORT="${GRPC_PORT:-50061}"
HTTP_PORT="${HTTP_PORT:-8061}"
EX=src/profile_service/examples
OUT=outputs/test_profile_service
REC=outputs/samples/infer1

if [[ -n "${CONDA_ENV:-edge}" && "${CONDA_DEFAULT_ENV:-}" != "${CONDA_ENV:-edge}" ]]; then
  for f in ~/miniconda3/etc/profile.d/conda.sh ~/anaconda3/etc/profile.d/conda.sh; do
    [[ -f $f ]] && source "$f" && break
  done
  conda activate "${CONDA_ENV:-edge}"
fi

fail=0
ok()  { echo "  PASS  $*"; }
bad() { echo "  FAIL  $*"; fail=1; }

# 1. 워크로드 기록 (2-1 이 읽는 것)
if [[ "${1:-}" == "--record" || ! -d $REC ]]; then
  echo "== 기록: resnet50 추론1 → $REC"
  rm -rf "$REC"
  mkdir -p "$OUT"
  cat > "$OUT/infer1.py" <<'EOF'
import torch, torchvision
m = torchvision.models.resnet50().cuda().eval()
x = torch.randn(1, 3, 224, 224, device="cuda")
with torch.no_grad():
    for _ in range(100):
        m(x)
    torch.cuda.synchronize()
EOF
  CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$GPU TORCH_DEVICE_BACKEND_AUTOLOAD=0 \
    "$XPUPERF" record -o "$REC" -- python "$OUT/infer1.py" 2>&1 | grep '^\[xpuperf\] wrote' || true
fi
[[ -d $REC ]] || { echo "기록 없음: $REC"; exit 1; }

# 2. 서버 (gRPC + YR-3 HTTP)
mkdir -p "$OUT"
rm -rf "$OUT/coz"
python src/profile_service/server.py --port "$GRPC_PORT" --http-port "$HTTP_PORT" \
  --coz-dir "$OUT/coz" > "$OUT/server.log" 2>&1 &
SERVER=$!
trap 'kill $SERVER 2>/dev/null || true' EXIT
for _ in $(seq 50); do
  grep -q "ProfileService on" "$OUT/server.log" 2>/dev/null && break
  sleep 0.2
done

client() { python src/profile_service/client.py --target "localhost:$GRPC_PORT" "$1" -o "$2"; }
spec()   { python src/profile_service/spec_check.py "$@" && ok "$1 명세 형식" || bad "$1 명세 형식"; }

# 3. 1-1 → 1-2 (KETI, gRPC Profile)
echo; echo "=================== 1-1 → 1-2  gRPC Profile"
spec 1-1 $EX/resnet50_infer1.json
if client $EX/resnet50_infer1.json "$OUT/r12.json"; then spec 1-2 "$OUT/r12.json"; else bad "Profile 호출"; fi

# 4. 2-1 → 2-2 (KETI, gRPC Sample)
echo; echo "=================== 2-1 → 2-2  gRPC Sample"
spec 2-1 $EX/resnet50_sample1.json
if client $EX/resnet50_sample1.json "$OUT/r22.json"; then
  spec 2-2 "$OUT/r22.json"
  python - "$OUT/r22.json" <<'EOF2' && ok "coz: startup 1 줄 + 점마다 experiment / progress-point, selected = request_id, delta 5 (뷰어 최소)" || bad "coz 내용"
import json, sys
r = json.load(open(sys.argv[1]))
recs = [dict(kv.split("=", 1) for kv in l.split("\t")[1:]) | {"kind": l.split("\t")[0]}
        for l in r["coz"].splitlines()]
assert recs[0]["kind"] == "startup" and all(x["kind"] != "startup" for x in recs[1:])
exps, pps = recs[1::2], recs[2::2]
assert all(e["kind"] == "experiment" and e["selected"] == r["request_id"] for e in exps)
assert all(p["kind"] == "progress-point" and int(p["delta"]) >= 5 for p in pps) and len(exps) == len(pps)
base = int(exps[0]["duration"]) / int(pps[0]["delta"])
print("--- coz 해석: 더 주는 자원 -> 요청 처리 시간 (= duration / delta)")
for e, p in zip(exps, pps):
    d = int(e["duration"]) / int(p["delta"])
    print(f"  +{float(e['speedup']):.2f}  {d / 1e6:8.1f} ms  ({(1 - d / base) * 100:4.1f} % 단축)")
EOF2
else
  bad "Sample 호출"
fi
RID=$(python -c "import json; print(json.load(open('$EX/resnet50_sample1.json'))['request_id'])")
if [[ -f $OUT/coz/$RID.coz ]] && python -c "import json, sys; assert json.load(open(sys.argv[1]))['coz'] == open(sys.argv[2]).read()" "$OUT/r22.json" "$OUT/coz/$RID.coz"; then
  ok "COZ 파일 저장: $OUT/coz/$RID.coz (= 2-2 coz 값 그대로, COZ 뷰어 Load Profile 로 바로 열림)"
else
  bad "COZ 파일 $OUT/coz/$RID.coz"
fi

# 5. 3-1 → 3-2 (위즈온텍 YR-3, HTTP)
echo; echo "=================== 3-1 → 3-2  HTTP YR-3"
echo "--- 3-1) GET http://localhost:$HTTP_PORT/profiles/$RID/coz"
code=$(curl -s -o "$OUT/r32.json" -w '%{http_code}' "localhost:$HTTP_PORT/profiles/$RID/coz")
echo "  HTTP $code"
if [[ $code == 200 ]]; then
  spec 3-2 "$OUT/r32.json"
  python - "$OUT/r32.json" "$OUT/r22.json" <<'EOF2' && ok "3-2 = 2-2 (같은 coz 파일)" || bad "3-2 != 2-2"
import json, sys
a, b = json.load(open(sys.argv[1])), json.load(open(sys.argv[2]))
assert all(a[k] == b[k] for k in a)
EOF2
else
  bad "3-2 (HTTP $code)"
fi
code=$(curl -s -o /dev/null -w '%{http_code}' "localhost:$HTTP_PORT/profiles/no-such-request/coz")
[[ $code == 404 ]] && ok "없는 request_id → 404" || bad "없는 request_id → $code"

# 6. YR-1 · YR-2 (위즈온텍, HTTP): 저장소에 있는 결과만 (1-1 이 위에서 저장함)
MODEL=$(python -c "import json; print(json.load(open('$EX/resnet50_infer1.json'))['model_id'])")
echo; echo "=================== YR-1  GET /models"
code=$(curl -s -o "$OUT/yr1.json" -w '%{http_code}' "localhost:$HTTP_PORT/models")
echo "  HTTP $code"
[[ $code == 200 ]] && spec YR-1 "$OUT/yr1.json" || bad "YR-1 (HTTP $code)"
python -c "import json, sys; assert {'model_id': sys.argv[2]} in json.load(open(sys.argv[1]))['items']" "$OUT/yr1.json" "$MODEL" \
  && ok "YR-1 에 $MODEL 있음" || bad "YR-1 에 $MODEL 없음"
echo; echo "=================== YR-2  GET /profiles?model_id=$MODEL"
code=$(curl -s -o "$OUT/yr2.json" -w '%{http_code}' "localhost:$HTTP_PORT/profiles?model_id=$MODEL")
echo "  HTTP $code"
[[ $code == 200 ]] && spec YR-2 "$OUT/yr2.json" || bad "YR-2 (HTTP $code)"
python - "$OUT/yr2.json" "$OUT/r12.json" <<'EOF2' && ok "YR-2 = 1-2 (연산량 · 메모리 같은 값, MB = 10^6 bytes)" || bad "YR-2 값 != 1-2"
import json, sys
items, rp = json.load(open(sys.argv[1]))["items"], json.load(open(sys.argv[2]))["profile"]["resource_profile"]
assert any(abs(i["summary"]["flops_g"] - rp["flops_per_request"] / 1e9) < 1e-3
           and abs(i["summary"]["memory_mb"] - rp["required_memory_mb"] * 2 ** 20 / 1e6) < 0.01 for i in items)
EOF2
code=$(curl -s -o /dev/null -w '%{http_code}' "localhost:$HTTP_PORT/profiles")
[[ $code == 400 ]] && ok "model_id 없음 → 400" || bad "model_id 없음 → $code"

echo
[[ $fail == 0 ]] && echo "ALL PASS  (응답: $OUT/)" || { echo "FAILED  (서버 로그: $OUT/server.log)"; exit 1; }
