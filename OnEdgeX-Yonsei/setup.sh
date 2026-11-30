#!/bin/sh
# README 모델(CV 7종 + LLM 7종)을 받고, 모델마다 GPU 용 ONNX 와 NPU(RNGD) 용 아티팩트를 만든다.
# 이미 만들어진 건 건너뛰므로 중간에 끊겨도 다시 돌리면 이어서 한다.
#
#   conda activate edge
#   sh setup.sh               # 전부
#   ONLY=cv sh setup.sh       # cv 만 (llm 만은 ONLY=llm)
#
# 만드는 것 (estimate.py / measure.py 가 읽는 위치)
#   outputs/gpu_artifacts/cv/<model>/model_224x224.onnx
#   outputs/gpu_artifacts/llm/<HF 이름 소문자>/model.onnx
#   outputs/furiosa_artifacts/cv/<model>/      artifact.json + aten 그래프 + graph_shapes.json
#   outputs/furiosa_artifacts/llm/<name>/      model.fxb + fxb_source.json (Furiosa SDK 2026.4 FXB)
#   outputs/setup_logs/<단계>.log               단계별 로그
#   .venv-onnx/                                 LLM ONNX 변환 전용 venv (아래)
#
# CV 의 NPU 아티팩트는 그래프까지만 만든다 (--skip-compile). NPU 실행(measure.py, smoke_run.py)은
# 매번 즉석 컴파일하고, EDF 네이티브 컴파일은 ResNet101 에서 실패한다.
# LLM ONNX 변환(optimum-onnx 0.1.0)은 transformers<4.58 에서만 돌고, edge 의 transformers 는
# furiosa-llm 2026.4 때문에 5.x(>=5.8) 라 변환만 따로 만든 .venv-onnx 에서 한다.
# LLM 의 NPU 빌드는 SDK 2026.4 의 fxb build 다. README 소형 모델은 레지스트리 대체 항목으로 빌드하고
# (모델별 설정 = src/profiler/model_set.py NPU_BUILD, 우회 = src/furiosa/fxb_compat.py), 못 하는 모델은
# 건너뛴다 (사유 = model_set.py NPU_UNSUPPORTED).
# Diffusion / Text-to-Audio 는 측정 대상이 아니라 뺐다.

cd "$(dirname "$0")" || exit 1

PY=${PYTHON:-python}
ONLY=${ONLY:-all}
LOG=outputs/setup_logs
ONNX_VENV=.venv-onnx
ONNX_PY=$ONNX_VENV/bin/python

# GPU 는 L40S (PCI 순서 1번) — OnEdgeX 실험 · 측정은 L40S 기준. 순서를 안 정하면 CUDA 번호가 nvidia-smi 와 달라진다.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-1}

# README 모델 세트: src/profiler/model_set.py 와 같게 유지 (파이썬 쪽은 그 파일 하나를 씀)
CV_MODELS="resnet50 resnet101 efficientnet_b7 vit_b_16 mobilenet_v3_large mobilenet_v2 regnet_y_800mf"

# <NPU 아티팩트 이름> <HF id>  (이름 = model_set.py 의 LLM_MODELS 키)
LLM_MODELS="
qwen2.5-0.5b-instruct Qwen/Qwen2.5-0.5B-Instruct
qwen3-0.6b Qwen/Qwen3-0.6B
qwen3-1.7b Qwen/Qwen3-1.7B
tinyllama-1.1b-chat TinyLlama/TinyLlama-1.1B-Chat-v1.0
llama-3.2-1b meta-llama/Llama-3.2-1B
llama-3.2-3b meta-llama/Llama-3.2-3B
exaone-4.0-1.2b LGAI-EXAONE/EXAONE-4.0-1.2B
"

# FXB 로 못 빌드하는 LLM -> NPU 빌드만 건너뛴다 (GPU ONNX 는 만든다). 목록 · 사유는 model_set.py 하나에서.
npu_unsupported() {
    $PY -c "import sys; sys.path.insert(0, 'src/profiler'); from model_set import NPU_UNSUPPORTED as U, NPU_SPLIT as S
r = U.get('$1') or (S.get('$1') and 'FXB 불가, split_llm.py (CPU+NPU prefill) 로 측정'); print(r) if r else sys.exit(1)"
}

if ! $PY -c "import torchvision, furiosa_llm" > /dev/null 2>&1; then
    echo "필요한 패키지가 없습니다. edge env 에서 실행하세요:  conda activate edge && sh setup.sh" >&2
    exit 1
fi
command -v hf > /dev/null || { echo "hf CLI 가 없습니다 (huggingface_hub)" >&2; exit 1; }

mkdir -p "$LOG"
FAILED=""

# attempt <단계 이름> <명령...> : 출력은 $LOG/<단계 이름>.log 로. 실패하면 1
# (화면에 단계 이름 대신 LABEL 을 보여줄 수 있다)
attempt() {
    _name=$1
    shift
    printf '%-44s ' "${LABEL:-$_name}"
    _t0=$(date +%s)
    if "$@" < /dev/null > "$LOG/$_name.log" 2>&1; then
        echo "ok    $(($(date +%s) - _t0))s"
        return 0
    fi
    echo "FAIL  $(($(date +%s) - _t0))s  -> $LOG/$_name.log"
    tail -n 5 "$LOG/$_name.log" | sed 's/^/      /'
    return 1
}

# run: attempt 하고, 실패하면 마지막 요약에 남긴 뒤 다음 단계로 넘어간다
run() {
    attempt "$@" || FAILED="$FAILED $1"
}

skip() {
    printf '%-44s skip  %s\n' "$1" "$2"
}

want() {
    [ "$ONLY" = all ] || [ "$ONLY" = "$1" ]
}

make_onnx_venv() {
    # torch 2.8 CPU + transformers 4.57 + optimum-onnx 0.1.0: Qwen2.5 / Qwen3 / EXAONE-4 변환을 확인한 조합
    $PY -m venv "$ONNX_VENV" &&
        "$ONNX_PY" -m pip install -q --upgrade pip &&
        "$ONNX_PY" -m pip install -q torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu &&
        "$ONNX_PY" -m pip install -q "transformers>=4.54,<4.58" optimum-onnx==0.1.0 onnx onnxruntime numpy
}

if want cv; then
    echo "== CV: torchvision pretrained 가중치"
    for m in $CV_MODELS; do
        run "download.cv.$m" $PY -c "import torchvision.models as tvm; tvm.$m(weights='DEFAULT')"
    done

    echo "== CV: GPU ONNX"
    for m in $CV_MODELS; do
        run "onnx.cv.$m" $PY -c "import sys; sys.path.insert(0, 'src/onnx'); import onnx_analyzer as a; print(a.export_cv_to_onnx('$m', 224, 224))"
    done

    echo "== CV: NPU 아티팩트"
    for m in $CV_MODELS; do
        out=outputs/furiosa_artifacts/cv/$m
        if [ -f "$out/artifact.json" ]; then
            skip "npu.cv.$m" "$out 있음"
            continue
        fi
        # resnet101 의 rewrite 검증은 시드 없는 랜덤 가중치라 1e-4 에서 가끔 떨어진다
        extra=""
        [ "$m" = resnet101 ] && extra="--rewrite-rtol 1e-2"
        run "npu.cv.$m" env CUDA_VISIBLE_DEVICES= $PY src/furiosa/build_artifact.py \
            --type cv --model "$m" --skip-compile $extra --output "$out"
    done
fi

if want llm; then
    echo "== LLM: Hugging Face 다운로드"
    while read -r name id _; do
        [ -n "$name" ] || continue
        run "download.llm.$name" hf download "$id" --exclude "original/*"
    done << EOF
$LLM_MODELS
EOF

    echo "== LLM: GPU ONNX (CPU 에서 변환, $ONNX_VENV)"
    if "$ONNX_PY" -c "import optimum.exporters.onnx.__main__, onnxruntime" > /dev/null 2>&1; then
        skip "venv.onnx" "$ONNX_VENV 있음"
        onnx_ok=1
    elif attempt "venv.onnx" make_onnx_venv; then
        onnx_ok=1
    else
        FAILED="$FAILED venv.onnx"
        onnx_ok=""
    fi
    while read -r name id _; do
        [ -n "$name" ] && [ -n "$onnx_ok" ] || continue
        run "onnx.llm.$name" "$ONNX_PY" -c "import sys; sys.path.insert(0, 'src/onnx'); import onnx_analyzer as a; print(a.export_llm_to_onnx('$id'))"
    done << EOF
$LLM_MODELS
EOF

    echo "== LLM: NPU FXB (fxb build)"
    while read -r name id; do
        [ -n "$name" ] || continue
        out=outputs/furiosa_artifacts/llm/$name
        if why=$(npu_unsupported "$name"); then
            skip "npu.llm.$name" "$why"
            continue
        fi
        if [ -f "$out/model.fxb" ]; then
            skip "npu.llm.$name" "$out/model.fxb 있음"
            continue
        fi
        # 측정 프롬프트는 ~150 토큰이라 2048 (TinyLlama 의 최대 길이) 로 버킷을 줄인다
        run "npu.llm.$name" env CUDA_VISIBLE_DEVICES= $PY src/furiosa/build_artifact.py \
            --type llm --model "$name" --output "$out" --max-model-len 2048 --concurrency $(( $(nproc) / 2 ))
    done << EOF
$LLM_MODELS
EOF
fi

echo
if [ -n "$FAILED" ]; then
    echo "실패:$FAILED"
    echo "로그: $LOG/<단계>.log"
    exit 1
fi
echo "완료. 다음: python src/profiler/estimate.py"
