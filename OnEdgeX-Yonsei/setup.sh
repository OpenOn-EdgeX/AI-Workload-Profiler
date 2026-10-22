#!/bin/sh
# README 모델(CV 7종 + LLM 7종)을 받고, 모델마다 GPU 용 ONNX 와 NPU(RNGD) 용 아티팩트를 만든다.
# 이미 만들어진 건 건너뛰므로 중간에 끊겨도 다시 돌리면 이어서 한다.
#
#   conda activate edge
#   sh setup.sh               # 전부
#   ONLY=cv sh setup.sh       # cv 만 (llm 만은 ONLY=llm)
#   NPU=0 sh setup.sh         # LLM 빌드가 여는 물리 NPU (기본 1). 다른 프로세스가 잡고 있으면 빌드가 죽는다
#
# 만드는 것 (estimate.py / measure.py 가 읽는 위치)
#   outputs/gpu_artifacts/cv/<model>/model_224x224.onnx
#   outputs/gpu_artifacts/llm/<HF 이름 소문자>/model.onnx
#   outputs/furiosa_artifacts/cv/<model>/      artifact.json + aten 그래프 + graph_shapes.json
#   outputs/furiosa_artifacts/llm/<name>/      artifact.json + binary_bundle.zip
#   outputs/setup_logs/<단계>.log               단계별 로그
#
# CV 의 NPU 아티팩트는 그래프까지만 만든다 (--skip-compile). NPU 실행(measure.py, smoke_run.py)은
# 매번 즉석 컴파일하고, EDF 네이티브 컴파일은 ResNet101 에서 실패한다.
# Diffusion / Text-to-Audio 는 측정 대상이 아니라 뺐다.

cd "$(dirname "$0")" || exit 1

PY=${PYTHON:-python}
NPU=${NPU:-1}
ONLY=${ONLY:-all}
LOG=outputs/setup_logs

# GPU 는 PRO 6000 (PCI 순서 0번). 순서를 안 정하면 CUDA 0 이 L40S 가 된다.
export CUDA_DEVICE_ORDER=PCI_BUS_ID
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0}

CV_MODELS="resnet50 resnet101 efficientnet_b7 vit_b_16 mobilenet_v3_large mobilenet_v2 regnet_y_800mf"

# <NPU 아티팩트 이름> <HF id>  (이름은 measure.py / smoke_run.py 의 LLM_MODELS 키)
LLM_MODELS="
qwen2.5-0.5b-instruct Qwen/Qwen2.5-0.5B-Instruct
qwen3-0.6b Qwen/Qwen3-0.6B
qwen3-1.7b Qwen/Qwen3-1.7B
tinyllama-1.1b-chat TinyLlama/TinyLlama-1.1B-Chat-v1.0
llama-3.2-1b meta-llama/Llama-3.2-1B
llama-3.2-3b meta-llama/Llama-3.2-3B
exaone-4.0-1.2b LGAI-EXAONE/EXAONE-4.0-1.2B
"

# SDK 2026.3 이 컴파일 못 하는 LLM -> NPU 빌드만 건너뛴다 (GPU ONNX 는 만든다)
npu_unsupported() {
    case $1 in
        tinyllama-1.1b-chat) echo "einsum_rope_k 에 KV head 4개 tactic 없음 (tp 8, tp 4 모두)" ;;
        *) return 1 ;;
    esac
}

if ! $PY -c "import torchvision, optimum.exporters.onnx, furiosa_llm" > /dev/null 2>&1; then
    echo "필요한 패키지가 없습니다. edge env 에서 실행하세요:  conda activate edge && sh setup.sh" >&2
    exit 1
fi
command -v hf > /dev/null || { echo "hf CLI 가 없습니다 (huggingface_hub)" >&2; exit 1; }

mkdir -p "$LOG"
FAILED=""

# run <단계 이름> <명령...> : 출력은 $LOG/<단계 이름>.log 로, 실패해도 다음 단계로 넘어간다
run() {
    _name=$1
    shift
    printf '%-40s ' "$_name"
    _t0=$(date +%s)
    if "$@" < /dev/null > "$LOG/$_name.log" 2>&1; then
        echo "ok    $(($(date +%s) - _t0))s"
    else
        echo "FAIL  $(($(date +%s) - _t0))s  -> $LOG/$_name.log"
        tail -n 5 "$LOG/$_name.log" | sed 's/^/      /'
        FAILED="$FAILED $_name"
    fi
}

skip() {
    printf '%-40s skip  %s\n' "$1" "$2"
}

want() {
    [ "$ONLY" = all ] || [ "$ONLY" = "$1" ]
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
    while read -r name id; do
        [ -n "$name" ] || continue
        run "download.llm.$name" hf download "$id" --exclude "original/*"
    done << EOF
$LLM_MODELS
EOF

    echo "== LLM: GPU ONNX"
    while read -r name id; do
        [ -n "$name" ] || continue
        run "onnx.llm.$name" $PY -c "import sys; sys.path.insert(0, 'src/onnx'); import onnx_analyzer as a; print(a.export_llm_to_onnx('$id'))"
    done << EOF
$LLM_MODELS
EOF

    echo "== LLM: NPU 아티팩트 (npu$NPU)"
    while read -r name id; do
        [ -n "$name" ] || continue
        if why=$(npu_unsupported "$name"); then
            skip "npu.llm.$name" "$why"
            continue
        fi
        # 완성된 아티팩트(artifact.json + binary_bundle.zip)는 build_artifact.py 가 알아서 건너뛴다
        run "npu.llm.$name" env CUDA_VISIBLE_DEVICES= $PY src/furiosa/build_artifact.py \
            --type llm --model "$id" --mode build --bucket-mode preset --npu "$NPU" \
            --output "outputs/furiosa_artifacts/llm/$name"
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
