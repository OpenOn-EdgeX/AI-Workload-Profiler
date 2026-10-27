"""README 모델 세트 (CV 7 + LLM 7 = 14종).

estimate.py · measure.py · _ncu_runner.py · scripts/smoke_run.py 가 이 목록을 같이 쓴다.
setup.sh 의 CV_MODELS / LLM_MODELS 도 이 목록과 같게 유지할 것 (셸이라 import 못 함).
"""

CV_MODELS = ("resnet50", "resnet101", "efficientnet_b7", "vit_b_16", "mobilenet_v3_large",
             "mobilenet_v2", "regnet_y_800mf")

# 이름 = NPU 아티팩트 디렉터리 이름 (outputs/furiosa_artifacts/llm/<이름>) -> Hugging Face id
LLM_MODELS = {
    "qwen2.5-0.5b-instruct": "Qwen/Qwen2.5-0.5B-Instruct",
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "qwen3-1.7b": "Qwen/Qwen3-1.7B",
    "tinyllama-1.1b-chat": "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
    "llama-3.2-1b": "meta-llama/Llama-3.2-1B",
    "llama-3.2-3b": "meta-llama/Llama-3.2-3B",
    "exaone-4.0-1.2b": "LGAI-EXAONE/EXAONE-4.0-1.2B",
}

# RNGD SDK 2026.4 NPU 빌드 설정 (src/furiosa/build_artifact.py --type llm).
# README 소형 모델은 레지스트리에 정확한 항목이 없어 가장 가까운 항목(Llama-3.1-8B, Qwen3-4B-FP8,
# EXAONE-4.0-32B-FP8)으로 대체 빌드한다. 그때 필요한 config/가중치 우회는 src/furiosa/fxb_compat.py.
#   hf_id     : NPU 가 읽는 체크포인트 (없으면 LLM_MODELS 와 같음). Qwen3·EXAONE 은 bf16 대체 항목이
#               없어 제조사 공식 FP8 판을 쓴다 -> GPU(bf16) 와 가중치 정밀도가 다르다.
#   chips     : RNGD 칩 수 (칩당 PE 8개)
#   qkv_tile  : EXAONE-4.0 QKV 타일 수 (32B 래퍼 고정값 5 를 바꿀 때, fxb_compat.py)
NPU_BUILD = {
    "qwen3-0.6b": {"hf_id": "Qwen/Qwen3-0.6B-FP8"},
    "qwen3-1.7b": {"hf_id": "Qwen/Qwen3-1.7B-FP8"},
    "tinyllama-1.1b-chat": {},
    "llama-3.2-1b": {},
    "llama-3.2-3b": {},
}

# furiosa-llm(FXB) 로는 못 빌드해서 CPU 구간 + NPU 구간으로 prefill 만 도는 LLM
# (src/furiosa/split_llm.py: 임베딩 · mask · RoPE 는 CPU, 디코더 층마다 · lm_head 는 NPU, bf16 원본)
NPU_SPLIT = {
    "qwen2.5-0.5b-instruct": "FXB: Qwen2ForCausalLM 레지스트리 항목 없음, 디코더 커널에 QKV bias 없음",
    # FXB 시도: LGAI-EXAONE/EXAONE-4.0-1.2B-FP8, chips 2, qkv_tile 4 -> 커널 생성까지는 되고 컴파일에서
    # 막힘. 1칩은 커널 분할 오류.
    "exaone-4.0-1.2b": "FXB: EXAONE-4.0-32B-FP8 대체 커널이 2칩에서 컴파일 안 됨 (tokenwise tw<128 의 "
                       "mid_tokenwise_rope/nope · last_tokenwise_with_lm_head: uncompilable subgraph), 4칩 필요",
}

# NPU 로 못 돌리는 LLM (사유)
NPU_UNSUPPORTED: dict = {}


def npu_build(name: str) -> dict:
    """NPU 빌드 설정 {hf_id, chips, qkv_tile} (기본값 채움)."""
    return {"hf_id": LLM_MODELS[name], "chips": 1, "qkv_tile": None, **NPU_BUILD[name]}


def gpu_onnx_dir(name: str) -> str:
    """GPU ONNX 디렉터리 이름 = HF repo 이름 소문자 (onnx_analyzer.export_llm_to_onnx 가 쓰는 이름)."""
    return LLM_MODELS[name].split("/")[-1].lower()


def npu_llm_load(artifact_dir, first_chip: int = 0) -> tuple[str, str, list[str]]:
    """build_artifact.py 가 만든 LLM 아티팩트 -> LLM(source, fxb=fxb, devices=devices) 인자.

    source = 대체 항목에 맞춘 로컬 모델 폴더 (fxb_source.json 의 "source"), devices = first_chip 부터
    빌드 때 정한 칩 수만큼의 PE 전부 ("npu:<칩>:<PE>").
    """
    import json
    from pathlib import Path

    art = Path(artifact_dir)
    meta = json.loads((art / "fxb_source.json").read_text())
    devices = [f"npu:{chip}:{pe}" for chip in range(first_chip, first_chip + meta.get("chips", 1))
               for pe in range(8)]
    return str(art / meta["source"]), str(art / "model.fxb"), devices
