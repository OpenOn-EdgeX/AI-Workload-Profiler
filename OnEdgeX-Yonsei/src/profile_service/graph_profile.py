"""그래프 분석: 1-1 요청 -> 1-2 resource_profile.

메모리 · 연산량은 src/onnx/onnx_analyzer.py 의 GPU 실행 모델로 구한다
(src/profiler/estimate.py 와 같은 기법, gpu_execution_model=True).

  cv  input_shape = [batch, channels, height, width]
      ONNX 가 batch 1 고정으로 export 돼 있어 batch 1 로 분석하고
      batch 에 비례하는 항목(입력 · 출력 · activation · 연산량)만 batch 배 한다.
  llm input_shape = [batch, input_tokens, output_tokens]
      runtime_data = 입력 토큰 prefill 피크 + 생성 토큰만큼 늘어나는 KV 캐시
      flops        = 입력 + 생성 토큰 전체를 넣은 그래프 연산량. 선형 연산은
                     prefill + KV 캐시 decode 의 합과 같고, attention 은 그래프의
                     s x s 행렬곱 그대로 센다 (decode 보다 조금 크게 나옴).
  TRAIN (resnet50 만, L40S 실측 보정) = 학습 1 step (forward + backward + optimizer)
      train_state  = gradient + optimizer 상태 (fp32, 파라미터 수로 결정)
      runtime_data = max(backward 피크 activation, 작은 배치의 optimizer step 임시 버퍼)
      flops        = forward + backward(2 x forward - 첫 conv 의 입력 gradient) + optimizer

memory_breakdown_gib.other 는 런타임 기본 사용량 실측값(RUNTIME_BASE_MIB)이다.
실측이 없는 런타임이거나 runtime 이 None 이면 None (명세: 미제공은 null).
실측 GPU 는 L40S: onnx_analyzer 의 GPU 실행 모델이 L40S 로 보정돼 있어 기준을 맞춘다.
"""
from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
ONNX_DIR = ROOT / "src" / "onnx"
# LLM ONNX export 는 transformers<4.58 + optimum-onnx 가 필요해서 setup.sh 가 만든
# 별도 venv 에서 돌린다 (edge env 는 furiosa-llm 때문에 transformers 5.1.0).
ONNX_EXPORT_PYTHON = ROOT / ".venv-onnx" / "bin" / "python"
LLM_EXPORT_TIMEOUT_S = 3600

MIB_PER_GIB = 1024.0

PRECISIONS = ("fp32", "fp16", "bf16", "int8")
RUNTIMES = ("torch", "vllm", "furiosa-llm", "onnxruntime")
# 런타임 기본 사용량 (CUDA context + cuBLAS / cuDNN 핸들), MiB.
# torch: L40S, torch 2.10.0+cu128, conv · matmul · SDPA 한 번씩 실행 뒤
#        nvidia-smi 프로세스 사용량 - torch.cuda.memory_reserved
#        = fp32 506 / bf16 · fp16 512 MiB -> 큰 값 (2026-10-27, 정밀도별 반복 측정 모두 같음)
RUNTIME_BASE_MIB = {"torch": 512.0}

KINDS = ("INFER", "TRAIN")
TRAIN_MODELS = ("resnet50",)
OPTIMIZERS = ("sgd", "sgd_momentum", "adam", "adamw")
OPTIMIZER_STATES = {"sgd": 0, "sgd_momentum": 1, "adam": 2, "adamw": 2}  # 파라미터당 fp32 상태 수
# optimizer step 원소당 연산: sgd p-=lr*g / momentum buf=m*buf+g, p-=lr*buf /
# adam m · v 갱신 + sqrt · eps · 나눗셈 + 갱신 / adamw 는 decoupled weight decay 1회 더
OPTIMIZER_FLOPS_PER_PARAM = {"sgd": 2, "sgd_momentum": 4, "adam": 13, "adamw": 14}
# 학습 step 피크 메모리 보정: resnet50, L40S, torch 2.10.0+cu128, step 2 · 3 의 max_memory_allocated.
# fp32 / bf16 / fp16 x sgd / sgd_momentum / adam / adamw x batch 1 · 8 · 32 · 64 · 128 = 60건,
# 예측 오차 -2.1 ~ +0.9 % (평균 0.46 %). bf16 · fp16 은 autocast 혼합 정밀도("amp")로 한 묶음.
#   backward 피크 = act_factor x 그래프 중간 텐서 합(배치 1, 정밀도 크기) x 배치 + const_mib
#   step 피크     = step_floor x 가중치 (작은 배치에서 optimizer 임시 버퍼가 더 큼)
#   runtime_data  = max(backward 피크, step 피크)  (+ 가중치 + gradient + optimizer 상태 = 실측 피크)
TRAIN_CALIBRATION = {
    "fp32": {"act_factor": 0.8129, "const_mib": -25.19,
             "step_floor": {"sgd": 0.9021, "sgd_momentum": 0.9291, "adam": 1.263, "adamw": 1.263}},
    "amp": {"act_factor": 0.8396, "const_mib": 8.79,
            "step_floor": {"sgd": 0.6002, "sgd_momentum": 0.6342, "adam": 1.2591, "adamw": 1.2591}},
}


class ProfileError(Exception):
    """요청을 분석할 수 없음. 메시지가 응답의 error 로 나간다."""


def _analyzer():
    if str(ONNX_DIR) not in sys.path:
        sys.path.insert(0, str(ONNX_DIR))
    import onnx_analyzer
    return onnx_analyzer


def _graph_source(model_uri: str | None, model_id: str) -> tuple[str, str]:
    """(scheme, 값). scheme: "file" = ONNX 경로, "hf" = HF repo id, "id" = model_id 로 찾기."""
    if model_uri is None:
        return "id", model_id
    if model_uri.startswith("file://"):
        path = Path(model_uri[len("file://"):])
        if path.suffix != ".onnx" or not path.is_file():
            raise ProfileError(f"model_uri: ONNX 파일이 없음: {path}")
        return "file", str(path)
    if model_uri.startswith("hf://"):
        repo = model_uri[len("hf://"):]
        if not repo or "@" in repo:
            raise ProfileError(f"model_uri: hf://<repo> 형식만 지원 (revision 미지원): {model_uri}")
        return "hf", repo
    raise ProfileError(f"model_uri: hf:// 또는 file:// 만 지원: {model_uri}")


def _cv_graph_path(model_id: str, model_uri: str | None, height: int, width: int) -> str:
    scheme, value = _graph_source(model_uri, model_id)
    if scheme == "file":
        return value
    if scheme == "hf":
        raise ProfileError("model_uri: cv 는 hf:// 를 지원하지 않음 (torchvision model_id 또는 file://)")
    analyzer = _analyzer()
    # export_cv_to_onnx 가 쓰는 위치 (기본 outputs/gpu_artifacts, ONEDGEX_ONNX_MODELS_DIR)
    path = analyzer._onnx_models_root() / "cv" / model_id / f"model_{height}x{width}.onnx"
    if path.is_file():
        return str(path)
    try:
        return str(analyzer.export_cv_to_onnx(model_id, img_height=height, img_width=width))
    except Exception as exc:  # torchvision 에 없는 이름 등
        raise ProfileError(f"cv 모델 export 실패 ({model_id}): {exc}") from exc


def _llm_graph_path(model_id: str, model_uri: str | None) -> str:
    scheme, value = _graph_source(model_uri, model_id)
    if scheme == "file":
        return value
    analyzer = _analyzer()
    path = analyzer.find_onnx_model_path("llm", value)
    if path is None:
        # analyze_onnx_model 에 이름을 넘기면 optimum 이 없는 edge env 에서 config 추정으로
        # 조용히 바뀐다 -> 그래프 분석이 아니므로 여기서 export 해 두고 경로로 넘긴다.
        if not ONNX_EXPORT_PYTHON.is_file():
            raise ProfileError(f"llm ONNX 가 없고 export 용 {ONNX_EXPORT_PYTHON} 도 없음 (setup.sh llm)")
        code = ("import sys; sys.path.insert(0, 'src/onnx'); import onnx_analyzer as a; "
                f"print(a.export_llm_to_onnx({value!r}))")
        proc = subprocess.run([str(ONNX_EXPORT_PYTHON), "-c", code], cwd=ROOT, capture_output=True,
                              text=True, timeout=LLM_EXPORT_TIMEOUT_S,
                              env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] or [""]
            raise ProfileError(f"llm ONNX export 실패 ({value}): {tail[0]}")
        path = analyzer.find_onnx_model_path("llm", value)
        if path is None:
            raise ProfileError(f"llm ONNX export 뒤에도 그래프를 못 찾음: {value}")
    return str(path)


def _cv_profile(graph_path: str, input_shape: list[int], precision: str) -> tuple[float, float, float]:
    """(model_mib, runtime_data_mib, flops_per_request)"""
    batch, channels, height, width = input_shape
    if channels != 3:
        raise ProfileError(f"cv input_shape 채널은 3 만 지원: {channels}")
    analyzer = _analyzer()
    result = analyzer.analyze_onnx_model(graph_path, "cv", batch_size=1, img_height=height,
                                         img_width=width, dtype=precision, gpu_execution_model=True)
    margin_mib = analyzer.CV_GPU_RUNTIME_MARGIN_MB  # 작업 공간, batch 와 무관
    per_sample_mib = (result["input_memory_mb"] + result["output_memory_mb"]
                      + result["activation_buffer_mb"] - margin_mib)
    model_mib = result["weight_memory_mb"]
    runtime_data_mib = per_sample_mib * batch + margin_mib
    flops_per_request = result["flops"] * 1e9 * batch
    return model_mib, runtime_data_mib, flops_per_request


def _cv_train_profile(graph_path: str, input_shape: list[int], precision: str,
                      optimizer: str) -> tuple[float, float, float, float]:
    """(model_mib, runtime_data_mib, train_state_mib, flops_per_request), 학습 1 step."""
    import onnx

    batch, channels, height, width = input_shape
    if channels != 3:
        raise ProfileError(f"cv input_shape 채널은 3 만 지원: {channels}")
    analyzer = _analyzer()
    # 학습은 autocast 여도 가중치 · gradient · optimizer 상태가 fp32
    result = analyzer.analyze_onnx_model(graph_path, "cv", batch_size=1, img_height=height,
                                         img_width=width, dtype="fp32", gpu_execution_model=True)
    model_mib = result["weight_memory_mb"]
    train_state_mib = model_mib * (1 + OPTIMIZER_STATES[optimizer])

    graph = onnx.load(graph_path, load_external_data=False)
    elem_bytes = 4 if precision == "fp32" else 2
    activation = analyzer.calculate_activation_buffer_size_cv(
        graph, batch_size=1, img_height=height, img_width=width, channels=3,
        bytes_per_elem=4, float_dtype_size_override=elem_bytes)
    intermediate_mib = sum(activation["tensor_sizes"].values()) / 2**20
    calibration = TRAIN_CALIBRATION["fp32" if precision == "fp32" else "amp"]
    backward_peak_mib = calibration["act_factor"] * intermediate_mib * batch + calibration["const_mib"]
    step_peak_mib = calibration["step_floor"][optimizer] * model_mib
    runtime_data_mib = max(backward_peak_mib, step_peak_mib)

    # backward = 입력 gradient + 가중치 gradient = 2 x forward, 단 첫 conv 는 입력 gradient 가 없음
    # (torch FlopCounterMode 로 resnet50 확인: bwd / fwd = 1.9711 = (2 x fwd - 첫 conv) / fwd)
    shapes = analyzer.build_tensor_shapes(graph, 1, 1024, height, width, 3, model_type="cv")
    initializer_names = {init.name for init in graph.graph.initializer}
    graph_inputs = {i.name for i in graph.graph.input} - initializer_names
    first_conv = next(n for n in graph.graph.node if n.op_type == "Conv" and n.input[0] in graph_inputs)
    first_conv_flops, _ = analyzer.calculate_node_flops(
        first_conv, shapes, 1, 1024, initializer_names=initializer_names, model_type="cv",
        gpu_execution_model=True)
    forward_flops = result["flops"] * 1e9
    backward_flops = 2 * forward_flops - first_conv_flops
    params = model_mib * 2**20 / 4
    flops_per_request = (forward_flops + backward_flops) * batch \
        + OPTIMIZER_FLOPS_PER_PARAM[optimizer] * params
    return model_mib, runtime_data_mib, train_state_mib, flops_per_request


def _llm_profile(graph_path: str, input_shape: list[int], precision: str) -> tuple[float, float, float]:
    """(model_mib, runtime_data_mib, flops_per_request)"""
    batch, input_tokens, output_tokens = input_shape
    if input_tokens < 1 or output_tokens < 0:
        raise ProfileError(f"llm input_shape 토큰 수가 잘못됨: {input_shape}")
    analyzer = _analyzer()
    prefill = analyzer.analyze_onnx_model(graph_path, "llm", batch_size=batch, seq_len=input_tokens,
                                          dtype=precision, skip_flops=True, gpu_execution_model=True)
    model_mib = prefill["weight_memory_gb"] * MIB_PER_GIB
    kv_cache_growth_mib = prefill["kv_cache_gb"] * MIB_PER_GIB * output_tokens / input_tokens
    runtime_data_mib = (prefill["total_memory_gb"] - prefill["weight_memory_gb"]) * MIB_PER_GIB \
        + kv_cache_growth_mib
    full = analyzer.analyze_onnx_model(graph_path, "llm", batch_size=batch,
                                       seq_len=input_tokens + output_tokens, dtype=precision,
                                       gpu_execution_model=True)
    flops_per_request = full["flops"] * 1e9
    return model_mib, runtime_data_mib, flops_per_request


def resource_profile(*, model_id: str, model_type: str, model_uri: str | None, kind: str,
                     input_shape: list[int], precision: str, runtime: str | None,
                     optimizer: str | None = None) -> dict[str, Any]:
    """1-2 profile.resource_profile. 분석할 수 없으면 ProfileError."""
    if kind not in KINDS:
        raise ProfileError(f"workload.kind={kind}: INFER / TRAIN 중 하나")
    if precision not in PRECISIONS:
        raise ProfileError(f"workload.precision={precision}: {'/'.join(PRECISIONS)} 중 하나")
    if precision == "int8":
        raise ProfileError("workload.precision=int8: 그래프 분석 미지원 (fp32 / fp16 / bf16)")
    if runtime is not None and runtime not in RUNTIMES:
        raise ProfileError(f"workload.runtime={runtime}: {'/'.join(RUNTIMES)} 중 하나 또는 null")
    if not input_shape or input_shape[0] < 1:
        raise ProfileError(f"workload.input_shape 배치는 1 이상: {input_shape}")

    train_state_mib = 0.0
    if kind == "TRAIN":
        if model_type != "cv" or model_id not in TRAIN_MODELS or model_uri is not None:
            raise ProfileError(f"workload.kind=TRAIN: {', '.join(TRAIN_MODELS)} (model_uri null)만 보정됨")
        if precision == "int8":
            raise ProfileError("workload.kind=TRAIN: precision 은 fp32 / fp16 / bf16")
        if optimizer not in OPTIMIZERS:
            raise ProfileError(f"workload.optimizer={optimizer or 'null'}: TRAIN 은 {'/'.join(OPTIMIZERS)} 중 하나 필수")
        if len(input_shape) != 4:
            raise ProfileError(f"cv input_shape 는 [배치, 채널, 높이, 너비]: {input_shape}")
        graph_path = _cv_graph_path(model_id, model_uri, input_shape[2], input_shape[3])
        model_mib, runtime_data_mib, train_state_mib, flops_per_request = _cv_train_profile(
            graph_path, input_shape, precision, optimizer)
    elif model_type == "cv":
        if len(input_shape) != 4:
            raise ProfileError(f"cv input_shape 는 [배치, 채널, 높이, 너비]: {input_shape}")
        graph_path = _cv_graph_path(model_id, model_uri, input_shape[2], input_shape[3])
        model_mib, runtime_data_mib, flops_per_request = _cv_profile(graph_path, input_shape, precision)
    elif model_type == "llm":
        if len(input_shape) != 3:
            raise ProfileError(f"llm input_shape 는 [배치, 입력 토큰 수, 생성 토큰 수]: {input_shape}")
        graph_path = _llm_graph_path(model_id, model_uri)
        model_mib, runtime_data_mib, flops_per_request = _llm_profile(graph_path, input_shape, precision)
    else:
        raise ProfileError(f"model_type={model_type}: 그래프 분석은 cv / llm 만 지원")

    other_mib = RUNTIME_BASE_MIB.get(runtime) if runtime is not None else None
    required_memory_mib = model_mib + runtime_data_mib + train_state_mib + (other_mib or 0.0)
    return {
        "required_memory_gib": round(required_memory_mib / MIB_PER_GIB, 4),
        "memory_breakdown_gib": {
            "model": round(model_mib / MIB_PER_GIB, 4),
            "runtime_data": round(runtime_data_mib / MIB_PER_GIB, 4),
            "train_state": round(train_state_mib / MIB_PER_GIB, 4),
            "other": None if other_mib is None else round(other_mib / MIB_PER_GIB, 4),
        },
        "flops_per_request": float(round(flops_per_request)),
        "device_type": "gpu",
    }
