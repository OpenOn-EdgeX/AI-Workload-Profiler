"""파티션별 예측: 1-2 profile.partition_predictions / 성균관대 1-1 partition_predictions.

지금 값은 성균관대(SliceWise)가 A100 40GB MIG 에서 잰 카탈로그 그대로다 (method = "measured").
integration/model_map.yaml 에서 SliceWise 워크로드와 짝이 있는 모델 · 입력 형태만 나오고,
없으면 빈 배열이다.
  latency_p95        = timeMsP95 (요청 1건 전체. cv 는 latencyMsP95 와 같고, llm 은 생성 끝까지)
  ttft_p95 / tpot_p95 = ttftMsP95 / tpotMsP95 (llm 만, cv 는 None)
  throughput_per_sec = mu (인스턴스 1개의 요청 처리율)
  partition_size_mb  = mig-rules 의 memoryMb (MB = MiB)
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODEL_MAP = ROOT / "integration" / "model_map.yaml"
DEVICE = ROOT / "integration" / "devices" / "a100-40gb.yaml"
SLICEWISE_CATALOGS = (ROOT / "mig-gpu-provisioning" / "k8s-extension-go" / "planner-engine" / "app"
                      / "mock" / "profile-catalogs")


def _load_yaml(path: Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def request_conditions(model_type: str, input_shape: list[int]) -> dict[str, int] | None:
    """입력 형태 -> model_map.yaml conditions 키 (cv imgHeight/imgWidth, llm promptLen/outputTokens)."""
    if model_type == "cv" and len(input_shape) == 4:
        return {"imgHeight": input_shape[2], "imgWidth": input_shape[3]}
    if model_type == "llm" and len(input_shape) == 3:
        return {"promptLen": input_shape[1], "outputTokens": input_shape[2]}
    return None


def slicewise_entry(model_id: str, model_type: str, input_shape: list[int]) -> dict[str, str] | None:
    """model_map.yaml 에서 (모델, 입력 형태)에 맞는 SliceWise 항목 {workload, modelMatch, runtimeModel}."""
    conditions = request_conditions(model_type, input_shape)
    if conditions is None:
        return None
    for entry in _load_yaml(MODEL_MAP)["workloads"]:
        if "slicewise" not in entry:
            continue
        if entry["onedge"]["name"] != model_id or entry["onedge"]["modelType"] != model_type:
            continue
        if all(conditions.get(k) == v for k, v in (entry.get("conditions") or {}).items()):
            return entry["slicewise"]
    return None


def slicewise_workload(model_id: str, model_type: str, input_shape: list[int]) -> str | None:
    entry = slicewise_entry(model_id, model_type, input_shape)
    return entry["workload"] if entry else None


def device_profiles(device_path: Path = DEVICE) -> tuple[str, list[dict[str, Any]]]:
    """(device_model, [{name, slices, memory_mb}]) — 장치 정의 + 참조하는 SliceWise mig-rules."""
    device = _load_yaml(device_path)
    rules = _load_yaml((Path(device_path).parent / device["migRules"]).resolve())
    return device["gpuModel"], [{"name": str(p["name"]), "slices": int(p["slices"]),
                                 "memory_mb": float(p["memoryMb"])} for p in rules["profiles"]]


def catalog_batches(model_id: str, model_type: str, input_shape: list[int]) -> list[int]:
    """카탈로그에 실측이 있는 배치 크기들 (없으면 [])."""
    workload = slicewise_workload(model_id, model_type, input_shape)
    if workload is None:
        return []
    catalog = _load_yaml(SLICEWISE_CATALOGS / f"{workload}.yaml")
    return sorted({int(o["batch"]) for o in catalog["options"]})


def partition_predictions(model_id: str, model_type: str, input_shape: list[int],
                          batches: list[int] | None = None) -> list[dict[str, Any]]:
    """장치 x 파티션 x 배치 한 행씩. batches=None 이면 카탈로그의 모든 배치."""
    workload = slicewise_workload(model_id, model_type, input_shape)
    if workload is None:
        return []
    device_model, profiles = device_profiles()
    partition_size_mb = {p["name"]: p["memory_mb"] for p in profiles}
    catalog = _load_yaml(SLICEWISE_CATALOGS / f"{workload}.yaml")
    order = {name: i for i, name in enumerate(partition_size_mb)}
    rows = []
    for option in catalog["options"]:
        batch = int(option["batch"])
        if batches is not None and batch not in batches:
            continue
        latency = option.get("timeMsP95", option.get("latencyMsP95"))
        rows.append({
            "device_model": device_model,
            "partition": str(option["profile"]),
            "partition_size_mb": partition_size_mb[str(option["profile"])],
            "batchsize": batch,
            # 성균관대 기법에 그대로 돌아가는 값이라 반올림하지 않는다
            "latency_p95": None if latency is None else float(latency),
            "throughput_per_sec": float(option["mu"]),
            "ttft_p95": None if option.get("ttftMsP95") is None else float(option["ttftMsP95"]),
            "tpot_p95": None if option.get("tpotMsP95") is None else float(option["tpotMsP95"]),
            "method": "measured",
        })
    rows.sort(key=lambda r: (r["batchsize"], order[r["partition"]]))
    return rows
