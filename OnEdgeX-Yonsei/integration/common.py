from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "integration"
ONNX_DIR = ROOT / "src" / "onnx"
SLICEWISE = ROOT / "mig-gpu-provisioning" / "k8s-extension-go"
PLANNER_APP = SLICEWISE / "planner-engine" / "app"
SLICEWISE_CATALOGS = PLANNER_APP / "mock" / "profile-catalogs"
SLICEWISE_REQUESTS = PLANNER_APP / "manifests" / "examples" / "workloadrequests"
MODEL_MAP = INTEGRATION / "model_map.yaml"

SCHEMA_VERSION = "profile/v1"
SOURCE = "yonsei/onedge"
CONDITION_KEYS = ("imgHeight", "imgWidth", "promptLen", "outputTokens", "seqLen")


def load_yaml(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(obj: Any, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def dump_json(obj: Any, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")


def load_device(path: str | Path) -> dict[str, Any]:
    path = Path(path).resolve()
    device = load_yaml(path)
    rules = load_yaml((path.parent / device["migRules"]).resolve())
    device["sliceCount"] = int(rules["sliceCount"])
    device["profiles"] = [
        {"name": str(p["name"]), "slices": int(p["slices"]), "memoryMiB": float(p["memoryMb"])}
        for p in rules["profiles"]
    ]
    device["path"] = str(path)
    return device


def find_mapping(*, onedge_name: str | None = None, workload: str | None = None,
                 conditions: dict[str, Any] | None = None) -> dict[str, Any]:
    matches = []
    for entry in load_yaml(MODEL_MAP)["workloads"]:
        if "slicewise" not in entry:
            continue
        if workload is not None and entry["slicewise"]["workload"] != workload:
            continue
        if onedge_name is not None and entry["onedge"]["name"] != onedge_name:
            continue
        if conditions is not None and any(
            conditions.get(k) != v for k, v in (entry.get("conditions") or {}).items()
        ):
            continue
        matches.append(entry)
    if len(matches) != 1:
        raise ValueError(
            f"model_map.yaml: expected 1 match for onedge={onedge_name} workload={workload} "
            f"conditions={conditions}, found {len(matches)}"
        )
    return matches[0]


def onedge_analyze(model: str, model_type: str, *, batch: int, precision: str,
                   conditions: dict[str, Any], gpu_execution_model: bool = False) -> dict[str, Any]:
    if str(ONNX_DIR) not in sys.path:
        sys.path.insert(0, str(ONNX_DIR))
    from onnx_analyzer import analyze_onnx_model

    seq_len = conditions.get("seqLen") or (
        (conditions.get("promptLen") or 0) + (conditions.get("outputTokens") or 0)
    ) or 1024
    return analyze_onnx_model(
        model_path=model,
        model_type=model_type,
        batch_size=batch,
        seq_len=seq_len,
        img_height=conditions.get("imgHeight", 224),
        img_width=conditions.get("imgWidth", 224),
        dtype=precision,
        gpu_execution_model=gpu_execution_model,
    )
