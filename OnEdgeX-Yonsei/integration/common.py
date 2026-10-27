from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
INTEGRATION = ROOT / "integration"
SLICEWISE = ROOT / "mig-gpu-provisioning" / "k8s-extension-go"
PLANNER_APP = SLICEWISE / "planner-engine" / "app"
SLICEWISE_CATALOGS = PLANNER_APP / "mock" / "profile-catalogs"
MODEL_MAP = INTEGRATION / "model_map.yaml"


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

