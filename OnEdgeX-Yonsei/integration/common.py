from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parents[1]
SLICEWISE = ROOT / "mig-gpu-provisioning" / "k8s-extension-go"
PLANNER_APP = SLICEWISE / "planner-engine" / "app"
SLICEWISE_CATALOGS = PLANNER_APP / "mock" / "profile-catalogs"


def load_yaml(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def dump_yaml(obj: Any, path: str | Path) -> None:
    with open(path, "w", encoding="utf-8") as f:
        yaml.safe_dump(obj, f, sort_keys=False, allow_unicode=True)


def load_json(path: str | Path) -> Any:
    with open(path, encoding="utf-8") as f:
        return json.load(f)

