"""프로파일 결과 저장소: profile_id · profile_version · created_at 을 정한다.

profiles.jsonl 한 줄 = 결과 1건 {profile_id, workload_id, profile_version, created_at,
conditions, profile}. profile = 1-2 의 profile (resource_profile, partition_predictions).
같은 workload_id 의 마지막 결과와 조건 · 값이 같으면 그 결과를 그대로 돌려주고,
다르면 profile_version 을 1 올려 새 결과로 적는다.
YR-2 / YR-3 (위즈온텍 조회)도 이 파일을 읽는다.
"""
from __future__ import annotations

import json
import threading
from datetime import datetime
from pathlib import Path
from typing import Any


class ProfileStore:
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def _entries(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        with open(self.path, encoding="utf-8") as f:
            return [json.loads(line) for line in f if line.strip()]

    def latest(self, workload_id: str) -> dict[str, Any] | None:
        with self._lock:
            same_workload = [e for e in self._entries() if e["workload_id"] == workload_id]
        return same_workload[-1] if same_workload else None

    def record(self, workload_id: str, conditions: dict[str, Any],
               profile: dict[str, Any]) -> dict[str, Any]:
        """저장된(또는 새로 적은) 결과 1건을 돌려준다."""
        with self._lock:
            entries = self._entries()
            same_workload = [e for e in entries if e["workload_id"] == workload_id]
            if same_workload:
                latest = same_workload[-1]
                if latest["conditions"] == conditions and latest["profile"] == profile:
                    return latest
            created_at = datetime.now().astimezone()
            day = created_at.strftime("%Y%m%d")
            seq = sum(1 for e in entries if e["profile_id"].startswith(f"prof-{day}-")) + 1
            entry = {
                "profile_id": f"prof-{day}-{seq:04d}",
                "workload_id": workload_id,
                "profile_version": (same_workload[-1]["profile_version"] if same_workload else 0) + 1,
                "created_at": created_at.isoformat(timespec="seconds"),
                "conditions": conditions,
                "profile": profile,
            }
            with open(self.path, "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
            return entry
