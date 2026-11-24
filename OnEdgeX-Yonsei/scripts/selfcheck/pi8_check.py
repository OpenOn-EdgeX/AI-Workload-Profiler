#!/usr/bin/env python3
"""성능지표 8 (성능향상 프로파일링 성능 간섭) 시험 도구 — 08_Profile_Interference_Check.sh 가 부른다.

  coz      성능향상 프로파일링 기록 (xpuperf record -o <dir>) 하나로 COZ 결과 (.coz) 를 만들고 앞부분을 보여 준다
  summary  시험 디렉토리의 <part>_<off|on>_<i>.run.json (pod_workload.py run 결과) 을 모아
           조건별 평균 처리량과 성능 간섭을 낸다

확인서 시험 기준:
  처리량(회/s) = 추론 횟수 / 반복 구간 실행 시간 = 1000 / ms_per_iter
  성능 간섭(%) = (성능향상 프로파일링 ON 시 처리량 / 성능향상 프로파일링 OFF 시 처리량) x 100  (조건별 평균)
"""
from __future__ import annotations

import argparse
import glob
import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PARTS = {"gpu": "CV · GPU", "npu": "CV · NPU"}


def cmd_coz(a) -> int:
    sys.path.insert(0, str(ROOT / "src" / "profile_service"))
    from coz_request import request_coz
    rec = Path(a.recording)
    text = request_coz(rec, a.id or rec.name)
    out = Path(a.out) if a.out else rec.with_suffix(".coz")
    out.write_text(text if text.endswith("\n") else text + "\n")
    lines = text.splitlines()
    n_exp = sum(1 for x in lines if x.startswith("experiment"))
    print(f"[coz] {rec} -> {out} (experiment {n_exp} 개)")
    for x in lines[:7]:
        print("   " + x)
    return 0 if n_exp else 1


def runs_of(d: Path, part: str, cond: str) -> list[float]:
    """회차 순서대로 처리량 (회/s)."""
    files = glob.glob(str(d / f"{part}_{cond}_*.run.json"))
    files.sort(key=lambda f: int(re.search(r"_(\d+)\.run\.json$", f).group(1)))
    return [1000.0 / float(json.loads(Path(f).read_text())["ms_per_iter"]) for f in files]


def cmd_summary(a) -> int:
    d = Path(a.dir)
    rows, lines = [], []
    w = lines.append
    w(f"성능지표 8 성능향상 프로파일링 성능 간섭 — {d}")
    w("처리량(회/s) = 추론 횟수 / 반복 구간 실행 시간")
    w("성능 간섭(%) = (성능향상 프로파일링 ON 시 처리량 / 성능향상 프로파일링 OFF 시 처리량) x 100  (각 5회 평균)")
    for part, name in PARTS.items():
        off, on = runs_of(d, part, "off"), runs_of(d, part, "on")
        if not off and not on:
            continue
        fmt = lambda xs: "  ".join(f"{x:8.1f}" for x in xs)  # noqa: E731
        m_off = statistics.mean(off) if off else float("nan")
        m_on = statistics.mean(on) if on else float("nan")
        w("")
        w(f"[{name}] 처리량 (회/s)")
        w(f"  회차      {'  '.join(f'{i + 1:8d}' for i in range(max(len(off), len(on))))}       평균")
        w(f"  OFF      {fmt(off)}   {m_off:8.1f}")
        w(f"  ON       {fmt(on)}   {m_on:8.1f}")
        if off and on:
            pct = m_on / m_off * 100
            w(f"  성능 간섭 {pct:.1f} %   (= ON 평균 {m_on:.1f} / OFF 평균 {m_off:.1f} x 100)")
            rows.append({"part": part, "name": name, "off": off, "on": on, "off_mean": m_off, "on_mean": m_on,
                         "interference_pct": pct})
    text = "\n".join(lines)
    print(text)
    (d / "summary.txt").write_text(text + "\n")
    (d / "summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return 0 if rows else 1


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("coz")
    p.add_argument("recording")
    p.add_argument("-o", "--out", default="")
    p.add_argument("--id", default="")
    p = sub.add_parser("summary")
    p.add_argument("dir")
    a = ap.parse_args()
    return {"coz": cmd_coz, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
