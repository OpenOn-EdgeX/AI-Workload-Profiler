#!/usr/bin/env python3
"""변환 확인: profile_to_catalog.py 가 만든 카탈로그 vs SliceWise 원본 카탈로그.

SliceWise planner 가 읽는 성능 필드(profile, batch, mu, latencyMsP95)가 원본과 같아야
연세대 -> 성균관대 변환에 손실이 없다. fitMem / peakMemMb 는 연세대 그래프 분석 값이라
원본과 다른 게 정상이고, 차이를 보여만 준다.
"""
from __future__ import annotations

import argparse

from common import SLICEWISE_CATALOGS, load_yaml

# (변환 카탈로그 필드, SliceWise 원본에서 같은 값을 담은 필드들 - 앞에 있는 것부터)
PERF_FIELDS = (("mu", ("mu",)), ("latencyMsP95", ("latencyMsP95", "timeMsP95")),
               ("ttftMsP95", ("ttftMsP95",)), ("tpotMsP95", ("tpotMsP95",)))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("catalog", help="profile_to_catalog.py 출력")
    args = ap.parse_args()

    ours = load_yaml(args.catalog)
    workload = ours["metadata"]["workload"]
    original = load_yaml(SLICEWISE_CATALOGS / f"{workload}.yaml")
    key = lambda o: (str(o["profile"]), int(o["batch"]))  # noqa: E731
    theirs = {key(o): o for o in original["options"]}
    mismatches = 0
    for option in ours["options"]:
        ref = theirs.get(key(option))
        if ref is None:
            print(f"  {key(option)}: 원본에 없음")
            mismatches += 1
            continue
        for field, ref_fields in PERF_FIELDS:
            expected = next((ref[f] for f in ref_fields if ref.get(f) is not None), None)
            if expected != option.get(field):
                print(f"  {key(option)} {field}: ours {option.get(field)} != SliceWise {expected}")
                mismatches += 1
    missing = set(theirs) - {key(o) for o in ours["options"]}
    for k in sorted(missing):
        print(f"  {k}: 원본에만 있음")
    mem = [(key(o), o["peakMemMb"], theirs[key(o)].get("peakMemMb"), o["fitMem"], theirs[key(o)].get("fitMem"))
           for o in ours["options"] if key(o) in theirs]
    changed = [m for m in mem if m[3] != m[4]]
    print(f"{workload}: {len(ours['options'])} options, 성능 필드 불일치 {mismatches}, 누락 {len(missing)}; "
          f"peakMemMb 연세대 {mem[0][1]}~{mem[-1][1]} MB (SliceWise {mem[0][2]}), fitMem 바뀐 행 {len(changed)}")
    return 1 if mismatches or missing else 0


if __name__ == "__main__":
    raise SystemExit(main())
