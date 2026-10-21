#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict

from common import PLANNER_APP


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scenario", help="PlanningScenario YAML")
    ap.add_argument("--out", help="write the full MigPlan as JSON")
    ap.add_argument("--max-iters", type=int, default=20)
    ap.add_argument("--milp-time-limit", type=float)
    args = ap.parse_args()

    sys.path.insert(0, str(PLANNER_APP))
    from planning.k8s_adapter import plan_scenario_as_migplan_status
    from scenario_loader import load_planning_scenario

    scenario = load_planning_scenario(args.scenario)
    plan = plan_scenario_as_migplan_status(
        scenario=scenario,
        max_iters=args.max_iters,
        milp_time_limit_s=args.milp_time_limit,
    )
    status = plan["status"]

    if args.out:
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump(plan, f, ensure_ascii=False, indent=2, default=str)

    print(f"scenario: {scenario.name}  phase: {status['phase']}  milp: {status.get('milp', {}).get('status')}")
    provided = defaultdict(float)
    for gpu in status["targetState"]["gpus"]:
        used = [i for i in gpu["instances"] if i.get("workload")]
        if not used:
            continue
        cells = ", ".join(f"{i['profile']}[{i['start']}-{i['end']}] {i['workload']} b{i['batch']} mu={i.get('mu', 0):.1f}"
                          for i in used)
        print(f"  gpu{gpu['gpuId']}: {cells}")
        for i in used:
            provided[i["workload"]] += float(i.get("mu", 0.0))
    for w in scenario.workloads:
        print(f"  {w.name}: target {w.target_arrival:.1f} req/s, provided {provided[w.name]:.1f} req/s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
