# service_coz.py — service-granularity causal profiling for co-located services.
#
# Several services share one GPU (here: a vLLM server and a CV server on the
# same MIG slice). The question is which of them to give resources to. This
# sweeps a slowdown p over ONE service at a time — freezer.py inside the pod
# duty-cycles SIGSTOP/SIGCONT over that service's process tree — and measures
# what it does to every service's throughput.
#
#   python3 service_coz.py --svc llm:<dir>:<pattern> --svc cv:<dir>:<pattern> \
#       [--ps 0,30,0,60] [--round 6] [--reps 3]
#
# Reading the result: if slowing service X costs the system more than slowing
# service Y by the same amount, X is the one on the critical path — give X the
# resources. Rounds alternate p=0 with p>0 so drift cancels against neighbours.

import argparse
import os
import struct
import time

SLOT = 72  # char name[64] + uint64 count, matching SharedProgress in gpuperf_coz.cpp


def read_progress(path):
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return 0
    if len(data) < 8:
        return 0
    n = struct.unpack_from("<i", data, 0)[0]
    total = 0
    for i in range(min(max(n, 0), 8)):
        off = 8 + i * SLOT
        if off + SLOT <= len(data):
            total += struct.unpack_from("<Q", data, off + 64)[0]
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--svc", action="append", required=True,
                    metavar="NAME:TRACE_DIR:PATTERN")
    ap.add_argument("--ps", default="0,30,0,60")
    ap.add_argument("--round", type=float, default=6.0)
    ap.add_argument("--reps", type=int, default=3)
    args = ap.parse_args()

    svcs = []
    for spec in args.svc:
        name, d, pattern = spec.split(":", 2)
        svcs.append({"name": name, "dir": d, "pattern": pattern,
                     "pfile": os.path.join(d, "freeze.p"),
                     "shm": os.path.join(d, "progress.shm")})
    ps = [float(x) for x in args.ps.split(",") if x.strip()]

    def set_p(target, p):
        for s in svcs:
            with open(s["pfile"], "w") as f:
                f.write(str(p if s is target else 0.0))

    def sample():
        before = {s["name"]: read_progress(s["shm"]) for s in svcs}
        t0 = time.time()
        time.sleep(args.round)
        t1 = time.time()
        return {s["name"]: (read_progress(s["shm"]) - before[s["name"]]) / (t1 - t0)
                for s in svcs}

    rows = []  # (target_name, p, {svc: rate})
    try:
        for target in svcs:
            print(f"\n=== 타깃: {target['name']} 를 느리게")
            for _ in range(args.reps):
                for p in ps:
                    set_p(target, p)
                    time.sleep(0.4)  # let the actuator pick up the new p
                    rates = sample()
                    rows.append((target["name"], p, rates))
                    print("  p={:>5.1f}%  ".format(p)
                          + "  ".join(f"{k}={v:7.2f}/s" for k, v in rates.items()),
                          flush=True)
    finally:
        set_p(None, 0.0)

    # Normalized system score: each service's rate relative to baseline, averaged.
    # Raw sums would be meaningless here — CV serves ~100x more requests/s than
    # the LLM, so a sum measures only CV.
    print(f"\n{'target':>8} {'slowdown':>9}  " +
          "  ".join(f"{s['name']+' drop':>12}" for s in svcs) + "   system")
    for target in svcs:
        for p in [x for x in ps if x > 0]:
            drops = {s["name"]: [] for s in svcs}
            for i, (tn, rp, rates) in enumerate(rows):
                if tn != target["name"] or rp != p:
                    continue
                near = [r for j, (t2, p2, r) in enumerate(rows)
                        if t2 == tn and p2 == 0 and abs(j - i) == 1]
                if not near:
                    continue
                for s in svcs:
                    b = sum(r[s["name"]] for r in near) / len(near)
                    if b > 0:
                        drops[s["name"]].append(100.0 * (b - rates[s["name"]]) / b)
            if not any(drops.values()):
                continue
            means = {k: (sum(v) / len(v) if v else float("nan")) for k, v in drops.items()}
            system = sum(m for m in means.values() if m == m) / len(means)
            print(f"{target['name']:>8} {p:8.0f}%  " +
                  "  ".join(f"{means[s['name']]:11.2f}%" for s in svcs) +
                  f"   {system:6.2f}%")


if __name__ == "__main__":
    main()
