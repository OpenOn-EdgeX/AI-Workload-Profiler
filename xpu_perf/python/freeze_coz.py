# freeze_coz.py — host-side driver for pod-granularity causal profiling.
#
# Sweeps a slowdown percentage p by writing <trace-dir>/freeze.p (read by
# freezer.py inside the pod), and measures the effect on progress — the request
# counter that xpuperf_asgi's progress point maintains in <trace-dir>/progress.shm,
# shared by every process in the pod.
#
# Rounds alternate p=0 with p>0 so clock/thermal/load drift cancels between a
# measurement and its neighbours, the same rule `xpuperf coz` follows.
#
#   python3 freeze_coz.py <trace-dir> [--ps 0,20,0,40] [--round 5] [--reps 3]
#
# A p% slowdown that costs q% throughput means the pod's work is on the critical
# path by that ratio; locally, speeding it up p% would buy about q%.

import argparse
import os
import struct
import time

SLOT = 72  # char name[64] + uint64 count


def read_progress(path):
    """{name: count} from the mmap'd shared progress region."""
    try:
        with open(path, "rb") as f:
            data = f.read()
    except OSError:
        return {}
    if len(data) < 8:
        return {}
    n = struct.unpack_from("<i", data, 0)[0]
    out = {}
    for i in range(min(max(n, 0), 8)):
        off = 8 + i * SLOT
        if off + SLOT > len(data):
            break
        name = data[off:off + 64].split(b"\0")[0].decode("utf8", "replace")
        out[name] = struct.unpack_from("<Q", data, off + 64)[0]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--ps", default="0,20,0,40,0,60")
    ap.add_argument("--round", type=float, default=5.0, help="seconds per round")
    ap.add_argument("--reps", type=int, default=3, help="sweeps over the p list")
    args = ap.parse_args()

    pfile = os.path.join(args.dir, "freeze.p")
    shm = os.path.join(args.dir, "progress.shm")
    ps = [float(x) for x in args.ps.split(",") if x.strip()]

    rounds = []
    try:
        for _ in range(args.reps):
            for p in ps:
                with open(pfile, "w") as f:
                    f.write(str(p))
                time.sleep(0.3)  # let the actuator pick up the new p
                before, t0 = sum(read_progress(shm).values()), time.time()
                time.sleep(args.round)
                after, t1 = sum(read_progress(shm).values()), time.time()
                rate = (after - before) / (t1 - t0)
                rounds.append((p, rate))
                print(f"  p={p:>5.1f}%  {rate:7.2f} req/s", flush=True)
    finally:
        with open(pfile, "w") as f:
            f.write("0")

    # each p>0 round against its adjacent baselines
    print(f"\n{'slowdown':>9}  {'throughput drop':>15}  {'n':>3}")
    by_p = {}
    for i, (p, rate) in enumerate(rounds):
        if p == 0:
            continue
        near = [rounds[j][1] for j in (i - 1, i + 1)
                if 0 <= j < len(rounds) and rounds[j][0] == 0]
        if not near:
            continue
        base = sum(near) / len(near)
        if base > 0:
            by_p.setdefault(p, []).append(100.0 * (base - rate) / base)
    for p in sorted(by_p):
        v = by_p[p]
        mean = sum(v) / len(v)
        sd = (sum((x - mean) ** 2 for x in v) / len(v)) ** 0.5 if len(v) > 1 else 0.0
        print(f"{p:8.0f}%  {mean:14.2f}%  {len(v):3d}   (±{sd:.2f})")


if __name__ == "__main__":
    main()
