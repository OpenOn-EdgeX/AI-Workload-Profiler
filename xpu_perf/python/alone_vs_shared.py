# ground_truth.py — validate the causal prediction with a real reallocation.
#
# The causal sweep predicts which co-located service is worth more capacity.
# This measures the ground truth directly: run each service with the other one
# almost fully stopped ("alone" = it owns the slice) and compare against both
# running together. The gap is what that service actually loses to contention,
# i.e. what it would gain from being given the resources.
#
# p=2000 means the actuator freezes 400 ms per 20 ms of run — ~95% stopped.

import struct
import subprocess
import sys
import time

L = "outputs/serving/qwen3-1.7b"
C = "outputs/serving/cv"
ROUND = float(sys.argv[1]) if len(sys.argv) > 1 else 20.0
REPS = int(sys.argv[2]) if len(sys.argv) > 2 else 3
STOP = 2000.0  # ~95% frozen


def read(shm):
    d = open(shm, "rb").read()
    n = struct.unpack_from("<i", d, 0)[0]
    return sum(struct.unpack_from("<Q", d, 8 + i * 72 + 64)[0]
               for i in range(min(max(n, 0), 8)))


def setp(d, p):
    open(f"{d}/freeze.p", "w").write(str(p))


def sample(sec):
    a, b = read(f"{L}/progress.shm"), read(f"{C}/progress.shm")
    t0 = time.time()
    time.sleep(sec)
    dt = time.time() - t0
    return ((read(f"{L}/progress.shm") - a) / dt, (read(f"{C}/progress.shm") - b) / dt)


conds = [("together", 0, 0), ("llm_alone", 0, STOP), ("cv_alone", STOP, 0)]
res = {name: [] for name, _, _ in conds}
try:
    for _ in range(REPS):
        for name, pl, pc in conds:
            setp(L, pl)
            setp(C, pc)
            time.sleep(1.0)  # let the actuator settle and in-flight work drain
            l, c = sample(ROUND)
            res[name].append((l, c))
            print(f"  {name:>10}: llm={l:6.2f}/s  cv={c:6.2f}/s", flush=True)
finally:
    setp(L, 0)
    setp(C, 0)

mean = {k: (sum(x[0] for x in v) / len(v), sum(x[1] for x in v) / len(v))
        for k, v in res.items()}
print(f"\n{'조건':>12}  {'llm req/s':>10}  {'cv req/s':>9}")
for k in ("together", "llm_alone", "cv_alone"):
    print(f"{k:>12}  {mean[k][0]:10.2f}  {mean[k][1]:9.2f}")

tl, tc = mean["together"]
al = mean["llm_alone"][0]
ac = mean["cv_alone"][1]
print(f"\nLLM이 슬라이스를 독점하면: {tl:.2f} → {al:.2f} req/s "
      f"({100 * (al - tl) / tl:+.1f}%)  ← CV와의 경합으로 잃던 몫")
print(f"CV가 슬라이스를 독점하면 : {tc:.2f} → {ac:.2f} req/s "
      f"({100 * (ac - tc) / tc:+.1f}%)  ← LLM과의 경합으로 잃던 몫")
