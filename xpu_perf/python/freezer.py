# freezer.py — pod-granularity delay actuator for causal experiments.
#
# Runs inside the pod and duty-cycles SIGSTOP/SIGCONT over the workload's
# processes, so the whole pod runs p% slower without touching its code. This is
# the actuator to use when the in-process COZ injector has nowhere to pay: a
# single serial CUDA stream bars the GPU path (delaying it would push the target
# too) and a sync-heavy loop forgives the CPU debt at every wait.
#
#   python3 freezer.py <p-file> <cmdline-substring>
#
# <p-file> holds the current slowdown percent (re-read every cycle, so a driver
# on the host can sweep p by writing the file). p=0 idles the actuator.
# For p%, each cycle runs `period` and freezes `period * p/100`.

import os
import signal
import sys
import time

PERIOD = 0.02  # 20 ms; short enough that a freeze never trips request timeouts


def targets(pattern, me):
    """Processes matching `pattern` plus their descendants.

    One container can host several services (a vLLM server and the CV server
    share a MIG slice here), so the actuator must hit one service, not the pod.
    Descendants matter because vLLM's kernels run in an EngineCore child whose
    cmdline carries no model name — matching the parent alone would freeze the
    HTTP front end while the GPU work sailed on.
    """
    roots, parent = [], {}
    for entry in os.listdir("/proc"):
        if not entry.isdigit():
            continue
        pid = int(entry)
        if pid == me or pid == 1:  # never freeze ourselves or the pod's init
            continue
        try:
            with open(f"/proc/{entry}/cmdline", "rb") as f:
                cmd = f.read().decode("utf8", "replace")
            with open(f"/proc/{entry}/comm") as f:
                comm = f.read()
            with open(f"/proc/{entry}/status") as f:
                ppid = next(int(l.split()[1]) for l in f if l.startswith("PPid:"))
        except (OSError, StopIteration):
            continue
        parent[pid] = ppid
        if pattern in cmd or pattern in comm:
            roots.append(pid)
    out = set(roots)
    for pid in parent:
        p, hops = parent.get(pid), 0
        while p and p != 1 and hops < 12:
            if p in out:
                out.add(pid)
                break
            p, hops = parent.get(p), hops + 1
    out.discard(me)
    return sorted(out)


def main():
    pfile, pattern = sys.argv[1], sys.argv[2]
    me = os.getpid()
    pids, last_scan = [], 0.0
    while True:
        try:
            p = float(open(pfile).read().strip() or 0)
        except (OSError, ValueError):
            p = 0.0
        now = time.time()
        if now - last_scan > 2.0:  # processes come and go (engine restarts)
            pids, last_scan = targets(pattern, me), now
        if p <= 0 or not pids:
            time.sleep(0.05)
            continue
        for pid in pids:
            try:
                os.kill(pid, signal.SIGSTOP)
            except OSError:
                pass
        time.sleep(PERIOD * p / 100.0)
        for pid in pids:
            try:
                os.kill(pid, signal.SIGCONT)
            except OSError:
                pass
        time.sleep(PERIOD)


if __name__ == "__main__":
    main()
