#!/usr/bin/env python3
"""Profiling-overhead comparison on the torch_example workload.

Measures end-to-end wall time of the same workload under:
  baseline            no profiler
  gpuperf             GPU timeline + launch callchains (CUPTI)
  gpuperf --with-perf + periodic CPU sampling (perf), merged data
  nsys                full trace (every CUDA API call + OS runtime events)

    python test/bench_overhead.py [--python PY] [--iters 2000] [--reps 3]

Caveats printed with the results: gpuperf --with-perf and nsys walls include
their post-run conversion/report step; baseline run-to-run variance bounds
how small an overhead this can resolve.
"""
import argparse
import os
import shutil
import statistics
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GPUPERF = os.path.join(REPO, "bin", "gpuperf")
EXAMPLE = os.path.join(REPO, "test", "torch_example.py")


def timed_run(cmd):
    t = time.monotonic()
    p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
    dt = time.monotonic() - t
    if p.returncode != 0:
        sys.stderr.write(p.stdout.decode(errors="replace"))
        sys.exit(f"bench: command failed ({p.returncode}): {' '.join(cmd)}")
    return dt


def dir_size(path):
    if os.path.isfile(path):
        return os.path.getsize(path)
    total = 0
    for root, _, files in os.walk(path):
        for f in files:
            total += os.path.getsize(os.path.join(root, f))
    return total


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--python", default=sys.executable,
                    help="python with torch (default: this interpreter)")
    ap.add_argument("--iters", type=int, default=2000)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--outdir", default=os.path.join(REPO, "outputs", "bench"))
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    workload = [args.python, EXAMPLE, "--iters", str(args.iters)]
    gp_data = os.path.join(args.outdir, "gpuperf.data")
    gpp_data = os.path.join(args.outdir, "gpuperf-perf.data")
    nsys_out = os.path.join(args.outdir, "nsys")

    configs = [("baseline", workload, None)]
    configs.append(("gpuperf",
                    [GPUPERF, "record", "-o", gp_data, "--"] + workload, gp_data))
    if shutil.which("perf"):
        configs.append(("gpuperf --with-perf",
                        [GPUPERF, "record", "--with-perf", "-o", gpp_data, "--"]
                        + workload, gpp_data))
    else:
        print("# perf not found — skipping gpuperf --with-perf", file=sys.stderr)
    if shutil.which("nsys"):
        configs.append(("nsys full trace",
                        ["nsys", "profile", "-o", nsys_out,
                         "--force-overwrite", "true"] + workload,
                        nsys_out + ".nsys-rep"))
    else:
        print("# nsys not found — skipping full-trace comparison", file=sys.stderr)

    print(f"# warmup (1 baseline run, not measured)", file=sys.stderr)
    timed_run(workload)

    results = []
    for name, cmd, artifact in configs:
        times = []
        for i in range(args.reps):
            print(f"# {name} run {i + 1}/{args.reps}...", file=sys.stderr)
            times.append(timed_run(cmd))
        results.append((name, times, artifact))

    base_mean = statistics.mean(results[0][1])
    base_sd = statistics.stdev(results[0][1]) if args.reps > 1 else 0.0
    print(f"\n# iters={args.iters} reps={args.reps} python={args.python}")
    print(f"# {'config':24s} {'wall(s)':>10s} {'±sd':>7s} {'overhead':>9s}  data")
    for name, times, artifact in results:
        mean = statistics.mean(times)
        sd = statistics.stdev(times) if args.reps > 1 else 0.0
        line = f"  {name:24s} {mean:10.2f} {sd:7.2f} "
        if name == "baseline":
            line += f"{'—':>9s}"
        else:
            line += f"{100.0 * (mean - base_mean) / base_mean:+8.1f}%"
        if artifact and os.path.exists(artifact):
            line += f"  {dir_size(artifact) / 1e6:.0f} MB"
        print(line)
    print(f"\n# notes:")
    print(f"# - baseline run-to-run sd {base_sd:.2f}s "
          f"({100.0 * base_sd / base_mean:.1f}%) bounds the resolvable overhead")
    print(f"# - gpuperf --with-perf wall includes post-run perf-script conversion;")
    print(f"#   nsys wall includes post-run report generation")


if __name__ == "__main__":
    main()
