#!/usr/bin/env python3
"""xpuperf — perf-style sampling profiler for CPU, GPU and NPU.

Records every kernel/memcpy executed on the GPU together with the CPU callchain
that launched it (via the libxpuperf.so LD_PRELOAD tracer), then projects the
GPU timeline into periodic samples exactly like `perf record -c <period>` does
for CPU time. Each sample's stack is:

    main -> ... -> user_code() -> cudaLaunchKernel -> [GPU] my_kernel

Usage (data defaults to outputs/xpuperf.data):
    xpuperf record [--with-perf] [-o outputs/xpuperf.data] -- <cmd> [args...]
    xpuperf report [-i DATA] [-c PERIOD_NS] [--min-pct P] [--idle]
    xpuperf script [-i DATA] [-c PERIOD_NS] [--limit N]
    xpuperf folded [-i DATA] [-o out.folded] [--idle]
    xpuperf flamegraph [-i DATA] [-o outputs/gpu_flame.svg] [--idle]
    xpuperf view [-i DATA] [-p 8123] [-o view.html]
"""

import argparse
import bisect
import glob
import json
import math
import os
import re
import shutil
import struct
import subprocess
import sys
import bisect
from collections import defaultdict

# realpath, not abspath: the CLI is usually run through a symlink on PATH
# (~/.local/bin/xpuperf), and lib/libxpuperf.so must resolve to the real repo.
REPO = os.path.dirname(os.path.dirname(os.path.realpath(__file__)))
PRELOAD_LIB = os.path.join(REPO, "lib", "libxpuperf.so")
DEFAULT_PERIOD = 1_000_000  # 1ms of GPU time per sample, like -c 1000000 w/ task-clock
DEFAULT_DATA = os.path.join("outputs", "xpuperf.data")


def ensure_parent(path):
    parent = os.path.dirname(os.path.abspath(path))
    os.makedirs(parent, exist_ok=True)

# modules whose frames are profiler/driver plumbing, not user callchain
SKIP_MODULES = ("libxpuperf", "libcupti", "libcuda.so", "libcudart", "libnvperf")

KIND_NAMES = {0: "kernel", 1: "memcpy", 2: "memset"}

# NPU records (xpuperf npu-import) share the CUDA record format; their device
# ids start here, so one device id names one GPU or one NPU chip
NPU_DEVICE_BASE = 1000


def is_npu(d):
    return d >= NPU_DEVICE_BASE


def dev_name(d):   # "GPU0" / "NPU0"
    return f"NPU{d - NPU_DEVICE_BASE}" if is_npu(d) else f"GPU{d}"


def dev_title(d):  # "GPU 0" / "NPU 0"
    return f"NPU {d - NPU_DEVICE_BASE}" if is_npu(d) else f"GPU {d}"


def dev_tag(d, what):  # "G-k" / "N-k"
    return ("N-" if is_npu(d) else "G-") + what


def process_count(prof):
    """npu-import's pseudo-process (npu<pid>) is the same process as <pid>."""
    return sum(1 for m in prof.metas if m.get("npu") is not True)


# ---------------------------------------------------------------- data loading

class Profile:
    def __init__(self):
        self.records = []   # dicts: c,k,n,d,s,b,e,z + 'names'/'stacks' resolved refs
        self.stacks = []    # stackId -> list of frame dicts (innermost first)
        self.names = []     # nameId -> str
        self.corr = {}      # (pid, corrId) -> (stackId, apiNameId)
        self.metas = []
        self.marks = []     # (cupti_ts, name, pid) from xpuperf_mark()


def resolve_input(indir):
    """Allow a bare trace name from any cwd: `-i qwen3-1.7b` finds
    <repo>/outputs/serving/qwen3-1.7b (where the k8s serving pods write)."""
    if os.path.isdir(indir):
        return indir
    cand = os.path.join(REPO, "outputs", "serving", indir)
    return cand if os.path.isdir(cand) else indir


def load(indir):
    indir = resolve_input(indir)
    prof = Profile()
    metas = sorted(glob.glob(os.path.join(indir, "*.meta.json")))
    if not metas:
        sys.exit(f"xpuperf: no *.meta.json in {indir!r} — did the traced program "
                 f"run any CUDA work? (run `xpuperf record -- <cmd>` first)")
    for metapath in metas:
        pid = os.path.basename(metapath).split(".")[0]
        prefix = os.path.join(indir, pid + ".")
        if not all(os.path.exists(prefix + s)
                   for s in ("names.jsonl", "stacks.jsonl", "corr2stack.txt",
                             "records.jsonl")):
            print(f"xpuperf: skipping incomplete data for pid {pid}", file=sys.stderr)
            continue
        with open(metapath) as f:
            prof.metas.append(json.load(f))

        name_off = len(prof.names)
        with open(prefix + "names.jsonl") as f:
            for line in f:
                prof.names.append(json.loads(line)["name"])

        stack_off = len(prof.stacks)
        with open(prefix + "stacks.jsonl") as f:
            for line in f:
                try:
                    prof.stacks.append(json.loads(line)["frames"])
                except json.JSONDecodeError:
                    continue

        # CPython 3.12's perf trampoline puts each Python frame in an anonymous
        # executable mapping, so dladdr in the tracer cannot name it and the
        # frame lands here with sym=None. The interpreter writes the names to
        # /tmp/perf-<pid>.map for perf's benefit; record copies it in, and the
        # same table resolves our own backtrace.
        if os.path.exists(os.path.join(indir, "perf.map")):
            load_perf_map(os.path.join(indir, "perf.map"),
                          prof.stacks[stack_off:])

        with open(prefix + "corr2stack.txt") as f:
            for line in f:
                parts = line.split()
                c, s, a = parts[0], parts[1], parts[2]
                # launch timestamp column exists in traces from newer tracers
                ts = int(parts[3]) if len(parts) > 3 else None
                prof.corr[(pid, int(c))] = (int(s) + stack_off, int(a) + name_off, ts)

        rec_start = len(prof.records)
        with open(prefix + "records.jsonl") as f:
            for line in f:
                try:  # the tracer appends live; the last line can be partial
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                r["pid"] = pid
                r["n"] += name_off
                prof.records.append(r)

        if os.path.exists(prefix + "marks.jsonl"):
            with open(prefix + "marks.jsonl") as f:
                for line in f:
                    m = json.loads(line)
                    prof.marks.append((m["t"], m["m"], pid))

        # A sample-mode trace (cb_tick_us) had its launch callbacks on once per
        # tick, so a kernel launched between ticks has no corr2stack entry. It is
        # charged to the launch of the same kernel sampled last before it (else
        # first after it, else to any launch sampled before it), as perf charges
        # a tick's time to the stack it caught. A kernel's launch sites are few --
        # the launch-site cache keys on the kernel too -- while the launch sampled
        # just before it is, at ~100 launches a tick, as often a different op.
        # Its launch time is unknown.
        if prof.metas[-1].get("cb_tick_us", 0) > 0:
            by_name = defaultdict(list)
            for r in prof.records[rec_start:]:
                e = prof.corr.get((pid, r["c"]))
                if e is not None:
                    by_name[r["n"]].append((r["c"], e))
            for v in by_name.values():
                v.sort(key=lambda h: h[0])
            keys = {n: [c for c, _ in v] for n, v in by_name.items()}
            any_hits = sorted((c, e) for (p, c), e in prof.corr.items() if p == pid)
            any_keys = [c for c, _ in any_hits]
            carried = []
            for r in prof.records[rec_start:]:
                if (pid, r["c"]) in prof.corr:
                    continue
                if r["n"] in by_name:
                    v = by_name[r["n"]]
                    i = bisect.bisect_right(keys[r["n"]], r["c"])
                    e = v[i - 1][1] if i > 0 else v[i][1]
                else:
                    i = bisect.bisect_right(any_keys, r["c"]) - 1
                    if i < 0:
                        continue
                    e = any_hits[i][1]
                carried.append((r["c"], (e[0], e[1], None)))
            for c, e in carried:
                prof.corr[(pid, c)] = e
    prof.records.sort(key=lambda r: r["b"])
    prof.marks.sort()
    return prof


# --------------------------------------------------------------- symbolization

def elf_is_dyn(path, _cache={}):
    if path not in _cache:
        try:
            with open(path, "rb") as f:
                hdr = f.read(18)
            _cache[path] = (len(hdr) == 18 and hdr[:4] == b"\x7fELF"
                            and struct.unpack("<H", hdr[16:18])[0] == 3)  # ET_DYN
        except OSError:
            _cache[path] = True
    return _cache[path]


def symbolize(prof):
    """Fill frame['sym'] (addr2line fallback) and frame['loc'] (file:line)."""
    if not shutil.which("addr2line"):
        return
    want = defaultdict(set)  # mod -> set of lookup addrs
    for frames in prof.stacks:
        for fr in frames:
            mod = fr.get("mod")
            if not mod or not os.path.exists(mod):
                continue
            # frames hold return addresses; look up addr-1 to land in the call.
            # Query even sym-resolved frames: dladdr gives no file:line.
            addr = int(fr["off"] if elf_is_dyn(mod) else fr["ip"], 16) - 1
            want[mod].add(addr)
    resolved = {}
    for mod, addrs in want.items():
        addrs = sorted(addrs)
        try:
            out = subprocess.run(
                ["addr2line", "-f", "-C", "-e", mod] + [hex(a) for a in addrs],
                capture_output=True, text=True, timeout=120).stdout.splitlines()
        except Exception:
            continue
        for a, i in zip(addrs, range(0, len(out), 2)):
            func = out[i].strip()
            loc = out[i + 1].strip() if i + 1 < len(out) else "??"
            path, _, lineno = loc.rpartition(":")
            if not path or path.startswith("??") or lineno in ("?", "0", ""):
                loc = None
            else:  # /path/to/file.cu:42 -> file.cu:42
                loc = f"{os.path.basename(path)}:{lineno}"
            resolved[(mod, a)] = (func if func and func != "??" else None, loc)
    for frames in prof.stacks:
        for fr in frames:
            mod = fr.get("mod")
            if not mod:
                continue
            addr = int(fr["off"] if elf_is_dyn(mod) else fr["ip"], 16) - 1
            func, loc = resolved.get((mod, addr), (None, None))
            if func and not fr.get("sym"):
                fr["sym"] = func
            if loc:
                fr["loc"] = loc


def load_perf_map(path, stacks):
    """Resolve sym=None frames against a perf JIT map, in place.

    The map is `<hex start> <hex size> <name>` per line; CPython writes names of
    the form `py::<func>:<file>`, which are shortened here to the same shape the
    interpreted frames get from the tracer's own capture."""
    ranges = []
    with open(path) as f:
        for line in f:
            parts = line.split(None, 2)
            if len(parts) < 3:
                continue
            try:
                start, size = int(parts[0], 16), int(parts[1], 16)
            except ValueError:
                continue
            name = parts[2].strip()
            m = re.match(r"py::(.+?):(.*)", name)
            if m:
                name, loc = m.group(1), m.group(2)
            else:
                loc = None
            ranges.append((start, start + size, name, loc))
    if not ranges:
        return 0
    ranges.sort()
    starts = [r[0] for r in ranges]
    hits = 0
    for frames in stacks:
        for fr in frames:
            if fr.get("sym") or not fr.get("ip"):
                continue
            try:
                ip = int(fr["ip"], 16)
            except (ValueError, TypeError):
                continue
            i = bisect.bisect_right(starts, ip) - 1
            if i >= 0 and ranges[i][0] <= ip < ranges[i][1]:
                fr["sym"] = ranges[i][2]
                fr["python"] = True
                if ranges[i][3]:
                    fr["loc"] = os.path.basename(ranges[i][3])
                hits += 1
    return hits


def frame_label(fr, show_loc=False):
    if fr.get("sym"):
        label = fr["sym"]
    else:
        mod = os.path.basename(fr.get("mod") or "") or "?"
        label = f"{mod}+{fr.get('off', '?')}"
    if show_loc and fr.get("loc"):
        label += f"  ({fr['loc']})"
    return label


def build_frames(prof, rec, full_names=False, show_loc=False):
    """Root->leaf frame dicts {l: label, m: module, t: tag}.

    Tags follow perf's symbol-class convention, with GPU subclasses:
      [.] native userspace   [py] Python frame
      [G-k] GPU kernel       [G-io] GPU memcpy/memset   [G-idle] idle gap
    """
    key = (rec["pid"], rec["c"])
    leaf_name = prof.names[rec["n"]]
    if not full_names and len(leaf_name) > 120:
        leaf_name = leaf_name[:117] + "..."
    leaf = {"l": ("[NPU] " if is_npu(rec["d"]) else "[GPU] ") + leaf_name,
            "m": dev_name(rec["d"]), "t": dev_tag(rec["d"], "k" if rec["k"] == 0 else "io")}
    if key not in prof.corr:
        return [{"l": "[unknown launch site]", "m": "?", "t": "."}, leaf]
    stack_id, api_id, _ = prof.corr[key]
    frames = prof.stacks[stack_id]
    py_frames = [fr for fr in frames if fr.get("python")]
    native_frames = [fr for fr in frames if not fr.get("python") and
                     not any(m in os.path.basename(fr.get("mod") or "")
                             for m in SKIP_MODULES)]
    out = [{"l": frame_label(fr, show_loc),
            "m": os.path.basename(fr.get("mod") or "") or "?", "t": "."}
           for fr in reversed(native_frames)]
    py_out = [{"l": frame_label(fr, show_loc), "m": "python", "t": "py"}
              for fr in reversed(py_frames)]
    if py_out:
        # The native unwind contains CPython's evaluator but cannot describe
        # interpreted frames. Insert the Python chain at the transition from
        # the evaluator to the native PyTorch operator implementation.
        insert_at = 0
        for i, fr in enumerate(out):
            if ("PyEval_EvalFrame" in fr["l"] or "_PyFunction_Vectorcall" in fr["l"]
                    or "PyEval_EvalCode" in fr["l"]):
                insert_at = i + 1
        out[insert_at:insert_at] = py_out
    out.append({"l": prof.names[api_id],
                "m": "npu-api" if is_npu(rec["d"]) else "cuda-api", "t": "."})
    out.append(leaf)
    return out


def build_stack(prof, rec, full_names=False, show_loc=False):
    """Return root->leaf list of frame labels for one GPU record."""
    return [f["l"] for f in build_frames(prof, rec, full_names, show_loc)]


# ------------------------------------------------------------------- timeline

def device_windows(prof):
    """dev -> (wall_window_ns, busy_union_ns) from merged record intervals."""
    per_dev = defaultdict(list)
    for r in prof.records:
        per_dev[r["d"]].append((r["b"], r["e"]))
    out = {}
    for dev, iv in per_dev.items():
        iv.sort()
        busy, cur_b, cur_e = 0, iv[0][0], iv[0][1]
        for b, e in iv[1:]:
            if b <= cur_e:
                cur_e = max(cur_e, e)
            else:
                busy += cur_e - cur_b
                cur_b, cur_e = b, e
        busy += cur_e - cur_b
        out[dev] = (iv[-1][1] - iv[0][0], busy)
    return out


def weighted_samples(prof, period, idle=False, full_names=False, show_loc=False,
                     by_request=False):
    """Yield (stack_tuple, weight, dur_ns) per GPU record; weight = dur/period.

    A flamegraph merges identical stacks, so N iterations of one code path
    collapse into a single column whose width is their sum. by_request
    prefixes each stack with the request window the record fell in, so the
    iterations stand side by side instead — the same data, split by request
    rather than by code path."""
    wins = request_windows(prof) if by_request else None
    for r in prof.records:
        dur = r["e"] - r["b"]
        if dur <= 0:
            continue
        stack = build_stack(prof, r, full_names, show_loc)
        if wins is not None:
            hit = [w for w in wins if r["e"] > w["b"] and r["b"] < w["e"]]
            tag = (f"[req {hit[0]['id']}] {hit[0]['label']}".rstrip()
                   if hit else "[no request]")
            stack = [tag] + stack
        yield tuple(stack), dur / period, dur
    if idle:
        for dev, (wall, busy) in device_windows(prof).items():
            gap = wall - busy
            if gap > 0:
                yield (f"[{dev_title(dev)} idle]",), gap / period, gap


# ------------------------------------------------- per-request attribution
#
# xpuperf_mark("req:<id>:B[:label]") / xpuperf_mark("req:<id>:E") pairs define
# request windows on the CUPTI clock (global across processes, so marks from an
# API-server process join cleanly with GPU records from its engine subprocess —
# vLLM's APIServer/EngineCore split). GPU records are attributed to every window
# they overlap:
#   gpu_window = sum of record∩window     (double-counts under batching)
#   gpu_share  = each overlap segment split evenly among concurrently
#                open windows             (sums to total GPU time; fair share)
# Caveat: with continuous batching one kernel genuinely serves many requests;
# "share" is an even split, not a per-token cost model.

def request_windows(prof):
    """[{id, pid, b, e, label}] sorted by begin ts; unclosed windows end at the
    last GPU record."""
    open_, wins = {}, []
    for t, name, pid in prof.marks:
        if not name.startswith("req:"):
            continue
        parts = name.split(":", 3)
        if len(parts) < 3:
            continue
        rid, kind = parts[1], parts[2]
        label = parts[3] if len(parts) > 3 else ""
        if kind == "B":
            open_[(pid, rid)] = {"id": rid, "pid": pid, "b": t, "e": None,
                                 "label": label}
        elif kind == "E":
            w = open_.pop((pid, rid), None)
            if w:
                w["e"] = t
                wins.append(w)
    if open_:
        last = max((r["e"] for r in prof.records), default=0)
        for w in open_.values():
            if last > w["b"]:
                w["e"] = last
                w["label"] = (w["label"] + " " if w["label"] else "") + "(unclosed)"
                wins.append(w)
    wins.sort(key=lambda w: w["b"])
    return wins


def gpu_by_request(prof, wins):
    """(pid,id) -> {window_ns, share_ns, kernels: name->share_ns, launches}."""
    stats = {(w["pid"], w["id"]): {"window_ns": 0.0, "share_ns": 0.0,
                                   "kernels": defaultdict(float), "launches": 0}
             for w in wins}
    starts = [w["b"] for w in wins]
    for r in prof.records:
        if r["e"] <= r["b"]:
            continue
        cand = [w for w in wins[:bisect.bisect_right(starts, r["e"])]
                if w["e"] > r["b"]]
        if not cand:
            continue
        name = prof.names[r["n"]]
        for w in cand:
            st = stats[(w["pid"], w["id"])]
            st["window_ns"] += min(r["e"], w["e"]) - max(r["b"], w["b"])
            st["launches"] += 1
        # fair-share: split the record at window boundaries, divide each
        # segment among the windows open during it
        bounds = sorted({r["b"], r["e"]}
                        | {max(r["b"], w["b"]) for w in cand}
                        | {min(r["e"], w["e"]) for w in cand})
        for lo, hi in zip(bounds, bounds[1:]):
            if hi <= lo:
                continue
            act = [w for w in cand if w["b"] <= lo and w["e"] >= hi]
            if not act:
                continue
            piece = (hi - lo) / len(act)
            for w in act:
                st = stats[(w["pid"], w["id"])]
                st["share_ns"] += piece
                st["kernels"][name] += piece
    return stats


def filter_to_request(prof, rid):
    """Keep only GPU records overlapping request `rid`'s window(s)."""
    wins = [w for w in request_windows(prof) if w["id"] == rid]
    if not wins:
        sys.exit(f"xpuperf: request {rid!r} not found "
                 f"(try `xpuperf requests` to list them)")
    prof.records = [r for r in prof.records
                    if any(r["e"] > w["b"] and r["b"] < w["e"] for w in wins)]


def cmd_requests(args):
    prof = load(args.input)
    wins = request_windows(prof)
    if not wins:
        sys.exit("xpuperf: no request marks in the trace — instrument the app "
                 "with xpuperf_mark(\"req:<id>:B\")/(\"...:E\") "
                 "(HTTP servers: python/xpuperf_asgi.py middleware)")
    stats = gpu_by_request(prof, wins)
    total_gpu = sum(max(r["e"] - r["b"], 0) for r in prof.records)
    attributed = sum(st["share_ns"] for st in stats.values())
    t0 = wins[0]["b"]

    print(f"# {len(wins)} requests, GPU time attributed "
          f"{attributed / 1e6:.2f} / {total_gpu / 1e6:.2f} ms "
          f"({100.0 * attributed / total_gpu if total_gpu else 0:.1f}% — "
          f"rest ran outside request windows)")
    print(f"# {'id':>8}  {'start(s)':>9}  {'wall(ms)':>9}  {'gpu-share':>9}  "
          f"{'gpu-window':>10}  {'launches':>8}  label")
    rows = wins
    if args.sort == "gpu":
        rows = sorted(wins, key=lambda w: -stats[(w['pid'], w['id'])]["share_ns"])
    for w in rows[:args.top]:
        st = stats[(w["pid"], w["id"])]
        print(f"  {w['id']:>8}  {(w['b'] - t0) / 1e9:9.3f}  "
              f"{(w['e'] - w['b']) / 1e6:9.2f}  {st['share_ns'] / 1e6:9.2f}  "
              f"{st['window_ns'] / 1e6:10.2f}  {st['launches']:8d}  {w['label']}")
        if args.kernels:
            top = sorted(st["kernels"].items(), key=lambda kv: -kv[1])
            for name, ns in top[:args.kernels]:
                if len(name) > 100:
                    name = name[:97] + "..."
                pct = 100.0 * ns / st["share_ns"] if st["share_ns"] else 0
                print(f"           {pct:5.1f}%  {ns / 1e6:9.2f} ms  {name}")
    if len(rows) > args.top:
        print(f"# ... {len(rows) - args.top} more (--top)")


# --------------------------------------------------------- what-if (COZ-style)

def launch_ts_of(prof, rec):
    ent = prof.corr.get((rec["pid"], rec["c"]))
    return ent[2] if ent else None


def replay(prof, scale_fn):
    """Reschedule the recorded timeline with per-record duration scaling.

    Constraint model per (pid, device, stream), records in FIFO order:
      new_start = max(prev_new_end, launch_ts) + delta
    where delta is the record's original unexplained delay
      delta = orig_start - max(prev_orig_end, launch_ts)
    i.e. queue-bound records follow the (possibly shortened) stream chain,
    launch-bound records stay pinned to their CPU launch time, and residual
    delays (launch latency, sync waits) are preserved as-is. With scale=1 this
    reproduces the measured timeline exactly. Cross-stream event dependencies
    are not modeled. Returns the replayed makespan in ns.
    """
    streams = defaultdict(list)
    for r in prof.records:
        streams[(r["pid"], r["d"], r["s"])].append(r)
    orig_min = min(r["b"] for r in prof.records)
    span_end = 0
    for rs in streams.values():
        rs.sort(key=lambda r: r["b"])
        prev_orig = prev_new = None
        for r in rs:
            dur = (r["e"] - r["b"]) * scale_fn(r)
            lts = launch_ts_of(prof, r)
            bounds = [x for x in (prev_orig, lts) if x is not None]
            ob = max(bounds) if bounds else r["b"]
            delta = max(0, r["b"] - ob)
            nbounds = [x for x in (prev_new, lts) if x is not None]
            nb = max(nbounds) if nbounds else r["b"]
            ns = nb + delta
            ne = ns + dur
            prev_orig, prev_new = r["e"], ne
            span_end = max(span_end, ne)
    return span_end - orig_min


def whatif_targets(prof):
    """Enumerate (label, match_fn, gpu_ns) for kernels, streams and GPUs."""
    by_name, by_stream, by_gpu = (defaultdict(int) for _ in range(3))
    for r in prof.records:
        dur = r["e"] - r["b"]
        by_name[r["n"]] += dur
        by_stream[(r["d"], r["s"])] += dur
        by_gpu[r["d"]] += dur
    out = []
    for nid, ns in by_name.items():
        out.append(("kernel: " + prof.names[nid],
                    lambda r, nid=nid: r["n"] == nid, ns, "kernel"))
    for (d, s), ns in by_stream.items():
        out.append((f"stream: dev{d} stream{s}",
                    lambda r, d=d, s=s: r["d"] == d and r["s"] == s, ns, "stream"))
    for d, ns in by_gpu.items():
        out.append((f"gpu: dev{d}", lambda r, d=d: r["d"] == d, ns, "gpu"))
    return out


def parse_target(prof, spec):
    kind, _, rest = spec.partition(":")
    if kind == "kernel" and rest:
        ids = {i for i, n in enumerate(prof.names) if rest in n}
        used = ids & {r["n"] for r in prof.records}
        if not used:
            sys.exit(f"xpuperf: no GPU records match kernel substring {rest!r}")
        return f"kernel: {rest!r} ({len(used)} name(s))", lambda r: r["n"] in ids
    if kind == "stream" and rest:
        d, s = (int(x) for x in rest.split(":"))
        return f"stream: dev{d} stream{s}", lambda r: r["d"] == d and r["s"] == s
    if kind == "gpu" and rest:
        d = int(rest)
        return f"gpu: dev{d}", lambda r: r["d"] == d
    if kind == "kernels" and rest:
        # every kernel on the device, copies excluded (what a bigger GPU speeds up)
        d = int(rest)
        return f"kernels: dev{d}", lambda r: r["d"] == d and r["k"] == 0
    sys.exit("xpuperf: --target must be kernel:<substr> | stream:<dev>:<id> | gpu:<dev> | kernels:<dev>")


def cmd_whatif(args):
    prof = load(args.input)
    # The replay runs each stream in order. An RNGD PE group is not a stream:
    # its DMA engines and tensor units overlap (up to 6 DMAs at once), so
    # replaying NPU ops in order would invent a timeline that never happened.
    npu = sum(1 for r in prof.records if is_npu(r["d"]))
    if npu:
        prof.records = [r for r in prof.records if not is_npu(r["d"])]
        print(f"# note: {npu} NPU records left out — whatif replays in-order "
              "streams, and RNGD DMA/compute engines run concurrently", file=sys.stderr)
    if not prof.records:
        sys.exit("xpuperf: no GPU activity recorded")
    if any(launch_ts_of(prof, r) is None for r in prof.records[:100]):
        print("# note: trace has no launch timestamps (old tracer) — CPU-side "
              "constraints approximated by preserving all gaps\n", file=sys.stderr)
    baseline = replay(prof, lambda r: 1.0)
    total_gpu = sum(r["e"] - r["b"] for r in prof.records)
    measured = (max(r["e"] for r in prof.records)
                - min(r["b"] for r in prof.records))

    def experiment(match, pct):
        scale = 1.0 - pct / 100.0
        span = replay(prof, lambda r: scale if match(r) else 1.0)
        return 100.0 * (baseline - span) / baseline

    print(f"# xpuperf whatif — baseline replay span {baseline / 1e6:.2f} ms "
          f"(measured {measured / 1e6:.2f} ms), GPU time {total_gpu / 1e6:.2f} ms")

    if args.target:
        label, match = parse_target(prof, args.target)
        pcts = [float(x) for x in args.speedups.split(",")]
        print(f"# target {label} — COZ-style virtual speedup curve\n")
        print("# virtual speedup   program speedup")
        for pct in pcts:
            print(f"  {pct:14.0f}%   {experiment(match, pct):+14.2f}%")
        return

    # ranking mode: fixed virtual speedup applied to each target independently
    pct = args.speedup
    print(f"# virtual speedup {pct:.0f}% applied to each target independently\n")
    targets = whatif_targets(prof)
    kernels = sorted((t for t in targets if t[3] == "kernel"), key=lambda t: -t[2])
    rest = sorted((t for t in targets if t[3] != "kernel"), key=lambda t: -t[2])
    print(f"# {'program-speedup':>15}  {'gpu-time%':>9}  target")
    for label, match, ns, kind in kernels[:args.top] + rest:
        if len(label) > 110:
            label = label[:107] + "..."
        print(f"  {experiment(match, pct):+14.2f}%  {100.0 * ns / total_gpu:8.2f}%  {label}")


# ------------------------------------------------------- online COZ reporting

def cmd_coz(args):
    rounds = []
    for path in sorted(glob.glob(os.path.join(args.input, "*.coz.jsonl"))):
        with open(path) as f:
            for line in f:
                r = json.loads(line)
                r["prog"] = sum(r.get("progress", {}).values())
                if r["prog"] > 0 and r["dur"] > 0:
                    rounds.append(r)
    if not rounds:
        sys.exit(f"xpuperf: no experiment rounds with progress in {args.input!r} — "
                 "run under XPUPERF_COZ with XPUPERF_PROGRESS() in the app")

    target = rounds[0]["target"]
    nbase = sum(1 for r in rounds if r["p"] == 0)
    nexp = len(rounds) - nbase
    if not nbase or not nexp:
        sys.exit("xpuperf: need both baseline (p=0) and experiment rounds")

    # COZ math per round: measured period minus the per-progress delay that was
    # injected equals the period of the virtual (target-sped) world. Compare
    # against ADJACENT baseline rounds so clock/thermal drift cancels out.
    by_p = defaultdict(list)
    for i, r in enumerate(rounds):
        if r["p"] == 0:
            continue
        neighbors = []
        for j in (i - 1, i + 1):
            if 0 <= j < len(rounds) and rounds[j]["p"] == 0:
                neighbors.append(rounds[j]["dur"] / rounds[j]["prog"])
        if not neighbors:
            continue
        base_period = sum(neighbors) / len(neighbors)
        period = r["dur"] / r["prog"]
        delay_pp = (r["p"] / 100.0) * r["tbusy"] / r["prog"]
        speedup = 100.0 * (base_period - (period - delay_pp)) / base_period
        by_p[r["p"]].append(speedup)

    base_period = (sum(r["dur"] for r in rounds if r["p"] == 0)
                   / sum(r["prog"] for r in rounds if r["p"] == 0))
    n_iters = sum(r["prog"] for r in rounds)
    print(f"# xpuperf coz — online causal profiling, target {target}")
    print(f"# {nbase} baseline + {nexp} experiment rounds, "
          f"{n_iters} progress hits, mean baseline period {base_period / 1e3:.1f} us")
    print(f"\n# virtual speedup   program speedup (measured)")
    for p in sorted(by_p):
        v = by_p[p]
        mean = sum(v) / len(v)
        sd = (sum((x - mean) ** 2 for x in v) / len(v)) ** 0.5
        print(f"  {p:14.0f}%   {mean:+13.2f}%  (±{sd:.2f}, n={len(v)})")


# ------------------------------------------------------------------- commands

def convert_perf_data(perf_data, outdir):
    """perf script -> <outdir>/cpu_samples.jsonl ({t,p,tid,c,f:[{s,m}...] leaf-first})."""
    try:
        out = subprocess.run(
            ["perf", "script", "-i", perf_data, "--ns",
             "-F", "comm,pid,tid,time,ip,sym,dso"],
            capture_output=True, text=True, timeout=600)
    except Exception as e:
        print(f"[xpuperf] perf script failed: {e}", file=sys.stderr)
        return 0
    if out.returncode != 0:
        print(f"[xpuperf] perf script failed: {out.stderr.strip()}", file=sys.stderr)
        return 0
    head = re.compile(r"^(\S+)\s+(\d+)/(\d+)\s+(\d+)\.(\d+):")
    frame = re.compile(r"^\s+([0-9a-f]+)\s+(.*?)(?:\s+\((.*)\))?$")
    nsamples = 0
    with open(os.path.join(outdir, "cpu_samples.jsonl"), "w") as f:
        cur = None
        for line in out.stdout.splitlines() + [""]:
            m = head.match(line)
            if m:
                cur = {"c": m.group(1), "p": int(m.group(2)), "tid": int(m.group(3)),
                       "t": int(m.group(4)) * 1_000_000_000 + int(m.group(5)), "f": []}
                continue
            if cur is None:
                continue
            if not line.strip():
                if cur["f"]:
                    f.write(json.dumps(cur) + "\n")
                    nsamples += 1
                cur = None
                continue
            fm = frame.match(line)
            if fm:
                sym, dso = fm.group(2).strip(), fm.group(3) or "?"
                if sym == "[unknown]" or not sym:
                    ip = fm.group(1).lstrip("0")
                    sym = (os.path.basename(dso) + "+0x" + ip) if ip else "[unknown]"
                cur["f"].append({"s": sym, "m": dso})
    return nsamples


def cmd_record(args):
    outdir = os.path.abspath(args.output)
    if not os.path.exists(PRELOAD_LIB):
        sys.exit(f"xpuperf: {PRELOAD_LIB} not found — run `make` in {REPO} first")
    # --mode: one switch for every device at one period (-c). Both modes keep
    # every device-side record -- GPU kernels from CUPTI, NPU tasks from the PE
    # counters -- because the hardware stamps those almost for free; the mode
    # decides how often the expensive host side runs: the callchain unwind and
    # the SDK's per-op trace. The CPU is sampled by perf in both, there being no
    # cheap way to trace every function it runs.
    mode = getattr(args, "mode", None) or "sample"   # sample is the default
    if args.period <= 0:
        sys.exit("xpuperf record: -c must be a positive number of ns")
    if shutil.which("perf"):
        args.with_perf = True
        args.perf_period = args.period
    elif not args.with_perf:
        print("[xpuperf] perf not in PATH: recording without CPU samples", file=sys.stderr)
    if mode == "trace":
        args.npu_trace = True
    # --gpu-duty ON:PERIOD: kernel activity on ON ms of every PERIOD ms, toggled
    # on the CUDA thread (XPUPERF_SAMPLE's "cb:" form). Long windows are what pay:
    # every enable/disable costs, so 1:10 saved little on HF generate and 20:200
    # halved sample mode's overhead.
    duty = getattr(args, "gpu_duty", None)
    if duty:
        try:
            on, per = (float(x) for x in duty.split(":"))
        except ValueError:
            on = per = 0
        if not (0 < on < per):
            sys.exit("xpuperf record: --gpu-duty wants ON:PERIOD in ms with ON < PERIOD")
    ensure_parent(outdir)
    if os.path.exists(outdir):
        old = outdir + ".old"
        if os.path.exists(old):
            shutil.rmtree(old)
        os.rename(outdir, old)
    preload = PRELOAD_LIB + (":" + os.environ["LD_PRELOAD"]
                             if os.environ.get("LD_PRELOAD") else "")

    # py-spy reads the interpreter's frame chain from outside the process, which
    # is what makes CPU-only Python code nameable at all. --nonblocking is not
    # optional here: pausing the target per sample costs +87% even at 50 Hz,
    # while non-blocking at 1 kHz is inside run-to-run noise. The price is torn
    # reads, and `xpuperf grid` prints the launch-site agreement so a stream that
    # tore badly is visible rather than silently believed.
    py_json = os.path.join(outdir, "py_samples.json")
    inner = ["env", "LD_PRELOAD=" + preload, "XPUPERF_OUT=" + outdir]
    # Always on: whatever the program runs on an NPU is recorded, and a program
    # that opens none costs nothing (the poller finds no PE group in
    # /proc/self/fd, the Python hooks wait for modules never imported).
    if True:
        # the tracer polls the PE groups' hardware counters (XPUPERF_NPU), and
        # python/npu_site/sitecustomize.py installs the NPU host-call hook --
        # plus, for --npu-trace only, the Furiosa SDK profiler
        site = os.path.join(REPO, "python", "npu_site")
        pp = os.environ.get("PYTHONPATH")
        inner += ["PYTHONPATH=" + site + (":" + pp if pp else ""), "XPUPERF_NPU=1",
                  "XPUPERF_NPU_SCOPE=" + ("full" if args.npu_trace else "off"),
                  f"XPUPERF_NPU_PERIOD_US={args.npu_period}",
                  f"XPUPERF_NPU_DETAIL={args.npu_detail}"]
    if duty:
        inner.append(f"XPUPERF_SAMPLE=cb:{duty}")
    if mode == "sample":
        # launch callbacks are on once per period, and a thread's callchain is
        # unwound at most once per period, as perf takes one stack per tick
        us = max(1, args.period // 1000)
        inner += [f"XPUPERF_CB_TICK_US={us}", f"XPUPERF_STACK_PERIOD_US={us}"]
    elif mode == "trace":
        inner += ["XPUPERF_MAX_OVERHEAD=0",   # no 1-in-N governor
                  "XPUPERF_SITE_CACHE=0"]     # unwind every launch afresh
    inner += args.cmdline
    if getattr(args, "with_py", False):
        # py-spy is usually installed into the same env as the interpreter being
        # traced, which is rarely the one running this script and rarely on PATH
        cands = [shutil.which("py-spy")]
        for exe in (args.cmdline[0] if args.cmdline else None, sys.executable):
            if exe:
                cands.append(os.path.join(
                    os.path.dirname(os.path.realpath(shutil.which(exe) or exe)),
                    "py-spy"))
        pyspy = next((c for c in cands if c and os.path.exists(c)), None)
        if not pyspy:
            sys.exit("xpuperf: --with-py needs py-spy on PATH or beside the "
                     "traced interpreter (pip install py-spy)")
        os.makedirs(outdir, exist_ok=True)
        inner = [pyspy, "record", "-r", str(args.py_rate), "--nonblocking",
                 "-i", "-f", "chrometrace", "-o", py_json, "--"] + inner

    if args.with_perf:
        if not shutil.which("perf"):
            sys.exit("xpuperf: --with-perf needs `perf` in PATH")
        perf_data = outdir + ".perf.data"
        # -k CLOCK_MONOTONIC_RAW matches the clock pairs the preload stores in
        # meta.json; task-clock -c <ns> = one sample per <ns> of CPU time, the
        # same semantics as the GPU-time sample period. The traced command is
        # wrapped in `env` so perf itself is not preloaded.
        cmdline = (["perf", "record", "-q", "-k", "CLOCK_MONOTONIC_RAW",
                    "-e", "task-clock", "-c", str(args.perf_period),
                    "--call-graph", args.call_graph, "-o", perf_data, "--"]
                   + inner)
        ret = subprocess.run(cmdline).returncode
        if os.path.exists(outdir) and os.path.exists(perf_data):
            n = convert_perf_data(perf_data, outdir)
            with open(os.path.join(outdir, "cpu_meta.json"), "w") as f:
                json.dump({"period": args.perf_period, "event": "task-clock",
                           "callgraph": args.call_graph, "samples": n}, f)
            shutil.move(perf_data, os.path.join(outdir, "perf.data"))
            print(f"[xpuperf] {n} CPU samples (perf, {args.perf_period} ns/sample)",
                  file=sys.stderr)
        elif os.path.exists(perf_data):
            os.unlink(perf_data)
    else:
        ret = subprocess.run(inner).returncode
    # CPython's perf trampoline writes its symbol table to /tmp/perf-<pid>.map
    # and never cleans it up; keep a copy with the trace so the run stays
    # readable after /tmp is swept.
    try:
        meta = glob.glob(os.path.join(outdir, "*.meta.json"))
        if meta:
            with open(meta[0]) as f:
                traced = json.load(f).get("pid")
            src = f"/tmp/perf-{traced}.map"
            if traced and os.path.exists(src):
                shutil.copyfile(src, os.path.join(outdir, "perf.map"))
                print(f"[xpuperf] copied {src} (CPython perf trampoline symbols)",
                      file=sys.stderr)
    except (OSError, ValueError, json.JSONDecodeError):
        pass
    if mode and os.path.exists(outdir):
        with open(os.path.join(outdir, "record.json"), "w") as f:
            f.write(f'{{"mode": "{mode}", "period": {args.period}}}')
    if os.path.exists(outdir) and (glob.glob(os.path.join(outdir, "*.npu_counters.jsonl"))
                                   or glob.glob(os.path.join(outdir, "*.npu_trace.json"))):
        cmd_npu_import(argparse.Namespace(input=outdir))
    if getattr(args, "with_py", False) and os.path.exists(py_json):
        print(f"[xpuperf] python stacks in {py_json} ({args.py_rate} Hz, py-spy)",
              file=sys.stderr)
    if os.path.exists(outdir):
        print(f"\n[xpuperf] data in {outdir} — try: xpuperf view -i {args.output}",
              file=sys.stderr)
    else:
        print("\n[xpuperf] no data written (program did no CUDA/NPU work or crashed "
              "before exit handlers ran)", file=sys.stderr)
    sys.exit(ret)


# ---------------------------------------------------------------- npu-import
#
# `record --npu` leaves <pid>.npu_calls.jsonl, the Python calls into the RNGD
# runtime the tracer hooked (span + callchain, CLOCK_REALTIME), and either
# <pid>.npu_counters.jsonl (default: the PE groups' hardware counters, one
# change per finished task) or <pid>.npu_trace.json (--npu-trace: the Furiosa
# SDK profiler's per-op trace). This joins host and device into a
# pseudo-process npu<pid> in the tracer's own format, so every command reads
# NPU work like GPU work. Same algorithm and byte-identical output as
# src/xpuperf_npu.inc, which has the full rationale.

def json_escape(s):
    """The tracer's JSON string escaping (non-ASCII passes through as UTF-8)."""
    out = []
    for ch in s:
        o = ord(ch)
        if ch == '"':
            out.append('\\"')
        elif ch == "\\":
            out.append("\\\\")
        elif ch == "\n":
            out.append("\\n")
        elif ch == "\r":
            out.append("\\r")
        elif ch == "\t":
            out.append("\\t")
        elif o < 0x20:
            out.append(f"\\u{o:04x}")
        else:
            out.append(ch)
    return "".join(out)


def _json_num(v, dflt=-1):
    if isinstance(v, bool) or v is None:
        return dflt
    if isinstance(v, (int, float)):
        return int(v)
    if isinstance(v, str) and v:
        try:
            return int(v)
        except ValueError:
            return dflt
    return dflt


def _jsonl(path):
    out = []
    try:
        with open(path) as f:
            for line in f:
                try:
                    out.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
    except OSError:
        pass
    return out


def _npu_call_at(calls, t):
    """The innermost hooked call containing t, or -1."""
    best = -1
    for i, c in enumerate(calls):
        if c[0] > t:
            break
        if t <= c[1] and (best < 0 or c[1] - c[0] < calls[best][1] - calls[best][0]):
            best = i
    return best


def _npu_outermost(calls):
    out, outer_end = [], -1
    for i, c in enumerate(calls):
        if c[0] >= outer_end:
            out.append(i)
            outer_end = c[1]
    return out


def _npu_submitters(calls, n_tasks):
    """Outermost calls of the one method whose count is closest to the task
    count (ties: more total time, then the lower name id)."""
    outer = _npu_outermost(calls)
    per = {}
    for i in outer:
        p = per.setdefault(calls[i][3], [0, 0])
        p[0] += 1
        p[1] += calls[i][1] - calls[i][0]
    best, best_diff, best_dur = -1, 0, 0
    for n, (cnt, dur) in sorted(per.items()):
        diff = abs(cnt - n_tasks)
        if best < 0 or diff < best_diff or (diff == best_diff and dur > best_dur):
            best, best_diff, best_dur = n, diff, dur
    return [i for i in outer if calls[i][3] == best]


def _npu_match_fifo(calls, subs, ops, order):
    nxt = late = 0
    for k in order:
        o = ops[k]
        sub = -1
        if nxt < len(subs) and calls[subs[nxt]][0] <= o["b"]:
            sub = subs[nxt]
            nxt += 1
        elif nxt > 0:
            sub = subs[nxt - 1]
            late += 1
        if sub >= 0:
            o["call"] = sub
            o["sub"] = calls[sub][0]
    return late


def _npu_parse_trace(path):
    """Device ops (by start), task starts and Stream::launch spans (sorted)."""
    with open(path) as f:
        trace = json.load(f)
    evs = trace.get("traceEvents", []) if isinstance(trace, dict) else trace
    ops, task_starts, launches = [], [], []
    for e in evs:
        cat, ph, name = e.get("cat", ""), e.get("ph", ""), e.get("name", "")
        a = e.get("args") or {}
        if cat == "Furiosa" and ph == "b":
            b, en = _json_num(a.get("start_ts")), _json_num(a.get("end_ts"))
            chip, pe = _json_num(a.get("chip_index"), 0), _json_num(a.get("pe_start"), 0)
            if name == "Task":
                if _json_num(a.get("begin_cycle"), 0) != 0:
                    task_starts.append((b, chip))
                continue
            if b < 0 or en < b:
                continue
            kind = 0 if "TuExec" in name else 2 if "MemSet" in name else 1
            ops.append({"b": b, "e": en, "chip": chip, "pe": pe, "name": name,
                        "kind": kind, "call": -1, "sub": -1})
        elif cat == "DeviceRuntime2" and ph == "X" and name == "Stream::launch":
            launches.append((_json_num(a.get("start_ts")), _json_num(a.get("end_ts"))))
    ops.sort(key=lambda o: o["b"])
    task_starts.sort()
    launches.sort()
    return ops, task_starts, launches


def _npu_op_tasks(ops, task_starts):
    op_task, t = [], 0
    for o in ops:
        while t + 1 < len(task_starts) and task_starts[t + 1][0] <= o["b"]:
            t += 1
        op_task.append(t)
    return op_task


def _npu_ops_from_trace(path, calls):
    ops, task_starts, launches = _npu_parse_trace(path)
    if launches:
        subs = [l[0] for l in launches]
    else:
        subs = [calls[i][0] for i in _npu_submitters(calls, max(len(task_starts), 1))]
    op_task = _npu_op_tasks(ops, task_starts)
    n_tasks = max(len(task_starts), 1)
    task_call, task_sub = [-1] * n_tasks, [-1] * n_tasks
    nxt = late = 0
    for t in range(n_tasks):
        start = task_starts[t][0] if task_starts else (ops[0]["b"] if ops else 0)
        if nxt < len(subs) and subs[nxt] <= start:
            task_sub[t] = subs[nxt]
            nxt += 1
        elif nxt > 0:  # more tasks than submissions: reuse the last one
            task_sub[t] = subs[nxt - 1]
            late += 1
        if task_sub[t] >= 0:
            task_call[t] = _npu_call_at(calls, task_sub[t])
    for o, t in zip(ops, op_task):
        o["call"], o["sub"] = task_call[t], task_sub[t]
    return ops, len(task_starts), len(subs), late, bool(launches)


def _npu_read_edf(path):
    """furiosa-llm EDF profiler CSV: [(chip, pe, pe_end, cycles, name)] in order."""
    import csv
    out = []
    try:
        with open(path, newline="") as f:
            rd = csv.reader(f)
            next(rd, None)  # leader_device,name,cycle
            for row in rd:
                if len(row) < 3:
                    continue
                m = re.match(r"npu(\d+)pe(\d+)(?:-(\d+))?", row[0])
                if not m:
                    continue
                a = int(m.group(2))
                b = int(m.group(3)) if m.group(3) is not None else a
                mc = re.match(r"\s*([+-]?\d+)", row[2])
                out.append((int(m.group(1)), a, b, int(mc.group(1)) if mc else 0, row[1]))
    except OSError:
        pass
    return out


def _npu_align_edf(D, c):
    """See npuAlignEdf in src/xpuperf_npu.inc: (first row, count) per change."""
    omax = 40000
    out, i = [], 0
    for j, d in enumerate(D):
        got, s = 0, 0
        for n in range(1, 33):
            if i + n > len(c):
                break
            s += c[i + n - 1]
            if s > d:
                break
            if d - s <= n * omax:
                got = n
                break
        if got == 0:
            for skip in range(1, 9):
                k = i + skip
                if all(k + q < len(c) and j + q < len(D) and D[j + q] >= c[k + q]
                       and D[j + q] - c[k + q] <= omax for q in range(3)):
                    i, got = k, 1
                    break
            if got == 0:
                out.append((i, 0))
                continue
        out.append((i, got))
        i += got
    return out


def _npu_match_contain(calls, subs, ops):
    k = late = 0
    for o in ops:
        while k + 1 < len(subs) and calls[subs[k + 1]][0] <= o["b"]:
            k += 1
        if not subs or calls[subs[k]][0] > o["b"]:
            continue
        o["call"], o["sub"] = subs[k], calls[subs[k]][0]
        if o["b"] > calls[subs[k]][1]:
            late += 1
    return late


def _npu_ops_from_counters(path, calls, edf=()):
    rows = _jsonl(path)
    if not rows:
        return None
    rows = [{"t0": r["t0"], "t": r["t"], "chip": r["chip"], "pe": r["pe"],
             "pe_end": r["pe_end"], "cyc": r["cyc"], "task": r["task"],
             "hz": r.get("hz", 2000000000), "base": r.get("base", 0) != 0} for r in rows]
    keys = []
    for r in rows:
        k = (r["chip"], r["pe"], r["pe_end"])
        if k not in keys:
            keys.append(k)
    ops = []
    edf_named = 0
    for chip, pe, pe_end in keys:
        name = f"pe{pe} task" if pe == pe_end else f"pe{pe}-{pe_end} task"
        gops, gdk = [], []
        segs, refs, hzs, prev = [], [], [], None
        for r in rows:
            if (r["chip"], r["pe"], r["pe_end"]) != (chip, pe, pe_end):
                continue
            if (r["base"] or prev is None or r["cyc"] < prev["cyc"]
                    or r["task"] < prev["task"]):
                segs.append([])
                refs.append((r["t"], r["cyc"]))
                hzs.append(r["hz"] if r["hz"] > 0 else 2000000000)
                prev = r
                continue
            if r["cyc"] == prev["cyc"] and r["task"] == prev["task"]:
                prev = r
                continue
            segs[-1].append((r["t0"], r["t"], r["cyc"] - refs[-1][1], r["task"] - prev["task"]))
            prev = r
        for si, ch in enumerate(segs):
            if not ch:
                continue
            t_ref = refs[si][0]
            nominal = 1e9 / float(hzs[si])  # ns per cycle
            n = float(len(ch))
            mx = my = 0.0
            for t0, t, x, dk in ch:
                mx += float(x)
                my += float(t0 + (t - t0) // 2 - t_ref)
            mx /= n
            my /= n
            slope, icpt, fit = nominal, 0.0, False
            if len(ch) >= 8:
                sxx = sxy = 0.0
                for t0, t, x, dk in ch:
                    dx = float(x) - mx
                    sxx += dx * dx
                    sxy += dx * (float(t0 + (t - t0) // 2 - t_ref) - my)
                if sxx > 0:
                    s = sxy / sxx
                    if abs(s / nominal - 1.0) <= 0.01:
                        slope, icpt, fit = s, my - s * mx, True
            if not fit:
                acc = 0.0
                for t0, t, x, dk in ch:
                    acc += float(t0 + (t - t0) // 2 - t_ref) - slope * float(x)
                icpt = acc / n
            for t0, t, x, dk in ch:
                end = t_ref + math.floor(icpt + slope * float(x) + 0.5)
                busy = math.floor(float(dk) * slope + 0.5)
                gops.append({"b": end - busy, "e": end, "chip": chip, "pe": pe, "name": name,
                             "kind": 0, "call": -1, "sub": -1})
                gdk.append(dk)
        rows_of = [i for i, e in enumerate(edf) if (e[0], e[1], e[2]) == (chip, pe, pe_end)]
        borrowed = False
        if not rows_of:
            for i, e in enumerate(edf):
                if e[0] == chip and (not rows_of or (e[1], e[2]) == (edf[rows_of[0]][1],
                                                                      edf[rows_of[0]][2])):
                    rows_of.append(i)
            borrowed = True
        if rows_of and gops:
            cyc = [edf[i][3] for i in rows_of]
            al = _npu_align_edf(gdk, cyc)
            fit = sum(1 for a in al if a[1] > 0)
            if not borrowed or 10 * fit >= 9 * len(al):
                named = []
                for o, (r0, n) in zip(gops, al):
                    if n == 0:
                        named.append(o)
                        continue
                    total = sum(cyc[r0:r0 + n])
                    cursor = o["b"]
                    for q in range(n):
                        ln = (o["e"] - cursor if q + 1 == n else
                              math.floor(float(o["e"] - o["b"]) * float(cyc[r0 + q])
                                         / float(total) + 0.5))
                        named.append(dict(o, b=cursor, e=cursor + ln,
                                          name=edf[rows_of[r0 + q]][4]))
                        cursor += ln
                    edf_named += n
                gops = named
        ops += gops
    ops.sort(key=lambda o: o["b"])
    subs = _npu_submitters(calls, len(ops))
    if subs and 2 * len(subs) < len(ops):
        late = _npu_match_contain(calls, subs, ops)
    else:
        late = _npu_match_fifo(calls, subs, ops, list(range(len(ops))))
    return ops, len(keys), len(subs), late, edf_named


def _npu_expand_samples(samples, calls, ops):
    """Op detail for counter tasks from the sampled traces; see
    npuExpandSamples in src/xpuperf_npu.inc. Returns (ops, traced, projected)."""
    sampled = []
    for path in samples:
        try:
            sops, task_starts, _ = _npu_parse_trace(path)
        except (OSError, ValueError):
            continue
        if not sops:
            continue
        op_task = _npu_op_tasks(sops, task_starts)
        here = [None] * max(len(task_starts), 1)
        for o, t in zip(sops, op_task):
            h = here[t]
            if h is None:
                h = here[t] = {"b": o["b"], "e": o["e"], "chip": o["chip"], "pe": o["pe"],
                               "ops": []}
            h["b"] = min(h["b"], o["b"])
            h["e"] = max(h["e"], o["e"])
            h["ops"].append(o)
        sampled += [h for h in here if h is not None]
    if not sampled:
        return ops, 0, 0
    match = [-1] * len(ops)
    for si, t in enumerate(sampled):
        best, best_ov = -1, 0
        for i, o in enumerate(ops):
            if o["chip"] != t["chip"] or o["pe"] != t["pe"]:
                continue
            ov = min(o["e"], t["e"]) - max(o["b"], t["b"])
            if ov > best_ov:
                best, best_ov = i, ov
        shorter = 0 if best < 0 else min(ops[best]["e"] - ops[best]["b"], t["e"] - t["b"])
        if best >= 0 and 2 * best_ov > shorter and match[best] < 0:
            match[best] = si

    def key_of(o):
        c = calls[o["call"]] if o["call"] >= 0 else None
        return (o["chip"], o["pe"], c[3] if c else -1, c[4] if c else -1)

    tmpl = {}
    for i, o in enumerate(ops):
        if match[i] >= 0:
            tmpl[key_of(o)] = match[i]
    out, traced, projected = [], 0, 0
    for i, task in enumerate(ops):
        si = match[i]
        if si >= 0:
            for o in sampled[si]["ops"]:
                out.append(dict(o, call=task["call"], sub=task["sub"]))
            traced += 1
            continue
        k = key_of(task)
        if k not in tmpl:
            out.append(task)
            continue
        t = sampled[tmpl[k]]
        scale = (float(task["e"] - task["b"]) / float(t["e"] - t["b"])
                 if t["e"] > t["b"] else 1.0)
        for o in t["ops"]:
            b = task["b"] + math.floor(float(o["b"] - t["b"]) * scale + 0.5)
            e = task["b"] + math.floor(float(o["e"] - t["b"]) * scale + 0.5)
            out.append(dict(o, b=b, e=e, call=task["call"], sub=task["sub"]))
        projected += 1
    out.sort(key=lambda o: o["b"])
    return out, traced, projected


def npu_import_one(indir, pid):
    src = os.path.join(indir, pid + ".")
    dst = os.path.join(indir, "npu" + pid + ".")
    calls = [(v["b"], v["e"], v["tid"], v["n"], v["st"], v.get("g", 0))  # g: compiled graph
             for v in _jsonl(src + "npu_calls.jsonl")]
    calls.sort(key=lambda c: (c[0], -c[1]))  # outer before inner at the same start

    trace = os.path.exists(src + "npu_trace.json")
    groups = late = traced = projected = edf_named = 0
    from_launch = False
    if trace:
        try:
            ops, tasks, subs, late, from_launch = _npu_ops_from_trace(
                src + "npu_trace.json", calls)
        except (OSError, ValueError):
            print(f"xpuperf npu-import: {src}npu_trace.json unreadable", file=sys.stderr)
            return 1
        # The SDK profiler sees only work that runs through furiosa-torch's
        # runtime; furiosa-llm's native engine leaves it an empty trace, while the
        # PE counters, recorded in every mode, still hold every task.
        if not ops and os.path.exists(src + "npu_counters.jsonl"):
            print(f"xpuperf npu-import: no device ops in {src}npu_trace.json; "
                  "using the PE counters", file=sys.stderr)
            trace = False
            late = 0
            from_launch = False
    if not trace:
        got = _npu_ops_from_counters(src + "npu_counters.jsonl", calls,
                                     _npu_read_edf(src + "npu_edf.csv"))
        if got is None:
            print(f"xpuperf npu-import: no NPU device data for pid {pid}", file=sys.stderr)
            return 1
        ops, groups, subs, late, edf_named = got
        tasks = len(ops)
        samples = sorted(p for p in glob.glob(os.path.join(indir, "*.json"))
                         if os.path.basename(p).startswith(pid + ".npu_sample."))
        ops, traced, projected = _npu_expand_samples(samples, calls, ops)
    if not ops:
        if trace:
            print(f"xpuperf npu-import: no device ops in {src}npu_trace.json "
                  "(the SDK profiler must run at op detail: ProfileScope.Full, or "
                  "FURIOSA_TORCH_PROFILE=trace on 2026.4)", file=sys.stderr)
        else:
            print(f"xpuperf npu-import: no NPU task finished in {src}npu_counters.jsonl",
                  file=sys.stderr)
        return 1

    names = [v.get("name", "") for v in _jsonl(src + "names.jsonl")]
    try:
        with open(src + "stacks.jsonl") as f:
            stack_lines = [l.rstrip("\n") for l in f if l.rstrip("\n")]
    except OSError:
        stack_lines = []
    # Per compiled graph (sitecustomize's npu_graphs.jsonl, with the compiler
    # summary's FLOPs and DRAM plan): runs = submissions tagged with the graph
    # that got device work, busy = the union of that work's device time.
    use = {}
    for o in ops:
        if o["call"] >= 0 and calls[o["call"]][5] > 0:
            u = use.setdefault(calls[o["call"]][5], (set(), []))
            u[0].add(o["call"])
            u[1].append((o["b"], o["e"]))
    graphs = []
    for v in _jsonl(src + "npu_graphs.jsonl"):
        u = use.get(v.get("g", 0))
        if u is None:  # compiled, never run
            continue
        busy, b, e = 0, -1, -1
        for sb, se in sorted(u[1]):
            if sb > e:
                busy += e - b
                b, e = sb, se
            else:
                e = max(e, se)
        busy += e - b
        graphs.append(
            f'{{"g":{v.get("g", 0)},"at":"{json_escape(v.get("at") or "?")}",'
            f'"summary":{"true" if isinstance(v.get("cache"), str) else "false"},'
            f'"flops":{v.get("flops", 0)},"flops_hw":{v.get("flops_hw", 0)},'
            f'"dram":[{v.get("dram_io", 0)},{v.get("dram_weight", 0)},'
            f'{v.get("dram_stack", 0)},{v.get("dram_inter_chip", 0)}],'
            f'"est_cycles":{v.get("est_cycles", 0)},"runs":{len(u[0])},"busy_ns":{busy}}}')

    try:
        with open(src + "meta.json") as f:
            meta = json.load(f)
    except (OSError, ValueError):
        meta = {}
    rt2cupti = 0
    p = meta.get("clk_rt") or []
    if len(p) == 2 and p[0] > 0:
        rt2cupti = p[0] - p[1]

    stack_map, name_map, op_name_ids, out_names = {}, {}, {}, []

    def name_id(n):
        if n in out_names:
            return out_names.index(n)
        out_names.append(n)
        return len(out_names) - 1

    linked = 0
    with open(dst + "records.jsonl", "w") as fr, \
            open(dst + "corr2stack.txt", "w") as fc, \
            open(dst + "stacks.jsonl", "w") as fs:
        for i, o in enumerate(ops):
            if o["name"] not in op_name_ids:
                op_name_ids[o["name"]] = name_id(o["name"])
            nid = op_name_ids[o["name"]]
            corr = i + 1
            fr.write(f'{{"c":{corr},"k":{o["kind"]},"n":{nid},"d":{NPU_DEVICE_BASE + o["chip"]},'
                     f'"s":{o["pe"]},"b":{o["b"] + rt2cupti},"e":{o["e"] + rt2cupti},"z":0}}\n')
            if o["call"] < 0:
                continue
            c = calls[o["call"]]
            if c[4] < 0 or c[4] >= len(stack_lines):
                continue
            if c[4] not in stack_map:
                sid = len(stack_map)
                stack_map[c[4]] = sid
                line = stack_lines[c[4]]
                k = line.find('"frames"')
                fs.write(f'{{"id":{sid},' + ('"frames":[]}' if k < 0 else line[k:]) + "\n")
            if c[3] not in name_map:
                name_map[c[3]] = name_id(names[c[3]] if 0 <= c[3] < len(names) else "?")
            fc.write(f"{corr} {stack_map[c[4]]} {name_map[c[3]]} {o['sub'] + rt2cupti}\n")
            linked += 1
    with open(dst + "names.jsonl", "w") as f:
        for i, n in enumerate(out_names):
            f.write(f'{{"id":{i},"name":"{json_escape(n)}"}}\n')
    with open(dst + "meta.json", "w") as f:
        f.write(f'{{"pid":{int(meta.get("pid") or 0)},'
                f'"exe":"{json_escape(meta.get("exe") or "")}","npu":true,'
                f'"source":"{"trace" if trace else "counters"}",'
                f'"records":{len(ops)},"stacks":{len(stack_map)},'
                f'"tasks":{tasks},"submissions":{subs},'
                f'"traced_tasks":{tasks if trace else traced},"projected_tasks":{projected}')
        clk = meta.get("clk") or []
        if len(clk) == 2 and len(clk[0]) == 2 and len(clk[1]) == 2:
            f.write(f',"clk":[[{clk[0][0]},{clk[0][1]}],[{clk[1][0]},{clk[1][1]}]]')
        if graphs:
            f.write(',"graphs":[' + ",".join(graphs) + "]")
        f.write("}\n")
    if trace:
        print(f"[xpuperf] npu{pid}: {len(ops)} device ops in {tasks} tasks, "
              f"{subs} submissions "
              f"({'runtime Stream::launch' if from_launch else 'outermost hooked calls'}), "
              f"{linked} ops linked to a launch site"
              + (f" — {late} tasks had no submission of their own" if late else ""),
              file=sys.stderr)
    else:
        print(f"[xpuperf] npu{pid}: {tasks} tasks from PE counters "
              f"({groups} PE group{'' if groups == 1 else 's'}), {subs} submissions, "
              f"{linked} records linked to a launch site"
              + (f"; {edf_named} tasks named from the EDF profiler" if edf_named else "")
              + (f"; op detail: {traced} tasks traced, {projected} projected from them"
                 if traced else "")
              + (f" — {late} tasks had no submission of their own" if late else ""),
              file=sys.stderr)
    return 0


def cmd_npu_import(args):
    indir = resolve_input(args.input)
    imported = failed = 0
    pids = set()
    for suffix in ("*.npu_trace.json", "*.npu_counters.jsonl"):
        for path in glob.glob(os.path.join(indir, suffix)):
            pids.add(os.path.basename(path).split(".")[0])
    for pid in sorted(pids):
        if npu_import_one(indir, pid) == 0:
            imported += 1
        else:
            failed += 1
    if not imported and not failed:
        print(f"xpuperf npu-import: no NPU data in '{indir}' "
              "(the recorded program ran nothing on an NPU)", file=sys.stderr)
    return 0 if imported else 1


def si_flop(x):
    """3.632e9 -> "3.632 GFLOP"."""
    x, u = float(x), 0
    while x >= 1000 and u < 6:
        x /= 1000
        u += 1
    return f"{x:.4g} {['', 'K', 'M', 'G', 'T', 'P', 'E'][u]}FLOP"


def print_header(prof, period, total_ns, nsamples):
    print("# ========")
    npu = sum(1 for r in prof.records if is_npu(r["d"]))
    if npu:
        print(f"# xpuperf report — {len(prof.records) - npu} GPU + {npu} NPU records, "
              f"{len(prof.stacks)} unique launch stacks, {process_count(prof)} process(es)")
    else:
        print(f"# xpuperf report — {len(prof.records)} GPU records, "
              f"{len(prof.stacks)} unique launch stacks, {process_count(prof)} process(es)")
    what = "device" if npu else "GPU"
    print(f"# sample period: {period} ns of {what} time  "
          f"(~{nsamples:.0f} samples, {total_ns / 1e6:.2f} ms {what} time total)")
    for dev, (wall, busy) in sorted(device_windows(prof).items()):
        print(f"# {dev_title(dev)}: busy {busy / 1e6:.2f} ms / window {wall / 1e6:.2f} ms "
              f"({100.0 * busy / wall if wall else 0:.1f}% util)")
    for m in prof.metas:
        if m.get("projected_tasks", 0) > 0:
            print(f"# NPU op split: {m.get('traced_tasks', 0)} tasks traced by the SDK profiler, "
                  f"{m['projected_tasks']} more projected from them (traced op mix, each "
                  "task's own measured length)")
    for m in prof.metas:
        for g in m.get("graphs") or []:
            busy, runs = g.get("busy_ns", 0), g.get("runs", 0)
            if g.get("summary") is not True:
                print(f"# NPU graph {g.get('g', 0)} ({g.get('at', '?')}): {runs} runs, "
                      f"{busy / 1e6:.2f} ms busy — no compiler summary, so no FLOPs")
                continue
            flops = g.get("flops", 0)
            dram = [x / 1e6 for x in (g.get("dram") or [])[:4]] + [0.0] * 4
            rate = flops * runs / (busy / 1e9) if busy > 0 else 0
            print(f"# NPU graph {g.get('g', 0)} ({g.get('at', '?')}): {si_flop(flops)}/run x "
                  f"{runs} runs = {si_flop(flops * runs)} in {busy / 1e6:.2f} ms busy -> "
                  f"{si_flop(rate)}/s")
            print(f"#   compiler plan: {si_flop(g.get('flops_hw', 0))}/run with tile padding, "
                  f"DRAM {sum(dram[:4]):.2f} MB (io {dram[0]:.2f}, weight {dram[1]:.2f}, "
                  f"stack {dram[2]:.2f}, inter-chip {dram[3]:.2f})")
    ns = [m.get("sample_n", 1) for m in prof.metas if m.get("sample_n", 1) > 1]
    if ns:
        launched = sum(m.get("launches", 0) for m in prof.metas)
        got = sum(m.get("sampled", 0) for m in prof.metas)
        print(f"# callchains sampled 1-in-{max(ns)} to stay inside the overhead "
              f"budget ({got}/{launched} launch sites captured, "
              f"tracer ~{max(m.get('overhead_pct', 0) for m in prof.metas):.1f}%) "
              f"— GPU times are exact, callchains are a sample")
    duty = [m for m in prof.metas if m.get("duty_on_ms", 0) > 0]
    if duty:
        print(f"# GPU activity recorded {duty[-1]['duty_on_ms']:.0f} ms of every "
              f"{duty[-1]['duty_period_ms']:.0f} ms — GPU times cover that share of "
              f"the run, and their split is a sample")
    tick = max((m.get("cb_tick_us", 0) for m in prof.metas), default=0)
    if tick:
        print(f"# callchains: launch callbacks on once per {tick} us; a kernel launched "
              f"between ticks is charged to the launch of the same kernel sampled "
              f"nearest it — callchains are a sample")
    dropped = sum(m.get("dropped", 0) for m in prof.metas)
    if dropped:
        print(f"# WARNING: {dropped} activity records dropped (buffer overflow)")
    print("# ========\n")


def cmd_report(args):
    prof = load(args.input)
    if getattr(args, "request", None):
        filter_to_request(prof, args.request)
    symbolize(prof)
    samples = list(weighted_samples(prof, args.period, args.idle, args.full_names,
                                    show_loc=not args.no_lines))
    if not samples:
        sys.exit("xpuperf: no GPU activity recorded")
    total_ns = sum(d for _, _, d in samples)
    total_w = sum(w for _, w, _ in samples)
    print_header(prof, args.period, total_ns, total_w)

    # flat profile by GPU-side leaf (like perf report --sort symbol);
    # the leaf is the kernel name, so per-frame locations don't affect grouping
    flat = defaultdict(lambda: [0.0, 0])
    for stack, w, dur in samples:
        agg = flat[stack[-1]]
        agg[0] += dur
        agg[1] += 1
    print(f"# {'Overhead':>8}  {'Time(ms)':>10}  {'Launches':>8}  GPU Symbol")
    for leaf, (dur, cnt) in sorted(flat.items(), key=lambda kv: -kv[1][0]):
        pct = 100.0 * dur / total_ns
        if pct < args.min_pct:
            continue
        print(f"  {pct:7.2f}%  {dur / 1e6:10.3f}  {cnt:8d}  {leaf}")

    # caller tree (top-down, like perf report -g)
    print("\n# Callchain (top-down, GPU-time-weighted)\n")
    tree = {}  # name -> [value_ns, children]
    for stack, w, dur in samples:
        level = tree
        for name in stack:
            node = level.setdefault(name, [0.0, {}])
            node[0] += dur
            level = node[1]

    def walk(level, depth):
        for name, (val, children) in sorted(level.items(), key=lambda kv: -kv[1][0]):
            pct = 100.0 * val / total_ns
            if pct < args.min_pct:
                continue
            if not args.full_names and len(name) > 160:
                name = name[:157] + "..."
            print(f"{'  ' * depth}{pct:6.2f}%  {name}")
            walk(children, depth + 1)

    walk(tree, 0)


# ------------------------------------------------------- interactive TUI
#
# `perf report`-style curses browser: flat list of GPU symbols, expand one to
# walk its callers (bottom-up, immediate caller first).

def tui_samples(prof, args):
    """(frames, dur) with per-frame symbol classes kept, unlike weighted_samples
    which flattens to label strings."""
    for r in prof.records:
        dur = r["e"] - r["b"]
        if dur > 0:
            yield build_frames(prof, r, args.full_names,
                               show_loc=not args.no_lines), dur
    if args.idle:
        for dev, (wall, busy) in device_windows(prof).items():
            if wall - busy > 0:
                yield [{"l": f"[{dev_title(dev)} idle]", "m": dev_name(dev),
                        "t": dev_tag(dev, "idle")}], \
                      wall - busy


def kernel_roots(samples):
    """kernel-first: GPU symbols on top, expanding walks UP to the callers
    (immediate caller first), like `perf report -g caller`."""
    leaves = {}
    for frames, dur in samples:
        leaf = frames[-1]
        ent = leaves.setdefault(leaf["l"], [0.0, 0, leaf["t"], {}])
        ent[0] += dur
        ent[1] += 1
        level = ent[3]
        for fr in reversed(frames[:-1]):
            node = level.setdefault(fr["l"], [0.0, fr["t"], {}])
            node[0] += dur
            level = node[2]
    return [(n, v[0], v[1], v[2], v[3]) for n, v in leaves.items()]


def topdown_roots(samples):
    """top-down: entry point on top, expanding follows the call order DOWN to the
    GPU kernel — the same tree `xpuperf report` prints, but navigable."""
    tree = {}
    for frames, dur in samples:
        level = tree
        for fr in frames:
            node = level.setdefault(fr["l"], [0.0, fr["t"], {}])
            node[0] += dur
            level = node[2]
    return [(n, v[0], None, v[1], v[2]) for n, v in tree.items()]


SORTS = ("overhead", "name", "launches")


def sort_key(sort):
    if sort == "name":
        return lambda item: item[0].lower()
    if sort == "launches":
        return lambda item: -(item[2] or 0)
    return lambda item: -item[1]


def subtree_at(roots, path):
    """Children dict at `path` (a tuple of frame labels), or None."""
    node = None
    for name, _ns, _cnt, _tag, sub in roots:
        if name == path[0]:
            node = sub
            break
    if node is None:
        return None
    for name in path[1:]:
        if name not in node:
            return None
        node = node[name][2]
    return node


def tui_rows(roots, expanded, needle, sort="overhead", fold=True):
    """Flatten to visible (depth, label, ns, launches, has_kids, path, tag, folded).

    With fold=True a run of single-child frames collapses into one row (all the
    time passes straight through them anyway) — otherwise a 50-deep Python stack
    scrolls the symbol column off the screen before reaching the GPU frame.
    """
    rows = []
    key = sort_key(sort)

    def emit(name, ns, cnt, tag, sub, depth, path):
        # Collapsing a single-child run must not rename the row. The whole point
        # of the kernel-first view is that the top row *is* the GPU kernel, and
        # walking the fold down to its deepest pass-through frame relabelled it
        # as whatever native symbol happened to sit 25 levels away -- the kernel
        # vanished from its own row, class tag included. Skip past the frames,
        # keep this row's identity, and report how many were hidden.
        folded = 0
        while fold and len(sub) == 1:
            (cname, (_, _, csub)), = sub.items()
            sub = csub
            path = path + (cname,)
            folded += 1
        rows.append((depth, name, ns, cnt, bool(sub), path, tag, folded))
        if path in expanded:
            walk(sub, depth + 1, path)

    def walk(level, depth, path):
        kids = [(n, v[0], None, v[1], v[2]) for n, v in level.items()]
        for name, ns, cnt, tag, sub in sorted(kids, key=key):
            emit(name, ns, cnt, tag, sub, depth, path + (name,))

    for name, ns, cnt, tag, sub in sorted(roots, key=key):
        if needle and needle.lower() not in name.lower():
            continue
        emit(name, ns, cnt, tag, sub, 0, (name,))
    return rows


def cmd_tui(args):
    import curses

    prof = load(args.input)
    if getattr(args, "request", None):
        filter_to_request(prof, args.request)
    symbolize(prof)
    samples = list(tui_samples(prof, args))
    if not samples:
        sys.exit("xpuperf: no GPU activity recorded")
    total_ns = sum(d for _, d in samples)
    roots = {"kernel": kernel_roots(samples), "topdown": topdown_roots(samples)}
    title = (f"{len(prof.records)} GPU records, {len(prof.stacks)} stacks, "
             f"{total_ns / 1e6:.2f} ms GPU time"
             + (f"  [request {args.request}]" if getattr(args, "request", None) else ""))
    devs = "  ".join(f"{dev_name(d)}: {100.0 * b / w if w else 0:.1f}% util"
                     for d, (w, b) in sorted(device_windows(prof).items()))

    def run(scr):
        curses.curs_set(0)
        curses.use_default_colors()
        for i, fg in enumerate((curses.COLOR_RED, curses.COLOR_YELLOW,
                                curses.COLOR_CYAN, curses.COLOR_GREEN,
                                curses.COLOR_MAGENTA, curses.COLOR_WHITE), start=1):
            curses.init_pair(i, fg, -1)
        RED, YELLOW, CYAN, GREEN, MAGENTA, WHITE = (curses.color_pair(i)
                                                    for i in range(1, 7))
        # symbol classes, same convention as `xpuperf view` / perf:
        #   [.] CPU native   [py] Python   [G-k] GPU kernel   [G-io] memcpy/memset
        CLASS = {"G-k": ("[G-k] ", RED), "G-io": ("[G-io]", YELLOW),
                 "N-k": ("[N-k] ", RED), "N-io": ("[N-io]", YELLOW),
                 "G-idle": ("[idle]", GREEN), "N-idle": ("[idle]", GREEN),
                 "py": ("[py]  ", CYAN),
                 "k": ("[k]   ", MAGENTA)}
        DEFAULT_CLASS = ("[.]   ", WHITE)
        HEAD = CYAN

        expanded, needle, sel, top = set(), "", 0, 0
        # Only *unhandled* keys are echoed. A key that appears to do nothing is
        # usually a key the program never saw as the key you pressed -- an IME
        # left in Korean mode sends 12622 where you meant 103 ('g'), while the
        # arrow keys keep working, which reads exactly like a broken program.
        badkey = None
        mode = "topdown" if args.topdown else "kernel"
        sort = args.sort
        fold = not args.no_fold

        def expand_hot(path):
            """Follow the heaviest child down to the leaf, expanding as we go."""
            for _ in range(512):
                expanded.add(path)
                sub = subtree_at(roots[mode], path)
                if not sub:
                    return
                path = path + (max(sub.items(), key=lambda kv: kv[1][0])[0],)

        def open_hottest():
            """Top-down roots are all native entry frames, so an unexpanded tree
            shows no Python/GPU frames at all — open the hot path for the user."""
            top_rows = tui_rows(roots[mode], set(), needle, sort, fold)
            if top_rows:
                expand_hot(max(top_rows, key=lambda r: r[2])[5])

        if mode == "topdown":
            open_hottest()
        while True:
            rows = tui_rows(roots[mode], expanded, needle, sort, fold)
            h, w = scr.getmaxyx()
            body = max(1, h - 5)
            sel = max(0, min(sel, len(rows) - 1))
            top = max(min(top, sel), sel - body + 1, 0)
            scr.erase()
            scr.addnstr(0, 0,
                        f" xpuperf report — {title}"
                        + (f"   [key {badkey} — 인식 안 됨. 한영 상태 확인]"
                           if badkey is not None else ""),
                        w - 1, HEAD | curses.A_BOLD)
            # Mode also goes in the header: the status bar sits on the last
            # line, which a resized pane can push out of view, and then there is
            # no way to tell kernel-first from top-down apart from the shape of
            # the tree.
            scr.addnstr(1, 0,
                        f" {devs}   period {args.period} ns   "
                        f"view: {'top-down' if mode == 'topdown' else 'kernel-first'}"
                        f"  sort: {sort}  fold: {'on' if fold else 'off'}"
                        + (f"  search: {needle}" if needle else ""),
                        w - 1, HEAD)
            scr.addnstr(2, 0,
                        f"{'Overhead':>9}  {'Time(ms)':>9}  {'Launches':>8}  Class   Symbol",
                        w - 1, curses.A_BOLD | curses.A_UNDERLINE)
            for i in range(top, min(len(rows), top + body)):
                depth, name, ns, cnt, kids, path, tag, folded = rows[i]
                pct = 100.0 * ns / total_ns if total_ns else 0
                mark = ("-" if path in expanded else "+") if kids else " "
                cls, color = CLASS.get(tag, DEFAULT_CLASS)
                label = (name[6:] if name.startswith(("[GPU] ", "[NPU] "))
                         else name)  # class column says it
                if folded:
                    label = f"{label}  ›…{folded}"  # N pass-through frames skipped
                text = (f"{pct:8.2f}%  {ns / 1e6:9.3f}  "
                        f"{(str(cnt) if cnt is not None else ''):>8}  {cls}  "
                        f"{'  ' * min(depth, 12)}{mark} {label}")
                attr = color | (curses.A_BOLD if pct >= 10 else 0)
                if i == sel:
                    attr = curses.A_REVERSE | curses.A_BOLD
                scr.addnstr(3 + i - top, 0, text.ljust(w - 1)[:w - 1], w - 1, attr)
            status = (f" {sel + 1}/{len(rows)}  "
                      f"[g] {'top-down' if mode == 'topdown' else 'kernel-first'}  "
                      f"[s] sort:{sort}  [f] fold:{'on' if fold else 'off'}  "
                      f"[enter/→] expand  [←] collapse  [*] hot-path  "
                      f"[/] search{'=' + needle if needle else ''}  [q] quit"
                      )
            scr.addnstr(h - 1, 0, status.ljust(w - 1)[:w - 1], w - 1, curses.A_REVERSE)
            scr.refresh()

            k = scr.getch()
            if k == curses.KEY_RESIZE:
                curses.update_lines_cols()
                scr.clear()
                continue
            badkey = None
            if k in (ord("q"), 27):
                return
            if k in (curses.KEY_DOWN, ord("j")):
                sel += 1
            elif k in (curses.KEY_UP, ord("k")):
                sel -= 1
            elif k in (curses.KEY_NPAGE, ord(" ")):
                sel += body
            elif k == curses.KEY_PPAGE:
                sel -= body
            elif k == curses.KEY_HOME:
                sel = 0
            elif k == curses.KEY_END:
                sel = len(rows) - 1
            elif k in (curses.KEY_RIGHT, 10, 13, ord("+")):
                if rows and rows[sel][4]:
                    expanded.add(rows[sel][5])
            elif k in (curses.KEY_LEFT, ord("-")):
                if rows:
                    path = rows[sel][5]
                    if path in expanded:
                        expanded.discard(path)
                    elif len(path) > 1 and path[:-1] in expanded:  # jump to parent
                        expanded.discard(path[:-1])
                        sel = next((i for i, r in enumerate(rows) if r[5] == path[:-1]), sel)
            elif k == ord("g"):  # kernel-first (callers up) <-> top-down (call order)
                mode = "kernel" if mode == "topdown" else "topdown"
                expanded.clear()
                sel = top = 0
                if mode == "topdown":
                    open_hottest()
            elif k == ord("s"):
                sort = SORTS[(SORTS.index(sort) + 1) % len(SORTS)]
            elif k == ord("f"):  # fold single-child chains into one row
                fold = not fold
            elif k == ord("*"):  # expand the hot path under the cursor to the end
                if rows:
                    expand_hot(rows[sel][5])
            elif k == ord("/"):
                curses.echo()
                scr.addnstr(h - 1, 0, " search: ".ljust(w - 1), w - 1)
                scr.move(h - 1, 9)
                needle = scr.getstr().decode(errors="replace").strip()
                curses.noecho()
                expanded.clear()
                sel = top = 0
            else:
                badkey = k

    if not sys.stdout.isatty():
        sys.exit("xpuperf tui: needs a terminal (use `xpuperf report` for plain text)")
    curses.wrapper(run)


def cmd_script(args):
    prof = load(args.input)
    if getattr(args, "request", None):
        filter_to_request(prof, args.request)
    symbolize(prof)
    period = args.period
    emitted = 0
    for r in prof.records:
        # discrete samples on the global period grid, like a sampling profiler tick
        t = ((r["b"] + period - 1) // period) * period
        if t >= r["e"]:  # short kernel between ticks: skip (report weighs these)
            continue
        stack = build_stack(prof, r, args.full_names, show_loc=not args.no_lines)
        while t < r["e"]:
            print(f"gpu-sample  dev {r['d']} stream {r['s']} pid {r['pid']} "
                  f"time {t / 1e9:.6f}s  {KIND_NAMES.get(r['k'], '?')}")
            for name in reversed(stack):  # leaf first, like perf script
                print(f"\t{name}")
            print()
            t += period
            emitted += 1
            if emitted >= args.limit:
                print(f"# ... truncated at {args.limit} samples (--limit)",
                      file=sys.stderr)
                return


def folded_lines(prof, args):
    agg = defaultdict(int)
    for stack, w, dur in weighted_samples(prof, args.period, args.idle,
                                          getattr(args, "full_names", False),
                                          by_request=getattr(args, "by_request", False)):
        agg[";".join(stack)] += dur  # value = ns of GPU time
    return sorted(agg.items(), key=lambda kv: -kv[1])


def cmd_folded(args):
    prof = load(args.input)
    if getattr(args, "request", None):
        filter_to_request(prof, args.request)
    symbolize(prof)
    if args.output:
        ensure_parent(args.output)
    out = open(args.output, "w") if args.output else sys.stdout
    for stack, ns in folded_lines(prof, args):
        print(f"{stack} {ns}", file=out)
    if args.output:
        out.close()
        print(f"[xpuperf] folded stacks (values = ns) -> {args.output}\n"
              f"  flamegraph.pl {args.output} > flame.svg   # or open in speedscope",
              file=sys.stderr)


def cmd_flamegraph(args):
    prof = load(args.input)
    if getattr(args, "request", None):
        filter_to_request(prof, args.request)
    symbolize(prof)
    lines = folded_lines(prof, args)
    if not lines:
        sys.exit("xpuperf: no GPU activity recorded")
    root = [0, {}]  # [value, children{name: node}]
    for stack, ns in lines:
        root[0] += ns
        level = root
        for name in stack.split(";"):
            node = level[1].setdefault(name, [0, {}])
            node[0] += ns
            level = node

    W, RH, PAD = 1400, 17, 10
    total = root[0]
    by_req = getattr(args, "by_request", False)

    def depth_of(node):
        return 1 + max((depth_of(c) for c in node[1].values()), default=0)

    H = depth_of(root) * RH + 2 * PAD + 20
    rects = []

    def color(name):
        h = sum(name.encode()) * 2654435761 % 2**32
        if name.startswith("[GPU"):
            return f"rgb({80 + h % 60},{170 + h % 60},{80 + h % 40})"
        if name.startswith("[NPU"):
            return f"rgb({70 + h % 50},{130 + h % 50},{200 + h % 50})"
        if "Launch" in name or "Memcpy" in name or "Memset" in name:
            return f"rgb({220 + h % 30},{190 + h % 40},{60 + h % 50})"
        return f"rgb({205 + h % 50},{90 + h % 60},{54 + h % 40})"

    def layout(node, name, x, depth):
        w = node[0] / total * (W - 2 * PAD)
        if w >= 0.3:
            y = H - PAD - (depth + 1) * RH
            rects.append((x, y, w, name, node[0]))
        cx = x
        # Children go widest-first, except the root level under --by-request:
        # requests are read left to right, and ten near-equal columns in
        # width order would come out shuffled.
        if by_req and depth == 0:
            def key(kv):
                m = re.match(r"\[req (\d+)\]", kv[0])
                return (0, int(m.group(1))) if m else (1, kv[0])
        else:
            def key(kv):
                return -kv[1][0]
        for cname, child in sorted(node[1].items(), key=key):
            layout(child, cname, cx, depth + 1)
            cx += child[0] / total * (W - 2 * PAD)

    layout(root, "all", PAD, 0)

    def esc(s):
        return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")

    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
           f'font-family="monospace" font-size="11">',
           f'<rect width="{W}" height="{H}" fill="#f8f8f8"/>',
           f'<text x="{W // 2}" y="{PAD + 8}" text-anchor="middle" font-size="14">'
           f'xpuperf flamegraph — GPU time (total {total / 1e6:.1f} ms)</text>']
    for x, y, w, name, val in rects:
        label = esc(name[:max(1, int(w / 6.5))]) if w > 25 else ""
        svg.append(
            f'<g><title>{esc(name)} — {val / 1e6:.3f} ms '
            f'({100.0 * val / total:.2f}%)</title>'
            f'<rect x="{x:.2f}" y="{y}" width="{max(w, 0.3):.2f}" height="{RH - 1}" '
            f'fill="{color(name)}" rx="1"/>'
            f'<text x="{x + 2:.2f}" y="{y + 12}">{label}</text></g>')
    svg.append("</svg>")
    ensure_parent(args.output)
    with open(args.output, "w") as f:
        f.write("\n".join(svg))
    print(f"[xpuperf] flamegraph -> {args.output}", file=sys.stderr)


# ------------------------------------------------------------ interactive view

# CPU samples landing in these are "waiting for the GPU" — attribute them to the
# kernel that was running at the sample instant (bperf-style blocking subclass)
SYNC_RE = re.compile(r"cuda(Device|Stream|Event)Synchronize"
                     r"|cu(Ctx|Stream|Event)Synchronize"
                     r"|cudaMemcpy(?!Async)|cuMemcpy(?!Async)")


def clock_map(prof):
    """raw(CLOCK_MONOTONIC_RAW) ns -> CUPTI-timeline ns, from meta clk pairs."""
    for m in prof.metas:
        clk = m.get("clk")
        if clk and clk[1][1] > clk[0][1]:
            (c0, r0), (c1, r1) = clk
            scale = (c1 - c0) / (r1 - r0)
            return lambda r: int(c0 + (r - r0) * scale)
    return None


def load_cpu_samples(prof, indir, agg, fid, cmdmap):
    """Merge perf samples from record --with-perf into agg; returns CPU ns total."""
    path = os.path.join(indir, "cpu_samples.jsonl")
    if not os.path.exists(path):
        return 0
    try:
        with open(os.path.join(indir, "cpu_meta.json")) as f:
            period = json.load(f).get("period", DEFAULT_PERIOD)
    except OSError:
        period = DEFAULT_PERIOD
    raw2cupti = clock_map(prof)
    recs = sorted(prof.records, key=lambda r: r["b"])
    starts = [r["b"] for r in recs]
    maxdur = max((r["e"] - r["b"] for r in recs), default=0)
    total = 0
    with open(path) as f:
        for line in f:
            smp = json.loads(line)
            frames = []
            for fr in reversed(smp["f"]):  # perf is leaf-first; we want root-first
                mod = fr["m"]
                tag = "k" if mod.startswith("[kernel") else "."
                frames.append((fr["s"], os.path.basename(mod) or "?", tag))
            if (raw2cupti and recs
                    and any(SYNC_RE.search(fr["s"]) for fr in smp["f"])):
                t = raw2cupti(smp["t"])
                i = bisect.bisect_right(starts, t) - 1
                for j in range(i, -1, -1):
                    r = recs[j]
                    if r["b"] <= t < r["e"]:
                        frames.append((("[NPU-wait] " if is_npu(r["d"]) else "[GPU-wait] ")
                                       + prof.names[r["n"]],
                                       dev_name(r["d"]), dev_tag(r["d"], "w")))
                        break
                    if t - r["b"] > maxdur:
                        break
            # normalize the command by pid so perf's comm ("python3.10", driver
            # threads like "cuda-EvtHandlr") merges with the GPU side's exe name
            cmd = cmdmap.get(str(smp["p"]), smp["c"])
            key = (cmd, tuple(fid(*fr) for fr in frames), "c")
            a = agg.setdefault(key, [0, 0])
            a[0] += period
            a[1] += 1
            total += period
    return total

# ---------------------------------------------------------- Python sampling
#
# perf unwinds native frames only, so every Python function -- including the
# ones that never touch CUDA -- collapses into _PyEval_EvalFrameDefault. CPython
# 3.12 can emit perf trampolines for its own frames, but 3.10 (what most torch
# stacks still run on) cannot, so the interpreter stack has to come from a
# sampler that reads it directly. py-spy does that from outside the process at a
# fixed wall-clock rate, which is exactly the shape the grid wants.
#
# What py-spy does not give is an absolute clock: speedscope carries elapsed
# seconds from its own first sample. The anchor comes from data we already have
# -- the CUPTI callback records the Python stack *and* an exact CUPTI timestamp
# at every launch, so the shift that best matches py-spy's stream to those
# launch-site stacks is the shift that puts py-spy on the CUPTI timeline.

def py_series(indir):
    """[(t_rel_ns, stack)] change points from py-spy's chrome-trace output.

    speedscope was the obvious format and the wrong one: it stamps every sample
    with the nominal 1/rate, so its clock runs slow by whatever the sampler
    actually achieved and no shift -- or shift plus scale -- puts it back on real
    time (fitting the two halves of one run separately gave scales of 3.7 and
    1.4). chrometrace carries measured microseconds instead, as B/E pairs that
    replay into the stack in effect at any instant."""
    path = os.path.join(indir, "py_samples.json")
    if not os.path.exists(path):
        return [], 0
    with open(path) as f:
        events = json.load(f)
    if isinstance(events, dict):
        events = events.get("traceEvents", [])
    bytid = defaultdict(list)
    for e in events:
        if e.get("ph") in ("B", "E") and "ts" in e:
            bytid[e.get("tid")].append(e)
    if not bytid:
        return [], 0
    main = max(bytid.values(), key=len)      # the interpreter's main thread

    out, stack, i = [], [], 0
    while i < len(main):
        ts = main[i]["ts"]
        while i < len(main) and main[i]["ts"] == ts:
            e = main[i]
            if e["ph"] == "B":
                args = e.get("args") or {}
                stack.append((e.get("name") or "?", args.get("filename") or "?",
                              args.get("line") or 0))
            elif stack:
                stack.pop()
            i += 1
        out.append((int(ts * 1000), tuple(reversed(stack))))   # leaf first
    return out, 0


def py_align(prof, timeline, res=1_000_000):
    """Offset from py-spy's clock to the CUPTI clock, by cross-correlation.

    py-spy's timestamps are real but relative to its own start, so one offset is
    all that is missing. The signal used is the launch functions: the callback
    stacks say which Python functions issue CUDA, py-spy says when those were on
    the stack, and CUPTI says exactly when the GPU was busy. Returns
    (offset, confidence, pulses); confidence is peak/mean over all candidate
    offsets, so 1.0 means the correlation is flat and the fit means nothing."""
    if not timeline or not prof.records:
        return None, 0.0, 0
    launch = set()
    for r in prof.records[::max(1, len(prof.records) // 400)]:
        hit = prof.corr.get((str(r.get("pid")), r["c"]))
        if hit and hit[0] < len(prof.stacks):
            launch |= {f["sym"] for f in prof.stacks[hit[0]]
                       if f.get("mod") == "[python]" and f.get("sym")}
    if not launch:
        return None, 0.0, 0

    span = max(r["e"] for r in prof.records) - min(r["b"] for r in prof.records)
    duty = (sum(r["e"] - r["b"] for r in prof.records) / span) if span else 0.05
    # A name only carries timing information if it appears about as often as the
    # GPU is busy; `main` and `<module>` are on every stack and a bare
    # `<listcomp>` on a third of them, and including those flattens the peak.
    dur = defaultdict(int)
    total = timeline[-1][0] - timeline[0][0]
    for (t0, st), (t1, _) in zip(timeline, timeline[1:]):
        for nm in {f[0] for f in st}:
            dur[nm] += t1 - t0
    launch = {nm for nm in launch if dur[nm] < 4 * duty * total}
    hot = set()
    for (t0, st), (t1, _) in zip(timeline, timeline[1:]):
        if launch & {f[0] for f in st}:
            hot.update(range(t0 // res, t1 // res + 1))
    if len(hot) < 8:
        return None, 0.0, len(hot)

    busy = set()
    for r in prof.records:
        busy.update(range(r["b"] // res, r["e"] // res + 1))
    if not busy:
        return None, 0.0, len(hot)

    def scan(lo, hi, step):
        best, peak, tot, n = lo, -1, 0, 0
        s2 = lo
        while s2 <= hi:
            k = s2 // res
            hits = sum(1 for h in hot if h + k in busy)
            tot += hits
            n += 1
            if hits > peak:
                peak, best = hits, s2
            s2 += step
        return best, peak, (tot / n if n else 0)

    lo = min(busy) * res - max(hot) * res
    hi = max(busy) * res - min(hot) * res
    off, _, mean = scan(lo, hi, res * 10)
    off, peak, _ = scan(off - res * 10, off + res * 10, res)
    return off, (peak / mean if mean else 0.0), len(hot)


# ------------------------------------------------ common-timebase sampling
#
# perf's `task-clock -c N` fires once per N ns of *that thread's* CPU time, and
# weighted_samples() weights each GPU record by dur/period. Neither is a point
# sample on wall time: two threads never share an instant, a thread parked in
# cudaDeviceSynchronize produces no samples at all, and the GPU side has no
# instants to share in the first place. Fine for per-side totals, wrong for
# anything that pairs the sides at a moment.
#
# The grid fixes the instants first, then reads both sides at them. t_k is
# anchored at k*period on the absolute CUPTI timeline rather than at the run's
# start, so a coarser period is exactly a subset of a finer one: -c 2000000
# lands on every other point of -c 1000000, which is what makes two period
# options comparable instead of merely similar.

def cpu_series(prof, indir, main_only=True):
    """Per-tid sorted [(t_cupti, stack_id)] from perf samples, + stack table.

    Stacks are interned: a 7 s run repeats a few thousand distinct chains across
    ~190k samples, so holding them raw costs more than the whole trace."""
    path = os.path.join(indir, "cpu_samples.jsonl")
    raw2cupti = clock_map(prof)
    if not os.path.exists(path) or raw2cupti is None:
        return {}, [], DEFAULT_PERIOD
    tab, ids, series = [], {}, defaultdict(list)
    try:
        with open(os.path.join(indir, "cpu_meta.json")) as f:
            cpu_period = json.load(f).get("period", DEFAULT_PERIOD)
    except OSError:
        cpu_period = DEFAULT_PERIOD
    with open(path) as f:
        for line in f:
            smp = json.loads(line)
            if main_only and smp["tid"] != smp["p"]:
                continue
            if not smp["f"]:
                continue
            key = tuple((fr["s"], os.path.basename(fr["m"] or "?")) for fr in smp["f"])
            sid = ids.get(key)
            if sid is None:
                sid = ids[key] = len(tab)
                tab.append(key)
            series[smp["tid"]].append((raw2cupti(smp["t"]), sid))
    for v in series.values():
        v.sort()
    return series, tab, cpu_period


def phase_series(prof):
    """Sorted ([t], [name]) from xpuperf_mark(), for labelling grid points."""
    ts = [t for t, _, _ in prof.marks]
    ns = [n for _, n, _ in prof.marks]
    return ts, ns


def grid_samples(prof, indir, period, main_only=True):
    """Yield one dict per grid instant: {'t', 'gpu', 'cpu', 'phase'}.

    gpu   -- name of the record covering t_k on each device, or None when idle
    cpu   -- interned stack id of the last perf sample at or before t_k, held
             forward at most 2x perf's own sample period; None means the thread
             produced no sample across that span, i.e. it was off-CPU and
             there is genuinely no stack to read, which is a fact worth keeping
             rather than a gap to paper over
    phase -- last xpuperf_mark() at or before t_k
    """
    pysmp, _ = py_series(indir)
    pyanchor = pyscore = None
    pyts = [t for t, _ in pysmp]
    if pysmp:
        pyanchor, pyscore, _ = py_align(prof, pysmp)
    series, tab, cpu_period = cpu_series(prof, indir, main_only)
    # A perf sample stands for the thread's state until the next one arrives, so
    # staleness is bounded by perf's own period, not by the grid's. Tying it to
    # the grid made a 250 us grid report 75% off-CPU on a thread that never left
    # the CPU -- an artifact of reading faster than perf writes.
    hold = max(period, 2 * cpu_period)
    recs = sorted(prof.records, key=lambda r: r["b"])
    starts = [r["b"] for r in recs]
    maxdur = max((r["e"] - r["b"] for r in recs), default=0)
    have_gpu = any(not is_npu(r["d"]) for r in recs)
    have_npu = any(is_npu(r["d"]) for r in recs)
    pts, pns = phase_series(prof)

    lo = min([r["b"] for r in recs] + [v[0][0] for v in series.values() if v])
    hi = max([r["e"] for r in recs] + [v[-1][0] for v in series.values() if v])
    k0, k1 = -(-lo // period), hi // period          # ceil, floor

    cur = {tid: 0 for tid in series}
    for k in range(k0, k1 + 1):
        t = k * period
        # the latest-starting record covering t, on the GPUs and on the NPUs apart
        gpu = npu = None
        i = bisect.bisect_right(starts, t) - 1
        for j in range(i, -1, -1):
            r = recs[j]
            if r["b"] <= t < r["e"]:
                if is_npu(r["d"]):
                    npu = npu or prof.names[r["n"]]
                else:
                    gpu = gpu or prof.names[r["n"]]
                if (gpu or not have_gpu) and (npu or not have_npu):
                    break
            if t - r["b"] > maxdur:
                break
        cpu = None
        for tid, v in series.items():
            p = cur[tid]
            while p + 1 < len(v) and v[p + 1][0] <= t:
                p += 1
            cur[tid] = p
            if v and v[p][0] <= t and t - v[p][0] <= hold:
                cpu = v[p][1]
                break
        py = None
        if pyanchor is not None:
            i = bisect.bisect_right(pyts, t - pyanchor) - 1
            if i >= 0:
                py = pysmp[i][1]
        pi = bisect.bisect_right(pts, t) - 1
        yield {"t": t, "gpu": gpu, "npu": npu, "have_npu": have_npu,
               "cpu": cpu, "tab": tab, "py": py, "pyscore": pyscore,
               "phase": pns[pi] if pi >= 0 else None}


def cmd_grid(args):
    prof = load(args.input)
    rows = list(grid_samples(prof, args.input, args.period,
                            main_only=not args.all_threads))
    if not rows:
        sys.exit("xpuperf: no grid points — needs a trace with GPU records")
    tab = rows[0]["tab"]
    n = len(rows)
    span = (rows[-1]["t"] - rows[0]["t"]) / 1e9
    print(f"# xpuperf grid — {args.period} ns period, anchored at k*period on the "
          f"CUPTI timeline")
    print(f"# {n} instants over {span:.2f} s   "
          f"(both sides read at the same t_k, not merely at the same rate)")

    have_npu = rows[0]["have_npu"]
    busy = sum(1 for r in rows if r["gpu"])
    nbusy = sum(1 for r in rows if r["npu"])
    oncpu = sum(1 for r in rows if r["cpu"] is not None)
    both = sum(1 for r in rows if (r["gpu"] or r["npu"]) and r["cpu"] is not None)
    neither = sum(1 for r in rows if not (r["gpu"] or r["npu"]) and r["cpu"] is None)
    if have_npu:
        print(f"#\n# GPU busy at {100*busy/n:5.1f}%   NPU busy at {100*nbusy/n:5.1f}%"
              f"   CPU on-cpu at {100*oncpu/n:5.1f}%   a device and CPU at "
              f"{100*both/n:5.1f}%   none at {100*neither/n:5.1f}%")
    else:
        print(f"#\n# GPU busy at {100*busy/n:5.1f}%   CPU on-cpu at {100*oncpu/n:5.1f}%"
              f"   both at {100*both/n:5.1f}%   neither at {100*neither/n:5.1f}%")

    havepy = any(r.get("py") for r in rows)
    if havepy:
        c = rows[0].get("pyscore") or 0
        print(f"# python stacks from py-spy, anchored to the CUPTI clock by "
              f"cross-correlation with GPU busy time "
              f"(peak {c:.1f}x mean{'' if c >= 2 else ' — TOO FLAT, do not trust'})")

    by = defaultdict(lambda: [0, 0, 0, 0])       # phase -> [points, gpu, oncpu, npu]
    leaf = defaultdict(lambda: defaultdict(int))
    pyfn = defaultdict(lambda: defaultdict(int))
    for r in rows:
        p = r["phase"] or "(unmarked)"
        by[p][0] += 1
        by[p][1] += bool(r["gpu"])
        by[p][2] += r["cpu"] is not None
        by[p][3] += bool(r["npu"])
        if r["cpu"] is not None:
            leaf[p][tab[r["cpu"]][0][0]] += 1
        if r.get("py"):
            fn, fl, ln = r["py"][0]
            pyfn[p][f"{fn} ({os.path.basename(fl)}:{ln})"] += 1
    # the npu busy column only appears when the trace has NPU records
    npu_hdr = f"{'npu busy':>10}" if have_npu else ""
    print(f"\n{'phase':<18}{'grid pts':>9}{'share':>8}{'gpu busy':>10}{npu_hdr}"
          f"{'on-cpu':>9}   top cpu leaf at those instants")
    for p, (c, g, o, nb) in sorted(by.items(), key=lambda kv: -kv[1][0]):
        top = max(leaf[p].items(), key=lambda kv: kv[1]) if leaf[p] else ("-", 0)
        npu_col = f"{100*nb/c:>9.1f}%" if have_npu else ""
        print(f"{p:<18}{c:>9}{100*c/n:>7.1f}%{100*g/c:>9.1f}%{npu_col}{100*o/c:>8.1f}%"
              f"   {top[0][:34]} {100*top[1]/c:.0f}%")
        if havepy and pyfn[p]:
            pad = f"{'':>10}" if have_npu else ""
            for fn, k in sorted(pyfn[p].items(), key=lambda kv: -kv[1])[:3]:
                print(f"{'':<18}{'':>9}{'':>8}{'':>10}{pad}{'':>9}     py {100*k/c:4.0f}%  {fn}")

    if args.check_nesting:
        coarse = {r["t"] for r in grid_samples(prof, args.input, args.period * 2,
                                               main_only=not args.all_threads)}
        fine = {r["t"] for r in rows}
        miss = coarse - fine
        print(f"\n# nesting check: {len(coarse)} instants at {args.period*2} ns, "
              f"{len(miss)} of them absent from the {args.period} ns grid "
              f"({'subset' if not miss else 'NOT a subset'})")


VIEW_HTML = """<!doctype html>
<html><head><meta charset="utf-8"><title>xpuperf view</title>
<style>
  :root { --bg:#14181d; --fg:#d6d6d6; --dim:#7d8590; --bar:rgba(70,130,210,.28);
          --hl:#1f2630; --acc:#58a6ff; --gpu:#7ec97e; }
  * { box-sizing:border-box; }
  body { margin:0; background:var(--bg); color:var(--fg);
         font:14px/1.55 ui-monospace,Menlo,Consolas,monospace; }
  input, button { font-size:inherit; font-family:inherit; }
  header { padding:8px 14px; border-bottom:1px solid #2a3038; }
  header b { color:var(--acc); }
  header .meta { color:var(--dim); margin-top:2px; }
  nav { display:flex; gap:2px; padding:6px 14px 0; border-bottom:1px solid #2a3038; }
  .tab { padding:5px 14px; cursor:pointer; color:var(--dim);
         border:1px solid transparent; border-bottom:none; border-radius:6px 6px 0 0; }
  .tab.on { color:var(--fg); background:var(--hl); border-color:#2a3038; }
  .bar-ctl { display:flex; gap:8px; align-items:center; padding:8px 14px; }
  input[type=text] { background:#0d1117; color:var(--fg); border:1px solid #2a3038;
         border-radius:6px; padding:4px 8px; width:320px; outline:none; }
  input[type=text]:focus { border-color:var(--acc); }
  button { background:var(--hl); color:var(--fg); border:1px solid #2a3038;
         border-radius:6px; padding:4px 10px; cursor:pointer; }
  button:hover { border-color:var(--acc); }
  .pane { display:none; padding:4px 0 40px; }
  .pane.on { display:block; }
  .row { display:flex; align-items:baseline; white-space:nowrap; cursor:pointer;
         padding-right:14px; }
  .row:hover { filter:brightness(1.35); }
  .tw  { width:18px; color:var(--dim); flex:none; text-align:center; }
  .pct { width:64px; flex:none; text-align:right; color:var(--acc); }
  .ms  { width:92px; flex:none; text-align:right; color:var(--dim); }
  .nm  { margin-left:10px; overflow:hidden; text-overflow:ellipsis; }
  .nm.gpu { color:var(--gpu); }
  .nm .loc { color:var(--dim); }
  .hit { background:#7d5a1e; border-radius:3px; }
  .frow { display:flex; white-space:nowrap; cursor:pointer; align-items:baseline;
          padding-right:14px; }
  .frow:hover { background:var(--hl); }
  .fh { color:var(--dim); border-bottom:1px solid #2a3038; position:sticky; top:0;
        background:var(--bg); user-select:none; }
  .fh:hover { background:var(--bg); }
  .c-tw { width:24px; flex:none; text-align:center; color:var(--dim); }
  .c-ch, .c-self { width:84px; flex:none; text-align:right; }
  .more { color:var(--acc); cursor:pointer; padding:6px 0 6px 24px; }
  .more:hover { text-decoration:underline; }
  .c-cmd { width:110px; flex:none; padding-left:14px; overflow:hidden;
           text-overflow:ellipsis; color:var(--dim); }
  .c-mod { width:200px; flex:none; padding-left:14px; overflow:hidden;
           text-overflow:ellipsis; color:var(--dim); }
  .c-sym { flex:1; padding-left:14px; overflow:hidden; text-overflow:ellipsis; }
  .c-sym.gpu { color:var(--gpu); }
  .c-sym .tag { color:var(--acc); }
  .hi { color:#ff7b72; } .mid { color:#7ec97e; } .lo { color:var(--dim); }
  #evtog button.on, #grptog button.on { border-color:var(--acc); color:var(--acc); }
  .nocpu #evtog, .nocpu .c-cpu { display:none; }
  .onecmd .c-cmd { display:none; }
  #flamebox { position:relative; margin:8px 14px; }
  .fr { position:absolute; height:17px; border-radius:2px; overflow:hidden;
        color:#10131a; padding:0 3px; cursor:pointer; white-space:nowrap; }
  .fr:hover { filter:brightness(1.2); }
  kbd { background:var(--hl); border:1px solid #2a3038; border-radius:3px;
        padding:0 4px; color:var(--dim); }
</style></head><body>
<header>
  <span id="evtog" style="float:right">
    <button data-ev="g" class="on">GPU time</button>
    <button data-ev="c">CPU time</button>
  </span>
  <b>xpuperf view</b> — <span id="hdr-in"></span>
  <div class="meta" id="hdr-meta"></div>
</header>
<nav>
  <div class="tab on" data-pane="tree-pane">Callchain</div>
  <div class="tab" data-pane="flat-pane">Flat</div>
  <div class="tab" data-pane="flame-pane">Flamegraph</div>
</nav>

<div class="pane on" id="tree-pane">
  <div class="bar-ctl">
    <input type="text" id="q" placeholder="filter symbols…">
    <button id="exp">expand all (e)</button>
    <button id="col">collapse all (c)</button>
    <span style="color:var(--dim)">click a row to fold/unfold · <kbd>e</kbd>/<kbd>c</kbd></span>
  </div>
  <div id="tree"></div>
</div>

<div class="pane" id="flat-pane">
  <div class="bar-ctl">
    <span id="grptog"><button data-g="sym" class="on">Symbol</button><button
      data-g="par">Parent</button></span>
    <input type="text" id="fq" placeholder="filter symbols…  (태그로도 필터: G-k, G-io, G-w, py, k)">
    <span style="color:var(--dim)"><kbd>[.]</kbd> native · <kbd>[k]</kbd> OS kernel ·
      <kbd>[py]</kbd> Python · <kbd>[G-k]</kbd> GPU kernel · <kbd>[G-io]</kbd> memcpy/memset ·
      <kbd>[G-w]</kbd> GPU-wait 귀속 · <kbd>+</kbd> = 콜체인 펼치기 (%는 해당 심볼 기준)</span></div>
  <div class="frow fh" id="flat-hd">
    <span class="c-tw"></span>
    <span class="c-ch" data-k="gpu">GPU</span>
    <span class="c-ch c-cpu" data-k="cpu">CPU</span>
    <span class="c-self" data-k="self">Self</span>
    <span class="c-cmd" data-k="cmd">Command</span>
    <span class="c-mod" data-k="mod">Shared Object</span>
    <span class="c-sym" data-k="sym">Symbol</span>
  </div>
  <div id="flat"></div>
</div>

<div class="pane" id="flame-pane">
  <div class="bar-ctl">
    <button id="freset" style="display:none">reset zoom</button>
    <span style="color:var(--dim)">click a frame to zoom</span>
  </div>
  <div id="flamebox"></div>
</div>

<script>
const D = /*DATA*/null;
const T = D.total;
const F = D.frames;
const ms = v => (v/1e6).toFixed(v >= 1e7 ? 1 : 3);

const TC = D.totalCpu || 0;
if (!TC) document.body.classList.add('nocpu');
if (new Set(D.samples.map(s => s.cmd)).size <= 1)
  document.body.classList.add('onecmd');

// per-event callchain trees: g = GPU time (CUPTI), c = CPU time (perf)
function buildTree(evt){
  const root = {n:'all', v:0, cm:new Map()};
  for (const s of D.samples){
    if (s.e !== evt) continue;
    root.v += s.v;
    let lvl = root;
    for (const id of s.f){
      const nm = F[id].l;
      let n = lvl.cm.get(nm);
      if (!n) { n = {n:nm, v:0, cm:new Map()}; lvl.cm.set(nm, n); }
      n.v += s.v;
      lvl = n;
    }
  }
  (function fin(n){ n.c = [...n.cm.values()].sort((a,b) => b.v - a.v);
                    delete n.cm; n.c.forEach(fin);
                    n._open = root.v > 0 && n.v/root.v >= 0.05; })(root);
  return root;
}
const TREES = {g: buildTree('g'), c: buildTree('c')};
let ev = 'g';
const curTree = () => TREES[ev];
const curTotal = () => (ev === 'g' ? T : TC) || 1;

document.getElementById('hdr-in').textContent = D.input;
document.getElementById('hdr-meta').textContent =
  D.records + ' GPU records · ' + D.stacks + ' unique launch stacks · GPU time ' +
  ms(T) + ' ms' + (D.totalCpu ? ' · CPU time ' + ms(D.totalCpu) + ' ms (perf)' : '') +
  ' · ' + D.gpus.map(g => (g.dev >= 1000 ? 'NPU' + (g.dev - 1000) : 'GPU' + g.dev) + ' ' +
  (100*g.busy/g.wall).toFixed(1) + '% util').join(' · ');
document.querySelectorAll('#evtog button').forEach(b => b.onclick = () => {
  ev = b.dataset.ev;
  froot = null;
  document.querySelectorAll('#evtog button').forEach(x =>
    x.classList.toggle('on', x === b));
  renderTree();
  if (document.getElementById('flame-pane').classList.contains('on')) renderFlame();
});

// ------------------------------------------------------------------- tabs
document.querySelectorAll('.tab').forEach(t => t.onclick = () => {
  document.querySelectorAll('.tab').forEach(x => x.classList.remove('on'));
  document.querySelectorAll('.pane').forEach(x => x.classList.remove('on'));
  t.classList.add('on');
  document.getElementById(t.dataset.pane).classList.add('on');
  if (t.dataset.pane === 'flame-pane') renderFlame();
});

// ------------------------------------------------------------------- tree
let query = '';
const treeEl = document.getElementById('tree');

function renderTree(){
  const sub = n => n.n.toLowerCase().includes(query) || n.c.some(sub);
  const frag = document.createDocumentFragment();
  function walk(n, depth){
    if (query && !sub(n)) return;
    const p = 100*n.v/curTotal();
    const row = document.createElement('div');
    row.className = 'row';
    row.style.background =
      'linear-gradient(to right, var(--bar) ' + p + '%, transparent ' + p + '%)';
    row.style.paddingLeft = (depth*18 + 6) + 'px';
    const tw = document.createElement('span');
    tw.className = 'tw';
    tw.textContent = n.c.length ? (n._open ? '\\u25be' : '\\u25b8') : '\\u00b7';
    const pc = document.createElement('span');
    pc.className = 'pct'; pc.textContent = p.toFixed(2) + '%';
    const tm = document.createElement('span');
    tm.className = 'ms'; tm.textContent = ms(n.v) + 'ms';
    const nm = document.createElement('span');
    nm.className = 'nm' + (/^\\[(GPU|NPU)/.test(n.n) ? ' gpu' : '');
    const m = n.n.match(/^(.*?)(  \\(.*\\))?$/);
    nm.textContent = m[1];
    if (m[2]) { const l = document.createElement('span');
                l.className = 'loc'; l.textContent = m[2]; nm.appendChild(l); }
    if (query && n.n.toLowerCase().includes(query)) nm.classList.add('hit');
    nm.title = n.n;
    row.append(tw, pc, tm, nm);
    row.onclick = () => { if (n.c.length) { n._open = !n._open; renderTree(); } };
    frag.appendChild(row);
    if (n._open || (query && n.c.some(sub))) n.c.forEach(c => walk(c, depth+1));
  }
  curTree().c.forEach(c => walk(c, 0));
  treeEl.replaceChildren(frag);
}

function setAll(n, o){ n._open = o; n.c.forEach(c => setAll(c, o)); }
document.getElementById('exp').onclick = () => { setAll(curTree(), true); renderTree(); };
document.getElementById('col').onclick = () => { setAll(curTree(), false); renderTree(); };
document.getElementById('q').oninput = e => {
  query = e.target.value.toLowerCase(); renderTree(); };
document.addEventListener('keydown', e => {
  if (e.target.tagName === 'INPUT') return;
  if (e.key === 'e') { setAll(curTree(), true); renderTree(); }
  if (e.key === 'c') { setAll(curTree(), false); renderTree(); }
});

// ------------------------------------------------------------------- flat
// perf-report-style rows: every symbol (CPU and GPU) with inclusive overhead
// per event (GPU% of GPU time, CPU% of CPU time), expandable to caller chains
const FLAT = (() => {
  const rows = new Map();
  for (const s of D.samples){
    const seen = new Set();
    const gpu = s.e === 'g';
    s.f.forEach((id, i) => {
      const k = s.cmd + '\\u0000' + id;
      let r = rows.get(k);
      if (!r) { r = {cmd:s.cmd, id, ig:0, ic:0, sg:0, sc:0, n:0, hc:false,
                     open:false, cal:null};
                rows.set(k, r); }
      if (i > 0) r.hc = true;
      if (!seen.has(k)) { if (gpu) r.ig += s.v; else r.ic += s.v; seen.add(k); }
    });
    const r = rows.get(s.cmd + '\\u0000' + s.f[s.f.length-1]);
    if (gpu) { r.sg += s.v; r.n += s.n; } else r.sc += s.v;
  }
  return [...rows.values()];
})();
// perf --sort parent 방식: 각 샘플을 호출자 하나(가장 깊은 [py] 프레임, 없으면
// 가장 깊은 native 프레임)에 귀속 — 파티션이라 inclusive 중복 집계가 없다
const PARENT = D.samples.map(s => {
  let py = -1, cpu = -1;
  s.f.forEach((id, i) => {
    const f = F[id];
    if (f.t === 'py') py = i;
    else if (f.t === '.' && f.m !== 'cuda-api' && f.m !== 'npu-api') cpu = i;
  });
  return py >= 0 ? py : cpu;
});
const PFLAT = (() => {
  const rows = new Map();
  D.samples.forEach((s, si) => {
    const i = PARENT[si];
    const id = i >= 0 ? s.f[i] : -1;
    const k = s.cmd + '\\u0000' + id;
    let r = rows.get(k);
    if (!r) { r = {cmd:s.cmd, id, ig:0, ic:0, sg:0, sc:0, n:0, hc:true,
                   open:false, cal:null, parent:true};
              rows.set(k, r); }
    if (s.e === 'g') { r.ig += s.v; r.n += s.n; } else r.ic += s.v;
  });
  return [...rows.values()];
})();
let grp = 'sym';
const fInfo = r => F[r.id] || {l:'[unknown parent]', m:'?', t:'.'};

let sortKey = 'gpu', sortAsc = false, flatQuery = '', flatLimit = 100;
const keyOf = r => ({gpu:r.ig, cpu:r.ic, self:r.sg + r.sc, cmd:r.cmd,
                     mod:fInfo(r).m, sym:fInfo(r).l})[sortKey];
const pcls = p => p >= 5 ? 'hi' : p >= 0.5 ? 'mid' : 'lo';

// what a parent spent its time on: callee subtree below the parent frame
function calleeTree(r){
  const root = {v:0, c:new Map()};
  D.samples.forEach((s, si) => {
    const i = PARENT[si];
    if (s.cmd !== r.cmd || (i >= 0 ? s.f[i] : -1) !== r.id) return;
    root.v += s.v;
    let lvl = root;
    for (let j = i + 1; j < s.f.length; j++){
      let n = lvl.c.get(s.f[j]);
      if (!n) { n = {v:0, c:new Map(), _open:false}; lvl.c.set(s.f[j], n); }
      n.v += s.v;
      lvl = n;
    }
  });
  return root;
}

function callerTree(r){
  const root = {v:0, c:new Map()};
  for (const s of D.samples){
    if (s.cmd !== r.cmd) continue;
    const i = s.f.indexOf(r.id);
    if (i < 0) continue;
    root.v += s.v;
    let lvl = root;
    for (let j = i-1; j >= 0; j--){
      let n = lvl.c.get(s.f[j]);
      if (!n) { n = {v:0, c:new Map(), _open:false}; lvl.c.set(s.f[j], n); }
      n.v += s.v;
      lvl = n;
    }
  }
  return root;
}

function span(cls, txt){
  const s = document.createElement('span');
  s.className = cls; s.textContent = txt;
  return s;
}

function renderFlat(){
  const el = document.getElementById('flat');
  const rows = (grp === 'par' ? PFLAT : FLAT).filter(r =>
      (fInfo(r).l + ' ' + fInfo(r).m + ' [' + fInfo(r).t + '] ' + r.cmd)
        .toLowerCase().includes(flatQuery))
    .sort((a,b) => {
      const x = keyOf(a), y = keyOf(b);
      const c = typeof x === 'string' ? x.localeCompare(y) : x - y;
      return sortAsc ? c : -c;
    });
  const frag = document.createDocumentFragment();
  for (const r of rows.slice(0, flatLimit)){
    const f = fInfo(r);
    const row = document.createElement('div');
    row.className = 'frow';
    row.appendChild(span('c-tw', r.hc ? (r.open ? '\\u2212' : '+') : ' '));
    const pg = 100*r.ig/(T || 1), pc = TC ? 100*r.ic/TC : 0;
    const ps = r.sg ? 100*r.sg/(T || 1) : (TC ? 100*r.sc/TC : 0);
    row.appendChild(span('c-ch ' + pcls(pg), r.ig ? pg.toFixed(2) + '%' : ''));
    row.appendChild(span('c-ch c-cpu ' + pcls(pc), r.ic ? pc.toFixed(2) + '%' : ''));
    row.appendChild(span('c-self ' + pcls(ps), (r.sg || r.sc) ? ps.toFixed(2) + '%' : ''));
    row.appendChild(span('c-cmd', r.cmd));
    const mod = span('c-mod', f.m); mod.title = f.m;
    row.appendChild(mod);
    const sym = span('c-sym' + (/^[GN]-/.test(f.t) ? ' gpu' : ''), '');
    sym.appendChild(span('tag', '[' + f.t + '] '));
    sym.appendChild(document.createTextNode(
      /^[GN]-/.test(f.t) ? f.l.replace(/^\\[(GPU|NPU)\\] /, '') : f.l));
    sym.title = f.l;
    row.appendChild(sym);
    row.onclick = () => {
      if (!r.hc) return;
      r.open = !r.open;
      if (r.open && !r.cal) r.cal = r.parent ? calleeTree(r) : callerTree(r);
      renderFlat();
    };
    frag.appendChild(row);
    if (r.open && r.cal) renderCal(r.cal, 1, frag, r.ig + r.ic);
  }
  if (rows.length > flatLimit){
    const m = document.createElement('div');
    m.className = 'more';
    m.textContent = '\\u2026 ' + (rows.length - flatLimit) + '개 더 있음 \\u2014 전체 보기';
    m.onclick = () => { flatLimit = Infinity; renderFlat(); };
    frag.appendChild(m);
  } else if (flatLimit === Infinity && rows.length > 100){
    const m = document.createElement('div');
    m.className = 'more';
    m.textContent = '상위 100개만 보기';
    m.onclick = () => { flatLimit = 100; renderFlat(); };
    frag.appendChild(m);
  }
  el.replaceChildren(frag);
}

function renderCal(node, depth, frag, base){
  const kids = [...node.c.entries()].sort((a,b) => b[1].v - a[1].v);
  for (const [id, n] of kids){
    const row = document.createElement('div');
    row.className = 'frow';
    row.style.paddingLeft = (depth*22) + 'px';
    row.appendChild(span('c-tw', n.c.size ? (n._open ? '\\u2212' : '+') : '\\u00b7'));
    const p = 100*n.v/(base || 1);
    row.appendChild(span('c-ch ' + pcls(p), p.toFixed(2) + '%'));
    const nm = span('nm', F[id].l);
    nm.title = F[id].l;
    nm.style.marginLeft = '14px';
    row.appendChild(nm);
    row.onclick = e => {
      e.stopPropagation();
      if (n.c.size) { n._open = !n._open; renderFlat(); }
    };
    frag.appendChild(row);
    if (n._open) renderCal(n, depth+1, frag, base);
  }
}

document.querySelectorAll('#flat-hd [data-k]').forEach(h => h.onclick = () => {
  const k = h.dataset.k;
  if (k === sortKey) sortAsc = !sortAsc;
  else { sortKey = k; sortAsc = (k === 'cmd' || k === 'mod' || k === 'sym'); }
  renderFlat();
});
document.getElementById('fq').oninput = e => {
  flatQuery = e.target.value.toLowerCase(); renderFlat(); };
document.querySelectorAll('#grptog button').forEach(b => b.onclick = () => {
  grp = b.dataset.g;
  document.querySelectorAll('#grptog button').forEach(x =>
    x.classList.toggle('on', x === b));
  renderFlat();
});
renderFlat(); renderTree();

// ------------------------------------------------------------------- flame
let froot = null;
function renderFlame(){
  const el = document.getElementById('flamebox');
  el.replaceChildren();
  const root = froot || curTree();
  const depthOf = n => 1 + Math.max(0, ...n.c.map(depthOf));
  const H = 18, W = el.clientWidth || 1200;
  el.style.height = (depthOf(root)*H) + 'px';
  function color(name){
    let h = 0; for (const ch of name) h = (h*31 + ch.charCodeAt(0)) >>> 0;
    if (name.startsWith('[GPU')) return 'hsl(' + (100+h%40) + ',50%,' + (52+h%12) + '%)';
    if (name.startsWith('[NPU')) return 'hsl(' + (205+h%30) + ',55%,' + (55+h%12) + '%)';
    if (/Launch|Memcpy|Memset/.test(name))
      return 'hsl(' + (42+h%16) + ',75%,' + (55+h%10) + '%)';
    return 'hsl(' + (8+h%26) + ',65%,' + (58+h%12) + '%)';
  }
  function lay(n, x0, x1, depth){
    const w = x1 - x0;
    if (w < 0.8) return;
    const d = document.createElement('div');
    d.className = 'fr';
    d.style.cssText = 'left:' + x0 + 'px;width:' + Math.max(w-1, .5) + 'px;top:' +
      depth*H + 'px;background:' + color(n.n);
    d.title = n.n + ' \\u2014 ' + ms(n.v) + ' ms (' +
      (100*n.v/curTotal()).toFixed(2) + '% of total)';
    if (w > 40) d.textContent = n.n;
    d.onclick = () => { froot = n === curTree() ? null : n; renderFlame(); };
    el.appendChild(d);
    let cx = x0;
    for (const c of n.c) { const cw = c.v/n.v*w; lay(c, cx, cx+cw, depth+1); cx += cw; }
  }
  lay(root, 0, W, 0);
  const rst = document.getElementById('freset');
  rst.style.display = froot ? '' : 'none';
  rst.onclick = () => { froot = null; renderFlame(); };
}
addEventListener('resize', () => {
  if (document.getElementById('flame-pane').classList.contains('on')) renderFlame();
});
</script></body></html>
"""


def cmd_view(args):
    prof = load(args.input)
    if getattr(args, "request", None):
        filter_to_request(prof, args.request)
    symbolize(prof)
    cmdmap = {str(m.get("pid")): (os.path.basename(m.get("exe") or "") or "?")
              for m in prof.metas}
    frame_ids = {}
    frames_tbl = []

    def fid(l, m, t):
        key = (l, m, t)
        if key not in frame_ids:
            frame_ids[key] = len(frames_tbl)
            frames_tbl.append({"l": l, "m": m, "t": t})
        return frame_ids[key]

    # aggregate identical (command, stack) samples; the UI derives the callchain
    # tree, perf-style flat table and flamegraph from these. Full names always;
    # the UI truncates with CSS ellipsis + tooltip.
    agg = {}
    for r in prof.records:
        dur = r["e"] - r["b"]
        if dur <= 0:
            continue
        frames = build_frames(prof, r, full_names=True, show_loc=not args.no_lines)
        # npu-import's npu<pid> is process <pid>
        key = (cmdmap.get(r["pid"][3:] if r["pid"].startswith("npu") else r["pid"], "?"),
               tuple(fid(f["l"], f["m"], f["t"]) for f in frames), "g")
        a = agg.setdefault(key, [0, 0])
        a[0] += dur
        a[1] += 1
    if args.idle:
        for dev, (wall, busy) in device_windows(prof).items():
            gap = wall - busy
            if gap > 0:
                key = ("-", (fid(f"[{dev_title(dev)} idle]", dev_name(dev),
                                 dev_tag(dev, "idle")),), "g")
                agg.setdefault(key, [0, 0])[0] += gap
    if not agg:
        sys.exit("xpuperf: no GPU activity recorded")
    cpu_total = load_cpu_samples(prof, args.input, agg, fid, cmdmap)
    samples = [{"cmd": c, "f": list(fs), "v": a[0], "n": a[1], "e": e}
               for (c, fs, e), a in agg.items()]
    total_ns = sum(s["v"] for s in samples if s["e"] == "g")

    data = {
        "frames": frames_tbl,
        "samples": samples,
        "total": total_ns,
        "totalCpu": cpu_total,
        "records": len(prof.records),
        "stacks": len(prof.stacks),
        "period": args.period,
        "gpus": [{"dev": d, "wall": w, "busy": b}
                 for d, (w, b) in sorted(device_windows(prof).items())],
        "input": os.path.abspath(args.input),
    }
    # escape "</" so kernel names like foo<bar/baz> can't terminate the script tag
    html = VIEW_HTML.replace("/*DATA*/null", json.dumps(data).replace("</", "<\\/"))

    if args.output:
        ensure_parent(args.output)
        with open(args.output, "w") as f:
            f.write(html)
        print(f"[xpuperf] view -> {args.output}", file=sys.stderr)
        return

    import http.server

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):
            body = html.encode()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *a):
            pass

    try:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), Handler)
    except OSError:
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    port = srv.server_address[1]
    print(f"[xpuperf] serving {args.input} at http://localhost:{port}/  "
          f"(Ctrl-C to stop)", file=sys.stderr)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


# ----------------------------------------------------------------------- main

def main():
    p = argparse.ArgumentParser(prog="xpuperf", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    pr = sub.add_parser("record", help="run a command under the CPU/GPU/NPU tracer")
    pr.add_argument("-o", "--output", default=DEFAULT_DATA)
    pr.add_argument("--mode", choices=["sample", "trace"], default="sample",
                    help="one switch for CPU, GPU and NPU at one period -c (default "
                         "sample); both sample the CPU with perf and keep every GPU kernel "
                         "and NPU task. sample: one callchain per thread per period, "
                         "NPU op mix from --npu-detail tasks. trace: a callchain for "
                         "every launch, every NPU op from the SDK profiler")
    pr.add_argument("-c", "--period", type=int, default=DEFAULT_PERIOD,
                    help="--mode period in ns (default 1000000 = 1ms)")
    pr.add_argument("--gpu-duty", default=None, metavar="ON:PERIOD",
                    help="record GPU kernel activity ON ms of every PERIOD ms (e.g. "
                         "20:200): HF generate +17%% -> +8%%; GPU times then cover "
                         "that share and deep callchains are coarse")
    pr.add_argument("--with-perf", action="store_true",
                    help="also sample CPU time with `perf record` and merge in view")
    pr.add_argument("--perf-period", type=int, default=DEFAULT_PERIOD,
                    help="ns of CPU time per perf sample (default 1000000 = 1ms)")
    pr.add_argument("--with-py", action="store_true",
                    help="also sample the Python stack with py-spy; perf cannot "
                         "unwind interpreter frames, so this is the only way "
                         "CPU-only Python code gets a name")
    pr.add_argument("--py-rate", type=int, default=1000,
                    help="py-spy samples per second (default 1000 = 1ms, the "
                         "default grid period)")
    pr.add_argument("--call-graph", default="fp",
                    help="perf callchain mode: fp|dwarf|lbr (default fp)")
    pr.add_argument("--npu", action="store_true",
                    help="(always on) FuriosaAI RNGD NPU: per-task device time from "
                         "the PE hardware counters, launch sites from the host calls; "
                         "imported as NPU records after the run. Graphs compiled by "
                         "furiosa-torch also get their FLOPs and DRAM plan from the "
                         "compiler summary (XPUPERF_NPU_SUMMARY=0: off)")
    pr.add_argument("--npu-period", type=lambda v: max(10, int(v)), default=20,
                    metavar="US", help="PE counter poll period (default 20)")
    pr.add_argument("--npu-detail", type=lambda v: max(0, int(v)), default=5, metavar="N",
                    help="op detail: trace N tasks of each program with the SDK profiler "
                         "and project the op mix onto the rest (default 5, 0 = per-task "
                         "records only)")
    pr.add_argument("--npu-trace", action="store_true",
                    help="per-op device timeline from the Furiosa SDK profiler instead "
                         "(+18%% on resnet18)")
    pr.add_argument("cmdline", nargs=argparse.REMAINDER)
    pr.set_defaults(func=cmd_record)

    def common(sp, output=None):
        sp.add_argument("-i", "--input", default=DEFAULT_DATA)
        sp.add_argument("-c", "--period", type=int, default=DEFAULT_PERIOD,
                        help="ns of GPU time per sample (default 1000000 = 1ms)")
        sp.add_argument("--idle", action="store_true",
                        help="include [GPU idle] pseudo-samples")
        sp.add_argument("--full-names", action="store_true",
                        help="do not truncate long kernel names")
        sp.add_argument("--no-lines", action="store_true",
                        help="omit file:line annotations on CPU frames")
        sp.add_argument("--request", default=None, metavar="ID",
                        help="restrict to GPU records overlapping request ID "
                             "(ids from `xpuperf requests`)")
        sp.add_argument("--by-request", action="store_true",
                        help="prefix each stack with its request id, so requests "
                             "stand apart instead of merging into one column")
        if output is not None:
            sp.add_argument("-o", "--output", default=output)

    pp = sub.add_parser("report", help="perf-report-style flat + callchain view")
    common(pp)
    pp.add_argument("--min-pct", type=float, default=0.5)
    pp.set_defaults(func=cmd_report)

    pt = sub.add_parser("tui", help="perf-report-style interactive terminal browser")
    common(pt)
    pt.add_argument("--topdown", action="store_true",
                    help="start in top-down call-order view (toggle with 'g')")
    pt.add_argument("--sort", choices=SORTS, default="overhead",
                    help="row order within each level (cycle with 's')")
    pt.add_argument("--no-fold", action="store_true",
                    help="show every pass-through frame on its own row (toggle 'f')")
    pt.set_defaults(func=cmd_tui)

    ps = sub.add_parser("script", help="perf-script-style per-sample dump")
    common(ps)
    ps.add_argument("--limit", type=int, default=10000)
    ps.set_defaults(func=cmd_script)

    pf = sub.add_parser("folded", help="folded stacks for flamegraph.pl/speedscope")
    common(pf, output=None)
    pf.add_argument("-o", "--output", default=None)
    pf.set_defaults(func=cmd_folded)

    pg = sub.add_parser("flamegraph", help="self-contained SVG flamegraph")
    common(pg, output=None)
    pg.add_argument("-o", "--output", default=os.path.join("outputs", "gpu_flame.svg"))
    pg.set_defaults(func=cmd_flamegraph)

    pv = sub.add_parser("view", help="interactive HTML viewer on localhost")
    common(pv)
    pv.add_argument("-p", "--port", type=int, default=8123)
    pv.add_argument("-o", "--output", default=None,
                    help="write standalone HTML file instead of serving")
    pv.set_defaults(func=cmd_view)

    pq = sub.add_parser("requests",
                        help="per-request GPU time table from req:* marks")
    pq.add_argument("-i", "--input", default=DEFAULT_DATA)
    pq.add_argument("--kernels", type=int, default=0, metavar="N",
                    help="also show top-N kernels per request (share-weighted)")
    pq.add_argument("--sort", choices=["time", "gpu"], default="time",
                    help="row order: arrival time (default) or gpu-share")
    pq.add_argument("--top", type=int, default=50,
                    help="max rows (default 50)")
    pq.set_defaults(func=cmd_requests)

    pw = sub.add_parser("whatif", help="COZ-style virtual-speedup what-if analysis")
    pw.add_argument("-i", "--input", default=DEFAULT_DATA)
    pw.add_argument("--target", default=None,
                    help="kernel:<substr> | stream:<dev>:<id> | gpu:<dev>; "
                         "omit to rank all targets")
    pw.add_argument("--speedup", type=float, default=20.0,
                    help="virtual speedup %% for ranking mode (default 20)")
    pw.add_argument("--speedups", default="10,20,30,40,50,60,70,80,90,100",
                    help="comma-separated %% sweep for --target curve mode")
    pw.add_argument("--top", type=int, default=12,
                    help="kernels to rank (default 12)")
    pw.set_defaults(func=cmd_whatif)

    pg = sub.add_parser("grid", help="read CPU and GPU at the same wall-clock instants")
    pg.add_argument("-i", "--input", default=DEFAULT_DATA)
    pg.add_argument("-c", "--period", type=int, default=DEFAULT_PERIOD,
                    help="ns between grid instants (default 1000000 = 1ms). "
                         "Instants are k*period on the CUPTI timeline, so a "
                         "coarser period is a subset of a finer one")
    pg.add_argument("--all-threads", action="store_true",
                    help="read any thread at t_k, not just the main thread "
                         "(BLAS pools spin, and then swamp the reading)")
    pg.add_argument("--check-nesting", action="store_true",
                    help="verify the 2x-coarser grid is a strict subset")
    pg.set_defaults(func=cmd_grid)

    pc = sub.add_parser("coz", help="report online COZ experiment results")
    pc.add_argument("-i", "--input", default=DEFAULT_DATA)
    pc.set_defaults(func=cmd_coz)

    pn = sub.add_parser("npu-import",
                        help="turn record --npu's Furiosa trace into NPU records")
    pn.add_argument("-i", "--input", default=DEFAULT_DATA)
    pn.set_defaults(func=cmd_npu_import)

    args = p.parse_args()
    if args.func is cmd_record:
        if args.cmdline and args.cmdline[0] == "--":
            args.cmdline = args.cmdline[1:]
        if not args.cmdline:
            p.error("record: missing command (xpuperf record -- <cmd> [args...])")
    ret = args.func(args)
    if args.func is cmd_npu_import:
        sys.exit(ret)


if __name__ == "__main__":
    main()
