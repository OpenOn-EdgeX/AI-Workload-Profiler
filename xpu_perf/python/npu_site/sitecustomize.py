"""xpuperf NPU side, loaded at interpreter start by `xpuperf record --npu`.

record puts this directory first on PYTHONPATH, so CPython imports it as
sitecustomize before the traced program runs. (Per-task device time comes from
the tracer itself, which polls the PE hardware counters; nothing here.)

1. Launch sites. Each submission to the FuriosaAI runtime is recorded with its
   span and callchain -- the NPU's equivalent of a CUDA launch site -- by the
   tracer (libxpuperf.so, already preloaded). Two ways, XPUPERF_NPU_HOOK:

   wrap (default)  wraps the submit paths -- furiosa-torch's Runnable.forward
                   and TpModule.forward, furiosa-llm's LLM.generate -- in a
                   Python function that calls xpuperf_npu_begin/end. Costs a
                   few us per submission and nothing anywhere else.
   profile         installs a C-level profile hook (xpuperf_npu_install) on
                   every thread that records any call into a furiosa built-in
                   method. Needs no knowledge of the framework, but a profile
                   hook puts CPython on its slow path for every call in the
                   process: +5% on a GPU+NPU resnet18 loop.
   off             neither; device time only.

2. Op detail. The counters give one span per task; what runs inside a task
   (TuExec, DMA, ParallelCopy ...) only the Furiosa SDK Profiler sees, at
   +18% while it runs. Two ways:

   XPUPERF_NPU_DETAIL=N (default 5, wrap mode) samples it: each Runnable's
   submissions 2..N+1 (the first is warm-up) run under a Profiler, written
   to <pid>.npu_sample.<k>.json; npu-import spreads that op mix over the
   program's other tasks. Closing a window costs ~40 ms, once.
   XPUPERF_NPU_SCOPE=full (record --npu-trace) traces everything instead:
   one Profiler from backend registration to exit, <pid>.npu_trace.json.

   The traced program must not start a Profiler of its own: the SDK allows
   one per process. The detail level is op/DMA: Profiler(path,
   scope=ProfileScope.Full) on furiosa-torch 2026.3; 2026.4 dropped
   ProfileScope and reads FURIOSA_TORCH_PROFILE (trace / info / error), which
   this sets to trace at startup unless the program set it. Task level
   (TaskOnly / info) is not offered: its task spans carry no duration on
   2026.3.0.

3. Program names for furiosa-llm. Its native engine runs prefill and decode
   inside one LLM.generate call, as programs per layer ("Tokenwise", "Attention"
   buckets). Its EDF profiler logs every program run with its cycles, at no
   measurable cost (qwen2.5-0.5b, 64 tokens: 502/520 vs 514/492 ms); this turns
   it on (TUC_PROFILE_LEVEL=info, EDF_PROFILER_OUTPUT_PATH=<pid>.npu_edf.csv)
   unless XPUPERF_NPU_EDF=0 or the program set either itself, and npu-import
   names each counter task after its program. It cannot run alongside
   FURIOSA_PROFILER_OUTPUT_PATH, so that one being set turns it off too.

4. FLOPs and the DRAM plan per compiled graph. The RNGD counters say how long
   a task ran, not what it computed. furiosa-torch's compiler can write a
   summary of each graph it compiles into its cache entry
   (<cache>/<key>/summary/): per-operator effective_mac_count, which counts
   2 per multiply-accumulate (a 3x3 512->512 conv at 7x7: 231,211,008 =
   2 x 115,605,504), so its sum is the graph's FLOPs; and the DRAM the graph
   is laid out in (io, weight, stack, inter-chip stack). This turns the
   summary on in the cache config (XPUPERF_NPU_SUMMARY=0 leaves it off),
   finds each compiled graph's entry by its binary, writes one line per graph
   to <pid>.npu_graphs.jsonl, and tags each submission with its graph, so
   npu-import can count runs and busy time per graph. The summary flag is
   part of the cache key: a graph cached without it compiles once more.

A sitecustomize that this one shadows is still run, so an environment that
ships its own keeps working.
"""
import atexit
import ctypes
import functools
import glob
import importlib.abc
import importlib.util
import json
import os
import sys
import threading
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))


def _log(msg):
    print(f"[xpuperf] {msg}", file=sys.stderr, flush=True)


def _chain():
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == _HERE:
            continue
        path = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_xpuperf_chained_site", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return


# PyDLL, not CDLL, for every call into the tracer: the callchain capture reads
# the interpreter's frames, which needs the GIL held across the call
def _tracer(name):
    try:
        return getattr(ctypes.PyDLL(None), name)
    except AttributeError:
        _log("libxpuperf.so is not preloaded -- NPU launch sites not recorded")
        return None


def _install_profile_hook():
    install = _tracer("xpuperf_npu_install")
    if install is None:
        return
    install.restype = ctypes.c_int
    if install() != 0:
        _log("xpuperf_npu_install failed -- NPU launch sites not recorded")
        return

    # Threads started later get a one-shot Python profile function whose first
    # event swaps in the C hook for that thread.
    def trampoline(frame, event, arg):
        install()

    threading.setprofile(trampoline)


class _DetailSampler:
    """Runs a few submissions of each program under the SDK Profiler.

    One window at a time (the SDK allows one Profiler): a program whose turn
    comes while another's window is open waits for its next submission."""

    def __init__(self, tasks):
        self.tasks = tasks
        self.seen = {}        # program key -> submissions so far
        self.done = set()     # programs already sampled
        self.window = None    # (key, profiler, last submission number)
        self.k = 0

    def before(self, key):
        n = self.seen.get(key, 0) + 1
        self.seen[key] = n
        if self.window is None and n >= 2 and key not in self.done:
            p = _profiler_open(f"{os.getpid()}.npu_sample.{self.k}.json", quiet=True)
            if p is not None:
                self.window = (key, p, n + self.tasks - 1)
                self.k += 1

    def after(self, key):
        if self.window is not None and self.window[0] == key and \
                self.seen[key] >= self.window[2]:
            self.close()

    def close(self):
        if self.window is None:
            return
        key, p, _ = self.window
        self.window = None
        self.done.add(key)
        _profiler_close(p)


def _wrap_calls(owner, attrs, begin, end):
    """Wraps owner.<attr> for each attr in xpuperf_npu_begin/end."""
    for attr in attrs:
        orig = owner.__dict__.get(attr)
        if orig is None or getattr(orig, "_xpuperf", False):
            continue
        label = f"{owner.__name__}.{attr}".encode()

        def make(orig, label):
            @functools.wraps(orig)
            def call(*args, **kwargs):
                begin(label, 1)  # 1: leave this wrapper's frame out of the callchain
                try:
                    return orig(*args, **kwargs)
                finally:
                    end()
            call._xpuperf = True
            return call

        setattr(owner, attr, make(orig, label))


def _tracer_calls():
    begin, end = _tracer("xpuperf_npu_begin"), _tracer("xpuperf_npu_end")
    if begin is None or end is None:
        return None, None
    begin.argtypes, begin.restype = [ctypes.c_char_p, ctypes.c_int], None
    end.argtypes, end.restype = [], None
    return begin, end


_graph_of = {}     # id(compiled program) -> graph number in npu_graphs.jsonl
_graph_keep = []   # the programs themselves, so their ids are not reused
_graph_by_entry = {}  # cache entry -> graph number: a cache hit is the same graph


def _user_site():
    """file:line of the innermost frame in the program's own code."""
    for fr in reversed(traceback.extract_stack()[:-2]):
        f = fr.filename
        if f.startswith("<") or f == __file__ or "site-packages" in f or "/lib/python3." in f:
            continue
        return f"{os.path.basename(f)}:{fr.lineno}"
    return "?"


def _summary_entry(root, blob):
    """The cache entry, newest first, whose output.bin holds this binary and
    that has a summary."""
    found = glob.glob(os.path.join(root, "*", "summary", "summary.json")) + \
        glob.glob(os.path.join(root, "*", "*", "summary", "summary.json"))
    found.sort(key=lambda p: os.stat(p).st_mtime, reverse=True)
    for sj in found:
        entry = os.path.dirname(os.path.dirname(sj))
        try:
            with open(os.path.join(entry, "output.bin"), "rb") as f:
                if blob in f.read():
                    return entry
        except OSError:
            pass
    return None


def _summary_numbers(entry):
    """FLOPs (padded too), DRAM plan and estimated cycles from a summary."""
    with open(os.path.join(entry, "summary", "summary.json")) as f:
        js = json.load(f)
    st = js.get("rlir_stats") or js.get("lir_stats") or {}
    dram = st.get("dram_usage_by_kind") or {}
    flops = flops_hw = 0
    hdr, einsum = None, False
    # per-operator counts are only in the log's "Einsum operators" table
    with open(os.path.join(entry, "summary", "summary.log")) as f:
        for line in f:
            if line.startswith("- "):
                einsum, hdr = line.startswith("- Einsum operators"), None
                continue
            if not einsum or not line.startswith("|"):
                continue
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if "effective_mac_count" in cells:
                hdr = cells
            elif hdr and len(cells) == len(hdr) and cells[0].isdigit():
                flops += int(cells[hdr.index("effective_mac_count")])
                flops_hw += int(cells[hdr.index("theoretical_max_mac_count")])
    return {"flops": flops, "flops_hw": flops_hw,
            "dram_io": dram.get("io", 0), "dram_weight": dram.get("weight", 0),
            "dram_stack": dram.get("stack", 0),
            "dram_inter_chip": dram.get("inter_chip_stack", 0),
            "est_cycles": st.get("total_cycle", 0)}


def _note_graph(runnable, at):
    """Gives a freshly compiled program its graph number and logs the graph."""
    from furiosa.torch._C.config.cache import get_cache_config
    root = get_cache_config().root_dir
    entry = None
    if root:
        try:
            entry = _summary_entry(root, runnable.binary.numpy().tobytes())
        except Exception as e:
            _log(f"could not read the compiler summary ({type(e).__name__}: {e})")
    g = _graph_by_entry.get(entry) if entry else None
    if g is None:
        g = len(_graph_by_entry) + 1
        line = {"g": g, "at": at, "cache": entry}
        if entry:
            try:
                line.update(_summary_numbers(entry))
            except (OSError, ValueError) as e:
                _log(f"unreadable compiler summary in {entry} ({e})")
        else:
            _log(f"no compiler summary for the graph compiled at {at} "
                 "(the program set its own cache config?)")
        _graph_by_entry[entry or ("none", g)] = g
        out = os.environ.get("XPUPERF_OUT") or "xpuperf.data"
        os.makedirs(out, exist_ok=True)
        with open(os.path.join(out, f"{os.getpid()}.npu_graphs.jsonl"), "a") as f:
            f.write(json.dumps(line) + "\n")
    _graph_of[id(runnable)] = g
    _graph_keep.append(runnable)


def _wrap_compile(module):
    """Turns the compiler summary on and numbers every graph compiled through
    furiosa.torch.compiler (CompileModule and DfgModule both end there)."""
    if os.environ.get("XPUPERF_NPU_SUMMARY", "1") == "0":
        return
    from furiosa.torch._C.config.cache import get_cache_config, set_cache_config
    cfg = get_cache_config()
    if not cfg.root_dir:
        _log("furiosa compile cache is off -- no compiler summary, no NPU FLOPs")
        return
    if not cfg.summary:
        cfg.summary = True
        set_cache_config(cfg)

    for attr in ("compile", "compile_raw_dfg"):
        orig = getattr(module, attr, None)
        if orig is None or getattr(orig, "_xpuperf", False):
            continue

        def make(orig):
            @functools.wraps(orig)
            def compile_(*args, **kwargs):
                runnable = orig(*args, **kwargs)
                _note_graph(runnable, _user_site())
                return runnable
            compile_._xpuperf = True
            return compile_

        setattr(module, attr, make(orig))


def _wrap_llm(module):
    """Wraps furiosa_llm.api.LLM.generate: the native engine runs every
    prefill and decode step inside it, so it is the launch site of them all."""
    begin, end = _tracer_calls()
    cls = getattr(module, "LLM", None)
    if begin is not None and cls is not None:
        _wrap_calls(cls, ("generate",), begin, end)


def _wrap_submit(module):
    """Wraps the submit methods of furiosa.torch._module.runnable."""
    begin, end = _tracer_calls()
    if begin is None:
        return
    begin_graph = _tracer("xpuperf_npu_begin_graph")
    if begin_graph is not None:
        begin_graph.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_uint32]
        begin_graph.restype = None
    else:  # an older libxpuperf.so
        begin_graph = lambda label, skip, g: begin(label, skip)  # noqa: E731
    import torch

    sampler = None
    if os.environ.get("XPUPERF_NPU_SCOPE", "off").lower() != "full":
        try:
            n = int(os.environ.get("XPUPERF_NPU_DETAIL", "5"))
        except ValueError:
            n = 5
        if n > 0:
            sampler = _DetailSampler(n)
            atexit.register(sampler.close)

    def wrap(cls, attr):
        orig = cls.__dict__.get(attr)
        if orig is None or getattr(orig, "_xpuperf", False):
            return
        label = f"{cls.__name__}.{attr}".encode()

        @functools.wraps(orig)
        def submit(self, *args, **kwargs):
            if torch.compiler.is_compiling():  # dynamo tracing, not a submission
                return orig(self, *args, **kwargs)
            key = id(getattr(self, "_inner", self))  # the compiled program
            if sampler is not None:
                sampler.before(key)
            # 1: leave this wrapper's frame out of the callchain
            begin_graph(label, 1, _graph_of.get(key, 0))
            try:
                return orig(self, *args, **kwargs)
            finally:
                end()
                if sampler is not None:
                    sampler.after(key)

        submit._xpuperf = True
        setattr(cls, attr, submit)

    for name in ("Runnable", "TpModule"):
        cls = getattr(module, name, None)
        if cls is not None:
            wrap(cls, "forward")

    # a TpModule runs its Runnable's graph
    runnable_cls = getattr(module, "Runnable", None)
    orig_build = runnable_cls.__dict__.get("build_tp_module") if runnable_cls else None
    if orig_build is not None and not getattr(orig_build, "_xpuperf", False):
        @functools.wraps(orig_build)
        def build_tp_module(self, *args, **kwargs):
            tp = orig_build(self, *args, **kwargs)
            g = _graph_of.get(id(getattr(self, "_inner", self)))
            if g:
                _graph_of[id(tp)] = g
                _graph_keep.append(tp)
            return tp
        build_tp_module._xpuperf = True
        runnable_cls.build_tp_module = build_tp_module


def _profiler_open(name, quiet=False):
    """A running SDK Profiler at op/DMA detail writing XPUPERF_OUT/name."""
    try:
        from furiosa.torch.profiler import Profiler
    except ImportError as e:
        _log(f"furiosa.torch.profiler unavailable ({e}) -- no NPU op detail")
        return None
    try:  # furiosa-torch 2026.3; 2026.4 takes FURIOSA_TORCH_PROFILE instead
        from furiosa.torch.profiler import ProfileScope
        kw = {"scope": ProfileScope.Full}
    except ImportError:
        kw = {}
    out = os.environ.get("XPUPERF_OUT") or "xpuperf.data"
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    try:
        p = Profiler(path, **kw)
        p.__enter__()
    except Exception as e:  # e.g. another Profiler already active in the program
        _log(f"could not start the Furiosa profiler ({type(e).__name__}: {e})")
        return None
    if not quiet:
        _log(f"NPU op timeline -> {path}")
    return p


def _profiler_close(p):
    try:
        p.__exit__(None, None, None)
    except Exception as e:
        _log(f"Furiosa profiler did not finish cleanly ({type(e).__name__}: {e})")


_profiler = None


def _start_profiler():
    global _profiler
    if os.environ.get("XPUPERF_NPU_SCOPE", "off").lower() != "full" or _profiler:
        return
    _profiler = _profiler_open(f"{os.getpid()}.npu_trace.json")
    if _profiler is not None:
        # registered after furiosa.torch's own handlers, so it runs before them
        atexit.register(_profiler_close, _profiler)


class _AfterImport(importlib.abc.MetaPathFinder):
    """Runs callbacks right after given modules finish importing."""

    def __init__(self, hooks):
        self.hooks = hooks  # module name -> callback(module)

    def find_spec(self, name, path, target=None):
        hook = self.hooks.pop(name, None)
        if hook is None:
            return None
        if not self.hooks:
            sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)  # the hook is popped: no recursion
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_then_hook(module):
            exec_module(module)
            hook(module)

        spec.loader.exec_module = exec_then_hook
        return spec


def _enable_edf():
    if os.environ.get("XPUPERF_NPU_EDF", "1") == "0":
        return
    # set by this hook in a parent process (children inherit the environment):
    # re-point it at this process's own file rather than share the parent's
    inherited = bool(os.environ.get("XPUPERF_EDF_OWNER"))
    if not inherited and any(os.environ.get(v) for v in (
            "EDF_PROFILER_OUTPUT_PATH", "TUC_PROFILE_LEVEL", "FURIOSA_PROFILER_OUTPUT_PATH")):
        return  # the program profiles itself; leave it alone
    out = os.environ.get("XPUPERF_OUT") or "xpuperf.data"
    os.makedirs(out, exist_ok=True)
    os.environ["TUC_PROFILE_LEVEL"] = "info"
    os.environ["EDF_PROFILER_OUTPUT_PATH"] = os.path.join(out, f"{os.getpid()}.npu_edf.csv")
    os.environ["XPUPERF_EDF_OWNER"] = str(os.getpid())


def _npu_profile_level():
    """furiosa-torch 2026.4 picks the Profiler's detail from FURIOSA_TORCH_PROFILE
    (default info, task level); op detail needs trace. Set before furiosa.torch
    loads, and only when this hook opens a Profiler at all; a value the program
    set is left alone. 2026.3 ignores the variable."""
    wants = (os.environ.get("XPUPERF_NPU_SCOPE", "off").lower() == "full"
             or int(os.environ.get("XPUPERF_NPU_DETAIL", "0") or 0) > 0)
    if wants and "FURIOSA_TORCH_PROFILE" not in os.environ:
        os.environ["FURIOSA_TORCH_PROFILE"] = "trace"


_chain()
_enable_edf()
_npu_profile_level()
_hooks = {}
_mode = os.environ.get("XPUPERF_NPU_HOOK", "wrap").lower()
if _mode == "profile":
    _install_profile_hook()
elif _mode == "wrap":
    _hooks["furiosa.torch.compiler"] = _wrap_compile
    _hooks["furiosa.torch._module.runnable"] = _wrap_submit
    _hooks["furiosa_llm.api"] = _wrap_llm
# torch loads furiosa-torch through its device-backend entry point, the module
# furiosa.torch._register, whose import registers the backend and installs the
# runtime's global tracing subscriber. The Profiler installs one too and only
# one is allowed, so it has to start after that module, not after
# furiosa.torch itself.
_hooks["furiosa.torch._register"] = lambda module: _start_profiler()
for _name in list(_hooks):
    if _name in sys.modules:
        _hooks.pop(_name)(sys.modules[_name])
if _hooks:
    sys.meta_path.insert(0, _AfterImport(_hooks))
