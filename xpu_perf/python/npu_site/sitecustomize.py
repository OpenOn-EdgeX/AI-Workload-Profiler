"""gpuperf NPU side, loaded at interpreter start by `gpuperf record --npu`.

record puts this directory first on PYTHONPATH, so CPython imports it as
sitecustomize before the traced program runs. (Per-task device time comes from
the tracer itself, which polls the PE hardware counters; nothing here.)

1. Launch sites. Each submission to the FuriosaAI runtime is recorded with its
   span and callchain -- the NPU's equivalent of a CUDA launch site -- by the
   tracer (libgpuperf.so, already preloaded). Two ways, GPUPERF_NPU_HOOK:

   wrap (default)  wraps furiosa-torch's submit path, Runnable.forward and
                   TpModule.forward, in a Python function that calls
                   gpuperf_npu_begin/end. Costs a few us per submission and
                   nothing anywhere else.
   profile         installs a C-level profile hook (gpuperf_npu_install) on
                   every thread that records any call into a furiosa built-in
                   method. Needs no knowledge of the framework, but a profile
                   hook puts CPython on its slow path for every call in the
                   process: +5% on a GPU+NPU resnet18 loop.
   off             neither; device time only.

2. Op timeline (record --npu-trace, GPUPERF_NPU_SCOPE=full). Once furiosa-torch
   has registered its torch backend this starts one Furiosa SDK Profiler for
   the rest of the process and stops it at exit; its Chrome trace lands next
   to the tracer's files as <pid>.npu_trace.json. The traced program must not
   start a Profiler of its own: the SDK allows one per process.
   ProfileScope.TaskOnly is not offered: its task spans carry no duration on
   2026.3.0.

A sitecustomize that this one shadows is still run, so an environment that
ships its own keeps working.
"""
import atexit
import ctypes
import functools
import importlib.abc
import importlib.util
import os
import sys
import threading

_HERE = os.path.dirname(os.path.abspath(__file__))


def _log(msg):
    print(f"[gpuperf] {msg}", file=sys.stderr, flush=True)


def _chain():
    for entry in sys.path:
        if not entry or os.path.abspath(entry) == _HERE:
            continue
        path = os.path.join(entry, "sitecustomize.py")
        if os.path.isfile(path):
            spec = importlib.util.spec_from_file_location("_gpuperf_chained_site", path)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            return


# PyDLL, not CDLL, for every call into the tracer: the callchain capture reads
# the interpreter's frames, which needs the GIL held across the call
def _tracer(name):
    try:
        return getattr(ctypes.PyDLL(None), name)
    except AttributeError:
        _log("libgpuperf.so is not preloaded -- NPU launch sites not recorded")
        return None


def _install_profile_hook():
    install = _tracer("gpuperf_npu_install")
    if install is None:
        return
    install.restype = ctypes.c_int
    if install() != 0:
        _log("gpuperf_npu_install failed -- NPU launch sites not recorded")
        return

    # Threads started later get a one-shot Python profile function whose first
    # event swaps in the C hook for that thread.
    def trampoline(frame, event, arg):
        install()

    threading.setprofile(trampoline)


def _wrap_submit(module):
    """Wraps the submit methods of furiosa.torch._module.runnable."""
    begin, end = _tracer("gpuperf_npu_begin"), _tracer("gpuperf_npu_end")
    if begin is None or end is None:
        return
    begin.argtypes, begin.restype = [ctypes.c_char_p, ctypes.c_int], None
    end.argtypes, end.restype = [], None
    import torch

    def wrap(cls, attr):
        orig = cls.__dict__.get(attr)
        if orig is None or getattr(orig, "_gpuperf", False):
            return
        label = f"{cls.__name__}.{attr}".encode()

        @functools.wraps(orig)
        def submit(*args, **kwargs):
            if torch.compiler.is_compiling():  # dynamo tracing, not a submission
                return orig(*args, **kwargs)
            begin(label, 1)  # 1: leave this wrapper's frame out of the callchain
            try:
                return orig(*args, **kwargs)
            finally:
                end()

        submit._gpuperf = True
        setattr(cls, attr, submit)

    for name in ("Runnable", "TpModule"):
        cls = getattr(module, name, None)
        if cls is not None:
            wrap(cls, "forward")


_profiler = None


def _start_profiler():
    global _profiler
    if os.environ.get("GPUPERF_NPU_SCOPE", "off").lower() != "full" or _profiler:
        return
    try:
        from furiosa.torch.profiler import Profiler, ProfileScope
    except ImportError as e:
        _log(f"furiosa.torch.profiler unavailable ({e}) -- no NPU op timeline")
        return
    out = os.environ.get("GPUPERF_OUT") or "gperf.data"
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"{os.getpid()}.npu_trace.json")
    try:
        p = Profiler(path, scope=ProfileScope.Full)
        p.__enter__()
    except Exception as e:  # e.g. another Profiler already active in the program
        _log(f"could not start the Furiosa profiler ({type(e).__name__}: {e})")
        return
    _profiler = p
    _log(f"NPU op timeline -> {path}")

    # Registered after furiosa.torch's own handlers, so it runs before them
    def stop():
        try:
            p.__exit__(None, None, None)
        except Exception as e:
            _log(f"Furiosa profiler did not finish cleanly ({type(e).__name__}: {e})")

    atexit.register(stop)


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


_chain()
_hooks = {}
_mode = os.environ.get("GPUPERF_NPU_HOOK", "wrap").lower()
if _mode == "profile":
    _install_profile_hook()
elif _mode == "wrap":
    _hooks["furiosa.torch._module.runnable"] = _wrap_submit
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
