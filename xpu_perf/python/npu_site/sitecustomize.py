"""gpuperf NPU side, loaded at interpreter start by `gpuperf record --npu`.

record puts this directory first on PYTHONPATH, so CPython imports it as
sitecustomize before the traced program runs. It does two things:

1. Host side. Installs the tracer's C-level profile hook (gpuperf_npu_install
   in libgpuperf.so, already preloaded) on every Python thread, so each call
   into the FuriosaAI runtime (Runnable.execute, TpModule.run, ...) is recorded
   with its span and callchain -- the NPU's equivalent of a launch site.

2. Device side. The device timeline only exists inside the Furiosa SDK
   profiler, so once furiosa-torch has registered its torch backend this
   starts one Profiler for the rest of the process and stops it at exit. Its Chrome
   trace lands next to the tracer's files as <pid>.npu_trace.json, which
   `gpuperf npu-import` turns into gpuperf records.

Environment (set by record):
  GPUPERF_OUT        trace directory
  GPUPERF_NPU_SCOPE  full (default) | off -- off leaves the SDK profiler alone
                     (host calls only). ProfileScope.TaskOnly is not offered:
                     its task spans carry no duration on 2026.3.0.

The traced program must not start a Profiler of its own: the SDK allows one
per process.

A sitecustomize that this one shadows is still run, so an environment that
ships its own keeps working.
"""
import atexit
import ctypes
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


def _install_host_hook():
    try:
        # PyDLL, not CDLL: the hook is installed into the calling thread's
        # interpreter state, which needs the GIL held across the call
        install = ctypes.PyDLL(None).gpuperf_npu_install
    except AttributeError:
        _log("libgpuperf.so is not preloaded -- NPU host calls not recorded")
        return
    install.restype = ctypes.c_int
    if install() != 0:
        _log("gpuperf_npu_install failed -- NPU host calls not recorded")
        return

    # Threads started later get a one-shot Python profile function whose first
    # event swaps in the C hook for that thread.
    def trampoline(frame, event, arg):
        install()

    threading.setprofile(trampoline)


_profiler = None


def _start_profiler():
    global _profiler
    if os.environ.get("GPUPERF_NPU_SCOPE", "full").lower() == "off" or _profiler:
        return
    try:
        from furiosa.torch.profiler import Profiler, ProfileScope
    except ImportError as e:
        _log(f"furiosa.torch.profiler unavailable ({e}) -- no NPU device timeline")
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
    _log(f"NPU device timeline -> {path}")

    # Registered after furiosa.torch's own handlers, so it runs before them
    def stop():
        try:
            p.__exit__(None, None, None)
        except Exception as e:
            _log(f"Furiosa profiler did not finish cleanly ({type(e).__name__}: {e})")

    atexit.register(stop)


# torch loads furiosa-torch through its device-backend entry point, the module
# furiosa.torch._register, whose import registers the backend and installs the
# runtime's global tracing subscriber. The Profiler installs one too and only
# one is allowed, so it has to start after that module, not after
# furiosa.torch itself.
_TRIGGER = "furiosa.torch._register"


class _AfterRegister(importlib.abc.MetaPathFinder):
    """Runs _start_profiler right after _TRIGGER finishes importing."""

    def find_spec(self, name, path, target=None):
        if name != _TRIGGER:
            return None
        sys.meta_path.remove(self)
        spec = importlib.util.find_spec(name)
        if spec is None or spec.loader is None:
            return spec
        exec_module = spec.loader.exec_module

        def exec_then_start(module):
            exec_module(module)
            _start_profiler()

        spec.loader.exec_module = exec_then_start
        return spec


_chain()
_install_host_hook()
if _TRIGGER in sys.modules:
    _start_profiler()
else:
    sys.meta_path.insert(0, _AfterRegister())
