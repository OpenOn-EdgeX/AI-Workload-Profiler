# gpuperf_asgi — ASGI middleware that marks every HTTP request's begin/end via
# libgpuperf.so's gpuperf_mark(), enabling `gpuperf requests` (per-request GPU
# time) and `gpuperf report --request <id>`.
#
# The process must run with LD_PRELOAD=libgpuperf.so (and, for servers that
# never exit, GPUPERF_FLUSH_SEC=<sec>). Without the preload the middleware is a
# silent no-op, so it is safe to leave installed.
#
# vLLM:   vllm serve MODEL ... --middleware gpuperf_asgi.GpuperfASGI
#         (this file's directory must be on PYTHONPATH)
# FastAPI: app.add_middleware(GpuperfASGI)
#
# Mark format: "req:<pid>-<seq>:B:<TAG> <METHOD> <path>" / "req:<pid>-<seq>:E".
# <TAG> comes from $GPUPERF_TAG (e.g. the model name) to tell servers apart —
# but when several servers share one GPU, give each its own GPUPERF_OUT dir so
# their traces don't time-overlap in a single `gpuperf requests` join.

import ctypes
import itertools
import os

try:
    _lib = ctypes.CDLL(None)  # resolves iff libgpuperf.so is preloaded
    _mark = _lib.gpuperf_mark
    _mark.argtypes = [ctypes.c_char_p]
    _mark.restype = None
    # COZ progress point: one hit per completed request, so `gpuperf coz` can
    # measure throughput (req/s) while delay is injected. No-op unless GPUPERF_COZ.
    _progress = _lib.gpuperf_progress
    _progress.argtypes = [ctypes.c_char_p]
    _progress.restype = None
except (OSError, AttributeError):
    _mark = _progress = None

_seq = itertools.count(1)
_TAG = os.environ.get("GPUPERF_TAG", "")
_SKIP_PATHS = {"/health", "/ping", "/metrics", "/version"}


def mark(text):
    if _mark is not None:
        _mark(text.encode())


class GpuperfASGI:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] != "http" or scope.get("path") in _SKIP_PATHS:
            return await self.app(scope, receive, send)
        rid = f"{os.getpid()}-{next(_seq)}"
        label = f"{_TAG} {scope.get('method', '?')} {scope.get('path', '?')}".strip()
        mark(f"req:{rid}:B:{label}")
        try:
            return await self.app(scope, receive, send)
        finally:
            mark(f"req:{rid}:E")
            if _progress is not None:
                _progress(b"request")
