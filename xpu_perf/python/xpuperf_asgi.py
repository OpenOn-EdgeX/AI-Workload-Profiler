# xpuperf_asgi — ASGI middleware that marks every HTTP request's begin/end via
# libxpuperf.so's xpuperf_mark(), enabling `xpuperf requests` (per-request GPU
# time) and `xpuperf report --request <id>`.
#
# The process must run with LD_PRELOAD=libxpuperf.so (and, for servers that
# never exit, XPUPERF_FLUSH_SEC=<sec>). Without the preload the middleware is a
# silent no-op, so it is safe to leave installed.
#
# vLLM:   vllm serve MODEL ... --middleware xpuperf_asgi.XpuperfASGI
#         (this file's directory must be on PYTHONPATH)
# FastAPI: app.add_middleware(XpuperfASGI)
#
# Mark format: "req:<pid>-<seq>:B:<TAG> <METHOD> <path>" / "req:<pid>-<seq>:E".
# <TAG> comes from $XPUPERF_TAG (e.g. the model name) to tell servers apart —
# but when several servers share one GPU, give each its own XPUPERF_OUT dir so
# their traces don't time-overlap in a single `xpuperf requests` join.

import ctypes
import itertools
import os

try:
    _lib = ctypes.CDLL(None)  # resolves iff libxpuperf.so is preloaded
    _mark = _lib.xpuperf_mark
    _mark.argtypes = [ctypes.c_char_p]
    _mark.restype = None
    # COZ progress point: one hit per completed request, so `xpuperf coz` can
    # measure throughput (req/s) while delay is injected. No-op unless XPUPERF_COZ.
    _progress = _lib.xpuperf_progress
    _progress.argtypes = [ctypes.c_char_p]
    _progress.restype = None
except (OSError, AttributeError):
    _mark = _progress = None

_seq = itertools.count(1)
_TAG = os.environ.get("XPUPERF_TAG", "")
_SKIP_PATHS = {"/health", "/ping", "/metrics", "/version"}


def mark(text):
    if _mark is not None:
        _mark(text.encode())


class XpuperfASGI:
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
