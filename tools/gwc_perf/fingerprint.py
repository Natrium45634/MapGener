"""GWC-PERF: a bitwise fingerprint of a generated world (every numpy array of the project).

Used to prove that a performance change leaves the generated world identical: each array
reachable from the project (dataclass fields, dicts, lists) is hashed with its dtype and
shape under its attribute path. Timing / runtime entries are not arrays and are ignored.
"""

from __future__ import annotations

import dataclasses
import hashlib

import numpy as np

_SKIP = ("timings", "recorder", "cache", "_cache")


def _walk(obj, path, out, seen, depth=0):
    if depth > 12 or id(obj) in seen:
        return
    if isinstance(obj, np.ndarray):
        if obj.dtype == object:
            for i, v in enumerate(obj.ravel()[:10000]):
                _walk(v, f"{path}[{i}]", out, seen, depth + 1)
            return
        a = np.ascontiguousarray(obj)
        h = hashlib.sha256()
        h.update(str(a.dtype).encode())
        h.update(str(a.shape).encode())
        h.update(a.view(np.uint8).tobytes() if a.size else b"")
        out[path] = h.hexdigest()[:16]
        return
    if isinstance(obj, (str, bytes, int, float, bool, type(None), np.generic)):
        return
    seen.add(id(obj))
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        for f in dataclasses.fields(obj):
            if any(s in f.name for s in _SKIP):
                continue
            _walk(getattr(obj, f.name, None), f"{path}.{f.name}", out, seen, depth + 1)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            if any(s in str(k) for s in _SKIP):
                continue
            _walk(v, f"{path}[{k!r}]", out, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:5000]):
            _walk(v, f"{path}[{i}]", out, seen, depth + 1)
    elif hasattr(obj, "__dict__") and not callable(obj):
        for k, v in vars(obj).items():
            if any(s in k for s in _SKIP):
                continue
            _walk(v, f"{path}.{k}", out, seen, depth + 1)


def arrays(project) -> dict[str, str]:
    """{attribute path: short sha256} of every array reachable from the project."""
    out: dict[str, str] = {}
    _walk(project, "p", out, set())
    return dict(sorted(out.items()))


def digest(fp: dict[str, str]) -> str:
    h = hashlib.sha256()
    for k, v in fp.items():
        h.update(f"{k}={v};".encode())
    return h.hexdigest()[:16]


def diff(a: dict[str, str], b: dict[str, str]) -> dict:
    ka, kb = set(a), set(b)
    return {
        "only_a": sorted(ka - kb),
        "only_b": sorted(kb - ka),
        "changed": sorted(k for k in ka & kb if a[k] != b[k]),
    }
