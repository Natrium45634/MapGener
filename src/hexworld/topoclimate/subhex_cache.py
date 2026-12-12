"""TSG Performance 2.0, P4: cache of the mountain detail at sub-hex sample points.

v4.7 asks the mountain sampler (PMGE or the Python engine) for relief, structure and valley
at every sub-hex sample of a mountain hex and at four points around each one (the central
differences of the slope). Those values depend only on the mountain plan and on the point,
never on the coarse hex heights: the coarse surface is added afterwards. So when v4.7 runs
again for the same mountain plan - another topoclimate setting, the full glacier
calculation, a partial regeneration from v4.7 - the sampler is asked the same questions.

The cache keeps the answers per point, keyed by the exact bits of ``(x, y)`` (the sample
points are computed the same way every time, so the same point has the same bits). A point
that is not in the cache is sampled as before; a point that is in it gets the stored
values, which the same sampler produced for the same point. The result is therefore the
same bit for bit as without the cache, as long as the sampler answers each point
independently of the others asked with it (checked by the tests for both engines).

The key of a cache (:func:`detail_key`) is the content of the mountain request - plan,
amplitude and gain rasters, their grid, seed, snapshot, bounds, detail level, height cap,
engine - plus a hash of the engine's source files and of the native library. Memory: one
cache per key in the process (the last :data:`MEMORY_KEYS` keys), at most
:data:`DEFAULT_MAX_BYTES`; optionally a directory on disk (``configure(directory=...)``,
used by the developer CLI next to its checkpoints) where a cache is stored as one ``.npz``
per key, replaced atomically, the least recently used removed above the quota.
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
from collections import OrderedDict
from pathlib import Path

import numpy as np

MEMORY_KEYS = 2
DEFAULT_MAX_BYTES = 512 * 1024 * 1024  # per cache, in memory and on disk
BYTES_PER_POINT = 6 * 8  # in memory: mix, x and y bits, relief, structure, valley
_MIX = np.uint64(0x9E3779B97F4A7C15)
ENGINE_FILES = ("mountains/backend.py", "mountains/pmge_binding.py", "mountains/plan.py",
                "mountains/__init__.py", "topoclimate/subhex_cache.py")  # fmt: skip

_lock = threading.Lock()
_memory: OrderedDict[str, PointCache] = OrderedDict()
#: ``HEXWORLD_SUBHEX_CACHE=0`` turns the cache off (measurements, troubleshooting)
_settings = {
    "directory": None,
    "quota_bytes": 2 * 1024**3,
    "enabled": os.environ.get("HEXWORLD_SUBHEX_CACHE", "1").strip() != "0",
}
_stats = {"hits": 0, "misses": 0, "loaded_from_disk": 0, "saved": 0}


def configure(directory=None, quota_bytes: int | None = None, enabled: bool | None = None):
    """Directory of the on-disk caches (None: memory only), its quota, on/off."""
    with _lock:
        _settings["directory"] = None if directory is None else Path(directory)
        if quota_bytes is not None:
            _settings["quota_bytes"] = int(quota_bytes)
        if enabled is not None:
            _settings["enabled"] = bool(enabled)


def stats() -> dict:
    with _lock:
        return dict(_stats)


def reset(memory: bool = True) -> None:
    """Forget the in-memory caches and the counters (tests, benchmarks)."""
    with _lock:
        if memory:
            _memory.clear()
        for k in _stats:
            _stats[k] = 0


def _digest_value(h, v) -> None:
    if isinstance(v, np.ndarray):
        a = np.ascontiguousarray(v)
        h.update(f"nd{a.dtype.str}{a.shape}".encode())
        h.update(a.tobytes())
    elif isinstance(v, dict):
        h.update(b"{")
        for k in sorted(v, key=str):
            h.update(repr(k).encode())
            _digest_value(h, v[k])
        h.update(b"}")
    elif isinstance(v, (list, tuple)):
        h.update(b"[" if isinstance(v, list) else b"(")
        for x in v:
            _digest_value(h, x)
        h.update(b"]")
    elif isinstance(v, (float, np.floating)):
        h.update(b"f" + np.float64(v).tobytes())
    else:
        h.update(repr(v).encode())


def detail_key(parts: dict, library: str | None) -> str:
    """Key of the sampler described by ``parts`` (the request content) and the code."""
    h = hashlib.sha256()
    _digest_value(h, parts)
    src = Path(__file__).resolve().parents[1]
    for rel in ENGINE_FILES:
        p = src / rel
        h.update(rel.encode())
        h.update(hashlib.sha256(p.read_bytes()).digest() if p.is_file() else b"missing")
    if library and os.path.isfile(library):
        h.update(hashlib.sha256(Path(library).read_bytes()).digest())
    else:
        h.update(b"no-native-library")
    return h.hexdigest()[:32]


def _bits(x, y):
    xb = np.ascontiguousarray(x, dtype=np.float64).ravel().view(np.int64)
    yb = np.ascontiguousarray(y, dtype=np.float64).ravel().view(np.int64)
    return xb, yb


def _mix(xb, yb):
    with np.errstate(over="ignore"):
        return xb.view(np.uint64) * _MIX + yb.view(np.uint64)


class PointCache:
    """Values of one sampler at points, looked up by the exact bits of ``(x, y)``."""

    def __init__(self, key: str, max_bytes: int = DEFAULT_MAX_BYTES):
        self.key = key
        self.max_points = max(0, int(max_bytes) // BYTES_PER_POINT)
        self.h = np.zeros(0, dtype=np.uint64)
        self.xb = np.zeros(0, dtype=np.int64)
        self.yb = np.zeros(0, dtype=np.int64)
        self.vals = np.zeros((3, 0))
        self.dirty = False

    @property
    def size(self) -> int:
        return int(self.h.size)

    @property
    def nbytes(self) -> int:
        return self.size * BYTES_PER_POINT

    def lookup(self, x, y):
        """``(found, values (3, n))``; values of points not found are 0."""
        xb, yb = _bits(x, y)
        n = xb.size
        vals = np.zeros((3, n))
        if self.size == 0 or n == 0:
            return np.zeros(n, dtype=bool), vals
        h = _mix(xb, yb)
        pos = np.searchsorted(self.h, h)
        pos_c = np.minimum(pos, self.size - 1)
        found = (pos < self.size) & (self.h[pos_c] == h)
        # equal mix of different points (practically never): not found, sampled again
        found &= (self.xb[pos_c] == xb) & (self.yb[pos_c] == yb)
        vals[:, found] = self.vals[:, pos_c[found]]
        return found, vals

    def add(self, x, y, vals) -> None:
        xb, yb = _bits(x, y)
        if xb.size == 0 or self.size + xb.size > self.max_points:
            return  # over the cap: the cache stays as it is (correct, only fewer hits)
        h = _mix(xb, yb)
        allh = np.concatenate([self.h, h])
        order = np.argsort(allh, kind="stable")
        self.h = allh[order]
        self.xb = np.concatenate([self.xb, xb])[order]
        self.yb = np.concatenate([self.yb, yb])[order]
        self.vals = np.concatenate([self.vals, np.asarray(vals, dtype=np.float64)], axis=1)[
            :, order
        ]
        self.dirty = True

    # -- disk ---------------------------------------------------------------------------------
    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
        with open(tmp, "wb") as f:
            # the mix is not stored: load recomputes it from the bits it checks anyway
            np.savez(f, xb=self.xb, yb=self.yb, vals=self.vals, key=np.array(self.key))
        os.replace(tmp, path)
        self.dirty = False

    @classmethod
    def load(cls, path: Path, key: str, max_bytes: int = DEFAULT_MAX_BYTES):
        try:
            with np.load(path, allow_pickle=False) as d:
                if str(d["key"]) != key:
                    return None
                c = cls(key, max_bytes)
                c.xb, c.yb, c.vals = d["xb"], d["yb"], d["vals"]
        except Exception:  # noqa: BLE001 - a damaged file is a miss, not an error
            return None
        n = c.xb.size
        if c.xb.dtype != np.int64 or c.yb.shape != (n,) or c.vals.shape != (3, n):
            return None
        c.h = _mix(c.xb, c.yb)
        if n and np.any(np.diff(c.h) < 0):
            return None
        return c


def _disk_path(key: str) -> Path | None:
    d = _settings["directory"]
    return None if d is None else Path(d) / f"subhex_{key}.npz"


def get_cache(key: str) -> PointCache:
    """The cache of ``key``: from memory, else from disk, else a new empty one."""
    with _lock:
        c = _memory.get(key)
        if c is not None:
            _memory.move_to_end(key)
            return c
        path = _disk_path(key)
        c = PointCache.load(path, key) if path is not None and path.is_file() else None
        if c is not None:
            _stats["loaded_from_disk"] += 1
            try:
                os.utime(path)
            except OSError:
                pass
        else:
            c = PointCache(key)
        _memory[key] = c
        while len(_memory) > MEMORY_KEYS:
            _memory.popitem(last=False)
        return c


def persist(cache: PointCache) -> None:
    """Write ``cache`` to the disk directory (if any) and keep the directory under quota."""
    path = _disk_path(cache.key)
    if path is None or not cache.dirty:
        return
    quota = int(_settings["quota_bytes"])
    if cache.nbytes > quota:
        return
    cache.save(path)
    with _lock:
        _stats["saved"] += 1
    files = sorted(path.parent.glob("subhex_*.npz"), key=lambda p: p.stat().st_mtime)
    total = sum(p.stat().st_size for p in files)
    for p in files:
        if total <= quota or p == path:
            continue
        total -= p.stat().st_size
        try:
            p.unlink()
        except OSError:
            pass


def cached(detail, key: str):
    """``detail(x, y) -> (relief, structure, valley)`` answered from the cache of ``key``
    where it can, by ``detail`` for the other points (which then join the cache)."""
    if not _settings["enabled"]:
        return detail
    cache = get_cache(key)

    def wrapped(x, y):
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        found, vals = cache.lookup(x, y)
        miss = ~found
        n_miss = int(miss.sum())
        if n_miss:
            rel, st, va = detail(x[miss], y[miss])
            new = np.stack([np.asarray(rel, np.float64), np.asarray(st, np.float64),
                            np.asarray(va, np.float64)])  # fmt: skip
            vals[:, miss] = new
            cache.add(x[miss], y[miss], new)
        with _lock:
            _stats["hits"] += int(found.sum())
            _stats["misses"] += n_miss
        return vals[0], vals[1], vals[2]

    wrapped.cache = cache
    return wrapped


def timed_persist(cache: PointCache) -> float:
    t0 = time.perf_counter()
    persist(cache)
    return time.perf_counter() - t0
