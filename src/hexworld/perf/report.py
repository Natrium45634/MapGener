"""P12: machine-readable performance report of one run (``performance_report.json``).

Use :class:`RunMeter` around a generation::

    meter = RunMeter(kind="cold")
    project = generate(config, progress=meter.wrap(progress))
    report = meter.finish(project)          # dict, see SCHEMA
    write_report(report, folder)

The meter samples the resident memory of the process once per ``SAMPLE_S`` seconds and
charges every sample to the stage that was last reported through the progress callback,
so each stage gets its wall time (from the reports) and its peak memory. Nothing in the
project is changed. Wall time is split into computing (CPU time of the process) and
waiting (wall minus CPU; I/O, sleeping, other processes).
"""

from __future__ import annotations

import json
import os
import platform
import sys
import threading
import time
from pathlib import Path

from .parallel import workers as _workers

SCHEMA = "hexworld-performance-report/1"
SAMPLE_S = 0.25
REPORT_NAME = "performance_report.json"


def _rss_bytes() -> int | None:
    """Current resident memory of this process (Linux /proc; elsewhere the peak)."""
    try:
        with open("/proc/self/statm") as fh:
            return int(fh.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        pass
    try:
        from ..genlog import peak_rss_mb

        mb = peak_rss_mb()
        return None if mb is None else int(mb * 2**20)
    except Exception:  # noqa: BLE001 - diagnostics only
        return None


def _peak_rss_bytes() -> int | None:
    try:
        import resource

        kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return int(kib * (1 if sys.platform == "darwin" else 1024))
    except Exception:  # noqa: BLE001 - not on Windows
        from ..genlog import peak_rss_mb

        mb = peak_rss_mb()
        return None if mb is None else int(mb * 2**20)


def _children_peak_bytes() -> int:
    try:
        import resource

        return int(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss * 1024)
    except Exception:  # noqa: BLE001
        return 0


def memory_limit_bytes() -> int | None:
    """The memory this process may use: cgroup limit, else physical memory."""
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            v = Path(path).read_text().strip()
            if v.isdigit() and int(v) < 1 << 60:
                return int(v)
        except OSError:
            pass
    try:
        from ..genlog import total_ram_gb

        gb = total_ram_gb()
        return None if gb is None else int(gb * 2**30)
    except Exception:  # noqa: BLE001
        return None


def available_memory_bytes() -> int | None:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) * 1024
    except OSError:
        pass
    return None


def swap_used_bytes() -> int | None:
    try:
        m = {}
        for line in Path("/proc/meminfo").read_text().splitlines():
            k, v = line.split(":", 1)
            m[k] = int(v.split()[0]) * 1024
        return m.get("SwapTotal", 0) - m.get("SwapFree", 0)
    except (OSError, ValueError):
        return None


def threads_env() -> dict:
    keys = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "HEXWORLD_BLAS_THREADS", "HEXWORLD_WORKERS")  # fmt: skip
    return {k: os.environ.get(k) for k in keys}


class RunMeter:
    """Wall / CPU time, memory per reported stage and the cache use of one generation."""

    def __init__(self, kind: str = "cold", label: str | None = None):
        self.kind = kind  # cold | warm_cache | partial | system
        self.label = label
        self.t0 = time.perf_counter()
        self.c0 = time.process_time()
        self.stage = "start"
        self.events: list[tuple[float, str]] = []
        self.stage_peak: dict[str, int] = {}
        self.swap0 = swap_used_bytes()
        self.swap_max = self.swap0
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._thread = threading.Thread(target=self._sample, daemon=True)
        self._thread.start()

    def _sample(self):
        while not self._stop.wait(SAMPLE_S):
            rss = _rss_bytes()
            sw = swap_used_bytes()
            with self._lock:
                if rss is not None and rss > self.stage_peak.get(self.stage, -1):
                    self.stage_peak[self.stage] = rss
                if sw is not None:
                    self.swap_max = sw if self.swap_max is None else max(self.swap_max, sw)

    def wrap(self, progress=None):
        def report(stage, fraction=0.0, *a, **k):
            key = str(stage).partition("@")[0]
            with self._lock:
                if key != self.stage:
                    self.events.append((time.perf_counter() - self.t0, key))
                    self.stage = key
            if progress is not None:
                return progress(stage, fraction, *a, **k)
            return None

        return report

    def stage_spans(self, end_s: float) -> list[dict]:
        rows = []
        for i, (t, s) in enumerate(self.events):
            nxt = self.events[i + 1][0] if i + 1 < len(self.events) else end_s
            rows.append({"stage": s, "start_s": round(t, 3),
                         "wall_s": round(max(nxt - t, 0.0), 3),
                         "peak_rss_bytes": self.stage_peak.get(s)})  # fmt: skip
        # a stage reported several times (non-contiguous) is summed
        merged: dict[str, dict] = {}
        for r in rows:
            m = merged.setdefault(r["stage"], {"stage": r["stage"], "start_s": r["start_s"],
                                                "wall_s": 0.0, "peak_rss_bytes": None})  # fmt: skip
            m["wall_s"] = round(m["wall_s"] + r["wall_s"], 3)
            p = r["peak_rss_bytes"]
            if p is not None:
                m["peak_rss_bytes"] = max(m["peak_rss_bytes"] or 0, p)
        return list(merged.values())

    def finish(self, project=None, config=None, extra: dict | None = None) -> dict:
        wall = time.perf_counter() - self.t0
        cpu = time.process_time() - self.c0
        self._stop.set()
        self._thread.join(timeout=2.0)
        return build_report(self, wall, cpu, project, config, extra)


def _stage_timings(project) -> dict:
    out = {}
    if project is None:
        return out
    t = getattr(project, "timings", None)
    if isinstance(t, dict):
        out.update({k: v for k, v in t.items() if isinstance(v, int | float)})
    return out


def _cache_use(project) -> dict:
    stats = getattr(project, "stats", {}) or {}
    reused = list(stats.get("reused_stages", []))
    timings = _stage_timings(project)
    computed = [k for k in timings if k != "total" and k not in reused]
    return {"hit": reused, "miss": computed, "hit_count": len(reused),
            "miss_count": len(computed)}  # fmt: skip


def _backend() -> dict:
    out = {"pmge_library": os.environ.get("HEXWORLD_PMGE_LIBRARY")}
    return out


def _counters(project) -> dict:
    """Iterations and active sets the stages report (what is there; never invented)."""
    out = {}
    if project is None:
        return out
    biomes = getattr(project, "biomes", None)
    cryo = (getattr(biomes, "summary", None) or {}).get("cryosphere") if biomes else None
    if isinstance(cryo, dict):
        for k in ("years", "steps", "accepted_steps", "rejected_steps", "status"):
            if k in cryo:
                out[f"cryo_{k}"] = cryo[k]
    layout = getattr(project, "layout", None)
    if layout is not None:
        out["hexes"] = int(layout.width * layout.height)
    return out


def build_report(meter: RunMeter, wall, cpu, project=None, config=None, extra=None) -> dict:
    from .. import version

    cfg = config if config is not None else getattr(project, "config", None)
    size = None if cfg is None else f"{cfg.width}x{cfg.height}"
    warnings = list(getattr(project, "warnings", []) or [])[:200]
    rep = {
        "schema": SCHEMA,
        "kind": meter.kind,
        "label": meter.label,
        "size": size,
        "seed": None if cfg is None else getattr(cfg, "seed", None),
        "product_version": getattr(version, "PRODUCT_VERSION", None),
        "generator_version": getattr(version, "GENERATOR_VERSION", None),
        "commit": os.environ.get("HEXWORLD_COMMIT"),
        "profile": "standard",
        "backend": _backend(),
        "workers": _workers(),
        "threads_env": threads_env(),
        "host": {
            "os": platform.platform(),
            "python": platform.python_version(),
            "logical_cpus": os.cpu_count(),
        },  # fmt: skip
        "memory_limit_bytes": memory_limit_bytes(),
        "wall_s": round(wall, 3),
        "cpu_s": round(cpu, 3),
        "wait_s": round(max(wall - cpu, 0.0), 3),
        "peak_rss_bytes": _peak_rss_bytes(),
        "peak_rss_children_bytes": _children_peak_bytes(),
        "swap_used_start_bytes": meter.swap0,
        "swap_used_max_bytes": meter.swap_max,
        "stages": meter.stage_spans(wall),
        "stage_timings": _stage_timings(project),
        "cache": _cache_use(project),
        "counters": _counters(project),
        "warnings_count": len(warnings),
        "warnings": warnings[:50],
    }
    if extra:
        rep.update(extra)
    return rep


def write_report(report: dict, folder) -> Path:
    """Write ``performance_report.json`` into ``folder`` (atomic replace)."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / REPORT_NAME
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    os.replace(tmp, path)
    return path
