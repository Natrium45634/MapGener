"""TSG Performance 2.0, P0: baseline of full generations, one process per run, in sequence.

Usage: python tools/perf2/baseline.py OUT_DIR [--reps N] [--sizes 100x100,360x240,500x300]
                                       [--cprofile] [--seed gwcperf]

Every run is a fresh interpreter (cold imports, no shared caches) that executes
tools/gwc_perf/profile_world.py for ``wWxH`` (default settings, seed "gwcperf"). With
``--cprofile`` one extra profiled run per size is made (its wall time is not part of the
statistics: the profiler slows the Python-heavy stages unevenly). Peak memory is the
maximum resident set of the generator process (its own ``RUSAGE_SELF``, it starts no
workers) and the system is sampled every second for swap and the load of the cores.
Writes OUT_DIR/runs/<size>_rN/*.perf.json, OUT_DIR/performance_baseline.json.
"""

from __future__ import annotations

import json
import os
import platform
import resource
import statistics
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROFILE = ROOT / "tools" / "gwc_perf" / "profile_world.py"
LIMIT_CELLS = 800_000


def _read(path):
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def environment():
    import numpy
    import scipy

    mem = {}
    for line in (_read("/proc/meminfo") or "").splitlines():
        k, v = line.split(":", 1)
        if k in ("MemTotal", "MemAvailable", "SwapTotal"):
            mem[k] = int(v.split()[0]) * 1024
    cpu_model = next((ln.split(":", 1)[1].strip() for ln in (_read("/proc/cpuinfo") or "")
                      .splitlines() if ln.startswith("model name")), None)  # fmt: skip
    rev = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=ROOT).stdout.strip()  # fmt: skip
    dirty = bool(subprocess.run(["git", "status", "--porcelain", "src"], capture_output=True,
                                text=True, cwd=ROOT).stdout.strip())  # fmt: skip
    return {
        "commit": rev,
        "src_dirty": dirty,
        "os": platform.platform(),
        "python": platform.python_version(),
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "cpu_model": cpu_model,
        "logical_cpus": os.cpu_count(),
        "affinity_cpus": len(os.sched_getaffinity(0)),
        "cgroup_memory_max": _read("/sys/fs/cgroup/memory.max"),
        "cgroup_cpu_max": _read("/sys/fs/cgroup/cpu.max"),
        "memory_bytes": mem,
        "threads_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS",
                        "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "HEXWORLD_BLAS_THREADS")},
        "pmge_library": os.environ.get("HEXWORLD_PMGE_LIBRARY"),
    }  # fmt: skip


class Sampler(threading.Thread):
    """Samples /proc/stat (core load), /proc/meminfo (swap) and /proc/self I/O counters."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop = threading.Event()
        self.busy = []
        self.swap_used_max = 0
        self.min_available = None

    def _cpu(self):
        f = (_read("/proc/stat") or "").splitlines()[0].split()[1:]
        v = [int(x) for x in f]
        return sum(v), v[3] + v[4]

    def run(self):
        tot0, idle0 = self._cpu()
        while not self.stop.wait(1.0):
            tot, idle = self._cpu()
            if tot > tot0:
                self.busy.append(1.0 - (idle - idle0) / (tot - tot0))
            tot0, idle0 = tot, idle
            m = {}
            for line in (_read("/proc/meminfo") or "").splitlines():
                k, v = line.split(":", 1)
                m[k] = int(v.split()[0]) * 1024
            self.swap_used_max = max(self.swap_used_max, m.get("SwapTotal", 0)
                                     - m.get("SwapFree", 0))  # fmt: skip
            av = m.get("MemAvailable")
            if av is not None:
                self.min_available = av if self.min_available is None else min(
                    self.min_available, av)  # fmt: skip


def run_one(name, out, cprofile):
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(PROFILE), name, str(out)] + (["--cprofile"] if cprofile else [])
    before = resource.getrusage(resource.RUSAGE_CHILDREN)
    io0 = _read("/proc/self/io")
    s = Sampler()
    s.start()
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT)
    wall = time.perf_counter() - t0
    s.stop.set()
    s.join()
    after = resource.getrusage(resource.RUSAGE_CHILDREN)
    rec = {
        "name": name,
        "cprofile": cprofile,
        "returncode": proc.returncode,
        "process_wall_s": round(wall, 2),
        "children_user_s": round(after.ru_utime - before.ru_utime, 2),
        "children_sys_s": round(after.ru_stime - before.ru_stime, 2),
        # ru_maxrss of RUSAGE_CHILDREN is the largest child of this whole runner so far
        # (KiB on Linux), not of this run: kept only as an upper bound; the run's own peak
        # is "peak_rss_bytes" below (RUSAGE_SELF of the generator process, its perf.json)
        "rusage_children_maxrss_so_far_bytes": after.ru_maxrss * 1024,
        "children_blocks_in": after.ru_inblock - before.ru_inblock,
        "children_blocks_out": after.ru_oublock - before.ru_oublock,
        "cores_busy_mean": round(statistics.fmean(s.busy), 3) if s.busy else None,
        "cores_busy_max": round(max(s.busy), 3) if s.busy else None,
        "swap_used_max_bytes": s.swap_used_max,
        "min_mem_available_bytes": s.min_available,
        "stderr_tail": proc.stderr[-2000:],
        "io_self_before": io0,
    }
    perf = out / f"{name}.perf.json"
    if perf.exists():
        rec["perf"] = json.loads(perf.read_text())
        rec["peak_rss_bytes"] = rec["perf"]["peak_rss_mb"] * 1024 * 1024
    return rec


def main(argv):
    out = Path(argv[0])
    reps = int(argv[argv.index("--reps") + 1]) if "--reps" in argv else 3
    sizes = (argv[argv.index("--sizes") + 1] if "--sizes" in argv
             else "100x100,360x240,500x300").split(",")  # fmt: skip
    for sz in sizes:
        w, h = (int(v) for v in sz.split("x"))
        if w * h > LIMIT_CELLS or w > 1000 or h > 800:
            raise SystemExit(f"{sz}: above the test limit of 1000x800 / {LIMIT_CELLS} cells")
    env = environment()
    result = {"environment": env, "runs": [], "summary": {}}
    for sz in sizes:
        name = f"w{sz}"
        walls = []
        for r in range(reps):
            rec = run_one(name, out / "runs" / f"{sz}_r{r}", False)
            result["runs"].append(rec)
            if rec["returncode"] == 0:
                walls.append(rec["perf"]["wall_s"])
            print(json.dumps({k: rec.get(k) for k in ("name", "returncode", "process_wall_s",
                              "peak_rss_bytes", "cores_busy_mean")}), flush=True)  # fmt: skip
            json.dump(result, open(out / "performance_baseline.json", "w"), indent=1)
        if "--cprofile" in argv:
            rec = run_one(name, out / "runs" / f"{sz}_prof", True)
            result["runs"].append(rec)
            print(json.dumps({"name": name, "cprofile": True, "rc": rec["returncode"]}),
                  flush=True)  # fmt: skip
        if walls:
            result["summary"][sz] = {
                "reps": len(walls),
                "wall_median_s": statistics.median(walls),
                "wall_min_s": min(walls),
                "wall_max_s": max(walls),
            }
        json.dump(result, open(out / "performance_baseline.json", "w"), indent=1)
    print("BASELINE_DONE", flush=True)


if __name__ == "__main__":
    main(sys.argv[1:])
