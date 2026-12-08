"""GWC-PERF-01: profile one full generation of a fixed world.

Usage: python tools/gwc_perf/profile_world.py NAME OUT_DIR [--cprofile] [--save-pkl]
NAME is a world of tools/cryo_cal/worlds.py (polN1, calWarm, ...) or wSIZE (w200x150,
w500x300, w1000x800: default settings, seed "gwcperf").
Writes OUT_DIR/NAME.perf.json (wall/CPU time, peak RSS, stage spans from the progress
reports, project timings, fingerprint digest), OUT_DIR/NAME.fp.json (per-array hashes) and,
with --cprofile, OUT_DIR/NAME.pstats + NAME.hotspots.txt.
"""

from __future__ import annotations

import cProfile
import json
import os
import pickle
import platform
import pstats
import resource
import subprocess
import sys
import time
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cryo_cal"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import fingerprint as FP  # noqa: E402

from hexworld import Config, generate  # noqa: E402
from hexworld.genlog import Recorder  # noqa: E402


def world_config(name: str) -> Config:
    if name.startswith("w") and "x" in name:
        w, h = (int(v) for v in name[1:].split("x"))
        return Config(seed="gwcperf", width=w, height=h)
    import worlds  # tools/cryo_cal/worlds.py

    return worlds.config(name)


def _timings(p) -> dict:
    out = {}
    for k, v in vars(p).items():
        t = getattr(v, "timings", None)
        if isinstance(t, dict) and t:
            out[k] = {kk: vv for kk, vv in t.items() if isinstance(vv, (int, float))}
    if isinstance(getattr(p, "timings", None), dict):
        out["project"] = dict(p.timings)
    return out


def main(name, out, use_cprofile=False, save_pkl=False):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    c = world_config(name)
    rec = Recorder()
    prof = cProfile.Profile() if use_cprofile else None
    t0, c0 = time.perf_counter(), time.process_time()
    if prof:
        prof.enable()
    p = generate(c, progress=rec.wrap(None))
    if prof:
        prof.disable()
    wall, cpu = time.perf_counter() - t0, time.process_time() - c0
    rec.finish()
    fp, sc = FP.everything(p)
    rev = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True,
                         text=True).stdout.strip()  # fmt: skip
    info = {
        "name": name,
        "git": rev,
        "size": f"{c.width}x{c.height}",
        "wall_s": round(wall, 1),
        "cpu_s": round(cpu, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "cprofile": bool(prof),
        "threads_env": {
            k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS")
        },  # fmt: skip
        "host": {
            "cpus": os.cpu_count(),
            "python": platform.python_version(),
            "machine": platform.machine(),
        },  # fmt: skip
        "stages": rec.spans(),
        "timings": _timings(p),
        "arrays": len(fp),
        "digest": FP.digest(fp),
        "config": asdict(c),
    }
    json.dump(info, open(out / f"{name}.perf.json", "w"), indent=1, default=str)
    json.dump(fp, open(out / f"{name}.fp.json", "w"), indent=0)
    json.dump(sc, open(out / f"{name}.sc.json", "w"), indent=0, default=str)
    if prof:
        prof.dump_stats(out / f"{name}.pstats")
        with open(out / f"{name}.hotspots.txt", "w") as fh:
            st = pstats.Stats(prof, stream=fh).strip_dirs()
            fh.write("== by tottime ==\n")
            st.sort_stats("tottime").print_stats(60)
            fh.write("\n== by cumtime ==\n")
            st.sort_stats("cumulative").print_stats(120)
    if save_pkl:
        pickle.dump(p, open(out / f"{name}.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(json.dumps({k: info[k] for k in ("name", "git", "wall_s", "cpu_s", "peak_rss_mb",
                                            "arrays", "digest")}))  # fmt: skip


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], "--cprofile" in a, "--save-pkl" in a)
