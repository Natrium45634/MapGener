"""GWC-C1.1 world matrix: one run of the pre-registered plan (docs/gwc/c11/C11_PLAN.md).

Usage: python tools/gwc_c11/run.py RUN OUT_DIR

RUN = WxH:SEED:MODE[:capture]
  MODE  L (legacy) | C1 (conservative_v1) | C11 (conservative_v1_1)
  capture  also save the inputs of every redistribution call (module benchmark)

Refuses sizes above 1000 x 800 / 800 000 cells before anything is allocated (L01).
Writes OUT_DIR/RUN.pkl (slim project), OUT_DIR/RUN.run.json (timings, peak RSS, the time
of the redistribution module and of hex_climate over all their calls, hashes of every
array of every project part, environment) and with ``capture`` OUT_DIR/RUN.capture/.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import platform
import resource
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "gwc_c"))

MAX_W, MAX_H, MAX_CELLS = 1000, 800, 800_000
MODES = {"L": "legacy", "C1": "conservative_v1", "C11": "conservative_v1_1"}


def parse(run: str):
    size, seed, mode, *opts = run.split(":")
    w, h = (int(v) for v in size.lower().split("x"))
    if w > MAX_W or h > MAX_H or w * h > MAX_CELLS:  # L01: before any allocation
        raise SystemExit(f"size {w}x{h} is above the test limit {MAX_W}x{MAX_H}")
    if mode not in MODES:
        raise SystemExit(f"unknown mode {mode}")
    return w, h, seed, mode, opts


def environment() -> dict:
    import numpy
    import scipy

    def read(p):
        try:
            return Path(p).read_text().strip()
        except OSError:
            return None

    return {
        "python": sys.version.split()[0],
        "numpy": numpy.__version__,
        "scipy": scipy.__version__,
        "platform": platform.platform(),
        "cpu": next(
            (
                ln.split(":", 1)[1].strip()
                for ln in (read("/proc/cpuinfo") or "").splitlines()
                if ln.startswith("model name")
            ),
            platform.processor(),
        ),  # fmt: skip
        "cpu_count": os.cpu_count(),
        "mem_total_kib": next(
            (
                int(ln.split()[1])
                for ln in (read("/proc/meminfo") or "").splitlines()
                if ln.startswith("MemTotal")
            ),
            None,
        ),  # fmt: skip
        "cgroup_memory_max": read("/sys/fs/cgroup/memory.max"),
        "threads_env": {
            k: os.environ.get(k)
            for k in (
                "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "MKL_NUM_THREADS",
                "NUMBA_NUM_THREADS",
            )
        },  # fmt: skip
        "pmge_library": os.environ.get("HEXWORLD_PMGE_LIBRARY"),
    }


def array_hashes(p) -> dict:
    """sha256[:16] of every array layer of every part of the project."""
    out = {}
    for name, part in sorted(vars(p).items()):
        lay = getattr(part, "layers", None)
        if not isinstance(lay, dict):
            continue
        for k, v in sorted(lay.items()):
            a = np.asarray(v)
            if a.dtype == object:
                continue
            out[f"{name}.{k}"] = hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()[:16]
    return out


def main(run: str, out: str):
    w, h, seed, mode, opts = parse(run)
    import impact_run as IR

    from hexworld import Config, generate
    from hexworld.stages import climate as CL
    from hexworld.stages import orography as O

    cfg = Config(seed=seed, width=w, height=h)
    cfg = replace(cfg, hydrology=replace(cfg.hydrology, orography_mode=MODES[mode]))
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = run.replace(":", "_")
    cap_dir = out_dir / f"{tag}.capture" if "capture" in opts else None
    if cap_dir:
        cap_dir.mkdir(exist_ok=True)
    calls = {"n": 0, "s": 0.0, "hc_n": 0, "hc_s": 0.0}
    orig = O.redistribute

    def timed(*a, **k):  # measurement only (the tool, not the generator)
        if cap_dir is not None:
            lay = a[3]
            np.savez(
                cap_dir / f"call_{calls['n']:03d}.npz",
                p0=a[0], praw=a[1], land=a[2], wind_u=k["wind_u"], wind_v=k["wind_v"],
                lat=np.asarray(k.get("lat_deg") if k.get("lat_deg") is not None else []),
                meta=np.array(json.dumps({
                    "w": int(lay.width), "h": int(lay.height),
                    "spacing_km": float(lay.spacing_km), "sigma_km": k["sigma_km"],
                    "radius_km": k["radius_km"], "planet": bool(k.get("planet", False)),
                    "period_share": k.get("period_share", 1.0)})),
            )  # fmt: skip
        t = time.perf_counter()
        r = orig(*a, **k)
        calls["n"] += 1
        calls["s"] += time.perf_counter() - t
        return r

    O.redistribute = timed
    hc_orig = CL.hex_climate

    def hc_timed(*a, **k):
        t = time.perf_counter()
        r = hc_orig(*a, **k)
        calls["hc_n"] += 1
        calls["hc_s"] += time.perf_counter() - t
        return r

    for name, mod in list(sys.modules.items()):
        if name.startswith("hexworld") and getattr(mod, "hex_climate", None) is hc_orig:
            mod.hex_climate = hc_timed
    t0 = time.perf_counter()
    p = generate(cfg)
    dt = time.perf_counter() - t0
    slim = IR.slim(p)
    hy = p.hydro.layers
    slim.hydro.layers.update({k: hy[k] for k in (
        "precipitation_djf_mm", "precipitation_mam_mm", "precipitation_jja_mm",
        "precipitation_son_mm", "potential_evapotranspiration_mm_yr", "latitude_deg",
        "temperature_mean_c") if k in hy})  # fmt: skip
    slim.v4_elevation = p.cache.get("v4_evolution", {}).get("elevation")
    wc = p.cache["v4_climate"]["world"]
    slim.layout = {"width": w, "height": h, "spacing_km": float(p.layout.spacing_km)}
    with open(out_dir / f"{tag}.pkl", "wb") as fh:
        pickle.dump(slim, fh, protocol=pickle.HIGHEST_PROTOCOL)
    ice = (p.earth.summary or {}).get("ice", {}) if p.earth is not None else {}
    info = {
        "run": run,
        "seed": seed,
        "size": f"{w}x{h}",
        "mode": MODES[mode],
        "hex_spacing_km": float(p.layout.spacing_km),
        "world_cell_km": float(wc.grid["cell_km"]),
        "config_sha256": hashlib.sha256(
            json.dumps(asdict(cfg), sort_keys=True, default=str).encode()
        ).hexdigest(),
        "generate_s": round(dt, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "orography_module_calls": calls["n"],
        "orography_module_s": round(calls["s"], 3),
        "hex_climate_calls": calls["hc_n"],
        "hex_climate_s": round(calls["hc_s"], 3),
        "timings": getattr(p, "timings", None),
        "cryo_status": ice.get("status"),
        "orography": (p.hydro.summary or {}).get("orography"),
        "hydro_summary": {
            k: (p.hydro.summary or {}).get(k)
            for k in (
                "rivers",
                "river_segments",
                "lakes",
                "closed_lakes",
                "lake_share_of_land",
                "endorheic_share_of_land",
                "runoff_ratio",
                "max_discharge_m3_s",
            )
        },  # fmt: skip
        "hashes": array_hashes(p),
        "environment": environment(),
        "config": asdict(cfg),
    }
    with open(out_dir / f"{tag}.run.json", "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(json.dumps({k: info[k] for k in ("run", "generate_s", "peak_rss_mib",
                                           "orography_module_calls", "orography_module_s",
                                           "hex_climate_calls", "hex_climate_s",
                                           "cryo_status")}))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
