"""GWC-C1 world matrix: one run of the pre-registered plan (docs/gwc/c1/C1_PLAN.md).

Usage: python tools/gwc_c1/matrix_run.py RUN OUT_DIR

RUN = WORLD:VARIANT[:OPTION...]
  WORLD   calWarm | calWarm2 | calWarm3 | polN1 | polN2 | polN3 | w300x200 | w300x200s2 |
          w300x200s3 | wWxH (seed gwcimpact, defaults) | scaleKM (8000x6000 km, seed gwcC1sc)
  VARIANT A (legacy) | C1 (conservative_v1) | N (+0.1 % control) | B1 (old impact patch)
  OPTION  frozen (erosion off: v4 relief independent of the rain) | legacyeng (engine
          legacy) | fastice (keep the default fast ice; the matrix worlds use full ice)

Writes OUT_DIR/RUN.pkl (the slim project of impact_run.py plus the hex layers C1 reads)
and OUT_DIR/RUN.run.json (config hash, timings, peak RSS, the orography ledger, time of
the redistribution module summed over all its calls).
"""

from __future__ import annotations

import hashlib
import json
import pickle
import resource
import sys
import time
from dataclasses import asdict, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "cryo_cal"))
sys.path.insert(0, str(ROOT / "tools" / "gwc_c"))

import impact_run as IR  # noqa: E402

from hexworld import Config, generate  # noqa: E402
from hexworld.stages import orography as O  # noqa: E402

SEEDS = {"calWarm2": "calWarm2", "calWarm3": "calWarm3", "polN2": "polN2", "polN3": "polN3",
         "w300x200s2": "gwcimpact2", "w300x200s3": "gwcimpact3"}  # fmt: skip
SCALE = {"scale100": (100.0, 80, 60), "scale75": (75.0, 107, 80),
         "scale50": (50.0, 160, 120), "scale25": (25.0, 320, 240)}  # fmt: skip


def world_config(world: str) -> Config:
    import worlds

    if world in SCALE:
        km, w, h = SCALE[world]
        return Config(seed="gwcC1sc", width=w, height=h, hex_spacing_km=km)
    if world in ("calWarm2", "calWarm3", "polN2", "polN3"):
        base = worlds.config("calWarm" if world.startswith("cal") else "polN1")
        return replace(base, seed=SEEDS[world])
    if world in ("w300x200s2", "w300x200s3"):
        return Config(seed=SEEDS[world], width=300, height=200)
    return IR.world_config(world)


def build(run: str):
    world, variant, *opts = run.split(":")
    cfg = world_config(world)
    matrix = world.startswith(("calWarm", "polN", "w300x200"))
    if matrix and "fastice" not in opts:  # the ice of the impact study (before 1.39)
        cfg = replace(cfg, earth=replace(cfg.earth, ice_spinup="full"))
    if "frozen" in opts:
        cfg = replace(cfg, erosion=replace(cfg.erosion, enabled=False))
    if "legacyeng" in opts:
        cfg = replace(cfg, erosion=replace(cfg.erosion, engine="legacy"))
    patches = []
    if variant == "C1":
        cfg = replace(cfg, hydrology=replace(cfg.hydrology, orography_mode="conservative_v1"))
    elif variant == "N":
        patches = IR.apply(False, False, nudge=True)
    elif variant == "B1":
        patches = IR.apply(True, False)
    elif variant != "A":
        raise SystemExit(f"unknown variant {variant}")
    return cfg, patches


def main(run: str, out: str):
    cfg, patches = build(run)
    calls = {"n": 0, "s": 0.0}
    orig = O.redistribute

    def timed(*a, **k):  # measurement only (the tool, not the generator)
        t = time.perf_counter()
        r = orig(*a, **k)
        calls["n"] += 1
        calls["s"] += time.perf_counter() - t
        return r

    O.redistribute = timed
    t0 = time.perf_counter()
    p = generate(cfg)
    dt = time.perf_counter() - t0
    Path(out).mkdir(parents=True, exist_ok=True)
    slim = IR.slim(p)
    hy = p.hydro.layers
    slim.hydro.layers.update({k: hy[k] for k in ("precipitation_djf_mm", "precipitation_jja_mm",
                                                  "potential_evapotranspiration_mm_yr")
                              if k in hy})  # fmt: skip
    slim.v4_elevation = p.cache.get("v4_evolution", {}).get("elevation")
    with open(Path(out) / f"{run.replace(':', '_')}.pkl", "wb") as fh:
        pickle.dump(slim, fh, protocol=pickle.HIGHEST_PROTOCOL)
    cdict = asdict(cfg)
    oro = (p.hydro.summary or {}).get("orography")
    ice = (p.earth.summary or {}).get("ice", {}) if p.earth is not None else {}
    info = {
        "run": run,
        "seed": cfg.seed,
        "size": f"{cfg.width}x{cfg.height}",
        "hex_spacing_km": cfg.hex_spacing_km,
        "config_sha256": hashlib.sha256(
            json.dumps(cdict, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "orography_mode": cfg.hydrology.orography_mode,
        "erosion": {"enabled": cfg.erosion.enabled, "engine": cfg.erosion.engine},
        "ice_spinup": cfg.earth.ice_spinup,
        "patches": patches,
        "generate_s": round(dt, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "orography_module_calls": calls["n"],
        "orography_module_s": round(calls["s"], 3),
        "timings": getattr(p, "timings", None),
        "cryo_status": ice.get("status"),
        "orography": oro,
        "config": cdict,
    }
    with open(Path(out) / f"{run.replace(':', '_')}.run.json", "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(json.dumps({k: info[k] for k in ("run", "generate_s", "peak_rss_mib",
                                           "orography_module_calls", "orography_module_s",
                                           "cryo_status")}))  # fmt: skip


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
