"""GWC-C2 world matrix: one run of the pre-registered plan (docs/gwc/c2/C2_PLAN.md).

Usage: python tools/gwc_c2/matrix_run.py RUN OUT_DIR

RUN = WORLD:VARIANT
  WORLD   calWarm | polN1 | w300x200 (full ice, as the C1 matrix) |
          w500x300 | w1000x800 (seed gwcimpact, the default fast ice)
  VARIANT A (legacy) | C1 (conservative_v1 orography) | C2 (unified_v1 soil) | C1C2 (both)

Writes OUT_DIR/RUN.pkl (the slim project of impact_run.py plus what the C2 comparison reads:
the present-day and relief-forming networks, the unified balance summary, the v4 surface)
and OUT_DIR/RUN.run.json (config hash, timings, peak RSS, the ledgers).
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

from hexworld import generate  # noqa: E402

FULL_ICE = ("calWarm", "polN1", "w300x200")
VARIANTS = {
    "A": ("legacy", "legacy"),
    "C1": ("conservative_v1", "legacy"),
    "C2": ("legacy", "unified_v1"),
    "C1C2": ("conservative_v1", "unified_v1"),
}
#: hydrology layers the comparison reads (besides those of impact_run.slim)
EXTRA = ("flow_receiver", "river_mask", "lake_id", "discharge_m3_s", "runoff_mm_yr",
         "endorheic_mask", "land_mask", "lake_fraction", "basin_id")  # fmt: skip


def build(run: str):
    world, variant = run.split(":")
    cfg = IR.world_config(world)
    if world in FULL_ICE:  # the ice of the C1 matrix
        cfg = replace(cfg, earth=replace(cfg.earth, ice_spinup="full"))
    oro, soil = VARIANTS[variant]
    return replace(cfg, hydrology=replace(cfg.hydrology, orography_mode=oro, soil_mode=soil))


def main(run: str, out: str):
    cfg = build(run)
    t0 = time.perf_counter()
    p = generate(cfg)
    dt = time.perf_counter() - t0
    Path(out).mkdir(parents=True, exist_ok=True)
    slim = IR.slim(p)
    hy = p.hydro.layers
    slim.hydro.layers.update({k: hy[k] for k in EXTRA if k in hy})
    slim.v4_elevation = p.cache.get("v4_evolution", {}).get("elevation")
    slim.env_summary = p.env.summary if p.env is not None else None
    slim.lakes = p.hydro.lakes
    slim.rivers = p.hydro.summary.get("rivers")
    with open(Path(out) / f"{run.replace(':', '_')}.pkl", "wb") as fh:
        pickle.dump(slim, fh, protocol=pickle.HIGHEST_PROTOCOL)
    cdict = asdict(cfg)
    ice = (p.earth.summary or {}).get("ice", {}) if p.earth is not None else {}
    env_s = p.env.summary if p.env is not None else {}
    info = {
        "run": run,
        "seed": cfg.seed,
        "size": f"{cfg.width}x{cfg.height}",
        "hex_spacing_km": cfg.hex_spacing_km,
        "config_sha256": hashlib.sha256(
            json.dumps(cdict, sort_keys=True, default=str).encode()
        ).hexdigest(),
        "orography_mode": cfg.hydrology.orography_mode,
        "soil_mode": cfg.hydrology.soil_mode,
        "ice_spinup": cfg.earth.ice_spinup,
        "generate_s": round(dt, 2),
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "timings": getattr(p, "timings", None),
        "cryo_status": ice.get("status"),
        "unified_balance": env_s.get("unified_balance"),
        "relief_forming_network": p.hydro.summary.get("relief_forming_network"),
        "hydro_summary": {
            k: p.hydro.summary.get(k)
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
        "warnings": list(p.warnings),
        "config": cdict,
    }
    with open(Path(out) / f"{run.replace(':', '_')}.run.json", "w") as fh:
        json.dump(info, fh, indent=1, default=str)
    print(json.dumps({k: info[k] for k in ("run", "generate_s", "peak_rss_mib", "cryo_status")}))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
