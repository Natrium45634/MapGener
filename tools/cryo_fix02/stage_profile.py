"""CRYO-FIX-02 R35: time and peak memory of the canonical cryosphere stage on a generated
world of a given size (the stage re-run on the world's own inputs with the current code).

Usage: python tools/cryo_fix02/stage_profile.py PROJECT.pkl LABEL OUT_DIR
"""

from __future__ import annotations

import json
import pickle
import resource
import sys
import time
from pathlib import Path

from hexworld.cryo import stage as CS


def main(pkl, label, out):
    t0 = time.perf_counter()
    p = pickle.load(open(pkl, "rb"))
    load_s = time.perf_counter() - t0
    rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    owner = "earth_v53" if getattr(p.config.earth, "enabled", False) else "biomes_v50"
    t = time.perf_counter()
    layers, summ, _cr, res = CS.run(p.config, p, owner)
    dt = time.perf_counter() - t
    rec = {
        "label": label,
        "size": f"{p.layout.width}x{p.layout.height}",
        "cells": p.layout.width * p.layout.height,
        "owner": owner,
        "load_s": round(load_s, 1),
        "stage_s": round(dt, 1),
        "spinup_s": round(res.runtime_s, 1),
        "rss_before_stage_mb": round(rss0),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "status": summ.get("status"),
        "statuses": summ.get("statuses"),
        "years": res.state.time_yr,
        "solver": summ.get("solver"),
        "window_edge": summ.get("window_edge"),
        "flux_handoff_ready": (summ.get("flux_handoff") or {}).get("ready_for_water_coupling"),
        "flux_handoff_gate": (summ.get("flux_handoff") or {}).get("gate_reasons"),
        "body_area_km2": summ.get("body_area_km2"),
    }
    Path(out).mkdir(parents=True, exist_ok=True)
    json.dump(rec, open(Path(out) / f"profile_{label}.json", "w"), indent=1, default=str)
    print(json.dumps(rec, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3])
