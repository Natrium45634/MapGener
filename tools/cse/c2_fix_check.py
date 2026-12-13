"""CSE C2 fix cycle (BENCHMARK_PLAN section 1, thresholds unchanged): land-only forcing.

On a stored world (loaded up to v45, no dynamics):

* equivalence: ``cryo_state.forcing.build_land`` against ``cryo.stage.build`` on the support
  columns (forcing bit for bit, support mask, invalid cells, global/compact indices) and the
  land-only detector against the full-grid one (status, active mask, bare terms bit for bit);
* with ``--repeats``: the STATE path (``detection.run_state``: forcing, detector,
  publication) alternating with the LEGACY cryosphere; tracemalloc peak and the process RSS
  high-water increase of the whole STATE path, publication included; counters of the
  expensive calls. G2-4 is evaluated with the thresholds of section 1 unchanged.

    python tools/cse/c2_fix_check.py OUT.json --world B09 --store STORE [--repeats 3]
    python tools/cse/c2_fix_check.py OUT.json --world B05 --store STORE --repeats 1 --state-only
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
import tracemalloc
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from c2_check import CALLS, _count, _reset_peak, _rss_kb  # noqa: E402


def _eq(a, b) -> bool:
    import numpy as np

    a, b = np.asarray(a), np.asarray(b)
    return a.shape == b.shape and a.dtype == b.dtype and np.array_equal(a, b, equal_nan=True)


def equivalence(config, project) -> dict:
    import numpy as np

    from hexworld.cryo import stage as CS
    from hexworld.cryo_state import detection as DT
    from hexworld.cryo_state.forcing import build_land, cell_area_m2

    sp = CS.params(config, "earth_v53").smb
    geom, frc, _nbr, invalid = CS.build(config, project)
    lf = build_land(config, project)
    on_full = np.nonzero(frc.land)[0]
    out = {
        "support_mask_equal": _eq(lf.land, frc.land),
        "compact_index_equal": _eq(lf.on, on_full),
        "invalid_equal": lf.invalid == invalid,
        "scheme_equal": lf.sublimation_scheme == frc.sublimation_scheme,
        "columns": int(lf.on.size),
        "cells": int(lf.n),
    }
    for k in ("t_m", "p_m", "sub_m"):
        out[f"{k}_bitwise"] = _eq(getattr(lf, k), getattr(frc, k)[:, on_full])
    for k in ("lat_deg", "sigma_m", "z_m"):
        out[f"{k}_bitwise"] = _eq(getattr(lf, k), getattr(frc, k)[on_full])
    planet = getattr(config, "mode", "regional") == "planet"
    lat_all = project.hydro.layers["latitude_deg"] if planet else None
    out["cell_area_bitwise"] = _eq(cell_area_m2(project.layout, lat_all, planet), geom.area_m2)
    d_full = DT.detect(frc, sp)
    st, _led, d_land, _lf = DT.run_state(config, project, sp)
    out["status_full"] = d_full.status
    out["status_land"] = d_land.status
    out["status_equal"] = d_full.status == d_land.status
    out["active_equal"] = _eq(d_full.active, d_land.active)
    out["active_columns"] = int(np.asarray(d_land.active).sum())
    bare = {"on": _eq(d_full.on, d_land.on), "kf": _eq(d_full.kf, d_land.kf)}
    bare["keys_equal"] = sorted(d_full.bare) == sorted(d_land.bare)
    for k, v in d_full.bare.items():
        bare[k] = _eq(v, d_land.bare.get(k))
    out["detection_arrays_bitwise"] = bare
    # no false ABSENT: the land-only path may report ABSENT only where the full one does
    out["false_absent"] = d_land.status == "ABSENT" and d_full.status != "ABSENT"
    out["published_fields"] = len(st.values)
    out["pass"] = bool(
        out["support_mask_equal"]
        and out["compact_index_equal"]
        and out["invalid_equal"]
        and out["scheme_equal"]
        and all(v for k, v in out.items() if k.endswith("_bitwise") and isinstance(v, bool))
        and out["status_equal"]
        and out["active_equal"]
        and all(bare.values())
        and not out["false_absent"]
    )
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--repeats", type=int, default=0)
    ap.add_argument("--state-only", action="store_true", help="no LEGACY run (no dynamics)")
    args = ap.parse_args(argv)

    from hexworld.cryo import handoff as HO
    from hexworld.cryo import model as M
    from hexworld.cryo import stage as CS
    from hexworld.cryo import transport as TR
    from hexworld.cryo_state import detection as DT
    from hexworld.cryo_state import validate as VA
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    config = world_config(args.world)
    t0 = time.perf_counter()
    project, _dec = run_with_checkpoints(config, CheckpointStore(args.store), until="v45")
    rep = {"world": args.world, "load_s": round(time.perf_counter() - t0, 2)}
    rep["equivalence"] = equivalence(config, project)
    print(args.world, "equivalence", rep["equivalence"]["pass"], flush=True)

    for obj, name, key in (
        (M.Cryosphere, "__init__", "Cryosphere.__init__"),
        (M.Cryosphere, "spinup", "Cryosphere.spinup"),
        (M.Cryosphere, "run", "Cryosphere.run"),
        (M.Cryosphere, "advance", "Cryosphere.advance"),
        (TR, "step", "transport.step"),
        (HO, "handoff", "handoff.handoff"),
        (CS, "build", "cryo.stage.build"),
    ):
        _count(obj, name, key)

    state_runs, legacy_runs = [], []
    for r in range(args.repeats):
        CALLS.clear()
        peak_ok = _reset_peak()
        rss0 = _rss_kb("VmRSS")
        tracemalloc.start()
        t0 = time.perf_counter()
        st, led, det, lf = DT.run_state(config, project)
        wall = time.perf_counter() - t0
        _cur, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        hwm = _rss_kb("VmHWM")
        checks = VA.check(st, ledger=led)
        state_runs.append({
            "repeat": r,
            "wall_s": round(wall, 4),
            "status": det.status,
            "expensive_calls": dict(CALLS),
            "tracemalloc_peak_mb": round(tm_peak / 2**20, 2),
            "rss_increase_mb": round((hwm - rss0) / 1024, 2) if peak_ok else None,
            "validate_verdict": VA.verdict(checks),
            "validate_fail": [c["check"] for c in checks if c["status"] == "FAIL"],
        })  # fmt: skip
        del st, led, det, lf
        if args.state_only:
            print(args.world, r, state_runs[-1]["wall_s"], flush=True)
            continue
        CALLS.clear()
        _reset_peak()
        rss0 = _rss_kb("VmRSS")
        t0 = time.perf_counter()
        _layers, csum, _cr, _res = CS.run(config, project, "earth_v53", lazy_handoff=True)
        wall = time.perf_counter() - t0
        hwm = _rss_kb("VmHWM")
        legacy_runs.append({
            "repeat": r,
            "wall_s": round(wall, 4),
            "expensive_calls": dict(CALLS),
            "rss_increase_mb": round((hwm - rss0) / 1024, 2) if peak_ok else None,
        })  # fmt: skip
        del _layers, _cr, _res
        print(args.world, r, state_runs[-1]["wall_s"], wall, flush=True)

    if state_runs and not args.state_only:
        sw = [x["wall_s"] for x in state_runs]
        lw = [x["wall_s"] for x in legacy_runs]
        tm = max(x["tracemalloc_peak_mb"] for x in state_runs)
        rss = [x["rss_increase_mb"] for x in state_runs if x["rss_increase_mb"] is not None]
        rss_max = max(rss) if rss else None
        expensive = sum(sum(x["expensive_calls"].values()) for x in state_runs)
        med_s, med_l = statistics.median(sw), statistics.median(lw)
        g24 = {
            "state_median_s": med_s,
            "state_min_max_s": [min(sw), max(sw)],
            "legacy_median_s": med_l,
            "legacy_min_max_s": [min(lw), max(lw)],
            "time_ratio": round(med_s / med_l, 4),
            "tracemalloc_peak_max_mb": tm,
            "rss_increase_max_mb": rss_max,
            "expensive_calls_total": expensive,
            "thresholds": "time <= 1/3 LEGACY and <= 0.5 s; tracemalloc and RSS <= 50 MB "
            "(section 1, unchanged)",
        }
        g24["pass"] = bool(
            med_s <= med_l / 3
            and med_s <= 0.5
            and tm <= 50
            and (rss_max is not None and rss_max <= 50)
        )
        rep["g2_4"] = g24
    if state_runs:
        rep["g2_2_expensive_calls_zero"] = all(not x["expensive_calls"] for x in state_runs)
    rep["state_runs"] = state_runs
    rep["legacy_runs"] = legacy_runs
    Path(args.out).write_text(json.dumps(rep, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
