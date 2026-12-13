"""CSE C2 (BENCHMARK_PLAN section 1): the absence detector against the LEGACY core on a stored
world, with the counters of expensive calls, time and memory (alternating repeats).

Loads the world up to v45 from a checkpoint store. Per repeat it runs, alternately, the
STATE path (forcing, detector, publication of the state) and the LEGACY cryosphere
(``cryo.stage.run`` for the Earth owner, handoff deferred). The first LEGACY run is the
reference of G2-1 (reservoirs) and G2-3 (bare terms).

    python tools/cse/c2_check.py OUT.json --world B09 --store STORE [--repeats 3]
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
import tracemalloc
from collections import defaultdict
from pathlib import Path

CALLS: dict = defaultdict(int)


def _count(obj, name: str, key: str) -> None:
    orig = getattr(obj, name)

    def wrapped(*a, **kw):
        CALLS[key] += 1
        return orig(*a, **kw)

    setattr(obj, name, wrapped)


def _rss_kb(field: str) -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith(field + ":"):
            return int(line.split()[1])
    return -1


def _reset_peak() -> bool:
    try:
        Path("/proc/self/clear_refs").write_text("5")
        return True
    except OSError:
        return False


def state_path(config, project):
    from hexworld.cryo import stage as CS
    from hexworld.cryo_state import detection as DT

    lay = project.layout
    t0 = time.perf_counter()
    geom, forcing, _nbr, _invalid = CS.build(config, project)
    t1 = time.perf_counter()
    sp = CS.params(config, "earth_v53").smb
    det = DT.detect(forcing, sp)
    t2 = time.perf_counter()
    state, led = DT.state_from_detection(det, geom, forcing, sp, (lay.height, lay.width))
    t3 = time.perf_counter()
    times = {"build_s": t1 - t0, "detect_s": t2 - t1, "publish_s": t3 - t2, "total_s": t3 - t0}
    return det, state, led, forcing, times


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)

    import numpy as np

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
    t_load = time.perf_counter() - t0
    for obj, name, key in (
        (M.Cryosphere, "__init__", "Cryosphere.__init__"),
        (M.Cryosphere, "spinup", "Cryosphere.spinup"),
        (M.Cryosphere, "run", "Cryosphere.run"),
        (M.Cryosphere, "advance", "Cryosphere.advance"),
        (M.Cryosphere, "transport", "Cryosphere.transport"),
        (TR, "step", "transport.step"),
        (HO, "handoff", "handoff.handoff"),
        (HO, "windows", "handoff.windows"),
    ):
        _count(obj, name, key)

    state_runs, legacy_runs = [], []
    ref = None
    last = None
    for r in range(args.repeats):
        # STATE path (counters, tracemalloc, process RSS high-water mark)
        CALLS.clear()
        peak_ok = _reset_peak()
        rss0 = _rss_kb("VmRSS")
        tracemalloc.start()
        det, state, led, forcing, times = state_path(config, project)
        _cur, tm_peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        hwm = _rss_kb("VmHWM")
        state_runs.append({
            "repeat": r,
            "times_s": {k: round(v, 4) for k, v in times.items()},
            "expensive_calls": dict(CALLS),
            "tracemalloc_peak_mb": round(tm_peak / 2**20, 2),
            "rss_increase_mb": round((hwm - rss0) / 1024, 2) if peak_ok else None,
        })  # fmt: skip
        last = (det, state, led, forcing)
        # LEGACY cryosphere (same project, handoff deferred as in the pipeline)
        CALLS.clear()
        _reset_peak()
        rss0 = _rss_kb("VmRSS")
        t0 = time.perf_counter()
        layers, csum, cr, res = CS.run(config, project, "earth_v53", lazy_handoff=True)
        wall = time.perf_counter() - t0
        hwm = _rss_kb("VmHWM")
        legacy_runs.append({
            "repeat": r,
            "wall_s": round(wall, 4),
            "expensive_calls": dict(CALLS),
            "rss_increase_mb": round((hwm - rss0) / 1024, 2) if peak_ok else None,
            "status": csum.get("status"),
        })  # fmt: skip
        if ref is None:
            ref = layers
        print(args.world, r, state_runs[-1]["times_s"]["total_s"], wall, flush=True)

    det, state, led, forcing = last
    n = forcing.land.size
    flat = lambda k: np.asarray(ref[k], np.float64).reshape(-1, n) if np.asarray(ref[k]).ndim == 3 \
        else np.asarray(ref[k], np.float64).ravel()  # noqa: E731  # fmt: skip
    # G2-1: LEGACY reservoirs against the detector
    res_cells = np.zeros(n, bool)
    per = {}
    for k in ("cryo_ice_mass_kg", "cryo_firn_on_body_kg", "cryo_standalone_firn_kg",
              "cryo_body_fraction_cell", "cryo_standalone_firn_fraction_cell",
              "cryo_perennial_snow_fraction_cell"):  # fmt: skip
        m = np.nan_to_num(flat(k)) > 0
        per[k] = int(m.sum())
        res_cells |= m
    facet = (np.nan_to_num(flat("cryo_firn_facet_kg")) > 0).any(axis=0)
    per["cryo_firn_facet_kg(any facet)"] = int(facet.sum())
    res_cells |= facet
    seed = np.nan_to_num(flat("ice_seed_m")) > 0
    ids = flat("cryo_ice_id").astype(np.int64)
    fed_ids = set(np.unique(ids[det.active & (ids >= 0)]).tolist())
    fed = np.isin(ids, list(fed_ids)) & (ids >= 0)
    ice = np.nan_to_num(flat("cryo_ice_mass_kg")) > 0
    firnish = res_cells & ~ice & ~(np.nan_to_num(flat("cryo_body_fraction_cell")) > 0)
    outside_body = ice & ~det.active & ~fed
    outside_firn = firnish & ~det.active
    if det.status == DT.ABSENT:
        g21 = "PASS" if not res_cells.any() else "FAIL"
    else:
        g21 = "PASS" if not (outside_body.any() or outside_firn.any()) else "FAIL"
    # G2-3: checks of the STATE and the bare terms against the LEGACY published copies
    checks = VA.check(state, ledger=led)
    bare_cmp = {}
    for name, src in (("bare_snowfall_mm_yr", "cryo_bare_snowfall_mm_yr"),
                      ("bare_rain_mm_yr", "cryo_bare_rain_mm_yr"),
                      ("bare_melt_potential_mm_yr", "cryo_bare_melt_potential_mm_yr"),
                      ("bare_sublimation_potential_mm_yr",
                       "cryo_bare_sublimation_potential_mm_yr"),
                      ("bare_balance_mm_yr", "cryo_bare_balance_mm_yr")):  # fmt: skip
        a = state.get(name)
        b = flat(src)
        fin = np.isfinite(a) & np.isfinite(b)
        rel = np.abs(a[fin] - b[fin]) / np.maximum(np.abs(a[fin]), 1.0)
        bare_cmp[name] = {
            "max_rel": float(rel.max()) if rel.size else 0.0,
            "nan_mismatch": int((np.isfinite(a) != np.isfinite(b)).sum()),
        }
    if det.status == DT.ABSENT:
        bad = [c for c in checks if c["role"] in ("HARD", "FUNCTIONAL") and c["status"] != "PASS"]
        g23 = "PASS" if not bad and all(
            v["max_rel"] <= VA.F32_REL and v["nan_mismatch"] == 0 for v in bare_cmp.values()
        ) else "FAIL"  # fmt: skip
    else:
        g23 = "NOT_APPLICABLE (POSSIBLE)"
    st_tot = [x["times_s"]["total_s"] for x in state_runs]
    lg = [x["wall_s"] for x in legacy_runs]
    calls_state = {}
    for x in state_runs:
        for k, v in x["expensive_calls"].items():
            calls_state[k] = calls_state.get(k, 0) + v
    g22 = ("PASS" if not calls_state else "FAIL") if det.status == DT.ABSENT else \
        "NOT_APPLICABLE (POSSIBLE)"  # fmt: skip
    med_s, med_l = statistics.median(st_tot), statistics.median(lg)
    tm_peak = max(x["tracemalloc_peak_mb"] for x in state_runs)
    rss_inc = [x["rss_increase_mb"] for x in state_runs if x["rss_increase_mb"] is not None]
    g24 = "PASS" if (med_s <= med_l / 3 and med_s <= 0.5 and tm_peak <= 50
                     and (not rss_inc or max(rss_inc) <= 50)) else "FAIL"  # fmt: skip
    if det.status != DT.ABSENT:
        g24 = f"INFO ({g24} on the numbers; G2-4 is defined for ABSENT worlds)"
    lay = project.layout
    rec = {
        "world": args.world,
        "size": f"{lay.width}x{lay.height}",
        "load_s": round(t_load, 1),
        "detector": {
            "status": det.status,
            "reason": det.reason,
            "active_cells": det.n_active,
            "land_cells": int(forcing.land.sum()),
            "timings_s": det.timings,
        },
        "legacy_reservoir_cells": per,
        "legacy_any_reservoir_cells": int(res_cells.sum()),
        "legacy_seed_cells": int(seed.sum()),
        "legacy_body_cells_outside_active_and_unfed": int(outside_body.sum()),
        "legacy_firn_snow_cells_outside_active": int(outside_firn.sum()),
        "legacy_fed_bodies": len(fed_ids),
        "legacy_bodies": int(len(set(ids[ids >= 0].tolist()))),
        "state_checks": checks,
        "ledger_closure": led.closure(),
        "bare_terms_vs_legacy": bare_cmp,
        "state_runs": state_runs,
        "legacy_runs": legacy_runs,
        "state_median_s": round(med_s, 4),
        "state_min_max_s": [round(min(st_tot), 4), round(max(st_tot), 4)],
        "legacy_median_s": round(med_l, 3),
        "legacy_min_max_s": [min(lg), max(lg)],
        "ratio_legacy_over_state": round(med_l / med_s, 1),
        "gates": {"G2-1": g21, "G2-2": g22, "G2-3": g23, "G2-4": g24},
        "rss_note": "process VmHWM reset via /proc/self/clear_refs before each path",
    }
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    print(json.dumps(rec["gates"]), rec["detector"]["status"], rec["state_median_s"],
          rec["legacy_median_s"])  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
