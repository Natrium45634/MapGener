"""Fast ice spin-up variants against the full one on the same captured kernel.

Usage: python tools/gwc_perf/fast_ice_variants.py WORLD OUT_DIR [VARIANT ...]

WORLD: a name of tools/cryo_cal/worlds.py, or wWxH (default settings, seed "gwcfast").
The pipeline runs up to the cryosphere spin-up of the Earth stage and stops there: the
kernel (forcing, geometry, parameters) and its initial state are captured, then every
variant spins a copy of that initial state up:

* ``full``    - the production full spin-up (long steps to equilibrium, then the refined
  8-year phase to equilibrium again);
* ``cap5000`` - the 1.39.0 fast mode (stop at 5 000 model years);
* ``coarse``  - long steps to equilibrium, no refined phase (the same window criteria);

Metrics against ``full`` (what the consumers read): ice mass, body area, the hexes covered
by a body at least half (the biome ice-sheet rule, ``grounded_ice_view``) and the mean
absolute body-fraction difference on land. Writes OUT_DIR/WORLD.variants.json.
"""

from __future__ import annotations

import copy
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "gwc_perf"))

from fast_ice_check import world_config  # noqa: E402

from hexworld import generate  # noqa: E402
from hexworld.cryo import model as M  # noqa: E402
from hexworld.cryo import views as V  # noqa: E402
from hexworld.world_tools import full_ice_config  # noqa: E402


class _Captured(Exception):
    pass


def capture(cfg):
    box = {}
    orig = M.Cryosphere.spinup

    def grab(self, st, progress=None):
        box["cr"] = self
        box["st0"] = copy.deepcopy(st)
        raise _Captured

    M.Cryosphere.spinup = grab
    t = time.perf_counter()
    try:
        generate(cfg)
    except _Captured:
        pass
    finally:
        M.Cryosphere.spinup = orig
    box["pipeline_to_cryo_s"] = round(time.perf_counter() - t, 1)
    return box


VARIANTS = {
    "full": lambda p: p,
    "cap5000": lambda p: replace(p, max_years=5000.0, min_years=min(p.min_years, 5000.0)),
    "coarse": lambda p: replace(p, polish_step_years=None),
    # step-controller studies (the steady state of an implicit solve does not depend on dt)
    "coarse_p90": lambda p: replace(p, polish_step_years=None, picard=90),
    "coarse_g1": lambda p: replace(p, polish_step_years=None, dt_grow_after=1),
    "coarse_p90g1": lambda p: replace(p, polish_step_years=None, picard=90, dt_grow_after=1),
}


def run_variant(cr, st0, name):
    base = cr.p
    if name.startswith("paleo") and name[5:].isdigit():
        # the paleo-cooled analytic seed (an oversized sheet that retreats) + a capped spin-up
        y = float(name[5:])
        cr.p = replace(base, max_years=y, min_years=min(base.min_years, y))
        try:
            st = cr.initial_state(mode="paleoclimate_spinup")
            t = time.perf_counter()
            res = cr.spinup(st)
            wall = time.perf_counter() - t
        finally:
            cr.p = base
        v = V.derive(cr, res.state, res.diag)
        return res, wall, v, np.asarray(v["body_fraction_cell"], np.float64)
    if name.startswith("cap") and name[3:].isdigit():
        y = float(name[3:])
        cr.p = replace(base, max_years=y, min_years=min(base.min_years, y))
    else:
        cr.p = VARIANTS[name](base)
    try:
        t = time.perf_counter()
        res = cr.spinup(copy.deepcopy(st0))
        wall = time.perf_counter() - t
    finally:
        cr.p = base
    v = V.derive(cr, res.state, res.diag)
    f = np.asarray(v["body_fraction_cell"], np.float64)
    return res, wall, v, f


def main(world, out, names):
    import pickle

    cache = Path(out) / f"{world}.kernel.pkl"
    if cache.exists():
        box = pickle.load(open(cache, "rb"))
    else:
        box = capture(full_ice_config(world_config(world)))
        pickle.dump(box, open(cache, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    cr, st0 = box["cr"], box["st0"]
    land = np.asarray(cr.land, bool)
    rows = {}
    ref = None
    refp = Path(out) / f"{world}.full_ref.pkl"
    order = ["full"] + [n for n in names if n != "full"]
    if refp.exists() and "full" not in names:
        ref = pickle.load(open(refp, "rb"))
        rows["full"] = ref[0]
        order = names
    for name in order:
        res, wall, v, f = run_variant(cr, st0, name)
        sheet = f >= 0.5
        row = {
            "status": res.status,
            "years": round(res.state.time_yr, 1),
            "phases": res.phases,
            "spinup_s": round(wall, 1),
            "steps_accepted": int(res.ledger.get("steps_accepted", 0)),
            "rejections": {
                k: int(res.ledger.get(k, 0))
                for k in (
                    "steps_rejected",
                    "rejected_linear",
                    "rejected_pileup",
                    "rejected_nonlinear",
                )
            },
            "dt_max_yr": res.ledger.get("dt_max_yr"),
            "mass_Gt": float(res.state.ice_kg.sum()) / 1e12,
            "body_area_km2": float(np.asarray(v["body_area_m2"]).sum()) / 1e6,
            "sheet_hexes": int(sheet.sum()),
            "history": [
                {k: h[k] for k in ("phase", "year", "mass_kg", "area_km2", "rel_dmass")}
                for h in res.history
            ],
        }
        if ref is None:
            ref = (row, f, sheet)
            pickle.dump(ref, open(refp, "wb"))
        else:
            r, fr, sr = ref
            row["vs_full"] = {
                "mass_rel": row["mass_Gt"] / r["mass_Gt"] - 1 if r["mass_Gt"] else 0.0,
                "area_rel": row["body_area_km2"] / r["body_area_km2"] - 1
                if r["body_area_km2"]
                else 0.0,
                "sheet_hexes_differ": int((sheet != sr).sum()),
                "sheet_differ_share_of_full": float((sheet != sr).sum()) / max(int(sr.sum()), 1),
                "body_fraction_mad_land": float(np.abs(f - fr)[land].mean()),
                "time_share_of_full": row["spinup_s"] / max(r["spinup_s"], 1e-9),
            }
        rows[name] = row
        brief = {k: v for k, v in row.items() if k != "history"}
        print(name, json.dumps(brief, default=str), flush=True)
    outp = Path(out) / f"{world}.{'-'.join(order)}.variants.json"
    json.dump({"world": world, "pipeline_to_cryo_s": box["pipeline_to_cryo_s"],
               "variants": rows}, open(outp, "w"), indent=1, default=str)  # fmt: skip
    print("wrote", outp)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:] or ["cap5000", "coarse"])
