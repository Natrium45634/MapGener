"""CR0 instrumentation of the cryosphere solver (TSG Cryosphere Solver 2.0, §2.1).

Runs ``hexworld dev run`` (normally ``--world B05 --system v53 --save-groups none``) in this
process with timing wrappers around the cryosphere kernel. Nothing is changed in the
computation: the wrappers call the original functions with the same arguments and return
their results (the run's fingerprint is printed by the dev CLI and must equal the one of an
uninstrumented run).

Written per attempted time step (``steps.csv``): the caller (spin-up / handoff), the phase
(step cap), time, dt and the reason dt has its length, accepted or rejected and why, the
controller level, Picard iterations, transport window size, live columns of the facet
balance, ice cells, mass and area after the step, and the wall time split into the facet
balance (SMB, firn, ablation), the transport set-up, coefficient evaluations, sparse LU
solves, residual evaluations and the rest of the transport.

Usage::

    PYTHONPATH=src python tools/cryo2/cr0_instrument.py OUT_DIR -- dev run --world B05 \
        --system v53 --save-groups none --cache-dir STORE [--profile]
"""

from __future__ import annotations

import cProfile
import csv
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

from hexworld.cryo import handoff as HO
from hexworld.cryo import model as M
from hexworld.cryo import stage as CS
from hexworld.cryo import transport as T

ACC: dict[str, float] = {}
CNT: dict[str, int] = {}
CTX = {"caller": "other", "depth": 0, "spinup": 0}
ROWS: list[dict] = []
SPINUPS: list[dict] = []
WORLD: dict = {}
PROBES: list[dict] = []
#: step lengths (yr) of the transport probe at window ends (env CR0_PROBE_DT="15.625,31.25")
PROBE_DT = [float(x) for x in os.environ.get("CR0_PROBE_DT", "").split(",") if x]


def _timed(name, fn):
    def wrapped(*a, **k):
        t0 = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            ACC[name] = ACC.get(name, 0.0) + time.perf_counter() - t0
            CNT[name] = CNT.get(name, 0) + 1

    return wrapped


def _nominal_dt(cr, t, level):
    p = cr.p
    cap = p.step_years / (2.0**level)
    dt = min(p.first_step_years, cap)
    while True:
        nxt = min(dt * 2.0, cap)
        if nxt <= dt or t < dt * 2.0 - p.first_step_years - 1e-9:
            break
        dt = nxt
    return dt, cap


def _dt_reason(cr, t, level, dt):
    nominal, cap = _nominal_dt(cr, t, level)
    aligned = cr.dt_at(t, level)
    if dt < aligned - 1e-9:
        return "window_end"  # end of the 500-yr convergence window / handoff window
    if aligned < nominal - 1e-9:
        return "alignment"  # steps end on multiples of their length
    if nominal < cap - 1e-9:
        return "ramp"  # doubling from first_step_years
    if level > 0:
        return "controller_level"  # halved after a rejected step, not yet grown back
    return "step_cap"  # the phase's longest step (step_years / polish_step_years)


def install():
    orig_adv = M.Cryosphere.advance
    orig_tr = M.Cryosphere.transport
    orig_live = M.Cryosphere._live_columns
    orig_spin = M.Cryosphere.spinup
    orig_ho = HO.handoff
    orig_run = CS.run
    orig_sub = T.SubGeometry.__init__

    T._coefficients = _timed("coefficients", T._coefficients)
    T.residual = _timed("residual", T.residual)
    T.PatternLU.solve = _timed("lu_solve", T.PatternLU.solve)
    T.ring_masks = _timed("ring_masks", T.ring_masks)
    M.Cryosphere._local_geometry = _timed("local_geometry", M.Cryosphere._local_geometry)
    M.Cryosphere._surface_at = _timed("surface_pileup", M.Cryosphere._surface_at)
    T.step = _timed("transport_step", T.step)

    def sub_init(self, geom, mask):
        orig_sub(self, geom, mask)
        CTX["window_cells"] = int(self.cells.size)
        CTX["window_edges"] = int(self.i.size) if hasattr(self, "i") else -1

    T.SubGeometry.__init__ = sub_init

    def live(self, st, f):
        cols = orig_live(self, st, f)
        CTX["live_cols"] = -1 if cols is None else int(cols.size)
        return cols

    M.Cryosphere._live_columns = live

    def transport(self, h, dt, depth=0):
        if CTX["depth"]:
            return orig_tr(self, h, dt, depth)
        CTX["depth"] = 1
        t0 = time.perf_counter()
        try:
            return orig_tr(self, h, dt, depth)
        finally:
            CTX["depth"] = 0
            ACC["transport"] = ACC.get("transport", 0.0) + time.perf_counter() - t0

    M.Cryosphere.transport = transport

    def advance(self, st, dt, ledger=None, diag=None, split_transport=True):
        ACC.clear()
        CNT.clear()
        CTX.update(window_cells=0, window_edges=0, live_cols=-2)
        t = st.time_yr
        level = st.dt_level
        reason = _dt_reason(self, t, level, dt)
        d = diag if diag is not None else {}
        t0 = time.perf_counter()
        ok = orig_adv(self, st, dt, ledger, d, split_transport)
        wall = time.perf_counter() - t0
        ti = d.get("transport_info", {}) or {}
        tr = ACC.get("transport", 0.0)
        ice = st.ice_kg
        row = {
            "spinup": CTX["spinup"],
            "caller": CTX["caller"],
            "step_cap_yr": self.p.step_years,
            "t_yr": round(t, 6),
            "dt_yr": dt,
            "dt_reason": reason,
            "dt_level": level,
            "accepted": bool(ok),
            "reject_reason": "" if ok else str(ti.get("reason")),
            "picard_iterations": ti.get("iterations"),
            "linear_fail": ti.get("linear_fail"),
            "pileup": ti.get("pileup"),
            "limited_donors": ti.get("limited_donors"),
            "residual_max_m": ti.get("residual_max_m"),
            "window_cells": CTX["window_cells"],
            "live_cols": CTX["live_cols"],
            "ice_cells": int((ice > 0).sum()),
            "ice_mass_kg": float(ice.sum()),
            "firn_mass_kg": float(st.firn_kg.sum()),
            "wall_s": wall,
            "smb_firn_s": wall - tr,
            "transport_s": tr,
            "local_geometry_s": ACC.get("local_geometry", 0.0),
            "coefficients_s": ACC.get("coefficients", 0.0),
            "coefficients_n": CNT.get("coefficients", 0),
            "lu_solve_s": ACC.get("lu_solve", 0.0),
            "lu_solve_n": CNT.get("lu_solve", 0),
            "residual_s": ACC.get("residual", 0.0),
            "residual_n": CNT.get("residual", 0),
            "ring_masks_s": ACC.get("ring_masks", 0.0),
            "pileup_check_s": ACC.get("surface_pileup", 0.0),
        }
        ROWS.append(row)
        if PROBE_DT and ok and CTX["caller"] == "spinup":
            _probe(self, st)
        return ok

    def _probe(self, st):
        # at the end of every convergence window: the transport alone (no SMB) from the
        # accepted state with longer steps, on copies; the run itself is not touched
        t = st.time_yr
        w = self.p.window_years
        if abs(t / w - round(t / w)) > 1e-9:
            return
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components

        h = st.ice_kg / (M.RHO_ICE * self.A)
        has = (h > 0) & self.land
        g = self.g
        e = has[g.i] & has[g.j]
        cells = np.nonzero(has)[0]
        loc = -np.ones(self.n, dtype=np.int64)
        loc[cells] = np.arange(cells.size)
        adj = coo_matrix(
            (np.ones(int(e.sum())), (loc[g.i[e]], loc[g.j[e]])), shape=(cells.size, cells.size)
        )
        ncomp, lab = connected_components(adj, directed=False)
        sizes = np.bincount(lab)
        for dtp in PROBE_DT:
            t0 = time.perf_counter()
            _h2, info = orig_tr(self, h, dtp, self.p.max_flow_splits)
            PROBES.append(
                {
                    "t_yr": t,
                    "dt_probe_yr": dtp,
                    "valid": info["unconverged_substeps"] == 0,
                    "converged": bool(info.get("converged")),
                    "pileup": bool(info.get("pileup")),
                    "reason": info.get("reason"),
                    "iterations": info.get("iterations"),
                    "residual_max_m": info.get("residual_max_m"),
                    "wall_s": time.perf_counter() - t0,
                    "ice_cells": int(cells.size),
                    "ice_components": int(ncomp),
                    "largest_component_cells": int(sizes.max()) if sizes.size else 0,
                    "components_ge_10_cells": int((sizes >= 10).sum()),
                }
            )

    M.Cryosphere.advance = advance

    def spinup(self, st, progress=None):
        CTX["spinup"] += 1
        CTX["caller"] = "spinup"
        t0 = time.perf_counter()
        res = orig_spin(self, st, progress)
        SPINUPS.append(
            {
                "index": CTX["spinup"],
                "wall_s": time.perf_counter() - t0,
                "status": res.status,
                "years": res.state.time_yr,
                "phases": res.phases,
                "windows": len(res.history),
                "history": res.history,
                "ledger": {
                    k: (float(v) if isinstance(v, (int, float, np.number)) else v)
                    for k, v in res.ledger.items()
                },  # fmt: skip
                "cells": int(self.n),
                "land_cells": int(self.land.sum()),
                "params": {
                    k: getattr(self.p, k)
                    for k in (
                        "init_mode",
                        "min_years",
                        "max_years",
                        "window_years",
                        "step_years",
                        "first_step_years",
                        "polish_step_years",
                        "picard",
                        "dt_grow_after",
                        "tol_mass",
                        "tol_area",
                        "tol_shape",
                        "windows_needed",
                    )
                },  # fmt: skip
            }
        )
        CTX["caller"] = "other"
        return res

    M.Cryosphere.spinup = spinup

    def handoff(cr, st, revision, *a, **k):
        CTX["caller"] = "handoff"
        t0 = time.perf_counter()
        try:
            return orig_ho(cr, st, revision, *a, **k)
        finally:
            WORLD["handoff_wall_s"] = WORLD.get("handoff_wall_s", 0.0) + time.perf_counter() - t0
            CTX["caller"] = "other"

    HO.handoff = handoff
    CS.HO = HO  # stage imports the module inside run()

    def run(config, project, owner, progress=None):
        t0 = time.perf_counter()
        try:
            L = project.hydro.layers
            sea = float(getattr(project.hydro, "sea_level_m", 0.0) or 0.0)
            z = np.asarray(L["elevation_m"], dtype=np.float64) - sea
            land = ~np.asarray(L["ocean_mask"], dtype=bool)
            WORLD["land_cells"] = int(land.sum())
            WORLD["land_above_2000m_share"] = float((z[land] > 2000).mean())
            WORLD["land_above_1000m_share"] = float((z[land] > 1000).mean())
            lat = np.asarray(L["latitude_deg"], dtype=np.float64)
            WORLD["lat_range_deg"] = [float(lat.min()), float(lat.max())]
        except (KeyError, AttributeError) as exc:
            WORLD["world_stats_error"] = repr(exc)
        out = orig_run(config, project, owner, progress)
        WORLD.setdefault("stage_run_wall_s", []).append(time.perf_counter() - t0)
        WORLD.setdefault("owners", []).append(owner)
        return out

    CS.run = run


def main(argv):
    out = Path(argv[0])
    rest = argv[argv.index("--") + 1 :]
    prof = "--profile" in rest
    if prof:
        rest.remove("--profile")
    out.mkdir(parents=True, exist_ok=True)
    install()
    from hexworld.cli import main as cli_main

    t0 = time.perf_counter()
    if prof:
        pr = cProfile.Profile()
        pr.enable()
    try:
        rc = cli_main(rest)
    finally:
        if prof:
            pr.disable()
            pr.dump_stats(out / "profile.prof")
        wall = time.perf_counter() - t0
        if ROWS:
            with open(out / "steps.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(ROWS[0]))
                w.writeheader()
                w.writerows(ROWS)
        if PROBES:
            with open(out / "probes.csv", "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(PROBES[0]))
                w.writeheader()
                w.writerows(PROBES)
        (out / "spinups.json").write_text(
            json.dumps(
                {"process_wall_s": wall, "world": WORLD, "spinups": SPINUPS}, indent=1, default=str
            )  # fmt: skip
        )
    return rc


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]) or 0)
