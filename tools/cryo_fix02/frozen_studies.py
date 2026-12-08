"""CRYO-FIX-02 package: studies on frozen worlds (same geometry, forcing and published state).

Usage: python tools/cryo_fix02/frozen_studies.py SECTION OUT_DIR WORLD=FRZ [WORLD=FRZ ...]

A frozen world (``.frz``) is the kernel input of a generated world: geometry, forcing,
neighbours, parameters and the published state (``tools/cryo_cal/bench.Snapshot``). Every
section runs the production kernel; all criteria are fixed in this file before the runs.

Sections (each bounded in model years, see ``YEARS``):

* ``refine``   dt / tolerance refinement over 2000 yr (R11-R13): default, tol/2, cap 8 yr,
               reference cap 2 yr with tol/4; mass, area, Jaccard, H L1, calving vs the
               reference; the window convergence test of the kernel on the last 500 yr.
* ``handoff``  flux handoff windows 1/10/30 yr (1 yr step cap) vs a refined 30 yr window (0.5 yr
               cap, tol/4): global terms <= 5 %, basins (bodies with >= 1 % of a term)
               <= 10 % (N02).
* ``boundary`` no-flow (production) vs open window edge (edge land cells become sinks; the
               ice they receive is boundary flux): 30 yr handoff and a 500 yr transient (N08).
* ``retreat``  +2 K and +8 K warming of the forcing for 500 yr: mass trajectory, per-step
               closure (no unbooked removal) (R15).
* ``starts``   cold_start / paleoclimate_spinup vs analytic_steady_seed spin-ups to 4000 yr
               at the time-accurate step (R14).
* ``restart``  200 yr continuous vs 100 + 100 yr through a pickled state (R34).
* ``replay``   spin-up from the frozen inputs with the production parameters = published (R01).
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cryo_cal"))
from bench import compare, metrics  # noqa: E402

from hexworld.cryo import geometry as G  # noqa: E402
from hexworld.cryo import handoff as HO  # noqa: E402
from hexworld.cryo import model as M  # noqa: E402
from hexworld.cryo import views as V  # noqa: E402

YEARS = {"refine": 2000.0, "boundary": 500.0, "retreat": 500.0, "starts": 4000.0}
REFINE = (("default", 250.0, 1.0), ("tol2", 250.0, 0.5), ("cap8", 8.0, 1.0),
          ("cap2_tol4", 2.0, 0.25))  # fmt: skip
ROLE = {
    "default": "spin-up accelerator (adaptive steps up to the quality step): not time-accurate",
    "tol2": "spin-up accelerator with tol/2: not time-accurate",
    "cap8": "PRODUCTION time-accurate mode (TRANSIENT_STEP_YEARS; refined final spin-up phase)",
    "cap2_tol4": "reference (2 yr, tol/4)",
}
HANDOFF_GLOBAL_TOL = 0.05
HANDOFF_BASIN_TOL = 0.10
BASIN_MIN_SHARE = 0.01


def load(path):
    d = pickle.load(open(path, "rb"))
    d["params_production"] = d["params"]
    d["params"] = replace(d["params"], picard=30, max_flow_splits=12)
    return d


def kernel(d, forcing=None, **kw):
    """The production kernel of the world; transient sections run time-accurate steps
    (``M.TRANSIENT_STEP_YEARS``) unless a section sets ``step_years`` itself."""
    kw.setdefault("step_years", M.TRANSIENT_STEP_YEARS)
    return M.Cryosphere(d["geom"], forcing or d["forcing"], replace(d["params"], **kw),
                        nbr=d["nbr"])  # fmt: skip


def start(d):
    st = d["published"].copy()
    st.time_yr = 0.0
    st.dt_level = 0
    st.dt_streak = 0
    return st


def write(out, name, rows):
    if not rows:
        return
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(Path(out) / name, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def run_record(cr, st, years, marks=()):
    """Run ``st`` for ``years``; returns (state, ledger, status, runtime, snapshots)."""
    led = M.new_ledger(st)
    snaps = {}
    t = time.perf_counter()

    def on_accept(_d, _dt):
        for m in marks:
            if m not in snaps and st.time_yr >= m - 1e-9:
                snaps[m] = (st.ice_kg.copy(), float(st.mass_kg()))

    status = "TRANSIENT_VALID"
    try:
        cr.run(st, years, led, on_accept=on_accept)
    except M.NumericalFailure as exc:
        status = f"NUMERICAL_FAILURE: {exc}"
    M.close_ledger(led, st)
    return st, led, status, time.perf_counter() - t, snaps


# -- refine ----------------------------------------------------------------------------------
def sec_refine(world, d, out):
    rows, steps, res = [], [], {}
    for lab, cap, ts in REFINE:
        cr = kernel(d, step_years=cap, solver_atol_m=0.05 * ts, solver_rtol=0.01 * ts)
        st, led, status, rt, snaps = run_record(cr, start(d), YEARS["refine"], marks=(1500.0,))
        rec = M.solver_record(led)
        res[lab] = (cr, st, led)
        r = dict(world=world, run=lab, step_cap_yr=cap, tol_scale=ts, status=status,
                 runtime_s=round(rt, 1), ledger_relative_residual=led["relative_residual"],
                 calving_sea_kg=led["calving_sea_kg"], **metrics(cr, st),
                 **{k: rec.get(k) for k in M.SOLVER_KEYS}, dt_min_yr=rec.get("dt_min_yr"),
                 dt_max_yr=rec.get("dt_max_yr"), residual_max_m=rec.get("residual_max_m"),
                 transport_valid=rec["transport_valid"])  # fmt: skip
        r["role"] = ROLE[lab]
        if 1500.0 in snaps and lab == "cap8":
            # the window convergence test of the kernel on the last 500 yr (R13)
            ice0, m0 = snaps[1500.0]
            thr = float(cr.hex_snowfall_kg_yr().sum()) * 500.0
            scale = max(float(st.mass_kg()), thr, 1.0)
            r["last500_dm_rel"] = abs(float(st.mass_kg()) - m0) / scale
            r["last500_shape_rel"] = float(np.abs(st.ice_kg - ice0).sum()) / scale
            r["last500_passes_tol_mass"] = r["last500_dm_rel"] <= cr.p.tol_mass
            r["last500_passes_tol_shape"] = r["last500_shape_rel"] <= cr.p.tol_shape
        r["published_status"] = (d.get("summary") or {}).get("status")
        rows.append(r)
        steps.append(dict(world=world, run=lab, **{k: led.get(k, 0) for k in M.SOLVER_KEYS},
                          iterations_per_accepted=led.get("transport_iterations", 0)
                          / max(led.get("steps_accepted", 1), 1)))  # fmt: skip
        print(world, lab, status, round(rt, 1), flush=True)
    cr_r, st_r, led_r = res["cap2_tol4"]
    for r in rows:
        cr, st, led = res[r["run"]]
        c = compare(cr_r, st, st_r)
        r.update({f"vs_ref_{k}": v for k, v in c.items()})
        r["vs_ref_calving_rel"] = (led["calving_sea_kg"] - led_r["calving_sea_kg"]) / max(
            led_r["calving_sea_kg"], 1.0)  # fmt: skip
        # pre-set criteria of the transient refinement (CRYO-FIX-02 N01 / CAL17)
        r["criteria_pass"] = bool(
            abs(c["rel_mass_diff"]) <= 0.01 and c["jaccard"] >= 0.98
            and abs(r["vs_ref_calving_rel"]) <= 0.05 and r["accepted_unconverged"] == 0
        )  # fmt: skip
    np.savez_compressed(Path(out) / f"refine_{world}.npz",
                        **{lab: v[1].ice_kg for lab, v in res.items()})  # fmt: skip
    return {"dt_refinement.csv": rows, "nonlinear_steps.csv": steps}


# -- handoff ---------------------------------------------------------------------------------
def basins_of(cr, st):
    v = V.derive(cr, st)
    bid = np.asarray(v["ice_id"], dtype=np.int64)
    # a receiver cell (sea / lake) belongs to the body of its heaviest neighbour
    g = cr.g
    own = bid.copy()
    best = np.zeros(cr.n)
    for a, b in ((g.i, g.j), (g.j, g.i)):
        m = (bid[a] >= 0) & (bid[b] < 0)
        for i, j in zip(a[m], b[m], strict=True):
            if st.ice_kg[i] > best[j]:
                best[j] = st.ice_kg[i]
                own[j] = bid[i]
    return own


def sec_handoff(world, d, out):
    cr = kernel(d)
    st = d["published"].copy()
    rev = (d.get("summary") or {}).get("revision")
    outd, cells = HO.handoff(cr, st, rev)
    acc_r, rec_r = HO.window(cr, st, 30.0, step_cap=HO.WINDOW_STEP_CAP_YR / 2, tol_scale=0.25)
    own = basins_of(cr, st)
    rows, brows = [], []
    w30 = outd["windows"][-1]
    for w in outd["windows"]:
        for k, t in w["terms"].items():
            rows.append(dict(world=world, mode=w["mode"], years=w["years"], term=k,
                             kg=t["kg"], kg_yr=t["kg_yr"], water_m3_s=t["water_m3_s"],
                             receiver=t["receiver"], status=t["status"],
                             window_status=w["status"], transaction_id=w["transaction_id"],
                             closure_residual_kg=w["closure_residual_kg"]))  # fmt: skip
    nb = int(own.max()) + 1 if (own >= 0).any() else 0
    worst_g, worst_b = 0.0, 0.0
    for k in HO.TERMS:
        a = cells["kg"][k]
        b = acc_r[k]
        ga, gb = float(a.sum()), float(b.sum())
        rel = abs(ga - gb) / max(abs(gb), 1.0)
        if abs(gb) > 0 and HO.TERMS[k][1] == "applied":
            worst_g = max(worst_g, rel)
        rows.append(dict(world=world, mode="refined_30yr_cap05_tol4", years=30.0, term=k,
                         kg=gb, kg_yr=gb / 30.0, rel_diff_default_vs_refined=rel,
                         window_status=rec_r["status"]))  # fmt: skip
        if nb and abs(gb) > 0:
            ba = np.bincount(np.maximum(own, 0), a * (own >= 0), nb)
            bb = np.bincount(np.maximum(own, 0), b * (own >= 0), nb)
            for i in np.nonzero(np.abs(bb) >= BASIN_MIN_SHARE * abs(gb))[0]:
                r = abs(ba[i] - bb[i]) / max(abs(bb[i]), 1.0)
                if HO.TERMS[k][1] == "applied":
                    worst_b = max(worst_b, r)
                brows.append(dict(world=world, term=k, basin=int(i), kg_default=float(ba[i]),
                                  kg_refined=float(bb[i]), rel_diff=r))  # fmt: skip
    summ = dict(world=world, windows=len(outd["windows"]), worst_global_rel=worst_g,
                worst_basin_rel=worst_b, global_pass=worst_g <= HANDOFF_GLOBAL_TOL,
                basin_pass=worst_b <= HANDOFF_BASIN_TOL,
                closure_30yr_kg=w30["closure_residual_kg"],
                accumulation_30yr_kg_yr=w30["terms"]["accumulation"]["kg_yr"],
                calving_sea_30yr_kg_yr=w30["terms"]["calving_sea"]["kg_yr"])  # fmt: skip
    np.savez_compressed(Path(out) / f"flux_handoff_{world}.npz",
                        **{f"default30_{k}": v for k, v in cells["kg"].items()},
                        **{f"refined30_{k}": v for k, v in acc_r.items()}, basin=own)  # fmt: skip
    json.dump(outd, open(Path(out) / f"flux_handoff_{world}.json", "w"), indent=1, default=float)
    return {"flux_handoff.csv": rows, "flux_handoff_basins.csv": brows,
            "dt_refinement_handoff.csv": [summ]}  # fmt: skip


# -- boundary --------------------------------------------------------------------------------
def sec_boundary(world, d, out):
    g = d["geom"]
    dist = G.edge_distance(g)
    f0 = d["forcing"]
    edge = (dist == 0) & np.asarray(f0.land, bool)
    rows = []
    st0 = d["published"].copy()
    removed = float(st0.ice_kg[edge].sum() + st0.firn_kg[:, edge].sum())
    for mode in ("no_flow", "open", "prescribed"):
        if mode == "prescribed":
            rows.append(dict(world=world, mode=mode, status="NOT_AVAILABLE",
                             note="no halo / outer ice data for a cropped window"))  # fmt: skip
            continue
        if mode == "open":
            fo = replace(f0, land=np.asarray(f0.land, bool) & ~edge,
                         ocean=np.asarray(f0.ocean, bool) | edge)  # fmt: skip
            cr = kernel(d, forcing=fo)
            st = st0.copy()
            st.ice_kg = np.where(edge, 0.0, st.ice_kg)
            st.firn_kg = np.where(edge[None, :], 0.0, st.firn_kg)
        else:
            cr = kernel(d)
            st = st0.copy()
        outd, cells = HO.handoff(cr, st, "boundary-" + mode, windows=(30.0,))
        w = outd["windows"][0]
        bflux = float(cells["kg"]["calving_sea"][edge].sum()) / 30.0 if mode == "open" else 0.0
        s2, led, status, rt, _ = run_record(cr, st, YEARS["boundary"])
        mt = metrics(cr, s2)
        rows.append(dict(world=world, mode=mode, status=status, runtime_s=round(rt, 1),
                         edge_land_cells=int(edge.sum()), initial_edge_mass_removed_kg=removed
                         if mode == "open" else 0.0, boundary_flux_kg_yr=bflux,
                         accumulation_kg_yr=w["terms"]["accumulation"]["kg_yr"],
                         calving_sea_kg_yr=w["terms"]["calving_sea"]["kg_yr"],
                         mass_after_500yr_kg=float(s2.mass_kg()),
                         area_after_500yr_km2=mt.get("area_km2"),
                         ledger_relative_residual=led["relative_residual"]))  # fmt: skip
    nf = next(r for r in rows if r["mode"] == "no_flow")
    op = next(r for r in rows if r["mode"] == "open")
    for r in rows:
        if r["mode"] == "open":
            r["mass_rel_vs_no_flow"] = (op["mass_after_500yr_kg"] - nf["mass_after_500yr_kg"]) / (
                max(nf["mass_after_500yr_kg"], 1.0))  # fmt: skip
            r["area_rel_vs_no_flow"] = (op["area_after_500yr_km2"] - nf["area_after_500yr_km2"]
                                        ) / max(nf["area_after_500yr_km2"], 1e-9)  # fmt: skip
    return {"boundary_sensitivity.csv": rows}


# -- retreat ---------------------------------------------------------------------------------
def sec_retreat(world, d, out):
    rows, traj = [], []
    for dT in (2.0, 8.0):
        f = replace(d["forcing"], t_m=np.asarray(d["forcing"].t_m) + dT)
        cr = kernel(d, forcing=f)
        st = start(d)
        led = M.new_ledger(st)
        m0 = float(st.mass_kg())
        worst = {"closure": 0.0, "step_loss": 0.0}
        prev = [m0, dict(led)]

        def on_accept(dd, dt, st=st, prev=prev, worst=worst, dT=dT, m0=m0):
            m = float(st.mass_kg())
            ck = dd.get("cell_kg", {})
            gain = float(ck.get("snowfall", np.zeros(1)).sum())
            loss = sum(float(ck.get(k, np.zeros(1)).sum()) for k in (
                "snow_melt", "snow_sublimation", "firn_melt", "firn_sublimation", "ice_melt",
                "ice_sublimation", "calving_sea", "calving_lake", "dust_removed"))  # fmt: skip
            booked = gain - loss + float(dd.get("clamp_correction_kg", 0.0))
            err = abs((m - prev[0]) - booked) / max(m0, 1.0)
            worst["closure"] = max(worst["closure"], err)
            worst["step_loss"] = max(worst["step_loss"], (prev[0] - m) / max(m0, 1.0))
            traj.append(dict(world=world, dT_K=dT, year=st.time_yr, mass_kg=m, dt_yr=dt,
                             step_closure_rel=err))  # fmt: skip
            prev[0] = m

        t = time.perf_counter()
        status = "TRANSIENT_VALID"
        try:
            cr.run(st, YEARS["retreat"], led, on_accept=on_accept)
        except M.NumericalFailure as exc:
            status = f"NUMERICAL_FAILURE: {exc}"
        M.close_ledger(led, st)
        rows.append(dict(world=world, dT_K=dT, status=status,
                         runtime_s=round(time.perf_counter() - t, 1), mass0_kg=m0,
                         mass_end_kg=float(st.mass_kg()),
                         mass_change_rel=(float(st.mass_kg()) - m0) / max(m0, 1.0),
                         worst_step_closure_rel=worst["closure"],
                         worst_single_step_loss_rel=worst["step_loss"],
                         ledger_relative_residual=led["relative_residual"],
                         transport_valid=M.solver_record(led)["transport_valid"]))  # fmt: skip
    return {"retreat.csv": rows, "retreat_trajectory.csv": traj}


# -- starts ----------------------------------------------------------------------------------
def sec_starts(world, d, out):
    rows, res = [], {}
    for mode in ("cold_start", "analytic_steady_seed", "paleoclimate_spinup"):
        cr = kernel(d, max_years=YEARS["starts"], min_years=1000.0)
        t = time.perf_counter()
        r = cr.spinup(cr.initial_state(mode))
        res[mode] = (cr, r.state)
        mt = metrics(cr, r.state)
        rows.append(dict(world=world, start=mode, status=r.status, years=r.state.time_yr,
                         runtime_s=round(time.perf_counter() - t, 1), **mt,
                         transport_valid=M.solver_record(r.ledger)["transport_valid"]))  # fmt: skip
    # every start against the analytic seed (the production start): same forcing and the
    # same step, so a difference is a hysteresis / not-yet-converged state, not a dt error
    cr, b = res["analytic_steady_seed"]
    for r in rows:
        c = compare(cr, res[r["start"]][1], b)
        r.update({f"vs_seed_{k}": v for k, v in c.items()})
    return {"starts.csv": rows}


# -- restart ---------------------------------------------------------------------------------
def sec_restart(world, d, out):
    """A checkpoint on a step boundary (64 yr: steps end on multiples of their length) must
    continue bit for bit; one inside a step (100 yr) cuts that step, so it is compared with
    the dt error instead."""
    cr = kernel(d)
    a = start(d)
    cr.run(a, 200.0, M.new_ledger(a))
    rows = []
    for split in (64.0, 100.0):
        b = start(d)
        cr.run(b, split, M.new_ledger(b))
        b = pickle.loads(pickle.dumps(b))  # the checkpoint (dt controller included)
        cr.run(b, 200.0 - split, M.new_ledger(b))
        diff = float(np.abs(a.ice_kg - b.ice_kg).sum()) / max(float(a.ice_kg.sum()), 1.0)
        rows.append(dict(
            world=world, years=200.0, split_yr=split, on_step_boundary=split == 64.0,
            identical_ice=bool(np.array_equal(a.ice_kg, b.ice_kg)),
            identical_firn=bool(np.array_equal(a.firn_kg, b.firn_kg)),
            ice_L1_rel_diff=diff, dt_level=(a.dt_level, b.dt_level),
            time=(a.time_yr, b.time_yr)))  # fmt: skip
    return {"restart.csv": rows}


# -- replay ----------------------------------------------------------------------------------
def sec_replay(world, d, out):
    """R01: the spin-up from the frozen inputs with the production parameters reproduces the
    published state (revision, status, years, ice bitwise, firn within float32)."""
    cr = M.Cryosphere(d["geom"], d["forcing"], d["params_production"], nbr=d["nbr"])
    t = time.perf_counter()
    st0 = cr.initial_state()
    res = cr.spinup(st0)
    pub, summ = d["published"], d.get("summary") or {}
    firn_rel = float(np.abs(res.state.firn_kg.astype(np.float32) - pub.firn_kg).max()
                     / max(float(pub.firn_kg.max()), 1.0))  # fmt: skip
    row = dict(world=world, input_hash=d.get("input_hash"), revision=cr.revision,
               published_revision=summ.get("revision"),
               revision_match=cr.revision == summ.get("revision"), status=res.status,
               published_status=summ.get("status"), years=res.state.time_yr,
               published_years=summ.get("years"),
               ice_bitwise=bool(np.array_equal(res.state.ice_kg, pub.ice_kg)),
               ice_max_rel=float(np.abs(res.state.ice_kg - pub.ice_kg).max()
                                 / max(float(pub.ice_kg.max()), 1.0)),
               firn_max_rel_float32=firn_rel, phases=json.dumps(res.phases),
               ledger_relative_residual=res.ledger["relative_residual"],
               runtime_s=round(time.perf_counter() - t, 1))  # fmt: skip
    row["replay_pass"] = bool(
        row["revision_match"] and row["ice_bitwise"] and firn_rel <= 1e-6
        and row["status"] == row["published_status"]
    )  # fmt: skip
    print(world, "replay", row["replay_pass"], row["runtime_s"], flush=True)
    return {"replay.csv": [row]}


SECTIONS = {"refine": sec_refine, "handoff": sec_handoff, "boundary": sec_boundary,
            "retreat": sec_retreat, "starts": sec_starts, "restart": sec_restart,
            "replay": sec_replay}  # fmt: skip


def main(section, out, pairs):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    acc: dict = {}
    for pair in pairs:
        world, path = pair.split("=", 1)
        d = load(path)
        for name, rows in SECTIONS[section](world, d, out).items():
            acc.setdefault(name, []).extend(rows)
    for name, rows in acc.items():
        write(out, f"{section}__{name}", rows)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
