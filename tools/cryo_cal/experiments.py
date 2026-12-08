"""CRYO-CAL-02 T1: diagnostic experiments on the frozen polN1 snapshot (production kernel).

Usage: python tools/cryo_cal/experiments.py WORLD.pkl OUT_DIR SECTION [SECTION ...]
Sections: dt, starts, equil, transient, deglac, coast, misc. Every run appends one row to
OUT_DIR/experiments_<section>.csv (run_id, varied parameter, value, dt, duration, status,
runtime, peak RSS, metrics, comparison with its baseline) and trajectories to
OUT_DIR/traj_<section>.csv. No production default is changed: variants are new kernel
objects (forcing / parameter copies) or a module constant patched for one run.
"""

from __future__ import annotations

import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

from hexworld.cryo import model as M  # noqa: E402
from hexworld.cryo import smb as S  # noqa: E402
from hexworld.cryo.smb import RHO_ICE  # noqa: E402

OUT: Path
SN: B.Snapshot
COMMIT = ""
WORLD = ""


def rss_mb():
    return round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)


def write(section, rows, name="experiments"):
    if not rows:
        return
    p = OUT / f"{name}_{section}.csv"
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def base_row(run_id, varied, value, dt, duration, forcing_mode, status, runtime, baseline):
    return dict(
        run_id=run_id,
        seed=WORLD,
        input_hash=SN.input_hash(),
        commit=COMMIT,
        varied_parameter=varied,
        value=value,
        dt=dt,
        duration=duration,
        forcing_mode=forcing_mode,
        boundary="closed window; sea = absorbing calving",
        status=status,
        runtime_s=round(runtime, 1),
        peak_RSS_mb=rss_mb(),
        baseline_run_id=baseline,
    )


def spin(cr, st0=None, probe=False):
    st0 = st0 if st0 is not None else cr.initial_state()
    pr = B.PicardProbe()
    t = time.perf_counter()
    if probe:
        with pr.active():
            res = cr.spinup(st0)
    else:
        res = cr.spinup(st0)
    return res, time.perf_counter() - t, pr.summary()


def row_metrics(cr, st, prefix=""):
    m = B.metrics(cr, st)
    return {prefix + k: v for k, v in m.items()}


# -- dt refinement: full spin-ups and a 2000-yr continuation ------------------------------
def sec_dt():
    rows, traj = [], []
    pub = SN.published
    ref = None
    for step in (250.0, 125.0, 62.5):
        cr = SN.kernel(step_years=step)
        res, rt, pic = spin(cr, probe=True)
        r = base_row(
            f"dt_spin_{step:g}",
            "step_years",
            step,
            step,
            res.state.time_yr,
            "fixed forcing",
            res.status,
            rt,
            "dt_spin_250",
        )
        r.update(row_metrics(cr, res.state))
        r.update({"picard_" + k: v for k, v in pic.items()})
        r["flow_substeps"] = res.ledger.get("flow_substeps")
        r["flow_unconverged_substeps"] = res.ledger.get("flow_unconverged_substeps")
        r["limited_donors"] = res.ledger.get("limited_donors")
        r["relative_residual"] = res.ledger["relative_residual"]
        if ref is None:
            ref = (cr, res.state)
        else:
            r.update({"vs_dt250_" + k: v for k, v in B.compare(cr, ref[1], res.state).items()})
        rows.append(r)
        print(r["run_id"], r["status"], r["year"], r["area_km2"], r.get("vs_dt250_jaccard"))
    # same physical time from the published state, transport step refined
    base = None
    for step in (250.0, 125.0, 62.5, 31.25):
        cr = SN.kernel(step_years=step)
        t = time.perf_counter()
        st, led, tr = B.run_span(cr, pub, 2000.0, record_every=500.0)
        rt = time.perf_counter() - t
        r = base_row(
            f"dt_cont_{step:g}",
            "step_years",
            step,
            step,
            2000.0,
            "fixed forcing, from published state",
            "TRANSIENT_VALID",
            rt,
            "dt_cont_250",
        )
        r.update(row_metrics(cr, st))
        r["calving_sea_kg_yr"] = led["calving_sea_kg"] / 2000.0
        r["relative_residual"] = led["relative_residual"]
        if base is None:
            base = st
        else:
            r.update({"vs_dt250_" + k: v for k, v in B.compare(cr, base, st).items()})
        rows.append(r)
        for x in tr:
            traj.append(dict(run_id=r["run_id"], **x))
        print(r["run_id"], r["area_km2"], r.get("vs_dt250_H_L1_norm"))
    write("dt", rows)
    write("dt", traj, "traj")


# -- initial conditions --------------------------------------------------------------------
def sec_starts():
    rows = []
    ref = None
    for mode in ("analytic_steady_seed", "cold_start", "paleo_seed_v50", "paleoclimate_spinup"):
        cr = SN.kernel(init_mode=mode)
        st0 = cr.initial_state(mode)
        res, rt, _ = spin(cr, st0)
        r = base_row(
            f"start_{mode}",
            "init_mode",
            mode,
            cr.p.step_years,
            res.state.time_yr,
            "fixed forcing",
            res.status,
            rt,
            "start_analytic_steady_seed",
        )
        r["seed_kg"] = st0.seed_kg
        r.update(row_metrics(cr, res.state))
        r["relative_residual"] = res.ledger["relative_residual"]
        if ref is None:
            ref = res.state
        else:
            r.update({"vs_seed_" + k: v for k, v in B.compare(cr, ref, res.state).items()})
        rows.append(r)
        print(r["run_id"], r["status"], r["year"], r["area_km2"], r.get("vs_seed_jaccard"))
    write("starts", rows)


# -- equilibria under single perturbations (full spin-up from the production seed) ----------
def sec_equil():
    rows = []
    ref = None
    cases = [("baseline", None, None)]
    cases += [("dT", dT, None) for dT in (-2.0, 2.0)]
    cases += [("P_scale", ps, None) for ps in (0.5, 2.0)]
    cases += [("elevation_feedback", "off", None)]
    for varied, value, _ in cases:
        f = SN.forcing
        patch = None
        if varied == "dT":
            f = SN.forcing_variant(dT=value)
        elif varied == "P_scale":
            f = SN.forcing_variant(p_scale=value)
        elif varied == "elevation_feedback":
            patch = (M, "SURFACE_RISE_SHARE", 0.0)
        cr = SN.kernel(forcing=f)
        if patch:
            with B.patched(*patch):
                res, rt, _ = spin(cr)
        else:
            res, rt, _ = spin(cr)
        r = base_row(
            f"equil_{varied}_{value}",
            varied,
            value,
            cr.p.step_years,
            res.state.time_yr,
            "fixed forcing (perturbed)",
            res.status,
            rt,
            "equil_baseline_None",
        )
        r.update(row_metrics(cr, res.state))
        r["relative_residual"] = res.ledger["relative_residual"]
        r["calving_sea_share_of_snowfall"] = res.ledger["calving_sea_kg"] / max(
            res.ledger["snowfall_kg"], 1.0
        )
        if ref is None:
            ref = res.state
        else:
            r.update({"vs_base_" + k: v for k, v in B.compare(SN.cr, ref, res.state).items()})
        rows.append(r)
        print(r["run_id"], r["status"], r["year"], r["area_km2"], r["ice_kg"])
    write("equil", rows)


# -- transient response curves (100 / 500 / 2000 yr from the published state) -------------
def transient_cases():
    c = [("dT", v) for v in (-2.0, -1.0, 1.0, 2.0)]
    c += [("P_scale", v) for v in (0.5, 1.5, 2.0)]
    c += [("lapse_scale", v) for v in (0.8, 1.2)]
    c += [("precip_cc_scale", v) for v in (0.0, 0.8, 1.2)]
    c += [("k_snow_scale", v) for v in (0.8, 1.2)]
    c += [("k_ice_scale", v) for v in (0.8, 1.2)]
    c += [("k_joint_scale", v) for v in (0.8, 1.2)]
    c += [("sub_scale", v) for v in (0.5, 1.5)]
    c += [("glen_A_scale", v) for v in (0.5, 2.0)]
    c += [("va_c_scale", v) for v in (0.8, 1.2)]
    c += [("bury_min_scale", v) for v in (0.8, 1.2)]
    c += [("elevation_feedback", 0.0)]
    return c


def kernel_for(varied, v):
    sp = SN.params.smb
    patches = []
    f = None
    kw = {}
    if varied == "dT":
        f = SN.forcing_variant(dT=v)
    elif varied == "P_scale":
        f = SN.forcing_variant(p_scale=v)
    elif varied == "sub_scale":
        f = SN.forcing_variant(sub_scale=v)
    elif varied == "lapse_scale":
        from dataclasses import replace

        kw["smb"] = replace(sp, lapse_k_per_m=sp.lapse_k_per_m * v)
    elif varied == "precip_cc_scale":
        patches.append((S, "PRECIP_CC", S.PRECIP_CC * v))
    elif varied in ("k_snow_scale", "k_ice_scale", "k_joint_scale"):
        from dataclasses import replace

        ch = {}
        if varied in ("k_snow_scale", "k_joint_scale"):
            ch.update(k_snow_mm=sp.k_snow_mm * v, k_firn_mm=sp.k_firn_mm * v)
        if varied in ("k_ice_scale", "k_joint_scale"):
            ch["k_ice_mm"] = sp.k_ice_mm * v
        kw["smb"] = replace(sp, **ch)
    elif varied == "va_c_scale":
        kw["va_c_km"] = SN.params.va_c_km * v
    elif varied == "bury_min_scale":
        kw["bury_min_m"] = SN.params.bury_min_m * v
    elif varied == "elevation_feedback":
        patches.append((M, "SURFACE_RISE_SHARE", 0.0))
    return f, kw, patches


def sec_transient():
    rows, traj = [], []
    pub = SN.published
    t = time.perf_counter()
    st_b, led_b, tr_b = B.run_span(SN.cr, pub, 2000.0, record_every=100.0)
    rows.append(
        dict(
            base_row(
                "tr_baseline",
                "none",
                "",
                SN.params.step_years,
                2000.0,
                "fixed forcing from published",
                "TRANSIENT_VALID",
                time.perf_counter() - t,
                "",
            ),
            **row_metrics(SN.cr, st_b),
        )
    )
    for x in tr_b:
        traj.append(dict(run_id="tr_baseline", **x))
    base = {round(x["year"] - pub.time_yr): x for x in tr_b}
    for varied, v in transient_cases():
        f, kw, patches = kernel_for(varied, v)
        stack = []
        try:
            for p in patches:
                cm = B.patched(*p)
                cm.__enter__()
                stack.append(cm)
            gl = B.glen_a(1.0e-16 * v) if varied == "glen_A_scale" else None
            if gl:
                gl.__enter__()
            cr = SN.kernel(forcing=f, **kw)
            t = time.perf_counter()
            st, led, tr = B.run_span(cr, pub, 2000.0, record_every=100.0)
            rt = time.perf_counter() - t
            if gl:
                gl.__exit__(None, None, None)
        finally:
            for cm in reversed(stack):
                cm.__exit__(None, None, None)
        r = base_row(
            f"tr_{varied}_{v:g}",
            varied,
            v,
            cr.p.step_years,
            2000.0,
            "perturbed from published",
            "TRANSIENT_VALID",
            rt,
            "tr_baseline",
        )
        for yr in (100, 500, 2000):
            x = next(z for z in tr if round(z["year"] - pub.time_yr) == yr)
            b = base[yr]
            r[f"dIce_rel_{yr}"] = (x["ice_kg"] - b["ice_kg"]) / b["ice_kg"]
            r[f"dArea_rel_{yr}"] = (x["area_km2"] - b["area_km2"]) / b["area_km2"]
        r.update(row_metrics(cr, st))
        r["calving_sea_kg_yr"] = led["calving_sea_kg"] / 2000.0
        r["ice_melt_kg_yr"] = led["ice_melt_kg"] / 2000.0
        rows.append(r)
        for x in tr:
            traj.append(dict(run_id=r["run_id"], **x))
        print(r["run_id"], round(r["dIce_rel_2000"], 4), round(r["dArea_rel_2000"], 4))
    # monotonic fixed-column control on every land cell: warmer -> no less melt potential,
    # more snow (no losses) -> no less accumulation
    on = SN.cr.on
    b0 = SN.cr.bare
    mono = {}
    for dT in (1.0, 2.0):
        crw = SN.kernel(forcing=SN.forcing_variant(dT=dT))
        mono[f"e_left_decrease_cells_dT{dT:g}"] = int(
            (crw.bare["e_left"] < b0["e_left"] - 1e-9).any(axis=0).sum()
        )
        mono[f"melt_decrease_cells_dT{dT:g}"] = int(
            ((crw.bare["snow_melt"] + crw.bare["e_left"]) < (b0["snow_melt"] + b0["e_left"]) - 1e-9)
            .any(axis=0)
            .sum()
        )
    crp = SN.kernel(forcing=SN.forcing_variant(p_scale=1.5))
    mono["snowfall_decrease_cells_P1.5"] = int(
        (crp.bare["snowfall"] < b0["snowfall"] - 1e-9).any(axis=0).sum()
    )
    mono["land_cells"] = int(on.size)
    json.dump(mono, open(OUT / "monotonic_columns.json", "w"), indent=1)
    print(mono)
    write("transient", rows)
    write("transient", traj, "traj")


# -- deglaciation steps --------------------------------------------------------------------
def sec_deglac():
    rows, traj = [], []
    pub = SN.published
    for dT in (2.0, 4.0, 8.0):
        cr_w = SN.kernel(forcing=SN.forcing_variant(dT=dT))
        t = time.perf_counter()
        st = pub.copy()
        led = M.new_ledger(st)
        tr = []
        max_cell_loss = 0.0
        for _ in range(30):  # 3000 yr warm, recorded every 100 yr
            before = st.ice_kg.copy()
            cr_w.run(st, 100.0, led)
            lost = np.where(before > 0, (before - st.ice_kg) / np.maximum(before, 1.0), 0.0)
            big = before > 1e-3 * before.max()
            max_cell_loss = max(max_cell_loss, float(lost[big].max()) if big.any() else 0.0)
            tr.append(dict(phase="warm", **B.metrics(cr_w, st)))
        for _ in range(30):  # 3000 yr back at the baseline
            SN.cr.run(st, 100.0, led)
            tr.append(dict(phase="return", **B.metrics(SN.cr, st)))
        M.close_ledger(led, st)
        rt = time.perf_counter() - t
        warm = [x for x in tr if x["phase"] == "warm"]
        r = base_row(
            f"deglac_dT{dT:g}",
            "dT_step",
            dT,
            SN.params.step_years,
            6000.0,
            "step warming 3 kyr then baseline 3 kyr",
            "TRANSIENT_VALID",
            rt,
            "published",
        )
        m0 = float(pub.ice_kg.sum())
        r.update(
            ice_start_kg=m0,
            ice_after_100yr_rel=warm[0]["ice_kg"] / m0,
            ice_after_1000yr_rel=warm[9]["ice_kg"] / m0,
            ice_after_3000yr_rel=warm[-1]["ice_kg"] / m0,
            area_after_3000yr_rel=warm[-1]["area_km2"] / B.metrics(SN.cr, pub)["area_km2"],
            ice_after_return_rel=tr[-1]["ice_kg"] / m0,
            max_cell_loss_per_100yr=max_cell_loss,
            relative_residual=led["relative_residual"],
        )
        rows.append(r)
        for x in tr:
            traj.append(dict(run_id=r["run_id"], **x))
        print(
            r["run_id"],
            r["ice_after_1000yr_rel"],
            r["ice_after_3000yr_rel"],
            r["max_cell_loss_per_100yr"],
        )
    write("deglac", rows)
    write("deglac", traj, "traj")


# -- coast: absorbing calving vs a closed coast; flotation diagnostic ----------------------
def sec_coast():
    rows = []
    pub = SN.published
    cr = SN.cr
    p = SN.project
    flat = lambda a: np.asarray(a).ravel()  # noqa: E731
    z_full = flat(p.hydro.layers["elevation_m"]).astype(float) - float(
        getattr(p.hydro, "sea_level_m", 0.0) or 0.0
    )
    ocean = SN.forcing.ocean
    g = SN.geom
    h = pub.ice_kg / (RHO_ICE * cr.A)
    f = cr.body_fraction(h)
    Hb = np.where(f > 0, h / np.maximum(f, 1e-12), 0.0)
    zb = cr.bed_under_body(h)
    coast = np.zeros(cr.n, bool)
    coast[g.i[ocean[g.j]]] = True
    coast[g.j[ocean[g.i]]] = True
    coast &= cr.land
    iced = f > 0
    floatable = iced & (zb < 0) & (RHO_ICE * Hb <= B.RHO_W * (0.0 - zb))
    marine = iced & (zb < 0)
    # one 1-yr step: calving by receiver water depth
    st = pub.copy()
    diag = {}
    led = M.new_ledger(st)
    cr.advance(st, 1.0, led, diag)
    calv = diag["calving_sea_kg_yr"]
    depth = np.where(ocean, -z_full, np.nan)
    rec = calv > 0
    shallow = rec & (depth < 200)
    deep = rec & (depth >= 200)
    info = dict(
        coast_ice_cells=int((coast & iced).sum()),
        marine_based_ice_cells=int(marine.sum()),
        marine_based_ice_kg=float(pub.ice_kg[marine].sum()),
        floatable_cells_mass_criterion=int(floatable.sum()),
        floatable_ice_kg=float(pub.ice_kg[floatable].sum()),
        calving_receivers=int(rec.sum()),
        calving_kg_yr=float(calv.sum()),
        calving_into_depth_lt_200m_kg_yr=float(calv[shallow].sum()),
        calving_into_depth_ge_200m_kg_yr=float(calv[deep].sum()),
        receiver_depth_p10_p50_p90_m=[float(x) for x in np.nanpercentile(depth[rec], [10, 50, 90])]
        if rec.any()
        else [],
        calving_m3s_water_eq=float(calv.sum() / 1000.0 / (365.25 * 86400)),
        hydro_lake_cells_under_ice=int(((flat(p.hydro.layers["lake_id"]) >= 0) & iced).sum())
        if "lake_id" in p.hydro.layers
        else -1,
        kernel_lake_receivers=int(SN.forcing.lake.sum()),
    )
    # closed coast counterfactual: the sea is no receiver (ice cannot leave) - a bound
    from dataclasses import replace

    fc = replace(SN.forcing, ocean=np.zeros_like(SN.forcing.ocean))
    cr_c = SN.kernel(forcing=fc)
    for name, k in (("absorbing", cr), ("closed_coast", cr_c)):
        t = time.perf_counter()
        st2, led2, tr = B.run_span(k, pub, 2000.0, record_every=500.0)
        r = base_row(
            f"coast_{name}",
            "coast_boundary",
            name,
            k.p.step_years,
            2000.0,
            "fixed forcing from published",
            "TRANSIENT_VALID",
            time.perf_counter() - t,
            "coast_absorbing",
        )
        r.update(row_metrics(k, st2))
        r["calving_sea_kg_yr"] = led2["calving_sea_kg"] / 2000.0
        r["relative_residual"] = led2["relative_residual"]
        rows.append(r)
        print(name, r["ice_kg"], r["area_km2"], r["calving_sea_kg_yr"])
    json.dump(info, open(OUT / "coast_diagnostic.json", "w"), indent=1, default=float)
    print(info)
    write("coast", rows)


# -- continuation, restart split, time budget, Picard on the production run -----------------
def sec_misc():
    rows, traj = [], []
    pub = SN.published
    cr = SN.cr
    t = time.perf_counter()
    st, led, tr = B.run_span(cr, pub, 5000.0, record_every=500.0)
    rt = time.perf_counter() - t
    h0 = pub.ice_kg / (RHO_ICE * cr.A)
    for x in tr:
        traj.append(dict(run_id="continue_5000", **x))
    # local drift: per-cell body thickness change
    checkpoints = {}
    s2 = pub.copy()
    for yrs in (500.0, 2000.0, 5000.0):
        s2 = pub.copy()
        cr.run(s2, yrs)
        h1 = s2.ice_kg / (RHO_ICE * cr.A)
        dh = np.abs(h1 - h0)
        c = B.compare(cr, pub, s2)
        checkpoints[int(yrs)] = dict(
            c, max_cell_dh_m=float(dh.max()), p99_cell_dh_m=float(np.percentile(dh[h0 > 0], 99))
        )
    r = base_row(
        "continue_5000",
        "years_after_converged",
        5000,
        cr.p.step_years,
        5000.0,
        "fixed forcing from published",
        "TRANSIENT_VALID",
        rt,
        "published",
    )
    for k, v in checkpoints.items():
        for kk, vv in v.items():
            r[f"{k}yr_{kk}"] = vv
    r["relative_residual"] = led["relative_residual"]
    rows.append(r)
    print("continue", checkpoints)
    # restart split: 1000 yr continuous vs 2 x 500 through a float32 save of the firn
    a = pub.copy()
    cr.run(a, 1000.0)
    b = pub.copy()
    cr.run(b, 500.0)
    b = M.CryoState(
        b.ice_kg.copy(),
        b.firn_kg.astype(np.float32).astype(float),
        b.span_yr.astype(np.float32).astype(float),
        b.time_yr,
        b.revision,
    )
    cr.run(b, 500.0)
    rows.append(
        dict(
            base_row(
                "restart_split",
                "restart",
                "500+500 via float32 firn",
                cr.p.step_years,
                1000.0,
                "fixed",
                "TRANSIENT_VALID",
                0.0,
                "continuous_1000",
            ),
            ice_max_rel_diff=float(np.abs(a.ice_kg - b.ice_kg).max() / max(a.ice_kg.max(), 1.0)),
            firn_max_rel_diff=float(
                np.abs(a.firn_kg - b.firn_kg).max() / max(a.firn_kg.max(), 1.0)
            ),
        )
    )
    # time budget: a graceful stop with an explicit status and a closed ledger
    crb = SN.kernel(time_budget_s=3.0)
    t = time.perf_counter()
    res = crb.spinup(crb.initial_state())
    rows.append(
        dict(
            base_row(
                "budget_stop_3s",
                "time_budget_s",
                3.0,
                crb.p.step_years,
                res.state.time_yr,
                "fixed",
                res.status,
                time.perf_counter() - t,
                "",
            ),
            relative_residual=res.ledger["relative_residual"],
        )
    )
    print("budget", res.status, res.state.time_yr, res.ledger["relative_residual"])
    write("misc", rows)
    write("misc", traj, "traj")


# -- window edge: closed (production) vs an absorbing outer ring (counterfactual) ----------
def sec_edge():
    from dataclasses import replace

    rows = []
    pub = SN.published
    Hh, W = SN.shape
    r, c = np.divmod(np.arange(SN.cr.n), W)
    ring = (r == 0) | (r == Hh - 1) | (c == 0) | (c == W - 1)
    f0 = SN.forcing
    fe = replace(f0, land=f0.land & ~ring, ocean=f0.ocean | ring)
    cr_e = SN.kernel(forcing=fe)
    st_pub = pub.copy()
    st_pub.ice_kg = np.where(ring, 0.0, st_pub.ice_kg)  # the ring is water now
    st_pub.firn_kg = np.where(ring[None], 0.0, st_pub.firn_kg)
    for name, k, st0 in (("closed", SN.cr, pub), ("absorbing_ring", cr_e, st_pub)):
        t = time.perf_counter()
        st2, led2, _tr = B.run_span(k, st0, 2000.0, record_every=500.0)
        rr = base_row(
            f"edge_{name}_2000",
            "window_edge",
            name,
            k.p.step_years,
            2000.0,
            "fixed forcing from published",
            "TRANSIENT_VALID",
            time.perf_counter() - t,
            "edge_closed_2000",
        )
        rr.update(row_metrics(k, st2))
        rr["calving_sea_kg_yr"] = led2["calving_sea_kg"] / 2000.0
        rr["relative_residual"] = led2["relative_residual"]
        rr.update({"vs_closed_" + x: y for x, y in B.compare(SN.cr, pub, st2).items()})
        rows.append(rr)
        print(rr["run_id"], rr["ice_kg"], rr["area_km2"], flush=True)
    for name, k in (("closed", SN.cr), ("absorbing_ring", cr_e)):
        res, rt, _ = spin(k)
        rr = base_row(
            f"edge_{name}_equil",
            "window_edge",
            name,
            k.p.step_years,
            res.state.time_yr,
            "fixed forcing",
            res.status,
            rt,
            "edge_closed_equil",
        )
        rr.update(row_metrics(k, res.state))
        rr["relative_residual"] = res.ledger["relative_residual"]
        rows.append(rr)
        print(rr["run_id"], rr["status"], rr["year"], rr["ice_kg"], rr["area_km2"], flush=True)
    write("edge", rows)


# -- Picard: does the accepted step depend on the iteration count (CAL18)? ----------------
def sec_picard():
    rows = []
    pub = SN.published
    ref = None
    for step in (250.0, 62.5):
        for it in (6, 20, 60):
            k = SN.kernel(step_years=step, picard=it)
            pr = B.PicardProbe()
            t = time.perf_counter()
            with pr.active():
                st2, led2, _tr = B.run_span(k, pub, 1000.0)
            rr = base_row(
                f"picard_{it}_dt{step:g}",
                "picard_iterations",
                it,
                step,
                1000.0,
                "fixed forcing from published",
                "TRANSIENT_VALID",
                time.perf_counter() - t,
                "picard_60_dt62.5",
            )
            rr.update(row_metrics(k, st2))
            rr.update({"picard_" + x: y for x, y in pr.summary().items()})
            rr["calving_sea_kg_yr"] = led2["calving_sea_kg"] / 1000.0
            rr["relative_residual"] = led2["relative_residual"]
            rr["_state"] = st2
            rows.append(rr)
            print(
                rr["run_id"],
                rr["area_km2"],
                rr["picard_picard_converged_share"],
                rr["picard_p95_picard_change_m"],
                flush=True,
            )
    ref = next(r for r in rows if r["run_id"] == "picard_60_dt62.5")["_state"]
    for r in rows:
        r.update({"vs_ref_" + x: y for x, y in B.compare(SN.cr, ref, r.pop("_state")).items()})
    write("picard", rows)


def main(pkl, out, sections):
    global OUT, SN, COMMIT, WORLD
    import subprocess

    OUT = Path(out)
    OUT.mkdir(parents=True, exist_ok=True)
    COMMIT = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    SN = B.Snapshot(pkl)
    WORLD = Path(pkl).stem
    for s in sections:
        t = time.perf_counter()
        try:
            globals()[f"sec_{s}"]()
            print("section", s, "done", round(time.perf_counter() - t, 1), "s", flush=True)
        except Exception:  # noqa: BLE001 - one failed study must not hide the others
            import traceback

            traceback.print_exc()
            print("section", s, "FAILED", flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
