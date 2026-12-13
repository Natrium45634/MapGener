"""Cryo 4.0 H2: one synthetic run = seed + physical refinement (docs/cryo4/BENCHMARK_PLAN.md).

    PYTHONPATH=src python tools/cryo4/h2.py CASE RES SEED OUT.json [--params P.json]
        [--refs DIR ...] [--cap 5000]

SEED is ``zero``, ``d0`` (working ``earth/icesheet.seed``) or ``a`` (D0+ A,
``hexworld.cryo.seed_plus``). The refinement is the minilab Lie transient (O2 or O1 as the
case defines, dt 1 yr) for every seed, so operator, step, forcing and stop rules are equal.

Two stop targets are measured in the same run (section 9.4):

* **target**: the state is within the section 4 item 3 tolerance of the equilibrium
  reference (checked every 10 yr; the check time is not counted);
* **INITIALIZED_STANDARD** (section 9.3): two consecutive 50-yr windows pass all six
  criteria, not before 100 yr -> status QUASI_STEADY.

The run stops once both are reached or at ``--cap`` years (BUDGET_STOP for the unmet one).
Timed: seed build + accepted transient steps (``time_to_target_s``, ``time_to_is_s``).
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "minilab", Path(__file__).resolve().parents[1] / "cryo3" / "minilab.py"
)
ML = importlib.util.module_from_spec(_spec)
sys.modules["minilab"] = ML
_spec.loader.exec_module(ML)

from hexworld.accuracy import policy as AP  # noqa: E402
from hexworld.cryo import seed_plus as SP  # noqa: E402
from hexworld.cryo import seed_select as SS  # noqa: E402

_ms = importlib.util.spec_from_file_location(
    "multiscale", Path(__file__).with_name("multiscale.py")
)
MS = importlib.util.module_from_spec(_ms)
_ms.loader.exec_module(MS)

THIN = 1.0
STD_METRICS = ("global_ice_mass", "global_body_area", "contour_iou", "thickness_rms",
               "global_glacier_runoff")  # fmt: skip


def vs_profile(g, prob, h, href, profile="STANDARD", policy=None):
    """Accuracy by Purpose (section 14.4): the five STANDARD metrics of cryo_accuracy_v1
    measurable on the synthetic tasks. Returns (passed, metrics, verdicts by profile)."""
    pol = policy or AP.load_policy("cryo_accuracy_v1")
    A = g.geom.area_m2
    f, fr = prob.f_of(np.maximum(h, 0.0)), prob.f_of(np.maximum(href, 0.0))
    a, b = h > THIN, href > THIN
    if not b.any():  # empty reference: no ice may appear (as vs_ref)
        vol = float((A * h).sum())
        return vol == 0.0, dict(volume_m3=vol), {}
    union = a | b
    rms_ref = float(np.sqrt((A[union] * href[union] ** 2).sum() / A[union].sum()))
    rms_err = float(np.sqrt((A[union] * (h - href)[union] ** 2).sum() / A[union].sum()))
    ro = float((np.maximum(-np.asarray(prob.source_of(h), float), 0.0) * A).sum())
    ro_ref = float((np.maximum(-np.asarray(prob.source_of(href), float), 0.0) * A).sum())
    m = dict(
        global_ice_mass=(float((A * h).sum()), float((A * href).sum())),
        global_body_area=(float((A * f).sum()), float((A * fr).sum())),
        contour_iou=(float(A[a & b].sum()) / max(float(A[union].sum()), 1.0), None),
        thickness_rms=(rms_err / max(rms_ref, 1e-12), None),
        global_glacier_runoff=(ro, ro_ref),
    )
    verdicts = {}
    for p in AP.PROFILES:
        verdicts[p] = {
            k: AP.assess_metric(pol.metric(k), p, v, r).verdict for k, (v, r) in m.items()
        }
    ok = all(v == AP.PASS for v in verdicts[profile].values())
    return ok, {k: list(v) for k, v in m.items()}, verdicts


TOL = dict(volume=0.01, area=0.02, iou=0.95, margin_p95=1.0, system=0.03, small_m3=1e7)
IS = dict(window=50.0, mass=0.005, system=0.01, small_m3=1e7, area=0.01, flips=0.01,
          dh_p95=0.01, rms_rate=0.05, runoff=0.01)  # fmt: skip
MULTI_PEAKS = ((-40e3, -20e3), (0.0, 25e3), (40e3, -20e3))


def load_ref(case, res, dirs, dt=1.0):
    for d in dirs:
        p = Path(d) / f"{case}_r{res:g}_dt{dt:g}.npz"
        if p.exists():
            meta = Path(d) / f"{case}_r{res:g}_dt{dt:g}.json"
            status = json.load(open(meta))["status"] if meta.exists() else "unknown"
            return np.load(p)["h"], status, str(p)
    return None, "missing", None


def per_system(g, h, href):
    A = g.geom.area_m2
    lab = np.argmin([(g.x - cx) ** 2 + (g.y - cy) ** 2 for cx, cy in MULTI_PEAKS], axis=0)
    out = []
    for k in range(len(MULTI_PEAKS)):
        m = lab == k
        v, vr = float((A * h)[m].sum()), float((A * href)[m].sum())
        out.append(dict(volume_m3=v, volume_ref_m3=vr, volume_rel=(v - vr) / vr if vr else 0.0))
    return out


def vs_ref(case, g, h, href):
    """Section 4 item 3 against the reference: (passed, metrics)."""
    if not (href > THIN).any():  # empty reference (H01/H02): no ice may appear
        vol = float((g.geom.area_m2 * h).sum())
        return vol == 0.0, dict(volume_m3=vol)
    c = ML.compare(g, h, href)
    ok = (
        abs(c["volume_rel"]) <= TOL["volume"]
        and abs(c["area_rel"]) <= TOL["area"]
        and c["iou"] >= TOL["iou"]
        and c.get("margin_cells_p95", 99.0) <= TOL["margin_p95"]
    )
    if case == "S-multi":
        ps = per_system(g, h, href)
        c["systems"] = ps
        for s in ps:
            if s["volume_ref_m3"] < 0.01 * c["volume_ref_m3"]:
                ok = ok and abs(s["volume_m3"] - s["volume_ref_m3"]) <= TOL["small_m3"]
            else:
                ok = ok and abs(s["volume_rel"]) <= TOL["system"]
    return bool(ok), c


def is_window(g, prob, h0, h1, nbr_indptr, nbr, W):
    """INITIALIZED_STANDARD criteria for one window h0 -> h1 (section 9.3): (passed, m)."""
    A = g.geom.area_m2
    m0, m1 = float((A * h0).sum()), float((A * h1).sum())
    i0, i1 = h0 > THIN, h1 > THIN
    a0, a1 = float(A[i0].sum()), float(A[i1].sum())
    out = dict(mass_rel=abs(m1 - m0) / max(m1, 1e-30), area_rel=abs(a1 - a0) / max(a1, 1e-30))
    out["flips_rel"] = float((i0 != i1).sum()) / max(int(i1.sum()), 1)
    ice = i1
    if not ice.any():
        out["empty"] = True
        return m0 == 0.0 and m1 == 0.0, out
    dh = np.abs(h1 - h0)[ice]
    out["dh_p95_rel"] = float(np.percentile(dh, 95) / max(np.percentile(h1[ice], 95), 1e-9))
    b1 = np.asarray(prob.source_of(h1), float)
    b0 = np.asarray(prob.source_of(h0), float)
    out["rms_rate_rel"] = float(
        np.sqrt(np.mean(((h1 - h0)[ice] / W) ** 2)) / max(np.mean(np.abs(b1[ice])), 1e-12)
    )
    r1 = float((np.maximum(-b1, 0.0) * A).sum())
    r0 = float((np.maximum(-b0, 0.0) * A).sum())
    out["runoff_rel"] = abs(r1 - r0) / max(r1, 1e-30)
    # systems: connected bodies (h > 1 m) at the window end, mass change on their cells
    cid = SP.components(ice, nbr_indptr, nbr)
    worst = 0.0
    ok_sys = True
    for k in range(int(cid.max()) + 1):
        cells = cid == k
        s0, s1 = float((A * h0)[cells].sum()), float((A * h1)[cells].sum())
        if s1 >= 0.01 * m1:
            rel = abs(s1 - s0) / max(s1, 1e-30)
            worst = max(worst, rel)
            ok_sys = ok_sys and rel <= IS["system"]
        else:
            ok_sys = ok_sys and abs(s1 - s0) <= IS["small_m3"]
    out["system_rel_max"] = worst
    ok = (
        out["mass_rel"] <= IS["mass"]
        and ok_sys
        and out["area_rel"] <= IS["area"]
        and out["flips_rel"] <= IS["flips"]
        and out["dh_p95_rel"] <= IS["dh_p95"]
        and out["rms_rate_rel"] <= IS["rms_rate"]
        and out["runoff_rel"] <= IS["runoff"]
    )
    return bool(ok), out


def make_seed(kind, g, prob, bed, params, thr=None, gc=None, case=None, res=None, cap=None):
    tic = time.perf_counter()
    info = {}
    if kind == "zero":
        h = np.zeros(g.geom.n)
    elif kind == "d":  # A2 multiscale sheet seed (section 14.1)
        n = g.geom.n
        src0 = np.asarray(prob.source_of(np.zeros(n)), float)
        if not (src0 > 0).any():
            h, info = np.zeros(n), dict(status="NO_ICE")
        else:
            hc, gco, ci = MS.coarse_stage(ML, sys.modules[__name__], case, res, cap)
            if hc is None:
                h = ML.start_state("d0", g, prob, bed)
                info = dict(status="FALLBACK_D0", coarse=ci)
            else:
                h, resid = MS.transfer(hc, gco.geom.area_m2, gco.x, gco.y, g.geom.area_m2, g.x,
                                       g.y)  # fmt: skip
                info = dict(status="D", coarse=ci, transfer_residual=resid)
    elif kind == "d0":
        h = ML.start_state("d0", g, prob, bed)
    elif kind in ("a2", "a2f"):
        op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
        h_d0 = ML.start_state("d0", g, prob, bed)
        r = SP.balance_flux_seed_v2(g.geom, bed, prob.balance_at, op, h_d0=h_d0, params=params)
        h = r.h
        b = dict(r.budget)
        info = dict(
            systems=r.systems,
            budget=b,
            sha=r.sha(),
            seed_kg=r.seed_kg,
            a2_build_s=r.wall_s,
            unknown_fields={k: "UNKNOWN" for k in r.unknown},
        )
        if kind == "a2f":  # section 10.2: cheap operator check of both seeds, no spin-up
            qa, _ = SP.operator_check(g.geom, h, op)
            qd, _ = SP.operator_check(g.geom, h_d0, op)
            pick_a2 = qa["J"] <= qd["J"] or ((h_d0 <= 0).all() and (h > 0).any())
            info["selector"] = dict(J_a2=qa["J"], J_d0=qd["J"], selected="A2" if pick_a2 else "D0")
            if not pick_a2:
                h = h_d0
    elif kind in ("h3", "gc"):  # sections 11 / 12.2: classifier + per-system seed (+ GC trim)
        op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
        d0 = lambda: ML.start_state("d0", g, prob, bed)  # noqa: E731
        if kind == "h3":
            r = SS.seed_h3(g.geom, bed, prob.balance_at, op, d0, thr, params)
        else:
            r = SS.seed_gc(g.geom, bed, prob.balance_at, op, d0, thr, params, gc or SS.GCParams())
        h = r.h
        info = dict(
            status=r.status,
            systems=r.systems,
            timing=r.timing,
            a2_budget=r.a2_budget,
            unknown_fields={k: "UNKNOWN" for k in r.unknown},
        )
    elif kind == "a":
        h_d0 = ML.start_state("d0", g, prob, bed)
        r = SP.balance_flux_seed(g.geom, bed, prob.balance_at, h_d0=h_d0, params=params)
        h = r.h
        info = dict(
            systems=r.systems,
            budget=r.budget,
            sha=r.sha(),
            seed_kg=r.seed_kg,
            unknown_fields={k: "UNKNOWN" for k in r.unknown},
        )
    else:
        raise ValueError(kind)
    return h, time.perf_counter() - tic, info


def lie_step_ledger(prob, g, h, dt, land, no, ws, depth=0):
    """Same arithmetic as ``ML.lie_step`` plus a mass ledger (diag mode, section 11.6).

    Returns (h, steps, unconverged, ledger) with applied accumulation, applied melt (ice
    actually removed, i.e. meltwater handed to hydrology), unmet melt demand on bare cells
    and the transport mass change (zero in the closed window)."""
    A = g.geom.area_m2
    src = np.asarray(prob.source_of(h))
    hs = np.maximum(h + dt * src, 0.0)
    out, info = ML.T.step(g.geom, hs, prob.f_of, prob.zb_of, land, no, no, ws, dt)
    if info["converged"] or depth >= 4:
        d = hs - h
        led = dict(
            acc_m3=float((A * np.maximum(d, 0.0)).sum()),
            melt_m3=float((A * np.maximum(-d, 0.0)).sum()),
            unmet_m3=float((A * np.maximum(-(h + dt * src), 0.0)).sum()),
            transport_m3=float((A * (out - hs)).sum()),
        )
        return out, 1, (0 if info["converged"] else 1), led
    h1, a1, u1, l1 = lie_step_ledger(prob, g, h, dt / 2, land, no, ws, depth + 1)
    h2, a2, u2, l2 = lie_step_ledger(prob, g, h1, dt / 2, land, no, ws, depth + 1)
    return h2, a1 + a2, u1 + u2, {k: l1[k] + l2[k] for k in l1}


def thickness_err(h, href):
    """Thickness-field error on the union of ice cells, relative to the reference p95."""
    m = (h > THIN) | (href > THIN)
    if not m.any():
        return dict(rms_rel=0.0, p95_rel=0.0)
    e = np.abs(h - href)[m]
    s = max(float(np.percentile(href[href > THIN], 95)) if (href > THIN).any() else 1.0, 1e-9)
    return dict(rms_rel=float(np.sqrt(np.mean(e**2)) / s), p95_rel=float(np.percentile(e, 95) / s))


def diag_block(a, g, prob, h, href, seed_h, is_h, ledger, melt_series, j_series, windows,
               seed_info, indptr, nbr, land, no, ws, dt):  # fmt: skip
    """Physical-state checks of section 11.6 (diag runs only; timings there are not used)."""
    A = g.geom.area_m2
    d = dict(ledger=dict(ledger))
    net = ledger["acc_m3"] - ledger["melt_m3"]
    d["ledger"]["closure_rel"] = abs(ledger["dV_m3"] - net - ledger["transport_m3"]) / max(
        ledger["acc_m3"], 1e-30
    )
    d["ledger"]["transport_rel"] = abs(ledger["transport_m3"]) / max(ledger["acc_m3"], 1e-30)
    d["operator_J"] = j_series
    d["melt_rate_m3_per_yr"] = melt_series
    if href is not None and (href > THIN).any():
        _h, _s, _u, led = lie_step_ledger(prob, g, href, dt, land, no, ws)
        r_ref = led["melt_m3"] / dt
        d["ref_melt_rate_m3_per_yr"] = r_ref
        if melt_series and r_ref > 0:
            d["melt_burst_ratio"] = max(r for _t, r in melt_series) / r_ref
        d["thickness_seed"] = thickness_err(seed_h, href)
        if is_h is not None:
            d["thickness_is"] = thickness_err(is_h, href)
    # per-system mass rate at the end (last window), relative to the system accumulation
    if windows and (h > 0).any():
        # every cell with ice (thin margin included, user decision on H3 item 4); the 1 m mask
        # of the IS criterion (section 9.3) is kept there and reported separately below
        cid = SP.components(h > 0, indptr, nbr)
        src = np.asarray(prob.source_of(h), float)
        rows = []
        for k in range(int(cid.max()) + 1):
            c = cid == k
            acc = float((np.maximum(src, 0.0) * A)[c].sum())
            netk = float((src * A)[c].sum())
            rows.append(dict(cells=int(c.sum()), volume_m3=float((A * h)[c].sum()),
                             net_source_over_acc=netk / acc if acc > 0 else None))  # fmt: skip
        d["systems_end"] = rows
        thin = (h > 0) & (h <= THIN)
        d["thin_margin"] = dict(
            cells=int(thin.sum()),
            volume_m3=float((A * h)[thin].sum()),
            net_source_m3_per_yr=float((src * A)[thin].sum()),
        )
        cell_res = np.abs(src)[h > THIN]
        d["source_abs_p95_over_mean_acc"] = float(
            np.percentile(cell_res, 95) / max(np.mean(np.maximum(src, 0.0)[h > THIN]), 1e-12)
        )
    d["unknown_fields"] = (seed_info or {}).get("unknown_fields")
    return d


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("case")
    ap.add_argument("res", type=float)
    ap.add_argument("seed", choices=("zero", "d0", "a", "a2", "a2f", "h3", "gc", "d"))
    ap.add_argument("out")
    ap.add_argument("--params", default=None)
    ap.add_argument("--refs", nargs="+", default=[])
    ap.add_argument("--cap", type=float, default=5000.0)
    ap.add_argument("--thresholds", default=None)  # H3 frozen thresholds (section 11.4)
    ap.add_argument("--gc", default=None)  # H3.1 GC params JSON (section 12.2)
    ap.add_argument("--diag", action="store_true")  # section 11.6 state checks (not timed)
    ap.add_argument("--target", choices=("old", "standard"), default="old")  # section 14.4
    a = ap.parse_args(argv)
    thr = SS.Thresholds(**json.load(open(a.thresholds))) if a.thresholds else None

    params = SP.SeedParams(**json.load(open(a.params))) if a.params else SP.SeedParams()
    g, bed, prob = ML.build(a.case, a.res)
    n = g.geom.n
    dt = float(ML.SCEN[a.case].get("dt", 1.0))
    W = IS["window"] if dt == 1.0 else 500.0  # section 10.3: N4 S-world, 10 yr / 500 yr
    href, ref_status, ref_path = load_ref(a.case, a.res, a.refs, dt)
    if href is not None and ref_status not in ("equilibrium",):
        href = None  # not an equilibrium reference: report only (section 10.3)
    if href is None and a.case in ("V01", "S-dry", "W2", "W6"):  # src(0) <= 0: empty (11.5)
        href, ref_status = np.zeros(n), "empty_by_definition"
    land, no, ws = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
    indptr, nbr, _f, _l, _d = SP.adjacency(g.geom)
    A = g.geom.area_m2

    gc = SS.GCParams(**json.load(open(a.gc))) if a.gc else None
    h, seed_s, seed_info = make_seed(a.seed, g, prob, bed, params, thr, gc, a.case, a.res, a.cap)
    target_fn = (
        (lambda hh: vs_profile(g, prob, hh, href)[:2])
        if a.target == "standard"
        else (lambda hh: vs_ref(a.case, g, hh, href))
    )
    seed_h = h.copy()
    op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
    op_q, _t = SP.operator_check(g.geom, h, op)  # diagnostic, not timed
    src0 = np.asarray(prob.source_of(h), float)
    acc0 = float((np.maximum(src0, 0.0) * A)[h > 0].sum())
    seed_q = dict(
        wall_s=seed_s,
        volume_m3=float((A * h).sum()),
        h_max=float(h.max()),
        net_over_acc=float((src0 * A)[h > 0].sum() / acc0) if acc0 > 0 else None,
        operator=op_q,
    )
    if href is not None:
        seed_q["vs_ref_pass"], seed_q["vs_ref"] = target_fn(h)

    empty_case = href is not None and not (href > THIN).any()
    cap = min(a.cap, 500.0) if empty_case else a.cap
    t = 0.0
    step_s = 0.0
    steps = unconv = 0
    t_target = time_target = None
    t_is = time_is = None
    win_prev_ok = False
    h_win = h.copy()
    windows = []
    vmax_empty = 0.0
    if href is not None and seed_q.get("vs_ref_pass") and not empty_case:
        t_target, time_target = 0.0, seed_s
    ledger = dict(acc_m3=0.0, melt_m3=0.0, unmet_m3=0.0, transport_m3=0.0, dV_m3=0.0)
    melt_series, j_series = [], [(0.0, op_q.get("J"))]
    while t < cap - 1e-9:
        tic = time.perf_counter()
        if a.diag:
            v_before = float((A * h).sum())
            h, s_, u_, led = lie_step_ledger(prob, g, h, dt, land, no, ws)
            for kk in led:
                ledger[kk] += led[kk]
            ledger["dV_m3"] += float((A * h).sum()) - v_before
            if t < 100.0 - 1e-9:
                melt_series.append((t + dt, led["melt_m3"] / dt))
            if any(abs(t + dt - y) < 1e-9 for y in (10.0, 50.0, 100.0)):
                j_series.append((t + dt, SP.operator_check(g.geom, h, op)[0].get("J")))
        else:
            h, s_, u_ = ML.lie_step(prob, g, h, dt, land, no, ws)
        step_s += time.perf_counter() - tic
        steps += s_
        unconv += u_
        t += dt
        k = int(round(t / dt))
        if empty_case:
            vmax_empty = max(vmax_empty, float((A * h).sum()))
        elif href is not None and t_target is None and k % 10 == 0:
            ok, _m = target_fn(h)
            if ok:
                t_target, time_target = t, seed_s + step_s
        if k % int(round(W / dt)) == 0:
            ok, m = is_window(g, prob, h_win, h, indptr, nbr, W)
            m.update(t=t, passed=ok)
            windows.append(m)
            h_win = h.copy()
            if ok and win_prev_ok and t >= 2 * W - 1e-9 and t_is is None:
                t_is, time_is = t, seed_s + step_s
                is_state = h.copy()
            win_prev_ok = ok
        if (t_target is not None or href is None or empty_case) and t_is is not None:
            if not empty_case:
                break

    out = dict(
        case=a.case,
        res_km=a.res,
        seed=a.seed,
        params=params.__dict__ if a.seed in ("a", "a2", "a2f") else None,
        gc=None if gc is None else gc.__dict__,
        dt=dt,
        window_yr=W,
        cells=n,
        reference=dict(status=ref_status, path=ref_path),
        seed_quality=seed_q,
        seed_info=seed_info,
        years=t,
        steps=steps,
        unconverged=unconv,
        step_s=step_s,
        target=dict(
            status="REACHED" if t_target is not None else "BUDGET_STOP",
            years=t_target,
            time_s=time_target,
        ),
        initialized_standard=dict(
            status="QUASI_STEADY" if t_is is not None else "BUDGET_STOP",
            years=t_is,
            time_s=time_is,
        ),
        windows=windows[-6:],
        peak_rss_mb=ML.peak_rss_mb(),
    )
    if empty_case:
        out["empty_case"] = dict(max_volume_m3=vmax_empty, final_volume_m3=float((A * h).sum()))
        out["target"]["status"] = "REACHED" if vmax_empty == 0.0 else "PHANTOM_ICE"
    if href is not None and not empty_case:
        out["final_vs_ref_pass"], out["final_vs_ref"] = vs_ref(a.case, g, h, href)
        if t_is is not None:
            out["is_state_vs_ref_pass"], out["is_state_vs_ref"] = vs_ref(a.case, g, is_state, href)
        if a.target == "standard":
            out["target"]["criterion"] = "cryo_accuracy_v1 STANDARD"
            for tag, hh in (("final", h), ("is_state", is_state if t_is is not None else None)):
                if hh is not None:
                    ok_, met, ver = vs_profile(g, prob, hh, href)
                    out[f"{tag}_accuracy"] = dict(standard_pass=ok_, metrics=met, verdicts=ver)
    out["hard"] = dict(
        finite=bool(np.isfinite(h).all()),
        nonnegative=bool((h >= 0).all()),
        transfer_residual=seed_info.get("transfer_residual")
        if isinstance(seed_info, dict)
        else None,
    )
    if a.diag:
        out["diag"] = diag_block(a, g, prob, h, href, seed_h, is_state if t_is else None, ledger,
                                 melt_series, j_series, windows, seed_info, indptr, nbr, land, no,
                                 ws, dt)  # fmt: skip
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(
        a.case,
        a.res,
        a.seed,
        "target",
        out["target"]["status"],
        out["target"]["years"],
        f"{out['target']['time_s'] or 0:.2f}s",
        "IS",
        out["initialized_standard"]["status"],
        out["initialized_standard"]["years"],
        f"seed {seed_s:.3f}s",
    )


if __name__ == "__main__":
    main()
