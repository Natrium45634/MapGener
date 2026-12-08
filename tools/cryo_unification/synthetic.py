"""CRYO-FIX-01: the synthetic checks C01-C26 of CRYO-AUDIT-01, rerun on the unified kernel.

The fixtures are the audit's (tools/cryo_audit/synthetic.py), the functions are the new
``hexworld.cryo`` ones. Statuses PASS / FAIL / NOT_APPLICABLE; a PASS checks balance laws and
semantics, not the realism of a world. Usage: python tools/cryo_unification/synthetic.py OUT_CSV
"""

from __future__ import annotations

import csv
import sys

import numpy as np

from hexworld.cryo import geometry as G
from hexworld.cryo import model as M
from hexworld.cryo import smb as S
from hexworld.cryo import stage as CS
from hexworld.cryo import views as V
from hexworld.geometry import HexLayout
from hexworld.pipeline_v50 import _hex_neighbours, allocate_cover

RHO = 917.0
AREA = 1.0e8  # 100 km2 cell
ROWS = []


def rec(cid, status, fixture, expected, measured, err=None, note=""):
    ROWS.append(
        {
            "id": cid,
            "status": status,
            "fixture": fixture,
            "expected": expected,
            "measured": measured,
            "abs_error": err,
            "evidence": note,
        }
    )


def one_cell(t, p_month, sub_month=0.0, sigma=0.0, n=1, edges=(), **kw):
    """``n`` cells (100 km2 each, joined by ``edges``) with one monthly climate."""
    t = np.broadcast_to(np.asarray(t, float).reshape(-1, 1), (12, n)).copy()
    p = np.full((12, n), float(p_month))
    sub = np.full((12, n), float(sub_month))
    e = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
    g = G.CryoGeometry(
        n=n,
        i=e[:, 0],
        j=e[:, 1],
        length_m=np.full(len(e), 10e3),
        face_m=np.full(len(e), 5.8e3),
        area_m2=np.full(n, AREA),
        seam=np.zeros(len(e), bool),
        wrap_x=False,
        spacing_m=10e3,
    )
    f = M.Forcing(
        t_m=t,
        p_m=p,
        sub_m=sub,
        lat_deg=np.full(n, 70.0),
        sigma_m=np.full(n, sigma),
        z_m=np.full(n, 500.0),
        land=np.ones(n, bool),
        ocean=np.zeros(n, bool),
        lake=np.zeros(n, bool),
        water_surface_m=np.zeros(n),
    )
    kw.setdefault("flow", False)
    kw.setdefault("step_years", 1.0)
    return M.Cryosphere(g, f, M.CryoParams(**kw))


def run(cr, years, seed_m=None):
    st = cr.initial_state("cold_start", seed_thickness_m=seed_m)
    led = M.new_ledger(st)
    cr.run(st, years, led)
    return st, M.close_ledger(led, st)


def per_m2(x):
    return float(np.sum(x)) / AREA


def main(out_csv):  # noqa: C901 - one list of checks
    cold = -30.0
    acc = 20.0 / 12.0  # 20 mm/yr
    # C01
    st, _ = run(one_cell(cold, 0.0), 100)
    v = V.derive(one_cell(cold, 0.0), st)
    m = st.mass_kg()
    rec(
        "C01",
        "PASS" if m == 0 and v["body_fraction_cell"][0] == 0 else "FAIL",
        "T=-30C, P=0, 100 yr",
        "mass 0, cover 0",
        f"mass {m} kg, body {v['body_fraction_cell'][0]}",
    )
    # C02 / C03: with the elevation feedback (Clausius-Clapeyron on the risen ice surface) the
    # booked snowfall falls slightly below 20 mm/yr once ice forms; the law checked is
    # firn + ice = booked snowfall (no losses), and snowfall <= 20 * years.
    for cid, yrs in (("C02", (100,)), ("C03", (500, 1000))):
        meas, errs, ok = [], [], True
        for y in yrs:
            st, led = run(one_cell(cold, acc), y)
            tot = per_m2(st.ice_kg) + per_m2(st.firn_kg)
            snow = led["snowfall_kg"] / AREA
            meas.append(
                f"{y} yr: firn {per_m2(st.firn_kg):.3f} + ice {per_m2(st.ice_kg):.3f} "
                f"= {tot:.6f} kg/m2, booked snowfall {snow:.6f} "
                f"({100 * (1 - snow / (20.0 * y)):.2f}% below 20*y)"
            )
            errs.append(abs(tot - snow))
            ok = ok and snow <= 20.0 * y + 1e-9 and snow > 0.99 * 20.0 * y
        rec(
            cid,
            "PASS" if ok and max(errs) < 1e-6 else "FAIL",
            "T=-30C, 20 mm/yr, no losses",
            "firn + ice = booked snowfall; snowfall <= 20*y (surface-rise feedback only)",
            "; ".join(meas),
            max(errs),
        )
    # C04 close-off: annual steps, first ice after the close-off age, steady conversion
    cr = one_cell(cold, acc)
    # CRYO-FIX-02 N07: the kernel's close-off age is Herron-Langway (temperature and
    # accumulation, 20 mm/yr = 0.02 m w.e.); the criterion (first ice in floor(t_c)+1,
    # steady conversion 20 mm/yr) is unchanged
    t_c = float(__import__("hexworld.cryo.firn", fromlist=["x"]).close_off_age_hl(cold, 0.02))
    st = cr.initial_state("cold_start")
    first, conv = None, []
    # the firn piston alone: the ice-surface rise feedback on the snowfall is switched off
    # (over 6 HL close-off ages it lowers the snowfall by ~3.5 %, not a firn property)
    from hexworld.cryo import model as _M

    rise0 = _M.SURFACE_RISE_SHARE
    _M.SURFACE_RISE_SHARE = 0.0
    try:
        for year in range(1, int(6 * t_c) + 1):
            before = st.ice_kg.sum()
            cr.advance(st, 1.0)
            d = st.ice_kg.sum() - before
            if d > 0 and first is None:
                first = year
            conv.append(d / AREA)
    finally:
        _M.SURFACE_RISE_SHARE = rise0
    steady = float(np.mean(conv[-20:]))
    exp = int(np.floor(t_c)) + 1
    rec(
        "C04",
        "PASS" if first == exp and abs(steady - 20.0) < 0.2 else "FAIL",
        f"T=-30C (close-off {t_c:.1f} yr), 20 mm/yr, {int(6 * t_c)} yr",
        f"first ice in year floor(t_c)+1 = {exp}; conversion -> 20 mm/yr",
        f"first ice year {first}; mean conversion last 20 yr {steady:.3f} mm/yr",
        abs((first or 0) - exp),
        "piston firn, HL close-off age; surface-rise snowfall feedback off for this check",
    )
    # C05 no reset of the age span
    from hexworld.cryo import firn as Fm

    F1, S1, _ice = Fm.step(1000.0, 50.0, 1000.0, 1.0, 1e6)
    rec(
        "C05",
        "PASS" if float(S1) == 51.0 and float(F1) == 2000.0 else "FAIL",
        "firn 1000 mm span 50 yr + 1000 mm new snow, no conversion",
        "old firn keeps its age; no reset to age 0",
        f"span {float(S1):.1f} yr, mass {float(F1)}",
    )
    # C06 densification without snowfall
    F, Sx, ice_t = 1000.0, 10.0, 0.0
    first6 = None
    horizon6 = int(t_c) + 50  # the HL close-off age of C04 plus a margin (was 400 yr)
    for y in range(1, horizon6 + 1):
        F, Sx, ice = Fm.step(F, Sx, 0.0, 1.0, t_c)
        ice_t += float(ice)
        if ice > 0 and first6 is None:
            first6 = y
    mt = float(F) + ice_t
    rec(
        "C06",
        "PASS" if abs(mt - 1000.0) < 1e-9 and first6 is not None else "FAIL",
        f"firn 1000 mm span 10, no snowfall / losses, {horizon6} yr (HL t_c {t_c:.0f} yr)",
        "mass conserved; close-off reached",
        f"mass {mt:.9f}; first conversion year {first6}",
        abs(mt - 1000.0),
    )
    # C07 standalone firn is no glacier
    cr = one_cell(cold, acc)
    st = cr.initial_state("cold_start")
    st.firn_kg[:, 0] = 2000.0 * AREA / 9.0
    st.span_yr[:, 0] = 10.0
    v = V.derive(cr, st)
    rec(
        "C07",
        "PASS" if v["body_fraction_cell"][0] == 0 and not v["bodies"] else "FAIL",
        "young firn 2000 mm w.e., ice 0, T=-30C",
        "standalone firn is not a glacier",
        f"body {v['body_fraction_cell'][0]}, standalone firn "
        f"{v['standalone_firn_fraction_cell'][0]:.3f}, forms {set(v['ice_form'].tolist())}",
    )
    # C08 dense ice, nothing happens
    cr = one_cell(cold, 0.0)
    st, _ = run(cr, 50, seed_m=np.array([100.0]))
    v = V.derive(cr, st)
    h = float(v["dense_ice_thickness_on_body_m"][0])
    rec(
        "C08",
        "PASS" if abs(h - 100.0) < 1e-9 and st.firn_kg.sum() == 0 else "FAIL",
        "seed 100 m, no snowfall / losses, 50 yr",
        "H = 100 m, mass constant",
        f"H {h:.9f} m",
        abs(h - 100.0),
    )
    # C09 firn on a mature glacier
    cr = one_cell(cold, acc)
    st, led = run(cr, 50, seed_m=np.array([100.0]))
    v = V.derive(cr, st)
    tot = per_m2(st.ice_kg) + per_m2(st.firn_kg)
    exp9 = 100.0 * RHO + led["snowfall_kg"] / AREA
    ok = abs(tot - exp9) < 1e-6 and v["firn_on_glacier_fraction_cell"][0] > 0
    ok = ok and abs(v["dense_ice_thickness_on_body_m"][0] - 100.0) < 1e-9
    rec(
        "C09",
        "PASS" if ok else "FAIL",
        "seed 100 m + 20 mm/yr, 50 yr",
        "ice+firn = seed + booked snowfall; H_dense excludes firn; firn on the body is a facies",
        f"ice+firn {tot:.6f} = {exp9:.6f} (snowfall {led['snowfall_kg'] / AREA:.1f} kg/m2, "
        f"reduced by the 9 m surface rise); H_dense "
        f"{v['dense_ice_thickness_on_body_m'][0]:.4f} m, H_body "
        f"{v['body_thickness_on_body_m'][0]:.4f} m",
        abs(tot - exp9),
    )
    # C10 seasonal snow melts
    t10 = [-10, -10, -10, -5, 0, 8, 12, 10, 4, -2, -8, -10]
    st, _ = run(one_cell(t10, 50.0), 100)
    rec(
        "C10",
        "PASS" if st.mass_kg() == 0 else "FAIL",
        "winter -10C, summer +12C, 600 mm/yr",
        "no perennial mass",
        f"firn+ice {st.mass_kg():.3e} kg",
    )
    # C11 snowfall = sublimation
    st, _ = run(one_cell(cold, 10.0, sub_month=10.0), 100)
    rec(
        "C11",
        "PASS" if st.mass_kg() == 0 else "FAIL",
        "T=-30C, snowfall = sublimation",
        "no gain",
        f"firn+ice {st.mass_kg():.3e} kg",
    )
    # C12 warm summers, seed: loss bounded, booked, no retreat
    t12 = [-15, -15, -10, -5, 2, 8, 10, 8, 2, -5, -10, -15]
    cr = one_cell(t12, 20.0)
    st, led = run(cr, 100, seed_m=np.array([100.0]))
    ok = st.ice_kg.min() >= 0 and led["relative_residual"] < 1e-9
    rec(
        "C12",
        "PASS" if ok else "FAIL",
        "seed 100 m, warm summers, 240 mm/yr, 100 yr",
        "loss bounded by the stock and booked; no retreat step",
        f"ice left {per_m2(st.ice_kg) / RHO:.2f} m; booked melt {led['ice_melt_kg'] / AREA:.0f} "
        f"kg/m2; residual {led['relative_residual']:.1e}",
    )
    # C13 two-cell flow
    cr = one_cell(cold, 0.0, n=2, edges=[(0, 1)], flow=True, step_years=10.0)
    st, led = run(cr, 10, seed_m=np.array([1000.0, 0.0]))
    dm = st.ice_kg.sum() - 1000.0 * RHO * AREA
    rec(
        "C13",
        "PASS" if abs(dm) <= 1e-9 * 1000 * RHO * AREA and st.ice_kg[1] > 0 else "FAIL",
        "2 cells, donor 1000 m, flat bed, T=-30C, no SMB, 10 yr",
        "ice mass conserved by flow (kg), receiver gains",
        f"dM {dm:+.3e} kg; receiver {st.ice_kg[1] / RHO / AREA:.2f} m",
        abs(dm),
    )
    rec(
        "C14",
        "NOT_APPLICABLE",
        "wind-drift donor / receiver",
        "conservation",
        "no snow redistribution by wind (quality flag wind_drift: not_implemented)",
    )
    # C15 same mass, body thickness on its own area
    cr = one_cell(cold, 0.0, n=2)
    st = cr.initial_state("cold_start", seed_thickness_m=np.array([500.0, 1.5]))
    v = V.derive(cr, st)
    rec_m = v["dense_ice_thickness_on_body_m"] * v["body_area_m2"] * RHO
    err = float(np.abs(rec_m - st.ice_kg).max() / st.ice_kg.max())
    rec(
        "C15",
        "PASS" if err < 1e-12 else "FAIL",
        "cell-mean ice 500 m and 1.5 m (small body fraction)",
        "H on the body support reconstructs the mass; no double division",
        f"f {v['body_fraction_cell'][0]:.3f} / {v['body_fraction_cell'][1]:.4f}; H_body "
        f"{v['dense_ice_thickness_on_body_m'][0]:.1f} / {v['dense_ice_thickness_on_body_m'][1]:.1f}"
        f" m; mass error {err:.1e}",
        err,
    )
    # C16 0.4 dry + 0.6 water units
    body, firn, snow, left = allocate_cover(
        np.array([0, 0]),
        np.array([0.4, 0.0]),
        np.array([100.0, 0.0]),
        1,
        (np.array([0.5]), np.zeros(1), np.zeros(1)),
    )
    rec(
        "C16",
        "PASS" if body[0] == 1.0 and abs(left[0] - 0.1) < 1e-12 else "FAIL",
        "hex of 0.4 dry + 0.6 water units, body 0.5 of the cell",
        "dry cover <= dry share; the rest reported (ice over water)",
        f"dry unit cover {body[0]}, unplaced {left[0]:.2f} of the cell",
    )
    # C17 tiny thickness: the stored layer keeps a sub-display value distinct from zero
    cr = one_cell(cold, 0.0)
    st = cr.initial_state("cold_start", seed_thickness_m=np.array([0.0004]))
    v = V.derive(cr, st)
    h32 = np.float32(v["body_thickness_on_body_m"][0] * v["body_fraction_cell"][0])
    rec(
        "C17",
        "PASS" if h32 > 0 and v["body_fraction_cell"][0] > 0 else "FAIL",
        "cell-mean ice 0.4 mm, stored as float32",
        "raw value kept, not mistaken for zero",
        f"stored cell mean {float(h32):.7f} m; body fraction {v['body_fraction_cell'][0]:.2e}",
        None,
        "display rounding in the hex panel is cosmetic; census uses raw floats",
    )
    # C18 melt-out mean climate, cold upper facets
    t18 = [-12, -12, -10, -6, 0, 5, 8, 6, 1, -5, -10, -12]
    cr = one_cell(t18, 60.0, sigma=900.0, step_years=10.0)
    st, _ = run(cr, 300)
    v = V.derive(cr, st)
    ok = (v["body_fraction_cell"][0] == 0) or (st.ice_kg[0] > 0)
    rec(
        "C18",
        "PASS" if ok else "FAIL",
        "melt-out unit mean, sub-cell spread 900 m, 720 mm/yr",
        "no body without mass; the cold facets may accumulate (actual)",
        f"ice {per_m2(st.ice_kg):.1f}, firn {per_m2(st.firn_kg):.1f} kg/m2; body "
        f"{v['body_fraction_cell'][0]:.3f}; standalone firn "
        f"{v['standalone_firn_fraction_cell'][0]:.3f}; potential "
        f"{v['accumulation_potential_fraction'][0]:.3f}",
    )
    # C19 facets carry the firn mass, the cell totals add up
    fsum = float(st.firn_kg.sum())
    vv = V.derive(cr, st)
    err19 = abs(vv["firn_mass_kg"].sum() - fsum) / max(fsum, 1.0)
    rec(
        "C19",
        "PASS" if err19 < 1e-12 else "FAIL",
        "facet firn vs the cell totals",
        "firn on the body + standalone firn = facet firn",
        f"relative error {err19:.1e}",
        err19,
    )
    # C20 restart from the saved layers
    lay = HexLayout(10, 8, 40.0, 0.0, 0.0)
    g = G.build(lay)
    n = g.n
    t = np.full((12, n), -20.0) - 12 * np.cos(np.linspace(0, 2 * np.pi, 12, False))[:, None]
    f = M.Forcing(
        t_m=t,
        p_m=np.full((12, n), 30.0),
        sub_m=np.zeros((12, n)),
        lat_deg=np.full(n, 70.0),
        sigma_m=np.full(n, 200.0),
        z_m=np.full(n, 800.0),
        land=np.ones(n, bool),
        ocean=np.zeros(n, bool),
        lake=np.zeros(n, bool),
        water_surface_m=np.zeros(n),
    )
    cr = M.Cryosphere(g, f, M.CryoParams(max_years=1.0), nbr=_hex_neighbours(lay))
    a = cr.initial_state("cold_start")
    cr.run(a, 1000.0)
    b = cr.initial_state("cold_start")
    cr.run(b, 500.0)
    saved = {
        "cryo_ice_mass_kg": b.ice_kg.copy(),
        "cryo_firn_facet_kg": b.firn_kg.astype(np.float32),
        "cryo_firn_facet_span_yr": b.span_yr.astype(np.float32),
    }
    summ = {"schema": CS.SCHEMA, "revision": cr.revision, "years": 500.0, "seed_kg": 0.0}
    c = CS.restore(cr, saved, summ)
    cr.run(c, 500.0)
    d20 = float(np.abs(c.ice_kg - a.ice_kg).max() / max(a.ice_kg.max(), 1.0))
    stale = False
    try:
        CS.restore(cr, saved, dict(summ, revision="other"))
    except CS.StaleCryosphereState:
        stale = True
    rec(
        "C20",
        "PASS" if d20 < 1e-5 and stale else "FAIL",
        "spin-up 500 yr, save (ice float64, firn float32), restore, 500 yr more",
        "continues the continuous run (float32 firn rounding only); stale state refused",
        f"max relative ice difference {d20:.1e}; stale revision refused {stale}",
        d20,
    )
    # C21 determinism
    st1, _ = run(one_cell(t12, 20.0), 300, seed_m=np.array([50.0]))
    st2, _ = run(one_cell(t12, 20.0), 300, seed_m=np.array([50.0]))
    same = np.array_equal(st1.ice_kg, st2.ice_kg) and np.array_equal(st1.firn_kg, st2.firn_kg)
    rec("C21", "PASS" if same else "FAIL", "same inputs twice", "identical arrays", str(same))
    # C22 seam and pole rows
    w, hh = 24, 12
    lat = np.repeat(np.linspace(85.0, -85.0, hh), w)
    lay = HexLayout(w, hh, 100.0, 0.0, 0.0)
    g = G.build(lay, lat, planet=True)
    n = g.n
    cols = np.tile(np.arange(w), hh)
    f = M.Forcing(
        t_m=np.full((12, n), -40.0),
        p_m=np.zeros((12, n)),
        sub_m=np.zeros((12, n)),
        lat_deg=lat,
        sigma_m=np.full(n, 100.0),
        z_m=np.full(n, 500.0),
        land=np.ones(n, bool),
        ocean=np.zeros(n, bool),
        lake=np.zeros(n, bool),
        water_surface_m=np.zeros(n),
    )
    cr = M.Cryosphere(g, f, M.CryoParams(max_years=1.0, step_years=50.0))
    seed = np.where((cols == 0) & (np.abs(lat) < 50), 2000.0, 0.0)
    st = cr.initial_state(seed_thickness_m=seed)
    m0 = st.ice_kg.sum()
    led22 = M.new_ledger(st)
    cr.run(st, 2000.0, led22)
    led22 = M.close_ledger(led22, st)
    crossed = float(st.ice_kg[cols == w - 1].sum())
    dust22 = led22.get("dust_removed_kg", 0.0)
    # no SMB: the only booked change is the dust rule at the spreading front
    dm22 = abs(st.ice_kg.sum() + dust22 - m0) / m0
    ok = g.validate() == [] and crossed > 0 and dm22 < 1e-12
    rec(
        "C22",
        "PASS" if ok else "FAIL",
        "planet 24x12, a 2 km band at the first column",
        "the seam is connected; nothing lost or duplicated; pole rows valid",
        f"ice crossed to the last column {crossed:.3e} kg; unbooked relative mass change "
        f"{dm22:.1e} (booked dust sink {dust22 / m0:.1e}); "
        f"geometry issues {g.validate()}",
        dm22,
    )
    # C23 / C24 / C25
    st_d, _ = run(one_cell(-20.0, 2.5, sub_month=10.0 / 12.0, step_years=10.0), 300)
    st_w, _ = run(one_cell(-20.0, 50.0, sub_month=10.0 / 12.0, step_years=10.0), 300)
    rec(
        "C23",
        "PASS" if st_d.mass_kg() < st_w.mass_kg() else "FAIL",
        "T=-20C, 30 vs 600 mm/yr, sublimation 10 mm/yr",
        "ice not from T alone",
        f"dry {per_m2(st_d.ice_kg) + per_m2(st_d.firn_kg):.0f} kg/m2, wet "
        f"{per_m2(st_w.ice_kg) + per_m2(st_w.firn_kg):.0f} kg/m2",
    )
    seas = list(-8 + 14 * np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False) - np.pi))
    vf = V.derive(one_cell(-8.0, 40.0), one_cell(-8.0, 40.0).initial_state("cold_start"))
    vc = V.derive(one_cell(seas, 40.0), one_cell(seas, 40.0).initial_state("cold_start"))
    mf, mc = vf["bare_melt_potential_mm_yr"][0], vc["bare_melt_potential_mm_yr"][0]
    rec(
        "C24",
        "PASS" if mc > mf else "FAIL",
        "T_mean -8C: flat vs +-14C seasonal cycle",
        "more melt with warm summers",
        f"melt potential {mf:.0f} vs {mc:.0f} mm/yr",
    )
    cr = one_cell(cold, 200.0 / 12.0)
    st, _ = run(cr, 30, seed_m=np.array([200.0]))
    v = V.derive(cr, st)
    ok = v["body_fraction_cell"][0] > 0 and v["firn_on_glacier_fraction_cell"][0] > 0
    rec(
        "C25",
        "PASS" if ok else "FAIL",
        "200 m ice under 200 mm/yr accumulation",
        "body present though firn covers it",
        f"body {v['body_fraction_cell'][0]:.2f}, firn "
        f"facies {v['firn_on_glacier_fraction_cell'][0]:.2f}, bare ice "
        f"{v['bare_ice_fraction_cell'][0]:.2f}",
    )
    # C26 NaN and zero area
    cr = one_cell(cold, acc)
    f = cr.f
    p = f.p_m.copy()
    p[2, 0] = np.nan
    nan_err = zero_err = None
    try:
        M.Cryosphere(
            cr.g,
            M.Forcing(
                f.t_m,
                p,
                f.sub_m,
                f.lat_deg,
                f.sigma_m,
                f.z_m,
                f.land,
                f.ocean,
                f.lake,
                f.water_surface_m,
            ),
            cr.p,
        )
    except S.ForcingError as e:
        nan_err = sorted(e.reasons)
    g0 = cr.g
    gz = G.CryoGeometry(
        g0.n, g0.i, g0.j, g0.length_m, g0.face_m, np.zeros(1), g0.seam, False, g0.spacing_m
    )
    try:
        M.Cryosphere(gz, f, cr.p)
    except S.ForcingError as e:
        zero_err = sorted(e.reasons)
    rec(
        "C26",
        "PASS" if nan_err and zero_err else "FAIL",
        "NaN precipitation; zero cell area",
        "explicit error, no silent substitution",
        f"NaN -> {nan_err}; zero area -> {zero_err}",
    )
    with open(out_csv, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(ROWS[0]))
        wr.writeheader()
        wr.writerows(ROWS)
    for r in ROWS:
        print(r["id"], r["status"], "|", r["measured"][:140])
    return ROWS


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "synthetic_unified.csv")
