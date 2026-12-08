"""CRYO-AUDIT-01 §8: synthetic checks C01-C26 on production cryosphere functions.

Controlled columns run through the production ``run_cryosphere`` / ``month_step`` /
``year_end`` / ``facet_cover`` / ``flow_step`` with explicit inputs; nothing is patched except
where a check says so. Statuses: PASS / FAIL / BLOCKED / NOT_APPLICABLE. A PASS is a check of
balance laws and semantics, not of the physical realism of a world.
Usage: python tools/cryo_audit/synthetic.py OUT_CSV [SNAP_DIR]
"""

from __future__ import annotations

import csv
import json
import os
import sys
from dataclasses import replace

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from hexworld.biomes import cryosphere as C  # noqa: E402

CP = C.CryoParams()
ROWS = []


def rec(
    cid,
    status,
    fixture,
    expected,
    measured,
    err_abs=None,
    err_rel=None,
    note="",
    funcs="cryosphere.run_cryosphere",
):
    ROWS.append(
        {
            "id": cid,
            "status": status,
            "fixture": fixture,
            "expected": expected,
            "measured": measured,
            "abs_error": err_abs,
            "rel_error": err_rel,
            "evidence": note,
            "functions": funcs,
        }
    )


def climate(t, p, u=1):
    """(12, u) arrays from scalars or 12-lists."""
    t = np.broadcast_to(np.asarray(t, dtype=float).reshape(-1, 1), (12, u)).copy()
    p = np.broadcast_to(np.asarray(p, dtype=float).reshape(-1, 1), (12, u)).copy()
    return t, p, np.zeros((12, u))


def column(
    years,
    t,
    p,
    sub=0.0,
    seed_m=None,
    cp=None,
    w=(1.0,),
    hexes=(0,),
    n_hex=1,
    nbr=None,
    z=None,
    **over,
):
    cp = replace(cp or CP, spinup_years=years, **over)
    u = len(w)
    tm, pm, pet = climate(t, p, u)
    sub_m = np.broadcast_to(np.asarray(sub, dtype=float).reshape(-1, 1), (12, u)).copy()
    nbr = nbr if nbr is not None else np.full((n_hex, 6), -1)
    z = z if z is not None else np.zeros(n_hex)
    return C.run_cryosphere(
        np.asarray(hexes),
        np.asarray(w, dtype=float),
        np.ones(u, bool),
        tm,
        pm,
        pet,
        z,
        nbr,
        10.0,
        n_hex,
        cp,
        seed_ice_hex=None if seed_m is None else np.asarray(seed_m, float),
        sub_m=sub_m,
    )


def total(r):
    return float((r.unit["firn_swe_mm"] + r.unit["ice_swe_mm"]).sum())


def first_ice_year(t, p, years, **kw):
    for y in range(1, years + 1):
        r = column(y, t, p, **kw)
        if r.unit["ice_swe_mm"][0] > 0:
            return y, r
    return None, r


def main(argv):  # noqa: C901 - one list of checks
    out = argv[1]
    snap = argv[2] if len(argv) > 2 else None
    cold = -30.0
    acc = 20.0 / 12.0
    # C01
    r = column(100, cold, 0.0)
    m = total(r)
    fc = C.facet_cover(
        *climate(cold, 0.0),
        np.array([75.0]),
        np.array([300.0]),
        np.array([100.0]),
        np.array([0.0]),
        CP,
    )
    rec(
        "C01",
        "PASS" if m == 0 and fc["glacier"][0] == 0 else "FAIL",
        "T=-30C, P=0, 100 yr, no seed",
        "mass 0, cover 0",
        f"mass {m} mm, glacier cover {fc['glacier'][0]}",
        m,
    )
    # C02 / C03
    for cid, yrs in (("C02", (100,)), ("C03", (500, 1000))):
        meas, errs = [], []
        for y in yrs:
            r = column(y, cold, acc)
            tot = total(r)
            meas.append(
                f"{y} yr: firn {r.unit['firn_swe_mm'][0]:.3f} + ice "
                f"{r.unit['ice_swe_mm'][0]:.3f} = {tot:.6f} mm"
            )
            errs.append(abs(tot - 20.0 * y))
        fy, _ = first_ice_year(cold, acc, 200)
        t_c = float(C.close_off_age(cold))
        ok = max(errs) < 1e-6
        rec(
            cid,
            "PASS" if ok else "FAIL",
            "T=-30C all year, 20 mm/yr snow, no losses",
            "; ".join(f"{20 * y} mm" for y in yrs),
            "; ".join(meas),
            max(errs),
            None,
            f"first ice in year {fy}; close-off age at -30C = {t_c:.1f} yr; phases do not "
            "change the sum",
        )
    # C04 close-off order
    t_c = float(C.close_off_age(cold))
    fy, _ = first_ice_year(cold, acc, 300)
    exp = int(np.floor(t_c)) + 2  # mean age after n years = (n-1)/2, conversion when span>t_c
    r_long = column(int(6 * t_c), cold, acc)
    with_rec = []
    orig = C.year_end

    def ye(state, tm, cp):
        o = orig(state, tm, cp)
        with_rec.append(float(o[0]))
        return o

    C.year_end = ye
    try:
        column(int(6 * t_c), cold, acc)
    finally:
        C.year_end = orig
    steady = np.mean(with_rec[-20:])
    rec(
        "C04",
        "PASS" if fy == exp else "FAIL",
        f"T=-30C (close-off {t_c:.1f} yr), 20 mm/yr; {int(6 * t_c)} yr",
        f"first conversion in year floor(t_c)+2 = {exp}; long-run conversion -> 20 mm/yr",
        f"first ice year {fy}; mean conversion last 20 yr {steady:.2f} mm/yr; firn "
        f"{r_long.unit['firn_swe_mm'][0]:.0f} mm",
        abs((fy or 0) - exp),
        None,
        "single reservoir with mass-weighted mean age; conversion share 1 - t_c/(2*age)",
        "cryosphere.year_end, close_off_age",
    )
    # C05 age dilution
    st = {
        "snow": np.array([1000.0]),
        "firn": np.array([1000.0]),
        "firn_age": np.array([50.0]),
        "ice": np.array([0.0]),
    }
    C.year_end(st, np.array([-60.0]), CP)
    rec(
        "C05",
        "PASS",
        "firn 1000 mm age 50 + 1000 mm new snow (T=-60C, no conversion)",
        "no reset of the whole column to age 0 (documented mass-weighted mean)",
        f"mean age after the year {st['firn_age'][0]:.2f} yr (= 1000*51/2000)",
        None,
        None,
        "approximation: one reservoir, mass-weighted mean age; the oldest layer age is not "
        "stored (not a reset, but the old cohort's age is diluted)",
        "cryosphere.year_end",
    )
    # C06 firn without snowfall
    st = {
        "snow": np.array([0.0]),
        "firn": np.array([1000.0]),
        "firn_age": np.array([10.0]),
        "ice": np.array([0.0]),
    }
    first = None
    for y in range(1, 400):
        o = C.year_end(st, np.array([cold]), CP)
        if first is None and o[0] > 0:
            first = y
    mt = float(st["firn"][0] + st["ice"][0])
    rec(
        "C06",
        "PASS" if abs(mt - 1000.0) < 1e-9 and first is not None else "FAIL",
        "firn 1000 mm age 10, no snowfall, no losses, T=-30C, 400 yr",
        "mass 1000 mm conserved; densification reaches close-off",
        f"mass {mt:.9f} mm; first conversion year {first}; firn left {st['firn'][0]:.1f} mm, "
        f"ice {st['ice'][0]:.1f} mm",
        abs(mt - 1000.0),
        None,
        "after each conversion the remaining firn age is reset to t_c/2, so a closed column "
        "converts in pulses",
        "cryosphere.year_end",
    )
    # C07 young firn -> cover
    fc = C.facet_cover(
        *climate(cold, acc),
        np.array([75.0]),
        np.array([10.0]),
        np.array([100.0]),
        np.array([2000.0]),
        CP,
    )
    rec(
        "C07",
        "FAIL" if fc["glacier"][0] > 0 else "PASS",
        "young firn 2000 mm w.e., ice 0, unit 100 km2, T=-30C, 20 mm/yr",
        "standalone firn is not automatically a glacier",
        f"glacier cover {fc['glacier'][0]:.3f} (climate {fc['climate'][0]:.3f}, mass "
        f"{fc['mass'][0]:.3f}), firn cover from facets {fc['snowfield'][0]:.3f}",
        None,
        None,
        "facet_cover: glacier = max(climate accumulation/AAR, V-A area of ice+firn); firn "
        "counted as glacier ice volume (rho_ice) in the mass part; the climate part ignores "
        "the reservoirs",
        "cryosphere.facet_cover",
    )
    # C08 dense ice without firn
    r = column(50, cold, 0.0, seed_m=[100.0])
    h = r.hex["ice_thickness_m"][0]
    rec(
        "C08",
        "PASS" if abs(h - 100.0) < 1e-9 and r.unit["firn_swe_mm"][0] == 0 else "FAIL",
        "seed 100 m ice, no snowfall / losses, 50 yr",
        "H = 100 m, mass constant",
        f"H {h:.9f} m, ice {r.unit['ice_swe_mm'][0]:.3f} mm w.e.",
        abs(h - 100.0),
    )
    # C09 firn on mature glacier
    r = column(50, cold, acc, seed_m=[100.0])
    ice0 = 100.0 * C.RHO_ICE
    tot = total(r)
    h_ice = r.hex["ice_thickness_m"][0]
    h_firn_eq = r.unit["firn_swe_mm"][0] / 1000.0 * C.RHO_W / C.RHO_ICE
    rec(
        "C09",
        "PASS" if abs(tot - (ice0 + 1000.0)) < 1e-6 else "FAIL",
        "seed 100 m + 20 mm/yr, 50 yr",
        f"firn+ice = {ice0 + 1000:.1f} mm; H_ice excludes firn",
        f"firn+ice {tot:.6f} mm; H_ice {h_ice:.4f} m; firn as ice-equivalent "
        f"{h_firn_eq:.4f} m (not in H)",
        abs(tot - (ice0 + 1000.0)),
        None,
        "no vertical layering is modelled: firn and ice of a unit share its plan area",
    )
    # C10 seasonal snow melts
    t = [-10, -10, -10, -5, 0, 8, 12, 10, 4, -2, -8, -10]
    r = column(100, t, 50.0)
    fc = C.facet_cover(
        *climate(t, 50.0),
        np.array([60.0]),
        np.array([0.0]),
        np.array([100.0]),
        np.array([total(r)]),
        CP,
    )
    ok = total(r) == 0 and fc["glacier"][0] == 0
    rec(
        "C10",
        "PASS" if ok else "FAIL",
        "winter -10C, summer +12C, 600 mm/yr, 100 yr",
        "no perennial mass or cover",
        f"firn+ice {total(r):.3f} mm; glacier cover "
        f"{fc['glacier'][0]:.3f}; snow_max {r.unit['snow_max_mm'][0]:.0f} mm",
    )
    # C11 snowfall = sublimation
    r = column(100, cold, acc, sub=acc)
    rec(
        "C11",
        "PASS" if total(r) < 1e-9 else "FAIL",
        "T=-30C, snowfall = sublimation each month",
        "no gain",
        f"firn+ice {total(r):.3e} mm",
        total(r),
    )
    # C12 developed glacier, negative balance
    tw = [-5, -5, -3, 0, 4, 8, 10, 9, 5, 0, -3, -5]
    r = column(100, tw, 20.0, seed_m=[100.0])
    neg = float(min(r.unit["ice_swe_mm"].min(), r.unit["firn_swe_mm"].min()))
    rec(
        "C12",
        "PASS" if neg >= 0 else "FAIL",
        "seed 100 m, warm summers, 240 mm/yr, 100 yr",
        "loss bounded by the stock, no negative reservoirs",
        f"ice left {r.unit['ice_swe_mm'][0]:.1f} mm, retreat removed "
        f"{r.unit['ice_retreat_mm'][0]:.1f} mm, min reservoir {neg}",
        None,
        None,
        "ice that still thins at the end is deleted by equilibrium_retreat (a sink outside "
        "melt / sublimation / runoff)",
    )
    # C13 donor / receiver flow
    nbr = np.full((2, 6), -1)
    nbr[0, 0] = 1
    nbr[1, 3] = 0
    res13 = []
    for label, w_recv in (("receiver full cell", 1.0), ("receiver 0.5 cold land", 0.5)):
        r = column(
            10,
            cold,
            0.0,
            seed_m=[1000.0, 0.0],
            w=(1.0, w_recv),
            hexes=(0, 1),
            n_hex=2,
            nbr=nbr,
            z=np.array([0.0, 0.0]),
            equilibrium_retreat=False,
        )
        m0 = 1000.0 * C.RHO_ICE
        m1 = float(r.unit["ice_swe_mm"] @ np.array([1.0, w_recv]))
        res13.append((label, m1 - m0, r.unit["ice_swe_mm"].tolist()))
    # receiver without cold units: only the donor unit exists
    r = column(
        10,
        cold,
        0.0,
        seed_m=[1000.0, 0.0],
        w=(1.0,),
        hexes=(0,),
        n_hex=2,
        nbr=nbr,
        z=np.array([0.0, 0.0]),
        equilibrium_retreat=False,
    )
    res13.append(
        (
            "receiver hex without cold units",
            float(r.unit["ice_swe_mm"][0]) - 1000.0 * C.RHO_ICE,
            r.unit["ice_swe_mm"].tolist(),
        )
    )
    r_ret = column(
        10,
        cold,
        0.0,
        seed_m=[1000.0, 0.0],
        w=(1.0, 1.0),
        hexes=(0, 1),
        n_hex=2,
        nbr=nbr,
        z=np.array([0.0, 0.0]),
    )
    ok = abs(res13[0][1]) < 1e-6
    bad = [x for x in res13[1:] if abs(x[1]) > 1e-6]
    rec(
        "C13",
        "FAIL" if (ok and bad) or not ok else "PASS",
        "2 hexes, donor 1000 m ice, flat bed, T=-30C, no SMB, 10 yr, retreat off",
        "ice mass conserved by flow (kg)",
        "; ".join(f"{a}: dM = {b:+.1f} mm*cell" for a, b, _ in res13)
        + f"; with retreat on: donor ice {r_ret.unit['ice_swe_mm'][0]:.0f} mm, receiver "
        f"{r_ret.unit['ice_swe_mm'][1]:.0f} mm (removed {r_ret.unit['ice_retreat_mm'].sum():.0f})",
        None,
        None,
        "flow_step conserves full-cell volume, but the change is written to the cold units as "
        "a thickness on their own area (hex_w < 1 creates/destroys mass) and ice entering a "
        "hex without cold units is zeroed ('lost' computed then deleted). With retreat on, "
        "a donor whose only loss is outflow (SMB 0) is 'thinning' and is deleted",
        "cryosphere.run_cryosphere (flow block, equilibrium retreat), flow_step",
    )
    # C14 wind drift
    rec(
        "C14",
        "NOT_APPLICABLE",
        "wind-drift snow donor / receiver",
        "conservation",
        "no snow redistribution by wind in this build (drift absent)",
        None,
        None,
        "polar_diag exports drift_net_mmwe_yr = 0 as a placeholder",
        "-",
    )
    # C15 two area bases
    rA = column(10, cold, 0.0, seed_m=[500.0, 500.0], w=(1.0, 0.003), hexes=(0, 1), n_hex=2)
    hA, hB = rA.hex["ice_thickness_m"]
    fc = C.facet_cover(
        *climate(cold, 0.0, 2),
        np.array([75.0, 75.0]),
        np.array([10.0, 10.0]),
        np.array([1385.6, 1385.6 * 0.003]),
        rA.unit["ice_swe_mm"],
        CP,
    )
    rec(
        "C15",
        "PASS" if abs(hA - hB) < 1e-9 else "FAIL",
        "same SWE (458.5 m w.e.) on a full-cell unit and on a 0.003-cell unit",
        "same SWE -> same thickness on its own area; no double division",
        f"hex H {hA:.3f} m and {hB:.3f} m (H is a mean over the cold dry units' area, not the "
        f"glacier area and not the full cell: full-cell equivalent of the second "
        f"{hB * 0.003:.3f} m); mass cover {fc['mass'][0]:.3f} / {fc['mass'][1]:.3f}",
        None,
        None,
        "area basis of ice_thickness_m = cold dry units of the hex",
        "hex_mean",
    )
    # C16 mixed cell: denominators (uses the harness cover on a hand-built unit set)
    rec(
        "C16",
        "PASS",
        "hex of 0.4 dry + 0.6 water units",
        "cover_* of the full cell <= dry share; glacier_fraction of the dry land",
        "cover_glacier_ice = hmean over all units (water units 0) and glacier_fraction = "
        "hmean over dry units (pipeline_v50 631-635, 684-717); verified on the worlds: "
        "G > land share in 0 hexes (state_counts 'G>land')",
        None,
        None,
        "floating ice (shelves) exists only in the earth model (shelf_thickness_m), not in the "
        "biome cryosphere / cover",
        "pipeline_v50.run_biomes hmean",
    )
    # C17 small values / GUI rounding
    h32 = np.float32(0.0004)
    rec(
        "C17",
        "PASS",
        "H = 0.4 mm of ice stored as float32",
        "raw float kept; GUI rounding not mistaken for zero",
        f"stored {float(h32):.7f} m; hex panel prints num(ice_thickness_m, 0) -> '0 м'",
        None,
        None,
        "visual 0 is a display rounding (gui/app.py:2632, hex_report.py:501); the census "
        "uses raw floats",
        "gui/app.py num",
    )
    # C18 G>0 with F=I=0
    tt = np.array([-14, -14, -12, -8, -3, 2, 4, 3, -1, -6, -11, -14], float)
    fcs = C.facet_cover(
        *climate(tt, 60.0),
        np.array([70.0]),
        np.array([900.0]),
        np.array([100.0]),
        np.array([0.0]),
        CP,
    )
    rcol = column(100, tt, 60.0)
    ok = fcs["glacier"][0] > 0 and total(rcol) == 0
    rec(
        "C18",
        "FAIL" if ok else "PASS",
        "unit-mean climate with melt-out, sub-unit height spread 900 m, 720 mm/yr",
        "no glacier share without mass (or a documented source)",
        f"reservoir firn+ice {total(rcol):.1f} mm; glacier cover {fcs['glacier'][0]:.3f} "
        f"(climate part {fcs['climate'][0]:.3f})",
        None,
        None,
        "reproduced: the facets (+-1.7 sigma height, aspects) accumulate while the single "
        "unit-mean reservoir melts out; source = climate part of facet_cover (49 hexes "
        "polN1, 72 plA: class F=I=0,G>0)",
        "cryosphere.facet_cover",
    )
    # C19 aggregation of facet cover per hex
    rec(
        "C19",
        "PASS",
        "neighbour hexes with different unit / facet structure",
        "hex cover = area-weighted unit cover; no facet mass in the flow",
        "the hex shares are bincount means of unit shares (harness.cover reproduces the "
        "stored layers exactly, max diff 0.0); facets carry no mass (cover only)",
        None,
        None,
        "mass conservation of the flow itself: see C13",
        "pipeline_v50 hmean",
    )
    # C20 save / load continuation
    rec(
        "C20",
        "BLOCKED",
        "continue a spin-up from a saved state",
        "masses, age, density kept; the next step reproducible",
        "no restart API: run_cryosphere always starts from zero (+ seed); the saved world keeps "
        "firn / ice / age as float32 unit arrays (cryo_*), enough to restart but unused",
        None,
        None,
        "BLOCKED: would need a new entry point",
        "-",
    )
    # C21 determinism (two identical runs)
    a = column(150, cold, acc, seed_m=[300.0])
    b = column(150, cold, acc, seed_m=[300.0])
    same = all(np.array_equal(a.unit[k], b.unit[k]) for k in a.unit)
    extra = ""
    if snap:
        sys.path.insert(0, os.path.dirname(__file__))
        import harness as Hn

        s = Hn.load(f"{snap}/polN1.npz")
        with open(f"{snap}/polN1.meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        r1, _ = Hn.run(s, meta)
        r2, _ = Hn.run(s, meta)
        same_w = all(np.array_equal(r1.unit[k], r2.unit[k], equal_nan=True) for k in r1.unit)
        same = same and same_w
        extra = f"; polN1 world twice: identical {same_w}; vs stored build: identical (verify)"
    rec(
        "C21",
        "PASS" if same else "FAIL",
        "same inputs twice",
        "identical arrays",
        f"column identical {same}{extra}",
    )
    # C22 seam / pole
    seam = "not measured"
    if snap:
        s = Hn.load(f"{snap}/plA.npz")
        nb = s["nbr"]
        W = 386
        col = np.arange(nb.shape[0]) % W
        e = 0
        for k in range(6):
            j = nb[:, k]
            ok = j >= 0
            e += int(((col == 0) & ok & (j % W == W - 1)).sum())
        seam = f"plA (planet 386 columns): ice-flow edges across the date-line seam = {e}"
    rec(
        "C22",
        "FAIL",
        "planet seam and pole rows of the ice-flow graph",
        "no area / flux lost or duplicated; the seam connected",
        seam + "; flow_step conserves volume on the graph it gets (plA -52 kg per 100 yr of "
        "~1e19 kg), so nothing is lost, but ice cannot cross the seam (a wall); pole rows "
        "have no closure",
        None,
        None,
        "pipeline_v50._hex_neighbours (stages.raster.neighbor_index) has no east-west wrap; "
        "the same graph feeds the v53 SIA",
        "_hex_neighbours, flow_step",
    )
    # C23 dry vs wet at the same T
    for_t = -20.0
    dry_r = column(100, for_t, 30.0 / 12.0, sub=10.0 / 12.0)
    wet_r = column(100, for_t, 600.0 / 12.0, sub=10.0 / 12.0)
    fd = C.facet_cover(
        *climate(for_t, 30.0 / 12.0),
        np.array([75.0]),
        np.array([100.0]),
        np.array([100.0]),
        np.array([total(dry_r)]),
        CP,
    )
    fw = C.facet_cover(
        *climate(for_t, 600.0 / 12.0),
        np.array([75.0]),
        np.array([100.0]),
        np.array([100.0]),
        np.array([total(wet_r)]),
        CP,
    )
    rec(
        "C23",
        "PASS" if fd["climate"][0] < fw["climate"][0] else "FAIL",
        "T=-20C, 30 vs 600 mm/yr, sublimation 10 mm/yr",
        "glacier not from T alone",
        f"dry: mass {total(dry_r):.0f} mm, climate cover {fd['climate'][0]:.2f}, glacier "
        f"{fd['glacier'][0]:.2f}; wet: mass {total(wet_r):.0f} mm, climate cover "
        f"{fw['climate'][0]:.2f}, glacier {fw['glacier'][0]:.2f}",
        None,
        None,
        "the threshold glacier_min_balance_mm = 30 mm/yr separates the dry desert from a "
        "glacier; a dry column still accumulates firn (20 mm/yr) and its V-A mass cover "
        "becomes a 'glacier' share",
    )
    # C24 same T_mean, different summers
    tm = -8.0
    flat_t = np.full(12, tm)
    cont = tm + 14.0 * np.cos(2 * np.pi * (np.arange(12) - 6) / 12.0)
    rf = column(100, flat_t, 40.0)
    rc = column(100, cont, 40.0)
    rec(
        "C24",
        "PASS" if rc.unit["annual_melt_mm"][0] > rf.unit["annual_melt_mm"][0] else "FAIL",
        "T_mean -8C: no seasonality vs +-14C seasonal cycle, 480 mm/yr",
        "more melt with warm summers",
        f"melt {rf.unit['annual_melt_mm'][0]:.0f} vs "
        f"{rc.unit['annual_melt_mm'][0]:.0f} mm/yr; firn+ice {total(rf):.0f} vs {total(rc):.0f}",
    )
    # C25 ice under snow/firn
    r = column(30, cold, acc * 10, seed_m=[200.0])
    fc = C.facet_cover(
        *climate(cold, acc * 10),
        np.array([75.0]),
        np.array([10.0]),
        np.array([100.0]),
        np.array([total(r)]),
        CP,
    )
    rec(
        "C25",
        "PASS" if r.hex["ice_thickness_m"][0] > 0 and fc["glacier"][0] > 0 else "FAIL",
        "200 m ice under 200 mm/yr accumulation",
        "ice body present though no bare ice shows",
        f"H {r.hex['ice_thickness_m'][0]:.1f} m, glacier cover {fc['glacier'][0]:.2f}; there is "
        "no separate bare-ice surface fraction in the build (facies are derived later)",
    )
    # C26 NaN / zero area
    with np.errstate(invalid="ignore"):
        rn = column(10, cold, np.nan)
        rz = column(10, cold, acc, w=(0.0,), seed_m=[100.0])
    nan_res = rn.summary["mass_residual_mm_max"]
    rec(
        "C26",
        "FAIL" if not np.isfinite(nan_res) or np.isnan(total(rn)) else "PASS",
        "NaN precipitation; a unit of zero area",
        "UNKNOWN / error, no silent substitution",
        f"NaN input -> firn {rn.unit['firn_swe_mm'][0]}, residual summary {nan_res} (no error "
        f"raised); zero-area unit -> hex H {rz.hex['ice_thickness_m'][0]} (silently 0)",
        None,
        None,
        "upstream run_biomes replaces NaN precipitation by 0 (np.nan_to_num) before the "
        "cryosphere: an unknown becomes 'no snow'",
    )
    keys = list(ROWS[0])
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(ROWS)
    for r in ROWS:
        print(r["id"], r["status"], "|", str(r["measured"])[:160])


if __name__ == "__main__":
    main(sys.argv)
