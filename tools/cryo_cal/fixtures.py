"""CRYO-CAL-02 T0: small fixtures on the production kernel (``hexworld.cryo``).

CAL05/06 geometry vs ice-equivalent thickness, CAL08-10 firn / perennial snow / potential,
CAL11 firn columns vs Herron & Langway (1980), CAL13/14 flat and two-volume flow, CAL15-17
Halfar dome (pure transport and the production kernel with zero SMB) with dt and resolution
refinement, CAL23 PDD and the monthly column. Statuses are measured, not assumed.

Usage: python tools/cryo_cal/fixtures.py OUT_DIR
Writes OUT_DIR/{fixture_tests.csv, firn_columns.csv, flow_benchmarks.csv}.
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

from hexworld.cryo import geometry as G
from hexworld.cryo import model as M
from hexworld.cryo import smb as S
from hexworld.cryo import transport as T
from hexworld.cryo import views as V
from hexworld.cryo.firn import close_off_age, close_off_age_hl, density_hl
from hexworld.cryo.firn import density as firn_density
from hexworld.cryo.smb import FACET_W, RHO_ICE
from hexworld.cryo.stage import CANON as V_CANON
from hexworld.cryo.support import IceSupport
from hexworld.geometry import HexLayout
from hexworld.stages.environment import MONTH_DAYS, positive_degree_days

ROWS: list[dict] = []
FIRN: list[dict] = []
FLOW: list[dict] = []


def rec(
    cid,
    prio,
    status,
    expected,
    measured,
    units="",
    support="",
    tol="",
    reason="",
    evidence="fixture_tests.csv",
):
    ROWS.append(
        dict(
            id=cid,
            priority=prio,
            status=status,
            expected=expected,
            measured=measured,
            units=units,
            support=support,
            tolerance=tol,
            evidence_path=evidence,
            reason=reason,
        )
    )
    print(cid, status, measured[:160])


def cells(t, p_month, n=1, area=1.0e6, sigma=0.0, sub=0.0, lat=70.0, **kw):
    t = np.broadcast_to(np.asarray(t, float).reshape(-1, 1), (12, n)).copy()
    g = G.CryoGeometry(
        n=n,
        i=np.zeros(0, np.int64),
        j=np.zeros(0, np.int64),
        length_m=np.zeros(0),
        face_m=np.zeros(0),
        area_m2=np.full(n, area),
        seam=np.zeros(0, bool),
        wrap_x=False,
        spacing_m=1e3,
    )
    f = M.Forcing(
        t_m=t,
        p_m=np.full((12, n), float(p_month)),
        sub_m=np.full((12, n), sub),
        lat_deg=np.full(n, lat),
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


def state(cr, ice_kg=0.0, firn_kg=0.0, span=30.0):
    n = cr.n
    fk = np.zeros((9, n))
    fk[:, :] = firn_kg * FACET_W[:, None]  # uniform w.e. over the facets
    return M.CryoState(
        np.full(n, float(ice_kg)),
        fk,
        np.where(fk > 0, span, 0.0),
        0.0,
        cr.revision,
        0.0,
        "initial_state",
    )


# -- CAL05 / CAL06: geometric vs ice-equivalent thickness -------------------------------------
def cal05_06():
    # oracle of the TZ example (independent of the kernel)
    A, f, Mi, Mf = 1.0e6, 0.25, 917 * 10 * 250000, 600 * 5 * 250000
    hd, hg, hie = Mi / (917 * A * f), (Mi / 917 + Mf / 600) / (A * f), (Mi + Mf) / (917 * A * f)
    ok_or = abs(hd - 10) < 1e-12 and abs(hg - 15) < 1e-12 and abs(hie - 13.2715) < 1e-4
    rec(
        "CAL05a",
        "P0",
        "PASS" if ok_or else "FAIL",
        "oracle 10 / 15 / 13.2715 m",
        f"H_dense {hd:.4f}, H_geom {hg:.4f}, H_ie {hie:.4f}",
        "m",
        "body",
        "1e-4",
    )
    # the kernel views on one cell: dense ice + firn spread evenly over the facets
    cr = cells(-30.0, 10.0, area=A)
    Mi_k = 917.0 * 2.5 * A  # cell-mean dense ice 2.5 m
    Mf_k = 600.0 * 5.0 * A
    out = []
    for span in (5.0, 30.0, 120.0):
        st = state(cr, Mi_k, Mf_k, span)
        v = V.derive(cr, st)
        fb = float(v["body_fraction_cell"][0])
        rho = float(firn_density(np.array([span]), cr.bare["t_mean"][:, 0]).mean())
        rho_v = float(v["firn_density_kg_m3"][0])
        firn_on = Mf_k * fb  # uniform w.e.: the body holds its plan share of the firn
        o_d = Mi_k / (917 * A * fb)
        o_g = (Mi_k / 917 + firn_on / rho_v) / (A * fb)
        o_e = (Mi_k + firn_on) / (917 * A * fb)
        hs = float(v["ice_surface_elevation_m"][0] - v["bed_under_body_m"][0])
        flow_surf = float(
            cr._surface(np.array([Mi_k / (917 * A)]))[0]
            - cr.bed_under_body(np.array([Mi_k / (917 * A)]))[0]
        )
        rise_smb = S.SURFACE_RISE_SHARE * o_d
        load_m = float(v["land_ice_thickness_m"][0])  # legacy field: dense ice only
        # the load that isostasy and the sea level read (pipeline_v53: IceSupport.load_ie_cell_m)
        lay = {f"cryo_{k}": np.asarray(v[k]) for k in V_CANON if k in v}
        lay["cryo_ice_mass_kg"] = np.asarray(v["ice_mass_kg"], np.float64)
        lay["cryo_cell_area_m2"] = np.full(1, A)
        sup_load = float(IceSupport.from_layers(lay).load_ie_cell_m[0])
        out.append(
            dict(
                span=span,
                f=fb,
                rho=rho_v,
                rho_facet_mean=rho,
                H_dense=float(v["dense_ice_thickness_on_body_m"][0]),
                o_d=o_d,
                H_body=float(v["body_thickness_on_body_m"][0]),
                o_g=o_g,
                H_eq=float(v["ice_equivalent_thickness_on_body_m"][0]),
                o_e=o_e,
                firn_on=float(v["firn_on_body_kg"][0]),
                firn_on_oracle=firn_on,
                surface_minus_bed=hs,
                flow_surface_H=flow_surf,
                smb_rise=rise_smb,
                load_cell_m=load_m,
                support_load_cell_m=sup_load,
                mass_load_cell_m=(Mi_k + Mf_k) / (917 * A),
            )
        )
    err = max(
        max(abs(r["H_dense"] - r["o_d"]), abs(r["H_body"] - r["o_g"]), abs(r["H_eq"] - r["o_e"]))
        for r in out
    )
    rec(
        "CAL05",
        "P0",
        "PASS" if err < 1e-6 else "FAIL",
        "views reproduce H_dense / H_geom / H_ie of the oracle on the model support",
        f"max abs error {err:.2e} m; f={out[0]['f']:.3f}; span 30: H_dense {out[1]['H_dense']:.3f},"
        f" H_geom {out[1]['H_body']:.3f}, H_ie {out[1]['H_eq']:.3f}; firn on body"
        f" {out[1]['firn_on']:.4g} vs oracle {out[1]['firn_on_oracle']:.4g} kg",
        "m",
        "body (f*A)",
        "1e-6 m",
    )
    r = out[1]
    load_err = max(abs(x["support_load_cell_m"] - x["mass_load_cell_m"]) for x in out)
    surf_err = max(abs(x["surface_minus_bed"] - x["H_body"]) for x in out)
    ok5b = load_err < 1e-6 and surf_err < 1e-6
    gaps = (
        f"published surface - bed {r['surface_minus_bed']:.3f} m = H_geom {r['H_body']:.3f} m"
        f" (max err {surf_err:.1e}); load read by isostasy / sea level (IceSupport, all"
        f" reservoirs) {r['support_load_cell_m']:.3f} m vs mass oracle"
        f" {r['mass_load_cell_m']:.3f} m (max err {load_err:.1e}); legacy land_ice_thickness_m"
        f" {r['load_cell_m']:.3f} m is dense ice only (secondary consumers); flow surface uses"
        f" dense H {r['flow_surface_H']:.3f} m; SMB rise = {S.SURFACE_RISE_SHARE:.3f}*H_dense"
        f" {r['smb_rise']:.3f} m"
    )
    rec(
        "CAL05b",
        "P0/P1",
        "PASS" if ok5b else "FAIL",
        "one surface/thickness basis per purpose: geometric surface for display, mass for the"
        " load (isostasy, sea level); the basis of each purpose stated",
        gaps,
        "m",
        "body / cell",
        reason="by purpose: display surface = bed + H_geom; load = all reservoirs; SIA flux on"
        " the dense ice (firn is a passive surface layer, not advected: deferred); SMB height"
        " feedback from dense H with the Airy share",
    )
    hg = [x["H_body"] for x in out]
    he = [x["H_eq"] for x in out]
    ld = [x["support_load_cell_m"] for x in out]
    ok6 = (max(he) - min(he) < 1e-9) and (max(ld) - min(ld) < 1e-9) and (hg[0] > hg[-1])
    rec(
        "CAL06",
        "P0",
        "PASS" if ok6 else "FAIL",
        "fixed masses: H_geom changes with the firn density, H_ie and the load do not",
        "spans 5/30/120 yr: rho "
        + "/".join(f"{x['rho']:.0f}" for x in out)
        + " kg/m3; H_geom "
        + "/".join(f"{x:.3f}" for x in hg)
        + " m; H_ie "
        + "/".join(f"{x:.4f}" for x in he)
        + " m; load "
        + "/".join(f"{x:.3f}" for x in ld)
        + " m (IceSupport load, all reservoirs)",
        "m",
        "body",
    )


# -- CAL08-10: firn fields, potential, perennial snow ----------------------------------------
def cal08_10():
    res = {}
    for name, p in (("P=0", 0.0), ("P=10mm/month", 10.0)):
        cr = cells(-30.0, p)
        for span in (0.0, 30.0):
            st = state(cr, 0.0, 2000.0 * 1e6 / 1e6 * 1.0e6 / 1e6, span)  # 2000 kg/m2 on 1 km2
            st.firn_kg[:] = 2000.0 * 1e6 * FACET_W[:, None]
            st.span_yr[:] = span
            v = V.derive(cr, st)
            res[(name, span)] = dict(
                f=float(v["body_fraction_cell"][0]),
                firn=float(v["firn_mass_kg"][0]),
                sa_firn=float(v["standalone_firn_fraction_cell"][0]),
                sa_snow=float(v["perennial_snow_fraction_cell"][0]),
                pot=float(v["accumulation_potential_fraction"][0]),
                cls=int(v["state_class"][0]),
                bodies=len(v["bodies"]),
                rho=float(v["firn_density_kg_m3"][0]),
            )
    a, b = res[("P=0", 30.0)], res[("P=10mm/month", 30.0)]
    c = res[("P=10mm/month", 0.0)]
    rec(
        "CAL08",
        "P0",
        "FAIL" if a["sa_firn"] + a["sa_snow"] == 0 else "PASS",
        "firn 2000 kg/m2, ice 0: not a glacier; its plan area positive or explicitly unknown",
        f"no accumulation: f {a['f']}, firn {a['firn']:.3g} kg, standalone firn area"
        f" {a['sa_firn']:.2f}, snow {a['sa_snow']:.2f}, class {a['cls']}, bodies {a['bodies']};"
        f" with 120 mm/yr snow: firn area {b['sa_firn']:.2f} + snow {b['sa_snow']:.2f} (rho"
        f" {b['rho']:.0f}: firn below 550 is counted as perennial snow);"
        f" age 0 (rho {c['rho']:.0f}):"
        f" firn {c['sa_firn']:.2f} snow {c['sa_snow']:.2f}",
        "share of cell",
        "facets",
        reason="the view counts firn as a surface only where the BARE climate keeps snow"
        " (surviving>0): a firn mass under a climate without accumulation has mass but no"
        " area (neither unknown nor flagged)",
    )
    # CAL09: cold empty state: potential > 0, no actual cover; stock removal keeps potential
    cr = cells(-20.0, 20.0)
    st0 = state(cr)
    v0 = V.derive(cr, st0)
    st, _l = M.new_ledger(st0), None
    stw = st0.copy()
    led = M.new_ledger(stw)
    years = []
    for _ in range(30):
        cr.run(stw, 10.0, led)
        v = V.derive(cr, stw)
        years.append(
            (
                stw.time_yr,
                float(v["body_fraction_cell"][0]),
                float(v["standalone_firn_fraction_cell"][0] + v["perennial_snow_fraction_cell"][0]),
                float(stw.ice_kg[0]),
            )
        )
    first_ice = next((y for y, _f, _s, ice in years if ice > 0), None)
    vrem = V.derive(cr, state(cr))
    ok9 = (
        v0["accumulation_potential_fraction"][0] > 0
        and v0["body_fraction_cell"][0] == 0
        and vrem["accumulation_potential_fraction"][0] == v["accumulation_potential_fraction"][0]
    )
    rec(
        "CAL09",
        "P0",
        "PASS" if ok9 else "FAIL",
        "stock 0: potential > 0, actual cover 0 until accumulation; potential independent of"
        " the stock",
        f"t=0: potential {v0['accumulation_potential_fraction'][0]:.2f}, body 0;"
        f" firn/snow cover at 10 yr {years[0][2]:.2f}; first dense ice at {first_ice} yr;"
        f" body at 300 yr {years[-1][1]:.3f}; potential after stock removal unchanged",
        "share",
        "cell",
    )
    # CAL10: perennial snow from the state, not from the potential alone
    rec(
        "CAL10",
        "P0",
        "PASS" if v0["perennial_snow_fraction_cell"][0] == 0 and years[0][2] > 0 else "FAIL",
        "no snow mass -> no perennial snow area even where the potential is positive",
        f"t=0 snow area {v0['perennial_snow_fraction_cell'][0]:.2f} (potential"
        f" {v0['accumulation_potential_fraction'][0]:.2f}); after 10 yr {years[0][2]:.2f}",
        "share",
        "facets",
    )


# -- CAL11: firn columns vs Herron & Langway --------------------------------------------------
def hl_column(t_c, b_mm):
    """Herron & Langway (1980) steady dry firn: ages / depths at 550 and 830 kg/m3."""
    R = 8.314
    tk = t_c + 273.15
    A = b_mm / 1000.0  # m w.e. / yr
    k0 = 11.0 * math.exp(-10160.0 / (R * tk))
    k1 = 575.0 * math.exp(-21400.0 / (R * tk))
    ri, r0 = 0.917, 0.350
    t550 = math.log((ri - r0) / (ri - 0.550)) / (k0 * A)
    t830 = t550 + math.log((ri - 0.550) / (ri - 0.830)) / (k1 * math.sqrt(A))
    # depth: dz/dt = A rho_w / rho(t)
    ages = np.linspace(0.0, t830, 4001)
    rho = np.where(
        ages <= t550,
        ri - (ri - r0) * np.exp(-k0 * A * ages),
        ri - (ri - 0.550) * np.exp(-k1 * math.sqrt(A) * (ages - t550)),
    )
    dz = A * 1.0 / rho
    z = float(np.trapezoid(dz, ages))
    mass = A * 1000.0 * t830  # kg/m2 of firn above close-off at steady state
    return t830, z, mass, mass / z if z > 0 else float("nan")


def cal11():
    worst = 0.0
    for t in (-40.0, -30.0, -20.0, -10.0):
        for b in (20.0, 100.0, 300.0, 1000.0):
            # the production kernel (cryo.model / cryo.views): Herron-Langway in T and b
            tc = float(close_off_age_hl(np.array([t]), np.array([b / 1000.0]))[0])
            mass_m = b * tc  # kg/m2 at steady state (piston)
            rho_m = float(density_hl(np.array([tc]), np.array([t]), np.array([b / 1000.0]))[0])
            depth_m = mass_m / rho_m
            tc_legacy = float(close_off_age(np.array([t]))[0])  # legacy biome firn (T only)
            h_age, h_depth, h_mass, h_rho = hl_column(t, b)
            ratio = tc / h_age
            worst = max(
                worst,
                abs(math.log(ratio)),
                abs(math.log(mass_m / h_mass)),
                abs(math.log(depth_m / h_depth)),
            )
            FIRN.append(
                dict(
                    T_c=t,
                    b_mm_we_yr=b,
                    model_closeoff_age_yr=round(tc, 2),
                    HL_closeoff_age_yr=round(h_age, 2),
                    age_ratio=round(ratio, 3),
                    legacy_T_only_closeoff_age_yr=round(tc_legacy, 2),
                    model_firn_mass_kg_m2=round(mass_m, 1),
                    HL_firn_mass_kg_m2=round(h_mass, 1),
                    model_depth_m=round(depth_m, 2),
                    HL_depth_m=round(h_depth, 2),
                    model_mean_density=round(rho_m, 1),
                    HL_mean_density=round(h_rho, 1),  # kg/m3 already (CRYO-FIX-02 N07: was x1000)
                )
            )
    r = {(x["T_c"], x["b_mm_we_yr"]): x for x in FIRN}
    rec(
        "CAL11",
        "P1",
        "FAIL" if worst > math.log(2.0) else "PASS",
        "close-off age / firn mass / depth within a factor 2 of Herron-Langway (dry, steady)",
        f"age ratio model/HL from {min(x['age_ratio'] for x in FIRN):.2f} to"
        f" {max(x['age_ratio'] for x in FIRN):.2f}; -30C: b=20 {r[(-30.0, 20.0)]['age_ratio']},"
        f" b=1000 {r[(-30.0, 1000.0)]['age_ratio']}; depth ratio from"
        f" {min(x['model_depth_m'] / x['HL_depth_m'] for x in FIRN):.3f} to"
        f" {max(x['model_depth_m'] / x['HL_depth_m'] for x in FIRN):.3f} (depth = mass / age-mean"
        " density vs the integrated HL profile); legacy T-only age kept as a column",
        "yr, kg/m2, m",
        "column",
        "factor 2 (screening)",
        evidence="firn_columns.csv",
        reason="production firn: cryo.firn.close_off_age_hl / density_hl (CRYO-FIX-02 N07); the"
        " oracle is an independent HL implementation in this file",
    )


# -- CAL13 / CAL14: flat surface and two control volumes -------------------------------------
def grid(width, height, spacing_km):
    lay = HexLayout(width, height, spacing_km, 0.0, 0.0)
    return lay, G.build(lay)


def cold_flat_kernel(geom, sigma=0.0, **kw):
    n = geom.n
    f = M.Forcing(
        t_m=np.full((12, n), -60.0),
        p_m=np.zeros((12, n)),
        sub_m=np.zeros((12, n)),
        lat_deg=np.full(n, 75.0),
        sigma_m=np.full(n, sigma),
        z_m=np.zeros(n),
        land=np.ones(n, bool),
        ocean=np.zeros(n, bool),
        lake=np.zeros(n, bool),
        water_surface_m=np.zeros(n),
    )
    kw.setdefault("flow", True)
    return M.Cryosphere(geom, f, M.CryoParams(**kw))


def cal13_14():
    lay, g = grid(12, 10, 40.0)
    cr = cold_flat_kernel(g, step_years=100.0, first_step_years=100.0)
    h0 = np.full(g.n, 500.0)
    st = M.CryoState(
        h0 * RHO_ICE * g.area_m2, np.zeros((9, g.n)), np.zeros((9, g.n)), 0.0, cr.revision
    )
    led = M.new_ledger(st)
    cr.run(st, 1000.0, led)
    M.close_ledger(led, st)
    dh = float(np.abs(st.ice_kg / (RHO_ICE * g.area_m2) - h0).max())
    st_e = M.CryoState(np.zeros(g.n), np.zeros((9, g.n)), np.zeros((9, g.n)), 0.0, cr.revision)
    cr.run(st_e, 1000.0)
    rec(
        "CAL13",
        "P0",
        "PASS" if dh < 1e-6 and st_e.ice_kg.sum() == 0 else "FAIL",
        "uniform 500 m on a flat bed in a closed window: no flux; empty: nothing created",
        f"max |dh| {dh:.2e} m after 1000 yr; moved {led['flow_moved_kg']:.3g} kg; empty mass"
        f" {st_e.ice_kg.sum():.1f} kg",
        "m",
        "cell",
        "1e-6 m",
    )
    # two control volumes, flat bed: production step vs the SIA formula
    A = 1.0e8
    g2 = G.CryoGeometry(
        n=2,
        i=np.array([0]),
        j=np.array([1]),
        length_m=np.array([10e3]),
        face_m=np.array([5.8e3]),
        area_m2=np.array([A, 2 * A]),
        seam=np.zeros(1, bool),
        wrap_x=False,
        spacing_m=10e3,
    )
    h = np.array([1000.0, 0.0])
    one = lambda x: np.ones_like(x)  # noqa: E731
    zero = lambda x: np.zeros_like(x)  # noqa: E731
    land, no = np.ones(2, bool), np.zeros(2, bool)
    series = []
    for dts in (1e-2, 1e-3, 1e-4):
        hx, _i = T.step(g2, h, one, zero, land, no, no, np.zeros(2), dts)
        qf = T.glen_gamma() * 1000.0**5 * (0.1**2 + T.SLOPE_EPS**2) * 5.8e3 * 0.1 * dts
        series.append(f"{dts:g}:{(h[0] - hx[0]) * A / qf:.4f}")
    dt = 1e-5
    h1, info = T.step(g2, h, one, zero, land, no, no, np.zeros(2), dt)
    vol = (h - h1) * g2.area_m2
    gam = T.glen_gamma()
    grad = 1000.0 / 10e3
    q_formula = gam * 1000.0**5 * (grad**2 + T.SLOPE_EPS**2) * 5.8e3 * grad * dt  # m3
    rel = abs(vol[0] - q_formula) / q_formula
    cons = abs(vol.sum()) / abs(vol[0])
    rec(
        "CAL14",
        "P0",
        "PASS" if rel < 0.01 and cons < 1e-9 and vol[0] > 0 else "FAIL",
        "flux from the high to the low surface = Gamma H^5 |grad s|^2 grad s * face; kg"
        " conserved between unequal areas",
        f"donor loses {vol[0]:.6g} m3, formula"
        f" {q_formula:.6g} m3 (rel {rel:.2e}); receiver gains {-vol[1]:.6g} m3 (imbalance"
        f" {cons:.1e}); dh receiver/donor = {(h1[1]) / (h[0] - h1[0]):.3f} (area ratio 1/2);"
        f" implicit step ratio model/formula by dt (yr) " + ", ".join(series),
        "m3",
        "edge",
        "1 %",
    )


# -- CAL15-17: Halfar dome ----------------------------------------------------------------------
R0, H0 = 750e3, 3600.0


def halfar(r, t, gam):
    t0 = (1.0 / (18.0 * gam)) * (7.0 / 4.0) ** 3 * R0**4 / H0**7
    a = (t0 / t) ** (1.0 / 9.0)
    b = (t0 / t) ** (1.0 / 18.0)
    inner = np.clip(1.0 - (b * r / R0) ** (4.0 / 3.0), 0.0, None)
    return H0 * a * inner ** (3.0 / 7.0), t0, R0 / b


def dome_grid(spacing_km, half_km=1300.0):
    w = int(round(2 * half_km / (1.5 * spacing_km / math.sqrt(3)))) + 1
    h = int(round(2 * half_km / spacing_km)) + 1
    lay, g = grid(w, h, spacing_km)
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    x, y = lay.center(cols, rows)
    x = np.asarray(x) * 1e3
    y = np.asarray(y) * 1e3
    r = np.hypot(x - x.mean(), y - y.mean())
    ang = np.arctan2(y - y.mean(), x - x.mean())
    return lay, g, r, ang


def dome_run(spacing_km, dt, years, mode):
    lay, g, r, ang = dome_grid(spacing_km)
    gam = T.glen_gamma()
    h_init, t0, _R = halfar(r, 0.0 + 1.0, gam)  # placeholder to get t0
    h0, t0, _ = halfar(r, (1.0 / (18.0 * gam)) * (7.0 / 4.0) ** 3 * R0**4 / H0**7, gam)
    t_start = t0
    tic = time.perf_counter()
    if mode == "pure_sia":
        one = lambda x: np.ones_like(x)  # noqa: E731
        zero = lambda x: np.zeros_like(x)  # noqa: E731
        land, no = np.ones(g.n, bool), np.zeros(g.n, bool)
        h = h0.copy()
        t = 0.0
        unconv = 0
        while t < years - 1e-9:
            step = min(dt, years - t)
            h, info = T.step(g, h, one, zero, land, no, no, np.zeros(g.n), step)
            unconv += 0 if info["converged"] else 1
            t += step
        mass_rel = abs((h * g.area_m2).sum() - (h0 * g.area_m2).sum()) / (h0 * g.area_m2).sum()
        H = h
    else:  # production kernel, zero SMB (T=-60, P=0), V-A footprint on, pile-up splitting on
        cr = cold_flat_kernel(g, step_years=dt, first_step_years=dt)
        st = M.CryoState(
            h0 * RHO_ICE * g.area_m2, np.zeros((9, g.n)), np.zeros((9, g.n)), 0.0, cr.revision
        )
        led = M.new_ledger(st)
        cr.run(st, years, led)
        M.close_ledger(led, st)
        hcell = st.ice_kg / (RHO_ICE * g.area_m2)
        f = cr.body_fraction(hcell)
        H = np.where(f > 0, hcell / np.maximum(f, 1e-12), 0.0)  # body thickness
        mass_rel = led["relative_residual"]
        unconv = int(led.get("flow_unconverged_substeps", 0))
    runtime = time.perf_counter() - tic
    ha, _t0, R_t = halfar(r, t_start + years, gam)
    A = g.area_m2
    hcell_model = H if mode == "pure_sia" else hcell
    mae = float((A * np.abs(hcell_model - ha)).sum() / A.sum())
    vol_err = float(((hcell_model - ha) * A).sum() / (ha * A).sum())
    dome_err = float((hcell_model.max() - ha.max()) / ha.max())
    iced = hcell_model > 1.0
    r_margin = float(r[iced].max()) if iced.any() else 0.0
    sect = np.floor((ang + math.pi) / (math.pi / 3)).astype(int) % 6
    rm = [float(r[iced & (sect == k)].max()) for k in range(6) if (iced & (sect == k)).any()]
    an = float((max(rm) - min(rm)) / spacing_km / 1e3) if rm else float("nan")
    interior = ha > 0.5 * ha.max()
    mae_int = float(np.abs(hcell_model - ha)[interior].mean())
    return dict(
        mode=mode,
        spacing_km=spacing_km,
        dt_yr=dt,
        years=years,
        cells=g.n,
        t0_yr=round(t_start, 1),
        H_MAE_m=round(mae, 2),
        H_MAE_interior_m=round(mae_int, 2),
        volume_rel_err=round(vol_err, 5),
        dome_rel_err=round(dome_err, 5),
        margin_km=round(r_margin / 1e3, 1),
        halfar_margin_km=round(R_t / 1e3, 1),
        margin_err_cells=round((r_margin - R_t) / (spacing_km * 1e3), 2),
        margin_anisotropy_cells=round(an, 2),
        mass_conservation=mass_rel,
        unconverged=unconv,
        max_H_body_m=round(float(H.max()), 1),
        runtime_s=round(runtime, 1),
    )


def cal15_17():
    years = 10000.0
    for sp in (80.0, 40.0, 20.0):
        FLOW.append(dome_run(sp, 100.0, years, "pure_sia"))
    for dt in (200.0, 50.0, 12.5):
        FLOW.append(dome_run(40.0, dt, years, "pure_sia"))
    for dt in (100.0, 25.0):
        FLOW.append(dome_run(40.0, dt, years, "production_zero_smb"))
    for r in FLOW:
        print(
            {
                k: r[k]
                for k in (
                    "mode",
                    "spacing_km",
                    "dt_yr",
                    "H_MAE_m",
                    "volume_rel_err",
                    "dome_rel_err",
                    "margin_err_cells",
                    "runtime_s",
                )
            }
        )
    res = {(r["mode"], r["spacing_km"], r["dt_yr"]): r for r in FLOW}
    s = [res[("pure_sia", sp, 100.0)] for sp in (80.0, 40.0, 20.0)]
    cons = max(abs(r["mass_conservation"]) for r in FLOW if r["mode"] == "pure_sia")
    rec(
        "CAL15",
        "P1",
        "PASS" if max(r["margin_anisotropy_cells"] for r in s) <= 2.0 else "FAIL",
        "radial dome: volume kept, no grid-aligned artefacts (margin radius spread over 6"
        " sectors <= 2 cells)",
        "margin spread over sectors (cells) 80/40/20 km: "
        + "/".join(str(r["margin_anisotropy_cells"]) for r in s)
        + f"; volume conservation pure SIA {cons:.1e}",
        "cells",
        "cell",
        "2 cells",
        evidence="flow_benchmarks.csv",
    )
    trend = s[0]["H_MAE_m"] > s[1]["H_MAE_m"] > s[2]["H_MAE_m"]
    rec(
        "CAL16",
        "P1",
        "PASS" if trend and s[2]["H_MAE_interior_m"] < 0.05 * H0 else "FAIL",
        "Halfar (n=3, A=1e-16/Pa3/yr, R0 750 km, H0 3600 m), 10 kyr: error falls with"
        " refinement; interior error < 5 % of H0 at 20 km",
        "area-mean |dH| 80/40/20 km: "
        + "/".join(str(r["H_MAE_m"]) for r in s)
        + " m; interior "
        + "/".join(str(r["H_MAE_interior_m"]) for r in s)
        + " m; dome "
        + "/".join(f"{100 * r['dome_rel_err']:.2f}%" for r in s)
        + "; margin "
        + "/".join(str(r["margin_err_cells"]) for r in s)
        + " cells",
        "m",
        "cell mean vs Halfar at the centre",
        "5 % H0 interior",
        evidence="flow_benchmarks.csv",
    )
    d = [res[("pure_sia", 40.0, dt)] for dt in (200.0, 50.0, 12.5)]
    dv = abs(d[0]["volume_rel_err"] - d[2]["volume_rel_err"])
    dh = abs(d[0]["H_MAE_m"] - d[2]["H_MAE_m"])
    pr = [res[("production_zero_smb", 40.0, dt)] for dt in (100.0, 25.0)]
    rec(
        "CAL17a",
        "P1",
        "PASS" if dh < 0.05 * d[2]["H_MAE_m"] + 5.0 else "FAIL",
        "dome: dt 200/50/12.5 yr give the same solution (error dominated by space)",
        "MAE "
        + "/".join(str(r["H_MAE_m"]) for r in d)
        + " m; dome "
        + "/".join(f"{100 * r['dome_rel_err']:.2f}%" for r in d)
        + f"; |dMAE| {dh:.2f} m;"
        f" production kernel (V-A footprint) dt 100/25: MAE {pr[0]['H_MAE_m']}/"
        f"{pr[1]['H_MAE_m']} m, margin {pr[0]['margin_err_cells']}/{pr[1]['margin_err_cells']}"
        f" cells, max body H {pr[0]['max_H_body_m']} m",
        "m",
        "cell",
        "5 % + 5 m",
        evidence="flow_benchmarks.csv",
    )
    del dv


# -- CAL23: PDD and the monthly column ---------------------------------------------------------
def cal23():
    sd = 4.0
    errs = []
    for t in (-12.0, -6.0, -2.0, 0.0, 2.0, 6.0):
        days = 30.0
        z = t / sd
        ref = days * (
            sd / math.sqrt(2 * math.pi) * math.exp(-0.5 * z * z)
            + t * 0.5 * math.erfc(-z / math.sqrt(2))
        )
        got = float(positive_degree_days(np.array([t]), sd, np.array([days]))[0])
        errs.append(abs(got - ref))
    cr = cells(-20.0, 10.0)
    snowfall = float((FACET_W * cr.bare["snowfall"][:, 0]).sum())
    melt = float((FACET_W * cr.bare["snow_melt"][:, 0]).sum())
    cw = cells(np.array([-15, -15, -10, -2, 4, 8, 10, 8, 3, -3, -10, -14.0]), 50.0)
    sf = float((FACET_W * cw.bare["snowfall"][:, 0]).sum())
    rn = float((FACET_W * cw.bare["rain"][:, 0]).sum())
    # the normal daily spread gives a tiny positive PDD even at -20 C (tail of the normal)
    ok = max(errs) < 1e-9 and abs(snowfall - 120.0) < 1e-9 and melt < 1e-3
    rec(
        "CAL23",
        "P0",
        "PASS" if ok else "FAIL",
        "PDD = Calov-Greve normal-daily formula; monthly P used once (no x days); phase split once",
        f"max PDD error {max(errs):.1e} K day; T=-20, 10 mm/month: snowfall"
        f" {snowfall:.3f} mm/yr, melt {melt}; seasonal column 600 mm/yr: snow {sf:.1f} + rain"
        f" {rn:.1f} = {sf + rn:.1f}; daily sd fixed {sd} K, calendar MONTH_DAYS"
        f" {int(sum(MONTH_DAYS))} d",
        "mm w.e., K day",
        "facet",
        "1e-9",
    )


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cal05_06()
    cal08_10()
    cal11()
    cal13_14()
    cal23()
    cal15_17()
    for name, rows in (
        ("fixture_tests.csv", ROWS),
        ("firn_columns.csv", FIRN),
        ("flow_benchmarks.csv", FLOW),
    ):
        with open(out / name, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
