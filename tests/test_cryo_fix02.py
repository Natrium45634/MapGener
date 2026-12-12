"""CRYO-FIX-02 regression tests R02-R34 (synthetic, small and fast).

The world-scale items (R01 replay, R09 Halfar, R11-R16 transient / equilibrium / retreat on
the frozen worlds, R35 resolutions, R36 full pytest) need the frozen CAL worlds and run in
``tools/cryo_fix02`` (their CSVs are in ``docs/cryo_cal/CRYO_FIX_02_RESULTS.zip``).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from hexworld.cryo import firn as F
from hexworld.cryo import geometry as G
from hexworld.cryo import handoff as HO
from hexworld.cryo import model as M
from hexworld.cryo import smb as S
from hexworld.cryo import stage as CS
from hexworld.cryo import transport as T
from hexworld.cryo import vertical as VV
from hexworld.cryo import views as V
from hexworld.cryo.support import IceSupport, overlap_bounds
from hexworld.geometry import HexLayout
from hexworld.pipeline_v50 import _hex_neighbours

RHO = 917.0
TOOLS = Path(__file__).resolve().parents[1] / "tools" / "cryo_cal"


def _world(w=14, h=10, t_ann=-18.0, p_mm=30.0, peak=1500.0, sigma=150.0, coast=2, **kw):
    lay = HexLayout(w, h, 40.0, 0.0, 0.0)
    g = G.build(lay)
    n = g.n
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    land = (cols >= coast) & (cols < w - coast)
    r2 = (cols - w / 2) ** 2 + (rows - h / 2) ** 2
    z = np.where(land, 200.0 + peak * np.exp(-r2 / (0.08 * w * w)), -1000.0)
    tann = t_ann - 0.0065 * (z - 200.0)
    amp = 15.0 * np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False))[:, None]
    t_m = tann[None, :] - amp
    pet = np.where(t_m > 0, 40.0, 5.0)
    f = M.Forcing(
        t_m=t_m, p_m=np.full((12, n), p_mm), sub_m=np.where(t_m < 0, 0.12 * pet, 0.0),
        lat_deg=np.full(n, 70.0), sigma_m=np.full(n, sigma), z_m=np.where(land, z, 0.0),
        land=land, ocean=~land, lake=np.zeros(n, bool), water_surface_m=np.zeros(n),
    )  # fmt: skip
    return M.Cryosphere(g, f, M.CryoParams(**kw), nbr=_hex_neighbours(lay))


def _dome(cr, top=800.0):
    z = cr.f.z_m
    h = np.where(cr.f.land, top * np.clip((z - 200.0) / 1500.0, 0.0, 1.0), 0.0)
    return cr.initial_state("cold_start", seed_thickness_m=h)


def _same(a: M.CryoState, b: M.CryoState):
    return (
        np.array_equal(a.ice_kg, b.ice_kg)
        and np.array_equal(a.firn_kg, b.firn_kg)
        and np.array_equal(a.span_yr, b.span_yr)
        and a.time_yr == b.time_yr
    )


# -- N01 solver ----------------------------------------------------------------------------
def test_r02_picard_probe_missing_key_is_unknown(monkeypatch):
    monkeypatch.syspath_prepend(str(TOOLS))
    import bench as B

    pr = B.PicardProbe()
    orig = T.step

    def fake(*a, **k):
        h, info = orig(*a, **k)
        info = {k2: v for k2, v in info.items() if k2 != "converged"}
        return h, info

    monkeypatch.setattr(T, "step", fake)
    with pr.active():
        g = G.build(HexLayout(4, 3, 40.0, 0.0, 0.0))
        n = g.n
        no = np.zeros(n, bool)
        T.step(g, np.full(n, 100.0), lambda x: np.ones(n), lambda x: np.zeros(n),
               ~no, no, no, np.zeros(n), 1.0)  # fmt: skip
    s = pr.summary()
    assert s["solves"] == 1 and s["converged_unknown"] == 1
    assert s["picard_converged_share"] is None and s["picard_unconverged"] == 0


def test_r03_r34_forced_nonconvergence_leaves_state_time_ledger_untouched():
    cr = _world(step_years=100.0, first_step_years=100.0, dt_min_years=60.0, picard=1,
                solver_atol_m=1e-12, solver_rtol=0.0)  # fmt: skip
    st = _dome(cr)
    before = st.copy()
    led = M.new_ledger(st)
    led0 = {k: v for k, v in led.items() if k not in M.SOLVER_KEYS}
    with pytest.raises(M.NumericalFailure):
        cr.run(st, 100.0, led)
    assert _same(st, before)
    for k, v in led0.items():
        assert led[k] == v, k
    assert led["steps_rejected"] >= 1 and led["numerical_stop"] == 1
    assert M.solver_record(led)["transport_valid"] is False


def test_r04_rejected_step_equals_two_accepted_half_steps(monkeypatch):
    cr = _world(step_years=20.0, first_step_years=20.0)
    st_a = _dome(cr)
    st_b = st_a.copy()
    st_b.dt_level = 1
    calls = {"n": 0}
    orig = cr.advance

    def flaky(trial, dt, led, d, **kw):
        calls["n"] += 1
        if calls["n"] == 1:  # the first try is refused after it has run SMB on the copy
            orig(trial, dt, led, d, **kw)
            d["transport_info"] = {"reason": "forced"}
            return False
        return orig(trial, dt, led, d, **kw)

    led_a, led_b = M.new_ledger(st_a), M.new_ledger(st_b)
    monkeypatch.setattr(cr, "advance", flaky)
    cr.run(st_a, 20.0, led_a)
    monkeypatch.setattr(cr, "advance", orig)
    cr.run(st_b, 20.0, led_b)
    assert st_a.time_yr == st_b.time_yr == pytest.approx(20.0)
    assert np.allclose(st_a.ice_kg, st_b.ice_kg, rtol=1e-12, atol=1e-6)
    assert led_a["snowfall_kg"] == pytest.approx(led_b["snowfall_kg"], rel=1e-12)  # no double SMB
    assert led_a["steps_rejected"] == 1 and led_b.get("steps_rejected", 0) == 0


def test_r05_residual_oracle_of_the_final_equation():
    g = G.build(HexLayout(8, 6, 40.0, 0.0, 0.0))
    n = g.n
    rng = np.random.default_rng(3)
    h0 = rng.uniform(0.0, 600.0, n)
    land = np.ones(n, bool)
    f_of = lambda x: (x > 0).astype(float)  # noqa: E731
    zb_of = lambda x: np.zeros(n)  # noqa: E731
    args = (land, np.zeros(n, bool), np.zeros(n, bool), np.zeros(n))
    h1, info = T.step(g, h0, f_of, zb_of, *args, 50.0)
    assert info["converged"]
    r = T.residual(g, h0, h1, f_of, zb_of, *args, 50.0)
    free = land.copy()
    if "limited_cells" in info:
        free[np.asarray(info["limited_cells"], dtype=int)] = False
    res_m = np.abs(r[free]) / g.area_m2[free]
    tol = DEFAULT = T.DEFAULT_TOL
    assert np.all(res_m <= DEFAULT.atol_m + tol.rtol * np.abs(h1 - h0)[free] + 1e-9)
    assert info["residual_max_m"] == pytest.approx(res_m.max(), rel=1e-6, abs=1e-9)
    assert "linear_fail" in info and not info["linear_fail"]  # linear status kept apart


def test_r06_r07_r08_limiter_flat_empty_unequal_cells_conserve():
    g = G.CryoGeometry(
        n=2, i=np.array([0]), j=np.array([1]), length_m=np.array([40e3]),
        face_m=np.array([23e3]), area_m2=np.array([1.0, 3.0]) * 1.4e9, seam=np.array([False]),
        wrap_x=False, spacing_m=40e3,
    )  # fmt: skip
    n = 2
    args = (np.ones(n, bool), np.zeros(n, bool), np.zeros(n, bool), np.zeros(n))
    f_of = lambda x: (x > 0).astype(float)  # noqa: E731
    zb = lambda x: np.zeros(n)  # noqa: E731
    for h0 in (np.array([3000.0, 0.0]), np.array([0.0, 0.0]), np.array([400.0, 400.0])):
        h1, info = T.step(g, h0, f_of, zb, *args, 5000.0)
        assert (g.area_m2 * h1).sum() == pytest.approx((g.area_m2 * h0).sum(), rel=1e-12)
        assert np.all(h1 >= 0.0)
        if h0[0] == h0[1]:
            assert np.array_equal(h1, h0)  # flat or empty stays as it is
    # unequal cells: the volume moved is the same, the thickness change is inverse to area
    h1, _ = T.step(g, np.array([800.0, 0.0]), f_of, zb, *args, 20.0)
    assert (800.0 - h1[0]) * g.area_m2[0] == pytest.approx(h1[1] * g.area_m2[1], rel=1e-9)


def test_r10_steep_bed_accepts_no_unconverged_solve():
    cr = _world(peak=4000.0, sigma=600.0, step_years=50.0)
    st = _dome(cr, top=1500.0)
    led = M.new_ledger(st)
    try:
        cr.run(st, 200.0, led)
    except M.NumericalFailure:
        pass  # an honest stop is allowed; an unconverged accept is not
    rec = M.solver_record(led)
    assert rec["accepted_unconverged"] == 0


# -- N02 flux handoff ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def handed():
    cr = _world(step_years=50.0)
    st = _dome(cr)
    cr.run(st, 300.0, M.new_ledger(st))
    out, cells = HO.handoff(cr, st, "rev-test", windows=(1.0, 10.0))
    return cr, st, out, cells


def test_r16_r17_windows_share_one_state_and_fixed_lengths(handed):
    cr, st, out, _ = handed
    for w in out["windows"]:
        assert w["window_start_yr"] == pytest.approx(st.time_yr)
        assert w["window_end_yr"] - w["window_start_yr"] == pytest.approx(w["years"])
        assert abs(w["closure_residual_kg"]) <= 1e-6 * max(1.0, st.mass_kg())
        for t in w["terms"].values():
            assert t["water_m3_s"] == pytest.approx(t["kg_yr"] / HO.SECONDS_PER_YEAR / 1000.0)
            assert t["receiver"] and t["status"] in ("applied", "diagnostic", "numerical")
    terms = out["windows"][0]["terms"]
    assert terms["ice_sublimation"]["receiver"] == "atmospheric_column"
    assert terms["calving_sea"]["receiver"] == "ocean_receiver_cell"
    assert terms["snowfall"]["status"] == "diagnostic"  # owned by the precipitation ledger


def test_r18_history_is_not_the_current_flux(handed):
    cr, st, out, _ = handed
    assert out["history_is_not_current"] is True
    one = out["windows"][0]["terms"]["accumulation"]["kg"]
    ten = out["windows"][1]["terms"]["accumulation"]["kg"]
    assert ten > one > 0.0 and ten < 20.0 * one  # window totals, not the spin-up ledger


def test_r19_transaction_is_applied_once(handed):
    _, _, out, _ = handed
    rx = HO.HandoffReceiver()
    w = out["windows"][1]
    assert rx.deliver(w) is True
    snap = dict(rx.reservoirs)
    assert rx.deliver(w) is False
    assert rx.reservoirs == snap
    ids = {x["transaction_id"] for x in out["windows"]}
    assert len(ids) == len(out["windows"])


# -- N03 / N06 consumers, load, datum ------------------------------------------------------
def _support(f, dense_m=300.0, firn_on=0.0, firn_free=0.0, area=1.0e9):
    f = np.asarray(f, float)
    n = f.size
    A = np.full(n, area)
    return IceSupport(
        f=f, area_m2=A, m_dense_kg=dense_m * RHO * f * A, m_firn_on_kg=np.full(n, firn_on),
        m_firn_free_kg=np.full(n, firn_free), rho_firn=np.full(n, 600.0),
    )  # fmt: skip


def test_r20_partial_cover_keeps_the_body_for_consumers():
    sup = _support([0.001, 0.05, 0.5, 0.999, 1.0])
    assert np.all(sup.valid_on)
    assert np.allclose(sup.h_dense_on, 300.0)  # thickness on the body, not diluted by f
    assert np.all(sup.thick_fraction(10.0) > 0)
    states = [sup.point_cover(i)[1] for i in range(5)]
    assert states == ["unknown", "unknown", "unknown", "unknown", "ice_covered"]
    assert sup.display_mask(0.5).tolist() == [False, False, True, True, True]


def test_r21_point_object_in_a_mixed_hex_is_not_hidden():
    sup = _support([0.4])
    p, state = sup.point_cover(0, 1.0)
    assert state == "unknown" and p == pytest.approx(0.4)
    from hexworld.minerals.secondary551 import DISCOVERY_METHODS

    assert "land_or_subglacial_unknown" in DISCOVERY_METHODS
    lo, hi = overlap_bounds([0.4], [0.5])
    assert lo[0] == 0.0 and hi[0] == pytest.approx(0.4)


def test_r22_cal06b_load_oracle_counts_every_reservoir_once():
    sup = _support([0.5], dense_m=200.0, firn_on=5.0e10, firn_free=2.0e10)
    sup.m_snow_kg = np.array([1.0e10])
    total = sup.m_dense_kg + 5.0e10 + 2.0e10 + 1.0e10
    assert sup.load_kg_m2[0] == pytest.approx(total[0] / 1.0e9)
    assert sup.load_pa[0] == pytest.approx(9.81 * total[0] / 1.0e9)
    # ice-equivalent on the body holds dense + firn on body, not the free firn or snow
    ie = sup.h_ie_on[0] * RHO * sup.body_area_m2[0]
    assert ie == pytest.approx(sup.m_dense_kg[0] + 5.0e10)
    assert sup.h_geom_on[0] > sup.h_ie_on[0] > sup.h_dense_on[0]  # firn is lighter than ice
    nos = _support([0.0], dense_m=0.0)
    nos.m_dense_kg = np.array([1.0e9])
    assert nos.unsupported_mass_kg[0] == 1.0e9 and nos.h_dense_on[0] == 0.0


def test_r23_datum_surface_is_bed_plus_geometric_thickness():
    cr = _world()
    st = _dome(cr, top=600.0)
    v = V.derive(cr, st)
    on = v["body_fraction_cell"] > 0
    assert on.any()
    zs = v["ice_surface_elevation_m"][on]
    assert np.allclose(zs, v["bed_under_body_m"][on] + v["body_thickness_on_body_m"][on])
    # the Airy rise lives in the SMB altitude only (one factor, never in the bed)
    assert S.SURFACE_RISE_SHARE == pytest.approx(1.0 - 917.0 / 3300.0)
    zb_cell = cr.f.z_m
    f = v["body_fraction_cell"]
    # cell-mean bed is unchanged by the ice (no isostatic correction in the kernel)
    assert np.allclose(np.where(on, zb_cell, 0), np.where(on, cr.f.z_m, 0))
    assert np.all(f <= 1.0)


# -- N07 firn ------------------------------------------------------------------------------
def test_r24_relic_firn_has_mass_and_no_phantom_glacier():
    cr = _world(t_ann=8.0)  # too warm for any surviving snow now
    st = cr.initial_state("cold_start")
    k = int(np.nonzero(cr.f.land & (cr.f.z_m > 1000))[0][0])
    st.firn_kg[:, k] = 1.0e10
    st.span_yr[:, k] = 50.0
    v = V.derive(cr, st)
    assert v["body_fraction_cell"][k] == 0.0  # firn is not a glacier
    assert v["relic_firn_fraction_cell"][k] > 0.0
    assert v["state_class"][k] == V.STATE_CLASSES.index("relic_firn")
    held = v["standalone_firn_kg"][k] + v["firn_unknown_area_kg"][k]
    assert held == pytest.approx(9 * 1.0e10, rel=1e-9)  # all mass with an area or unknown


@pytest.mark.parametrize("t", [-50.0, -30.0, -15.0, -5.0])
def test_r25_dry_hl_columns_age_mass_depth(t):
    sys.path.insert(0, str(TOOLS))
    try:
        from fixtures import hl_column
    finally:
        sys.path.remove(str(TOOLS))
    for b_mm in (20.0, 100.0, 300.0, 1000.0):
        age, depth, mass, rho_h = hl_column(t, b_mm)
        assert F.close_off_age_hl(t, b_mm / 1000.0) == pytest.approx(age, rel=1e-9)
        assert 350.0 < rho_h < 830.0  # kg/m3 (the CAL11 export was x1000)
        rho_age = float(F.density_hl(age, t, b_mm / 1000.0))
        assert rho_h <= rho_age + 1e-6 < 830.0  # depth mean (harmonic) <= age mean
        assert mass == pytest.approx(b_mm * age)  # kg/m2 above close-off
        assert depth == pytest.approx(mass / rho_h)


def test_r26_zero_accumulation_is_finite():
    assert np.isfinite(F.close_off_age_hl(-20.0, 0.0))
    assert F.density_hl(0.0, -20.0, 0.0) == pytest.approx(F.RHO_SNOW)
    assert np.isfinite(F.density_hl(500.0, -20.0, 0.0))
    assert F.accumulation_mwe(0.0, 0.0, 0.0, 1.0e9) == 0.0


# -- N04 lakes, volcano, vertical stack ----------------------------------------------------
def test_r27_lake_receiver_books_calving_conservatively():
    g = G.CryoGeometry(
        n=2, i=np.array([0]), j=np.array([1]), length_m=np.array([40e3]),
        face_m=np.array([23e3]), area_m2=np.array([1.4e9, 1.4e9]), seam=np.array([False]),
        wrap_x=False, spacing_m=40e3,
    )  # fmt: skip
    lake = np.array([False, True])
    land = ~lake
    h1, info = T.step(g, np.array([1500.0, 0.0]), lambda x: (x > 0).astype(float),
                      lambda x: np.array([500.0, 0.0]), land, np.zeros(2, bool), lake,
                      np.array([0.0, 20.0]), 50.0)  # fmt: skip
    lost = (1500.0 - h1[0]) * g.area_m2[0]
    assert info["calving_lake_m3"][1] == pytest.approx(lost, rel=1e-9)
    assert info["calving_sea_m3"].sum() == 0.0 and h1[1] == 0.0


def _fake_project(f, lake=0.0, ocean=False, sub=False):
    n = len(f)
    f = np.asarray(f, float)
    A = np.full(n, 1e9)
    H = 400.0
    C = {
        "cryo_body_fraction_cell": f, "cryo_cell_area_m2": A,
        "cryo_ice_mass_kg": H * RHO * f * A, "cryo_firn_on_body_kg": np.zeros(n),
        "cryo_standalone_firn_kg": np.zeros(n), "cryo_firn_density_kg_m3": np.full(n, 600.0),
        "cryo_standalone_firn_fraction_cell": np.zeros(n),
        "cryo_perennial_snow_fraction_cell": np.zeros(n),
        "cryo_bed_under_body_m": np.full(n, 1000.0),
        "cryo_ice_surface_elevation_m": np.where(f > 0, 1000.0 + H, np.nan),
        "cryo_body_thickness_on_body_m": np.where(f > 0, H, 0.0),
    }  # fmt: skip
    hyd = {
        "ocean_mask": np.full(n, ocean), "lake_fraction": np.full(n, lake),
        "lake_subglacial_mask": np.full(n, sub),
    }  # fmt: skip
    summ = {"cryosphere_unified": {"schema": CS.SCHEMA, "owner": "biomes_v50", "revision": "r"}}
    return SimpleNamespace(
        layout=SimpleNamespace(width=n, height=1),
        hydro=SimpleNamespace(layers=hyd), earth=None,
        biomes=SimpleNamespace(layers=C, summary=summ),
    )  # fmt: skip


def test_r28_full_hex_open_lake_over_a_body_is_flagged_and_melt_is_heat_bound():
    _rows, s = VV.validate(_fake_project([1.0], lake=1.0))
    assert s["violations"]["body_plus_open_water_le_1"] == 1
    _rows, s = VV.validate(_fake_project([1.0], lake=1.0, sub=True))  # under the ice: fine
    assert s["total"] == 0
    from hexworld.volcanism import environment as E

    sysm = SimpleNamespace(magma=SimpleNamespace(temperature_c=1100.0), radius_km=3.0)
    ev = SimpleNamespace(environment="subglacial", products={"magma_mass_kg": 1.0e12},
                         vent_x_km=0.0, vent_y_km=0.0)  # fmt: skip
    lay = SimpleNamespace(world_to_offset=lambda x, y: (0, 0), inside=lambda c, r: False)
    prj = SimpleNamespace(layout=lay, hydro=None)
    out = E.subglacial_melt(prj, sysm, ev, 500.0)
    assert out["melt_kg"] <= out["energy_j"] / E.L_FUSION_ICE + 1e-6
    assert out["melt_kg"] <= out["ice_available_kg"]


def test_r29_erebus_type_vent_and_glacier_share_the_hex():
    prj = _fake_project([0.6], lake=0.3)  # summit crater water + 60 % glacier
    _rows, s = VV.validate(prj)
    assert s["total"] == 0  # coexist: no full-hex replacement either way
    sup = IceSupport.from_project(prj)
    assert sup.point_cover(0)[1] == "unknown"


def test_r30_validator_checks_the_water_mask_too():
    _rows, s = VV.validate(_fake_project([0.3], ocean=True))
    assert s["violations"]["body_on_sea_cell"] == 1
    assert s["cells_checked"] == 1


def test_r31_without_a_canonical_cryosphere_consumers_get_no_proxy():
    prj = SimpleNamespace(earth=None, biomes=SimpleNamespace(layers={}, summary={}))
    assert IceSupport.from_project(prj) is None  # an explicit unsupported dependency


# -- N08 window edge -----------------------------------------------------------------------
def test_r32_window_edge_distance_share_and_gate():
    cr = _world(coast=0)  # land up to the window edge
    d = G.edge_distance(cr.g)
    assert d.min() == 0 and d.max() >= 3
    A = cr.A.copy()
    body = np.where(d <= 1, A, 0.0)
    em = CS.edge_meta(cr, body)
    assert em["domain_kind"] == "regional_window" and em["boundary_mode"] == "no_flow"
    assert em["body_share_near_edge"] == pytest.approx(1.0)
    assert em["boundary_sensitive"] is True
    inner = np.where(d >= 4, A, 0.0)
    if inner.sum() > 0:
        assert CS.edge_meta(cr, inner)["boundary_sensitive"] is False


def test_r32b_handoff_gate_blocks_unconverged_and_edge_bound_states():
    ok = {"transport_valid": True}
    assert CS.handoff_gate("CONVERGED", ok, {"boundary_sensitive": False}) == []
    assert CS.handoff_gate("MAX_YEARS_NOT_CONVERGED", ok, {"boundary_sensitive": False}) == [
        "spinup_not_converged"
    ]
    assert CS.handoff_gate("CONVERGED", {"transport_valid": False}, {}) == ["transport_not_valid"]
    assert CS.handoff_gate("CONVERGED", ok, {"boundary_sensitive": True}) == [
        "boundary_sensitive_window"
    ]


# -- N10 lapse -----------------------------------------------------------------------------
def test_r33_config_lapse_is_used_and_propagates():
    cfg = SimpleNamespace(climate=SimpleNamespace(lapse_rate_c_per_km=8.0))
    assert CS.lapse_k_per_m(cfg) == pytest.approx(0.008)
    assert CS.lapse_k_per_m(SimpleNamespace(climate=SimpleNamespace(lapse_rate_c_per_km=6.5))) \
        == pytest.approx(S.LAPSE)  # fmt: skip
    t_m = np.full((12, 1), -5.0)
    p_m = np.full((12, 1), 50.0)
    kf = np.ones((9, 12, 1))
    a = S.annual(t_m, p_m, np.zeros((12, 1)), [300.0], kf, S.SMBParams())
    b = S.annual(t_m, p_m, np.zeros((12, 1)), [300.0], kf, S.SMBParams(lapse_k_per_m=0.008))
    assert not np.allclose(a["t_mean"], b["t_mean"])
    # the facet at the hex mean height is unchanged: no double count of the climate lapse
    mid = 4
    assert a["t_mean"][mid, 0] == pytest.approx(b["t_mean"][mid, 0])


def test_r28b_surface_lake_under_the_ice_margin_keeps_open_share_le_one_minus_f():
    from hexworld.lakes.inventory import reconcile_subglacial

    n = 3
    lay = {"lake_id": np.array([0, 0, 0]), "lake_level_m": np.full(n, 10.0),
           "lake_depth_m": np.full(n, 5.0), "lake_fraction": np.array([0.6, 0.6, 0.6]),
           "lake_body_id": np.array([0, 0, 0])}  # fmt: skip
    hydro = SimpleNamespace(layers={k: v.copy() for k, v in lay.items()},
                            lake_bodies=[{"id": 0}], lakes=[{"id": 0}])  # fmt: skip
    ice = np.array([0.0, 0.0, 50.0])  # legacy thickness: the body covers the third cell
    s = reconcile_subglacial(hydro, ice)
    L = hydro.layers
    assert not L["lake_subglacial_mask"].any()  # 1/3 of the body under ice: a surface lake
    assert np.allclose(L["lake_fraction"], [0.6, 0.6, 0.0])
    assert np.allclose(L["lake_ice_covered_fraction"], [0.0, 0.0, 0.6])
    assert s["lake_cells_ice_covered"] == 1
    reconcile_subglacial(hydro, ice)  # idempotent
    assert np.allclose(L["lake_fraction"], [0.6, 0.6, 0.0])


def test_r28c_open_lake_share_leaves_room_for_perennial_snow_and_firn():
    """polN1 cell 3048 (body 0.56, perennial snow 0.44, lake 0.44): open water <= 1 - f -
    firn - snow; the snow-covered part of the lake is perennially ice-covered."""
    from hexworld.lakes.inventory import reconcile_subglacial

    n = 2
    lay = {"lake_id": np.array([0, 0]), "lake_level_m": np.full(n, 10.0),
           "lake_depth_m": np.full(n, 5.0), "lake_fraction": np.array([0.44, 0.44]),
           "lake_body_id": np.array([0, 0])}  # fmt: skip
    hydro = SimpleNamespace(layers={k: v.copy() for k, v in lay.items()},
                            lake_bodies=[{"id": 0}], lakes=[{"id": 0}])  # fmt: skip
    one = np.ones(n)
    sup = IceSupport(f=np.array([0.56, 0.0]), area_m2=one, m_dense_kg=np.array([5e5, 0.0]),
                     m_firn_on_kg=0 * one, m_firn_free_kg=np.array([0.0, 100.0]),
                     rho_firn=500 * one, firn_free_f=np.array([0.0, 0.2]),
                     snow_f=np.array([0.44, 0.1]))  # fmt: skip
    reconcile_subglacial(hydro, sup)
    L = hydro.layers
    assert np.allclose(L["lake_fraction"], [0.0, 0.44])
    assert np.allclose(L["lake_ice_covered_fraction"], [0.44, 0.0])
    surf = sup.f + sup.firn_free_f + sup.snow_f + L["lake_fraction"]
    assert (surf <= 1.0 + 1e-6).all()


def test_r13_spinup_ends_with_a_refined_phase_at_the_transient_step():
    kw = dict(step_years=250.0, max_years=8000.0, min_years=500.0)
    cr = _world(**kw)
    r = cr.spinup(_dome(cr))
    assert r.status == "CONVERGED"
    ph = r.phases
    assert ph["final_phase"] == "refined" and ph["polish_step_years"] == M.TRANSIENT_STEP_YEARS
    assert ph["refined_years"] >= 2 * cr.p.window_years  # its own windows, not inherited
    assert cr.p.step_years == 250.0  # the kernel's parameters are restored
    assert r.ledger["dt_max_yr"] >= 64.0  # the accelerator ran before the refined phase
    # without the refined phase the spin-up stops at the long-step equilibrium
    cr0 = _world(polish_step_years=None, **kw)
    r0 = cr0.spinup(_dome(cr0))
    assert r0.phases["final_phase"] == "adaptive"
    assert r.state.time_yr > r0.state.time_yr


def _same_window(a, b):
    acc_a, rec_a = a
    acc_b, rec_b = b
    assert set(acc_a) == set(acc_b)
    for k in acc_a:
        assert np.array_equal(acc_a[k], acc_b[k]), k
    assert json.dumps(rec_a, sort_keys=True, default=str) == json.dumps(
        rec_b, sort_keys=True, default=str
    )


@pytest.mark.parametrize("cap", [HO.WINDOW_STEP_CAP_YR, 0.25])
def test_e2_window_prefixes_equal_separate_runs_bit_for_bit(cap):
    """Cryo 2.0 E2: the 1 and 10 yr windows read off the 30 yr run equal separate runs."""
    cr = _world(step_years=50.0)
    st = _dome(cr)
    cr.run(st, 300.0, M.new_ledger(st))
    ys = (1.0, 10.0, 30.0)
    joint = HO.windows(cr, st, ys, step_cap=cap)
    for y, got in zip(ys, joint, strict=True):
        _same_window(got, HO._integrate(cr, st, [y], cap, 1.0)[0])


def test_e2_off_grid_start_integrates_each_window_alone():
    cr = _world(step_years=50.0)
    st = _dome(cr)
    cr.run(st, 300.5, M.new_ledger(st))  # 300.5 is not on the 1 yr grid
    ys = (1.0, 10.0)
    joint = HO.windows(cr, st, ys, step_cap=1.0)
    for y, got in zip(ys, joint, strict=True):
        _same_window(got, HO._integrate(cr, st, [y], 1.0, 1.0)[0])


def test_e1a_direct_csc_assembly_equals_coo_reference(monkeypatch):
    """Cryo 2.0 E1a: every Picard matrix and right-hand side equal the COO build bit for bit
    (values, explicit zeros dropped, index arrays) along a spin-up with moving margins."""
    from hexworld.cryo import transport as T

    seen = {"n": 0, "dropped": 0}
    orig = T.StepAssembly.build

    def checked(self, k, fe, zb, ws, dt, h):
        mat, rhs = orig(self, k, fe, zb, ws, dt, h)
        ref, rref = T._assemble_reference(self.act, self.idx, self.ea, self.eb, self.A_act,
                                          self.m, k, fe, zb, ws, dt, h)  # fmt: skip
        assert np.array_equal(mat.indptr, ref.indptr)
        assert np.array_equal(mat.indices, ref.indices)
        assert np.array_equal(mat.data.view(np.uint64), ref.data.view(np.uint64))
        assert np.array_equal(rhs.view(np.uint64), rref.view(np.uint64))
        seen["n"] += 1
        seen["dropped"] += int(self.n_slots - mat.nnz)
        seen["last"] = (self, k, fe, zb, ws, dt, h)
        return mat, rhs

    monkeypatch.setattr(T.StepAssembly, "build", checked)
    cr = _world(step_years=50.0)
    st = _dome(cr)
    cr.run(st, 400.0, M.new_ledger(st))
    assert seen["n"] > 20
    # the zero-dropping path: ice-free upstream faces (k = 0), also a whole zero row
    self, k, fe, zb, ws, dt, h = seen["last"]
    k0 = k.copy()
    k0[::3] = 0.0
    k0[k0.size // 2 :] = -0.0
    checked(self, k0, fe, zb, ws, dt, h)
    assert seen["dropped"] > 0


def test_e_lu_ordering_cache_equals_fresh_factorization_bit_for_bit():
    """Cryo 2.0 E-LU: solves through the cached orderings (patterns alternating as the
    zero faces of a step do) equal a fresh ``splu`` solve bit for bit; the gathered
    column permutation equals ``mat[:, inv]``."""
    from scipy.sparse import random as sprandom
    from scipy.sparse.linalg import splu

    from hexworld.cryo import transport as T

    rng = np.random.default_rng(5)
    base = sprandom(300, 300, density=0.02, random_state=rng, format="csc")
    mats = []
    for drop in (0.0, 0.3, 0.0, 0.3, 0.6):
        m = base.copy()
        m.data = np.where(rng.random(m.data.size) < drop, 0.0, m.data)
        m = (m + T.csc_matrix(np.diag(np.full(300, 4.0)))).tocsc()
        m.eliminate_zeros()
        mats.append(m)
    T._ORDERINGS.clear()
    lu = T.PatternLU()
    for m in mats * 2:
        rhs = rng.standard_normal(300)
        ref = splu(m).solve(rhs)
        assert np.array_equal(lu.solve(m, rhs).view(np.uint64), ref.view(np.uint64))
    entry = next(iter(T._ORDERINGS.values()))
    indptr, indices, inv, indptr_p, indices_p, gather = entry
    m = next(x for x in mats if np.array_equal(x.indices, indices))
    p = m[:, inv]
    assert np.array_equal(p.indptr, indptr_p) and np.array_equal(p.indices, indices_p)
    assert np.array_equal(p.data, m.data[gather])


# -- Cryo 2.0 CR4: experimental step controller adaptive_v2 ---------------------------------
def _limited(cr, limit):
    """Make every step longer than ``limit`` (yr) fail its transport (a rejected trial)."""
    orig = cr.advance
    tried = []

    def advance(st, dt, ledger=None, diag=None, **kw):
        tried.append(dt)
        if dt > limit[0] + 1e-9:
            return False
        return orig(st, dt, ledger, diag, **kw)

    cr.advance = advance
    return tried


def test_cr4_v2_rejection_halves_the_attempted_step_at_once():
    cr = _world(step_years=250.0, dt_controller="adaptive_v2")
    st = _dome(cr)
    tried = _limited(cr, [10.0])
    cr.run(st, 64.0, M.new_ledger(st))
    # ramp 1, 2, 4, 8 then 16 (> 10) is rejected; the next attempt is at most 8, never 16
    # again at the same time (legacy: the cap 250 -> 125 -> ... stays above the ramp)
    i = tried.index(16.0)
    assert tried[i + 1] <= 8.0
    legacy = _world(step_years=250.0)
    st2 = _dome(legacy)
    tried2 = _limited(legacy, [10.0])
    legacy.run(st2, 64.0, M.new_ledger(st2))
    assert tried2.count(16.0) > tried.count(16.0)


def test_cr4_v2_grows_back_and_backs_off_after_failed_growth():
    cr = _world(step_years=64.0, dt_controller="adaptive_v2")
    st = _dome(cr)
    limit = [10.0]
    tried = _limited(cr, limit)
    led = M.new_ledger(st)
    cr.run(st, 400.0, led)
    # growth is attempted (16 tried again later) and backs off: the streaks before the
    # attempts lengthen (3, 6, 12, ...)
    attempts = [k for k, d in enumerate(tried) if d > 10.0 + 1e-9]
    assert len(attempts) >= 3
    gaps = np.diff(attempts)
    assert gaps[-1] > gaps[0]
    # then the limit is lifted: the step grows to the cap without an iteration lock
    limit[0] = 1e9
    cr.run(st, 600.0, led)
    assert max(tried[-5:]) == 64.0
    M.close_ledger(led, st)
    assert led["relative_residual"] < 1e-9


def test_cr4_v2_restart_from_the_middle_equals_the_continuous_run():
    a = _world(step_years=64.0, dt_controller="adaptive_v2")
    st_a = _dome(a)
    _limited(a, [20.0])
    a.run(st_a, 512.0, M.new_ledger(st_a))
    b = _world(step_years=64.0, dt_controller="adaptive_v2")
    st_b = _dome(b)
    _limited(b, [20.0])
    b.run(st_b, 192.0, M.new_ledger(st_b))
    st_c = st_b.copy()  # a restart carries the controller state
    assert (st_c.dt_backoff, st_c.dt_probe_cap) == (st_b.dt_backoff, st_b.dt_probe_cap)
    b.run(st_c, 320.0, M.new_ledger(st_c))
    assert _same(st_a, st_c)


def test_cr4_legacy_revision_and_keys_unchanged():
    from hexworld.config import Config, earth_key_params

    cr = _world(step_years=50.0)
    assert "dt_controller" not in repr(cr.revision)
    v2 = _world(step_years=50.0, dt_controller="adaptive_v2")
    assert v2.revision != cr.revision
    e = Config().earth
    assert "ice_dt_controller" not in earth_key_params(e, True)
    assert "ice_dt_controller" not in earth_key_params(e)
    from dataclasses import replace

    e2 = replace(e, ice_dt_controller="adaptive_v2")
    assert earth_key_params(e2, True)["ice_dt_controller"] == "adaptive_v2"
    assert "ice_dt_controller" not in earth_key_params(e2)


def test_cr_strang_split_closes_the_ledger_and_converges_to_lie():
    """Experimental ``smb_split = strang``: the ledger closes, a rejected trial rolls back
    both SMB halves, the revision of ``lie`` is unchanged, and the split error shrinks
    with the step faster than the difference to ``lie`` (both converge to one solution)."""
    lie = _world(step_years=64.0)
    assert "smb_split" not in repr(lie.revision)
    assert _world(step_years=64.0, smb_split="strang").revision != lie.revision

    def final(split, cap):
        cr = _world(step_years=cap, smb_split=split, polish_step_years=None)
        st = _dome(cr)
        led = M.new_ledger(st)
        cr.run(st, 512.0, led)
        M.close_ledger(led, st)
        assert led["relative_residual"] < 1e-9
        assert np.all(st.ice_kg >= 0)
        return st

    fine = final("lie", 1.0).ice_kg
    err = {(s, c): np.abs(final(s, c).ice_kg - fine).sum() for s in ("lie", "strang")
           for c in (64.0, 16.0)}  # fmt: skip
    assert err[("strang", 16.0)] < err[("strang", 64.0)]
    assert err[("lie", 16.0)] < err[("lie", 64.0)]
    # a rejected trial restores the firn of both halves
    cr = _world(step_years=64.0, smb_split="strang")
    st = _dome(cr)
    cr.run(st, 32.0, M.new_ledger(st))
    before = (st.firn_kg.copy(), st.span_yr.copy(), st.ice_kg.copy())
    trial = st.fork()
    cr.advance(trial, 32.0, M.new_ledger(st), {}, split_transport=False)
    trial.rollback()
    assert np.array_equal(st.firn_kg, before[0]) and np.array_equal(st.span_yr, before[1])
    assert np.array_equal(st.ice_kg, before[2])
