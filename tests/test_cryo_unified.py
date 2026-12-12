"""Unified cryosphere (CRYO-FIX-01, TZ Cryosphere Unification 3.0): U-tests on synthetic
fixtures. World-scale items (U01, U58-U61) are in docs/cryo_unification/REPORT.md."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hexworld.cryo import firn as F
from hexworld.cryo import geometry as G
from hexworld.cryo import model as M
from hexworld.cryo import smb as S
from hexworld.cryo import transport as T
from hexworld.cryo import views as V
from hexworld.geometry import HexLayout
from hexworld.pipeline_v50 import _hex_neighbours

RHO = 917.0


def _world(w=16, h=12, t_ann=-18.0, p_mm=30.0, peak=1500.0, sigma=150.0, coast=2, flow=True,
           **kw):  # fmt: skip
    """A cold island: land in the middle, sea at the left/right edges, a dome of relief."""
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
    p_m = np.full((12, n), p_mm)
    pet = np.where(t_m > 0, 40.0, 5.0)
    f = M.Forcing(
        t_m=t_m, p_m=p_m, sub_m=np.where(t_m < 0, 0.12 * pet, 0.0), lat_deg=np.full(n, 70.0),
        sigma_m=np.full(n, sigma), z_m=np.where(land, z, 0.0), land=land, ocean=~land,
        lake=np.zeros(n, bool), water_surface_m=np.zeros(n),
    )  # fmt: skip
    p = M.CryoParams(flow=flow, **kw)
    return M.Cryosphere(g, f, p, nbr=_hex_neighbours(lay))


@pytest.fixture(scope="module")
def spun():
    cr = _world(max_years=6000.0, min_years=1000.0)
    r = cr.spinup(cr.initial_state("cold_start"))
    return cr, r


def _two_cells(a1=1.0, a2=1.0):
    g = G.CryoGeometry(
        n=2, i=np.array([0]), j=np.array([1]), length_m=np.array([40e3]),
        face_m=np.array([23e3]), area_m2=np.array([a1, a2]) * 1.4e9, seam=np.array([False]),
        wrap_x=False, spacing_m=40e3,
    )  # fmt: skip
    return g


def _flow(g, h, land=None, ocean=None, dt=10.0, f=1.0, zb=0.0):
    n = g.n
    land = np.ones(n, bool) if land is None else land
    ocean = np.zeros(n, bool) if ocean is None else ocean
    return T.step(g, h, lambda x: np.full(n, f) * (x > 0) + 0.0, lambda x: np.full(n, zb), land,
                  ocean, np.zeros(n, bool), np.zeros(n), dt)  # fmt: skip


# -- transport (D2) ------------------------------------------------------------------------------
def test_u03_u10_donor_spreads_gradually_and_conserves_mass():
    g = _two_cells()
    h0 = np.array([1000.0, 0.0])
    h1, info = _flow(g, h0, dt=50.0)
    assert 0.0 < h1[0] < 1000.0 and h1[1] > 0.0  # no full deletion, no teleport
    assert (h1 * g.area_m2).sum() == pytest.approx((h0 * g.area_m2).sum(), rel=1e-12)
    assert info["clamp_correction_m3"] == 0.0


def test_u11_unequal_areas_conserve_kg_and_thickness_responds_inversely():
    g = _two_cells(1.0, 4.0)
    h0 = np.array([800.0, 0.0])
    h1, _ = _flow(g, h0, dt=50.0)
    moved = (h0[0] - h1[0]) * g.area_m2[0]
    assert h1[1] * g.area_m2[1] == pytest.approx(moved, rel=1e-9)
    assert h1[1] == pytest.approx((h0[0] - h1[0]) / 4.0, rel=1e-9)


def test_u14_many_outgoing_edges_cannot_overspend_the_donor():
    lay = HexLayout(5, 5, 40.0, 0.0, 0.0)
    g = G.build(lay)
    h0 = np.zeros(g.n)
    h0[12] = 3000.0  # centre
    h1, info = T.step(g, h0, lambda x: np.ones(g.n), lambda x: np.zeros(g.n),
                      np.ones(g.n, bool), np.zeros(g.n, bool), np.zeros(g.n, bool),
                      np.zeros(g.n), 5000.0)  # fmt: skip
    assert h1.min() >= 0.0
    assert (h1 * g.area_m2).sum() == pytest.approx((h0 * g.area_m2).sum(), rel=1e-9)


def test_u16_sea_receiver_is_calving_booked_once():
    g = _two_cells()
    land = np.array([True, False])
    h1, info = _flow(g, np.array([900.0, 0.0]), land=land, ocean=~land, dt=200.0)
    lost = (900.0 - h1[0]) * g.area_m2[0]
    assert h1[1] == 0.0  # the sea holds no grounded ice
    assert info["calving_sea_m3"].sum() == pytest.approx(lost, rel=1e-9)
    assert info["calving_lake_m3"].sum() == 0.0


def test_u16_water_is_never_a_donor_even_below_sea_level():
    """A coastal cell whose bed lies far below the sea surface: the lagged upstream may flip
    the sign of the solved flux; the sea must not give ice it does not have."""
    g = _two_cells()
    land = np.array([True, False])
    n = 2
    h1, info = T.step(g, np.array([50.0, 0.0]), lambda x: np.ones(n), lambda x: np.full(n, -500.0),
                      land, ~land, np.zeros(n, bool), np.zeros(n), 500.0)  # fmt: skip
    assert info["calving_sea_m3"].min() >= 0.0
    assert (h1 * g.area_m2).sum() + info["calving_sea_m3"].sum() == pytest.approx(
        50.0 * g.area_m2[0], rel=1e-12
    )


def test_u17_closed_region_transport_sums_to_zero(spun):
    cr, r = spun
    h = r.state.ice_kg / (RHO * cr.A)
    land = cr.land
    h2, info = T.step(cr.g, h, cr.body_fraction, cr.bed_under_body, land, np.zeros(cr.n, bool),
                      np.zeros(cr.n, bool), np.zeros(cr.n), 100.0)  # fmt: skip
    assert (h2 * cr.A).sum() + info["clamp_correction_m3"] == pytest.approx(
        (h * cr.A).sum(), rel=1e-10
    )


def test_transport_rejects_pile_ups_by_splitting_the_step():
    """A long linearised step must not stack the ice of a dome into one cell."""
    cr = _world(max_years=1.0)
    h = np.where(cr.land, 2500.0, 0.0)
    h_new, info = cr.transport(h, 250.0)
    top = h.copy()
    np.maximum.at(top, cr.g.i, h[cr.g.j])
    np.maximum.at(top, cr.g.j, h[cr.g.i])
    assert (h_new <= M.PILEUP_RATIO * top + M.PILEUP_M + 1e-6).all() or info["unconverged_substeps"]


# -- geometry (D7) -------------------------------------------------------------------------------
def test_u19_u20_planet_seam_and_poles():
    w, h = 24, 12
    lay = SimpleNamespace(width=w, height=h, spacing_km=100.0)
    lat = np.repeat(np.linspace(85.0, -85.0, h), w)
    g = G.build(lay, lat, planet=True)
    assert g.validate() == []
    assert g.wrap_x and g.seam.any()
    a, b = g.i[g.seam], g.j[g.seam]
    cols = {(int(x) % w, int(y) % w) for x, y in zip(a, b, strict=True)}
    assert all({c1, c2} == {0, w - 1} for c1, c2 in cols)  # first <-> last column only
    deg = np.bincount(np.concatenate([g.i, g.j]), minlength=g.n)
    assert deg.max() <= 6  # no all-to-all pole row
    # a cell area shrinks towards the pole but never reaches zero
    row_a = g.area_m2.reshape(h, w)[:, 0]
    assert row_a[0] < row_a[h // 2] and row_a.min() > 0


def test_u22_zero_area_fails_validation():
    g = _two_cells()
    bad = G.CryoGeometry(g.n, g.i, g.j, g.length_m, g.face_m, np.array([0.0, 1e9]), g.seam,
                         False, g.spacing_m)  # fmt: skip
    assert "zero_or_invalid_area" in bad.validate()


def test_u23_nan_forcing_is_an_explicit_failure():
    cr = _world(max_years=1.0)
    f = cr.f
    p = f.p_m.copy()
    p[3, np.nonzero(f.land)[0][0]] = np.nan
    bad = M.Forcing(f.t_m, p, f.sub_m, f.lat_deg, f.sigma_m, f.z_m, f.land, f.ocean, f.lake,
                    f.water_surface_m)  # fmt: skip
    with pytest.raises(S.ForcingError) as e:
        M.Cryosphere(cr.g, bad, cr.p, nbr=cr.nbr)
    assert "invalid_precip" in e.value.reasons


# -- firn (U40-U41) ------------------------------------------------------------------------------
def test_u40_firn_step_conserves_mass_for_any_dt():
    rng = np.random.default_rng(1)
    F0 = rng.uniform(0, 5e3, 50)
    S0 = rng.uniform(0, 80, 50)
    a = rng.uniform(0, 300, 50)
    tc = rng.uniform(20, 120, 50)
    for dt in (0.5, 1.0, 37.0, 250.0):
        F1, S1, ice = F.step(F0, S0, a, dt, tc)
        assert np.allclose(F1 + ice, F0 + a * dt, rtol=1e-12, atol=1e-9)
        assert (F1 >= 0).all() and (ice >= 0).all() and (S1 <= tc + 1e-9).all()


def test_u41_no_ice_before_close_off_then_ice_forms():
    tc = 60.0
    Fm, Sp, total = 0.0, 0.0, 0.0
    for _ in range(59):
        Fm, Sp, ice = F.step(Fm, Sp, 100.0, 1.0, tc)
        total += float(ice)
    assert total == 0.0
    for _ in range(40):
        Fm, Sp, ice = F.step(Fm, Sp, 100.0, 1.0, tc)
        total += float(ice)
    assert total > 0.0 and float(Fm) == pytest.approx(100.0 * tc, rel=0.02)


# -- spin-up, ledger, status (D1, D3) ------------------------------------------------------------
def test_u46_full_ledger_closes_and_has_no_unbooked_sink(spun):
    _cr, r = spun
    L = r.ledger
    assert L["relative_residual"] < 1e-9
    assert "retreat" not in " ".join(L)  # no end-of-run deletion (D1)
    assert L["clamp_correction_kg"] <= 1e-9 * L["throughput_kg"]


def test_u02_same_inputs_give_the_same_revision_and_state(spun):
    cr, r = spun
    cr2 = _world(max_years=6000.0, min_years=1000.0)
    r2 = cr2.spinup(cr2.initial_state("cold_start"))
    assert r2.state.revision == r.state.revision
    assert np.array_equal(r2.state.ice_kg, r.state.ice_kg)


def test_u43_max_years_is_not_convergence():
    cr = _world(max_years=60.0, min_years=500.0, window_years=30.0)
    r = cr.spinup(cr.initial_state("cold_start"))
    assert r.status == "MAX_YEARS_NOT_CONVERGED"


def test_u42_restart_split_matches_a_continuous_run():
    cr = _world(max_years=1.0)
    a = cr.initial_state("cold_start")
    b = a.copy()
    cr.run(a, 900.0)
    cr.run(b, 500.0)  # a window boundary (multiple of the longest step)
    b = b.copy()  # restart from the saved state, no second seed
    cr.run(b, 400.0)
    assert a.time_yr == b.time_yr
    assert np.array_equal(a.ice_kg, b.ice_kg)
    assert np.array_equal(a.firn_kg, b.firn_kg) and b.seed_kg == 0.0


def test_u45_dt_and_half_dt_both_conserve():
    out = []
    for step in (100.0, 50.0):
        cr = _world(max_years=1.0, step_years=step)
        st = cr.initial_state("cold_start")
        led = M.new_ledger(st)
        cr.run(st, 1500.0, led)
        out.append((M.close_ledger(led, st)["relative_residual"], st.mass_kg()))
    assert out[0][0] < 1e-9 and out[1][0] < 1e-9
    assert out[0][1] == pytest.approx(out[1][1], rel=0.1)  # bounded difference


def test_u04_u08_relic_loses_mass_only_by_booked_ablation():
    """A seeded 770 m column in a climate with a small negative balance thins by its melt
    and sublimation only; nothing resets it after the run."""
    cr = _world(t_ann=-4.0, p_mm=8.0, flow=False, max_years=1.0)
    seed = np.where(cr.land, 770.0, 0.0)
    st = cr.initial_state(seed_thickness_m=seed)
    led = M.new_ledger(st)
    cr.run(st, 200.0, led)
    led = M.close_ledger(led, st)
    assert 0 < st.ice_kg.sum() < seed @ (cr.A * RHO)
    assert led["relative_residual"] < 1e-9


def test_u34_u35_cold_dry_stays_bare_cold_snowy_grows():
    dry = _world(t_ann=-25.0, p_mm=0.3, max_years=1.0)
    st = dry.initial_state("cold_start")
    dry.run(st, 2000.0)
    assert st.ice_kg.sum() == 0.0
    wet = _world(t_ann=-25.0, p_mm=40.0, max_years=1.0)
    st = wet.initial_state("cold_start")
    wet.run(st, 2000.0)
    assert st.ice_kg.sum() > 0.0


def test_u37_surface_rise_cools_the_facets_once():
    t = np.full((12, 1), -5.0)
    p = np.full((12, 1), 20.0)
    kf = np.ones((9, 12, 1))
    sp = S.SMBParams()
    a = S.annual(t, p, np.zeros((12, 1)), np.array([0.0]), kf, sp)
    b = S.annual(t, p, np.zeros((12, 1)), np.array([0.0]), kf, sp, rise_m=np.array([1000.0]))
    assert (b["t_mean"] - a["t_mean"]) == pytest.approx(np.full((9, 1), -6.5), abs=1e-9)


# -- views: units, forms, actual cover (D4-D6) ---------------------------------------------------
def test_u30_volume_area_reconstructs_the_stored_mass(spun):
    cr, r = spun
    v = V.derive(cr, r.state, r.diag)
    rec = (v["dense_ice_thickness_on_body_m"] * v["body_area_m2"] * RHO).sum()
    assert rec == pytest.approx(r.state.ice_kg.sum(), rel=1e-9)
    cell = (v["land_ice_thickness_m"] * v["cell_area_m2"] * RHO).sum()
    assert cell == pytest.approx(r.state.ice_kg.sum(), rel=1e-9)


def test_u55_surface_categories_partition_the_cell(spun):
    cr, r = spun
    v = V.derive(cr, r.state, r.diag)
    tot = (v["body_fraction_cell"] + v["standalone_firn_fraction_cell"]
           + v["perennial_snow_fraction_cell"])  # fmt: skip
    assert tot.max() <= 1.0 + 1e-9
    assert (v["firn_on_glacier_fraction_cell"] <= v["body_fraction_cell"] + 1e-9).all()
    assert all(np.isfinite(v[k]).all() for k in ("body_fraction_cell", "cell_area_m2"))


def test_u28_potential_without_reservoir_makes_no_cover():
    cr = _world(max_years=1.0)
    st = cr.initial_state("cold_start")  # nothing accumulated yet
    v = V.derive(cr, st)
    assert v["accumulation_potential_fraction"].max() > 0.0
    assert v["body_fraction_cell"].max() == 0.0 and (v["ice_id"] == -1).all()


def test_u25_standalone_firn_is_not_a_glacier():
    cr = _world(max_years=1.0, flow=False)
    st = cr.initial_state("cold_start")
    cr.run(st, 10.0)  # firn only: younger than the close-off age
    v = V.derive(cr, st)
    assert st.ice_kg.sum() == 0.0 and st.firn_kg.sum() > 0.0
    assert (v["ice_form"] == 0).all() and not v["bodies"]


def test_u33_forms_come_from_connected_bodies(spun):
    cr, r = spun
    v = V.derive(cr, r.state, r.diag)
    has = v["body_fraction_cell"] > 0
    assert ((v["ice_form"] > 0) == has).all()  # no body -> no form, a body -> a form
    assert (v["ice_id"][has] >= 0).all() and (v["ice_id"][~has] == -1).all()
    assert {b["form"] for b in v["bodies"]} <= set(V.FORMS[1:4])


def test_u24_zero_mass_has_no_nan_fractions():
    cr = _world(max_years=1.0)
    v = V.derive(cr, cr.initial_state("cold_start"))
    for k in ("body_fraction_cell", "standalone_firn_fraction_cell",
              "perennial_snow_fraction_cell", "dense_ice_thickness_on_body_m"):  # fmt: skip
        assert np.isfinite(v[k]).all()


def test_unit_allocation_keeps_the_cell_fractions():
    from hexworld.pipeline_v50 import allocate_cover

    uh = np.array([0, 0, 0, 1, 1])
    w = np.array([0.5, 0.3, 0.2, 0.6, 0.4])
    z = np.array([100.0, 900.0, 500.0, 10.0, 20.0])
    body, firn, snow, left = allocate_cover(uh, w, z, 2, (np.array([0.4, 1.2]),
                                                          np.array([0.2, 0.0]),
                                                          np.array([0.1, 0.0])))  # fmt: skip
    assert body[1] == 1.0 and body[2] == pytest.approx(0.5)  # the highest units first
    assert np.bincount(uh, w * body) == pytest.approx([0.4, 1.0])
    assert np.bincount(uh, w * firn)[0] == pytest.approx(0.2)
    assert left == pytest.approx([0.0, 0.2])  # more ice than dry land: reported
    assert (body + firn + snow <= 1.0 + 1e-12).all()


def test_d9_body_balance_terms_close():
    """D9: snowfall - melt - sublimation of the body equals its published SMB."""
    cr = _world(t_ann=-6.0, flow=False)
    st = cr.initial_state("cold_start", seed_thickness_m=np.where(cr.land, 300.0, 0.0))
    diag = {}
    cr.advance(st, 5.0, None, diag)
    v = V.derive(cr, st, diag)
    b = v["body_fraction_cell"] > 0
    lhs = v["body_snowfall_mm_yr"] - v["body_melt_mm_yr"] - v["body_sublimation_mm_yr"]
    assert b.any() and (v["body_melt_mm_yr"][b] > 0).any()
    assert np.allclose(lhs[b], v["body_smb_mm_yr"][b], rtol=1e-9, atol=1e-6)


def test_u09_numerical_dust_is_a_booked_sink():
    """U09: a vanishing stock clears the geometry and its mass is accounted, not lost."""
    cr = _world(t_ann=-40.0, flow=False)
    st = cr.initial_state("cold_start")
    c = int(np.nonzero(cr.land)[0][0])
    dust = 0.1 * M.ICE_DUST_M * RHO * cr.A[c]  # 0.1 micrometre over the cell
    st.ice_kg[c] = dust
    led = M.new_ledger(st)
    cr.advance(st, 1e-6, led)  # a tiny step: the ablation takes almost nothing
    led = M.close_ledger(led, st)
    assert st.ice_kg[c] == 0.0 and led["dust_removed_kg"] > 0.99 * dust
    assert led["relative_residual"] < 1e-12
    v = V.derive(cr, st)
    assert v["ice_form"][c] == 0 and v["body_fraction_cell"][c] == 0


def _old_local_geometry(cr, h):
    """The closures of ``_local_geometry`` before Performance 2.0 stage 5 (reference)."""
    g, p = cr.g, cr.p
    near = T.ring_masks(g, (np.asarray(h) > 0) & cr.land, 2)[2]
    sub = np.nonzero(near & cr.land)[0]
    pos = cr.on_pos[sub]
    z = np.asarray(cr.f.z_m, dtype=np.float64)
    A_s = cr.A[sub]
    h_bury = np.maximum(p.bury_sigma_k * cr.sigma[sub], p.bury_min_m)
    w_sorted = M.FACET_W[cr.order[:, pos]]
    cum = np.cumsum(w_sorted, axis=0)
    dz_sorted = M.FACET_DZ[cr.order[:, pos]]
    sig = cr.sigma[sub]

    def f_sub(hs):
        hs = np.maximum(hs, 0.0)
        v_km3 = hs * A_s / 1e9
        f_va = np.where(v_km3 > 0, (np.maximum(v_km3, 0) / p.va_c_km) ** (1.0 / p.va_gamma),
                        0.0) / (A_s / 1e6)  # fmt: skip
        f = np.clip(np.maximum(f_va, hs / h_bury), 0.0, 1.0)
        return np.where(hs > 0, f, 0.0)

    def f_of(hh):
        out = np.zeros(cr.n)
        out[sub] = f_sub(np.asarray(hh, dtype=np.float64)[sub])
        return out

    def zb_of(hh):
        out = z.copy()
        fs = f_sub(np.asarray(hh, dtype=np.float64)[sub])
        cov = np.clip((fs[None, :] - (cum - w_sorted)) / w_sorted, 0.0, 1.0)
        mean_dz = (cov * w_sorted * dz_sorted).sum(axis=0)
        mean_dz = np.where(fs > 0, mean_dz / np.maximum(fs, 1e-12), 0.0)
        ramp = np.clip(fs / M.BED_RAMP_F, 0.0, 1.0)
        out[sub] = z[sub] + ramp * mean_dz * sig
        return out

    return f_of, zb_of


def test_local_geometry_is_bitwise_the_reference_one(spun):
    """Stage 5: the body fraction shared by f_of/zb_of and the facets sorted only under ice
    give the same bits as before, also when the thickness changes between calls."""
    cr, r = spun
    h = r.state.ice_kg / (RHO * cr.A)
    rng = np.random.default_rng(5)
    f_new, zb_new = cr._local_geometry(h)
    f_old, zb_old = _old_local_geometry(cr, h)
    trial = [h, h * 0.5, np.where(rng.random(cr.n) < 0.3, 0.0, h), h * 1.7, h]
    for hh in trial:
        for _ in range(2):  # the same thickness twice: the shared fraction is reused
            a, b = f_new(hh), f_old(hh)
            assert np.array_equal(a.view(np.int64), b.view(np.int64))
            a, b = zb_new(hh), zb_old(hh)
            assert np.array_equal(a.view(np.int64), b.view(np.int64))
