"""Natural hazards 1.0: formula checks and conservation on small synthetic inputs.

Kept short on purpose: no world generation here; the atlas on real worlds is checked by
hand (docs/hazards/acceptance.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hexworld.geometry import HexLayout
from hexworld.hazards import climate, core, dust, extra, seismic, volcano


def test_probability_rate_and_return_period():
    assert core.prob_from_rate(1.0, 1.0) == pytest.approx(0.63212056, abs=1e-8)  # H04
    assert core.rate_from_prob(core.prob_from_rate(0.01, 50.0), 50.0) == pytest.approx(0.01)
    assert core.return_period_yr(0.1, 50.0) == pytest.approx(474.56, abs=0.1)  # S07
    assert core.return_period_yr(0.02, 50.0) == pytest.approx(2474.9, abs=0.2)
    assert core.affected_fraction(1.0, 541.27) == pytest.approx(0.0018475, rel=1e-4)  # H07
    assert core.load_on_hex_kg_m2(5.0e8, 541.27) == pytest.approx(0.924, abs=1e-3)  # V09


def test_ash_mass_conserved_and_follows_wind():
    lay = HexLayout(60, 40, 10.0, 0.0, 0.0)
    out, led = volcano.ash_footprint(lay, 300.0, 200.0, 1.0e11, 15000.0, 20.0, 0.0)
    assert led.relative_residual() < 1e-9  # ledger closes
    assert out.sum() + led.boundary_out_kg + led.airborne_kg == pytest.approx(1.0e11, rel=1e-9)
    hx, hy = lay.centers()
    cx = float((hx.ravel() * out).sum() / out.sum())
    assert cx > 300.0 + 10.0  # carried east by a west wind (V06)
    out_n, _ = volcano.ash_footprint(lay, 300.0, 200.0, 1.0e11, 15000.0, 0.0, 20.0)
    cy = float((hy.ravel() * out_n).sum() / out_n.sum())
    assert cy < 200.0 - 10.0  # a south wind carries it north (map y grows south)
    # an atlas cut is stated as truncated mass, never lost
    _, led_cut = volcano.ash_footprint(lay, 300.0, 200.0, 1.0e9, 15000.0, 20.0, 0.0,
                                       cut_kg_m2=0.05)  # fmt: skip
    assert led_cut.truncated_kg > 0 and led_cut.relative_residual() < 1e-9


def test_no_ash_without_tephra_and_potassium_bounded():
    lay = HexLayout(10, 10, 10.0, 0.0, 0.0)
    out, led = volcano.ash_footprint(lay, 50.0, 50.0, 0.0, 0.0, 5.0, 5.0)
    assert out.sum() == 0 and led.emitted_kg == 0  # deep vent: no tephra, no ash
    out_e, led_e = volcano.ash_footprint(lay, 50.0, 50.0, 1.0e9, 0.0, 5.0, 5.0)
    assert led_e.relative_residual() < 1e-9 and out_e.max() > 0.9e9  # effusive: at the vent
    load = np.array([0.0, 1.0, 50.0, 500.0])
    k_in, k_rel, damage, delta = volcano.soil_effect(load, "basalt", 25.0, 2000.0, 100.0)
    assert np.all(k_rel <= k_in + 1e-12)  # V14
    assert np.all(np.abs(delta) <= 1.0)
    assert damage[-1] >= damage[1]


def test_climate_passport_wet_and_dry_seasons():
    days = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=float)
    pet = np.full(12, 120.0)
    # equatorial bimodal rain: two wet seasons (C02)
    p = np.array([60, 60, 250, 260, 240, 60, 50, 50, 230, 250, 240, 60], dtype=float)
    wet, dry = climate.wet_dry_months(p, pet, days)
    assert climate.count_intervals(wet) == 2
    assert climate.cyclic_intervals(wet) == [(2, 4), (8, 10)]
    # desert: no wet month, all dry; rainforest: all wet (C03)
    wet_d, dry_d = climate.wet_dry_months(np.full(12, 2.0), pet, days)
    assert not wet_d.any() and dry_d.all()
    wet_r, _ = climate.wet_dry_months(np.full(12, 300.0), pet, days)
    assert wet_r.all() and climate.cyclic_intervals(wet_r) == [(0, 11)]
    # a season across the new year is one interval
    w = np.zeros(12, dtype=bool)
    w[[10, 11, 0, 1]] = True
    assert climate.cyclic_intervals(w) == [(10, 1)]


def test_cyclone_one_value_per_hex_per_track():
    lay = HexLayout(40, 30, 20.0, 0.0, 0.0)
    pts = [
        {"x_km": 100.0 + 60.0 * k, "y_km": 300.0, "v_ms": 55.0, "status": "tc", "lat": 20.0}
        for k in range(12)
    ]
    land = np.zeros(lay.width * lay.height, dtype=bool)
    best = climate.track_footprint(lay, {"points": pts}, land)
    assert best.max() <= 55.0 * 1.0 + 0.5 * 60.0e3 / 21600.0 + 1e-6  # max, not a sum (C10)
    assert (best >= 32.9).sum() > 0
    best_land = climate.track_footprint(lay, {"points": pts}, ~land)
    assert best_land.max() == pytest.approx(0.8 * best.max(), rel=1e-6)


def test_seismic_moment_and_gutenberg_richter():
    assert float(seismic.mw_from_m0(4.5e19)) == pytest.approx(7.04, abs=0.01)  # S02
    m0_rate = 1.0e19
    mids, rates = seismic.gr_rates(m0_rate, 8.0)
    assert float((rates * seismic.m0_from_mw(mids)).sum()) == pytest.approx(m0_rate, rel=1e-9)
    assert rates[0] > rates[-1]  # S03: GR decreasing, moment balanced
    near = seismic.exceedance_given(7.0, 10.0, 0.1)
    far = seismic.exceedance_given(7.0, 200.0, 0.1)
    assert 0.0 <= far < near <= 1.0  # S04: attenuation with distance


def test_dust_below_threshold_is_zero():
    assert dust.saltation_flux(0.2, 0.25) == 0.0  # D01
    assert dust.saltation_flux(0.5, 0.25) > 0.0
    q, d = dust.weibull_flux_and_days(np.array([1.0, 12.0]), 1e-4, 0.3, 30.0)
    assert q[1] > q[0] >= 0.0 and 0.0 <= d[0] <= d[1] <= 30.0
    wet = dust.threshold_ustar(0.30, 0.2, 0.0)
    assert wet > dust.threshold_ustar(0.0, 0.2, 0.0)  # moisture raises u*t


def test_landslide_critical_angle_physical():
    crit = extra.critical_angle_deg(np.array([1.0, 1.0]), np.array([1500.0, 1500.0]),
                                    np.array([32.0, 32.0]), np.array([0.0, 1.0]))  # fmt: skip
    assert crit[1] < crit[0] < 60.0  # wet soil fails on gentler slopes
    shaken = extra.critical_angle_deg(np.array([1.0]), np.array([1500.0]), np.array([32.0]),
                                      np.array([0.5]), 0.2)  # fmt: skip
    calm = extra.critical_angle_deg(np.array([1.0]), np.array([1500.0]), np.array([32.0]),
                                    np.array([0.5]))  # fmt: skip
    assert shaken[0] < calm[0]
    assert math.isclose(float(extra.steep_share(5.0, 0.0, 30.0, 90.0)), 0.0)


def test_hexes_within_and_lava_length():
    lay = HexLayout(30, 20, 10.0, 0.0, 0.0)
    hx, hy = lay.centers()
    x0, y0 = float(hx[10, 15]), float(hy[10, 15])
    idx, d = core.hexes_within(lay, x0, y0, 0.0)
    assert idx.tolist() == [10 * 30 + 15]  # the hex under the point, always
    idx, d = core.hexes_within(lay, x0, y0, 25.0)
    assert d.max() <= 25.0 and 10 * 30 + 15 in idx.tolist() and idx.size >= 7
    # a small flow is short (its 5 m x 1 km lobe); a large one is cooling-limited
    assert volcano.lava_length_km(1.0e6, "subaerial") == pytest.approx(0.2, rel=1e-6)
    big = volcano.lava_length_km(1.0e10, "subaerial")
    assert 1.0 < big < 2000.0
    assert volcano.lava_length_km(1.0e10, "subglacial") <= big


def test_convection_parcel_and_site_factor():
    t, p = np.array([303.0, 283.0]), np.array([1.0e5, 1.0e5])
    q = 0.8 * climate.sat_mixing_ratio(t, p)
    warm, cold = climate.parcel_t500_k(t, p, q)
    assert warm > cold  # a warm moist parcel stays warmer aloft
    env = climate.env_t500_k(np.array([303.0]), np.array([5600.0]))[0]
    assert warm - env > 0.0  # unstable tropical afternoon: negative lifted index
    assert climate.cape_proxy(-5.0) == pytest.approx(950.0)
    assert float(climate.daily_li_stats(np.array([10.0]))[0]) < 1.0  # stable: ~no CAPE
    # Vs30 from slope: flat plains are soft, steep mountains are rock; soft soil amplifies
    vs = seismic.vs30_from_gradient(np.array([1e-4, 0.02, 0.3]))
    assert vs[0] == pytest.approx(180.0) and vs[2] == pytest.approx(900.0)
    assert seismic.site_factor(vs[0], 0.1) > 1.5 > seismic.site_factor(760.0, 0.1) == 1.0
    assert seismic.site_factor(vs[0], 0.4) < 1.0  # strong shaking: soft soil de-amplifies


def test_lahar_needs_water_and_earthquake_landslide_area():
    from hexworld.hazards import cascades

    assert cascades.landslide_area_km2(7.0) == pytest.approx(10.0**3.54)
    assert cascades.landslide_area_km2(6.0) < cascades.landslide_area_km2(7.0)
    sys_dry = type("S", (), {"radius_km": 5.0, "magma": type("M", (), {"temperature_c": 1000.0})})
    prod = {
        "tephra_bulk_volume_m3": 1.0e8,
        "pdc_share": 0.0,
        "pdc_volume_m3": 0.0,
        "magma_mass_kg": 1.0e11,
    }
    assert volcano.lahar_volume(sys_dry, prod, 0.0, 0.0) == 0.0  # no ice, no rain: no lahar
    assert volcano.lahar_volume(sys_dry, prod, 0.5, 2000.0) > 0.0
