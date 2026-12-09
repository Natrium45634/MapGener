"""GWC-C1 (TZ §6.1): conservative orographic redistribution, unit and property tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hexworld.config import ClimateParams, Config, ConfigError
from hexworld.geometry import HexLayout
from hexworld.pipeline_v4 import v4_stage_keys
from hexworld.stages import orography as O
from hexworld.stages.climate import Latitude, hex_climate, world_climate

W, H = 30, 24
L = HexLayout(W, H, 40.0, 0.0, 0.0)
N = W * H
CALM = np.zeros(N)
SIG, RAD = 120.0, 360.0


def idx(col, row):
    return row * W + col


def run(p0, praw, land=None, method="fft", u=CALM, v=CALM, **kw):
    land = np.ones(N, bool) if land is None else land
    kw.setdefault("sigma_km", SIG)
    kw.setdefault("radius_km", RAD)
    return O.redistribute(p0, praw, land, L, wind_u=u, wind_v=v, method=method, **kw)


def ledger_ok(d, rtol=1e-10):
    thr = max(d["input_m3"], d["output_m3"])
    assert abs(d["mass_residual_m3"]) <= 1e-6 + rtol * thr, d
    assert d["negative_count"] == 0 and d["nonfinite_count"] == 0


@pytest.mark.parametrize("method", O.METHODS)
def test_flat_field_is_unchanged(method):
    p0 = np.full(N, 500.0)
    p1, d = run(p0, p0.copy(), method=method)
    assert np.array_equal(p1, p0)
    assert d["redistributed_m3"] == 0.0 and d["rounds"] == 0
    ledger_ok(d)


@pytest.mark.parametrize("method", O.METHODS)
def test_one_donor_one_receiver(method):
    p0 = np.full(N, 100.0)
    praw = p0.copy()
    praw[idx(10, 10)] = 40.0  # wants to give 60 mm
    praw[idx(11, 10)] = 200.0  # wants 100 mm
    p1, d = run(p0, praw, method=method)
    assert p1[idx(10, 10)] == pytest.approx(40.0, rel=1e-9)
    assert p1[idx(11, 10)] == pytest.approx(160.0, rel=1e-9)  # gets all the 60 there is
    others = np.ones(N, bool)
    others[[idx(10, 10), idx(11, 10)]] = False
    assert np.allclose(p1[others], 100.0, rtol=0, atol=1e-9)
    vol = O.cell_area_m2(L)[0] * 1e-3
    assert d["unmet_receiver_demand_m3"] == pytest.approx(40.0 * vol, rel=1e-9)
    assert d["unused_donor_budget_m3"] == pytest.approx(0.0, abs=1e-6 * vol)
    ledger_ok(d)


def test_different_areas_keep_volume_not_depth():
    p0 = np.full(N, 100.0)
    praw = p0.copy()
    praw[idx(10, 10)] = 40.0
    praw[idx(11, 10)] = 400.0
    area = np.full(N, 1e9)
    area[idx(11, 10)] = 3e9  # the receiver is three times larger
    p1, d = run(p0, praw, area_m2=area)
    # 60 mm over 1e9 m2 = 6e7 m3 spread over 3e9 m2 = 20 mm
    assert p1[idx(10, 10)] == pytest.approx(40.0, rel=1e-9)
    assert p1[idx(11, 10)] == pytest.approx(120.0, rel=1e-9)
    ledger_ok(d)


@pytest.mark.parametrize("method", O.METHODS)
def test_many_donors_one_receiver_caps_at_demand(method):
    p0 = np.full(N, 100.0)
    praw = p0.copy()
    rec = idx(15, 12)
    praw[rec] = 130.0  # small demand
    for c, r in ((14, 12), (16, 12), (15, 11), (15, 13), (13, 12), (17, 12)):
        praw[idx(c, r)] = 50.0  # big budgets
    p1, d = run(p0, praw, method=method)
    assert p1[rec] == pytest.approx(130.0, rel=1e-9)  # never more than the legacy wish
    assert d["unmet_receiver_demand_m3"] == pytest.approx(0.0, abs=1e-3)
    assert d["unused_donor_budget_m3"] > 0
    assert (p1[praw < p0] <= 100.0 + 1e-9).all() and (p1[praw < p0] >= 50.0 - 1e-9).all()
    ledger_ok(d)


@pytest.mark.parametrize("method", O.METHODS)
def test_one_donor_many_receivers_prefers_near_and_upwind(method):
    p0 = np.full(N, 100.0)
    praw = p0.copy()
    don = idx(15, 12)
    praw[don] = 10.0  # 90 mm to give
    near_w, far_w, near_e = idx(13, 12), idx(9, 12), idx(17, 12)
    for j in (near_w, far_w, near_e):
        praw[j] = 1000.0  # demands far above the budget
    east = np.full(N, 8.0)  # wind from the west: upwind of the donor is the west
    p1, d = run(p0, praw, u=east, v=CALM, method=method)
    gain = p1 - p0
    assert gain[near_w] > gain[far_w] > 0  # nearer gets more
    assert gain[near_w] > gain[near_e] >= 0  # upwind (windward slope) gets more
    assert p1[don] == pytest.approx(10.0, rel=1e-9)  # whole budget placed
    ledger_ok(d)


def test_no_donors_or_no_receivers_change_nothing():
    p0 = np.full(N, 300.0)
    up = p0 * 1.3
    p1, d = run(p0, up)
    assert np.array_equal(p1, p0)
    assert d["unmet_receiver_demand_m3"] == pytest.approx(d["demand_m3"])
    down = p0 * 0.7
    p1, d = run(p0, down)
    assert np.array_equal(p1, p0)
    assert d["unused_donor_budget_m3"] == pytest.approx(d["donor_budget_m3"])
    assert d["legacy_artificial_gain_m3"] < 0


def test_zero_precipitation_and_all_sea():
    z = np.zeros(N)
    p1, d = run(z, z)
    assert np.array_equal(p1, z)
    ledger_ok(d)
    p0 = np.full(N, 800.0)
    praw = p0 * np.linspace(0.5, 1.5, N)
    p1, d = run(p0, praw, land=np.zeros(N, bool))
    assert np.array_equal(p1, p0)  # the sea is never touched
    assert d["input_m3"] == 0.0 and d["output_m3"] == 0.0


@pytest.mark.parametrize("method", O.METHODS)
def test_island_exchanges_only_with_its_own_land_and_sea_is_unchanged(method):
    land = np.zeros(N, bool)
    for c in range(12, 16):
        for r in range(10, 14):
            land[idx(c, r)] = True
    rng = np.random.default_rng(3)
    p0 = rng.uniform(300, 900, N)
    praw = p0 * rng.uniform(0.5, 1.5, N)
    p1, d = run(p0, praw, land=land, method=method)
    assert np.array_equal(p1[~land], p0[~land])
    vol = O.cell_area_m2(L)
    assert np.sum(p1[land] * vol[land]) == pytest.approx(np.sum(p0[land] * vol[land]), rel=1e-12)
    ledger_ok(d)


@pytest.mark.parametrize("method", O.METHODS)
def test_nothing_moves_beyond_the_radius(method):
    p0 = np.full(N, 100.0)
    praw = p0.copy()
    praw[idx(2, 12)] = 50.0
    praw[idx(25, 12)] = 150.0  # 23 columns * 34.6 km ~ 800 km away
    p1, d = run(p0, praw, method=method, radius_km=360.0)
    assert np.array_equal(p1, p0)
    p1, d = run(p0, praw, method=method, sigma_km=300.0, radius_km=1000.0)
    assert p1[idx(25, 12)] > 100.0
    ledger_ok(d)


@pytest.mark.parametrize("method", O.METHODS)
def test_closed_window_and_planet_wrap(method):
    p0 = np.full(N, 100.0)
    praw = p0.copy()
    praw[idx(0, 12)] = 50.0
    praw[idx(W - 1, 12)] = 150.0  # neighbours only across the seam of a planet
    p1, d = run(p0, praw, method=method, radius_km=100.0, sigma_km=40.0)
    assert np.array_equal(p1, p0)  # a closed window: no flux around the edge
    lat = np.repeat(np.linspace(-60, 60, H), W)
    p1, d = run(p0, praw, method=method, radius_km=100.0, sigma_km=40.0, planet=True,
                lat_deg=lat)  # fmt: skip
    assert p1[idx(W - 1, 12)] > 100.0 and p1[idx(0, 12)] < 100.0
    vol = O.cell_area_m2(L, lat, planet=True)
    assert np.sum(p1 * vol) == pytest.approx(np.sum(p0 * vol), rel=1e-12)
    ledger_ok(d)
    spec = O.OrographySpec("conservative_v1", 120.0, 360.0, planet=True)
    assert O.combine([d], spec, L)["boundary_policy"] == "planet_periodic_x"
    spec = O.OrographySpec("conservative_v1", 120.0, 360.0)
    year = O.combine([d], spec, L)
    assert year["boundary_policy"] == "closed_window"
    assert year["year"]["boundary_in_m3"] == 0.0 == year["year"]["boundary_out_m3"]


def test_halo_window_matches_the_large_field_far_from_its_edge():
    """A window cut from a larger field gives the same result where the cut is farther
    than the reach of the bounded rounds (3 rounds of pull/push/pull, each <= radius)."""
    big_w, big_h = 100, 90
    big = HexLayout(big_w, big_h, 40.0, 0.0, 0.0)
    rng = np.random.default_rng(5)
    p0 = rng.uniform(200, 1200, big_w * big_h)
    praw = p0 * rng.uniform(0.6, 1.4, big_w * big_h)
    u = rng.normal(2, 3, big_w * big_h)
    v = rng.normal(0, 3, big_w * big_h)
    kw = dict(sigma_km=40.0, radius_km=80.0, period_share=0.25)
    land = np.ones(big_w * big_h, bool)
    pb, _ = O.redistribute(p0, praw, land, big, wind_u=u, wind_v=v, **kw)
    c0, r0, cw, ch = 18, 15, 64, 60  # even column offset keeps the column parity
    sub = (np.arange(r0, r0 + ch)[:, None] * big_w + np.arange(c0, c0 + cw)[None, :]).ravel()
    small = HexLayout(cw, ch, 40.0, 0.0, 0.0)
    ps, _ = O.redistribute(p0[sub], praw[sub], land[sub], small, wind_u=u[sub],
                           wind_v=v[sub], **kw)  # fmt: skip
    halo = 3 * 3 * 3  # rounds * passes * reach in hexes (80 km: <= 3 columns of 34.6 km)
    inner = np.zeros((ch, cw), bool)
    inner[halo : ch - halo, halo : cw - halo] = True
    far = inner.ravel()
    assert far.sum() > 0
    assert np.allclose(ps[far], pb[sub][far], rtol=1e-9, atol=1e-9)
    assert not np.allclose(ps, pb[sub])  # the edge itself does differ (closed window)


def test_fft_matches_the_pair_reference_and_is_deterministic():
    rng = np.random.default_rng(7)
    land = rng.random(N) < 0.7
    p0 = rng.uniform(100, 1500, N)
    praw = p0 * np.clip(rng.normal(1, 0.3, N), 0.4, 1.6)
    u, v = rng.normal(3, 4, N), rng.normal(0, 4, N)
    a, da = run(p0, praw, land, "pairs", u, v, period_share=0.25)
    b, db = run(p0, praw, land, "fft", u, v, period_share=0.25)
    c, _ = run(p0, praw, land, "fft", u, v, period_share=0.25)
    assert np.allclose(a, b, rtol=1e-9, atol=1e-9)
    assert np.array_equal(b, c)  # bit-identical on a repeat
    ledger_ok(da)
    ledger_ok(db)
    # donors only lose, receivers only gain and never beyond the legacy wish
    don, rec = land & (praw < p0), land & (praw > p0)
    assert (b[don] <= p0[don] + 1e-9).all() and (b[rec] >= p0[rec] - 1e-9).all()
    assert (b[rec] <= praw[rec] * (1 + 1e-9)).all()
    assert (b[don] >= praw[don] * (1 - 1e-9)).all()


def test_invalid_input_raises_never_zeroes():
    p0 = np.full(N, 100.0)
    bad = p0.copy()
    bad[5] = np.nan
    with pytest.raises(O.OrographyError):
        run(bad, p0)
    with pytest.raises(O.OrographyError):
        run(p0, bad)
    sea = np.ones(N, bool)
    sea[5] = False
    run(bad, p0, land=sea)  # NaN on the sea is not exchanged: allowed
    with pytest.raises(O.OrographyError):
        run(p0, p0, area_m2=np.zeros(N))
    with pytest.raises(O.OrographyError):
        run(-p0, p0)
    with pytest.raises(O.OrographyError):
        run(p0, p0, sigma_km=0.0)
    with pytest.raises(O.OrographyError):
        run(p0, p0, method="dense")
    with pytest.raises(O.OrographyError):
        run(p0, p0, planet=True)  # a planet needs the latitude
    with pytest.raises(O.OrographyError):
        run(p0[:10], p0[:10])


# -- config, keys and the two modes in one process ----------------------------------------
def test_config_modes_and_validation():
    c = Config()
    assert c.hydrology.orography_mode == "legacy"
    data = c.to_dict()
    for k in ("orography_mode", "orography_sigma_km", "orography_radius_km"):
        data["hydrology"].pop(k)
    assert Config.from_dict(data).hydrology == c.hydrology  # missing field = legacy
    with pytest.raises(ConfigError):
        replace(c, hydrology=replace(c.hydrology, orography_mode="dense"))
    with pytest.raises(ConfigError):
        replace(c, hydrology=replace(c.hydrology, orography_sigma_km=0.0))
    with pytest.raises(ConfigError):
        hy = replace(c.hydrology, orography_sigma_km=300.0, orography_radius_km=200.0)
        replace(c, hydrology=hy)
    ok = replace(c, hydrology=replace(c.hydrology, orography_mode="conservative_v1"))
    spec = O.spec_from_config(ok)
    assert spec.conservative and spec.sigma_km == 120.0 and not spec.planet


def test_stage_keys_legacy_unchanged_conservative_separate():
    c = Config()
    hist = {"v3_raster": "abc"}
    legacy = v4_stage_keys(c, hist, 0.0)
    # sigma / radius of the legacy mode are not read: they do not change its keys
    c2 = replace(c, hydrology=replace(c.hydrology, orography_sigma_km=50.0))
    assert v4_stage_keys(c2, hist, 0.0) == legacy
    cons = replace(c, hydrology=replace(c.hydrology, orography_mode="conservative_v1"))
    k = v4_stage_keys(cons, hist, 0.0)
    assert k["v4_climate"] == legacy["v4_climate"]  # the world climate is shared
    assert k["v4_evolution"] != legacy["v4_evolution"]
    assert k["v4_network"] != legacy["v4_network"]
    cons2 = replace(cons, hydrology=replace(cons.hydrology, orography_radius_km=400.0))
    assert v4_stage_keys(cons2, hist, 0.0)["v4_evolution"] != k["v4_evolution"]
    # the TG2 engine and the precipitation coupling are independent settings
    assert c.erosion.engine == cons.erosion.engine
    assert c.atmosphere == cons.atmosphere


def _ridge_world():
    grid = {"x0_km": 0.0, "y0_km": 0.0, "cell_km": 60.0}
    ny, nx = 64, 160
    cols = np.arange(nx)[None, :].repeat(ny, axis=0).astype(float)
    z = np.where(cols < 30, -3000.0, 200.0)
    z = z + np.where(cols >= 30, 3000.0 * np.exp(-(((cols - 60.0) / 4.0) ** 2)), 0.0)
    lat = Latitude(45.0, 0.5 * ny * grid["cell_km"], 111.2, False)
    wc = world_climate(ClimateParams(), grid, z, 0.0, lat)
    layout = HexLayout(60, 40, 40.0, 2000.0, 1100.0)
    hx, hy = layout.centers()
    zh = np.where(hx < 1900.0, -3000.0, 200.0) + 3000.0 * np.exp(-(((hx - 3600.0) / 240.0) ** 2))
    return wc, layout, zh


def test_two_modes_in_one_process_and_the_hex_climate_ledger():
    wc, layout, zh = _ridge_world()
    a1 = hex_climate(ClimateParams(), wc, layout, zh, 0.0)
    spec = O.OrographySpec("conservative_v1", 120.0, 360.0)
    c1 = hex_climate(ClimateParams(), wc, layout, zh, 0.0, orography=spec)
    a2 = hex_climate(ClimateParams(), wc, layout, zh, 0.0)
    a3 = hex_climate(ClimateParams(), wc, layout, zh, 0.0, orography=O.OrographySpec())
    for k in a1:
        assert np.array_equal(a1[k], a2[k], equal_nan=True), k
        assert np.array_equal(a1[k], a3[k], equal_nan=True), k
    assert a1.orography is None and a3.orography is None
    oro = c1.orography
    assert oro["orography_mode"] == "conservative_v1"
    assert oro["orography_algorithm_version"] == O.ALGORITHM_VERSION
    assert len(oro["periods"]) == 4
    y = oro["year"]
    assert abs(y["mass_residual_rel"]) <= 1e-8
    assert y["redistributed_m3"] > 0
    # the land keeps the sampled water of the world raster, the legacy factor does not
    sea = zh <= 0.0
    land = ~sea
    area = layout.hex_area_km2 * 1e6
    p_c = float(c1["precipitation_mm_yr"][land].astype(np.float64).sum()) * area
    assert p_c * 1e-3 == pytest.approx(y["input_m3"], rel=1e-5)  # float32 layer
    # the stored (float32) year is checked separately against rtol 1e-6 (TZ §7.1)
    assert y["stored_dtype"] == "float32" and y["stored_rtol"] == 1e-6
    assert abs(y["stored_residual_rel"]) <= 1e-6
    assert y["stored_m3"] == pytest.approx(p_c * 1e-3, rel=1e-12)
    assert np.array_equal(c1["precipitation_mm_yr"][sea], a1["precipitation_mm_yr"][sea])
    assert y["legacy_artificial_gain_m3"] == pytest.approx(y["raw_m3"] - y["input_m3"])
    # the windward slope still gets wetter than the lee (the signal is kept)
    hx, _ = layout.centers()
    wind = land & (hx > 3300) & (hx < 3550)
    lee = land & (hx > 3650) & (hx < 3900)
    assert c1["precipitation_mm_yr"][wind].mean() > c1["precipitation_mm_yr"][lee].mean()
