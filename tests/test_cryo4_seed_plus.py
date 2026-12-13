"""Cryo 4.0 H1: checks of the D0+ A balance-flux seed (docs/cryo4/BENCHMARK_PLAN.md 9.5).

No time integration: the seed is an initial condition only.
"""

import math
import pathlib

import numpy as np
import pytest

from hexworld.cryo import geometry as G
from hexworld.cryo import seed_plus as SP
from hexworld.geometry import HexLayout


def window(half_x_km, half_y_km, spacing_km):
    w = int(round(2 * half_x_km / (1.5 * spacing_km / math.sqrt(3)))) + 1
    h = int(round(2 * half_y_km / spacing_km)) + 1
    lay = HexLayout(w, h, spacing_km, 0.0, 0.0)
    geom = G.build(lay)
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    x, y = lay.center(cols, rows)
    x = np.asarray(x, float) * 1e3
    y = np.asarray(y, float) * 1e3
    return geom, x - x.mean(), y - y.mean()


def elev_balance(beta, ela, bmax=1.0):
    return lambda s: np.minimum(beta * (np.asarray(s) - ela), bmax)


def gauss(x, y, cx, cy, amp, sig):
    return amp * np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * sig**2))


def check_contract(geom, r, land=None):
    n = geom.n
    assert r.h.shape == (n,)
    assert np.all(np.isfinite(r.h))
    assert np.all(r.h >= 0)
    if land is not None:
        assert np.all(r.h[~land] == 0)
    kg = float((SP.RHO_ICE * r.h * geom.area_m2).sum())
    assert abs(kg - r.seed_kg) <= 1e-12 * max(kg, 1.0)
    assert r.physical_time_yr == 0.0
    for name in SP.UNKNOWN_FIELDS:
        assert np.all(np.isnan(r.unknown[name]))


def budget_closes(r, rel=1e-10):
    b = r.budget
    return abs(b["residual_m3"]) <= rel * max(b["accumulation_m3"], 1.0)


def test_confluence_budget_and_flux_conservation():
    geom, x, y = window(40, 40, 2)
    # two peaks draining into one valley that leaves towards -y
    bed = gauss(x, y, -12e3, 12e3, 2200, 7e3) + gauss(x, y, 12e3, 12e3, 2200, 7e3)
    bed = bed + 0.01 * (y + 40e3)
    r = SP.balance_flux_seed(geom, bed, elev_balance(0.005, 1500))
    check_contract(geom, r)
    assert budget_closes(r)
    # every unit sent downslope is received: sum q_in == sum of routed q_out
    routed = r.q_out.sum() - r.budget["edge_out_m3"]
    assert abs(r.q_in.sum() - routed) <= 1e-9 * r.q_out.sum()
    # the two flows merge into one system
    assert len([s for s in r.systems if s["method"] == "A"]) == 1


def test_divide_splits_flux_symmetrically():
    geom, x, y = window(40, 20, 2)
    bed = 2000.0 * np.exp(-(x**2) / (2 * 8e3**2))  # a ridge along y
    r = SP.balance_flux_seed(geom, bed, elev_balance(0.005, 1200), params=SP.SeedParams())
    check_contract(geom, r)
    assert budget_closes(r)
    west = float((r.h * geom.area_m2)[x < -2e3].sum())
    east = float((r.h * geom.area_m2)[x > 2e3].sum())
    assert west > 0 and east > 0
    assert abs(west - east) / (west + east) < 0.15  # hex offsets break exact symmetry


def test_dome_peak_near_centre():
    geom, x, y = window(40, 40, 2)
    bed = gauss(x, y, 0, 0, 2500, 12e3)
    r = SP.balance_flux_seed(geom, bed, elev_balance(0.005, 1600))
    check_contract(geom, r)
    c = int(np.argmax(r.h + bed))
    assert math.hypot(x[c], y[c]) <= 2 * 2e3 + 1


def test_tongue_partial_cover():
    geom, x, y = window(40, 40, 2)
    bed = gauss(x, y, 0, 0, 2500, 12e3)
    bal = elev_balance(0.005, 1600)
    r = SP.balance_flux_seed(geom, bed, bal)
    term = (r.phi > 0) & (r.phi < 1)
    assert term.any()
    assert np.all(r.h[term] <= r.H[term] + 1e-9)
    # ice reaches below the bare equilibrium line (the tongue D0 leaves out)
    assert np.any((r.h > 0) & (bed < 1600))


def test_flat_plateau_and_flat_fallback():
    geom, x, y = window(30, 30, 2)
    # flat plateau above the ELA with steep ablating flanks: eps-fill routes the flats
    rr = np.hypot(x, y)
    bed = np.where(rr < 12e3, 2000.0, np.maximum(2000.0 - 0.15 * (rr - 12e3), 0.0))
    r = SP.balance_flux_seed(geom, bed, elev_balance(0.005, 1500))
    check_contract(geom, r)
    assert budget_closes(r)
    assert np.all(r.h[rr < 10e3] > 0)
    # a fully flat window above the ELA: no terminus, flux leaves at the edge -> D0 fallback
    flat = np.full(geom.n, 2000.0)
    h_d0 = np.full(geom.n, 50.0)
    r2 = SP.balance_flux_seed(geom, flat, elev_balance(0.005, 1500), h_d0=h_d0)
    assert r2.systems and all(s["method"] == "fallback-D0" for s in r2.systems)
    assert np.array_equal(r2.h, h_d0)
    check_contract(geom, r2)


def test_routing_follows_ice_surface_not_bed():
    geom, x, y = window(30, 20, 2)
    bed = 1000.0 + 0.002 * x  # bed rises towards +x
    surface = 3000.0 - 0.008 * x  # thick ice surface falls towards +x
    h_d0 = surface - bed
    p = SP.SeedParams(iterations=1)

    def bal(s):
        return np.full(np.shape(s), 0.1)

    on_ice = SP.balance_flux_seed(geom, bed, bal, h_d0=h_d0, params=p)
    on_bed = SP.balance_flux_seed(geom, bed, bal, h_d0=None, params=p)
    east = x > 25e3
    west = x < -25e3
    assert on_ice.q_in[east].sum() > 10 * on_ice.q_in[west].sum()
    assert on_bed.q_in[west].sum() > 10 * on_bed.q_in[east].sum()


def test_sink_calving_closes_budget():
    geom, x, y = window(30, 30, 2)
    bed = gauss(x, y, 0, 0, 2500, 10e3) - 200.0
    sea = bed < 0
    r = SP.balance_flux_seed(geom, bed, elev_balance(0.01, 0.0), land=~sea, sink=sea)
    check_contract(geom, r, land=~sea)
    assert r.budget["sink_out_m3"] > 0
    assert budget_closes(r)


@pytest.mark.parametrize("b0", [-1.0, -0.01])
def test_no_phantom_ice(b0):
    """H01 (balance < 0 everywhere) and H02 (cold and dry): the seed is empty."""
    geom, x, y = window(30, 30, 4)
    bed = gauss(x, y, 0, 0, 2500, 10e3)
    r = SP.balance_flux_seed(geom, bed, lambda s: np.full(np.shape(s), b0))
    assert r.seed_kg == 0.0 and not r.systems
    check_contract(geom, r)


def test_small_glacier_is_seeded():
    """H17: a single peak with a few accumulation cells keeps its glacier."""
    geom, x, y = window(64, 64, 4)
    bed = gauss(x, y, 0, 0, 2700, 4e3)
    bal = elev_balance(0.005, 2300)
    r = SP.balance_flux_seed(geom, bed, bal)
    assert 1 <= int((bal(bed) > 0).sum()) <= 6
    assert r.seed_kg > 0
    assert int((r.h > 0).sum()) >= int((bal(bed) > 0).sum())
    assert budget_closes(r)


def test_deterministic():
    geom, x, y = window(30, 30, 2)
    bed = gauss(x, y, 0, 0, 2500, 10e3) + 50 * np.sin(x / 3e3)
    bal = elev_balance(0.005, 1500)
    a = SP.balance_flux_seed(geom, bed, bal)
    b = SP.balance_flux_seed(geom, bed, bal)
    assert a.sha() == b.sha()


def test_not_imported_by_the_pipeline():
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "hexworld"
    users = [
        p
        for p in src.rglob("*.py")
        if p.name != "seed_plus.py" and "seed_plus" in p.read_text(encoding="utf-8")
    ]
    assert users == []
