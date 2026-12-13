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


def _research_users(name):
    """Pipeline files naming a research module. Since A3 (decision 035) only the
    experimental AUTO path (``cryo/auto_init.py``) may use it, and the stage imports that
    module lazily, inside the ``auto_experimental`` branch only."""
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "hexworld"
    allowed = {"seed_plus.py", "seed_select.py", "auto_init.py"}
    users = [p for p in src.rglob("*.py")
             if p.name not in allowed and name in p.read_text(encoding="utf-8")]  # fmt: skip
    stage = (src / "cryo" / "stage.py").read_text(encoding="utf-8")
    top = [ln for ln in stage.splitlines() if "auto_init" in ln and not ln.startswith(" ")]
    return users, top


def test_not_imported_by_the_pipeline():
    users, top = _research_users("seed_plus")
    assert users == []
    assert top == []  # no top-level import of the AUTO path in the stage


# -- A′ (docs/cryo4/BENCHMARK_PLAN.md section 10) -----------------------------------------
def o2_operator(geom, bed, bal, sigma=0.0):
    from hexworld.cryo import model as M

    n = geom.n
    frc = M.Forcing(
        t_m=np.full((12, n), -10.0),
        p_m=np.zeros((12, n)),
        sub_m=np.zeros((12, n)),
        lat_deg=np.full(n, 60.0),
        sigma_m=np.full(n, sigma),
        z_m=bed.astype(float),
        land=np.ones(n, bool),
        ocean=np.zeros(n, bool),
        lake=np.zeros(n, bool),
        water_surface_m=np.zeros(n),
    )
    cr = M.Cryosphere(geom, frc, M.CryoParams(flow=True))

    def source_of(h):
        h = np.maximum(h, 0.0)
        f = cr.body_fraction(h)
        zb = cr.bed_under_body(h)
        s = zb + np.where(f > 0, h / np.maximum(f, 1e-12), 0.0)
        b = bal(s)
        return np.where(b > 0, b, f * b)

    return SP.OperatorView(cr.body_fraction, cr.bed_under_body, source_of)


def o1_operator(bed, fixed):
    one = np.ones(bed.size)
    return SP.OperatorView(lambda h: one, lambda h: bed, lambda h: fixed)


def massif(spacing=4.0):
    geom, x, y = window(64, 64, spacing)
    bed = gauss(x, y, 0, 0, 2500, 25e3)
    return geom, x, y, bed


def test_a2_contract_and_operator_consistency():
    geom, x, y, bed = massif()
    bal = elev_balance(0.005, 1600)
    op = o2_operator(geom, bed, bal)
    r = SP.balance_flux_seed_v2(geom, bed, bal, op)
    check_contract(geom, r)
    b = r.budget
    # the routed graph closes; every ice cell solves its operator equation for its inflow
    assert abs(b["residual_m3"]) <= 1e-10 * b["accumulation_m3"]
    assert b["cell_residual_max_rel"] <= 1e-6
    assert b["status"] in ("CONVERGED", "NOT_CONVERGED") and b["iterations"] <= SP.K_MAX
    # the seed is close to balance through the operator itself (D0: |net| ~ 10 x accumulation)
    q, _ = SP.operator_check(geom, r.h, op)
    assert abs(q["net_over_acc"]) < 0.05


def test_a2_o1_no_partial_cover_margin_melt():
    """O1 (f = 1): a tongue cannot be partly covered; the inflow melts at the margin."""
    geom, x, y = window(64, 64, 4)
    rr = np.hypot(x, y)
    bed = np.zeros(geom.n)
    fixed = np.where(rr < 40e3, 0.3, -20.0)
    op = o1_operator(bed, fixed)
    r = SP.balance_flux_seed_v2(geom, bed, lambda s: fixed.copy(), op)
    check_contract(geom, r)
    assert r.budget["margin_melt_cells"] > 0
    assert np.all(r.h[rr > 44e3] == 0.0)  # nothing seeded beyond one ring past the ELA


def test_a2_fill_does_not_ratchet():
    """A closed depression is filled to its spill level once, not raised every iteration."""
    geom, x, y, bed = massif()
    bed = bed - 600.0 * np.exp(-((x - 12e3) ** 2 + y**2) / (2 * 3e3**2))  # overdeepening
    bal = elev_balance(0.005, 1600)
    op = o2_operator(geom, bed, bal)
    r = SP.balance_flux_seed_v2(geom, bed, bal, op)
    vols = [h["volume_m3"] for h in r.budget["history"]]
    assert max(vols[2:]) <= 1.1 * vols[2]
    assert r.h.max() < 2000.0


@pytest.mark.parametrize("b0", [-1.0, -0.01])
def test_a2_no_phantom_ice(b0):
    geom, x, y, bed = massif()

    def bal(s):
        return np.full(np.shape(s), b0)

    r = SP.balance_flux_seed_v2(geom, bed, bal, o2_operator(geom, bed, bal))
    assert r.seed_kg == 0.0 and not r.systems


def test_a2_small_glacier_and_selector_inputs():
    geom, x, y = window(64, 64, 4)
    bed = gauss(x, y, 0, 0, 2700, 4e3)
    bal = elev_balance(0.005, 2300)
    op = o2_operator(geom, bed, bal)
    r = SP.balance_flux_seed_v2(geom, bed, bal, op)
    assert r.seed_kg > 0
    q, tend = SP.operator_check(geom, r.h, op)
    assert np.isfinite(q["J"]) and tend.shape == (geom.n,)
    empty, _ = SP.operator_check(geom, np.zeros(geom.n), op)
    assert empty["J"] == 0.0 and empty["cells"] == 0


def test_a2_deterministic():
    geom, x, y, bed = massif()
    bed = bed + 80 * np.sin(x / 5e3)
    bal = elev_balance(0.005, 1600)
    op = o2_operator(geom, bed, bal)
    a = SP.balance_flux_seed_v2(geom, bed, bal, op)
    b = SP.balance_flux_seed_v2(geom, bed, bal, op)
    assert a.sha() == b.sha()


def test_readiness_metrics_beside_j():
    """User decision on H3, item 4: J unchanged, tail and margin metrics reported beside it."""
    geom, x, y, bed = massif()
    bal = elev_balance(0.005, 1600)
    op = o2_operator(geom, bed, bal)
    h = SP.balance_flux_seed_v2(geom, bed, bal, op).h
    q, tend = SP.operator_check(geom, h, op)
    ice = h > 0
    src = np.asarray(op.source_of(h))
    mean_b = np.mean(np.abs(src[ice]))
    assert q["J"] == pytest.approx(np.sqrt(np.mean(tend[ice] ** 2)) / mean_b, rel=1e-12)
    r = np.abs(tend[ice]) / mean_b
    assert q["p95_rel"] <= q["p99_rel"] <= q["max_rel"] == pytest.approx(r.max())
    assert ice[q["max_cell"]] and abs(tend[q["max_cell"]]) / mean_b == pytest.approx(r.max())
    a = np.asarray(geom.area_m2)
    acc = (np.maximum(src, 0) * a)[ice].sum()
    assert q["integrated_abs_over_acc"] == pytest.approx((np.abs(tend) * a)[ice].sum() / acc)
    m = q["margin"]
    assert 0 < m["cells"] < ice.sum()  # a massif glacier has an interior and a margin
    assert 0.0 <= m["share_of_squared_tendency"] <= 1.0
    # one extreme cell is not hidden by the robust tail: it shows in max_rel
    t2 = tend.copy()
    k = int(np.flatnonzero(ice)[0])
    h2 = h.copy()
    h2[k] += 500.0
    q2, _ = SP.operator_check(geom, h2, op)
    assert q2["max_rel"] > q["max_rel"]
    assert t2.shape == (geom.n,)
