"""Performance 2.0 stage 4: bitwise-safe kernel reuse."""

import numpy as np
import pytest
from scipy.sparse import csc_matrix, identity
from scipy.sparse import random as sprandom
from scipy.sparse.linalg import splu

from hexworld.earth.ocean import LUReuse


def _matrix(seed, n=60):
    rng = np.random.default_rng(seed)
    m = sprandom(n, n, density=0.08, random_state=rng, format="csc")
    return (identity(n, format="csc") * 4.0 + m).tocsc()


def test_lu_reuse_identical_matrix_gives_identical_solution():
    reuse = LUReuse(limit=2)
    a = _matrix(1)
    b = csc_matrix(a.copy())  # equal values, separate arrays
    rhs = np.linspace(-1.0, 1.0, a.shape[0])
    lu_a = reuse(a)
    lu_b = reuse(b)
    assert lu_b is lu_a and reuse.hits == 1 and reuse.misses == 1
    assert np.array_equal(lu_b.solve(rhs), splu(b).solve(rhs))


def test_lu_reuse_any_value_change_refactorises():
    reuse = LUReuse(limit=2)
    a = _matrix(2)
    b = a.copy()
    b.data[5] = np.nextafter(b.data[5], np.inf)  # one ulp
    assert reuse(a) is not reuse(b)
    assert reuse.hits == 0 and reuse.misses == 2


def test_lu_reuse_limit_bounds_kept_factorisations():
    reuse = LUReuse(limit=1)
    a, b = _matrix(3), _matrix(4)
    reuse(a)
    reuse(b)
    assert len(reuse.entries) == 1
    reuse(a)  # evicted: factorised again
    assert reuse.misses == 3
    none = LUReuse(limit=0)
    none(a)
    none(a)
    assert none.hits == 0 and not none.entries


def test_factorize_all_dedupes_and_matches_serial(monkeypatch):
    from hexworld.earth.ocean import factorize_all

    a, b = _matrix(5), _matrix(6)
    mats = [a, b, csc_matrix(a.copy()), b]
    rhs = np.linspace(0.0, 1.0, a.shape[0])
    for n in ("1", "4"):
        monkeypatch.setenv("HEXWORLD_WORKERS", n)
        lus = factorize_all(mats)
        assert lus[0] is lus[2] and lus[1] is lus[3] and lus[0] is not lus[1]
        for lu, m in zip(lus, mats, strict=True):
            assert np.array_equal(lu.solve(rhs), splu(m).solve(rhs))


def test_thread_map_keeps_order_and_worker_setting(monkeypatch):
    from hexworld.perf import parallel

    monkeypatch.setenv("HEXWORLD_WORKERS", "3")
    assert parallel.workers() == 3
    assert parallel.thread_map(lambda x: x * x, range(10)) == [x * x for x in range(10)]
    monkeypatch.setenv("HEXWORLD_WORKERS", "junk")
    assert 1 <= parallel.workers() <= parallel.MAX_DEFAULT


def _lava_whole_lattice(z, lat, volume_m3, h_res0, cool_km, pulses, relax):
    """The lava step on the whole lattice (before Performance 2.0), as the reference."""
    from hexworld.volcanism.lava import SEA_QUENCH

    h = np.zeros(lat.size)
    nb = lat.nb
    valid = nb >= 0
    nbc = np.where(valid, nb, 0)
    hres = h_res0 * np.exp(np.minimum(lat.dist_km / max(cool_km, 0.05), 30.0))
    hres_sea = hres / SEA_QUENCH
    escaped = 0.0
    pulse = volume_m3 / lat.area_m2 / pulses
    for _ in range(pulses):
        h[lat.vent] += pulse
        for _ in range(relax):
            surf = z + h
            res = np.where(surf < 0.0, hres_sea, hres)
            mobile = np.maximum(h - res, 0.0)
            if not mobile.any():
                break
            dh = surf[:, None] - np.where(valid, surf[nbc], np.inf)
            dh = np.where(valid, np.maximum(dh, 0.0), 0.0)
            dh_edge = np.where(lat.edge, mobile, 0.0)
            tot = dh.sum(axis=1) + dh_edge
            out = np.minimum(mobile, 0.5 * np.maximum(dh.max(axis=1), dh_edge))
            out = np.where(tot > 1e-12, out, 0.0)
            if out.max() < 1e-4:
                break
            share = np.where(tot[:, None] > 0, dh / np.maximum(tot[:, None], 1e-30), 0.0)
            flux = out[:, None] * share
            h -= out
            np.add.at(h, nbc[valid], flux[valid])
            lost = out * np.where(tot > 0, dh_edge / np.maximum(tot, 1e-30), 0.0)
            escaped += float(lost.sum())
    return h, escaped


@pytest.mark.parametrize("case", ["cone", "slope_to_sea", "small_lattice_spill"])
def test_lava_on_mobile_cells_is_bitwise_the_whole_lattice_step(case):
    from hexworld.volcanism.lava import Lattice, simulate

    rings, vol, h0, cool = {"cone": (30, 4e7, 3.0, 2.0),
                            "slope_to_sea": (40, 9e7, 2.0, 5.0),
                            "small_lattice_spill": (8, 5e7, 1.0, 50.0)}[case]  # fmt: skip
    lat = Lattice(10.0, 20.0, rings, 500.0)
    rng = np.random.default_rng(7)
    z = 300.0 - 40.0 * lat.dist_km + rng.normal(0.0, 3.0, lat.size)
    if case == "slope_to_sea":
        z = z - 25.0 * lat.x + 200.0
    sim = simulate(z, lat, vol, h0, cool, 40, 15)
    h_ref, esc_ref = _lava_whole_lattice(z, lat, vol, h0, cool, 40, 15)
    assert np.array_equal(sim["thickness_m"], h_ref)
    assert sim["escaped_m3"] == esc_ref * lat.area_m2
    if case == "small_lattice_spill":
        assert esc_ref > 0.0  # the edge drain is exercised


@pytest.mark.parametrize("target,sigma", [(0.01, 0.6), (0.3, 1.2), (0.9, 0.4), (1e-6, 2.0)])
def test_grade_bisection_stops_at_its_fixed_point_with_the_same_intercept(target, sigma):
    import math

    from hexworld.minerals import bodies as B

    body = B.make_body(
        "lens", "L1", "S1", (0.0, 0.0, -300.0), params={"semi_axes_m": (450.0, 200.0, 30.0)}
    )
    got = B.solve_grade_field(body, target, sigma, 2700.0)
    # the full 200 steps of the bisection, as before Performance 2.0
    p, w = body.quadrature(12)
    z = B.CorrelatedField(body.body_id + "/g", (300.0, 150.0, 30.0))(body.to_local(p))
    mass = w * 2700.0

    def mean(mu):
        return float((mass * np.minimum(0.95, np.exp(mu + sigma * z))).sum() / mass.sum())

    lo, hi = math.log(target) - 20.0, math.log(0.95) + 5.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if mean(mid) < target:
            lo = mid
        else:
            hi = mid
    assert got["mu"] == 0.5 * (lo + hi) and got["achieved"] == mean(0.5 * (lo + hi))


def test_niche_score_both_equals_the_two_calls():
    from hexworld.biosphere.production import niche_score, niche_score_both
    from hexworld.biosphere.registry import load

    rng = np.random.default_rng(3)
    env = {"tc": rng.uniform(-40, 30, 500), "tw": rng.uniform(-10, 40, 500),
           "mi": rng.uniform(0, 3, 500), "gdd": rng.uniform(0, 6000, 500),
           "ph": rng.uniform(3, 10, 500), "sal": rng.uniform(0, 20, 500)}  # fmt: skip
    env["mi"][::17] = np.nan
    groups = [g for g in load().groups.values() if g.is_producer]
    assert groups
    for g in groups:
        soft, most = niche_score_both(g.traits["niche"], env)
        np.testing.assert_array_equal(soft, niche_score(g.traits["niche"], env))
        np.testing.assert_array_equal(most, niche_score(g.traits["niche"], env, liebig=True))
