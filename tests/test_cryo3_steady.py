"""Cryo 3.0 C3-2a: experimental steady solvers on small synthetic hex windows (fast)."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

from hexworld.cryo import steady as ST

_P = pathlib.Path(__file__).resolve().parents[1] / "tools" / "cryo3" / "minilab.py"
_spec = importlib.util.spec_from_file_location("c3_minilab", _P)
L = importlib.util.module_from_spec(_spec)
sys.modules["c3_minilab"] = L
_spec.loader.exec_module(L)


def _case(case, res):
    g, bed, prob = L.build(case, res)
    return g, prob


def test_v01_no_ice_under_negative_balance():
    g, prob = _case("V01", 8.0)
    res = ST.solve_d1(prob, np.full(g.geom.n, 50.0))
    assert res.status == "converged"
    assert np.all(res.h == 0.0)


def test_v02b_closed_positive_balance_has_no_steady_state():
    g, prob = _case("V02b", 8.0)
    for solver in (ST.solve_d1, ST.solve_d3, ST.solve_d1_d3):
        assert solver(prob, np.zeros(g.geom.n)).status == "no_steady_state"


@pytest.mark.parametrize("solver", [ST.solve_d1, ST.solve_d3, ST.solve_d1_d3])
def test_v04_vialov_complementarity_and_balance(solver):
    g, prob = _case("V04", 8.0)
    res = solver(prob, np.zeros(g.geom.n))
    assert res.status == "converged"
    h = res.h
    assert h.min() >= 0.0
    r, _q, _s = ST.residual(prob, h)
    vmax, vi, vf = ST.comp_norm(prob, h, r)
    assert vmax <= ST.Options().tol_r
    bal = ST.balance(prob, h)
    assert bal["rel"] < 1e-3
    cmp = L.compare(g, h, L.reference("V04", g))
    assert abs(cmp["volume_rel"]) < 0.15  # 8 km is coarse; the pre-registered gate is at 1 km


def test_d1_and_d3_reach_the_same_state():
    g, prob = _case("V04", 8.0)
    a = ST.solve_d1(prob, np.zeros(g.geom.n)).h
    b = ST.solve_d3(prob, np.zeros(g.geom.n)).h
    A = g.geom.area_m2
    assert abs((A * a).sum() - (A * b).sum()) / (A * a).sum() < 5e-3


def test_jarosch_reference_matches_closed_form_downstream_of_the_step():
    # S9 eq. (56): h = [C (xm + 2x)(xm - x)^2]^(n/(2n+2)) for xs < x < xm
    n, xm, m0, rho, a = 3, 20e3, 2.0, 910.0, 1e-16
    x = np.array([8e3, 12e3, 18e3])
    h, _s, _h = L.jarosch_1d(x, rho=rho, dx=0.25)
    gam = L.gamma(rho=rho, a_yr=a)
    c = (2 * n + 2) / n * (m0 / gam) ** (1 / n) / xm ** ((2 * n - 1) / n) / 6.0
    exact = (c * (xm + 2 * x) * (xm - x) ** 2) ** (n / (2 * n + 2))
    assert np.allclose(h, exact, rtol=1e-4)


def test_radial_reference_margin_is_where_the_flux_vanishes():
    r, H, R = L.radial_steady(L.eismint_mm_b, dr=50.0)
    assert 500e3 < R < 700e3
    assert H[r > R].max() == 0.0 and H[0] > 2000.0


def test_zero_ice_under_positive_balance_violates_complementarity():
    g, _bed, prob = L.build("V05o1", 8.0)
    h = np.zeros(g.geom.n)
    r, _q, src = ST.residual(prob, h)
    assert (src > 0).any()
    worst, v_ice, v_free = ST.comp_norm(prob, h, r)
    assert v_ice == 0.0
    assert v_free >= 0.99  # the accumulation of an ice-free cell is not absorbed
