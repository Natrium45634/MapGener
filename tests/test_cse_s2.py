"""CSE C4a-1, second candidate S2: the balance-flux dome on a small flat-bed disk (unit test;
the pre-registered matrix is in tools/cse/c4a_s2.py)."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "cryo3"))


def _disk(L=40e3, res=4.0, M=0.3, b_out=None):
    import minilab as ML

    from hexworld.cryo_state import sheet_s1 as S1
    from hexworld.cryo_state import sheet_s2 as S2

    g = ML.window(56, 56, res)
    n = g.geom.n
    r = np.hypot(g.x, g.y)
    allowed = r < L
    one, bed = np.ones(n), np.zeros(n)
    b = np.full(n, M) if b_out is None else np.where(r < 0.6 * L, M, b_out)
    op = SimpleNamespace(f_of=lambda h: one, zb_of=lambda h: bed, source_of=lambda h: b)
    ring2, _sp = S1.second_ring(g.x, g.y, g.nbr)
    out = S2.build_sheet(g.geom, g.x, g.y, g.nbr, ring2, allowed, op)
    return g, r, allowed, out, ML


def test_vialov_disk_converges_closes_and_is_near_exact():
    g, r, allowed, out, ML = _disk()
    assert out.status == "CONVERGED"
    assert abs(out.ledger["closure_rel"]) <= 1e-9 and out.ledger["blocked_m3_yr"] == 0.0
    assert (out.h[~allowed] == 0).all() and (out.h >= 0).all() and np.isfinite(out.h).all()
    # every accumulated cubic metre leaves through the Vialov-Nye margin
    acc = float((0.3 * g.geom.area_m2)[allowed].sum())
    assert abs(out.ledger["terminal_flux_m3_yr"] / acc - 1.0) < 1e-9
    exact = ML.vialov(r, M=0.3, L=40e3)
    inner = allowed & (r < 40e3 - 8e3)
    rel = np.abs(out.h[inner] - exact[inner]) / exact[inner]
    assert np.median(rel) < 0.1


def test_ablation_margin_ends_inside_the_area_and_conserves_mass():
    g, r, allowed, out, _ML = _disk(b_out=-2.0)
    assert out.status == "CONVERGED"
    led = out.ledger
    assert abs(led["closure_rel"]) <= 1e-9
    assert led["terminal_flux_m3_yr"] == 0.0  # the flux is ablated before the contour
    assert led["terminus_cells"] > 0
    assert (out.h[allowed & (r > 0.9 * 40e3)] == 0).all()  # the front is not the contour


def test_deterministic():
    _g, _r, _a, o1, _ML = _disk()
    _g, _r, _a, o2, _ML = _disk()
    assert np.array_equal(o1.h, o2.h)
