"""GWC-C1.1: the conservative_v1_1 candidate (edge gradient, planet seam, physical scale)."""

from __future__ import annotations

import numpy as np
import pytest

from hexworld.geometry import HexLayout
from hexworld.stages import orography as O
from hexworld.views import hex_gradient


def _plane(layout, ax=0.7, ay=-0.3):
    hx, hy = layout.centers()
    return 500.0 + ax * hx + ay * hy


def test_ls_gradient_equals_legacy_inside():
    lay = HexLayout(24, 18, 40.0, 0.0, 0.0)
    rng = np.random.default_rng(1)
    z = rng.normal(0, 300, (18, 24))
    gx0, gy0 = hex_gradient(z, lay)
    gx1, gy1 = O.hex_gradient_ls(z, lay)
    inner = (slice(1, -1), slice(1, -1))
    np.testing.assert_allclose(gx1[inner], gx0[inner], rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(gy1[inner], gy0[inner], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("spacing", [10.0, 40.0])
def test_ls_gradient_exact_on_a_plane_everywhere(spacing):
    lay = HexLayout(15, 11, spacing, 100.0, 50.0)
    gx, gy = O.hex_gradient_ls(_plane(lay), lay)
    np.testing.assert_allclose(gx, 0.7, rtol=1e-9)
    np.testing.assert_allclose(gy, -0.3, atol=1e-9)
    # the legacy one halves the slope on the edge
    gx0, _ = hex_gradient(_plane(lay), lay)
    assert abs(gx0[5, 0] - 0.7) > 0.1


def test_ls_gradient_wrap_is_shift_invariant():
    lay = HexLayout(32, 12, 40.0, 0.0, 0.0)
    rng = np.random.default_rng(2)
    z = rng.normal(0, 300, (12, 32))
    gx, gy = O.hex_gradient_ls(z, lay, wrap=True)
    gxs, gys = O.hex_gradient_ls(np.roll(z, 6, axis=1), lay, wrap=True)
    np.testing.assert_allclose(np.roll(gx, 6, axis=1), gxs, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(np.roll(gy, 6, axis=1), gys, rtol=1e-12, atol=1e-12)


def test_candidate_on_a_uniform_slope_has_no_edge_strip():
    lay = HexLayout(30, 24, 40.0, 0.0, 0.0)
    z = _plane(lay, 0.8, 0.0)
    p = np.full(z.shape, 700.0)
    u = np.full(z.shape, 8.0)
    v = np.zeros(z.shape)
    sea = np.zeros(z.shape, bool)
    out = O.candidate_v1_1(p, u, v, z, sea, lay, 0.6)
    np.testing.assert_allclose(out, out[12, 15], rtol=1e-9)


def test_candidate_planet_seam_is_shift_invariant():
    lay = HexLayout(32, 14, 40.0, 0.0, 0.0)
    rng = np.random.default_rng(3)
    z = np.maximum(rng.normal(300, 400, (14, 32)), 0.0)
    p = np.full(z.shape, 900.0)
    u = np.full(z.shape, 7.0)
    v = np.full(z.shape, -2.0)
    sea = z <= 0
    a = O.candidate_v1_1(p, u, v, z, sea, lay, 0.6, wrap=True)
    roll = lambda x: np.roll(x, 10, axis=1)  # noqa: E731
    b = O.candidate_v1_1(p, u, v, roll(z), roll(sea), lay, 0.6, wrap=True)
    np.testing.assert_allclose(roll(a), b, rtol=1e-12)


def test_mode_is_known_to_the_config():
    from hexworld.config import OROGRAPHY_MODES

    assert "conservative_v1_1" in OROGRAPHY_MODES
    assert "conservative_v1_1" in O.MODES
    assert O.ALGORITHMS["conservative_v1"] == "conservative_v1"
