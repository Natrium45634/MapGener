"""CSE C4a-1: the S1 plastic surface on a chain of cells (exact on a flat bed)."""

import numpy as np

from hexworld.cryo_state import sheet_s1 as S1


def _chain(n, dx=10e3):
    x = np.arange(n) * dx
    y = np.zeros(n)
    # a chain: the four unused directions point at the cell itself (not a grid edge)
    nbr = np.repeat(np.arange(n)[:, None], 6, axis=1)
    nbr[0, 0] = -1
    nbr[-1, 1] = -1
    nbr[1:, 0] = np.arange(n - 1)
    nbr[:-1, 1] = np.arange(1, n)
    ring2 = -np.ones((n, 6), np.int64)
    return x, y, nbr, ring2, dx


def test_flat_bed_matches_the_plastic_profile_exactly():
    n = 21
    x, y, nbr, ring2, dx = _chain(n)
    tau = 50e3
    s, H = S1.plastic_surface(x, y, nbr, ring2, np.ones(n, bool), np.zeros(n), tau, dx)
    c = tau / (S1.RHO_ICE * S1.G)
    k = np.minimum(np.arange(n), np.arange(n)[::-1])  # cells from the nearer margin
    exact = np.sqrt(2 * c * (0.5 * dx + k * dx))
    assert np.allclose(H, exact, rtol=1e-12)
    assert np.allclose(s, H)


def test_nunatak_and_determinism():
    n = 21
    x, y, nbr, ring2, dx = _chain(n)
    bed = np.zeros(n)
    bed[10] = 5000.0  # a peak above any plastic surface
    body = np.ones(n, bool)
    s1, H1 = S1.plastic_surface(x, y, nbr, ring2, body, bed, 50e3, dx)
    s2, H2 = S1.plastic_surface(x, y, nbr, ring2, body, bed, 50e3, dx)
    assert H1[10] == 0.0 and s1[10] == 5000.0
    assert np.array_equal(H1, H2) and np.array_equal(s1, s2)
    assert np.isfinite(H1).all() and (H1 >= 0).all()


def test_outside_body_is_empty():
    n = 11
    x, y, nbr, ring2, dx = _chain(n)
    body = np.zeros(n, bool)
    body[3:8] = True
    s, H = S1.plastic_surface(x, y, nbr, ring2, body, np.zeros(n), 50e3, dx)
    assert (H[~body] == 0).all() and np.isnan(s[~body]).all() and (H[body] > 0).all()
