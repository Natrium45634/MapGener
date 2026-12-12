"""Performance 2.0 stage 4: bitwise-safe kernel reuse."""

import numpy as np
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
