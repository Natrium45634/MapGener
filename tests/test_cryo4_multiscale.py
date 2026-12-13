"""A2 multiscale seed D (docs/cryo4/BENCHMARK_PLAN.md section 14.1): conservative transfer."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


def test_transfer_conserves_mass_and_is_nonnegative():
    ML = _load("minilab", "tools/cryo3/minilab.py")
    MS = _load("multiscale_t", "tools/cryo4/multiscale.py")
    gf, _bf, _pf = ML.build("Y1", 75.0)
    gc, _bc, _pc = ML.build("Y1", 150.0)
    rng = np.random.default_rng(0)
    h_c = np.where(rng.random(gc.geom.n) < 0.3, rng.uniform(0, 3000, gc.geom.n), 0.0)
    h_f, res = MS.transfer(h_c, gc.geom.area_m2, gc.x, gc.y, gf.geom.area_m2, gf.x, gf.y)
    assert res <= 1e-12
    assert (h_f >= 0).all() and np.isfinite(h_f).all()
    m_c = float((gc.geom.area_m2 * h_c).sum())
    assert abs(float((gf.geom.area_m2 * h_f).sum()) - m_c) <= 1e-12 * m_c
    # every fine cell takes the thickness of exactly one coarse owner (no smearing of zeros)
    assert ((h_f > 0).sum()) >= (h_c > 0).sum()
