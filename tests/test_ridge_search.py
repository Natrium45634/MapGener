"""The exact ridge search of the reference mountain backend (incremental, memory-bounded)."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np

from hexworld.mountains import backend as B


def _ridges(seed=3, count=40):
    rng = np.random.default_rng(seed)
    out = []
    for i in range(count):
        n = int(rng.integers(4, 30))
        start = rng.uniform(0, 800, 2)
        steps = rng.normal(0, 1, (n, 2)) * 12.0 + rng.normal(0, 1, 2) * 15.0
        pts = start + np.cumsum(steps, axis=0)
        out.append(
            SimpleNamespace(
                points=pts,
                crest=rng.uniform(0.3, 1.0, n),
                half_width_km=float(rng.choice([25.0, 35.0, 50.0])),
                system=i % 5,
                plateau=float(rng.uniform(0.0, 0.4)),
                asymmetry=float(rng.uniform(-0.3, 0.3)),
                role="spur" if i % 7 == 0 else "main",
            )
        )
    return out


def _brute(g, pts):
    """Highest profile over every vertex pair of the group (no search)."""
    m = g.px.size
    idx = np.broadcast_to(np.arange(m), (len(pts), m))
    ok = np.ones(idx.shape, dtype=bool)
    v = np.maximum(
        B.ReferenceSampler._segment_values(g, pts, idx, ok, idx, g.nxt[idx]),
        B.ReferenceSampler._segment_values(g, pts, idx, ok, g.prv[idx], idx),
    )
    # beyond the search reach the tree reports nothing: the profile there is 0 anyway
    d = np.hypot(pts[:, 0:1] - g.px[None, :], pts[:, 1:2] - g.py[None, :])
    v = np.where(d <= g.reach, v, 0.0)
    return v.max(axis=1)


def test_incremental_search_finds_the_highest_ridge_everywhere(monkeypatch):
    groups = B.ridge_groups(_ridges(), lambda r: 1.5)
    rng = np.random.default_rng(7)
    pts = rng.uniform(-50, 850, (3000, 2))
    for small_budget in (False, True):
        if small_budget:  # tiny blocks: the result must not depend on the block size
            monkeypatch.setattr(B, "_PAIR_BUDGET", 97)
        for g in groups:
            val, sid, dist = B.ReferenceSampler._ridge_values(g, pts)
            assert np.allclose(val, _brute(g, pts), atol=1e-12)
            assert (sid[val > 0] >= 0).all()
            d0, _ = g.tree.query(pts, k=1, distance_upper_bound=g.reach)
            assert np.array_equal(dist, d0)
