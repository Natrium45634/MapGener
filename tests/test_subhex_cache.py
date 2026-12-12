"""TSG Performance 2.0, P4: the cache of the mountain detail at sub-hex points."""

from __future__ import annotations

import copy
from dataclasses import replace

import numpy as np
import pytest

from hexworld.pipeline_v47 import mountain_detail, run_topoclimate
from hexworld.topoclimate import subhex_cache as sc


@pytest.fixture(autouse=True)
def _fresh_cache():
    sc.configure(directory=None, enabled=True)
    sc.reset()
    yield
    sc.configure(directory=None, enabled=True)
    sc.reset()


def _fake_detail(calls):
    def detail(x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        calls.append(x.size)
        return np.sin(x) * 100.0 + y, np.cos(y), x * y * 1e-3

    return detail


def test_cache_answers_known_points_and_asks_only_for_new_ones():
    calls = []
    plain = _fake_detail([])
    wrapped = sc.cached(_fake_detail(calls), "k1")
    rng = np.random.default_rng(3)
    x, y = rng.uniform(-500, 500, 1000), rng.uniform(-300, 300, 1000)
    a = wrapped(x, y)
    assert calls == [1000]
    b = wrapped(x[::-1], y[::-1])  # same points, another order: nothing sampled
    assert calls == [1000]
    for u, v in zip(b, plain(x[::-1], y[::-1]), strict=True):
        assert np.array_equal(u, v)
    x2 = np.concatenate([x[:300], rng.uniform(-500, 500, 200)])
    y2 = np.concatenate([y[:300], rng.uniform(-300, 300, 200)])
    c = wrapped(x2, y2)
    assert calls == [1000, 200]  # only the 200 new points
    for u, v in zip(c, plain(x2, y2), strict=True):
        assert np.array_equal(u, v)
    for u, v in zip(a, plain(x, y), strict=True):
        assert np.array_equal(u, v)
    assert sc.stats()["hits"] == 1300 and sc.stats()["misses"] == 1200


def test_a_point_one_ulp_away_is_a_different_point():
    calls = []
    wrapped = sc.cached(_fake_detail(calls), "k2")
    x = np.array([1.0, 2.0])
    wrapped(x, x)
    wrapped(np.nextafter(x, 3.0), x)
    assert calls == [2, 2]


def test_over_the_cap_the_cache_does_not_grow_and_stays_correct():
    c = sc.PointCache("k3", max_bytes=10 * sc.BYTES_PER_POINT)
    c.add(np.arange(8.0), np.arange(8.0), np.ones((3, 8)))
    c.add(np.arange(8.0, 16.0), np.arange(8.0), np.ones((3, 8)))  # 16 > 10: refused
    assert c.size == 8
    found, _ = c.lookup(np.arange(16.0), np.r_[np.arange(8.0), np.arange(8.0)])
    assert found[:8].all() and not found[8:].any()


def test_disk_round_trip_wrong_key_damaged_file_and_quota(tmp_path):
    sc.configure(directory=tmp_path)
    calls = []
    w = sc.cached(_fake_detail(calls), "kdisk")
    x = np.linspace(0, 10, 50)
    w(x, x)
    sc.persist(w.cache)
    path = tmp_path / "subhex_kdisk.npz"
    assert path.is_file()
    sc.reset()  # a new process: memory empty, the disk file remains
    calls2 = []
    w2 = sc.cached(_fake_detail(calls2), "kdisk")
    w2(x, x)
    assert calls2 == [] and sc.stats()["loaded_from_disk"] == 1
    assert sc.PointCache.load(path, "another") is None
    path.write_bytes(b"not a cache")
    assert sc.PointCache.load(path, "kdisk") is None
    # quota: the least recently used file goes first
    sc.configure(directory=tmp_path, quota_bytes=1)
    w3 = sc.cached(_fake_detail([]), "kbig")
    w3(x, x)
    sc.persist(w3.cache)  # larger than the quota itself: not written
    assert not (tmp_path / "subhex_kbig.npz").exists()


def test_key_depends_on_content_and_engine():
    base = {"engine": "reference", "relief": np.zeros((3, 3)), "detail": 1.0}
    k = sc.detail_key(base, None)
    assert k == sc.detail_key(dict(base), None)
    assert k != sc.detail_key({**base, "engine": "pmge"}, None)
    r = np.zeros((3, 3))
    r[1, 1] = 1e-12
    assert k != sc.detail_key({**base, "relief": r}, None)
    assert k != sc.detail_key({**base, "detail": 1.0 + 1e-15}, None)


def _engines():
    from hexworld.mountains.backend import BackendUnavailable, PmgeBackend

    out = ["reference"]
    try:
        PmgeBackend()
        out.append("pmge")
    except BackendUnavailable:
        pass
    return out


@pytest.mark.parametrize("engine", _engines())
def test_mountain_sampler_answers_each_point_on_its_own(hist_project, engine):
    """The condition of the cache: a point's answer does not depend on the batch."""
    p = copy.copy(hist_project)  # the session fixture itself stays as it is
    p.config = replace(p.config, mountains=replace(p.config.mountains, backend=engine))
    sc.configure(enabled=False)
    detail = mountain_detail(p)
    if detail is None:
        pytest.skip("no mountain plan in this world")
    b = p.geometry.layout.bounds
    rng = np.random.default_rng(11)
    x = rng.uniform(b.xmin, b.xmax, 6000)
    y = rng.uniform(b.ymin, b.ymax, 6000)
    whole = detail(x, y)
    order = rng.permutation(x.size)
    parts = [detail(x[order[:1700]], y[order[:1700]]), detail(x[order[1700:]], y[order[1700:]])]
    for k in range(3):
        again = np.empty(x.size)
        again[order[:1700]] = parts[0][k]
        again[order[1700:]] = parts[1][k]
        assert np.array_equal(whole[k], again), k


def test_v47_with_the_cache_is_the_same_bit_for_bit(hist_project):
    p = hist_project
    sc.configure(enabled=False)
    ref = run_topoclimate(p.config, p.geometry, p)
    sc.configure(enabled=True)
    sc.reset()
    cold = run_topoclimate(p.config, p.geometry, p)
    s1 = sc.stats()
    warm = run_topoclimate(p.config, p.geometry, p)
    s2 = sc.stats()
    if mountain_detail(p) is None:
        pytest.skip("no mountain plan in this world")
    assert s1["misses"] > 0 and s1["hits"] == 0
    assert s2["misses"] == s1["misses"] and s2["hits"] > 0  # warm: everything from the cache
    for res in (cold, warm):
        for part in ("units", "layers", "monthly"):
            for key, v in ref[part].items():
                assert _same(v, res[part][key]), (part, key)


def _same(a, b) -> bool:
    a, b = np.asarray(a), np.asarray(b)
    if a.dtype.kind in "fc":
        return np.array_equal(a, b, equal_nan=True)
    return np.array_equal(a, b)
