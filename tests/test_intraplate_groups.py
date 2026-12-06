"""Intraplate volcanic island groups (HexWorld 1.25): islands without a trench."""

from __future__ import annotations

import numpy as np

from hexworld.config import Config
from hexworld.geomorph.ocean_age import parsons_sclater_depth
from hexworld.geomorph.seamounts import cluster_catalogue, volcanic_clusters

BLEND = (70.0, 90.0)


def _floor(width_km=20000.0, height_km=16000.0, spacing=25.0):
    xs, ys = np.meshgrid(
        np.arange(0.0, width_km, spacing), np.arange(0.0, height_km, spacing * 0.866)
    )
    return xs.ravel(), ys.ravel()


def test_catalogue_is_a_function_of_the_seed_and_the_place():
    g1, e1 = cluster_catalogue("seedA", 0, 0, 20000, 16000)
    g2, e2 = cluster_catalogue("seedA", 0, 0, 20000, 16000)
    assert np.array_equal(e1, e2) and np.array_equal(g1, g2)
    g3, _ = cluster_catalogue("seedB", 0, 0, 20000, 16000)
    assert not np.array_equal(g1[:, :2], g3[:, :2])
    # about one group per 3e7 km^2 (cells of 2000 km, chance 0.13), never a carpet
    area = 24000.0 * 20000.0
    assert 0.2 < len(g1) / (area / 3.0e7) < 3.0
    assert e1.shape[1] == 7 and (e1[:, 2] >= 3800.0).all()


def test_groups_make_islands_with_bounded_summits_and_window_independent_relief():
    mx, my = _floor()
    age = np.full(mx.size, 30.0)
    marine = np.ones(mx.size, dtype=bool)
    relief, summit, kind, group, rows, summary = volcanic_clusters(
        "seedA", mx, my, age, marine, 25.0, 2600.0, BLEND
    )
    z = -parsons_sclater_depth(age, 2600.0, blend_ma=BLEND) + relief
    assert summary["cluster_groups"] == len(rows) > 0
    assert (z > 0.0).sum() > 0  # some groups break the sea surface
    assert np.nanmax(summit) <= 4200.0 + 1.0  # summits stand at most ~4.2 km above the sea
    assert (kind == 3).sum() >= (z > 0.0).sum()  # sub-hex islands are kept as summits
    assert (group[relief > 1000.0] >= 0).all()
    # most of the floor is untouched: groups are rare and local
    assert (relief > 100.0).mean() < 0.15
    sel = (mx > 5000) & (mx < 9000) & (my > 4000) & (my < 9000)
    part = volcanic_clusters("seedA", mx[sel], my[sel], age[sel], marine[sel], 25.0, 2600.0, BLEND)[
        0
    ]
    assert np.allclose(part, relief[sel])


def test_groups_stay_off_masked_floor_and_old_groups_sink():
    mx, my = _floor()
    marine = mx < 10000.0  # e.g. the trench belt and the continents are masked out
    young = volcanic_clusters("seedA", mx, my, np.full(mx.size, 30.0), marine, 25.0, 2600.0, BLEND)[
        0
    ]
    assert (young[~marine] == 0.0).all()
    off = volcanic_clusters(
        "seedA", mx, my, np.full(mx.size, 30.0), marine, 25.0, 2600.0, BLEND, density=0.0
    )[0]
    assert (off == 0.0).all()
    # the same groups on older (deeper) floor break the surface less often
    full = np.ones(mx.size, dtype=bool)
    land = []
    for a in (15.0, 90.0):
        age = np.full(mx.size, a)
        r = volcanic_clusters("seedA", mx, my, age, full, 25.0, 2600.0, BLEND)[0]
        land.append(int((r - parsons_sclater_depth(age, 2600.0, blend_ma=BLEND) > 0.0).sum()))
    assert land[0] > land[1]


def test_old_settings_read_without_groups():
    data = Config().to_dict()
    data["terrain"].pop("intraplate_groups")
    assert Config.from_dict(data).terrain.intraplate_groups == 0.0
    assert Config().terrain.intraplate_groups == 1.0


def test_weight_fades_groups_without_a_cliff():
    """1.25: near trenches and continents the swell fades instead of ending in a step."""
    mx, my = _floor()
    age = np.full(mx.size, 30.0)
    marine = np.ones(mx.size, dtype=bool)
    full = volcanic_clusters("seedA", mx, my, age, marine, 25.0, 2600.0, BLEND)[0]
    one = volcanic_clusters(
        "seedA", mx, my, age, marine, 25.0, 2600.0, BLEND, weight=np.ones(mx.size)
    )[0]
    assert np.allclose(full, one)
    zero = volcanic_clusters(
        "seedA", mx, my, age, marine, 25.0, 2600.0, BLEND, weight=np.zeros(mx.size)
    )[0]
    assert (zero == 0.0).all()
    # a 250 km smooth ramp: nothing on the masked side, never more than the unfaded relief
    v = np.clip((mx - 8000.0) / 250.0, 0.0, 1.0)
    w = v * v * (3.0 - 2.0 * v)
    faded = volcanic_clusters("seedA", mx, my, age, marine, 25.0, 2600.0, BLEND, weight=w)[0]
    assert (faded[mx < 8000.0] == 0.0).all()
    assert np.all(faded <= full + 1e-9)
