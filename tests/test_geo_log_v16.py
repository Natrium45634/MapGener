"""Regressions of the nature part of the user's log v1.6: GEO-12 (polar deserts: belts on the
visible map, cover of short-season tundra) and GEO-07 (straight fertility steps at the edges
of the aeolian sand cover)."""

from __future__ import annotations

import numpy as np
import pytest

from hexworld.biomes import pft
from hexworld.stages import environment as env


def _features(t_warm, months_above_zero, alpha=0.7, n=1):
    """A unit with ``months_above_zero`` summer months at ``t_warm`` and a cold rest."""
    t_m = np.full((12, n), -25.0)
    t_m[:months_above_zero] = t_warm
    z = np.zeros(n)

    def gdd(base):
        return np.clip(t_m - base, 0, None).sum(0) * 30.4

    return pft.Features(
        tc=t_m.min(0), tw=t_m.max(0), t_m=t_m, gdd0=gdd(0), gdd5=gdd(5), gdd10=gdd(10),
        alpha=np.full(n, alpha), alpha_m=np.full((12, n), alpha), dry_months=z, summer_dry=z,
        ai=np.full(n, 1.0), p_year=np.full(n, 300.0), pet_year=np.full(n, 300.0),
        par_m=np.full((12, n), 400.0), soil_depth=np.full(n, 0.5), waterlog=z, salinity=z,
        snow_months=np.full(n, 12.0 - months_above_zero), tree_score=z, cloud=z,
    )  # fmt: skip


def _cover(f, season=True):
    suit = pft.suitability(f)
    prod = pft.productivity(f, suit)
    score = pft.cover_score(f, prod) if season else None
    return pft.allocate_cover(suit, prod, np.ones(f.tc.size), cover_score=score)[0]


def test_geo12_short_season_tundra_is_not_barren():
    f = _features(9.0, 3)  # a low-arctic summer (CAVM D/E): closed tundra on Earth
    old, new = float(_cover(f, season=False)[0]), float(_cover(f)[0])
    assert new > old and new > 0.10  # was below the barren limit 0.10 of the classifier


def test_geo12_high_arctic_stays_sparse_and_warm_unchanged():
    f = _features(1.5, 1)  # CAVM A: polar desert, no artificial tundra
    assert float(_cover(f)[0]) < 0.10
    warm = _features(24.0, 12)  # year-round season: the normalisation is a no-op
    assert float(_cover(warm)[0]) == pytest.approx(float(_cover(warm, season=False)[0]))


def test_geo12_cover_score_never_changes_the_competition():
    f = _features(9.0, 3)
    suit = pft.suitability(f)
    prod = pft.productivity(f, suit)
    _v1, c1 = pft.allocate_cover(suit, prod, np.ones(1))
    v2, c2 = pft.allocate_cover(suit, prod, np.ones(1), cover_score=pft.cover_score(f, prod))
    share = lambda c: c[:, 0] / max(c[:, 0].sum(), 1e-12)  # noqa: E731
    assert share(c1) == pytest.approx(share(c2))  # the same PFT mix, only more of it


def _inputs(humidity, sediment):
    n = humidity.size
    z = np.zeros(n)
    return env.SoilInputs(
        land=np.ones(n, bool), rock_type=np.full(n, 2), sediment_m=sediment, deposition_m=z,
        slope_m_km=np.full(n, 1.0), elevation_above_sea_m=np.full(n, 300.0),
        t_annual=np.full(n, 22.0), humidity=humidity, river=np.zeros(n, bool),
        discharge_m3_s=z, lake_shore=np.zeros(n, bool), coastal=np.zeros(n, bool),
        lgm_ice=np.zeros(n, bool), volcanic_age_ma=np.full(n, np.nan),
        endorheic=np.zeros(n, bool), glacial_now=z, texture_noise=np.zeros((3, n)),
    )  # fmt: skip


def test_geo07_aeolian_texture_grades_across_the_threshold():
    from types import SimpleNamespace

    hum = np.linspace(0.10, 0.30, 41)
    inp = _inputs(hum, np.full(hum.size, 1000.0))
    pm = env.parent_material(inp)
    assert (pm[hum < 0.2] == env.PM["aeolian_sand"]).all()  # the dominant class is unchanged
    assert (pm[hum >= 0.2] != env.PM["aeolian_sand"]).all()
    params = SimpleNamespace(max_soil_depth_m=2.0, reference_root_depth_m=1.0)
    sand = env.soil_properties(inp, pm, params)["sand_frac"].astype(float)
    assert np.max(np.abs(np.diff(sand))) < 0.15  # no single step from 0.9 to ~0.3
    assert sand[0] > 0.85 and sand[-1] < 0.5
    share = env.aeolian_share(inp)
    assert share[hum == pytest.approx(0.2)] == pytest.approx(0.5)
