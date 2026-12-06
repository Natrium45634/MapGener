"""1.27 glacier audit: sub-unit facet cover, bulk sublimation, PET ratio guard."""

from __future__ import annotations

import numpy as np
import pytest

from hexworld.biomes.cryosphere import (
    CryoParams,
    facet_cover,
    sublimation_potential,
)


def _clim(t_jja, t_djf, p_month, n=1):
    m = np.arange(12)
    # northern hemisphere: warmest month July (index 6)
    t = (t_djf + t_jja) / 2 - (t_jja - t_djf) / 2 * np.cos(2 * np.pi * (m - 0) / 12)
    t = np.repeat(t[:, None], n, axis=1)
    p = np.full((12, n), float(p_month))
    pet = np.zeros((12, n))
    return t, p, pet


def _cover(t_jja, t_djf, p_month, sigma=300.0, perennial=0.0, lat=55.0, **kw):
    t, p, pet = _clim(t_jja, t_djf, p_month)
    return facet_cover(t, p, pet, np.array([lat]), np.array([sigma]), np.array([500.0]),
                       np.array([perennial]), CryoParams(), **kw)  # fmt: skip


def test_sublimation_dry_windy_exceeds_humid():
    dry = sublimation_potential(np.full((12, 1), -5.0), np.full((12, 1), 0.3), 8.0, 4000.0)
    wet = sublimation_potential(np.full((12, 1), -5.0), np.full((12, 1), 0.9), 3.0, 1000.0)
    assert dry.sum() > 100.0  # dry plateau: 100-300 mm/yr
    assert wet.sum() < 40.0
    assert dry.sum() > 5 * wet.sum()


def test_sublimation_vanishes_in_very_cold_air():
    cold = sublimation_potential(np.full((12, 1), -40.0), np.full((12, 1), 0.5), 5.0, 2000.0)
    mild = sublimation_potential(np.full((12, 1), -5.0), np.full((12, 1), 0.5), 5.0, 2000.0)
    assert cold.sum() < 0.2 * mild.sum()
    assert np.all(cold >= 0.0)


def test_facet_cover_partial_not_binary():
    # an ELA inside the unit's height range gives a partial cover
    c = _cover(t_jja=1.5, t_djf=-14.0, p_month=120.0, sigma=400.0)
    assert 0.05 < c["glacier"][0] < 0.95


def test_facet_cover_wet_more_than_dry():
    wet = _cover(t_jja=3.0, t_djf=-12.0, p_month=250.0)
    dry = _cover(t_jja=3.0, t_djf=-12.0, p_month=15.0)
    assert wet["glacier"][0] > dry["glacier"][0] + 0.3
    assert dry["glacier"][0] < 0.2


def test_facet_cover_warm_summer_less_ice():
    cold = _cover(t_jja=0.0, t_djf=-15.0, p_month=100.0)
    warm = _cover(t_jja=6.0, t_djf=-9.0, p_month=100.0)
    assert cold["glacier"][0] > warm["glacier"][0]


def test_poleward_aspect_holds_ice_longer(monkeypatch):
    import hexworld.biomes.cryosphere as cr

    monkeypatch.setattr(cr, "_ASPECT_W", np.array([1.0, 0.0, 0.0]))
    pole = _cover(t_jja=3.0, t_djf=-12.0, p_month=90.0, sigma=500.0)
    monkeypatch.setattr(cr, "_ASPECT_W", np.array([0.0, 0.0, 1.0]))
    equ = _cover(t_jja=3.0, t_djf=-12.0, p_month=90.0, sigma=500.0)
    assert pole["accumulation"][0] > equ["accumulation"][0] + 0.05


def test_cover_changes_smoothly_with_summer_temperature():
    g = [_cover(t_jja=t, t_djf=-14.0, p_month=120.0, sigma=400.0)["glacier"][0]
         for t in np.arange(1.0, 7.0, 0.5)]  # fmt: skip
    assert np.all(np.diff(g) <= 1e-12)
    assert np.max(-np.diff(g)) < 0.2  # no steps of a 3-node quantisation


def test_mass_cover_from_volume_area():
    # no climatic accumulation, but 50 m w.e. of ice spread over a 500 km2 unit
    c = _cover(t_jja=14.0, t_djf=0.0, p_month=30.0, perennial=50000.0)
    assert c["climate"][0] == 0.0
    assert 0.0 < c["mass"][0] <= 1.0
    assert c["glacier"][0] == pytest.approx(c["mass"][0])


def test_snowfield_and_glacier_disjoint():
    for t_jja in np.linspace(-2.0, 8.0, 11):
        c = _cover(t_jja=t_jja, t_djf=-15.0, p_month=60.0, sigma=600.0)
        assert 0.0 <= c["glacier"][0] <= 1.0
        assert 0.0 <= c["snowfield"][0] <= 1.0 - c["glacier"][0] + 1e-12


def test_empty_input():
    z = np.zeros((12, 0))
    c = facet_cover(z, z, z, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0), CryoParams())
    assert c["glacier"].shape == (0,)
