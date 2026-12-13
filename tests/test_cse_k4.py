"""CSE K4: ``Project.layer`` finds the Earth-stage layers; geomorphology reads the ice surface
on the datum of ``elevation_m`` (docs/cryo_state/DECISION_LOG.md, K4)."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest

from hexworld.project import EarthData


def _with_earth(project, layers):
    earth = EarthData(layers=layers, summary={}, provenance={}, stage_keys={})
    return dataclasses.replace(project, earth=earth, cache={})


def test_earth_layers_reachable(small_project):
    z = small_project.hydro.layers["elevation_m"]
    only = np.full(z.shape, 7.0, np.float32)
    p = _with_earth(small_project, {"k4_only_earth_m": only})
    assert p.layer("k4_only_earth_m") is only
    assert "k4_only_earth_m" in p.layer_names


def test_earth_layer_never_shadows_an_older_owner(small_project):
    z = small_project.hydro.layers["elevation_m"]
    other = np.zeros_like(z)
    p = _with_earth(small_project, {"elevation_m": other})
    assert p.layer("elevation_m") is z  # the hydrology keeps its own name
    if small_project.biomes is not None and "realm" in small_project.biomes.layers:
        p2 = _with_earth(small_project, {"realm": np.zeros_like(z)})
        assert p2.layer("realm") is small_project.biomes.layers["realm"]


def test_unknown_layer_still_raises(small_project):
    p = _with_earth(small_project, {})
    with pytest.raises(KeyError):
        p.layer("k4_no_such_layer")


def test_ice_surface_on_elevation_datum(small_project):
    from hexworld.geomorphology import has_ice_surface
    from hexworld.geomorphology.analysis import ice_surface_m, snapshot_inputs

    L = small_project.hydro.layers
    z = np.asarray(L["elevation_m"], np.float64)
    land = np.asarray(L["land_mask"], bool)
    sea = float(small_project.hydro.sea_level_m)
    bed = z - sea  # the Earth stage's datum
    # no ice: the surface is the bed itself; NaN off land is not ice
    flat = np.where(land, bed, np.nan).astype(np.float32)
    p0 = _with_earth(small_project, {"land_surface_with_ice_m": flat})
    s0 = ice_surface_m(p0)
    assert np.allclose(s0[land], z[land], atol=1e-2)
    assert not has_ice_surface(p0)
    # 300 m of ice on a block of land hexes
    ice = np.zeros_like(z)
    idx = np.flatnonzero(land)[:20]
    ice.flat[idx] = 300.0
    p1 = _with_earth(small_project, {"land_surface_with_ice_m": np.where(land, bed + ice, np.nan)})
    assert has_ice_surface(p1)
    g = snapshot_inputs(p1)
    i = snapshot_inputs(p1, "ice")
    dz = (i["z"] - g["z"]).ravel()
    assert np.allclose(dz[idx], 300.0, atol=1e-3)
    others = np.setdiff1d(np.arange(dz.size), idx)
    assert np.allclose(dz[others], 0.0)
