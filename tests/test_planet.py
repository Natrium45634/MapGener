"""A whole planet ("planet" mode), the globe's true scale and the sea-ice classes per hex."""

import math

import numpy as np
import pytest

from hexworld import Config, generate
from hexworld.config import (
    EARTH_RADIUS_KM,
    PLANET_MAX_HEXES,
    ConfigError,
    HistoryParams,
    planet_size,
    with_planet_size,
)


def test_planet_size_follows_the_radius():
    w, h, s = planet_size(EARTH_RADIUS_KM, 40.0)
    assert s == 40.0 and w % 2 == 0
    # pole to pole is half a circumference, the columns go once round the equator
    assert h * s == pytest.approx(math.pi * EARTH_RADIUS_KM, rel=0.01)
    assert w * 0.5 * math.sqrt(3) * s == pytest.approx(2 * math.pi * EARTH_RADIUS_KM, rel=0.01)
    small = planet_size(3390.0, 40.0)
    assert small[0] < w and small[1] < h
    # the largest planet is no bigger than the 2000 x 1600 world: the hex grows instead
    wb, hb, sb = planet_size(15000.0, 25.0)
    assert wb * hb <= PLANET_MAX_HEXES and sb > 25.0


def test_planet_config_is_set_up_from_the_radius():
    from hexworld import settings_schema as ss
    from hexworld import world_tools as wt

    values = ss.values_from_config(Config())
    values.update({"mode": "planet", "planet_radius_km": 3390.0, "hex_spacing_km": 60.0})
    c = ss.config_from_values(values)
    w, h, s = planet_size(3390.0, 60.0)
    assert (c.width, c.height, c.hex_spacing_km) == (w, h, s)
    assert c.climate.latitude_layout == "planet"
    back, _t = wt.parse_world_code(wt.world_code(c))
    assert back == c
    plain = Config()
    assert with_planet_size(plain) is plain  # the other modes are untouched
    with pytest.raises(ConfigError):
        Config(planet_radius_km=100.0)


def test_planet_latitude_and_seam():
    from hexworld.geometry import resolve_geometry
    from hexworld.stages.climate import resolve_latitude
    from hexworld.stages.crust import build_crust_model

    c = with_planet_size(Config(seed="Pl1", mode="planet", planet_radius_km=2500.0,
                                hex_spacing_km=100.0))  # fmt: skip
    g = resolve_geometry(c)
    lat = resolve_latitude(c.climate, g.simulation_bounds, g.viewport_bounds)
    b = g.viewport_bounds
    assert lat.at(b.ymin) == pytest.approx(90.0) and lat.at(b.ymax) == pytest.approx(-90.0)
    ys = np.linspace(b.ymin, b.ymax, 400)
    xs = np.full_like(ys, b.xmin + 1.0)
    model = build_crust_model(c, g, *np.meshgrid(np.linspace(b.xmin, b.xmax, 200), ys))
    assert model.seam is not None
    # the seam meridian (both map edges) is oceanic crust
    assert (model.continentality(xs, ys) < 0).all()
    assert (model.continentality(np.full_like(ys, b.xmax - 1.0), ys) < 0).all()
    grid = model.continentality(*np.meshgrid(np.linspace(b.xmin, b.xmax, 200), ys))
    assert 0.2 < (grid > 0).mean() < 0.6  # the continents are still there


def test_planet_globe_closes():
    from hexworld.globe import render_globe, window_extent

    no_history = HistoryParams(enabled=False)
    c = Config(seed="Pl1", mode="planet", planet_radius_km=2500.0, hex_spacing_km=120.0,
               history=no_history)  # fmt: skip
    c = with_planet_size(c)
    p = generate(c, through="v1")
    ext = window_extent(p)
    assert ext["closed"] and ext["surface_share"] == 1.0
    rgb = np.zeros((p.layout.height, p.layout.width, 3), dtype=np.uint8)
    rgb[:] = (200, 10, 10)
    for lon0, lat0 in ((0, 0), (180, 30), (0, 89), (90, -89)):
        img = render_globe(p, rgb, 120, lon0=lon0, lat0=lat0)
        disc = img[40:80, 40:80].reshape(-1, 3)
        assert (disc[:, 0] > disc[:, 2]).all()  # the whole visible disc is map: no «unknown»


def test_flat_globe_keeps_true_scale(hist_project):
    """A flat map: a km east-west is a km on the sphere at any latitude (no polar squeeze)."""
    from hexworld.globe import lonlat_of_world

    to_world, lat = lonlat_of_world(hist_project)
    for phi in (0.0, 45.0, 70.0):
        x0, _y = to_world(np.array(0.0), np.array(phi))
        x1, _y = to_world(np.array(1.0), np.array(phi))
        km = float(x1 - x0)
        assert km == pytest.approx(lat.km_per_deg * math.cos(math.radians(phi)), rel=1e-6)


def test_sea_ice_type_edges_run_between_coarse_cells():
    """Thresholding the sampled masks: a hex is multiyear only where most of the coarse cells
    around it are; a half-covered hex row is split, not given whole to the nearest cell."""
    from hexworld.geometry import HexLayout
    from hexworld.pipeline_v53 import _hex_sea_ice_type

    lay = HexLayout(12, 8, 10.0, 0.0, 0.0)
    ocean = np.ones((8, 12), dtype=bool)
    ocean[:, 0] = False  # a coast on the west
    share = np.tile(np.linspace(0.0, 1.0, 12), (8, 1))
    t = _hex_sea_ice_type(share, np.minimum(1.0, 2 * share), ocean, lay)
    assert (t[:, 0] == 0).all()  # land
    assert (t[:, 1] == 0).all()  # no ice by the coast here, so no fast ice
    assert (t[:, -1] == 2).all() and (t[:, 2] == 0).all()
    assert set(np.unique(t[:, 3:])) <= {0, 1, 2}
    assert (t[:, 6:] >= 1).all()
