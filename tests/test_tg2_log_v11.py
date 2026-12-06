"""TG2 issue log v1.1 and the user hex log of world #20 (HexWorld 1.24): window-edge rim,
the step at the frozen-orogen boundary, the abyss against a continent, the shallow strip on
new crust, estuaries at depth, the sea that owns a strait-separated water body, the terrain
audit."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from hexworld.biomes.registry import INDEX
from hexworld.geometry import HexLayout
from hexworld.geomorph import bathymetry as B
from hexworld.pipeline_v50 import ESTUARY_MAX_DEPTH_M, marine_classes
from hexworld.stages.hydrology import hex_graph
from hexworld.tg2 import engine as G
from hexworld.tg2 import erosion as E
from hexworld.tg2 import fixtures as F


def test_window_edge_land_does_not_rise_into_a_rim():
    """A window-edge outlet on land keeps the gradient of its inner neighbours: under
    uniform uplift it may not stand above them (the old code uplifted it but never let it
    incise: +732 m rim on a 300x240 cut of world #20)."""
    lay, x, y = F._grid(600.0, 500.0, 25.0)
    rng = np.random.default_rng(3)
    z = 400.0 + 20.0 * rng.random(x.size)
    fx = F._make("edge", lay, z, 2.0e-4, 800.0, sea_level=-1e9)
    st = E.SurfaceState.from_mean(fx.z, fx.area_m2)
    p = E.with_params(E.Params(), duration_yr=6e6, steps=12)
    E.evolve(
        st, fx.graph, fx.outlet, fx.runoff_mm_yr, fx.uplift_m_yr, p, fx.shape, fx.spacing_m,
        fx.resistance, fx.sea,
    )  # fmt: skip
    border = fx.graph.border
    nb = fx.graph.nbr[border]
    inner = np.zeros_like(border)
    inner[nb[nb >= 0]] = True
    inner &= ~border
    assert st.z_mean[border].mean() <= st.z_mean[inner].mean() + 1.0
    assert np.all(st.z_mean >= 0.0)


def test_phase_one_resistance_tapers_outside_the_frozen_orogen():
    lay = HexLayout(40, 10, 25.0, 0.0, 0.0)
    graph = hex_graph(lay)
    n = 400
    frozen = np.zeros(n, bool)
    frozen.reshape(10, 40)[:, :5] = True
    land = np.ones(n, bool)
    p = G.EngineParams()
    base = np.full(n, 0.62)
    res = G._taper_resistance(base, frozen, land, graph, 25.0, p)
    grid = res.reshape(10, 40)
    row = grid[5]
    rings = int(np.ceil(p.orogen_taper_km / 25.0))
    assert row[5] == pytest.approx(0.62 + p.orogen_taper_resistance)
    # monotone fall to the base value, untouched beyond the taper and inside the orogen
    assert np.all(np.diff(row[5 : 5 + rings + 1]) <= 1e-12)
    assert np.allclose(row[5 + rings :], 0.62)
    assert np.allclose(row[:5], 0.62)
    # no taper requested: the resistance is returned as it was
    q = G.EngineParams(orogen_taper_km=0.0)
    assert G._taper_resistance(base, frozen, land, graph, 25.0, q) is base


def test_sea_floor_keeps_a_bounded_slope_from_continental_crust():
    lay = HexLayout(30, 6, 25.0, 0.0, 0.0)
    nbr = B._neighbours(lay)
    n = lay.width * lay.height
    col = np.tile(np.arange(lay.width), lay.height)
    anchor = col < 5
    marine = ~anchor
    z = np.where(anchor, 200.0, -7000.0)
    cap = B.continental_floor_cap(z, anchor, marine, nbr, lay.spacing_km, 0.0)
    drop = B.FLOOR_MAX_SLOPE_M_PER_KM * lay.spacing_km
    first = marine & (col == 5)
    # the first marine hex: the anchor surface (clipped to the sea level) minus one step
    assert np.allclose(cap[first], -drop)
    capped = np.maximum(z, cap)
    assert capped[first].max() > -7000.0
    # far from the anchors the floor is free again
    assert np.all(cap[marine & (col > 5 + B.FLOOR_SLOPE_REACH_KM / lay.spacing_km + 1)] < -7000)
    assert np.all(np.isneginf(cap[anchor]))
    assert cap.shape == (n,)


def test_new_crust_is_never_nearer_to_a_continent_than_the_window_shows():
    lay = HexLayout(60, 20, 25.0, 0.0, 0.0)
    cx, cy = (a.ravel() for a in lay.centers())
    col = np.tile(np.arange(lay.width), lay.height)
    cont = np.where(col < 3, 50.0, np.nan)  # continent on the left edge only
    query = np.flatnonzero(col == 40)
    d = B._true_offshore_km(lay, cx, cy, cont, query, lay.spacing_km)
    # nearer of the continent (x ~ 37 cols away) and the window edge (19 cols away)
    edge = np.minimum.reduce([cx[query] - cx.min(), cx.max() - cx[query]]) + 0.5 * 25.0
    edge = np.minimum(edge, np.minimum(cy[query] - cy.min(), cy.max() - cy[query]) + 12.5)
    assert np.allclose(d, np.maximum(edge, 1.0))
    q2 = np.flatnonzero((col == 4) & (np.arange(cx.size) // lay.width == 10))
    d2 = B._true_offshore_km(lay, cx, cy, cont, q2, lay.spacing_km)
    assert d2[0] < 40.0


def test_estuary_only_on_the_shelf():
    depth = np.array([50.0, ESTUARY_MAX_DEPTH_M, 1500.0, 7071.0])
    mouth = np.ones(4, bool)
    out = marine_classes(depth, np.zeros(4, bool), np.full(4, 15.0), mouth)
    est = INDEX["marine_estuary_transition"]
    assert out[0] == est and out[1] == est
    assert out[2] != est and out[3] != est


class _P:
    def __init__(self, lay, ocean):
        self.layout = lay
        self._ocean = ocean

    def layer(self, name):
        if name == "ocean_mask":
            return self._ocean
        raise KeyError(name)


def test_water_owner_follows_the_water_not_the_straight_line():
    """A small sea behind a wall with a narrow strait and a larger ocean outside (label sizes
    = twice the distance to land, as ``place_labels`` makes them): the water next to the
    wall on the sea's side belongs to the sea, although the ocean label is nearer in units of
    its size along a straight line through the wall."""
    from hexworld.toponymy import places

    lay = HexLayout(40, 20, 25.0, 0.0, 0.0)
    ocean = np.ones((20, 40), bool)
    ocean[:, 20] = False  # a wall ...
    ocean[18, 20] = True  # ... with a strait at the far end
    p = _P(lay, ocean)
    cx, cy = lay.centers()
    big = SimpleNamespace(x_km=float(cx[10, 30]), y_km=float(cy[10, 30]), size_km=400.0,
                          title_ru="Океан")  # fmt: skip
    small = SimpleNamespace(x_km=float(cx[10, 8]), y_km=float(cy[10, 8]), size_km=300.0,
                            title_ru="Море")  # fmt: skip
    seas = [big, small]
    owner = places._water_owner(p, seas).reshape(20, 40)
    assert owner[2, 18] == 1  # next to the wall, on the sea's side
    assert owner[2, 25] == 0
    assert places._sea_title(p, 18, 2, seas) == "Море"


def test_terrain_audit_runs_on_a_world(hist_project):
    from hexworld.terrain_audit import audit

    if getattr(hist_project, "hydro", None) is None:
        pytest.skip("no hydrology stage")
    a = audit(hist_project)
    st = a["neighbor_steps"]
    assert st["edges"] > 0
    q = st["dz_m"]
    assert q["p50"] <= q["p90"] <= q["p99"] <= st["dz_max_m"]
    assert set(a) == {"neighbor_steps", "edge_rim", "lakes", "islands"}
    assert 0.0 <= a["lakes"]["lake_share_of_land"] <= 1.0
    g = a["islands"].get("genesis")
    if g:
        assert sum(v["islands"] for v in g.values()) == a["islands"]["islands"]


def test_forearc_slope_takes_the_coast_off_the_trench():
    """An overriding continent against the trench axis descends to the axis depth over the
    forearc width; the coast moves inland by that width (TG2-05, HexWorld 1.25)."""
    lay = HexLayout(30, 6, 25.0, 0.0, 0.0)
    nbr = B._neighbours(lay)
    col = np.tile(np.arange(lay.width), lay.height)
    marine = col < 10  # subducting ocean floor on the left
    side = np.where(marine, 1, -1)
    t = np.abs(col - 9.5) * 25.0  # distance to the axis between columns 9 and 10
    z = np.where(marine, -5000.0, 800.0)
    mask, z_fa = B.forearc_slope(z, side, t, marine, marine & (t < 600), nbr, 2500.0, 100.0,
                                 25.0, 0.0)  # fmt: skip
    zz = np.where(mask, z_fa, z)
    row = zz.reshape(6, 30)[3]
    assert row[10] < -4000.0  # first continental hex: near the axis depth
    assert np.all(np.diff(row[10:14]) > 0)  # rising to the coast
    assert row[13] < 0.0 <= row[14]  # coast 100 km from the axis
    assert np.all(row[14:] == 800.0)
    # no subducting floor in reach: the continent stays
    m2, _ = B.forearc_slope(z, side, t, marine, np.zeros_like(marine), nbr, 2500.0, 100.0,
                            25.0, 0.0)  # fmt: skip
    assert not m2.any()


def test_forearc_distance_is_smoothed_over_the_hex_graph():
    """1.25: the raster trench distance alternating 27/40 km between hexes is evened out."""
    from hexworld.geomorph.bathymetry import _hex_smooth

    n = 40
    nbr = np.full((n, 6), -1)
    for i in range(n):
        if i > 0:
            nbr[i, 0] = i - 1
        if i < n - 1:
            nbr[i, 1] = i + 1
    t = np.where(np.arange(n) % 2 == 0, 27.0, 40.0)
    t[-3:] = np.nan
    s = _hex_smooth(t, nbr, 3)
    inner = s[3:-6]
    assert np.ptp(inner) < 2.5 and abs(inner.mean() - 33.5) < 1.0
    assert np.isnan(s[-3:]).all()
