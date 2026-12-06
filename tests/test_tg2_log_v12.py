"""TerraSpan TG2 issue log v1.2 (world #21 ``qyuZcrTz``): flat filled basins, zero-depth
lakes, slope of the final surface, export semantics."""

from __future__ import annotations

import numpy as np

from hexworld.geometry import HexLayout
from hexworld.stages.hydrology import hex_graph, hydrology
from hexworld.tg2 import erosion as E


def test_lake_fill_is_a_graded_plain_not_one_level():
    """TG2-12: a lake filled with sediment was one exact height over 2460 hexes. With a
    rise per cell the fill is a plain above the outlet level; the mass is the same."""
    n = 40
    zl = np.full(n, -100.0)
    zr = np.full(n, -60.0)
    f = np.full(n, 0.3)
    dep = np.zeros(n)
    rdep = np.zeros(n)
    area, solid = 5e8, 1600.0
    rise = np.arange(n) * 2.5  # 2.5 m per hex step away from the outlet
    mass = 1.2e15  # fills the valleys and buries most interfluves
    excess, level = E._fill_lake(np.arange(n), mass, 0.0, zl, zr, f, area, solid, dep, rdep, rise)
    assert excess == 0.0
    assert dep.sum() == np.float64(mass) or abs(dep.sum() - mass) < 1e-6 * mass
    filled = f * zl + (1.0 - f) * zr  # hex mean surface
    assert np.unique(np.round(filled, 6)).size > n // 2  # no single fill level
    assert np.all(np.diff(filled) >= -1e-9)  # rises away from the outlet: no new pits
    # without the rise the old flat fill
    zl2, zr2 = np.full(n, -100.0), np.full(n, -60.0)
    E._fill_lake(np.arange(n), mass, 0.0, zl2, zr2, f, area, solid, np.zeros(n), np.zeros(n))
    flat = f * zl2 + (1.0 - f) * zr2
    assert np.unique(np.round(flat, 6)).size == 1


def test_closed_lake_has_no_zero_depth_hexes():
    """TG2-13: the level of a closed lake was the floor of its highest flooded hex (depth
    exactly 0 there). The level now lies between that hex and the next one, and a flat
    floor the balance cannot cover is a dry pan, not a lake hex."""
    lay = HexLayout(width=12, height=10, spacing_km=25.0, x0=0.0, y0=0.0)
    g = hex_graph(lay)
    n = lay.width * lay.height
    r, c = np.divmod(np.arange(n), lay.width)
    d = np.hypot(r - 5, c - 6)
    z = 200.0 + 40.0 * d  # a bowl around (6, 5)
    z[(d < 2.5)] = 100.0  # its floor is flat: one height over several hexes
    sea = np.zeros(n, bool)
    area = lay.hex_area_km2 * 1e6
    for evap in (900.0, 2500.0):  # a lake that covers the flat floor, and a dry pan
        hyd = hydrology(z, sea, g, area, np.full(n, 80.0), np.full(n, 300.0), np.full(n, evap))
        lake = hyd["lake_id"] >= 0
        assert np.all(hyd["lake_depth_m"][lake] > 0.0)
        assert not (lake & hyd["playa_mask"]).any()
        assert (lake | hyd["playa_mask"]).any()


def test_lake_that_its_sediment_fills_within_a_step_becomes_a_graded_plain():
    """TG2-02: a shallow basin whose sediment inflow over one TG2 step exceeds its volume
    is a lacustrine plain (graded towards the spill); a starved basin keeps its lake."""
    from hexworld.tg2.adapter import sediment_filled_depressions

    lay = HexLayout(width=12, height=10, spacing_km=25.0, x0=0.0, y0=0.0)
    g = hex_graph(lay)
    n = lay.width * lay.height
    r, c = np.divmod(np.arange(n), lay.width)
    d = np.hypot(r - 5, c - 6)
    z = 200.0 + 40.0 * d
    z[d < 2.5] = 190.0  # a basin about 10 m below its rim
    z[(r == 5) & (c == 11)] = 150.0  # a valley out of it: open towards the east edge
    sea = np.zeros(n, bool)
    area = lay.hex_area_km2 * 1e6
    for flux, filled in ((1.0e6, True), (1.0, False)):
        zn, fill = sediment_filled_depressions(z, sea, g, np.full(n, flux), 2.5e5, area, 3e-5)
        assert (fill > 0).any() == filled
        if filled:
            from hexworld.tg2.routing import fast_route

            a = fast_route(zn, g.border, g)
            # no lake left: rim hexes exactly at the spill level may hold a pond of less
            # than the plain's rise, below the hydrology's minimum lake depth (2 m)
            assert (a.routing_m - zn).max() < 2.0
            assert np.unique(np.round(zn[fill > 0], 6)).size > 1  # graded, not one flat


def test_filled_basin_that_dams_a_gentle_tributary_has_no_equal_height_patch():
    """TG2-02/12 on world #21: a large filled basin rose ~100 m above its spill and
    dammed the gentle valleys around it, which were then levelled to one height (764
    hexes). The fill is now a graded surface with no pits and no equal-height patches."""
    from hexworld.tg2.adapter import sediment_filled_depressions
    from hexworld.tg2.routing import fast_route

    lay = HexLayout(width=40, height=24, spacing_km=25.0, x0=0.0, y0=0.0)
    g = hex_graph(lay)
    n = lay.width * lay.height
    r, c = np.divmod(np.arange(n), lay.width)
    d = np.hypot((r - 12) * 1.6, c - 20)
    z = 200.0 + 8.0 * np.maximum(d - 9.0, 0.0)  # a wide basin ~ 18 hexes across
    floor = d < 9.0
    z[floor] = 120.0 + 4.0 * d[floor] + 3.0 * np.sin(1.3 * c[floor]) * np.cos(0.9 * r[floor])
    z[(r == 12) & (c >= 29)] = 199.0 - 0.5 * (c[(r == 12) & (c >= 29)] - 29)  # outlet
    trib = (r == 12) & (c <= 11)  # a gentle tributary valley just above the spill
    z[trib] = 199.3 + 3.0 * (11 - c[trib])
    sea = np.zeros(n, bool)
    area = lay.hex_area_km2 * 1e6
    flux = np.where(trib, 1.0e8, 1.0e3)  # a large river enters through the tributary
    zn, fill = sediment_filled_depressions(z, sea, g, flux, 2.5e5, area, 3e-5)
    assert fill[floor].min() > 0.0  # the basin is filled
    changed = fill > 0
    _, cnt = np.unique(np.round(zn[changed], 4), return_counts=True)
    assert cnt.max() <= 3  # graded: no patch of one height
    a = fast_route(zn, g.border, g)
    assert (a.routing_m - zn).max() < 2.0  # no lake left that the fill made
