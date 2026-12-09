"""TG-01 (audit of five worlds): window-edge exits and the deep dry hexes diagnostic."""

from __future__ import annotations

import numpy as np

from hexworld.geometry import HexLayout
from hexworld.stages.hydrology import hex_graph
from hexworld.tg2.adapter import valid_edge_outlets


def test_edge_exit_below_the_sea_surface_is_not_an_outlet():
    lay = HexLayout(12, 10, 50.0, 0, 0)
    g = hex_graph(lay)
    n = lay.width * lay.height
    sl = 40.0
    z = np.full(n, 300.0)
    sea = np.zeros(n, bool)
    border = np.flatnonzero(g.border)
    low, wet = border[0], border[1]
    z[low] = sl - 900.0  # a basin cut by the window edge: land below the sea surface
    z[wet] = sl - 50.0
    sea[wet] = True  # the world ocean at the edge stays an outlet
    ok = valid_edge_outlets(g, z, sea, sl)
    assert not ok[low]
    assert ok[wet]
    assert ok[border[2:]].all()
    assert not ok[~g.border].any()
    # a restricted set of exits is kept, minus the sub-sea land hex
    allowed = np.zeros(n, bool)
    allowed[border[:4]] = True
    ok2 = valid_edge_outlets(g, z, sea, sl, allowed)
    assert ok2.sum() == 3 and not ok2[low]
