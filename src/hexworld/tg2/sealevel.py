"""TG2 M1: sea level from a land-fraction target or a water volume (TZ TG2 §5.5, codex 121).

* **Land-fraction mode**: ``z_sea = F^-1(1 - f_land)`` - an area-weighted quantile of the
  heights. The heights themselves are never rescaled to reach a land share.
* **Water-volume mode**: solve ``V(z) = sum A_i max(0, z - h_i)`` over the cells that are
  *connected to the ocean* at level ``z`` (flooded from the ocean seeds, e.g. the window
  edge) for a given ``V_w``. ``V`` is monotonic non-decreasing in ``z``, so bisection is
  exact to the tolerance. A depression below ``z`` that is not connected is not ocean; it
  is reported as an isolated basin (its lake level is a separate water body).
"""

from __future__ import annotations

import numpy as np

from ..stages.hydrology import Graph


def level_for_land_fraction(z, area_m2, f_land: float) -> float:
    z = np.asarray(z, dtype=np.float64).ravel()
    a = np.broadcast_to(np.asarray(area_m2, dtype=np.float64), z.shape).ravel()
    order = np.argsort(z, kind="stable")
    cum = np.cumsum(a[order]) / a.sum()
    k = int(np.searchsorted(cum, 1.0 - f_land, side="left"))
    return float(z[order][min(k, z.size - 1)])


def connected_ocean(z, level: float, seeds, graph: Graph) -> np.ndarray:
    """Cells below ``level`` reachable from ``seeds`` through cells below ``level``."""
    z = np.asarray(z, dtype=np.float64).ravel()
    below = z < level
    out = np.zeros(z.size, bool)
    stack = [int(i) for i in np.nonzero(np.asarray(seeds, bool).ravel() & below)[0]]
    for i in stack:
        out[i] = True
    nbr = graph.nbr
    while stack:
        c = stack.pop()
        for m in nbr[c]:
            if m >= 0 and below[m] and not out[m]:
                out[m] = True
                stack.append(int(m))
    return out


def ocean_volume(z, area_m2, level: float, seeds, graph: Graph) -> float:
    z = np.asarray(z, dtype=np.float64).ravel()
    oc = connected_ocean(z, level, seeds, graph)
    a = np.broadcast_to(np.asarray(area_m2, dtype=np.float64), z.shape).ravel()
    return float(np.sum(a[oc] * (level - z[oc])))


def level_for_volume(z, area_m2, volume_m3: float, seeds, graph: Graph, tol_m=1e-3):
    """Bisection on the monotonic ``V(z)``; returns (level, ocean mask, isolated mask)."""
    z = np.asarray(z, dtype=np.float64).ravel()
    lo, hi = float(z.min()), float(z.max()) + volume_m3 / float(np.mean(area_m2)) / z.size + 1.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if ocean_volume(z, area_m2, mid, seeds, graph) < volume_m3:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol_m:
            break
    level = 0.5 * (lo + hi)
    oc = connected_ocean(z, level, seeds, graph)
    isolated = (z < level) & ~oc
    return level, oc, isolated
