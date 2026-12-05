"""TG2 synthetic fixtures (TZ TG2 §0 p.4) and the legacy erosion core for A/B runs.

Every fixture is defined in physical units (km, m, m/yr) on a plane hex window, so the
same landscape can be built at 25/50/75 km (TZ T18) or rotated (T17). ``legacy_core``
reruns the two legacy v4 mechanisms that decide the large-scale shape - implicit stream
power on the whole hex and the hex-scale linear diffusion (D = 800 m^2/yr) - with the
legacy functions themselves (``stages/landscape.py``); the v4 climate feedback and the
v4 deposition are not part of the core (stated in every comparison).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..geometry import HexLayout
from ..stages.hydrology import Graph, accumulate, hex_graph, route


@dataclass
class Fixture:
    name: str
    layout: HexLayout
    graph: Graph
    z: np.ndarray  # mean surface, m, 1-D
    uplift_m_yr: np.ndarray
    runoff_mm_yr: np.ndarray
    resistance: np.ndarray
    sea: np.ndarray
    sea_level_m: float = 0.0

    @property
    def outlet(self):
        return self.sea | self.graph.border

    @property
    def shape(self):
        return (self.layout.height, self.layout.width)

    @property
    def area_m2(self):
        return self.layout.hex_area_km2 * 1e6

    @property
    def spacing_m(self):
        return self.layout.spacing_km * 1000.0


def _grid(width_km, height_km, spacing_km):
    w = max(3, int(round(width_km / (1.5 * spacing_km / math.sqrt(3.0)))))
    h = max(3, int(round(height_km / spacing_km)))
    lay = HexLayout(w, h, float(spacing_km), 0.0, 0.0)
    x, y = lay.centers()
    return lay, x.ravel(), y.ravel()


def _make(name, lay, z, uplift=None, runoff=600.0, resistance=0.62, sea_level=0.0):
    n = z.size
    g = hex_graph(lay)
    up = np.zeros(n) if uplift is None else np.broadcast_to(uplift, (n,)).astype(np.float64)
    ro = np.broadcast_to(np.asarray(runoff, np.float64), (n,)).copy()
    rs = np.broadcast_to(np.asarray(resistance, np.float64), (n,)).copy()
    return Fixture(name, lay, g, z.astype(np.float64), up.copy(), ro, rs, z <= sea_level, sea_level)


def orogen(
    spacing_km=25.0,
    active=True,
    angle_deg=0.0,
    extent_km=(1500.0, 1200.0),
    peak_m=3000.0,
    width_km=150.0,
    uplift_mm_yr=1.0,
    runoff=600.0,
):
    """A ridge belt on a 400 m platform with a sea strip on the left edge. ``active``:
    uplift on the belt; otherwise an ancient belt (no uplift, more resistant rock)."""
    lay, x, y = _grid(*extent_km, spacing_km)
    cx, cy = x.mean(), y.mean()
    a = math.radians(angle_deg)
    d = (x - cx) * math.cos(a) + (y - cy) * math.sin(a)  # across the belt
    belt = np.exp(-((d / width_km) ** 2))
    z = 400.0 + peak_m * belt
    z = np.where(x < 0.12 * x.max(), -200.0, z)
    up = (uplift_mm_yr * 1e-3 * belt) if active else None
    return _make(
        "active_orogen" if active else "ancient_orogen",
        lay,
        z,
        up,
        runoff,
        0.62 if active else 0.85,
    )


def plateau_canyon(spacing_km=25.0, extent_km=(1200.0, 800.0)):
    """A 1500 m plateau whose river leaves through a canyon to the sea on the left."""
    lay, x, y = _grid(*extent_km, spacing_km)
    z = np.full(x.size, 1500.0)
    z = np.where(x < 0.1 * x.max(), -200.0, z)
    mid = np.abs(y - y.mean()) < 0.6 * spacing_km
    z = np.where(mid & (x >= 0.1 * x.max()), 1500.0 - 600.0 * (1 - x / x.max()), z)
    return _make("plateau_canyon", lay, z, None, 500.0)


def rift(spacing_km=25.0, extent_km=(1200.0, 1000.0)):
    """Two rift shoulders around a closed graben floor at 300 m (an endorheic basin)."""
    lay, x, y = _grid(*extent_km, spacing_km)
    d = np.abs(x - x.mean())
    z = 900.0 + 700.0 * np.exp(-(((d - 90.0) / 60.0) ** 2)) - 600.0 * np.exp(-((d / 50.0) ** 2))
    z = np.where(x < 0.1 * x.max(), -200.0, z)
    return _make("rift", lay, z, None, 400.0)


def sedimentary_basin(spacing_km=25.0, extent_km=(1200.0, 1000.0)):
    """A closed basin (floor 100 m) surrounded by 1200 m highlands; no sea."""
    lay, x, y = _grid(*extent_km, spacing_km)
    r = np.hypot(x - x.mean(), y - y.mean())
    z = 100.0 + 1100.0 * np.clip((r - 150.0) / 300.0, 0.0, 1.0)
    return _make("sedimentary_basin", lay, z, None, 300.0, sea_level=-1e9)


def flat(spacing_km=25.0, extent_km=(800.0, 600.0), runoff=0.0):
    lay, x, y = _grid(*extent_km, spacing_km)
    z = 500.0 + 0.0 * x
    z = np.where(x < 0.1 * x.max(), -200.0, z)
    return _make("flat", lay, z, None, runoff)


def ocean_age(spacing_km=50.0, extent_km=(3000.0, 1000.0), spreading_mm_yr=30.0):
    """Crustal age (Ma) growing away from a ridge in the middle: t = |x - x0| / v."""
    lay, x, _ = _grid(*extent_km, spacing_km)
    age = np.abs(x - x.mean()) * 1e3 / (spreading_mm_yr * 1e-3) / 1e6
    return lay, age


def legacy_core(
    fx: Fixture, duration_yr=2.0e6, steps=8, k=1.0e-7, m=0.5, d_m2_yr=800.0, q_ref_mm_yr=300.0
):
    """Implicit stream power on the whole hex + hex-scale linear diffusion (legacy v4)."""
    from ..stages.landscape import _laplacian, implicit_incision

    z = fx.z.copy()
    dt = duration_yr / steps
    area = fx.area_m2
    L = fx.spacing_m
    for _ in range(steps):
        z = z + fx.uplift_m_yr * dt
        rt = route(z, fx.outlet, fx.graph)
        Q = accumulate(rt, np.maximum(fx.runoff_mm_yr, 0) * 1e-3 * area)
        a_eff = Q / (q_ref_mm_yr * 1e-3)
        f = k * np.exp(3.0 * (0.62 - fx.resistance)) * a_eff**m * dt / L
        lake = rt.routing_m > z + 1e-6
        z = implicit_incision(z, rt.receiver, rt.order, f, 0.0, rt.outlet | lake | fx.sea)
        if d_m2_yr > 0:
            lim = 0.25 * L * L / d_m2_yr
            nsub = max(1, int(math.ceil(dt / lim)))
            for _ in range(nsub):
                z = z + np.where(fx.sea, 0.0, (dt / nsub) * d_m2_yr * _laplacian(z, fx.graph))
    return z
