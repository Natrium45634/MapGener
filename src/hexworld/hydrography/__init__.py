"""Hydrography of TZ 6.1.2: the river graph, named rivers, systems, catchments, geometry.

Built from the fields of the existing hydrology owner (v4 receivers, discharge, area,
lakes, basins; the monthly runoff of v4.5) — no second hydrology. Pure function of the
saved fields + the seed, so old saves get it too (a rebuild from valid saved receivers).
"""

from .model import (
    HYDROGRAPHY_VERSION,
    Hydrography,
    build_hydrography,
    get_hydrography,
    stroke_px,
)

__all__ = [
    "HYDROGRAPHY_VERSION",
    "Hydrography",
    "build_hydrography",
    "get_hydrography",
    "stroke_px",
]
