"""Geological heritage of the continents (TZ 6.1.1): crustal blocks, geological provinces,
ancient structures and the relief they leave inside the plates.

The recent geohistory of v3 is a window of a few tens of Ma; the continents enter it with
a structure inherited from a much longer past. This package builds a deterministic,
clearly labelled *generated prior* of that past in the material (plate) coordinates of the
v3 baseline and evaluates its surface expression analytically at any point, so it rides
with the plates, does not depend on the hex size and is added once, before the consumers.

Only ``relief_model == "inherited_v1"`` uses it; ``"legacy"`` reproduces the previous
generator exactly.
"""

from .model import (
    HERITAGE_VERSION,
    KIND_CODES,
    STRUCTURE_CODES,
    CrustalBlock,
    GeologicalProvince,
    GeoStructure,
    HeritageModel,
    ReliefEvent,
    build_heritage,
    compact_profile,
    residual_relief,
)

__all__ = [
    "HERITAGE_VERSION",
    "KIND_CODES",
    "STRUCTURE_CODES",
    "CrustalBlock",
    "GeologicalProvince",
    "GeoStructure",
    "HeritageModel",
    "ReliefEvent",
    "build_heritage",
    "compact_profile",
    "residual_relief",
]
