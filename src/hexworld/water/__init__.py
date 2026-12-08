"""Global water cycle basis (GWC 1.1, stage GWC-B): units, geometry, transfer ledger,
revisions and snapshots. The physics stays with the owners of each reservoir; this package
is how they book and publish their water."""

from .geometry import WaterGeometry, build, nominal_cell_area_m2, split_area
from .ledger import (
    MODES,
    LedgerError,
    ReplayedTransaction,
    Transfer,
    WaterLedger,
    transaction_id,
)
from .state import Revisions, StaleRevision, WaterSnapshot, WorldWaterState
from .units import (
    RHO_ICE,
    RHO_SEA,
    RHO_W,
    SECONDS_PER_YEAR,
    FieldMeta,
    WaterUnitError,
    kg_to_mm_we,
    mass_from_thickness,
    mm_we_to_kg,
    thickness_m,
)

__all__ = [
    "MODES",
    "RHO_ICE",
    "RHO_SEA",
    "RHO_W",
    "SECONDS_PER_YEAR",
    "FieldMeta",
    "LedgerError",
    "ReplayedTransaction",
    "Revisions",
    "StaleRevision",
    "Transfer",
    "WaterGeometry",
    "WaterLedger",
    "WaterSnapshot",
    "WaterUnitError",
    "WorldWaterState",
    "build",
    "kg_to_mm_we",
    "mass_from_thickness",
    "mm_we_to_kg",
    "nominal_cell_area_m2",
    "split_area",
    "thickness_m",
    "transaction_id",
]
