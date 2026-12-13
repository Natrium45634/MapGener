"""CryosphereState v1: the minimal contract of the land cryosphere as a data provider (CSE C1).

The contract names every field once, with its representation kind, need class (C0 consumer
matrix), unit, area basis, vertical datum and the source it is read from. Kinds (the five
representation classes of the owner's C1 decision, plus the deferred contracts):

``PRIMARY``        physical state the backend produces (masses, cover, bed, balance terms)
``DERIVED``        a view computed from primaries by exactly one function (``derive.py``)
``COMPATIBILITY``  a legacy name / semantics kept for existing readers (built from the above)
``DIAGNOSTIC``     optional; never needed for a verdict of a consumer
``EVOLUTION``      only meaningful for the dynamic core (restart, seed, step controller)
``DEFERRED``       a contract kept for a later coupling (water cycle, climate, sea level);
                   not generated in CSE 1.0 unless stated

Three ice thicknesses are distinct quantities and never interchangeable:

* ``ice_thickness_covered_m``     dense ice volume / covered area ``f A`` (physical thickness
                                  of the ice on the covered part of the cell);
* ``ice_thickness_cell_equiv_m``  dense ice volume / full cell area ``A`` (= ``f H_covered``);
* ``body_thickness_geometric_m``  (dense ice + firn at its own density) / ``f A`` (the
                                  geometric column of the body; the ice surface uses it).

Statuses (field level; ``NOT_APPLICABLE`` may also be a cell mask of a VALID field):
``VALID`` (a proven zero is VALID), ``NOT_APPLICABLE``, ``UNKNOWN``, ``NOT_GENERATED``,
``STALE``, ``FAILED``. Only a VALID field holds an array; nothing else is ever read as a
physical zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

SCHEMA = "cryosphere-state/1"

# -- statuses ----------------------------------------------------------------------------------
VALID = "VALID"
NOT_APPLICABLE = "NOT_APPLICABLE"
UNKNOWN = "UNKNOWN"
NOT_GENERATED = "NOT_GENERATED"
STALE = "STALE"
FAILED = "FAILED"
STATUSES = (VALID, NOT_APPLICABLE, UNKNOWN, NOT_GENERATED, STALE, FAILED)

# -- representation kinds ----------------------------------------------------------------------
PRIMARY = "PRIMARY"
DERIVED = "DERIVED"
COMPATIBILITY = "COMPATIBILITY"
DIAGNOSTIC = "DIAGNOSTIC"
EVOLUTION = "EVOLUTION"
DEFERRED = "DEFERRED"
KINDS = (PRIMARY, DERIVED, COMPATIBILITY, DIAGNOSTIC, EVOLUTION, DEFERRED)

# -- need classes of the C0 consumer matrix (purpose STATE) ------------------------------------
NEEDS = ("REQUIRED", "DERIVED", "OPTIONAL", "EVOLUTION_ONLY", "INTERNAL_NEEDED", "DEFERRED")

# -- area bases ----------------------------------------------------------------------------------
CELL = "cell"  # per full cell (plan area A) or a whole-cell quantity
BODY = "body"  # on the covered support f A (NOT_APPLICABLE where f = 0)
LAND = "land"  # per m2 of the land of the cell (bare-surface climatology)
NONE = "none"  # ids, classes, flags


@dataclass(frozen=True)
class FieldSpec:
    """One logical field of the contract."""

    name: str
    kind: str
    need: str | None  # C0 need class for purpose STATE (None: not a C0 field)
    unit: str
    basis: str
    source: str | None  # published layer the LEGACY adapter reads (None: computed / deferred)
    semantics: str
    datum: str | None = None
    dtype: str = "float64"
    stage: str = "cryo"  # cryo (canonical set), earth (Earth stage only), handoff, biome
    note: str = ""


_SEA = "m above the sea level of the world (hydro elevation_m - sea_level_m)"

FIELDS: tuple[FieldSpec, ...] = (
    # ---------------------------------------------------------------- primary physical state
    FieldSpec(
        "cell_area_m2",
        PRIMARY,
        "DERIVED",
        "m2",
        CELL,
        "cryo_cell_area_m2",
        "real plan area of the cell (grid reference)",
    ),
    FieldSpec(
        "ice_fraction",
        PRIMARY,
        "REQUIRED",
        "1",
        CELL,
        "cryo_body_fraction_cell",
        "share of the full cell covered by the perennial ice body",
    ),
    FieldSpec(
        "ice_mass_kg",
        PRIMARY,
        "REQUIRED",
        "kg/cell",
        CELL,
        "cryo_ice_mass_kg",
        "dense glacier ice of the cell (the conserved stock)",
    ),
    FieldSpec(
        "firn_on_ice_kg",
        PRIMARY,
        "REQUIRED",
        "kg/cell",
        CELL,
        "cryo_firn_on_body_kg",
        "firn inside the body footprint (not ice: masses never overlap)",
    ),
    FieldSpec(
        "firn_off_ice_kg",
        PRIMARY,
        "REQUIRED",
        "kg/cell",
        CELL,
        "cryo_standalone_firn_kg",
        "firn and perennial snow outside the body",
    ),
    FieldSpec(
        "firn_density_kg_m3",
        PRIMARY,
        "DERIVED",
        "kg/m3",
        CELL,
        "cryo_firn_density_kg_m3",
        "column-mean firn density (geometry of the firn on the body)",
        note="NOT_APPLICABLE (NaN) where the cell holds no firn",
    ),
    FieldSpec(
        "ice_bed_elevation_m",
        PRIMARY,
        "DERIVED",
        "m",
        BODY,
        "cryo_bed_under_body_m",
        "mean bed under the covered part (facet weighted, undeformed)",
        datum=_SEA,
    ),
    FieldSpec(
        "standalone_firn_fraction",
        PRIMARY,
        "REQUIRED",
        "1",
        CELL,
        "cryo_standalone_firn_fraction_cell",
        "share of the cell under firn off the body",
    ),
    FieldSpec(
        "perennial_snow_fraction",
        PRIMARY,
        "REQUIRED",
        "1",
        CELL,
        "cryo_perennial_snow_fraction_cell",
        "share of the cell under perennial snow",
    ),
    FieldSpec(
        "glacier_system_id",
        PRIMARY,
        "REQUIRED",
        "-",
        NONE,
        "cryo_ice_id",
        "id of the connected ice body (-1: none; 0.. by area rank); a display id, not the ledger",
        dtype="int32",
    ),
    FieldSpec(
        "morphology",
        PRIMARY,
        "REQUIRED",
        "enum views.FORMS",
        NONE,
        "cryo_ice_form",
        "none / mountain glacier complex / ice cap / ice sheet / unknown",
        dtype="uint8",
    ),
    FieldSpec(
        "state_class",
        PRIMARY,
        "REQUIRED",
        "enum views.STATE_CLASSES",
        NONE,
        "cryo_state_class",
        "accumulation-fed / tongue / relic / firn / snow",
        dtype="uint8",
    ),
    FieldSpec(
        "bare_snowfall_mm_yr",
        PRIMARY,
        "REQUIRED",
        "mm w.e./yr",
        LAND,
        "cryo_bare_snowfall_mm_yr",
        "annual snowfall on the bare surface",
    ),
    FieldSpec(
        "bare_melt_potential_mm_yr",
        PRIMARY,
        "REQUIRED",
        "mm w.e./yr",
        LAND,
        "cryo_bare_melt_potential_mm_yr",
        "annual melt potential of the bare surface",
    ),
    FieldSpec(
        "bare_sublimation_potential_mm_yr",
        PRIMARY,
        "REQUIRED",
        "mm w.e./yr",
        LAND,
        "cryo_bare_sublimation_potential_mm_yr",
        "annual sublimation potential",
    ),
    FieldSpec(
        "body_snowfall_mm_yr",
        PRIMARY,
        "REQUIRED",
        "mm w.e./yr",
        BODY,
        "cryo_body_snowfall_mm_yr",
        "snowfall term of the body SMB",
    ),
    FieldSpec(
        "body_melt_mm_yr",
        PRIMARY,
        "REQUIRED",
        "mm w.e./yr",
        BODY,
        "cryo_body_melt_mm_yr",
        "melt term of the body SMB (gross; refreeze not modelled)",
    ),
    FieldSpec(
        "body_sublimation_mm_yr",
        PRIMARY,
        "REQUIRED",
        "mm w.e./yr",
        BODY,
        "cryo_body_sublimation_mm_yr",
        "sublimation term of the body SMB",
    ),
    FieldSpec(
        "solid_discharge_sea_kg_yr",
        PRIMARY,
        "INTERNAL_NEEDED",
        "kg/yr",
        CELL,
        "cryo_calving_sea_kg_yr",
        "terminal solid flux of grounded ice into the sea at the source cell (feeds the "
        "shelves); a solid export, never liquid runoff",
    ),
    FieldSpec(
        "shelf_thickness_m",
        PRIMARY,
        "REQUIRED",
        "m",
        CELL,
        "shelf_thickness_m",
        "floating shelf thickness (flux constrained P0; floating, not grounded)",
        stage="earth",
    ),
    # --------------------------------------------------------------- derived (one function each)
    FieldSpec("body_area_m2", DERIVED, None, "m2", CELL, None, "covered support f A"),
    FieldSpec(
        "ice_volume_m3",
        DERIVED,
        None,
        "m3/cell",
        CELL,
        None,
        "dense ice volume M / rho_i (rho_i = 917)",
    ),
    FieldSpec(
        "ice_thickness_covered_m",
        DERIVED,
        "DERIVED",
        "m",
        BODY,
        "cryo_dense_ice_thickness_on_body_m",
        "dense ice volume / (f A): physical ice thickness on the covered part",
    ),
    FieldSpec(
        "ice_thickness_cell_equiv_m",
        DERIVED,
        "DERIVED",
        "m",
        CELL,
        "land_ice_thickness_m",
        "dense ice volume / A = f H_covered (cell equivalent)",
    ),
    FieldSpec(
        "body_thickness_geometric_m",
        DERIVED,
        "DERIVED",
        "m",
        BODY,
        "cryo_body_thickness_on_body_m",
        "(dense ice + firn at its own density) / (f A): geometric column of the body",
    ),
    FieldSpec(
        "ice_equiv_thickness_on_body_m",
        DERIVED,
        "DERIVED",
        "m i.e.",
        BODY,
        "cryo_ice_equivalent_thickness_on_body_m",
        "(dense ice + firn on the body) / (rho_i f A): ice-equivalent load column",
    ),
    FieldSpec(
        "ice_surface_elevation_m",
        DERIVED,
        "DERIVED",
        "m",
        BODY,
        "cryo_ice_surface_elevation_m",
        "bed under the body + geometric body thickness",
        datum=_SEA,
    ),
    FieldSpec(
        "firn_mass_kg",
        DERIVED,
        "DERIVED",
        "kg/cell",
        CELL,
        "cryo_firn_mass_kg",
        "all firn of the cell (on + off the body)",
    ),
    FieldSpec(
        "bare_balance_mm_yr",
        DERIVED,
        "REQUIRED",
        "mm w.e./yr",
        LAND,
        "cryo_bare_balance_mm_yr",
        "bare snowfall - melt potential - sublimation potential",
        note="0 on ocean cells in the core (land-only quantity)",
    ),
    FieldSpec(
        "body_smb_mm_yr",
        DERIVED,
        "REQUIRED",
        "mm w.e./yr",
        BODY,
        "cryo_body_smb_mm_yr",
        "body snowfall - melt - sublimation (one SMB)",
    ),
    FieldSpec(
        "land_surface_with_ice_m",
        DERIVED,
        "DERIVED",
        "m",
        CELL,
        "land_surface_with_ice_m",
        "cell-mean surface: bed + f H_geometric + delayed deflection w (diagnostic w)",
        datum=_SEA,
        stage="earth",
    ),
    # ----------------------------------------------------------------------- compatibility
    FieldSpec(
        "land_ice_smb_m_yr",
        COMPATIBILITY,
        "DERIVED",
        "m i.e./yr",
        LAND,
        "land_ice_smb_m_yr",
        "legacy view: cell net SMB / rho_i",
    ),
    FieldSpec(
        "ice_velocity_m_yr",
        COMPATIBILITY,
        "DERIVED",
        "m/yr",
        CELL,
        "ice_velocity_m_yr",
        "LEGACY: depth-mean SIA flow speed of the last solver step (edge maximum); "
        "NOT a surface velocity. A STATE backend publishes a labelled balance-velocity "
        "estimate here",
    ),
    FieldSpec(
        "glacial_erosion_mm_yr",
        COMPATIBILITY,
        "DERIVED",
        "mm/yr",
        CELL,
        "glacial_erosion_mm_yr",
        "sliding-proxy erosion rate (SYNTHETIC_PROXY) from the speed above",
        stage="earth",
    ),
    FieldSpec(
        "paleo_glaciation_evidence",
        COMPATIBILITY,
        None,
        "bool",
        NONE,
        None,
        "biome view ice_initial_condition: evidence of a former ice cover used by the "
        "subbiome predicates (glacial history, meltwater route)",
        dtype="bool",
        stage="biome",
        note="LEGACY: ice_seed_m > 0 (the spin-up seed stands in for past glaciation); "
        "a STATE backend has no history and publishes UNKNOWN",
    ),
    # -------------------------------------------------------------------------- diagnostics
    FieldSpec(
        "relic_firn_fraction",
        DIAGNOSTIC,
        "OPTIONAL",
        "1",
        CELL,
        "cryo_relic_firn_fraction_cell",
        "firn without current accumulation (history)",
    ),
    FieldSpec(
        "firn_unknown_area_kg",
        DIAGNOSTIC,
        "OPTIONAL",
        "kg/cell",
        CELL,
        "cryo_firn_unknown_area_kg",
        "firn below the detection limit (area unknown)",
    ),
    FieldSpec(
        "firn_on_ice_fraction",
        DIAGNOSTIC,
        "OPTIONAL",
        "1",
        CELL,
        "cryo_firn_on_glacier_fraction_cell",
        "accumulation facies inside the body",
    ),
    FieldSpec(
        "bare_ice_fraction",
        DIAGNOSTIC,
        "OPTIONAL",
        "1",
        CELL,
        "cryo_bare_ice_fraction_cell",
        "ablation facies inside the body",
    ),
    FieldSpec(
        "accumulation_potential_fraction",
        DIAGNOSTIC,
        "OPTIONAL",
        "1",
        CELL,
        "cryo_accumulation_potential_fraction",
        "climatological accumulation potential (never cover)",
    ),
    FieldSpec(
        "smb_kg_m2_yr",
        DIAGNOSTIC,
        "OPTIONAL",
        "kg m-2 yr-1",
        CELL,
        "cryo_smb_kg_m2_yr",
        "net surface balance of the cell, last solver step",
    ),
    FieldSpec(
        "flux_div_kg_m2_yr",
        DIAGNOSTIC,
        "OPTIONAL",
        "kg m-2 yr-1",
        CELL,
        "cryo_flux_div_kg_m2_yr",
        "ice flux divergence, last solver step",
    ),
    FieldSpec(
        "bare_rain_mm_yr",
        DIAGNOSTIC,
        "OPTIONAL",
        "mm/yr",
        LAND,
        "cryo_bare_rain_mm_yr",
        "rain on the bare surface (owned by the precipitation ledger)",
    ),
    FieldSpec(
        "grounding_line",
        DIAGNOSTIC,
        "OPTIONAL",
        "bool",
        NONE,
        "grounding_line",
        "grounding line cells of the shelves",
        dtype="bool",
        stage="earth",
    ),
    FieldSpec(
        "bedrock_deflection_m",
        DIAGNOSTIC,
        "OPTIONAL",
        "m",
        CELL,
        "bedrock_deflection_m",
        "delayed isostatic deflection (diagnostic, not applied to relief)",
        stage="earth",
    ),
    # ----------------------------------------------------------------------- evolution only
    FieldSpec(
        "ice_seed_m",
        EVOLUTION,
        "EVOLUTION_ONLY",
        "m",
        CELL,
        "ice_seed_m",
        "initial (seed) thickness of the dynamic spin-up",
    ),
    FieldSpec(
        "firn_facet_kg",
        EVOLUTION,
        "EVOLUTION_ONLY",
        "kg",
        CELL,
        "cryo_firn_facet_kg",
        "restart: firn per facet (9, H, W)",
        dtype="float32",
    ),
    FieldSpec(
        "firn_facet_span_yr",
        EVOLUTION,
        "EVOLUTION_ONLY",
        "yr",
        CELL,
        "cryo_firn_facet_span_yr",
        "restart: firn age span per facet",
        dtype="float32",
    ),
    FieldSpec(
        "dt_level",
        EVOLUTION,
        "EVOLUTION_ONLY",
        "-",
        NONE,
        "cryo_dt_level",
        "step-controller level of the dynamic core",
        dtype="int16",
    ),
    # ------------------------------------------------------------------------------ deferred
    FieldSpec(
        "handoff_accumulation_kg_yr",
        DEFERRED,
        "DEFERRED",
        "kg/yr",
        CELL,
        "cryo_handoff_accumulation_kg_yr",
        "current-epoch accumulation (1 yr window)",
        stage="handoff",
    ),
    FieldSpec(
        "handoff_melt_kg_yr",
        DEFERRED,
        "DEFERRED",
        "kg/yr",
        CELL,
        "cryo_handoff_melt_kg_yr",
        "current-epoch firn + ice melt release (liquid; routing pending, GWC-D)",
        stage="handoff",
    ),
    FieldSpec(
        "handoff_sublimation_kg_yr",
        DEFERRED,
        "DEFERRED",
        "kg/yr",
        CELL,
        "cryo_handoff_sublimation_kg_yr",
        "current-epoch firn + ice sublimation (vapour)",
        stage="handoff",
    ),
    FieldSpec(
        "handoff_calving_receiver_kg_yr",
        DEFERRED,
        "DEFERRED",
        "kg/yr",
        CELL,
        "cryo_handoff_calving_receiver_kg_yr",
        "solid discharge at the receiver cell",
        stage="handoff",
    ),
    FieldSpec(
        "runoff_release_monthly_kg",
        DEFERRED,
        None,
        "kg/cell/month",
        CELL,
        None,
        "net liquid water released to routing per month (after retention / refreeze); "
        "GWC-D contract, not generated in CSE 1.0",
        stage="future",
    ),
    FieldSpec(
        "surface_albedo_monthly",
        DEFERRED,
        None,
        "1",
        CELL,
        None,
        "effective albedo for a climate feedback; not generated in CSE 1.0",
        stage="future",
    ),
    FieldSpec(
        "sea_level_equivalent_m",
        DEFERRED,
        None,
        "m",
        NONE,
        None,
        "conditional SLE of all reservoirs above flotation; reported, never applied "
        "to the sea in CSE 1.0",
        stage="future",
    ),
)

BY_NAME = {f.name: f for f in FIELDS}
BY_SOURCE = {f.source: f for f in FIELDS if f.source}
assert len(BY_NAME) == len(FIELDS), "duplicate contract name"
assert len(BY_SOURCE) == sum(1 for f in FIELDS if f.source), "two fields share a source"

#: snow ownership (owner decision C0/1): the seasonal snow cycle belongs to hydrology v45; CSE
#: owns perennial snow, firn and ice bodies. Known parallel snow budgets (to be unified later,
#: not in CSE): v50 biome patches, v54 weather-year glacier budget.
OWNERSHIP = {
    "seasonal_snow": "hydrology_v45 (snow_swe_* monthly); CSE does not recompute it",
    "perennial_snow_firn_ice": "cryosphere (this contract)",
    "known_duplicates": ["v50 biome-patch seasonal snow", "v54 weather-year glacier budget"],
}


class FieldNotAvailable(LookupError):
    """A field was read whose status is not VALID (never a physical zero)."""

    def __init__(self, name, status, reason=""):
        super().__init__(f"{name}: {status}" + (f" ({reason})" if reason else ""))
        self.name, self.status, self.reason = name, status, reason


@dataclass
class CryosphereStateV1:
    """One published cryosphere state. Arrays are flat ``(n,)`` (``(9, n)`` for facets)."""

    shape: tuple
    provenance: dict
    values: dict = field(default_factory=dict)  # name -> ndarray, only for VALID fields
    status: dict = field(default_factory=dict)  # name -> status
    reason: dict = field(default_factory=dict)  # name -> why the status is not VALID
    na_mask: dict = field(default_factory=dict)  # name -> bool (n,) NOT_APPLICABLE cells
    land: np.ndarray | None = None  # (n,) land cells of the grid (input mask)
    bed_m: np.ndarray | None = None  # (n,) cell-mean bed on the sea-level datum (input)
    _derived: dict = field(default_factory=dict, repr=False)

    @property
    def n(self) -> int:
        return int(np.prod(self.shape))

    def get(self, name: str) -> np.ndarray:
        """Value of a VALID field (primary, compatibility, diagnostic or derived)."""
        spec = BY_NAME[name]
        if spec.kind == DERIVED and spec.name not in self.values:
            from .derive import compute

            if name not in self._derived:
                self._derived[name] = compute(self, name)
            return self._derived[name]
        st = self.status.get(name, NOT_GENERATED)
        if st != VALID:
            raise FieldNotAvailable(name, st, self.reason.get(name, ""))
        return self.values[name]

    def field_status(self, name: str) -> str:
        spec = BY_NAME[name]
        if spec.kind == DERIVED and name not in self.status:
            from .derive import inputs_status

            return inputs_status(self, name)
        return self.status.get(name, NOT_GENERATED)

    def counts(self) -> dict:
        """Number of fields per (kind, status)."""
        out: dict = {}
        for f in FIELDS:
            k = (f.kind, self.field_status(f.name))
            out[k] = out.get(k, 0) + 1
        return out
