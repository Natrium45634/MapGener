"""CSE C2: the cost of absence - an O(N) detector of perennial land ice and the STATE path that
publishes a proven empty cryosphere without the dynamic core (BENCHMARK_PLAN section 1).

The core gains mass only from snow that outlives the year on a bare facet (``surviving`` of
:func:`hexworld.cryo.smb.annual`); every other term removes or moves mass. Hence, with no
inherited ice and no land facet with surviving snow, the empty cryosphere is the state the
core reaches from no ice: ``ABSENT``. Otherwise ``POSSIBLE``: the columns with surviving snow
are the active area and the glacier fields stay ``NOT_GENERATED`` until a STATE builder for
them exists (C3/C4) - never zero. Seasonal snow is not modelled here: it belongs to the
hydrology v45 (``contract.OWNERSHIP``).

The detector evaluates the same functions on the same forcing as the core
(``stage.build``, ``smb.radiation_factors``, ``smb.annual``) and the same bit test as the
core's ``_static_live``; it never constructs :class:`hexworld.cryo.model.Cryosphere`.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from ..cryo import smb as S
from ..cryo.smb import FACET_W
from . import contract as C
from .ledger import Ledger

ABSENT = "ABSENT"
POSSIBLE = "POSSIBLE"

#: fields of a proven empty cryosphere (exact zeros) and of an empty body set (-1 / none)
_ZERO_CELL = ("ice_fraction", "ice_mass_kg", "firn_on_ice_kg", "firn_off_ice_kg",
              "standalone_firn_fraction", "perennial_snow_fraction", "solid_discharge_sea_kg_yr",
              "relic_firn_fraction", "firn_unknown_area_kg", "firn_on_ice_fraction",
              "bare_ice_fraction", "smb_kg_m2_yr", "flux_div_kg_m2_yr")  # fmt: skip
#: fields that only exist on a body (all cells NOT_APPLICABLE when there is none)
_BODY_ONLY = ("ice_bed_elevation_m", "body_snowfall_mm_yr", "body_melt_mm_yr",
              "body_sublimation_mm_yr")  # fmt: skip
#: bare-surface terms (facet weighted, as ``cryo.views.derive``), land only
_BARE = ("bare_snowfall_mm_yr", "bare_melt_potential_mm_yr", "bare_sublimation_potential_mm_yr",
         "bare_rain_mm_yr")  # fmt: skip


@dataclass
class Detection:
    status: str
    reason: str
    active: np.ndarray  # (n,) bool: land cells with surviving snow on a facet (or inherited ice)
    on: np.ndarray  # land cell indices (columns of the facet arrays)
    bare: dict  # facet potentials (9, m) of the land columns
    kf: np.ndarray
    timings: dict = field(default_factory=dict)

    @property
    def n_active(self) -> int:
        return int(self.active.sum())


def detect(forcing, sp: S.SMBParams, inherited_ice_kg=None) -> Detection:
    """ABSENT / POSSIBLE of perennial land ice for one full-grid forcing (no kernel, no
    dynamics). ``inherited_ice_kg`` (n,) ice present before the epoch (a scenario input, e.g.
    a transient climate): any of it makes the cryosphere POSSIBLE whatever the present balance.
    """
    land = np.asarray(forcing.land, bool)
    on = np.nonzero(land)[0]
    return detect_columns(on, land.size, forcing.t_m[:, on], forcing.p_m[:, on],
                          forcing.sub_m[:, on], forcing.lat_deg[on], forcing.sigma_m[on],
                          forcing.z_m[on], sp, inherited_ice_kg)  # fmt: skip


def detect_columns(on, n, t_m, p_m, sub_m, lat_deg, sigma_m, z_m, sp: S.SMBParams,
                   inherited_ice_kg=None) -> Detection:  # fmt: skip
    """The detector on the land columns ``on`` (global indices into ``n`` cells) with their
    compact forcing (12, m) / (m,) - the same arithmetic as :func:`detect` column by column."""
    t0 = time.perf_counter()
    on = np.asarray(on, np.int64)
    every = np.ones(on.size, bool)
    reasons = S.validate_forcing(every, temperature=t_m, precip=p_m, sublimation=sub_m,
                                 sigma=sigma_m, elevation=z_m)  # fmt: skip
    if reasons:
        raise S.ForcingError(reasons)
    kf = S.radiation_factors(lat_deg, sigma_m, sp)
    t1 = time.perf_counter()
    bare = S.annual(t_m, p_m, sub_m, sigma_m, kf, sp)
    t2 = time.perf_counter()
    surv = bare["surviving"]
    # the core's own test (``Cryosphere._static_live``): any bit set, a negative zero counts
    live_col = (surv.view(np.uint64) != 0).any(axis=0)
    finite = all(bool(np.isfinite(v).all()) for v in bare.values())
    active = np.zeros(n, bool)
    active[on[live_col]] = True
    inherited = np.zeros(n, bool)
    if inherited_ice_kg is not None:
        inherited = np.asarray(inherited_ice_kg, np.float64).reshape(n).view(np.uint64) != 0
        active |= inherited
    if not finite:
        status, why = POSSIBLE, "non-finite bare snow potential: absence not proven"
    elif inherited.any():
        status, why = POSSIBLE, f"inherited ice in {int(inherited.sum())} cells"
    elif live_col.any():
        status, why = POSSIBLE, f"surviving snow on {int(live_col.sum())} land columns"
    else:
        status, why = ABSENT, "no inherited ice and no land facet keeps snow through the year"
    tm = {"radiation_s": t1 - t0, "annual_s": t2 - t1, "decide_s": time.perf_counter() - t2}
    return Detection(status, why, active, on, bare, kf, tm)


def _shared(n, value, dtype=np.float64):
    """One read-only constant array shared by every field that holds it (no copies)."""
    a = np.full(n, value, dtype)
    a.flags.writeable = False
    return a


def bare_terms(det: Detection, n: int, sp: S.SMBParams) -> dict:
    """(n,) facet-weighted bare-surface terms of the land columns (``cryo.views.derive``
    formulas); NaN off the land (NOT_APPLICABLE)."""
    b = det.bare
    on = det.on
    out = {}
    for key, val in (("bare_snowfall_mm_yr", "snowfall"), ("bare_rain_mm_yr", "rain")):
        a = np.full(n, np.nan)
        if on.size:
            a[on] = (FACET_W[:, None] * b[val]).sum(axis=0)
        out[key] = a
    melt = np.full(n, np.nan)
    sub = np.full(n, np.nan)
    if on.size:
        melt[on] = (FACET_W[:, None] * (b["snow_melt"] + sp.k_ice_mm * b["e_left"])).sum(axis=0)
        sub[on] = (FACET_W[:, None] * (b["snow_sublimation"] + b["sub_left"])).sum(axis=0)
    out["bare_melt_potential_mm_yr"] = melt
    out["bare_sublimation_potential_mm_yr"] = sub
    return out


def state_from_detection(det: Detection, geom, forcing, sp: S.SMBParams, shape,
                         provenance: dict | None = None):  # fmt: skip
    """CryosphereStateV1 of the STATE path (backend STATE_C2) and its period ledger.

    ABSENT: the empty cryosphere is VALID (exact zeros, ids -1, form none); POSSIBLE: only the
    bare-surface terms and the cell areas are VALID, the glacier fields are NOT_GENERATED.
    Evolution, handoff and deferred fields are NOT_GENERATED in both (no history exists).
    """
    land = np.asarray(forcing.land, bool)
    n = land.size
    bed = np.asarray(forcing.z_m, np.float64)
    absent = det.status == ABSENT
    prov = {
        "schema": C.SCHEMA,
        "backend": "STATE_C2",
        "state_regime": "PRESENT_CLIMATE_STATE",
        "detector": det.status,
        "detector_reason": det.reason,
        "active_cells": det.n_active,
        "ownership": C.OWNERSHIP,
        "handoff_status": "NOT_GENERATED",
    }
    prov.update(provenance or {})
    st = C.CryosphereStateV1(tuple(shape), prov, land=land, bed_m=bed)
    st.values["cell_area_m2"] = np.asarray(geom.area_m2, np.float64).copy()
    st.status["cell_area_m2"] = C.VALID
    for k, v in bare_terms(det, n, sp).items():
        st.values[k] = v
        st.status[k] = C.VALID
    zero = _shared(n, 0.0)
    nan = _shared(n, np.nan)
    for f in C.FIELDS:
        if f.name in st.status or f.kind == C.DERIVED:
            continue
        if absent and f.name in _ZERO_CELL:
            st.values[f.name] = zero
            st.status[f.name] = C.VALID
            st.reason[f.name] = "proven absent (C2 detector)"
        elif absent and f.name == "land_ice_smb_m_yr":
            # the core's applied balance of the land: zero with nothing to apply it to
            st.values[f.name] = np.where(land, 0.0, np.nan)
            st.status[f.name] = C.VALID
        elif absent and f.name == "glacier_system_id":
            st.values[f.name] = _shared(n, -1, np.int32)
            st.status[f.name] = C.VALID
        elif absent and f.name in ("morphology", "state_class"):
            st.values[f.name] = _shared(n, 0, np.uint8)
            st.status[f.name] = C.VALID
        elif absent and f.name == "firn_density_kg_m3":
            st.values[f.name] = nan  # no firn anywhere: NA in every cell
            st.status[f.name] = C.VALID
        elif absent and f.name in _BODY_ONLY:
            st.values[f.name] = nan
            st.status[f.name] = C.VALID
        elif absent and f.name == "ice_velocity_m_yr":
            st.values[f.name] = zero
            st.status[f.name] = C.VALID
            st.reason[f.name] = "no ice: no flow (depth-mean SIA speed contract)"
        elif f.name == "paleo_glaciation_evidence":
            st.status[f.name] = C.UNKNOWN
            st.reason[f.name] = "STATE has no history: past glaciation is not known"
        elif f.kind == C.EVOLUTION:
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = "STATE: no spin-up history"
        elif f.stage == "handoff":
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = "flux handoff not generated by the STATE path in C2"
        elif f.source is None:
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = "deferred contract: not generated in CSE 1.0"
        elif f.stage == "earth":
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = "Earth-stage field: not part of the C2 STATE path"
        else:
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = (
                "perennial ice possible: no STATE builder yet (C3/C4)" if not absent else
                "not generated"
            )  # fmt: skip
    from . import derive as D

    for f in C.FIELDS:
        if st.field_status(f.name) != C.VALID:
            continue
        try:
            m = D.na_mask(st, f.name)
        except C.FieldNotAvailable:
            m = None
        if m is not None and m.any():
            st.na_mask[f.name] = m
    led = Ledger(years=1.0, terms={}, status={}, numerical_kg=0.0, storage_change_kg=0.0,
                 source="STATE_C2")  # fmt: skip
    for k in ("P", "I", "R", "E", "D"):
        if absent:
            led.terms[k] = 0.0
            led.status[k] = C.VALID
        else:
            led.terms[k] = None
            led.status[k] = C.NOT_GENERATED
    if not absent:
        led.storage_change_kg = None
    return st, led


def run_state(config, project, sp: S.SMBParams | None = None):
    """The STATE path of C2 on the land columns: compact forcing, detector, published state.

    Returns ``(state, ledger, detection, land_forcing)``; never builds the cryosphere graph or
    the dynamic core."""
    from types import SimpleNamespace

    from ..cryo import stage as CS
    from .forcing import build_land, cell_area_m2

    if sp is None:
        sp = CS.params(config, "earth_v53").smb
    lf = build_land(config, project)
    det = detect_columns(lf.on, lf.n, lf.t_m, lf.p_m, lf.sub_m, lf.lat_deg, lf.sigma_m, lf.z_m,
                         sp)  # fmt: skip
    lay = project.layout
    planet = getattr(config, "mode", "regional") == "planet"
    lat_all = project.hydro.layers["latitude_deg"] if planet else None
    bed = np.zeros(lf.n)
    bed[lf.on] = lf.z_m
    geom = SimpleNamespace(area_m2=cell_area_m2(lay, lat_all, planet))
    frc = SimpleNamespace(land=lf.land, z_m=bed)
    prov = {"forcing": "land columns only (C2 fix)"}
    st, led = state_from_detection(det, geom, frc, sp, (lay.height, lay.width), provenance=prov)
    return st, led, det, lf
