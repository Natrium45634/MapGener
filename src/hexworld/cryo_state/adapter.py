"""LEGACY adapter: the published revision of the existing core as CryosphereState v1 (CSE C1).

Reads, never recomputes: the canonical ``cryo_*`` layers of the one owner (Earth stage, else
the biome stage), the Earth-only fields when the Earth stage published them and the flux
handoff when it was materialised. A missing source is ``NOT_GENERATED``; a handoff of
another revision is ``STALE``; nothing missing becomes a zero. The defaults of the generator
are untouched: this module is only read by tools and tests in C1.
"""

from __future__ import annotations

import numpy as np

from . import contract as C
from . import derive as D

#: contract kinds whose values the adapter copies from a published layer
_COPIED = (C.PRIMARY, C.COMPATIBILITY, C.DIAGNOSTIC, C.EVOLUTION, C.DEFERRED)


def from_project(project, include_evolution: bool = True):
    """CryosphereStateV1 of the project's published cryosphere (backend LEGACY)."""
    from ..cryo import stage as CS

    layers, summary = CS.canonical(project)
    lay = project.layout
    shape = (lay.height, lay.width)
    n = lay.width * lay.height
    L = project.hydro.layers
    land = ~np.asarray(L["ocean_mask"], bool).ravel()
    sea = float(getattr(project.hydro, "sea_level_m", 0.0) or 0.0)
    bed = np.asarray(L["elevation_m"], np.float64).ravel() - sea
    if layers is None:
        st = C.CryosphereStateV1(shape, {"schema": C.SCHEMA, "backend": "NONE"}, land=land,
                                 bed_m=bed)  # fmt: skip
        for f in C.FIELDS:
            if f.kind != C.DERIVED:
                st.status[f.name] = C.NOT_GENERATED
                st.reason[f.name] = "no unified cryosphere revision in this project"
        return st
    owner = summary.get("owner", "")
    earth = getattr(project, "earth", None)
    earth_layers = earth.layers if (earth is not None and owner.startswith("earth")) else {}
    ho = summary.get("flux_handoff") or {}
    ho_status = ho.get("status")
    prov = {
        "schema": C.SCHEMA,
        "backend": "LEGACY",
        "core_schema": summary.get("schema"),
        "owner": owner,
        "revision": summary.get("revision"),
        # the legacy core is a dynamic spin-up from a seed: its state is dated by the spin-up
        # years and carries its convergence status (not a climatic steady state by proof)
        "state_regime": "DYNAMIC_SPINUP",
        "spinup_mode": summary.get("spinup_mode"),
        "years": summary.get("years"),
        "core_status": summary.get("status"),
        "statuses": summary.get("statuses"),
        "init_mode": summary.get("init_mode"),
        "init_selector": summary.get("init_selector"),
        "quality": summary.get("quality"),
        "ownership": C.OWNERSHIP,
        "handoff_status": ho_status or "COMPUTED",
    }
    st = C.CryosphereStateV1(shape, prov, land=land, bed_m=bed)
    biome_views = {}
    b = getattr(project, "biomes", None)
    if b is not None and getattr(b, "layers", None) is not None:
        biome_views = b.layers
    for f in C.FIELDS:
        if f.kind == C.DERIVED and f.source is not None and f.stage == "cryo":
            continue  # computed from primaries; the published copy is checked in validate
        if f.kind == C.DERIVED:
            continue
        if f.kind == C.EVOLUTION and not include_evolution:
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = "evolution fields not requested"
            continue
        if f.name == "paleo_glaciation_evidence":
            _paleo(st, f, layers, biome_views)
            continue
        if f.source is None:
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = "deferred contract: not generated in CSE 1.0"
            continue
        src = earth_layers if f.stage == "earth" else layers
        if f.stage == "handoff" and ho_status in ("STALE", "NOT_GENERATED"):
            st.status[f.name] = ho_status
            st.reason[f.name] = f"flux handoff {ho_status.lower()}"
            continue
        if f.source not in src:
            st.status[f.name] = C.NOT_GENERATED
            st.reason[f.name] = (
                "Earth stage not run (biome owner)" if f.stage == "earth" else "not published"
            )
            continue
        a = np.asarray(src[f.source])
        a = a.reshape((9, n)) if a.ndim == 3 else a.reshape(n)
        if f.dtype == "float64":
            a = a.astype(np.float64)
        st.values[f.name] = a
        st.status[f.name] = C.VALID
    for f in C.FIELDS:
        if st.status.get(f.name) == C.VALID or (f.kind == C.DERIVED):
            if f.name in st.values or f.kind == C.DERIVED:
                try:
                    m = D.na_mask(st, f.name)
                except C.FieldNotAvailable:
                    m = None
                if m is not None and m.any():
                    st.na_mask[f.name] = m
    return st


def _paleo(st, f, layers, biome_views):
    """Evidence of a former ice cover: the LEGACY core uses its spin-up seed as that evidence
    (biome view ``ice_initial_condition`` = ``ice_seed_m > 0``). Kept with that meaning and
    labelled; a backend without a history must publish UNKNOWN (K7)."""
    if "ice_initial_condition" in biome_views:
        a = np.asarray(biome_views["ice_initial_condition"], bool).ravel()
    elif "ice_seed_m" in layers:
        a = np.asarray(layers["ice_seed_m"], np.float64).ravel() > 0
    else:
        st.status[f.name] = C.NOT_GENERATED
        st.reason[f.name] = "no seed published"
        return
    st.values[f.name] = a
    st.status[f.name] = C.VALID
    st.reason[f.name] = "LEGACY proxy: spin-up seed > 0 stands in for past glaciation"


def published_copy(project, name):
    """The core's published layer of a DERIVED field (flat float64) or None."""
    from ..cryo import stage as CS

    spec = C.BY_NAME[name]
    if spec.source is None:
        return None
    layers, summary = CS.canonical(project)
    src = layers or {}
    if spec.stage == "earth":
        e = getattr(project, "earth", None)
        src = e.layers if e is not None else {}
    if spec.source not in src:
        return None
    return np.asarray(src[spec.source], np.float64).ravel()
