"""The one function of every DERIVED field of CryosphereState v1 (single source of truth).

Thicknesses on the body come from :class:`hexworld.cryo.support.IceSupport` - the read model
the physical consumers already use - so the contract adds no second formula. A derived field
is VALID when all of its inputs are VALID; otherwise it carries the worst input status.
Cells without a body support are NOT_APPLICABLE for the BODY-based fields (value 0, or NaN
for an elevation, under the mask ``na_mask``).
"""

from __future__ import annotations

import numpy as np

from . import contract as C

RHO_ICE = 917.0

#: inputs of every derived field (contract names)
INPUTS = {
    "body_area_m2": ("ice_fraction", "cell_area_m2"),
    "ice_volume_m3": ("ice_mass_kg",),
    "ice_thickness_covered_m": ("ice_fraction", "cell_area_m2", "ice_mass_kg"),
    "ice_thickness_cell_equiv_m": ("cell_area_m2", "ice_mass_kg"),
    "body_thickness_geometric_m": (
        "ice_fraction", "cell_area_m2", "ice_mass_kg", "firn_on_ice_kg", "firn_density_kg_m3"),
    "ice_equiv_thickness_on_body_m": (
        "ice_fraction", "cell_area_m2", "ice_mass_kg", "firn_on_ice_kg"),
    "ice_surface_elevation_m": (
        "ice_fraction", "cell_area_m2", "ice_mass_kg", "firn_on_ice_kg", "firn_density_kg_m3",
        "ice_bed_elevation_m"),
    "firn_mass_kg": ("firn_on_ice_kg", "firn_off_ice_kg"),
    "bare_balance_mm_yr": (
        "bare_snowfall_mm_yr", "bare_melt_potential_mm_yr", "bare_sublimation_potential_mm_yr"),
    "body_smb_mm_yr": ("body_snowfall_mm_yr", "body_melt_mm_yr", "body_sublimation_mm_yr"),
    "land_surface_with_ice_m": (
        "ice_fraction", "cell_area_m2", "ice_mass_kg", "firn_on_ice_kg", "firn_density_kg_m3",
        "bedrock_deflection_m"),
}  # fmt: skip
assert set(INPUTS) == {f.name for f in C.FIELDS if f.kind == C.DERIVED}

_RANK = {C.VALID: 0, C.NOT_APPLICABLE: 1, C.STALE: 2, C.UNKNOWN: 3, C.NOT_GENERATED: 4,
         C.FAILED: 5}  # fmt: skip


def inputs_status(state, name) -> str:
    worst = C.VALID
    for k in INPUTS[name]:
        s = state.field_status(k)
        if _RANK[s] > _RANK[worst]:
            worst = s
    if name == "land_surface_with_ice_m" and worst == C.VALID and state.bed_m is None:
        worst = C.NOT_GENERATED
    return worst


def support(state):
    """The IceSupport read model of the state's primaries (masses, cover, density)."""
    from ..cryo.support import IceSupport

    rho = state.get("firn_density_kg_m3")
    return IceSupport(
        f=np.clip(state.get("ice_fraction"), 0.0, 1.0),
        area_m2=state.get("cell_area_m2"),
        m_dense_kg=state.get("ice_mass_kg"),
        m_firn_on_kg=state.get("firn_on_ice_kg"),
        m_firn_free_kg=state.get("firn_off_ice_kg"),
        rho_firn=np.where(np.isfinite(rho) & (rho > 0), rho, RHO_ICE),
        bed_under_body_m=state.get("ice_bed_elevation_m"),
        revision=state.provenance.get("revision"),
    )


def body_mask(state) -> np.ndarray:
    """Cells with a body support (BODY-based fields are applicable there)."""
    return state.get("ice_fraction") * state.get("cell_area_m2") > 0


def compute(state, name) -> np.ndarray:
    st = inputs_status(state, name)
    if st != C.VALID:
        raise C.FieldNotAvailable(name, st, "an input is not VALID")
    g = state.get
    if name == "body_area_m2":
        return g("ice_fraction") * g("cell_area_m2")
    if name == "ice_volume_m3":
        return g("ice_mass_kg") / RHO_ICE
    if name == "ice_thickness_cell_equiv_m":
        return g("ice_mass_kg") / (RHO_ICE * g("cell_area_m2"))
    if name == "firn_mass_kg":
        return g("firn_on_ice_kg") + g("firn_off_ice_kg")
    if name == "bare_balance_mm_yr":
        return (
            g("bare_snowfall_mm_yr")
            - g("bare_melt_potential_mm_yr")
            - g("bare_sublimation_potential_mm_yr")
        )
    if name == "body_smb_mm_yr":
        return g("body_snowfall_mm_yr") - g("body_melt_mm_yr") - g("body_sublimation_mm_yr")
    sup = support(state)
    if name == "ice_thickness_covered_m":
        return sup.h_dense_on
    if name == "body_thickness_geometric_m":
        return sup.h_geom_on
    if name == "ice_equiv_thickness_on_body_m":
        return sup.h_ie_on
    if name == "ice_surface_elevation_m":
        return np.where(sup.valid_on, sup.bed_under_body_m + sup.h_geom_on, np.nan)
    if name == "land_surface_with_ice_m":
        return np.where(
            state.land, state.bed_m + sup.f * sup.h_geom_on + g("bedrock_deflection_m"), np.nan
        )
    raise KeyError(name)


def na_mask(state, name) -> np.ndarray | None:
    """NOT_APPLICABLE cells of a field (``None``: applicable everywhere)."""
    spec = C.BY_NAME[name]
    if spec.basis == C.BODY:
        return ~body_mask(state)
    if spec.basis == C.LAND or name == "land_surface_with_ice_m":
        return ~state.land
    if name == "firn_density_kg_m3":
        return ~((state.get("firn_on_ice_kg") + state.get("firn_off_ice_kg")) > 0)
    return None
