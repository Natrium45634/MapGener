"""Read-only views of one cryosphere state (CRYO-04/05/06, D4-D6).

Every field names its area basis:

* ``*_fraction_cell`` - share of the full cell (plan area); the surface categories ``body``,
  ``standalone firn``, ``perennial snow`` are a partition of the cell (sum <= 1);
* ``firn_on_glacier`` is a facies of the body (inside the body area, not added);
* ``*_on_body_m`` - local mean thickness on the body support ``A_body = f A_cell``;
* ``land_ice_thickness_m`` (legacy name, semantics v2) - dense ice volume / full cell area.

The body footprint is the P0 approximation of :meth:`Cryosphere.body_fraction` (volume-area
scaling of the ice complex of a cell, buried cell once the ice exceeds the relief) - an
explicit uncertainty, not a measured glacier outline. The climatological accumulation
potential (``accumulation_potential_fraction``) never makes actual cover.

Bodies: connected cells holding a body; a form is assigned from the size and the cover of
the connected body (sheet > 50 000 km2 [the usual ice-sheet threshold], cap where the body
buries the relief, mountain glacier complex where it fills part of the relief). No body ->
no form; a body is never classed from a missing thickness (D5).
"""

from __future__ import annotations

import numpy as np

from . import firn as F
from .smb import FACET_W, RHO_ICE

FORMS = ("none", "glacier_mountain", "glacier_ice_cap", "glacier_ice_sheet", "unknown")
STATE_CLASSES = (
    "none",
    "accumulation_fed",
    "inflow_fed_tongue",
    "relic_no_accumulation",
    "standalone_firn",
    "perennial_snow",
    "relic_firn",
)
SHEET_MIN_KM2 = 50000.0
DETECT_MIN_KM2 = 1.0  # a body smaller than this stays in the budget but is not an object
FIRN_MIN_MM = 10.0  # mm w.e. on a facet to count it as a perennial firn / snow surface


def derive(cr, st, diag=None):
    """Dict of (n,) arrays and per-body records from the kernel ``cr`` and state ``st``."""
    n = cr.n
    on = cr.on
    A = cr.A
    h = st.ice_kg / (RHO_ICE * A)
    f = cr.body_fraction(h)
    A_body = f * A
    out = {}
    cov = cr.facet_cover(f) if on.size else np.zeros((9, 0))
    firn_on = np.zeros(n)
    firn_off = np.zeros(n)
    rho_f = np.full(n, np.nan)
    sa_firn = np.zeros(n)
    sa_snow = np.zeros(n)
    sa_relic = np.zeros(n)
    below_kg = np.zeros(n)
    acc_area_body = np.zeros(n)
    potential = np.zeros(n)
    if on.size:
        fk = st.firn_kg[:, on]
        firn_on[on] = (fk * cov).sum(axis=0)
        firn_off[on] = (fk * (1.0 - cov)).sum(axis=0)
        t_f = cr.bare["t_mean"]
        A_f = FACET_W[:, None] * cr.A_land[on][None, :]
        # Herron-Langway density with the accumulation of the last step (bare surface
        # accumulation and the column's own rate without a step diagnostic)
        b = (diag or {}).get("firn_b_mwe")
        if b is None or np.shape(b) != fk.shape:
            b = F.accumulation_mwe(A_f * cr.bare["surviving"], fk, st.span_yr[:, on], A_f)
        rho = F.density_hl(st.span_yr[:, on], t_f, b)
        mass = fk.sum(axis=0)
        rho_f[on] = np.where(mass > 0, (fk * rho).sum(axis=0) / np.maximum(mass, 1e-30), np.nan)
        swe_off = np.where(A_f > 0, fk * (1.0 - cov) / np.maximum(A_f * (1.0 - cov), 1e-30), 0.0)
        # the firn keeps its footprint while its mass lasts (N07): a facet without current
        # accumulation holds RELIC firn (ablating), not nothing; firn thinner than the
        # detection limit stays in the budget with an unknown area (no phantom surface)
        held = swe_off >= FIRN_MIN_MM
        fed = cr.bare["surviving"] > 0
        share = FACET_W[:, None] * (1.0 - cov) * held
        dense = rho >= 550.0
        sa_firn[on] = (share * dense * fed).sum(axis=0)
        sa_snow[on] = (share * ~dense * fed).sum(axis=0)
        sa_relic[on] = (share * ~fed).sum(axis=0)
        below_kg[on] = (fk * (1.0 - cov) * ~held).sum(axis=0)
        acc_area_body[on] = (FACET_W[:, None] * cov * (cr.bare["surviving"] > 0)).sum(axis=0)
        potential[on] = np.clip(
            (FACET_W[:, None] * (cr.bare_balance >= 30.0)).sum(axis=0) / 0.58, 0.0, 1.0
        )
    rho_on = np.where(np.isfinite(rho_f), rho_f, 917.0)
    v_i = st.ice_kg / RHO_ICE
    v_f = firn_on / rho_on
    with np.errstate(divide="ignore", invalid="ignore"):
        H_dense = np.where(A_body > 0, v_i / np.maximum(A_body, 1e-30), 0.0)
        H_body = np.where(A_body > 0, (v_i + v_f) / np.maximum(A_body, 1e-30), 0.0)
        H_eq = np.where(
            A_body > 0, (st.ice_kg + firn_on) / RHO_ICE / np.maximum(A_body, 1e-30), 0.0
        )
    zb = cr.bed_under_body(h)
    out.update(
        {
            "ice_mass_kg": st.ice_kg.copy(),
            "firn_mass_kg": firn_on + firn_off,
            "firn_on_body_kg": firn_on,
            "standalone_firn_kg": firn_off,
            "firn_density_kg_m3": rho_f,
            "body_fraction_cell": f,
            "body_area_m2": A_body,
            "standalone_firn_fraction_cell": np.minimum(sa_firn + sa_relic, 1.0 - f),
            "relic_firn_fraction_cell": np.minimum(sa_relic, 1.0 - f),
            "firn_unknown_area_kg": below_kg,
            "perennial_snow_fraction_cell": np.minimum(
                sa_snow, np.maximum(1.0 - f - sa_firn - sa_relic, 0.0)
            ),
            "firn_on_glacier_fraction_cell": acc_area_body,
            "bare_ice_fraction_cell": np.maximum(f - acc_area_body, 0.0),
            "dense_ice_thickness_on_body_m": H_dense,
            "body_thickness_on_body_m": H_body,
            "ice_equivalent_thickness_on_body_m": H_eq,
            "land_ice_thickness_m": h,  # legacy name: dense ice volume / cell area
            "bed_under_body_m": zb,
            "ice_surface_elevation_m": np.where(A_body > 0, zb + H_body, np.nan),
            "accumulation_potential_fraction": potential,
            "cell_area_m2": A.copy(),
        }
    )
    # climatological fluxes of a bare surface (facet weighted, per m2 of the land of the
    # cell): diagnostics of the forcing, never cover
    for key, val in (("bare_snowfall_mm_yr", "snowfall"), ("bare_rain_mm_yr", "rain")):
        a = np.zeros(n)
        if on.size:
            a[on] = (FACET_W[:, None] * cr.bare[val]).sum(axis=0)
        out[key] = a
    melt = np.zeros(n)
    sub = np.zeros(n)
    if on.size:
        b = cr.bare
        sp = cr.p.smb
        melt[on] = (FACET_W[:, None] * (b["snow_melt"] + sp.k_ice_mm * b["e_left"])).sum(axis=0)
        sub[on] = (FACET_W[:, None] * (b["snow_sublimation"] + b["sub_left"])).sum(axis=0)
    out["bare_melt_potential_mm_yr"] = melt
    out["bare_sublimation_potential_mm_yr"] = sub
    out["bare_balance_mm_yr"] = np.where(cr.land, out["bare_snowfall_mm_yr"] - melt - sub, 0.0)
    if diag:
        for k in ("smb_kg_yr", "flux_div_kg_yr", "calving_sea_kg_yr", "calving_lake_kg_yr"):
            if k in diag:
                out[k] = diag[k]
        if "smb_body_kg_yr" in diag:
            # surface balance of the body (kg / m2 of the body = mm w.e.); NaN without a body
            out["body_smb_mm_yr"] = np.where(
                A_body > 0, diag["smb_body_kg_yr"] / np.maximum(A_body, 1e-30), np.nan
            )
        for key in ("snowfall", "melt", "sublimation"):
            if f"body_{key}_kg_yr" in diag:
                out[f"body_{key}_mm_yr"] = np.where(
                    A_body > 0, diag[f"body_{key}_kg_yr"] / np.maximum(A_body, 1e-30), np.nan
                )
    # state class per cell
    sc = np.zeros(n, dtype=np.uint8)
    has = f > 0
    smb = out.get("smb_kg_yr", np.zeros(n))
    div = out.get("flux_div_kg_yr", np.zeros(n))
    sc[has & (acc_area_body > 0)] = 1
    sc[has & (acc_area_body <= 0) & (div > 0)] = 2
    sc[has & (acc_area_body <= 0) & (div <= 0)] = 3
    del smb
    sc[~has & (out["standalone_firn_fraction_cell"] > out["relic_firn_fraction_cell"])] = 4
    sc[~has & (sc == 0) & (out["perennial_snow_fraction_cell"] > 0)] = 5
    sc[~has & (sc == 0) & (out["relic_firn_fraction_cell"] > 0)] = 6
    out["state_class"] = sc
    ice_id, form, bodies = bodies_of(cr, f, A, st.ice_kg + firn_on, zb=zb, h_on=H_body)
    out["ice_id"] = ice_id
    out["ice_form"] = form
    out["bodies"] = bodies
    return out


#: morphology metadata (N09, fixed before any run; the form code is not changed by it)
PLATEAU_MIN_BED_M = 1000.0
PLATEAU_MAX_REL_RELIEF = 0.3


def morphology(relief_m, bed_mean_m, h_max_m):
    """Metadata class of a non-sheet body: ``ice_cap_dome`` when its thickness buries the bed
    relief under it, ``plateau_icefield`` when it lies on a high, gentle bed it does not
    bury, else ``topography_constrained``."""
    burial = h_max_m / max(relief_m, 1.0)
    if burial >= 1.0:
        return "ice_cap_dome", burial
    rel = relief_m / max(bed_mean_m, 1.0)
    if bed_mean_m >= PLATEAU_MIN_BED_M and rel <= PLATEAU_MAX_REL_RELIEF:
        return "plateau_icefield", burial
    return "topography_constrained", burial


def bodies_of(cr, f, A, mass_kg, zb=None, h_on=None):
    """Connected bodies on the cryosphere graph; form from size and relief burial. With the
    bed under the body and the thickness on it, every body also carries its bed relief, mean
    bed height, maximum thickness, burial ratio and a morphology class (metadata)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = f.size
    has = f > 0
    g = cr.g
    keep = has[g.i] & has[g.j]
    gr = coo_matrix((np.ones(int(keep.sum())), (g.i[keep], g.j[keep])), shape=(n, n))
    _nc, lab = connected_components(gr, directed=False)
    ice_id = np.full(n, -1, dtype=np.int32)
    form = np.zeros(n, dtype=np.uint8)
    bodies = []
    if not has.any():
        return ice_id, form, bodies
    ids, inv = np.unique(lab[has], return_inverse=True)
    area = np.bincount(inv, weights=(f * A)[has]) / 1e6
    mass = np.bincount(inv, weights=np.asarray(mass_kg, dtype=np.float64)[has])
    cells = np.bincount(inv)
    full = np.bincount(inv, weights=(f[has] >= 0.9).astype(float))
    order = np.argsort(-area, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    meta = None
    if zb is not None and h_on is not None:
        w = (f * A)[has]
        zbh = np.asarray(zb, np.float64)[has]
        hh = np.asarray(h_on, np.float64)[has]
        zmin = np.full(ids.size, np.inf)
        zmax = np.full(ids.size, -np.inf)
        hmax = np.zeros(ids.size)
        np.minimum.at(zmin, inv, zbh)
        np.maximum.at(zmax, inv, zbh)
        np.maximum.at(hmax, inv, hh)
        zmean = np.bincount(inv, weights=w * zbh) / np.maximum(np.bincount(inv, weights=w), 1e-30)
        meta = (zmax - zmin, zmean, hmax)
    for k in range(ids.size):
        if area[k] >= SHEET_MIN_KM2:
            fm = 3
        elif full[k] >= 0.5 * cells[k]:
            fm = 2
        else:
            fm = 1
        bodies.append(
            {
                "id": int(rank[k]),
                "form": FORMS[fm],
                "area_km2": float(area[k]),
                "cells": int(cells[k]),
                "mass_kg": float(mass[k]),
                "detectable": bool(area[k] >= DETECT_MIN_KM2),
            }
        )
        if meta is not None:
            rel, zm, hm = float(meta[0][k]), float(meta[1][k]), float(meta[2][k])
            mo, bur = morphology(rel, zm, hm)
            bodies[-1].update(
                bed_relief_m=rel,
                bed_mean_m=zm,
                h_max_on_body_m=hm,
                burial_ratio=bur,
                morphology="ice_sheet" if fm == 3 else mo,
            )
    ice_id[has] = rank[inv].astype(np.int32)
    fm_cell = np.array([FORMS.index(b["form"]) for b in bodies], dtype=np.uint8)
    form[has] = fm_cell[inv]
    bodies.sort(key=lambda b: b["id"])
    return ice_id, form, bodies
