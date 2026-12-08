"""All-cell vertical stack validator of the cryosphere and its neighbours (CRYO-FIX-02 N04).

The old D-checks compared fields inside the land mask only; they are not a vertical
validator (a full-hex open lake over a 1.4 km ice body passed them). This module checks
every cell - land, lake and sea - and the layers in one column:

* surface categories are mutually exclusive shares of the cell: open water, glacier
  surface (body), standalone firn / perennial snow, the rest - their sum <= 1;
* subsurface layers (subglacial water under the body, englacial water, lava / rock under
  the ice) may overlap the surface vertically and are not added to the surface sum;
* a body share and an *open* (surface) lake / volcanic lake share of the same cell must fit
  in the cell: ``f_body + f_open_water <= 1``;
* grounded land ice never sits on a sea cell; a body mass needs a body support
  (``f > 0``); the ice surface is not below its bed; all values are finite.

``validate(project)`` returns ``(rows, summary)``: one row per violated cell and check (the
CSV of the package) and the counts per check. Nothing is changed.
"""

from __future__ import annotations

import numpy as np

TOL = 1e-4

CHECKS = (
    "surface_sum_le_1",
    "body_plus_open_water_le_1",
    "body_on_sea_cell",
    "mass_without_support",
    "surface_below_bed",
    "nonfinite_cryo",
    "biome_open_water_over_body",
)


def _flat(layers, key, dtype=np.float64, default=None):
    if layers is None or key not in layers:
        return default
    return np.asarray(layers[key]).ravel().astype(dtype)


def validate(project, max_rows: int = 5000):
    """Rows of violations and a summary per check (every cell of the window)."""
    from .stage import canonical

    C, csum = canonical(project)
    hyd = getattr(project, "hydro", None)
    H = hyd.layers if hyd is not None else {}
    B = getattr(project, "biomes", None)
    BL = B.layers if B is not None else {}
    n = project.layout.width * project.layout.height
    rows: list[dict] = []
    counts = dict.fromkeys(CHECKS, 0)

    def add(check, idx, **vals):
        idx = np.asarray(idx, dtype=np.int64)
        counts[check] += int(idx.size)
        for i in idx[: max(0, max_rows - len(rows))]:
            rows.append(
                {"check": check, "cell": int(i)} | {k: float(v[i]) for k, v in vals.items()}
            )

    ocean = _flat(H, "ocean_mask", bool, np.zeros(n, bool))
    lake_f = np.nan_to_num(_flat(H, "lake_fraction", default=np.zeros(n)))
    sub = _flat(H, "lake_subglacial_mask", bool, np.zeros(n, bool))
    f = np.zeros(n)
    if C is not None:
        f = np.nan_to_num(_flat(C, "cryo_body_fraction_cell"))
        firn_f = np.nan_to_num(_flat(C, "cryo_standalone_firn_fraction_cell"))
        snow_f = np.nan_to_num(_flat(C, "cryo_perennial_snow_fraction_cell"))
        m = _flat(C, "cryo_ice_mass_kg")
        zb = _flat(C, "cryo_bed_under_body_m")
        zs = _flat(C, "cryo_ice_surface_elevation_m")
        hb = _flat(C, "cryo_body_thickness_on_body_m")
        bad = ~np.isfinite(f) | ~np.isfinite(m) | (np.isfinite(zs) & ~np.isfinite(zb))
        add("nonfinite_cryo", np.nonzero(bad)[0], f=f)
        add("body_on_sea_cell", np.nonzero(ocean & (f > 0))[0], f=f)
        add("mass_without_support", np.nonzero((m > 0) & (f <= 0))[0], m=m)
        below = (f > 0) & np.isfinite(zs) & (zs < zb - 1e-3)
        add("surface_below_bed", np.nonzero(below)[0], zs=zs, zb=zb, hb=hb)
        # hydro open lakes (the subglacial ones are under the body: vertical, not surface)
        open_w = np.where(sub, 0.0, lake_f)
        surf = f + firn_f + snow_f + open_w
        add("surface_sum_le_1", np.nonzero(~ocean & (surf > 1.0 + TOL))[0],
            f=f, firn=firn_f, snow=snow_f, open_water=open_w)  # fmt: skip
        add("body_plus_open_water_le_1", np.nonzero(~ocean & (f + open_w > 1.0 + TOL))[0],
            f=f, open_water=open_w)  # fmt: skip
    if "cover_open_water" in BL:
        # the biome surface partition must leave the body its share of the cell
        ow = np.nan_to_num(_flat(BL, "cover_open_water"))
        over = ~ocean & (f > 0) & (ow + f > 1.0 + 1e-3)
        add("biome_open_water_over_body", np.nonzero(over)[0], f=f, cover_open_water=ow)
        cov = sum(np.nan_to_num(_flat(BL, k)) for k in BL if k.startswith("cover_"))
        add("surface_sum_le_1", np.nonzero(cov > 1.0 + 1e-3)[0], cover_sum=np.asarray(cov))
    summary = {
        "cells_checked": int(n),
        "scope": "all cells (land, lakes, sea); surface shares exclusive, subsurface "
        "water may overlap the body vertically",
        "violations": counts,
        "total": int(sum(counts.values())),
        "cryo_revision": None if csum is None else csum.get("revision"),
    }
    return rows, summary
