"""Read-only atlas snapshot for 6.0 and later analytics (TZ 6.1 §12, contracts C24-C28).

6.1 does not create settlements, population, harvests or any score. The snapshot hands
over *physical* quantities with their support and quality: land area, gentle (flat) area
from the joint terrain units, soil depth and drainage, cover shares, ice and water areas,
region membership L1-L5, typed contacts with lengths, coast lengths. Arrays are returned
non-writeable; an era profile of 6.0 is accepted and ignored (no feedback to 6.1, T71).
"""

from __future__ import annotations

import numpy as np

from . import axes as ax


def _ro(a):
    a = np.array(a, copy=True)
    a.setflags(write=False)
    return a


def snapshot_for_60(project, atlas, era_profile=None) -> dict:
    del era_profile  # 6.0 eras never change the natural atlas
    sup = atlas.supports
    n = sup["n_hex"]
    cat = atlas.catalog
    dom = sup["domain"]
    a = sup["area_km2"]
    h = sup["hex"]
    land = dom == ax.D["land"]
    T = project.topo.units
    gentle = np.zeros(sup["hex"].size, dtype=bool)
    tu = sup["tu"]
    has = tu >= 0
    slope = np.full(sup["hex"].size, np.nan)
    slope[has] = T["slope_deg"][tu[has]]
    gentle = np.isfinite(slope) & (slope < atlas.profile["morphometry"]["gentle_slope_deg"])
    flat_area = np.bincount(h, weights=a * (land & gentle), minlength=n)
    land_area = np.bincount(h, weights=a * land, minlength=n)
    water = np.bincount(h, weights=a * (dom == ax.D["inland_water"]), minlength=n)
    sea = np.bincount(
        h, weights=a * ((dom == ax.D["marine_water"]) | (dom == ax.D["estuary_water"])), minlength=n
    )
    ice = (sup["codes"]["ice"] >= 2) & (sup["codes"]["ice"] != cat.code("ice", "none"))
    ice_area = np.bincount(h, weights=a * (land & ice), minlength=n)
    cover = {}
    for tok in (
        "forest",
        "woodland",
        "grassland",
        "savanna",
        "shrubland",
        "tundra",
        "sparse",
        "bare",
        "wet_vegetation",
    ):
        m = land & (sup["codes"]["cover"] == cat.code("cover", tok))
        cover[tok] = _ro(np.bincount(h, weights=a * m, minlength=n))
    E = project.env.layers
    regions = {}
    for lv in atlas.regions.get("levels", {}):
        lab = atlas.regions["labels"]["land"][lv]
        recs = atlas.regions["levels"][lv]["records"]
        ids = np.array([recs[i]["id"] if i >= 0 else "" for i in lab.tolist()], dtype=object)
        regions[f"L{lv}"] = ids
    return {
        "schema": "landscape_atlas_snapshot_6_1",
        "atlas_version": atlas.version,
        "source_hash": atlas.source_hash,
        "profile_hash": atlas.profile_hash,
        "catalog_hash": atlas.catalog_hash,
        "units": {"area": "km2", "length": "km", "soil_depth": "m"},
        "land_km2": _ro(land_area),
        "flat_land_km2": _ro(flat_area),
        "flat_basis": "joint terrain units with slope < gentle_slope_deg (no location in hex)",
        "inland_water_km2": _ro(water),
        "sea_km2": _ro(sea),
        "grounded_ice_km2": _ro(ice_area),
        "cover_km2": cover,
        "soil_depth_m": _ro(np.asarray(E["soil_depth_m"]).ravel()),
        "drainage_class": _ro(np.asarray(E["drainage_class"]).ravel()),
        "region_ids": regions,
        "contacts": {
            "basis": atlas.regions.get("contact_basis"),
            "edges_by_realm": atlas.regions.get("contacts"),
        },
        "coast_km": float(atlas.shoreline["length_km"].sum()),
        "quality": {
            "known_coverage": _ro(atlas.hex["known_coverage"]),
            "mosaic": _ro(atlas.hex["mosaic"]),
        },
        "not_provided": [
            "settlement or suitability scores",
            "population",
            "harvest",
            "travel costs",
            "resource tonnage per region",
        ],
    }
