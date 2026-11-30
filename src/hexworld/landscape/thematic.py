"""Thematic regions of the owners and their intersections with the natural regions (§9).

Thematic systems keep their owners' ids (river systems of 6.1.2, mountain systems and
geological provinces of 3.x / 6.1.1, Köppen zones of the climatology, marine ecoregions of
5.0, ocean basins of 5.3). They are *not* forced to match the physiographic hierarchy: a
river basin may cross several natural regions and vice versa. Each relation stores the
intersection area and both shares with their denominators (T61, N14); the matrix is
sparse (one pass over the hex areas of the realm).
"""

from __future__ import annotations

import numpy as np

from . import axes as ax


def _theme_layers(project, hydrography):
    lay = project.layout
    n = lay.width * lay.height
    H, B = project.hist.layers, project.biomes.layers
    out = {}
    if hydrography is not None:
        sysc = hydrography.system_of_cell.astype(np.int64)
        out["river_system"] = (sysc, "6.1.2 hydrography (owner basins)", "land")
    if "mountain_system_id" in H:
        out["mountain_system"] = (
            np.asarray(H["mountain_system_id"]).ravel().astype(np.int64),
            "3.x mountain systems",
            "land",
        )
    if "geo_province_id" in H:
        out["geological_province"] = (
            np.asarray(H["geo_province_id"]).ravel().astype(np.int64),
            "6.1.1 geological provinces",
            "land",
        )
    if "climate_zone_koppen" in B:
        k = np.asarray(B["climate_zone_koppen"]).ravel().astype(np.int64)
        out["koppen_zone"] = (np.where(k > 0, k, -1), "5.0 climatology (Köppen)", "land")
    if "marine_ecoregion_id" in B:
        out["marine_ecoregion"] = (
            np.asarray(B["marine_ecoregion_id"]).ravel().astype(np.int64),
            "5.0 marine ecoregions",
            "marine",
        )
    Ea = getattr(project, "earth", None)
    if Ea is not None and "ocean_basin_id" in Ea.layers:
        out["ocean_basin"] = (
            np.asarray(Ea.layers["ocean_basin_id"]).ravel().astype(np.int64),
            "5.3 ocean basins",
            "marine",
        )
    del n
    return out


def thematic_links(project, atlas, hydrography=None, level: int = 3) -> dict:
    sup = atlas.supports
    n = sup["n_hex"]
    dom = sup["domain"]
    areas = {
        "land": np.bincount(
            sup["hex"][dom == ax.D["land"]],
            weights=sup["area_km2"][dom == ax.D["land"]],
            minlength=n,
        ),
        "marine": np.bincount(
            sup["hex"][(dom == ax.D["marine_water"]) | (dom == ax.D["estuary_water"])],
            weights=sup["area_km2"][(dom == ax.D["marine_water"]) | (dom == ax.D["estuary_water"])],
            minlength=n,
        ),
    }
    themes = _theme_layers(project, hydrography)
    out = {"level": level, "systems": {}, "unavailable": []}
    for name in ("mineral_province", "bioregion_5_5"):
        out["unavailable"].append({"system": name, "reason": "no per-hex membership in the owner"})
    for name, (ids, owner, realm) in themes.items():
        a = areas[realm]
        lab = atlas.regions["labels"][realm][level] if atlas.regions else np.full(n, -1)
        ok = (ids >= 0) & (lab >= 0) & (a > 0)
        if not ok.any():
            out["systems"][name] = {"owner": owner, "realm": realm, "relations": [], "themes": 0}
            continue
        key = ids[ok] * (10**7) + lab[ok]
        uniq, inv = np.unique(key, return_inverse=True)
        inter = np.bincount(inv, weights=a[ok])
        t_ids, r_idx = uniq // (10**7), uniq % (10**7)
        theme_area = np.bincount(np.searchsorted(np.unique(ids[ok]), ids[ok]), weights=a[ok])
        t_unique = np.unique(ids[ok])
        recs = atlas.regions["levels"][level]["records"]
        rel = []
        for t, r, ia in zip(t_ids.tolist(), r_idx.tolist(), inter.tolist(), strict=True):
            ta = float(theme_area[np.searchsorted(t_unique, t)])
            ra = float(recs[int(r)]["area_km2"])
            rel.append(
                {
                    "thematic_id": f"{name}:{t}",
                    "target_region_id": recs[int(r)]["id"],
                    "intersection_km2": ia,
                    "share_target": ia / max(ra, 1e-12),
                    "share_theme": ia / max(ta, 1e-12),
                    "support": "hex areas of the realm",
                    "coverage": 1.0,
                }
            )
        out["systems"][name] = {
            "owner": owner,
            "realm": realm,
            "relations": rel,
            "themes": int(t_unique.size),
        }
    return out
