"""Export of the landscape atlas (TZ 6.1 §15): JSON (metadata, legend, regions, thematic
relations, diagnostics) and CSV (one row per hex, one row per region), UTF-8, stable order.

Coordinates are HexWorld world km (x east, y south) of a fictional world: no GeoJSON and
no invented longitude / latitude (T77).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import axes as ax


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        f = float(o)
        return None if not np.isfinite(f) else f
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    return o


def to_dict(project, atlas) -> dict:
    cat = atlas.catalog
    present = sorted({int(c) for c in atlas.supports["cls"].tolist()})
    legend = [
        {
            "class": atlas.class_id(c),
            "label_ru": atlas.class_label(c, "ru"),
            "label_en": atlas.class_label(c, "en"),
        }
        for c in present
    ]
    regions = {}
    for lv, data in atlas.regions.get("levels", {}).items():
        regions[f"L{lv}"] = [{k: v for k, v in r.items()} for r in data["records"]]
    return _clean(
        {
            "schema": "hexworld_landscape_atlas",
            "version": atlas.version,
            "view": atlas.view,
            "source_hash": atlas.source_hash,
            "profile_hash": atlas.profile_hash,
            "catalog_hash": atlas.catalog_hash,
            "catalog_schema": cat.schema_version,
            "crs": {
                "kind": "hexworld_world_km",
                "x": "east, km",
                "y": "south, km",
                "note": "fictional world; not EPSG:4326, no GeoJSON",
            },
            "grid": {
                "width": project.layout.width,
                "height": project.layout.height,
                "spacing_km": project.layout.spacing_km,
                "hex_area_km2": atlas.hex_area_km2,
                "cell_id": "row * width + col",
            },
            "units": {"area": "km2", "length": "km", "height": "m"},
            "domains": list(ax.DOMAINS),
            "legend": legend,
            "regions": regions,
            "thematic": atlas.thematic,
            "coast": {
                "edges": int(atlas.shoreline["land_hex"].size),
                "stretches": atlas.shoreline["n_stretches"],
                "length_km": float(atlas.shoreline["length_km"].sum()),
                "support": atlas.shoreline["support"],
            },
            "diagnostics": atlas.diagnostics,
        }
    )


HEX_COLUMNS = (
    "hex",
    "col",
    "row",
    "x_km",
    "y_km",
    "land_km2",
    "inland_water_km2",
    "estuary_km2",
    "sea_km2",
    "unknown_km2",
    "dominant_class",
    "dominant_share",
    "mosaic",
    "known_coverage",
    "shannon_h_known",
    "effective_types",
    "L1",
    "L2",
    "L3",
    "L4",
    "L5",
)


def hex_rows(project, atlas):
    lay = project.layout
    sup = atlas.supports
    n = sup["n_hex"]
    hxa, hya = lay.centers()
    hx, hy = hxa.ravel(), hya.ravel()
    by = {
        d: np.bincount(
            sup["hex"], weights=sup["area_km2"] * (sup["domain"] == ax.D[d]), minlength=n
        )
        for d in ("land", "inland_water", "estuary_water", "marine_water")
    }
    hs = atlas.hex
    lab = atlas.regions.get("labels", {}).get("land", {})
    recs = atlas.regions.get("levels", {})
    for h in range(n):
        if hs["total_km2"][h] <= 0:
            continue
        row = [
            h,
            h % lay.width,
            h // lay.width,
            round(float(hx[h]), 3),
            round(float(hy[h]), 3),
            round(float(by["land"][h]), 4),
            round(float(by["inland_water"][h]), 4),
            round(float(by["estuary_water"][h]), 4),
            round(float(by["marine_water"][h]), 4),
            round(float(hs["unknown_km2"][h]), 4),
            atlas.class_id(int(hs["dominant"][h])),
            round(float(hs["dominant_share"][h]), 4),
            int(bool(hs["mosaic"][h])),
            round(float(hs["known_coverage"][h]), 4),
            round(float(hs["shannon_h_known_conditional"][h]), 4),
            round(float(hs["effective_types"][h]), 4),
        ]
        for lv in (1, 2, 3, 4, 5):
            k = int(lab[lv][h]) if lv in lab else -1
            row.append(recs[lv]["records"][k]["id"] if k >= 0 else "")
        yield row


def export(project, atlas, folder) -> list[Path]:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p1 = folder / "landscape_atlas.json"
    p1.write_text(
        json.dumps(to_dict(project, atlas), ensure_ascii=False, allow_nan=False), encoding="utf-8"
    )
    p2 = folder / "landscape_hexes.csv"
    with p2.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(HEX_COLUMNS)
        for row in hex_rows(project, atlas):
            w.writerow(row)
    p3 = folder / "landscape_regions.csv"
    with p3.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "id",
                "level",
                "realm",
                "area_km2",
                "n_hex",
                "rep_hex",
                "dominant_class",
                "dominant_share",
                "dispersion",
                "parent",
                "children",
            ]
        )
        for lv, data in sorted(atlas.regions.get("levels", {}).items()):
            for r in data["records"]:
                c = r.get("dominant_class")
                w.writerow(
                    [
                        r["id"],
                        lv,
                        r["realm"],
                        round(r["area_km2"], 4),
                        r["n_hex"],
                        r["rep_hex"],
                        atlas.class_id(c) if c is not None else "",
                        round(r["dominant_share"], 4),
                        round(r["dispersion"], 5),
                        r.get("parent") or "",
                        len(r.get("children", [])),
                    ]
                )
    return [p1, p2, p3]
