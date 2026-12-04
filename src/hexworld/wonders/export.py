"""Exports of the wonder catalogue (TZ 6.1.3 §7, W48): GeoJSON in the flat world-km frame
(declared, never a fake EPSG:4326), the full JSON catalogue with type statuses, rarity and
provenance, a CSV table and the name registry."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from .. import hexgrid
from .catalog import CATALOG_VERSION, TYPE_RU, build, title


def _hex_ring(cx, cy, r):
    a = np.radians(np.arange(6) * 60.0 + 30.0)
    xs, ys = cx + r * np.cos(a), cy + r * np.sin(a)
    return [[float(x), float(y)] for x, y in zip(np.r_[xs, xs[:1]], np.r_[ys, ys[:1]], strict=True)]


def _geometry(project, f):
    lay = project.layout
    cx, cy = (np.asarray(a, float).ravel() for a in lay.centers())
    hx = np.asarray(f["hexes"])
    if f["support"] == "point" or hx.size == 1:
        return {"type": "Point", "coordinates": [f["x_km"], f["y_km"]]}
    if f["support"] == "line":
        order = hx[np.argsort(cx[hx] * 1e6 + cy[hx])]
        return {"type": "MultiPoint", "coordinates": [[float(cx[h]), float(cy[h])] for h in order]}
    r = lay.spacing_km / np.sqrt(3.0)
    return {
        "type": "MultiPolygon",
        "coordinates": [[_hex_ring(cx[h], cy[h], r)] for h in hx.tolist()],
    }


def _props(f):
    return {
        "id": f["id"],
        "type": f["type"],
        "type_ru": TYPE_RU.get(f["type"], f["type"]),
        "title": title(f),
        "name": f.get("name"),
        "name_source": f.get("name_source"),
        "aliases": f.get("aliases", []),
        "status": f["status"],
        "support": f["support"],
        "category": f["category"],
        "categories": f["categories"],
        "display": f["display"],
        "metrics": f["metrics"],
        "units": f["units"],
        "ranks": f["ranks"],
        "tags": f["tags"],
        "parent": f.get("parent"),
        "sources": f["sources"],
        "evidence": f["evidence"],
        "missing": f["missing"],
        "quality": f["quality"],
        "hex_count": int(np.asarray(f["hexes"]).size),
        "bbox_km": list(f["bbox_km"]),
    }


def export(project, folder) -> list:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    cat = build(project)
    meta = {
        "catalog_version": CATALOG_VERSION,
        "seed": project.config.seed,
        "scope": cat["scope"],
        "crs": cat["crs"],
        "hex_spacing_km": cat["hex_spacing_km"],
        "hex_area_km2": cat["hex_area_km2"],
        "grid": {
            "width": project.layout.width,
            "height": project.layout.height,
            "layout": getattr(hexgrid, "LAYOUT_NAME", "offset hex"),
        },
    }
    paths = []
    gj = {
        "type": "FeatureCollection",
        "name": "hexworld_wonders",
        "crs_note": "flat world coordinates in km (x east, y south); not EPSG:4326",
        "metadata": meta,
        "features": [
            {
                "type": "Feature",
                "id": f["id"],
                "geometry": _geometry(project, f),
                "properties": _props(f),
            }
            for f in cat["features"]
        ],
    }
    p = folder / "wonders.geojson"
    p.write_text(json.dumps(gj, ensure_ascii=False), encoding="utf-8")
    paths.append(p)
    doc = dict(meta)
    doc.update(
        {
            "types": cat["types"],
            "rarity": cat["rarity"],
            "names": cat["names"],
            "missing_inputs": cat["missing_inputs"],
            "features": [_props(f) for f in cat["features"]],
        }
    )
    p = folder / "wonders.json"
    p.write_text(json.dumps(doc, ensure_ascii=False, indent=1, default=str), encoding="utf-8")
    paths.append(p)
    p = folder / "wonders.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(
            [
                "id",
                "type",
                "title",
                "status",
                "category",
                "display",
                "x_km",
                "y_km",
                "metric",
                "value",
                "unit",
                "rank",
                "of",
                "scope",
                "percentile",
                "sources",
            ]
        )
        for f in cat["features"]:
            for k, v in f["metrics"].items():
                r = f["ranks"].get(k, {})
                w.writerow(
                    [
                        f["id"],
                        f["type"],
                        title(f),
                        f["status"],
                        f["category"],
                        int(f["display"]),
                        round(f["x_km"], 3),
                        round(f["y_km"], 3),
                        k,
                        "" if v is None else v,
                        f["units"].get(k, ""),
                        r.get("rank", ""),
                        r.get("of", ""),
                        r.get("scope", ""),
                        "" if r.get("percentile") is None else round(r["percentile"], 4),
                        ";".join(f["sources"]),
                    ]
                )
    paths.append(p)
    from ..toponymy import registry

    reg = registry.get(project)
    p = folder / "toponymy_registry.json"
    p.write_text(json.dumps(reg, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    paths.append(p)
    return paths
