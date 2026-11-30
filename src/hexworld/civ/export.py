"""Export of the analysis for a future civilization module (TZ 6.0 §14, 6.0.1 §27, C38, T79,
R43): JSON manifest + per-hex CSV + river systems CSV + GeoJSON of river links, interfaces
and strategic features in the *planar world coordinates* of HexWorld (km, y down) with an
explicit local CRS — never presented as longitude / latitude. NaN is written as null /
empty; units, scenario, season, vessel and the graph revision are in the manifest.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_clean(x) for x in v]
    if isinstance(v, np.ndarray):
        return _clean(v.tolist())
    if isinstance(v, (np.floating, float)):
        f = float(v)
        return None if not math.isfinite(f) else f
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


CRS = {
    "type": "name",
    "properties": {"name": "HexWorld planar world km (x east, y south); not WGS84, not lon/lat"},
}


def export(
    project, ana, folder, era_id: str = "bronze_age", month: int | None = None, vessel=None
) -> list:
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    month = ana.base["month"] if month is None else int(month)
    e = ana.era(era_id, month=month, river_vessel=vessel)
    r = ana.rivers(era_id, vessel=vessel, month=month)
    st = ana.strategy(era_id, month=month)
    ctx = ana.ctx
    files = []
    man = dict(ana.manifest)
    man.update(
        {
            "scenario": {
                "era": era_id,
                "month": month + 1,
                "vessel": r["vessel"],
                "objective": "time",
                "graph": "strict" if r["strict"] else "optimistic",
            },
            "graph_revision": "natural (no virtual edges)",
            "contracts": ctx.contracts,
            "timings_s": ana.timings,
            "origin": {
                "mode": ana.base["origin"]["mode"],
                "lineage_status": ana.base["origin"]["lineage_status"],
                "note": ana.base["origin"]["note"],
                "history": ana.base["origin"]["history"],
                "candidates": [
                    {k: v for k, v in c.items() if k != "hexes"} | {"n_hex": int(c["hexes"].size)}
                    for c in ana.base["origin"]["candidates"][:50]
                ],
            },
            "strategic_features": st["criticality"]["features"],
            "opportunity_regions": st["regions"],
            "river_systems": r["systems"],
            "interfaces": r["interfaces"],
            "portages": r["portages"][:200],
        }
    )
    p = folder / "civ_analysis.json"
    p.write_text(json.dumps(_clean(man), ensure_ascii=False, indent=1), encoding="utf-8")
    files.append(p)
    hab = ana.base["habitat"]
    fac = e["factors"]
    dev = e["development"]
    lay = project.layout
    p = folder / "civ_hexes.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        cols = [
            "hex",
            "col",
            "row",
            "x_km",
            "y_km",
            "residence_class",
            "permanent_share",
            "water_rel_lower",
            "water_rel_upper",
            "water_access_h",
            "origin_screen",
            "dev_base",
            "dev_lower",
            "dev_upper",
            "hazard_max",
            "crop_index",
            "pasture_au_best_km2",
            "raw_material",
            "energy",
            "access",
        ]
        w.writerow(cols)
        land = np.nonzero(hab["dry_share"] > 0)[0]
        for h in land.tolist():
            row = [
                h,
                h % lay.width,
                h // lay.width,
                ctx.x_km[h],
                ctx.y_km[h],
                int(hab["residence_class"][h]),
                hab["permanent_share"][h],
                ana.base["water"]["reliability_lower"][h],
                ana.base["water"]["reliability_upper"][h],
                ana.base["water_access_h"][h],
                ana.base["origin"]["score"][h],
                dev["base"][h],
                dev["lower"][h],
                dev["upper"][h],
                hab["hazards"]["joint_lower"][h],
                ana.base["crops"]["best_rainfed_index"][h],
                ana.base["pasture"]["au_best_per_km2"][h],
                fac["raw_material"][h],
                fac["energy"][h],
                fac["access"][h],
            ]
            w.writerow(
                [
                    ""
                    if (isinstance(x, float) and not math.isfinite(x))
                    else (round(float(x), 6) if isinstance(x, (float, np.floating)) else x)
                    for x in row
                ]
            )
    files.append(p)
    p = folder / "civ_river_systems.csv"
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        keys = [
            "system_id",
            "terminal",
            "partial",
            "outlet_q_m3s",
            "network_km",
            "navigable_km",
            "sea_access",
            "open_fraction",
            "valley_km2",
            "crop_suitable_km2",
            "hydro_firm_w",
            "transverse_barrier",
        ]
        idx = [
            "water_support",
            "food_valley",
            "navigation_local",
            "navigation_maritime_access",
            "resource_energy_access",
            "river_interface",
            "resilience",
        ]
        w.writerow(keys + idx + ["composite_base", "composite_lower", "composite_upper", "roles"])
        for s in r["systems"]:
            vals = [s[k] for k in keys] + [s["indices"][k] for k in idx]
            vals += [
                s["composite"]["base"],
                s["composite"]["lower"],
                s["composite"]["upper"],
                ";".join(s["roles"]),
            ]
            w.writerow(["" if v is None else v for v in vals])
    files.append(p)
    # GeoJSON: river links with status, interfaces, strategic features (planar CRS)
    links = ana.topo.links
    scr = r["screen"]
    feats = []
    for i in range(links.src.size):
        a, b = int(links.src[i]), int(links.dst[i])
        feats.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "LineString",
                    "coordinates": [
                        [float(ctx.x_km[a]), float(ctx.y_km[a])],
                        [float(ctx.x_km[b]), float(ctx.y_km[b])],
                    ],
                },
                "properties": {
                    "link": i,
                    "reach_id": int(links.reach[i]),
                    "status_down": int(scr["status_down"][i, month]),
                    "status_up": int(scr["status_up"][i, month]),
                    "q_m3s": float(links.q_monthly[i, month]),
                    "open_fraction_lower": float(scr["open_lower"][i]),
                    "vessel": r["vessel"],
                },
            }
        )
    for c in r["interfaces"]:
        feats.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "Point",
                    "coordinates": [float(ctx.x_km[c["hex"]]), float(ctx.y_km[c["hex"]])],
                },
                "properties": _clean({k: v for k, v in c.items()}),
            }
        )
    for f in st["criticality"]["features"]:
        hx = np.asarray(f["hexes"], dtype=np.int64)
        feats.append(
            {
                "type": "Feature",
                "geometry": {
                    "type": "MultiPoint",
                    "coordinates": [[float(ctx.x_km[h]), float(ctx.y_km[h])] for h in hx.tolist()],
                },
                "properties": _clean({k: v for k, v in f.items() if k != "hexes"}),
            }
        )
    p = folder / "civ_geometry.geojson"
    p.write_text(
        json.dumps(
            {"type": "FeatureCollection", "crs": CRS, "features": feats}, ensure_ascii=False
        ),
        encoding="utf-8",
    )
    files.append(p)
    return files
