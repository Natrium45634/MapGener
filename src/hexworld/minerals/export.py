"""Export of the 5.5.1 plan (§15, T73): GeoJSON footprints in the world's planar frame (never
silently lat/lon), lots and estimates as CSV with units and unique lot keys, systems and the
ledger as JSON, and a manifest (versions, seed, model references, units)."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import ALGORITHM_VERSION, SCHEMA_VERSION
from .bodies import Ellipsoid, Pipe, Plate, VeinNetwork

CRS_NOTE = ("planar world frame of HexWorld: x east, y south, kilometres (not WGS84; GeoJSON "
            "readers must treat the coordinates as a local engineering CRS)")  # fmt: skip


def _cross(o, a, b) -> float:
    return float((a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]))


def _hull(pts: np.ndarray) -> np.ndarray:
    """Convex hull of 2-D points (monotone chain), counter-clockwise, no repeated points."""
    p = np.unique(np.round(np.asarray(pts, float), 9), axis=0)
    if len(p) < 3:
        return p
    p = p[np.lexsort((p[:, 1], p[:, 0]))]

    def half(seq):
        out = []
        for q in seq:
            while len(out) >= 2 and _cross(out[-2], out[-1], q) <= 0:
                out.pop()
            out.append(q)
        return out

    lower, upper = half(p), half(p[::-1])
    return np.array(lower[:-1] + upper[:-1])


def _footprint(b) -> list:
    """Horizontal projection of the whole body (true thickness included, MIN-28), world
    km, as a closed ring with mm precision; a vein network gives one ring per vein (MIN-20/21:
    overlapping rings are not merged into an invalid MultiPolygon)."""
    if isinstance(b, VeinNetwork):
        return [_footprint(v) for v in b.veins]
    if isinstance(b, Plate):
        t = float(getattr(b, "t0", 0.0) or 0.0)
        loc = np.array([[sx * b.L / 2, w, sz * t / 2] for sx in (-1, 1) for w in (0.0, b.W)
                        for sz in (-1, 1)], dtype=float)  # fmt: skip
        fp = _hull(b.to_world(loc)[:, :2]) / 1000.0
    elif isinstance(b, Ellipsoid):
        a, bb, c = b.abc
        th = np.linspace(0, 2 * np.pi, 25)
        ph = np.linspace(-np.pi / 2, np.pi / 2, 9)
        T, P = np.meshgrid(th, ph)
        loc = np.column_stack([(a * np.cos(T) * np.cos(P)).ravel(),
                               (bb * np.sin(T) * np.cos(P)).ravel(),
                               (c * np.sin(P)).ravel()])  # fmt: skip
        fp = _hull(b.to_world(loc)[:, :2]) / 1000.0
    elif isinstance(b, Pipe):
        th = np.linspace(0, 2 * np.pi, 33)[:-1]
        r = max(b.rt, b.rb)
        fp = np.column_stack([b.origin_m[0] + r * np.cos(th), b.origin_m[1] + r * np.sin(th)])
        fp = fp / 1000.0
    else:
        return []
    if len(fp) < 3:
        return []
    ring = [[round(float(x), 6), round(float(y), 6)] for x, y in fp]
    dedup = [ring[0]] + [q for k, q in enumerate(ring[1:], 1) if q != ring[k - 1]]
    if len(dedup) < 3:
        return []
    dedup.append(dedup[0])
    return dedup


def _feature(bid, b, s, geom, extra) -> dict:
    return {"type": "Feature", "geometry": geom,
            "properties": {"body_id": bid, "system_id": b.system_id,
                           "model_id": s.get("model_id"), "morphology": b.morphology,
                           "depth_top_m": s.get("depth_top_m"),
                           "environment": s.get("environment"),
                           "water_column_m": s.get("water_column_m"),
                           "ice_cover_m": s.get("ice_cover_m"),
                           "strike_deg": b.strike_deg, "dip_deg": b.dip_deg,
                           "principal": s.get("principal", []),
                           "geometry_revision": b.geometry_revision,
                           "note": "horizontal projection of the body (true thickness "
                                   "included), not solid ore", **extra}}  # fmt: skip


def export_minerals(project, out_dir) -> list[str]:
    m = project.minerals
    if m is None:
        raise ValueError("no 5.5.1 plan in this project")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    plan = m.plan
    sys_by = {s["system_id"]: s for s in plan.systems}
    feats = []
    for bid, b in sorted(plan.bodies.items()):
        fp = _footprint(b)
        if not fp:
            continue
        s = sys_by.get(b.system_id, {})
        parts = [r for r in fp if r] if isinstance(b, VeinNetwork) else [fp]
        for k, ring in enumerate(parts):
            props = {"vein_index": k, "parts": len(parts),
                     "area_semantics": "projection of one vein; veins of a network may "
                     "overlap in plan at different depths, areas are not additive"} \
                if isinstance(b, VeinNetwork) else {}  # fmt: skip
            feats.append(_feature(bid, b, s, {"type": "Polygon", "coordinates": [ring]}, props))
    gj = {"type": "FeatureCollection", "name": "hexworld_minerals_footprints",
          "crs": {"type": "name", "properties": {"name": "HEXWORLD:PLANAR_KM"}},
          "hexworld_crs": CRS_NOTE, "features": feats}  # fmt: skip
    files = []
    p = out / "minerals_footprints.geojson"
    p.write_text(json.dumps(gj, ensure_ascii=False), encoding="utf-8")
    files.append(str(p))
    p = out / "minerals_lots.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["lot_key", "lot_id", "system_id", "model_id", "morphology", "commodity",
                    "quantity", "unit", "basis", "not_additive_group", "cutoff", "depth_top_m",
                    "x_km", "y_km", "calibration_status"])  # fmt: skip
        from .catalog import load

        cat = load()
        for lot in sorted(plan.lots, key=lambda x: x["lot_id"]):
            s = sys_by.get(lot["system_id"], {})
            for com, q in sorted(lot.get("contained", {}).items()):
                c = cat.commodities.get(com)
                unit = "t"
                w.writerow([f"{lot['lot_id']}|{com}", lot["lot_id"], lot["system_id"],
                            lot["model_id"], s.get("morphology", ""), com, f"{float(q):.6g}",
                            unit, lot.get("unit_basis", ""), c.basis if c else com, "none",
                            s.get("depth_top_m", ""),
                            round(s.get("x_m", np.nan) / 1000.0, 3) if s else "",
                            round(s.get("y_m", np.nan) / 1000.0, 3) if s else "",
                            lot.get("calibration_status", "provisional")])  # fmt: skip
    files.append(str(p))
    from .stage import to_json

    p = out / "minerals_plan.json"
    p.write_text(json.dumps(to_json(m), ensure_ascii=False), encoding="utf-8")
    files.append(str(p))
    from .secondary551 import discovery_view

    p = out / "minerals_discovery.json"  # what a surveyor sees: estimates, not the truth
    p.write_text(json.dumps(discovery_view(plan, plan.seed), ensure_ascii=False), encoding="utf-8")
    files.append(str(p))
    p = out / "minerals_manifest.json"
    p.write_text(json.dumps({
        "schema_version": SCHEMA_VERSION, "algorithm_version": ALGORITHM_VERSION,
        "seed": plan.seed, "crs": CRS_NOTE,
        "units": {"quantity": "t of the commodity (contained); fluids: phase mass t, "
                              "standard m³ in the plan JSON; heat J and W separately",
                  "depth": "m below the solid surface; water column separate"},
        "model_refs": "minerals/data/deposit_models.json (92 templates, provisional)",
        "files": [Path(f).name for f in files],
        "not_additive": "rows of one not_additive_group are views of one physical inventory",
    }, ensure_ascii=False, indent=1), encoding="utf-8")  # fmt: skip
    files.append(str(p))
    return files
