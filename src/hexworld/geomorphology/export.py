"""Export and compact reports of the geomorphology (GM-11).

Files (native model coordinates in km - **not** WGS84 GeoJSON, RFC 7946 does not apply to
the fictional plane; the manifest says so):

* ``geomorph_manifest.json`` - schema, inputs, parameters, revisions, quality, timings,
  sha256 of every written file;
* ``geomorph_fields.npz`` - ``region_id_g1/g2/g3`` int32 (0 outside the land domain),
  ``local_form`` / ``family`` / ``quality`` uint8, selected metrics float32;
* ``geomorph_regions.jsonl`` - the registry, one region per line (path, passport core,
  cross-references, quality);
* ``geomorph_region_adjacency.csv`` - level, id_a, id_b, shared boundary km (each shared
  side counted once);
* ``geomorph_boundaries.json`` - exact borders per level as polylines (hex sides);
* ``geomorph_features.json`` - peaks / saddles / depressions (P1) when computed;
* ``geomorph_summary.md`` / ``.json`` - compact report for people and language models:
  G1 / G2 with totals, top-K with the exact count of what is left out;
* ``geomorph_validation.json`` - hard invariants and diagnostics.
"""

from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np

from . import LEVELS, ensure_analysis
from .classify import FAMILIES, FAMILY_RU
from .forms import FORMS

SCHEMA = "terraspan.geomorphology/1.0"
TOP_K = 25


def _clean(v):
    if isinstance(v, dict):
        return {str(k): _clean(x) for k, x in v.items()}
    if isinstance(v, list | tuple):
        return [_clean(x) for x in v]
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        f = float(v)
        return None if not np.isfinite(f) else round(f, 4)
    if isinstance(v, float):
        return None if not np.isfinite(v) else round(v, 4)
    if isinstance(v, np.bool_):
        return bool(v)
    return v


def region_json(res, rec: dict) -> dict:
    out = {k: v for k, v in rec.items() if k not in ("neighbours",)}
    out["region_id"] = rec["code"]
    out["parent_code"] = res.records[rec["parent"]]["code"] if rec["parent"] else None
    out["children_codes"] = [res.records[c]["code"] for c in rec["children"]]
    out["neighbour_count"] = len(rec["neighbours"])
    out["analysis_version"] = res.manifest.get("analysis_version")
    out["source_snapshot"] = res.manifest.get("input_hash")
    return _clean(out)


def export_geomorphology(project, folder, res=None, features=None) -> dict:
    """Write every file; returns ``{name: path}``."""
    res = res or ensure_analysis(project)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    files = {}
    # fields
    m = res.metrics
    arrays = {f"region_id_g{lv}": res.region_id[lv].astype(np.int32) for lv in LEVELS}
    arrays.update(
        local_form=res.local_form.astype(np.uint8),
        family=res.family.astype(np.uint8),
        quality=res.quality.astype(np.uint8),
    )
    for k in (
        "relief_meso",
        "relief_macro",
        "grad_deg",
        "edge_grade",
        "rugged_m",
        "tpi_meso",
        "tpi_macro",
        "ridge_axis_deg",
        "shore_distance_km",
    ):
        arrays[k] = np.asarray(m[k], np.float32)
    p = out / "geomorph_fields.npz"
    np.savez_compressed(p, **arrays)
    files["fields"] = p
    # registry
    p = out / "geomorph_regions.jsonl"
    with open(p, "w", encoding="utf-8") as fh:
        for rec in res.records[1:]:
            fh.write(json.dumps(region_json(res, rec), ensure_ascii=False) + "\n")
    files["regions"] = p
    # adjacency
    p = out / "geomorph_region_adjacency.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["level", "id_a", "id_b", "code_a", "code_b", "shared_boundary_km"])
        for rec in res.records[1:]:
            for j, km in rec["neighbours"]:
                if j > rec["id"]:
                    w.writerow(
                        [
                            rec["level"],
                            rec["id"],
                            j,
                            rec["code"],
                            res.records[j]["code"],
                            round(km, 3),
                        ]
                    )
    files["adjacency"] = p
    # boundaries (native km)
    from .geometry import boundary_lines

    p = out / "geomorph_boundaries.json"
    geo = {"coordinate_system": "model plane, km (x east, y south); not WGS84", "levels": {}}
    for lv in LEVELS:
        geo["levels"][f"G{lv}"] = [
            [[round(float(a), 3), round(float(b), 3)] for a, b in zip(xs, ys, strict=True)]
            for xs, ys in boundary_lines(res, lv)
        ]
    p.write_text(json.dumps(geo), encoding="utf-8")
    files["boundaries"] = p
    if features is None:
        from .features import compute_features

        features = compute_features(project, res)
    if features is not None:
        p = out / "geomorph_features.json"
        p.write_text(json.dumps(_clean(features), ensure_ascii=False, indent=1), "utf-8")
        files["features"] = p
    # summary
    summ = summary(res)
    p = out / "geomorph_summary.json"
    p.write_text(json.dumps(_clean(summ), ensure_ascii=False, indent=1), encoding="utf-8")
    files["summary_json"] = p
    p = out / "geomorph_summary.md"
    p.write_text(summary_md(summ), encoding="utf-8")
    files["summary_md"] = p
    p = out / "geomorph_validation.json"
    p.write_text(json.dumps(_clean(res.validation), ensure_ascii=False, indent=1), "utf-8")
    files["validation"] = p
    man = dict(res.manifest)
    man["schema"] = SCHEMA
    man["coordinate_system"] = "native model plane km; GeoJSON WGS84 is not claimed (RFC 7946)"
    man["families"] = list(FAMILIES)
    man["local_forms"] = list(FORMS)
    man["files"] = {k: {"path": v.name, "sha256": _sha(v)} for k, v in files.items()}
    p = out / "geomorph_manifest.json"
    p.write_text(json.dumps(_clean(man), ensure_ascii=False, indent=1), encoding="utf-8")
    files["manifest"] = p
    return files


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summary(res, top_k: int = TOP_K) -> dict:
    """Compact, reconciled report: totals per level, per family, top-K regions."""
    land_km2 = float((res.region_id[2] > 0).sum() * res.hex_area_km2)
    out = {
        "analysis_version": res.manifest.get("analysis_version"),
        "seed": res.manifest.get("seed"),
        "land_area_km2": land_km2,
        "spacing_km": res.spacing_km,
        "validation_ok": res.validation.get("ok"),
        "levels": {},
    }
    for lv in LEVELS:
        recs = [r for r in res.records[1:] if r["level"] == lv]
        fam: dict = {}
        for r in recs:
            fam[r["kind"]] = fam.get(r["kind"], 0.0) + r["area_land_km2"]
        recs.sort(key=lambda r: (-r["area_land_km2"], r["id"]))
        shown = recs[:top_k]
        out["levels"][f"G{lv}"] = {
            "count": len(recs),
            "area_km2_total": sum(r["area_land_km2"] for r in recs),
            "area_share_by_kind": {
                k: round(v / max(land_km2, 1e-9), 4)
                for k, v in sorted(fam.items(), key=lambda t: -t[1])
            },
            "top": [
                {
                    "code": r["code"],
                    "name": r["name"],
                    "kind": r["kind"],
                    "parent": res.records[r["parent"]]["name"] if r["parent"] else None,
                    "area_km2": round(r["area_land_km2"]),
                    "elev_mean_m": r["elevation_m"]["mean"],
                    "elev_max_coarse_m": r["elevation_m"]["max_coarse"],
                    "relief_median_m": r["relief_meso_m"]["median"],
                    "bbox_km": r.get("bbox_km"),
                    "quality": r["quality_flags"],
                }
                for r in shown
            ],
            "omitted": len(recs) - len(shown),
        }
    return out


def summary_md(s: dict) -> str:
    lines = [
        "# Геоморфологическое районирование суши",
        "",
        f"Версия анализа: {s['analysis_version']}; сид: {s['seed']}; шаг сетки "
        f"{s['spacing_km']:.0f} км; суша {s['land_area_km2']:,.0f} км²; проверка: "
        f"{'пройдена' if s['validation_ok'] else 'НЕ ПРОЙДЕНА'}".replace(",", " "),
        "",
    ]
    for lv, d in s["levels"].items():
        lines += [f"## Уровень {lv}: {d['count']} регионов", ""]
        lines.append(
            "Доли площади суши по типам: "
            + ", ".join(
                f"{FAMILY_RU.get(k, k)} {100 * v:.1f} %" for k, v in d["area_share_by_kind"].items()
            )
        )
        lines += [
            "",
            "| Код | Название | Тип | Площадь, км² | Средняя высота, м | Родитель |",
            "|---|---|---|---|---|---|",
        ]
        for r in d["top"]:
            mz = r["elev_mean_m"]
            area = f"{r['area_km2']:,}".replace(",", " ")
            lines.append(
                f"| {r['code']} | {r['name']} | {FAMILY_RU.get(r['kind'], r['kind'])} | "
                f"{area} | {'' if mz is None else round(mz)} | {r['parent'] or '—'} |"
            )
        if d["omitted"]:
            lines.append(
                f"\nЕщё {d['omitted']} регионов не показаны (полный список — "
                "geomorph_regions.jsonl)."
            )
        lines.append("")
    return "\n".join(lines)
