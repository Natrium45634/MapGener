"""Exports of the natural atlas for people, Claude/ChatGPT and future modules (ATL-10).

Profiles: ``brief`` (world or selection summary, top-K with total/listed/omitted, highlights,
warnings: a compact JSON + Markdown), ``analysis`` (+ the feature registry, metric records,
the metric catalogue, relations and the validator report), ``full`` (+ native geometry:
member hexes and exact boundary polylines in the local planar km CRS — never GeoJSON
with fake WGS84 coordinates, RFC 7946). Every file is listed in the manifest with its SHA-256;
JSONL is streamed line by line. ``discovery_view="survey"`` leaves out undiscovered mineral
systems (A68): world truth is exported only on request of the default ``world_truth`` view.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import time
from pathlib import Path

import numpy as np

from . import metrics as M
from .build import KIND_RU, SCHEMES
from .summary import world_summary

PROFILES = ("brief", "analysis", "full")


def _clean(x):
    """Strict JSON: NaN/Inf -> null, numpy -> python (A39)."""
    if isinstance(x, dict):
        return {str(k): _clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_clean(v) for v in x]
    if isinstance(x, np.ndarray):
        return _clean(x.tolist())
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        return M.finite(x)
    return x


def dumps(x, **kw) -> str:
    return json.dumps(_clean(x), ensure_ascii=False, allow_nan=False, **kw)


def _hidden(f, view) -> bool:
    return (view == "survey" and f.kind == "mineral_system"
            and f.info.get("discovery_state") not in ("known", "discovered"))  # fmt: skip


def feature_record(atlas, f) -> dict:
    path = []
    p = f.parent
    while p is not None:
        path.insert(0, atlas.features[p].fid)
        p = atlas.features[p].parent
    info = {k: v for k, v in f.info.items() if k not in ("cells",)}
    if "landmass" in info and isinstance(info["landmass"], int):
        info["landmass"] = atlas.features[info["landmass"]].fid
    return {
        "schema_version": atlas.manifest["schema_version"],
        "world_id": atlas.world.get("world_id"),
        "snapshot_id": atlas.world.get("snapshot_id"),
        "feature_id": f.fid,
        "kind": f.kind,
        "kind_ru": KIND_RU.get(f.kind, f.kind),
        "family": f.family,
        "name": f.name,
        "named": f.named,
        "aliases": f.aliases,
        "source": f.source,
        "geometry": f.geometry,
        "scheme": f.scheme,
        "geometry_ref": f"atlas_geometry:{f.fid}",
        "crs_ref": "local-planar-km",
        "anchor_hex": list(f.anchor) if f.anchor is not None else None,
        "parent_path": path,
        "tags": f.tags,
        "quality_flags": f.quality,
        "info": info,
    }


def _round(x):
    """6 significant digits (profile «analysis»; «full» keeps the full precision)."""
    if isinstance(x, dict):
        return {k: _round(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_round(v) for v in x]
    if isinstance(x, float) and math.isfinite(x):
        return float(f"{x:.6g}")
    return x


#: per-row fields of «analysis» that the manifest / metric catalogue already state once
_ANALYSIS_DROP_F = ("schema_version", "world_id", "snapshot_id", "kind_ru", "geometry_ref",
                    "crs_ref")  # fmt: skip
_ANALYSIS_DROP_M = ("statistic", "support_area_km2", "method", "note")


def _scalar_metrics(f, compact: bool = False) -> dict:
    """Metric records (monthly curves stay; composition trimmed). ``compact`` drops the
    method / note texts that the metric catalogue already defines (analysis profile)."""
    out = {}
    for k, m in f.metrics.items():
        mm = dict(m)
        if compact:
            for k_ in _ANALYSIS_DROP_M:
                mm.pop(k_, None)
            if isinstance(mm.get("value"), list) and len(mm["value"]) >= 12:
                continue  # monthly curves: profile «full» only (annual values stay)
        comp = mm.get("composition")
        if isinstance(comp, dict) and len(comp) > 12:
            mm["composition"] = dict(list(comp.items())[:12])
            mm["composition_omitted"] = len(comp) - 12
        out[k] = _round(mm) if compact else mm
    return out


def geometry_record(atlas, f) -> dict:
    """Native local geometry: member hexes (flat index runs) and exact boundary polylines."""
    from ..geomorphology.geometry import chain

    rec = {"feature_id": f.fid, "crs": "local-planar-km", "axes": "x east, y south, km",
           "geometry": f.geometry}  # fmt: skip
    if f.geometry in ("polygon", "group"):
        m = atlas.mask(f.idx).ravel()
        idx = np.flatnonzero(m)
        if idx.size:
            br = np.flatnonzero(np.diff(idx) != 1)
            starts = np.r_[idx[0], idx[br + 1]]
            ends = np.r_[idx[br], idx[-1]]
            rec["hex_runs"] = np.column_stack([starts, ends - starts + 1]).tolist()
        ol = atlas.outline(f.idx)
        if ol is not None and len(ol[0]):
            rec["boundary"] = [np.round(np.column_stack(p), 3).tolist()
                               for p in chain(ol[0], ol[1])]  # fmt: skip
            rec["boundary_note"] = (
                "стороны гексов, где ровно одна сторона внутри объекта; "
                "дыры и все части включены; край окна открыт"
            )
    elif f.geometry == "line":
        rec["lines"] = [np.round(p, 3).tolist() for p in atlas.line(f.idx)]
        rec["cells"] = [int(c) for c in f.info.get("cells", [])]
    else:
        if f.anchor is not None:
            c, r = f.anchor
            i = r * atlas.shape[1] + c
            rec["point"] = [round(float(atlas._cx[i]), 3), round(float(atlas._cy[i]), 3)]
            rec["hex"] = [int(c), int(r)]
        if f.xy_km and None not in f.xy_km:
            rec["point_source_km"] = list(f.xy_km)
    return rec


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


DOMAIN_RU = {
    "window_total_km2": "Вся площадь окна",
    "dry_land_km2": "Суша (доли гексов)",
    "inland_water_km2": "Внутренние воды",
    "ocean_km2": "Океан и моря",
    "closure_km2": "Невязка баланса площадей",
    "land_mask_km2": "Гексы маски суши целиком",
    "grounded_ice_km2": "Суша подо льдом",
    "continental_incl_inland_water_km2": "Материки и острова вместе с их внутренними водами",
    "dry_land_outside_landmasses_km2": "Суша вне материков и островов",
}
SCOPE_RU = {
    "whole planet (periodic east-west)": "вся планета (замкнута с востока на запад)",
    "regional window: edges are not closed, edge-touching objects are truncated": (
        "региональное окно: края не замкнуты, объекты у края карты обрезаны"
    ),
}
CLIMATE_RU = {
    "temperature_c": "Средняя годовая температура",
    "precip_mm_yr": "Годовые осадки",
}


def summary_markdown(s: dict, title: str = "Природный атлас мира") -> str:
    from .passport import fmt_value

    L = [f"# {title}", ""]
    w = s["world"]
    L.append(f"Мир `{w.get('world_id')}` · сид `{w.get('seed')}` · снимок `{w.get('snapshot_id')}`"
             f" · {'вся планета' if s['scope'] == 'whole planet' else 'окно'}")  # fmt: skip
    L.append(f"_{SCOPE_RU.get(s['scope_note'], s['scope_note'])}_")
    L += ["", "## Площади по доменам", ""]
    for k, v in s["area_km2"].items():
        L.append(f"- {DOMAIN_RU.get(k, k)}: {fmt_value(v.get('value'), 'km2')} — "
                 f"{v.get('method', '')} `{k}`")  # fmt: skip
    L += ["", "## Объекты", ""]
    for k, v in s["features"].items():
        L.append(f"- {KIND_RU.get(k, k)}: {v['total']} (с названием {v['named']})")

    def table(t, unit):
        rows = [f"| # | объект | значение | id |", "|---|---|---|---|"]  # noqa: F541
        for r in t["rows"]:
            rows.append(f"| {r['rank']} | {r['name']} | {fmt_value(r['value'], unit)} | "
                        f"`{r['feature_id']}` |")  # fmt: skip
        rows.append(f"\nвсего {t['total']}, показано {t['listed']}, опущено {t['omitted']}")
        return rows

    for key, title_, unit in (
        ("landmasses", "Материки и острова (суша)", "km2"),
        ("marine", "Океаны и моря", "km2"),
        ("rivers", "Реки (длина главного русла)", "km"),
        ("basins", "Водосборы", "km2"),
        ("lakes", "Озёра", "km2"),
    ):
        L += ["", f"## {title_}", ""] + table(s[key], unit)
    L += ["", "## Климат суши", ""]
    for k, v in s["climate_land"].items():
        L.append(f"- {CLIMATE_RU.get(k, k)}: {fmt_value(v.get('value'), v.get('unit'))}"
                 f" (покрытие {100 * (v.get('coverage') or 0):.0f}%)")  # fmt: skip
    L += ["", "## Биомы суши (доля площади)", ""]
    for k, v in s["biomes_land_share"].items():
        L.append(f"- {k}: {100 * v:.1f}%")
    L += ["", "## Рекорды", ""]
    for r in s["records"]:
        if not r["rows"]:
            continue
        top = r["rows"][0]
        val = fmt_value(top.get("value"), r["unit"])
        extra = f" ({top['commodity']})" if "commodity" in top else ""
        L.append(f"- **{r['title']}**: {top['name']}{extra} — {val} `{top['feature_id']}` "
                 f"(всего {r['total']}; {r['definition']})")  # fmt: skip
    L += ["", "## Факты (шаблоны с доказательствами)", ""]
    for h in s["highlights"]:
        ev = ", ".join(f"`{e.get('feature_id')}`" for e in h["evidence"][:3])
        L.append(f"- {h['text']} [{ev}]")
    L += ["", "## Минералы", ""]
    m = s["minerals"]
    L.append(f"- систем по средам: {m['systems_by_environment']}")
    L.append(
        "- крупнейшие компоненты (т, in situ): "
        + ", ".join(  # noqa: F541
            f"{k} {fmt_value(v, 't')}" for k, v in m["top_commodities_t"].items()
        )
    )
    L.append(f"- {m['semantics']}")
    L += ["", "## Диагностика", ""]
    L.append(f"- замечания по важности: {s['diagnostics']['by_severity']}")
    for k, v in (s["diagnostics"]["missing_sources"] or {}).items():
        L.append(f"- нет данных: {k} — {v}")
    L.append(f"- мир не изменён атласом: {s['diagnostics']['read_only_ok']}")
    L += ["", "Подробности: atlas_features.jsonl, atlas_metrics_<домен>.jsonl, atlas_relations.csv "
               "(профили analysis/full)."]  # fmt: skip
    return "\n".join(L) + "\n"


def export(atlas, folder, profile: str = "brief", scope=None, project=None,
           discovery_view: str = "world_truth", k: int = 5) -> dict:  # fmt: skip
    """Write the export package. ``scope``: None (world) or feature ids (a selection)."""
    if profile not in PROFILES:
        raise ValueError(f"profile must be one of {PROFILES}")
    t0 = time.perf_counter()
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    files = []

    def put(name, text):
        p = out / name
        p.write_text(text, encoding="utf-8")
        files.append(p)

    s = world_summary(atlas, k=k, project=project)
    if discovery_view == "survey":
        s = dict(s)
        s["minerals"] = dict(s["minerals"], note="режим разведки: только известные системы")
        s["records"] = [r for r in s["records"] if r["id"] != "largest_deposit_by_commodity"]
        s["highlights"] = [h for h in s["highlights"]
                           if not any("contained_t" in str(e.get("metric_id")) for e in
                                      h["evidence"])]  # fmt: skip
    sel = []
    if scope:
        from .passport import get_passport

        for key in scope:
            f = atlas.get(key)
            if f is None:
                raise KeyError(key)
            if _hidden(f, discovery_view):
                continue
            sel.append(f)
        put("atlas_selected.json", dumps({
            "scope": [f.fid for f in sel],
            "passports": [get_passport(atlas, f.idx, project=project) for f in sel],
        }, indent=1))  # fmt: skip
    put("atlas_summary.json", dumps(dict(s, scope_features=[f.fid for f in sel] or None),
                                    indent=1))  # fmt: skip
    put("atlas_summary.md", summary_markdown(s))
    counts = {"features": 0, "metrics": 0, "relations": 0, "geometry": 0}
    if profile in ("analysis", "full"):
        from .validate import validate

        keep = [f for f in atlas.features if not _hidden(f, discovery_view)]
        if profile == "analysis":
            # empty mineral provinces (no system inside) are listed in «full» only
            keep = [f for f in keep if not (f.kind == "mineral_province"
                                            and "no_systems" in f.tags)]  # fmt: skip
        if sel:
            # a selection exports its own catalogue: the chosen features, their
            # descendants and what is located in / member of them
            want = {f.idx for f in sel}
            grow = True
            while grow:
                grow = False
                for f in keep:
                    if f.idx not in want and f.parent in want:
                        want.add(f.idx)
                        grow = True
            for r in atlas.relations:
                if r["rel"] in ("located_in", "member_of") and r["b"] in want:
                    want.add(r["a"])
            keep = [f for f in keep if f.idx in want]
        keep_idx = {f.idx for f in keep}
        p = out / "atlas_features.jsonl"
        with p.open("w", encoding="utf-8") as fh:
            for f in keep:
                rec = feature_record(atlas, f)
                if profile == "analysis":
                    for k_ in _ANALYSIS_DROP_F:
                        rec.pop(k_, None)
                    rec = _round(rec)
                fh.write(dumps(rec) + "\n")
                counts["features"] += 1
        files.append(p)
        # metrics chunked by domain (family): atlas_metrics_<family>.jsonl
        handles: dict = {}
        try:
            for f in keep:
                fam = f.family
                if fam not in handles:
                    p = out / f"atlas_metrics_{fam}.jsonl"
                    handles[fam] = p.open("w", encoding="utf-8")
                    files.append(p)
                fh = handles[fam]
                for mid, m in _scalar_metrics(f, compact=profile != "full").items():
                    fh.write(dumps({"feature_id": f.fid, "metric_id": mid, **m}) + "\n")
                    counts["metrics"] += 1
        finally:
            for fh in handles.values():
                fh.close()
        put(
            "atlas_metric_catalog.json",
            dumps(
                {
                    "schema_version": atlas.manifest["schema_version"],
                    "statuses": M.STATUSES,
                    "metrics": M.CATALOG,
                },
                indent=1,
            ),
        )
        p = out / "atlas_relations.csv"
        with p.open("w", encoding="utf-8", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["a", "relation", "b", "directed", "scope", "source", "quality",
                        "metrics_json"])  # fmt: skip
            for r in atlas.relations:
                if r["a"] not in keep_idx or r["b"] not in keep_idx:
                    continue
                w.writerow([atlas.features[r["a"]].fid, r["rel"], atlas.features[r["b"]].fid,
                            int(r["directed"]), r["scope"], r["source"], r["quality"],
                            dumps(r["metrics"])])  # fmt: skip
                counts["relations"] += 1
        files.append(p)
        put("atlas_validation.json", dumps({"issues": validate(atlas, project)}, indent=1))
        if profile == "full":
            p = out / "atlas_geometry.jsonl"
            with p.open("w", encoding="utf-8") as fh:
                for f in keep:
                    fh.write(dumps(geometry_record(atlas, f)) + "\n")
                    counts["geometry"] += 1
            files.append(p)
    man = dict(atlas.manifest)
    man.update({
        "profile": profile,
        "scope": "selection" if sel else "world",
        "discovery_view": discovery_view,
        "world": atlas.world,
        "created_s": round(time.time(), 1),
        "units": {m["id"]: m["unit"] for m in M.CATALOG},
        "inventory_semantics": "minerals: in situ, without cutoff, not reserves; sums only "
                               "within one commodity; not_additive_group kept per lot",
        "schemes": SCHEMES,
        "counts": counts,
        "export_seconds": round(time.perf_counter() - t0, 3),
        "geojson": "not produced: the local planar km CRS is not WGS84 (RFC 7946)",
    })  # fmt: skip
    man["files"] = [{"name": f.name, "bytes": f.stat().st_size, "sha256": _sha(f)}
                    for f in files]  # fmt: skip
    put("atlas_manifest.json", dumps(man, indent=1))
    return {"folder": str(out), "files": [f.name for f in files],
            "counts": counts, "bytes": sum(f.stat().st_size for f in files)}  # fmt: skip
