"""DATA-01: hazard atlas export (numbers, objects, budgets, metadata).

Files: ``hazard_manifest.json``, ``hazard_summary.json``, ``hazard_fields.npz`` (no object
arrays: ``np.load(..., allow_pickle=False)`` reads it), ``hazard_hexes.csv`` (col, row,
x_km, y_km and the main static fields; units in the manifest), ``hazard_sources.geojson``
(volcanoes, fault segments), ``hazard_events.jsonl`` (synthetic earthquake catalogue,
cyclone tracks; parent links), ``hazard_footprints.geojson`` (cyclone tracks as lines),
``hazard_budget.json`` (tephra, dust, seismic moment) and
``hazard_calibration_report.json`` (what is calibrated, what is not). Coordinates are the
world's metric frame (km, y down), not WGS84.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from . import ALGORITHM_VERSION, core
from .atlas import PARTS, atlas

#: Exported fields: (npz name, part, getter, units, kind, basis, quality, extra meta)
FIELDS = (
    (
        "ash_exceedance_rate_yr",
        "volcano",
        lambda r: r["exceedance_rate"],
        "1/yr",
        "rate",
        "climatology",
        core.Q_PROXY,
        {"thresholds": "ash_thresholds_kg_m2"},
    ),
    (
        "ash_annual_expected_kg_m2",
        "volcano",
        lambda r: r["expected_kg_m2_yr"],
        "kg/m2/yr",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "volcanic_fertility_delta",
        "volcano",
        lambda r: r["fertility_delta_100yr"],
        "index",
        "impact",
        "climatology",
        core.Q_INDEX,
        {"horizon_yr": 100},
    ),
    (
        "ash_dominant_source",
        "volcano",
        lambda r: r["dominant_source"],
        "registry index",
        "index",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "wet_season_month_mask",
        "climate",
        lambda r: r["wet_season_month_mask"],
        "bitmask",
        "mask",
        "climatology",
        core.Q_PROXY,
        {"bit": "1 << (month-1)"},
    ),
    (
        "dry_season_month_mask",
        "climate",
        lambda r: r["dry_season_month_mask"],
        "bitmask",
        "mask",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "dry_season_deficit_mm",
        "climate",
        lambda r: r["dry_season_deficit_mm"],
        "mm/yr",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "aridity_index",
        "climate",
        lambda r: r["aridity_index"],
        "P/PET",
        "index",
        "climatology",
        core.Q_MODEL,
        {},
    ),
    (
        "monsoon_strength_index",
        "climate",
        lambda r: r["monsoon_strength_index"],
        "index",
        "index",
        "climatology",
        core.Q_INDEX,
        {},
    ),
    (
        "cyclone_genesis_per_1e4km2_yr",
        "cyclones",
        lambda r: r["genesis_per_1e4km2_yr"],
        "1/(1e4 km2 yr)",
        "rate",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "cyclone_wind_exceedance_rate_yr",
        "cyclones",
        lambda r: r["exceedance_rate"],
        "1/yr",
        "rate",
        "climatology",
        core.Q_PROXY,
        {"thresholds": "cyclone_thresholds_ms"},
    ),
    (
        "storm_surge_index",
        "cyclones",
        lambda r: r["surge_index"],
        "index",
        "susceptibility",
        "climatology",
        core.Q_INDEX,
        {},
    ),
    (
        "severe_convective_susceptibility",
        "convection",
        lambda r: r["severe_convective_susceptibility_monthly"],
        "index",
        "susceptibility",
        "climatology",
        core.Q_INDEX,
        {"months": 12},
    ),
    (
        "earthquake_pga_exceedance_rate_yr",
        "seismic",
        lambda r: r["exceedance_rate"],
        "1/yr",
        "rate",
        "climatology",
        core.Q_PROXY,
        {"thresholds": "pga_levels_g"},
    ),
    (
        "earthquake_pga_10in50_g",
        "seismic",
        lambda r: r["pga_10in50_g"],
        "g",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {"probability": 0.1, "horizon_yr": 50},
    ),
    (
        "earthquake_pga_2in50_g",
        "seismic",
        lambda r: r["pga_2in50_g"],
        "g",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {"probability": 0.02, "horizon_yr": 50},
    ),
    (
        "tectonic_susceptibility",
        "seismic",
        lambda r: r["susceptibility"],
        "index",
        "susceptibility",
        "static",
        core.Q_INDEX,
        {},
    ),
    (
        "tsunami_coastal_arrival_min",
        "seismic",
        lambda r: r["tsunami"]["coastal_arrival_min"],
        "min",
        "intensity",
        "scenario",
        core.Q_PROXY,
        {},
    ),
    (
        "dust_emission_kg_m2_yr",
        "dust",
        lambda r: r["emission_kg_m2_yr"],
        "kg/m2/yr",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "dust_deposition_kg_m2_yr",
        "dust",
        lambda r: r["deposition_kg_m2_yr"],
        "kg/m2/yr",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "dust_event_days_yr",
        "dust",
        lambda r: r["event_days_yr"],
        "days/yr",
        "count",
        "climatology",
        core.Q_PROXY,
        {},
    ),
    (
        "flood_susceptibility",
        "extra",
        lambda r: r.get("flood_susceptibility"),
        "index",
        "susceptibility",
        "climatology",
        core.Q_INDEX,
        {},
    ),
    (
        "landslide_affected_fraction",
        "extra",
        lambda r: r.get("landslide_affected_fraction"),
        "fraction of hex",
        "susceptibility",
        "static",
        core.Q_PROXY,
        {},
    ),
    (
        "fire_weather_index",
        "extra",
        lambda r: r.get("fire_weather_index"),
        "index",
        "susceptibility",
        "climatology",
        core.Q_INDEX,
        {},
    ),
)


def _jsonable(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    return str(o)


def export_hazards(project, folder, parts=PARTS, report=None) -> dict:
    """Compute (if needed) and write the atlas; returns {file: path}."""
    rep = report or (lambda s, f: None)
    out = Path(folder)
    out.mkdir(parents=True, exist_ok=True)
    res = {}
    for i, part in enumerate(parts):
        rep(part, i / len(parts))
        res[part] = atlas(project, part)
    lay = project.layout
    files = {}
    # fields
    arrays = {}
    meta = []
    for name, part, get, units, kind, basis, q, extra in FIELDS:
        r = res.get(part)
        if not r or not r.get("available", True):
            continue
        v = get(r)
        if v is None:
            continue
        arrays[name] = np.asarray(v)
        meta.append(
            {
                "name": name,
                "part": part,
                "units": units,
                "kind": kind,
                "basis": basis,
                "quality": core.QUALITY_NAMES[q],
                "shape": list(np.shape(v)),
                **extra,
            }
        )
    v = res.get("volcano") or {}
    if v.get("available"):
        arrays["ash_thresholds_kg_m2"] = np.asarray(v["thresholds_kg_m2"], dtype=np.float64)
    c = res.get("cyclones") or {}
    if c.get("available"):
        arrays["cyclone_thresholds_ms"] = np.asarray(c["thresholds_ms"], dtype=np.float64)
    s = res.get("seismic") or {}
    if s:
        arrays["pga_levels_g"] = np.asarray(s["map_levels_g"], dtype=np.float64)
    land = project.hydro.layers["land_mask"].astype(bool)
    arrays["land_mask"] = land
    np.savez_compressed(out / "hazard_fields.npz", **arrays)
    files["fields"] = str(out / "hazard_fields.npz")
    # hexes
    hx, hy = lay.centers()
    static = [m for m in meta if len(m["shape"]) == 2]
    with open(out / "hazard_hexes.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["col", "row", "x_km", "y_km", "land", *[m["name"] for m in static]])
        cols = [arrays[m["name"]].ravel() for m in static]
        for k in range(lay.width * lay.height):
            r_, c_ = divmod(k, lay.width)
            w.writerow(
                [
                    c_,
                    r_,
                    round(float(hx.ravel()[k]), 3),
                    round(float(hy.ravel()[k]), 3),
                    int(land.ravel()[k]),
                    *[("" if not np.isfinite(float(a[k])) else f"{float(a[k]):.6g}") for a in cols],
                ]
            )
    files["hexes"] = str(out / "hazard_hexes.csv")
    # sources
    feats = []
    for e in v.get("registry") or []:
        feats.append(
            {
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [e["x_km"], e["y_km"]]},
                "properties": {
                    "kind": "volcanic_edifice",
                    **{k: e[k] for k in e if k not in ("x_km", "y_km")},
                },
            }
        )
    if s:
        fx, fy = hx.ravel(), hy.ravel()
        for seg in s["segments"]:
            h = np.asarray(seg["hexes"])
            props = {k: seg[k] for k in seg if k not in ("hexes", "mags", "rates")}
            feats.append(
                {
                    "type": "Feature",
                    "geometry": {
                        "type": "MultiPoint",
                        "coordinates": [[float(fx[i]), float(fy[i])] for i in h],
                    },
                    "properties": {"kind": "fault_segment_proxy", **props},
                }
            )
    _write_json(
        out / "hazard_sources.geojson",
        {"type": "FeatureCollection", "crs": {"name": "world_km_y_down"}, "features": feats},
    )
    files["sources"] = str(out / "hazard_sources.geojson")
    # events and footprints
    with open(out / "hazard_events.jsonl", "w", encoding="utf-8") as fh:
        for e in s.get("catalog") or []:
            fh.write(
                json.dumps(
                    {"kind": "earthquake", "time_basis": "synthetic", **e}, default=_jsonable
                )
                + "\n"
            )
        for t in c.get("tracks") or []:
            fh.write(
                json.dumps(
                    {
                        "kind": "tropical_cyclone",
                        "event_id": t["event_id"],
                        "month": t["month"],
                        "weight_per_yr": t["weight_per_yr"],
                        "max_wind_ms": t["max_wind_ms"],
                        "parent_event_id": None,
                        "final_status": t["final_status"],
                    }
                )
                + "\n"
            )
    files["events"] = str(out / "hazard_events.jsonl")
    tracks = [
        {
            "type": "Feature",
            "geometry": {"type": "LineString", "coordinates": [[p[0], p[1]] for p in t["points"]]},
            "properties": {
                "event_id": t["event_id"],
                "month": t["month"],
                "wind_ms": [p[2] for p in t["points"]],
                "status": [p[3] for p in t["points"]],
            },
        }
        for t in (c.get("tracks") or [])
        if len(t["points"]) > 1
    ]
    _write_json(
        out / "hazard_footprints.geojson",
        {"type": "FeatureCollection", "crs": {"name": "world_km_y_down"}, "features": tracks},
    )
    files["footprints"] = str(out / "hazard_footprints.geojson")
    budget = {
        "tephra_expected_per_year": v.get("ledger_per_year"),
        "dust_per_year": (res.get("dust") or {}).get("ledger"),
        "seismic_moment": s.get("moment_budget"),
    }
    _write_json(out / "hazard_budget.json", budget)
    files["budget"] = str(out / "hazard_budget.json")
    _write_json(out / "hazard_calibration_report.json", calibration_report())
    files["calibration"] = str(out / "hazard_calibration_report.json")
    summary = summary_of(project, res)
    _write_json(out / "hazard_summary.json", summary)
    files["summary"] = str(out / "hazard_summary.json")
    manifest = {
        "algorithm_version": ALGORITHM_VERSION,
        "seed": project.config.seed,
        "size": [lay.width, lay.height],
        "hex_spacing_km": lay.spacing_km,
        "hex_area_km2": lay.hex_area_km2,
        "crs": "world metric frame, km, x east, y south (not WGS84)",
        "hex_id": "flat index = row * width + col (odd-q offset, flat-top hexes)",
        "datum": "elevations relative to the world's sea level",
        "calendar": "12 months, lengths from atmosphere 5.4 when present",
        "probability": "P_T = 1 - exp(-rate * T), Poisson",
        "fields": meta,
        "parts": {
            p: {
                "available": bool((res.get(p) or {}).get("available", True)),
                "seconds": (res.get(p) or {}).get("seconds"),
            }
            for p in parts
        },
        "files": {k: Path(f).name for k, f in files.items()},
    }
    _write_json(out / "hazard_manifest.json", manifest)
    files["manifest"] = str(out / "hazard_manifest.json")
    rep("done", 1.0)
    return files


def _write_json(path, obj):
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1, default=_jsonable)


def summary_of(project, res) -> dict:
    land = project.hydro.layers["land_mask"].astype(bool)
    area = project.layout.hex_area_km2
    out = {}
    v = res.get("volcano") or {}
    if v.get("available"):
        p = core.prob_from_rate(v["exceedance_rate"], 50.0)
        out["ash_land_area_km2_p50_ge_10pct"] = {
            f"{t:g}_kg_m2": float(((p[k] >= 0.1) & land).sum() * area)
            for k, t in enumerate(v["thresholds_kg_m2"])
        }
        out["volcanoes"] = len(v.get("registry") or [])
        out["volcano_status"] = {}
        for e in v.get("registry") or []:
            out["volcano_status"][e["current_status"]] = (
                out["volcano_status"].get(e["current_status"], 0) + 1
            )
    s = res.get("seismic") or {}
    if s:
        pga = s["pga_10in50_g"]
        out["pga_10in50_land_quantiles_g"] = [
            float(x) for x in np.quantile(pga[land], [0.5, 0.9, 0.99, 1.0])
        ]
        out["fault_segments"] = len(s["segments"])
        out["catalog_events_mw65_200yr"] = len(s["catalog"])
    c = res.get("cyclones") or {}
    if c.get("available"):
        out["tc_genesis_per_yr_in_reach"] = c["genesis_per_yr"]
        out["tc_land_area_km2_hurricane_p10_ge_10pct"] = float(
            ((core.prob_from_rate(c["exceedance_rate"][2], 10) >= 0.1) & land).sum() * area
        )
    d = res.get("dust") or {}
    if d.get("available"):
        out["dust_emitted_mt_yr"] = d["ledger"]["emitted_kg"] / 1e9
    out["seconds"] = {p: (r or {}).get("seconds") for p, r in res.items()}
    return out


def calibration_report() -> dict:
    return {
        "reference": "none of the layers is calibrated against Earth catalogues in 1.0",
        "layers": {
            "ash": {
                "status": "uncalibrated_physical_proxy",
                "notes": "v5.1 style physics; Gaussian settling plume; GVP not compared",
            },
            "tropical_cyclones": {"status": "uncalibrated", "notes": "5.4 tracks; no IBTrACS"},
            "pga": {
                "status": "single_published_gmpe",
                "notes": "Fukushima & Tanaka 1990 for all sources; reference site",
            },
            "seismic_rates": {
                "status": "moment_balanced_proxy",
                "notes": "coupling and widths per source type are assumptions",
            },
            "dust": {"status": "uncalibrated", "notes": "threshold law with Weibull winds"},
            "convection": {"status": "index_only", "notes": "no CAPE, no tornado frequency"},
            "floods_landslides_fire": {"status": "index_only"},
        },
        "limitations": [
            "no SPI/SPEI: twelve climatological months only",
            "no storm-surge or tsunami heights",
            "no hail / tornado frequency",
        ],
    }
