"""DATA-01: hazard atlas export (numbers, objects, budgets, metadata).

Files: ``hazard_manifest.json``, ``hazard_summary.json``, ``hazard_fields.npz`` (no object
arrays: ``np.load(..., allow_pickle=False)`` reads it), ``hazard_hexes.csv`` (col, row,
x_km, y_km and the main static fields; units in the manifest), ``hazard_sources.geojson``
(volcanoes, fault segments), ``hazard_events.jsonl`` (synthetic earthquake catalogue,
cyclone tracks, eruption classes; children with ``parent_event_id``: lahars, tsunamis,
earthquake landslides - see ``cascades``), ``hazard_footprints.geojson`` (cyclone tracks as lines),
``hazard_budget.json`` (tephra, dust, seismic moment) and
``hazard_calibration_report.json`` (what is calibrated, what is not). Coordinates are the
world's metric frame (km, y down), not WGS84.
"""

from __future__ import annotations

import csv
import json
import math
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
        "cape_proxy_j_kg",
        "convection",
        lambda r: r["cape_proxy_monthly_j_kg"],
        "J/kg",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {"months": 12, "note": "mean afternoon CAPE from the lifted index"},
    ),
    (
        "tornado_environment_index",
        "convection",
        lambda r: r["tornado_environment_monthly"],
        "index",
        "susceptibility",
        "climatology",
        core.Q_INDEX,
        {"months": 12, "frequency": None},
    ),
    (
        "hail_environment_index",
        "convection",
        lambda r: r["hail_environment_monthly"],
        "index",
        "susceptibility",
        "climatology",
        core.Q_INDEX,
        {"months": 12, "frequency": None},
    ),
    *(
        (
            f"{k}_{what}",
            "vflows",
            (lambda key: lambda r: r[key])(f"{k}_{what}"),
            "1/yr" if what == "rate_per_yr" else "fraction of hex/yr",
            "rate",
            "climatology",
            core.Q_PROXY,
            {"hex_statistic": "any_part" if what == "rate_per_yr" else "affected_fraction"},
        )
        for k in ("lava", "pdc", "lahar")
        for what in ("rate_per_yr", "affected_fraction_per_yr")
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
        "earthquake_pga_10in50_site_g",
        "seismic",
        lambda r: r.get("pga_10in50_site_g"),
        "g",
        "intensity",
        "climatology",
        core.Q_PROXY,
        {"probability": 0.1, "horizon_yr": 50, "site": "Vs30 proxy, Borcherdt 1994"},
    ),
    (
        "vs30_proxy_m_s",
        "seismic",
        lambda r: r.get("vs30_proxy_m_s"),
        "m/s",
        "site",
        "static",
        core.Q_PROXY,
        {"model": "Wald & Allen 2007 slope proxy"},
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
        ex = res.get("extra") or {}
        if s:
            from .cascades import earthquake_children

            for e in earthquake_children(
                project,
                s.get("catalog") or [],
                s.get("tsunami"),
                ex.get("landslide_affected_fraction") if ex.get("available") else None,
            ):
                fh.write(json.dumps({"time_basis": "synthetic", **e}, default=_jsonable) + "\n")
        vf = res.get("vflows") or {}
        for e in vf.get("cascade_events") or []:
            fh.write(
                json.dumps({"kind": e["type"], "time_basis": "rate", **e}, default=_jsonable) + "\n"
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
    _write_json(out / "hazard_calibration_report.json", calibration_report(project, res))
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
    f = res.get("vflows") or {}
    if f.get("available"):
        for k in ("lava", "pdc", "lahar"):
            p100 = core.prob_from_rate(f[f"{k}_rate_per_yr"], 100.0)
            out[f"{k}_land_area_km2_p100_ge_10pct"] = float(((p100 >= 0.1) & land).sum() * area)
    d = res.get("dust") or {}
    if d.get("available"):
        out["dust_emitted_mt_yr"] = d["ledger"]["emitted_kg"] / 1e9
    out["seconds"] = {p: (r or {}).get("seconds") for p, r in res.items()}
    return out


#: Earth reference numbers (order of magnitude; sources in docs/hazards/acceptance.md):
#: IBTrACS ~86 named tropical storms/yr; USGS ComCat ~150 Mw>=6 and ~15 Mw>=7 per yr; global
#: seismic moment ~6-7e21 N m/yr; GVP ~60 volcanoes erupting per yr; AeroCom dust emission
#: 1000-3000 Tg/yr (Huneeus et al. 2011)
EARTH = {
    "area_km2": 5.10e8,
    "land_km2": 1.49e8,
    "ocean_km2": 3.61e8,
    "tc_per_yr": (80.0, 90.0),
    "mw6_per_yr": (120.0, 160.0),
    "mw7_per_yr": (12.0, 18.0),
    "moment_nm_yr": (5.0e21, 8.0e21),
    "eruptions_per_yr": (50.0, 70.0),
    "dust_tg_yr": (1000.0, 3000.0),
    #: hyper-arid + arid land (P/PET < 0.2, UNEP): ~9.8 + 15.7 million km^2
    "arid_km2": 2.55e7,
}


def world_rates(project, res) -> dict:
    """The world's totals that have an Earth counterpart (per year)."""
    from .seismic import m0_from_mw

    out = {}
    s = res.get("seismic") or {}
    if s.get("segments"):
        segs = s["segments"]
        out["mw6_per_yr"] = float(sum(seg["rates"][seg["mags"] >= 6.0].sum() for seg in segs))
        out["mw7_per_yr"] = float(sum(seg["rates"][seg["mags"] >= 7.0].sum() for seg in segs))
        out["moment_nm_yr"] = float(
            sum((seg["rates"] * m0_from_mw(seg["mags"])).sum() for seg in segs)
        )
    c = res.get("cyclones") or {}
    if c.get("available"):
        out["tc_per_yr"] = float(c["genesis_per_yr"])
    v = res.get("volcano") or {}
    if v.get("available"):
        out["eruptions_per_yr"] = float(sum(e["rate_per_yr"] for e in v.get("sources") or []))
    d = res.get("dust") or {}
    if d.get("available"):
        out["dust_tg_yr"] = float(d["ledger"]["emitted_kg"]) / 1e9
    return out


def calibration_report(project=None, res=None) -> dict:
    """What is calibrated and how the world's totals compare with the Earth, scaled by area:
    ``expected = Earth x (world area / Earth area)`` (land area for dust, and again over
    the hyper-arid and arid land, P/PET < 0.2; ocean area for cyclones). The ratio
    world / expected is a sanity check, not a calibration: a world with other plates,
    oceans and deserts should differ."""
    comparison = {}
    if project is not None and res is not None:
        land = project.hydro.layers["land_mask"].astype(bool)
        a = project.layout.hex_area_km2
        area = {"total": land.size * a, "land": float(land.sum()) * a}
        area["ocean"] = area["total"] - area["land"]
        basis = {"tc_per_yr": "ocean", "dust_tg_yr": "land", "dust_tg_yr_arid": "arid"}
        ref = {
            "ocean": EARTH["ocean_km2"],
            "land": EARTH["land_km2"],
            "total": EARTH["area_km2"],
            "arid": EARTH["arid_km2"],
        }
        rates = world_rates(project, res)
        clim = res.get("climate") or {}
        if "dust_tg_yr" in rates and clim.get("available"):
            ai = np.asarray(clim["aridity_index"], dtype=np.float64)
            area["arid"] = float((land & (np.nan_to_num(ai, nan=1.0) < 0.2)).sum()) * a
            rates["dust_tg_yr_arid"] = rates["dust_tg_yr"]
        for key, val in rates.items():
            b = basis.get(key, "total")
            scale = area[b] / ref[b]
            lo, hi = EARTH[key.removesuffix("_arid")]
            exp_lo, exp_hi = lo * scale, hi * scale
            mid = math.sqrt(exp_lo * exp_hi)
            if scale <= 0:
                continue
            comparison[key] = {
                "world": val,
                "earth": [lo, hi],
                "area_basis": b,
                "area_scale": scale,
                "expected_for_area": [exp_lo, exp_hi],
                "ratio_to_expected": val / mid if mid > 0 else None,
                "within_x3": bool(exp_lo / 3.0 <= val <= exp_hi * 3.0),
            }
    return {
        "reference": "no layer is fitted to Earth catalogues; totals are compared by area",
        "comparison_by_area": comparison,
        "layers": {
            "ash": {
                "status": "uncalibrated_physical_proxy",
                "notes": "v5.1 style physics; Gaussian settling plume; GVP not compared",
            },
            "tropical_cyclones": {"status": "uncalibrated", "notes": "5.4 tracks; no IBTrACS"},
            "pga": {
                "status": "single_published_gmpe",
                "notes": "Fukushima & Tanaka 1990 for all sources; rock and a Vs30 slope proxy",
            },
            "seismic_rates": {
                "status": "moment_balanced_proxy",
                "notes": "coupling and widths per source type are assumptions",
            },
            "dust": {"status": "uncalibrated", "notes": "threshold law with Weibull winds"},
            "convection": {
                "status": "index_only",
                "notes": "CAPE proxy from the lifted index, WMAXSHEAR; no tornado frequency",
            },
            "lava_pdc_lahar": {
                "status": "uncalibrated_physical_proxy",
                "notes": "v5.1 eruption law, cooling-limited lava, energy cone, lahar routing",
            },
            "floods_landslides_fire": {"status": "index_only"},
        },
        "limitations": [
            "no SPI/SPEI: twelve climatological months only",
            "no storm-surge or tsunami heights",
            "no hail / tornado frequency",
        ],
    }
