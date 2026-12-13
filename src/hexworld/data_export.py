"""Data exports of soil fertility (v5.2) and elevations, in the manner of the 5.5.1 mineral
export (``minerals/export.py``): a per-hex CSV with units in the header, a JSON summary, an NPZ
of the dense fields and a manifest (versions, seed, CRS, units, file list).

Coordinates are the planar world frame of HexWorld (x east, y south, km); ``col`` / ``row`` are
the hex offsets the map and the hex panel show. Heights are relative to the sea surface.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

CRS_NOTE = ("planar world frame of HexWorld: x east, y south, kilometres (not WGS84); col / row "
            "are the hex offsets of the map")  # fmt: skip

FERTILITY_CLASSES = ((0.0, "very_low"), (0.2, "low"), (0.4, "medium"), (0.6, "high"),
                     (0.8, "very_high"))  # fmt: skip
LAND_BANDS_M = (-1e9, 0.0, 200.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0, 5000.0, 1e9)
DEPTH_BANDS_M = (0.0, 200.0, 1000.0, 3000.0, 5000.0, 7000.0, 1e9)

#: per-hex columns of the fertility table: (CSV column, project layer, format)
FERTILITY_COLUMNS = (
    ("fertility_potential", "soil_fertility_potential", "{:.4f}"),
    ("nutrient_index", "soil_nutrient_supply_index", "{:.4f}"),
    ("water_index", "soil_water_supply_index", "{:.4f}"),
    ("rooting_index", "soil_rooting_index", "{:.4f}"),
    ("oxic_fraction", "soil_oxic_fraction", "{:.4f}"),
    ("erosion_risk", "soil_erosion_risk", "{:.4f}"),
    ("ph", "soil_ph", "{:.3f}"),
    ("soc_kg_m2", "soil_soc_kg_m2", "{:.4g}"),
    ("nitrate_N_kg_m2", "soil_nitrate_N_kg_m2", "{:.4g}"),
    ("ammonium_N_kg_m2", "soil_ammonium_N_kg_m2", "{:.4g}"),
    ("P_labile_kg_m2", "soil_P_labile_kg_m2", "{:.4g}"),
    ("K_exchange_kg_m2", "soil_K_exchange_kg_m2", "{:.4g}"),
    ("cec_cmolc_kg", "soil_cec_cmolc_kg", "{:.4g}"),
    ("base_saturation", "soil_base_saturation_frac", "{:.4f}"),
    ("salinity_ec_ds_m", "soil_salinity_ec_ds_m", "{:.4g}"),
    ("esp_pct", "soil_esp_pct", "{:.4g}"),
    ("soil_age_yr", "soil_age_yr", "{:.4g}"),
)

ELEVATION_COLUMNS = (
    ("pre_erosion_m", "pre_erosion_elevation_m"),
    ("erosion_change_m", "v4_delta_elevation_m"),
    ("slope_m_per_km", "slope_m_per_km"),
    ("local_relief_m", "local_relief_m"),
    ("water_depth_m", "water_depth_m"),
    ("sediment_thickness_m", "sediment_thickness_m"),
)


#: upper limit of the soil age model (pipeline_v52._soil_age)
SOIL_AGE_CAP_YR = 4.0e6


def _ph_control_name(phc, rr, cc, names):
    if phc is None:
        return ""
    k = int(phc[rr, cc])
    return names[k] if 0 <= k < len(names) else ""


def _layer(project, name):
    try:
        a = project.layer(name)
    except Exception:  # noqa: BLE001 - a missing layer is an empty column, not an error
        return None
    a = np.asarray(a)
    return a if a.ndim == 2 else None


def _manifest(project, kind, files, units, extra=None) -> dict:
    from .version import GENERATOR_VERSION, PRODUCT_VERSION, SCHEMA_VERSION

    cfg = project.config
    return {
        "kind": kind,
        "product_version": PRODUCT_VERSION,
        "generator_version": GENERATOR_VERSION,
        "schema_version": SCHEMA_VERSION,
        "seed": cfg.seed,
        "size_hexes": [int(cfg.width), int(cfg.height)],
        "hex_spacing_km": float(project.layout.spacing_km),
        "hex_area_km2": round(float(project.layout.hex_area_km2), 3),
        "crs": CRS_NOTE,
        "units": units,
        "files": [Path(f).name for f in files],
        **(extra or {}),
    }


def _write(path: Path, obj) -> str:
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return str(path)


def _stats(v: np.ndarray) -> dict:
    v = v[np.isfinite(v)]
    if not v.size:
        return {"n": 0}
    q = np.percentile(v, [5, 25, 50, 75, 95])
    return {"n": int(v.size), "mean": round(float(v.mean()), 4), "min": round(float(v.min()), 4),
            "p05": round(float(q[0]), 4), "p25": round(float(q[1]), 4),
            "p50": round(float(q[2]), 4), "p75": round(float(q[3]), 4),
            "p95": round(float(q[4]), 4), "max": round(float(v.max()), 4)}  # fmt: skip


def _biome_names(project):
    dom = _layer(project, "dominant_land_biome")
    if dom is None:
        return None, None
    from .biomes.registry import BIOMES

    return dom, [b.id for b in BIOMES]


def _sea_rel(project, z):
    hydro = getattr(project, "hydro", None)
    sea = float(hydro.sea_level_m) if hydro is not None else 0.0
    return np.asarray(z, np.float64) - sea, sea


# -- fertility -----------------------------------------------------------------------------------
def fertility_class(v: np.ndarray) -> np.ndarray:
    """Index into ``FERTILITY_CLASSES`` (-1 where no soil)."""
    edges = np.array([lo for lo, _n in FERTILITY_CLASSES[1:]])
    out = np.digitize(np.nan_to_num(v, nan=-1.0), edges)
    return np.where(np.isfinite(v), out, -1)


def export_fertility(project, out_dir) -> list[str]:
    """Soil fertility of every hex with soil (CSV), a summary by class, limiting factor, biome
    and landmass (JSON), the dense soil fields (NPZ) and a manifest."""
    r = getattr(project, "resources", None)
    if r is None:
        raise ValueError("no v5.2 soil fertility in this project")
    from .pipeline_v52 import RESOURCE_LAYER_SPECS, STORED_PROFILES
    from .resources.soil import FACTORS

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lay = project.layout
    pot = np.asarray(r.layers["soil_fertility_potential"], np.float64)
    soil = np.isfinite(pot)
    rows, cols = np.nonzero(soil)
    cx, cy = lay.centers()
    z = _layer(project, "elevation_m")
    zr = _sea_rel(project, z)[0] if z is not None else None
    lim = np.asarray(r.layers.get("soil_limiting_factor", np.zeros(pot.shape, np.uint8)))
    dom, bnames = _biome_names(project)
    bname = (lambda b: bnames[b] if b < len(bnames) else str(b)) if dom is not None else None
    lid = _layer(project, "landmass_id")
    cls = fertility_class(pot)
    from .resources.soil import PH_CONTROL_NAMES

    phc = r.layers.get("soil_ph_control")
    phc = None if phc is None else np.asarray(phc)
    cols_spec = [(c, np.asarray(r.layers[k], np.float64), f) for c, k, f in FERTILITY_COLUMNS
                 if k in r.layers]  # fmt: skip
    suits = [(f"suitability_{p}", np.asarray(r.layers[f"suitability_{p}"], np.float64))
             for p in STORED_PROFILES
             if f"suitability_{p}" in r.layers and p != "native_generic"]  # fmt: skip

    files = []
    p = out / "fertility_hexes.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        head = ["col", "row", "x_km", "y_km", "elevation_m", "landmass_id", "biome",
                "fertility_class", "limiting_factor", "ph_control"]  # fmt: skip
        w.writerow(head + [c for c, _a, _f in cols_spec] + [n for n, _a in suits])
        for rr, cc in zip(rows.tolist(), cols.tolist(), strict=True):
            k = int(lim[rr, cc])
            row = [cc, rr, f"{cx[rr, cc]:.3f}", f"{cy[rr, cc]:.3f}",
                   "" if zr is None else f"{zr[rr, cc]:.1f}",
                   "" if lid is None else int(lid[rr, cc]),
                   "" if dom is None else bname(int(dom[rr, cc])),
                   FERTILITY_CLASSES[int(cls[rr, cc])][1],
                   FACTORS[k] if 0 <= k < len(FACTORS) else "",
                   _ph_control_name(phc, rr, cc, PH_CONTROL_NAMES)]  # fmt: skip
            for _c, a, f in cols_spec:
                v = a[rr, cc]
                row.append(f.format(v) if np.isfinite(v) else "")
            for _n, a in suits:
                v = a[rr, cc]
                row.append(f"{v:.4f}" if np.isfinite(v) else "")
            w.writerow(row)
    files.append(str(p))

    area = float(lay.hex_area_km2)
    summ = {"soil_hexes": int(soil.sum()), "soil_area_km2": round(float(soil.sum()) * area, 1)}
    summ["by_class"] = {
        name: {"hexes": int((cls == i).sum()), "area_km2": round(float((cls == i).sum()) * area, 1),
               "share": round(float((cls == i).sum()) / max(int(soil.sum()), 1), 4)}
        for i, (_lo, name) in enumerate(FERTILITY_CLASSES)
    }  # fmt: skip
    summ["limiting_factor_share"] = {
        f: round(float(((lim == i) & soil).sum()) / max(int(soil.sum()), 1), 4)
        for i, f in enumerate(FACTORS)
    }
    if phc is not None:
        # what sets the pH: pH 8.3 on bare calcareous ground is the calcite - air CO2
        # equilibrium, not a clip (TG2-SOIL-02)
        summ["ph_control_share"] = {
            n: round(float(((phc == i) & soil).sum()) / max(int(soil.sum()), 1), 4)
            for i, n in enumerate(PH_CONTROL_NAMES)
        }
    if "soil_age_yr" in r.layers:
        age = np.asarray(r.layers["soil_age_yr"], np.float64)
        capped = soil & (age >= SOIL_AGE_CAP_YR * (1.0 - 1e-6))
        summ["soil_age_at_model_cap"] = {
            "cap_yr": SOIL_AGE_CAP_YR,
            "hexes": int(capped.sum()),
            "share": round(float(capped.sum()) / max(int(soil.sum()), 1), 4),
            "meaning": "regolith residence time (depth / erosion rate) of 4 Myr or more: the "
            "soil is taken as at steady state, its true age is not resolved",
        }
    summ["fields"] = {c: _stats(a[soil]) for c, a, _f in cols_spec}
    summ["suitability"] = {n: _stats(a[soil]) for n, a in suits}
    if dom is not None:
        by = {}
        for b in np.unique(dom[soil]):
            m = soil & (dom == b)
            by[bname(int(b))] = {"hexes": int(m.sum()),
                                 "fertility_mean": round(float(pot[m].mean()), 4)}  # fmt: skip
        summ["by_biome"] = dict(sorted(by.items(), key=lambda kv: -kv[1]["hexes"]))
    if lid is not None:
        by = {}
        for k in np.unique(lid[soil]):
            m = soil & (lid == k)
            if m.sum() >= 20:
                by[str(int(k))] = {"hexes": int(m.sum()),
                                   "fertility_mean": round(float(pot[m].mean()), 4),
                                   "high_share": round(float((cls[m] >= 3).mean()), 4)}  # fmt: skip
        summ["by_landmass"] = dict(sorted(by.items(), key=lambda kv: -kv[1]["hexes"]))
    budget = (r.summary or {}).get("element_budget_over_soil_age")
    if budget:
        summ["element_budget_over_soil_age"] = budget
    files.append(_write(out / "fertility_summary.json", summ))

    p = out / "fertility_fields.npz"
    dense = {k: v for k, v in r.layers.items() if k.startswith(("soil_", "suitability_"))}
    np.savez_compressed(p, **dense)
    files.append(str(p))

    units = {k: {"unit": RESOURCE_LAYER_SPECS[k][0], "meaning": RESOURCE_LAYER_SPECS[k][1]}
             for k in dense if k in RESOURCE_LAYER_SPECS}  # fmt: skip
    files.append(_write(out / "fertility_manifest.json", _manifest(
        project, "soil_fertility", files + ["fertility_manifest.json"], units,
        {"classes": {n: f">= {lo}" for lo, n in FERTILITY_CLASSES},
         "limiting_factors": list(FACTORS),
         "algorithm_version": (r.summary or {}).get("algorithm_version"),
         "note": "natural (edaphic) potential of the native soil, not a crop yield"})))  # fmt: skip
    return files


# -- elevations ----------------------------------------------------------------------------------
def _datum_change(project) -> float:
    """Re-levelling of the sea surface by the TG2 erosion (``keep_land_fraction``): the
    rock moved by this much relative to the sea surface, everywhere (TG2-16)."""
    hydro = getattr(project, "hydro", None)
    b = getattr(hydro, "budget", None) or {}
    return -float(b.get("tg2_sea_level_shift_m", 0.0) or 0.0)


def _change_components(project, cols: dict) -> list:
    """Split of ``erosion_change_m`` into datum, erosion, deposition, canyons / fans and
    the rest; the components add up to the total."""
    tot = cols.get("erosion_change_m")
    if tot is None:
        return []
    datum = _datum_change(project)
    phys = tot - datum
    ero = _layer(project, "v4_erosion_m")
    dep = _layer(project, "v4_deposition_m")
    ero = np.zeros_like(tot) if ero is None else np.nan_to_num(ero.astype(np.float64))
    dep = np.zeros_like(tot) if dep is None else np.nan_to_num(dep.astype(np.float64))
    fan = _layer(project, "canyon_fan_delta_m")
    fan = np.zeros_like(tot) if fan is None else np.nan_to_num(fan.astype(np.float64))
    other = phys - dep + ero - fan
    return [("datum_change_m", np.full_like(tot, datum)), ("physical_change_m", phys),
            ("eroded_m", ero), ("deposited_m", dep), ("canyon_fan_m", fan),
            ("other_change_m", other)]  # fmt: skip


def _change_summary(project, cols: dict, land, ocean) -> dict:
    if "physical_change_m" not in cols:
        return {}
    out = {"datum_change_m": round(_datum_change(project), 3),
           "note": "erosion_change_m = datum_change_m + physical_change_m; physical_change_m "
                   "= deposited_m - eroded_m + canyon_fan_m + other_change_m"}  # fmt: skip
    for name, m in (("land", land), ("ocean", ocean)):
        if m.any():
            out[name] = {k: round(float(np.nanmean(cols[k][m])), 3)
                         for k in ("physical_change_m", "eroded_m", "deposited_m",
                                   "canyon_fan_m", "other_change_m")}  # fmt: skip
    parts = cols["datum_change_m"] + cols["physical_change_m"]
    out["max_abs_sum_error_m"] = float(np.nanmax(np.abs(parts - cols["erosion_change_m"])))
    return out


def _peak_from_title(title: str):
    import re

    m = re.search(r"\(([\d\s\u00a0−-]+)\s*м\)", title or "")
    if not m:
        return None
    try:
        return float(m.group(1).replace("\u00a0", "").replace(" ", "").replace("−", "-"))
    except ValueError:
        return None


def export_elevation(project, out_dir) -> list[str]:
    """Height or depth of every hex (CSV), hypsometry, extremes, named summits and the terrain
    audit (JSON), the dense height fields (NPZ) and a manifest."""
    z_abs = _layer(project, "elevation_m")
    if z_abs is None:
        raise ValueError("no elevation in this project")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lay = project.layout
    z, sea = _sea_rel(project, z_abs)
    land = _layer(project, "land_mask")
    land = (z > 0.0) if land is None else land.astype(bool)
    ocean = _layer(project, "ocean_mask")
    ocean = ~land if ocean is None else ocean.astype(bool)
    # standing inland water: the hexes the water actually covers (depth > 0); a lake id on a
    # dry floor (old projects) is not a lake hex (TG2-13)
    lake = _layer(project, "inland_water_mask")
    if lake is None:
        lake = _layer(project, "lake_id")
        lake = np.zeros(z.shape, bool) if lake is None else lake >= 0
    lake = lake.astype(bool) & land
    playa = _layer(project, "playa_mask")
    playa = np.zeros(z.shape, bool) if playa is None else playa.astype(bool) & land & ~lake
    cx, cy = lay.centers()
    extra = [(c, _layer(project, k)) for c, k in ELEVATION_COLUMNS]
    extra = [(c, np.asarray(a, np.float64) - (sea if c == "pre_erosion_m" else 0.0))
             for c, a in extra if a is not None]  # fmt: skip
    extra += _change_components(project, dict(extra))
    lid = _layer(project, "landmass_id")

    files = []
    p = out / "elevation_hexes.csv"
    wet = np.where(ocean, "ocean", "inland_water")
    surface = np.where(land, np.where(lake, "lake", "land"), wet)
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["col", "row", "x_km", "y_km", "elevation_m", "surface", "dry_lake_bed",
                    "landmass_id"] + [c for c, _a in extra])  # fmt: skip
        h, wd = z.shape
        for rr in range(h):
            for cc in range(wd):
                row = [cc, rr, f"{cx[rr, cc]:.3f}", f"{cy[rr, cc]:.3f}", f"{z[rr, cc]:.1f}",
                       surface[rr, cc], int(playa[rr, cc]),
                       "" if lid is None else int(lid[rr, cc])]  # fmt: skip
                for _c, a in extra:
                    v = a[rr, cc]
                    row.append(f"{v:.2f}" if np.isfinite(v) else "")
                w.writerow(row)
    files.append(str(p))

    area = float(lay.hex_area_km2)
    zl, zo = z[land], -z[ocean]
    n_all = max(z.size, 1)
    summ = {"sea_level_datum_m": round(sea, 2),
            # non-ocean share (dry land + inland water); kept under its old name
            "land_share": round(float(land.mean()), 4),
            "shares": {"non_ocean": round(float(land.sum() / n_all), 6),
                       "dry_land": round(float((land & ~lake).sum() / n_all), 6),
                       "inland_water": round(float(lake.sum() / n_all), 6),
                       "dry_lake_bed": round(float(playa.sum() / n_all), 6),
                       "ocean": round(float(ocean.sum() / n_all), 6),
                       "dry_land_below_sea_level": round(
                           float((land & ~lake & (z < 0)).sum() / n_all), 6)},
            "land": _stats(zl), "ocean_depth": _stats(zo)}  # fmt: skip
    ice = _layer(project, "glacier_fraction")
    if ice is not None:
        summ["shares"]["ice_covered_equivalent"] = round(float(np.nansum(ice) / n_all), 6)
    summ["height_change"] = _change_summary(project, dict(extra), land, ocean)
    hl = np.histogram(zl, bins=LAND_BANDS_M)[0]
    summ["land_bands_m"] = [
        {"from": None if lo < -1e8 else lo, "to": None if hi > 1e8 else hi,
         "hexes": int(n), "area_km2": round(n * area, 1), "share": round(n / max(zl.size, 1), 4)}
        for lo, hi, n in zip(LAND_BANDS_M[:-1], LAND_BANDS_M[1:], hl, strict=True)
    ]  # fmt: skip
    ho = np.histogram(zo, bins=DEPTH_BANDS_M)[0]
    summ["ocean_depth_bands_m"] = [
        {"from": lo, "to": None if hi > 1e8 else hi, "hexes": int(n),
         "area_km2": round(n * area, 1), "share": round(n / max(zo.size, 1), 4)}
        for lo, hi, n in zip(DEPTH_BANDS_M[:-1], DEPTH_BANDS_M[1:], ho, strict=True)
    ]  # fmt: skip

    def top(mask, sign, k=10):
        idx = np.flatnonzero(mask.ravel())
        if not idx.size:
            return []
        vals = sign * z.ravel()[idx]
        order = idx[np.argsort(-vals, kind="stable")[:k]]
        return [{"col": int(i % z.shape[1]), "row": int(i // z.shape[1]),
                 "elevation_m": round(float(z.ravel()[i]), 1)} for i in order]  # fmt: skip

    summ["highest"] = top(land, 1.0)
    summ["deepest"] = top(ocean, -1.0)
    try:
        from .toponymy.places import point_names

        named = point_names(project)
        peaks = []
        for i, (title, typ) in named.items():
            peaks.append({"col": int(i % z.shape[1]), "row": int(i // z.shape[1]),
                          "name": title, "type": typ,
                          "elevation_m": round(float(z.ravel()[int(i)]), 1),
                          "peak_elevation_m": _peak_from_title(title)})  # fmt: skip
        summ["named_points"] = sorted(peaks, key=lambda d: -d["elevation_m"])
    except Exception:  # noqa: BLE001 - names are an extra, never a reason to fail the export
        summ["named_points"] = []
    if getattr(project, "hydro", None) is not None:
        from .terrain_audit import audit

        summ["terrain_audit"] = audit(project)
    files.append(_write(out / "elevation_summary.json", summ))

    p = out / "elevation_fields.npz"
    fields = {"elevation_m": z.astype(np.float32), "land_mask": land, "ocean_mask": ocean,
              "dry_land_mask": land & ~lake, "inland_water_mask": lake,
              "dry_lake_bed_mask": playa}  # fmt: skip
    for c, a in extra:
        fields[c] = a.astype(np.float32)
    np.savez_compressed(p, **fields)
    files.append(str(p))

    units = {"elevation_m": "m above (+) or below (-) the sea surface",
             "pre_erosion_m": "m, surface before the erosion stage, relative to the sea surface",
             "erosion_change_m": "m, after minus before the erosion stage",
             "slope_m_per_km": "m/km, steepest slope to a neighbouring hex",
             "local_relief_m": "m, height range inside the hex",
             "water_depth_m": "m, water surface minus solid surface (0 on dry land)",
             "sediment_thickness_m": "m of loose sediment",
             "datum_change_m": "m, part of erosion_change_m that is the re-levelled sea "
                               "surface (the same for every hex; not erosion)",
             "physical_change_m": "m, erosion_change_m without datum_change_m",
             "eroded_m": "m of rock and sediment removed (>= 0)",
             "deposited_m": "m of sediment deposited (>= 0)",
             "canyon_fan_m": "m, submarine canyon incision / fan deposition (sea hexes)",
             "other_change_m": "m, physical_change_m - deposited_m + eroded_m - canyon_fan_m: "
                               "tectonic uplift and rebound during erosion, sub-hex "
                               "smoothing of closed depressions",
             "surface": "land (dry) / lake (standing inland water, depth > 0) / ocean / "
                        "inland_water (below-sea water outside the world ocean)",
             "dry_lake_bed": "1 = floor of a closed basin left dry by the evaporation "
                             "balance (playa / seasonal pan); surface stays land",
             "land_mask": "non-ocean: dry land and inland water together"}  # fmt: skip
    files.append(_write(out / "elevation_manifest.json", _manifest(
        project, "elevation", files + ["elevation_manifest.json"], units,
        {"datum": "heights are relative to the sea surface; sea_level_datum_m is that surface "
                  "in the model's own datum"})))  # fmt: skip
    return files


# -- glaciers (unified cryosphere) --------------------------------------------------------------
#: per-hex columns of the glacier table: (CSV column, canonical layer, format, unit / meaning)
CRYO_COLUMNS = (
    ("body_fraction", "cryo_body_fraction_cell", "{:.4f}", "share of the cell under the ice body"),
    ("standalone_firn_fraction", "cryo_standalone_firn_fraction_cell", "{:.4f}",
     "share of the cell under firn outside the body"),
    ("relic_firn_fraction", "cryo_relic_firn_fraction_cell", "{:.4f}",
     "share of the cell under relic firn (no accumulation)"),
    ("perennial_snow_fraction", "cryo_perennial_snow_fraction_cell", "{:.4f}",
     "share of the cell under perennial snow (firn lighter than 550 kg/m3)"),
    ("bare_ice_fraction", "cryo_bare_ice_fraction_cell", "{:.4f}",
     "share of the cell where glacier ice is bare (ablation zone)"),
    ("firn_on_glacier_fraction", "cryo_firn_on_glacier_fraction_cell", "{:.4f}",
     "share of the cell where the body carries firn (accumulation zone)"),
    ("body_thickness_m", "cryo_body_thickness_on_body_m", "{:.2f}",
     "m, geometric thickness on the body (ice + firn), surface - bed"),
    ("dense_ice_thickness_m", "cryo_dense_ice_thickness_on_body_m", "{:.2f}",
     "m, dense ice only, on the body"),
    ("ice_equivalent_thickness_m", "cryo_ice_equivalent_thickness_on_body_m", "{:.2f}",
     "m of ice equivalent (ice + firn mass / 917 kg/m3), on the body"),
    ("ice_surface_m", "cryo_ice_surface_elevation_m", "{:.1f}",
     "m above sea level, surface of the body"),
    ("bed_under_body_m", "cryo_bed_under_body_m", "{:.1f}",
     "m above sea level, bed under the body"),
    ("ice_mass_kg", "cryo_ice_mass_kg", "{:.6g}", "kg of dense ice in the cell"),
    ("firn_on_body_kg", "cryo_firn_on_body_kg", "{:.6g}", "kg of firn on the body"),
    ("standalone_firn_kg", "cryo_standalone_firn_kg", "{:.6g}",
     "kg of firn and perennial snow outside the body"),
    ("firn_unknown_area_kg", "cryo_firn_unknown_area_kg", "{:.4g}",
     "kg of thin relic firn whose area is below the detection floor (kept in the budget)"),
    ("firn_density_kg_m3", "cryo_firn_density_kg_m3", "{:.1f}",
     "kg/m3, mean firn density (Herron-Langway)"),
    ("smb_kg_m2_yr", "cryo_smb_kg_m2_yr", "{:.2f}",
     "kg/m2/yr of the cell, surface mass balance of the body"),
    ("body_smb_mm_yr", "cryo_body_smb_mm_yr", "{:.1f}",
     "mm w.e./yr on the body: snowfall - melt - sublimation"),
    ("body_snowfall_mm_yr", "cryo_body_snowfall_mm_yr", "{:.1f}", "mm w.e./yr on the body"),
    ("body_melt_mm_yr", "cryo_body_melt_mm_yr", "{:.1f}", "mm w.e./yr on the body"),
    ("body_sublimation_mm_yr", "cryo_body_sublimation_mm_yr", "{:.1f}",
     "mm w.e./yr on the body"),
    ("bare_balance_mm_yr", "cryo_bare_balance_mm_yr", "{:.1f}",
     "mm w.e./yr a bare (ice-free) surface of the hex would gain (> 0) or lose"),
    ("flux_div_kg_m2_yr", "cryo_flux_div_kg_m2_yr", "{:.2f}",
     "kg/m2/yr of the cell, net ice inflow by flow (> 0 feeds a tongue)"),
    ("calving_sea_kg_yr", "cryo_calving_sea_kg_yr", "{:.4g}", "kg/yr calved into the sea"),
    ("velocity_m_yr", "ice_velocity_m_yr", "{:.2f}", "m/yr, depth-mean SIA flow speed"),
    ("handoff_accumulation_kg_yr", "cryo_handoff_accumulation_kg_yr", "{:.4g}",
     "kg/yr snow accumulated on firn and body, present-epoch window (water coupling)"),
    ("handoff_melt_kg_yr", "cryo_handoff_melt_kg_yr", "{:.4g}",
     "kg/yr firn + ice melt leaving as liquid water, present-epoch window"),
    ("handoff_sublimation_kg_yr", "cryo_handoff_sublimation_kg_yr", "{:.4g}",
     "kg/yr firn + ice sublimation to the air, present-epoch window"),
    ("handoff_calving_kg_yr", "cryo_handoff_calving_receiver_kg_yr", "{:.4g}",
     "kg/yr calving into sea and lakes, present-epoch window"),
)  # fmt: skip


def export_cryosphere(project, out_dir) -> list[str]:
    """Glaciers, firn and perennial snow of every hex that holds any (CSV), the ice bodies
    (CSV), a summary with the solver statuses, mass by reservoir, form and state class, the
    spin-up mass budget, the water-coupling flux handoff and the window-edge contract (JSON),
    the dense canonical fields (NPZ) and a manifest. Reads the one canonical cryosphere
    revision; a world built before the unification is refused."""
    from .cryo import stage as CS
    from .cryo import views as CV
    from .cryo.handoff import ensure as _ensure_handoff

    _ensure_handoff(project)  # K5: the flux handoff is computed on this request

    C, s = CS.canonical(project)
    if C is None:
        raise ValueError("no unified cryosphere in this project (legacy world)")
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    lay = project.layout
    shape = (lay.height, lay.width)

    def lay2(name, dtype=np.float64):
        if name not in C:
            return None
        a = np.asarray(C[name])
        return a.astype(dtype) if a.shape == shape else None

    f = np.nan_to_num(lay2("cryo_body_fraction_cell"))
    mass = sum(np.nan_to_num(lay2(k)) for k in
               ("cryo_ice_mass_kg", "cryo_firn_on_body_kg", "cryo_standalone_firn_kg",
                "cryo_firn_unknown_area_kg") if lay2(k) is not None)  # fmt: skip
    snow = np.nan_to_num(lay2("cryo_perennial_snow_fraction_cell"))
    any_cryo = (f > 0) | (mass > 0) | (snow > 0)
    rows, cols = np.nonzero(any_cryo)
    cx, cy = lay.centers()
    z = _layer(project, "elevation_m")
    zr = _sea_rel(project, z)[0] if z is not None else None
    ice_id = lay2("cryo_ice_id", np.int64)
    form = lay2("cryo_ice_form", np.int64)
    state = lay2("cryo_state_class", np.int64)
    name = lambda names, a, rr, cc: (names[int(a[rr, cc])] if a is not None  # noqa: E731
                                     and 0 <= int(a[rr, cc]) < len(names) else "")  # fmt: skip
    spec = [(c, lay2(k), fmt) for c, k, fmt, _u in CRYO_COLUMNS if lay2(k) is not None]

    files = []
    p = out / "glaciers_hexes.csv"
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["col", "row", "x_km", "y_km", "elevation_m", "ice_id", "ice_form",
                    "state_class"] + [c for c, _a, _f in spec])  # fmt: skip
        for rr, cc in zip(rows.tolist(), cols.tolist(), strict=True):
            row = [cc, rr, f"{cx[rr, cc]:.3f}", f"{cy[rr, cc]:.3f}",
                   "" if zr is None else f"{zr[rr, cc]:.1f}",
                   "" if ice_id is None or ice_id[rr, cc] < 0 else int(ice_id[rr, cc]),
                   name(CV.FORMS, form, rr, cc), name(CV.STATE_CLASSES, state, rr, cc)]  # fmt: skip
            for _c, a, fmt in spec:
                v = a[rr, cc]
                row.append(fmt.format(v) if np.isfinite(v) else "")
            w.writerow(row)
    files.append(str(p))

    # bodies: the published table (ids = rank of the area), with the cell extent from the map
    table = [dict(b) for b in s.get("body_table") or []]
    if ice_id is not None:
        for b in table:
            m = ice_id == int(b["id"])
            if m.any():
                rr, cc = np.nonzero(m)
                b.update(col_min=int(cc.min()), col_max=int(cc.max()), row_min=int(rr.min()),
                         row_max=int(rr.max()), x_km=round(float(cx[m].mean()), 3),
                         y_km=round(float(cy[m].mean()), 3))  # fmt: skip
    p = out / "glaciers_bodies.csv"
    keys = ["id", "form", "morphology", "area_km2", "cells", "mass_kg", "detectable",
            "h_max_on_body_m", "bed_mean_m", "bed_relief_m", "burial_ratio", "x_km", "y_km",
            "col_min", "col_max", "row_min", "row_max"]  # fmt: skip
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, extrasaction="ignore")
        w.writeheader()
        for b in table:
            w.writerow({k: (f"{v:.6g}" if isinstance(v, float) else v) for k, v in b.items()})
    files.append(str(p))

    area = np.nan_to_num(lay2("cryo_cell_area_m2")) if lay2("cryo_cell_area_m2") is not None \
        else np.full(shape, float(lay.hex_area_km2) * 1e6)  # fmt: skip
    tot = lambda k: float(np.nan_to_num(lay2(k)).sum()) if lay2(k) is not None else None  # noqa: E731
    km2 = lambda frac: round(float((np.nan_to_num(frac) * area).sum()) / 1e6, 1)  # noqa: E731
    summ = {
        "revision": s.get("revision"),
        "owner": s.get("owner"),
        "status": s.get("status"),
        "statuses": s.get("statuses"),
        "spinup_years": s.get("years"),
        "solver": s.get("solver"),
        "hexes_with_cryosphere": int(any_cryo.sum()),
        "reservoirs": {
            "dense_ice_kg": tot("cryo_ice_mass_kg"),
            "firn_on_body_kg": tot("cryo_firn_on_body_kg"),
            "standalone_firn_kg": tot("cryo_standalone_firn_kg"),
            "firn_unknown_area_kg": tot("cryo_firn_unknown_area_kg"),
            "body_area_km2": km2(f),
            "standalone_firn_area_km2": km2(lay2("cryo_standalone_firn_fraction_cell")),
            "relic_firn_area_km2": km2(lay2("cryo_relic_firn_fraction_cell")),
            "perennial_snow_area_km2": km2(snow),
        },
        "bodies": s.get("bodies"),
        "detectable_bodies": s.get("detectable_bodies"),
        "largest_bodies": s.get("largest_bodies"),
    }
    if form is not None:
        summ["by_form"] = {
            n: {"hexes": int(((form == i) & (f > 0)).sum()),
                "body_area_km2": km2(np.where(form == i, f, 0.0)),
                "ice_mass_kg": float(np.nan_to_num(lay2("cryo_ice_mass_kg"))[form == i].sum())}
            for i, n in enumerate(CV.FORMS) if i > 0 and ((form == i) & (f > 0)).any()
        }  # fmt: skip
    if state is not None:
        summ["by_state_class"] = {n: int((state == i).sum())
                                  for i, n in enumerate(CV.STATE_CLASSES) if i > 0}  # fmt: skip
    th = lay2("cryo_body_thickness_on_body_m")
    if th is not None:
        summ["body_thickness_m"] = _stats(np.where(f > 0, th, np.nan).ravel())
    if zr is not None:
        on = f > 0
        summ["body_elevation_m"] = _stats(np.where(on, zr, np.nan).ravel())
    ledger = s.get("ledger") or {}
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)  # noqa: E731
    summ["spinup_mass_budget_kg"] = {k: v for k, v in ledger.items() if num(v)}
    ho = dict(s.get("flux_handoff") or {})
    summ["flux_handoff"] = ho
    summ["water_coupling_ready"] = bool(ho.get("ready_for_water_coupling", False))
    summ["water_coupling_gate"] = ho.get("gate_reasons", [])
    summ["window_edge"] = s.get("window_edge")
    summ["lapse_rate_k_per_m"] = s.get("lapse_rate_k_per_m")
    summ["model"] = {k: s.get(k) for k in ("quality", "refreezing", "wind_drift",
                                            "floating_ice", "lakes", "boundary",
                                            "sublimation_scheme")}  # fmt: skip
    files.append(_write(out / "glaciers_summary.json", summ))

    p = out / "glaciers_fields.npz"
    dense = {k: np.asarray(v) for k, v in C.items()
             if (k.startswith("cryo_") or k == "ice_velocity_m_yr")
             and np.asarray(v).shape == shape}  # fmt: skip
    np.savez_compressed(p, **dense)
    files.append(str(p))

    units = {lk: {"column": c, "unit": u} for c, lk, _f, u in CRYO_COLUMNS if lk in dense}
    units.update({
        "ice_id": "id of the ice body (rank of its area, 0 = largest); empty = no body",
        "ice_form": "form of the body: " + ", ".join(CV.FORMS[1:]),
        "state_class": "state of the hex: " + ", ".join(CV.STATE_CLASSES[1:]),
        "elevation_m": "m relative to the sea surface (hex mean bare surface)",
    })  # fmt: skip
    files.append(_write(out / "glaciers_manifest.json", _manifest(
        project, "cryosphere", files + ["glaciers_manifest.json"], units,
        {"cryosphere_revision": s.get("revision"), "owner": s.get("owner"),
         "datum": "ice surface and bed are metres above sea level",
         "note": "rows: every hex with an ice body, firn or perennial snow; fractions are of "
                 "the full cell; thicknesses are on the body (divide by nothing), masses per "
                 "cell. PHYSICS_CALIBRATED is false: the cryosphere is not calibrated "
                 "against Earth"})))  # fmt: skip
    return files
