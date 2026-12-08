"""GWC-C impact study: compare the variants of tools/gwc_c/impact_run.py with the baseline A.

Usage: python tools/gwc_c/impact_compare.py RUNS_DIR OUT_DIR WORLD [WORLD ...]

Writes into OUT_DIR:
* ``summary.csv`` — per world and variant the scalar indicators (water, rivers, lakes,
  glaciers, biomes, soils, life) and their change against A;
* ``biome_shares.csv`` — the share of every biome on land, per variant, and the change in
  percentage points;
* ``koppen_shares.csv`` — the same for the Köppen zones;
* ``biome_transitions.csv`` — A -> variant biome changes (hex counts, top pairs);
* ``field_changes.csv`` — per key layer: means, mean absolute change, share of hexes changed
  by more than 10 %, correlation;
* ``maps/WORLD_*.png`` — precipitation ratio, runoff ratio, biome change, biome maps.
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hexworld.biomes.registry import BIOMES  # noqa: E402
from hexworld.pipeline_v50 import KOPPEN  # noqa: E402

VARIANTS = ("A", "N", "B1", "B2", "B", "C", "D")
VARIANT_RU = {
    "A": "текущий генератор",
    "B": "орография без создания воды + нет ice_discharge",
    "C": "осадки из консервативной атмосферы 5.4",
    "D": "B + C (близко к плану GWC-C)",
    "N": "контроль: осадки x1.001 (+0.1 %)",
    "B1": "только орография без создания воды",
    "B2": "только без ice_discharge",
}
#: (container, layer, label, domain) — the key fields compared hex by hex
FIELDS = [
    ("hydro", "precipitation_mm_yr", "осадки, мм/год", "land"),
    ("hydro", "actual_evapotranspiration_mm_yr", "факт. испарение, мм/год", "land"),
    ("hydro", "runoff_mm_yr", "сток v4, мм/год", "land"),
    ("hydro", "discharge_m3_s", "расход рек, м3/с", "river"),
    ("hydro", "humidity_index", "индекс увлажнения P/PET", "land"),
    ("hydro", "snow_storage_mm", "запас снега, мм", "land"),
    ("hydro", "elevation_m", "высота после эрозии, м", "all"),
    ("hydro", "erosion_rate_m_ma", "скорость эрозии, м/млн лет", "land"),
    ("hydro", "sediment_thickness_m", "мощность осадков, м", "land"),
    ("env", "local_runoff_annual_mm", "сток v45, мм/год", "land"),
    ("env", "groundwater_recharge_annual_mm", "пополнение грунтовых вод, мм/год", "land"),
    ("env", "aridity_p_over_pet", "аридность P/PET (v45)", "land"),
    ("env", "dry_month_count", "сухих месяцев", "land"),
    ("env", "wetness_potential", "потенциал увлажнения", "land"),
    ("env", "waterlogging_months", "месяцев переувлажнения", "land"),
    ("env", "permafrost_potential", "потенциал мерзлоты", "land"),
    ("env", "annual_max_swe_mm", "макс. снегозапас, мм", "land"),
    ("biomes", "vegetation_fraction", "доля растительности", "land"),
    ("biomes", "tree_canopy_fraction", "сомкнутость крон", "land"),
    ("biomes", "lai_proxy", "LAI", "land"),
    ("biomes", "productivity_index", "индекс продуктивности", "land"),
    ("biomes", "glacier_fraction", "доля ледника", "land"),
    ("biomes", "bare_fraction", "доля голой поверхности", "land"),
    ("earth", "cryo_ice_mass_kg", "масса льда, кг", "land"),
    ("resources", "soil_fertility_potential", "плодородие", "land"),
    ("resources", "soil_soc_kg_m2", "органический углерод почвы, кг/м2", "land"),
    ("resources", "soil_water_supply_index", "водообеспеченность почвы", "land"),
    ("resources", "soil_salinity_ec_ds_m", "засоление EC, дСм/м", "land"),
    ("resources", "suitability_crop_wheat", "пригодность: пшеница", "land"),
    ("biosphere", "npp_gc_m2_yr", "NPP, гC/м2/год", "land"),
    ("biosphere", "total_richness", "биоразнообразие (виды)", "land"),
]


def layer(p, cont, key):
    c = getattr(p, cont, None)
    if c is None or not hasattr(c, "layers") or key not in c.layers:
        return None
    a = np.asarray(c.layers[key])
    if a.dtype.kind not in "fiub":
        return None
    return a.astype(np.float64)


def land_of(p):
    return np.asarray(p.hydro.layers["land_mask"], bool)


def g(d, *keys, default=None):
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return default
        d = d[k]
    return d


def scalars(p) -> dict:
    land = land_of(p)
    hs = p.hydro.summary or {}
    wb = hs.get("water_balance") or {}
    wc = hs.get("world_climate") or {}
    ice = g(p.earth.summary, "ice", default={}) if p.earth is not None else {}
    L = p.hydro.layers
    E = p.env.layers
    B = p.biomes.layers
    lakes = np.asarray(L["lake_id"]) >= 0
    river = np.asarray(L["river_mask"], bool)
    q = np.asarray(L["discharge_m3_s"], float)
    nl = max(int(land.sum()), 1)
    dom = np.asarray(B["dominant_biome"])
    fam = {}
    for code in np.unique(dom[land]):
        f = BIOMES[int(code)].family
        fam[f] = fam.get(f, 0) + int((dom[land] == code).sum())
    ar = np.asarray(E["aridity_p_over_pet"], float)[land]
    ar = ar[np.isfinite(ar)]
    out = {
        "land_hexes": int(land.sum()),
        "world_ocean_P_mm_yr": _world_p(p, True),
        "world_land_P_mm_yr": _world_p(p, False),
        "v4_scaled_ocean_P_mm_yr_before_coupling": g(wc, "ocean_mean_mm_yr"),
        "atm54_ocean_P_mm_yr": g(wc, "atmosphere", "ocean_mean_mm_yr"),
        "window_land_P_mm_yr": wb.get("precipitation_mm_yr"),
        "window_land_AET_mm_yr": wb.get("evapotranspiration_mm_yr"),
        "window_land_runoff_v4_mm_yr": wb.get("runoff_mm_yr"),
        "ice_discharge_mm_yr": wb.get("ice_discharge_mm_yr"),
        "deep_infiltration_mm_yr": wb.get("deep_infiltration_mm_yr"),
        "runoff_ratio": hs.get("runoff_ratio"),
        "v45_runoff_mm_yr": _m(E["local_runoff_annual_mm"], land),
        "v45_recharge_mm_yr": _m(E["groundwater_recharge_annual_mm"], land),
        "share_hyperarid_PPET_lt_0.05": float((ar < 0.05).mean()),
        "share_arid_PPET_0.05_0.2": float(((ar >= 0.05) & (ar < 0.2)).mean()),
        "share_semiarid_PPET_0.2_0.5": float(((ar >= 0.2) & (ar < 0.5)).mean()),
        "share_subhumid_PPET_0.5_0.65": float(((ar >= 0.5) & (ar < 0.65)).mean()),
        "share_humid_PPET_ge_0.65": float((ar >= 0.65).mean()),
        "river_hexes_share_of_land": float(river[land].mean()),
        "max_strahler": hs.get("max_strahler"),
        "max_discharge_m3_s": float(q.max()),
        "discharge_p90_on_rivers_m3_s": float(np.percentile(q[river], 90)) if river.any() else 0,
        "lake_hexes_share_of_land": float(lakes[land].mean()) if land.any() else 0.0,
        "lake_bodies": int(len(np.unique(np.asarray(L["lake_id"])[lakes]))),
        "closed_lakes": g(hs, "closed_lakes")
        if not isinstance(hs.get("closed_lakes"), dict)
        else len(hs["closed_lakes"]),
        "endorheic_share_of_land": hs.get("endorheic_share_of_land"),
        "mean_denudation_m_ma": hs.get("mean_denudation_m_ma"),
        "land_fraction_viewport": hs.get("land_fraction_viewport"),
        "cryo_status": ice.get("status"),
        "cryo_years": ice.get("years"),
        "ice_mass_Gt": (ice.get("ice_mass_kg") or 0.0) / 1e12,
        "ice_body_area_km2": ice.get("body_area_km2"),
        "ice_bodies": ice.get("bodies")
        if not isinstance(ice.get("bodies"), list)
        else len(ice["bodies"]),
        "glacier_share_of_land": _m(B["glacier_fraction"], land),
        "perennial_snow_share": _m(B["perennial_snow_fraction"], land),
        "permafrost_potential_mean": _m(E["permafrost_potential"], land),
        "vegetation_fraction_mean": _m(B["vegetation_fraction"], land),
        "tree_canopy_mean": _m(B["tree_canopy_fraction"], land),
        "bare_fraction_mean": _m(B["bare_fraction"], land),
        "biome_classes_on_land": int(len(np.unique(dom[land]))),
    }
    for f, c in sorted(fam.items()):
        out[f"biome_family_share_{f}"] = c / nl
    R = p.resources.layers if p.resources is not None else {}
    if "soil_fertility_potential" in R:
        out["soil_fertility_mean"] = float(
            np.nanmean(np.asarray(R["soil_fertility_potential"], float)[land])
        )
        out["soil_soc_mean_kg_m2"] = _m(R["soil_soc_kg_m2"], land)
        out["soil_salinity_mean_ds_m"] = float(
            np.nanmean(np.asarray(R["soil_salinity_ec_ds_m"], float)[land])
        )
    S = p.biosphere.layers if p.biosphere is not None else {}
    if "npp_gc_m2_yr" in S:
        npp = np.asarray(S["npp_gc_m2_yr"], float).reshape(-1)[land.ravel()]
        rich = np.asarray(S["total_richness"], float).reshape(-1)[land.ravel()]
        out["npp_mean_gc_m2_yr"] = float(npp.mean())
        out["richness_mean"] = float(rich.mean())
    return out


def _m(a, mask) -> float:
    return float(np.nanmean(np.asarray(a, float)[mask]))


def _world_p(p, ocean: bool):
    """Mean of the precipitation the world raster really carries (after any coupling)."""
    wc = (getattr(p, "cache", None) or {}).get("v4_climate", {}).get("world")
    if wc is None:
        return None
    pr = np.asarray(wc.precipitation, float)
    m = np.asarray(wc.sea, bool)
    m = m if ocean else ~m
    return float(pr[m].mean()) if m.any() else None


def shares(codes, land, names):
    c = np.asarray(codes)[land]
    n = max(c.size, 1)
    return {names(int(k)): float((c == k).sum()) / n for k in np.unique(c)}


def biome_name(i):
    return f"{BIOMES[i].id} ({BIOMES[i].ru})"


def koppen_name(i):
    return KOPPEN[i] if 0 <= i < len(KOPPEN) else str(i)


def main(runs: str, out: str, worlds: list[str]):
    out = Path(out)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    summary_rows, biome_rows, kop_rows, trans_rows, field_rows = [], [], [], [], []
    runinfo = {}
    for w in worlds:
        P = {}
        for v in VARIANTS:
            f = Path(runs) / f"{w}_{v}.pkl"
            if f.exists():
                with open(f, "rb") as fh:
                    P[v] = pickle.load(fh)
                rj = Path(runs) / f"{w}_{v}.run.json"
                if rj.exists():
                    runinfo[f"{w}_{v}"] = json.loads(rj.read_text())
        if "A" not in P:
            continue
        sc = {v: scalars(p) for v, p in P.items()}
        for key in sc["A"]:
            row = {"world": w, "indicator": key}
            a = sc["A"][key]
            for v in VARIANTS:
                val = sc.get(v, {}).get(key)
                row[v] = val
                if v != "A" and isinstance(a, (int, float)) and isinstance(val, (int, float)):
                    row[f"{v}_minus_A"] = val - a
                    row[f"{v}_rel_%"] = 100.0 * (val - a) / abs(a) if a else None
            summary_rows.append(row)
        landA = land_of(P["A"])
        # biome and Köppen shares
        for cont, key, rows, namef in (
            ("biomes", "dominant_biome", biome_rows, biome_name),
            ("biomes", "climate_zone_koppen", kop_rows, koppen_name),
        ):
            sh = {v: shares(getattr(p, cont).layers[key], land_of(p), namef) for v, p in P.items()}
            names = sorted(set().union(*[set(s) for s in sh.values()]))
            for nm in names:
                r = {"world": w, "class": nm}
                for v in VARIANTS:
                    r[f"{v}_%"] = 100.0 * sh.get(v, {}).get(nm, 0.0) if v in sh else None
                    if v != "A" and v in sh:
                        r[f"{v}_minus_A_pp"] = r[f"{v}_%"] - r["A_%"]
                rows.append(r)
        # transitions and field changes (same grid: the terrain differs only by erosion)
        bA = np.asarray(P["A"].biomes.layers["dominant_biome"])
        for v in VARIANTS[1:]:
            if v not in P:
                continue
            p = P[v]
            both = landA & land_of(p)
            bV = np.asarray(p.biomes.layers["dominant_biome"])
            ch = both & (bA != bV)
            fam_ch = both & (
                np.array([BIOMES[int(x)].family for x in bA.ravel()]).reshape(bA.shape)
                != np.array([BIOMES[int(x)].family for x in bV.ravel()]).reshape(bV.shape)
            )
            summary_rows.append(
                {
                    "world": w,
                    "indicator": f"hexes_biome_changed_share_{v}",
                    v: float(ch.sum()) / max(int(both.sum()), 1),
                }
            )
            dz = np.abs(
                np.asarray(p.hydro.layers["elevation_m"], float)
                - np.asarray(P["A"].hydro.layers["elevation_m"], float)
            )
            same_relief = both & (dz < 10.0)
            moved = both & (dz >= 10.0)
            summary_rows.append(
                {
                    "world": w,
                    "indicator": f"land_share_relief_changed_ge_10m_{v}",
                    v: float(moved.sum()) / max(int(both.sum()), 1),
                }
            )
            summary_rows.append(
                {
                    "world": w,
                    "indicator": f"biome_changed_share_where_relief_same_{v}",
                    v: float((ch & same_relief).sum()) / max(int(same_relief.sum()), 1),
                }
            )
            summary_rows.append(
                {
                    "world": w,
                    "indicator": f"biome_changed_share_where_relief_moved_{v}",
                    v: float((ch & moved).sum()) / max(int(moved.sum()), 1),
                }
            )
            summary_rows.append(
                {
                    "world": w,
                    "indicator": f"hexes_biome_family_changed_share_{v}",
                    v: float(fam_ch.sum()) / max(int(both.sum()), 1),
                }
            )
            pairs = {}
            for a_, b_ in zip(bA[ch].tolist(), bV[ch].tolist(), strict=True):
                pairs[(a_, b_)] = pairs.get((a_, b_), 0) + 1
            for (a_, b_), n in sorted(pairs.items(), key=lambda t: -t[1])[:25]:
                trans_rows.append(
                    {
                        "world": w,
                        "variant": v,
                        "from_A": biome_name(a_),
                        "to_variant": biome_name(b_),
                        "hexes": n,
                        "share_of_land_%": 100.0 * n / max(int(both.sum()), 1),
                    }
                )
            for cont, key, label, dom in FIELDS:
                a = layer(P["A"], cont, key)
                b = layer(p, cont, key)
                if a is None or b is None or a.shape != b.shape:
                    continue
                if a.ndim == 1 and a.size == both.size:
                    a, b = a.reshape(both.shape), b.reshape(both.shape)
                if dom == "land":
                    m = both
                elif dom == "river":
                    m = np.asarray(P["A"].hydro.layers["river_mask"], bool) & both
                else:
                    m = np.ones(a.shape, bool)
                if a.ndim > m.ndim:
                    continue
                m = m & np.isfinite(a) & np.isfinite(b)
                x, y = a[m], b[m]
                if x.size == 0:
                    continue
                denom = np.maximum(np.abs(x), 1e-9)
                rel = np.abs(y - x) / denom
                ok = np.abs(x) > 1e-6 * max(np.abs(x).max(), 1e-30)
                corr = float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None
                field_rows.append(
                    {
                        "world": w,
                        "variant": v,
                        "container": cont,
                        "layer": key,
                        "label": label,
                        "mean_A": float(x.mean()),
                        f"mean_{v}": float(y.mean()),
                        "mean_change_%": 100.0 * (y.mean() - x.mean()) / abs(x.mean())
                        if x.mean()
                        else None,
                        "mean_abs_change": float(np.abs(y - x).mean()),
                        "share_hexes_changed_gt_10%": float((rel[ok] > 0.10).mean())
                        if ok.any()
                        else None,
                        "share_hexes_changed_gt_30%": float((rel[ok] > 0.30).mean())
                        if ok.any()
                        else None,
                        "correlation_A_vs_variant": corr,
                    }
                )
        maps(P, w, out / "maps")
    write(out / "summary.csv", summary_rows, ["world", "indicator", *VARIANTS])
    write(out / "biome_shares.csv", biome_rows, ["world", "class"])
    write(out / "koppen_shares.csv", kop_rows, ["world", "class"])
    write(out / "biome_transitions.csv", trans_rows, ["world", "variant"])
    write(out / "field_changes.csv", field_rows, ["world", "variant", "container", "layer"])
    (out / "runs.json").write_text(
        json.dumps({"variants": VARIANT_RU, "runs": runinfo}, indent=1, ensure_ascii=False)
    )


def write(path, rows, first):
    keys = list(first)
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        for r in rows:
            wr.writerow({k: _fmt(r.get(k)) for k in keys})


def _fmt(v):
    if isinstance(v, float):
        return f"{v:.6g}"
    return v


def maps(P, w, out):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, TwoSlopeNorm

    land = land_of(P["A"])
    pA = np.asarray(P["A"].hydro.layers["precipitation_mm_yr"], float)
    rA = np.asarray(P["A"].hydro.layers["runoff_mm_yr"], float)
    vs = [v for v in VARIANTS[1:] if v in P]
    fig, axs = plt.subplots(2, len(vs), figsize=(5.2 * len(vs), 7.6), squeeze=False)
    for j, v in enumerate(vs):
        for i, (arr, name) in enumerate(((pA, "precipitation_mm_yr"), (rA, "runoff_mm_yr"))):
            b = np.asarray(P[v].hydro.layers[name], float)
            ratio = np.where(land, b / np.maximum(arr, 1.0), np.nan)
            im = axs[i, j].imshow(
                np.log2(np.clip(ratio, 1 / 8, 8)),
                cmap="BrBG",
                norm=TwoSlopeNorm(0.0, -2.0, 2.0),
                interpolation="nearest",
            )
            axs[i, j].set_title(f"{w}: {v}/A, {'осадки' if i == 0 else 'сток'} (log2)")
            axs[i, j].axis("off")
            fig.colorbar(im, ax=axs[i, j], fraction=0.035)
    fig.tight_layout()
    fig.savefig(out / f"{w}_ratio_precip_runoff.png", dpi=90)
    plt.close(fig)
    rgb = np.array([b.rgb for b in BIOMES], dtype=float) / 255.0
    cm = ListedColormap(rgb)
    ncol = max(2, (len(vs) + 3) // 2)
    fig, axs = plt.subplots(2, ncol, figsize=(5 * ncol, 8.5), squeeze=False)
    bA = np.asarray(P["A"].biomes.layers["dominant_biome"])
    axs[0, 0].imshow(
        np.where(land, bA, np.nan),
        cmap=cm,
        vmin=-0.5,
        vmax=len(BIOMES) - 0.5,
        interpolation="nearest",
    )
    axs[0, 0].set_title(f"{w}: биомы A")
    last = "D" if "D" in vs else vs[-1]
    bD = np.asarray(P[last].biomes.layers["dominant_biome"])
    axs[0, 1].imshow(
        np.where(land_of(P[last]), bD, np.nan),
        cmap=cm,
        vmin=-0.5,
        vmax=len(BIOMES) - 0.5,
        interpolation="nearest",
    )
    axs[0, 1].set_title(f"{w}: биомы {last}")
    for k, v in enumerate(vs):
        ax = axs.ravel()[2 + k] if 2 + k < axs.size else None
        if ax is None:
            break
        bV = np.asarray(P[v].biomes.layers["dominant_biome"])
        ch = np.where(land, (bA != bV).astype(float), np.nan)
        ax.imshow(ch, cmap=ListedColormap(["#dfe6dc", "#c0392b"]), interpolation="nearest")
        ax.set_title(f"{w}: биом сменился A→{v}: {100 * np.nanmean(ch):.1f} % суши")
    for ax in axs.ravel():
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(out / f"{w}_biomes.png", dpi=90)
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
