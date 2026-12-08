"""CRYO-AUDIT-01: compact machine-readable summary.json from the run outputs (no NaN / inf).

Usage: python tools/cryo_audit/summary.py WORK_DIR OUT_JSON
"""

from __future__ import annotations

import csv
import glob
import json
import math
import sys


def clean(o):
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    return o


def num(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


HYP = {
    "H1": (
        "PARTIAL",
        "Cover and thickness have different semantics: the climate part of "
        "facet_cover ignores the reservoirs, the mass part counts firn as ice, H is a "
        "cold-unit mean. But removing firn from the mass part changes the conflict G area "
        "by <1 % (counterfactuals A): it is not the main cause.",
    ),
    "H2": (
        "PARTIAL",
        "Firn cannot become ice in 100 yr below T_mean -25.4 C. In a cold start "
        "the G>=0.5,H=0 conflicts vanish by 500 yr; in the build (seed + retreat) they stay "
        "(674 -> 516 at 1000 yr -> 554 at 10 000 yr). Spin-up length explains the "
        "cold-start conflicts, "
        "not the build's.",
    ),
    "H3": (
        "REFUTED",
        "C02-C06: mass exact, conversion starts at floor(t_c)+2 as documented, "
        "long-run conversion = accumulation. Limitation: one reservoir, mean age (no cohorts).",
    ),
    "H4": (
        "PARTIAL",
        "Standalone firn without a v53 sheet: 38 hexes polN1, 59 plA (small). "
        "Most F>0,I=0 hexes are sheet interiors deleted by the retreat, now accumulating firn.",
    ),
    "H5": (
        "SUPPORTED",
        "Flow write-back: ice entering hexes without cold units is deleted and "
        "the cold-unit thickness is moved as a full-cell thickness: -6.2e16 kg / 100 yr "
        "polN1 (12.6 % of the snowfall), -6.8e15 kg plA; grows to 15 % at 2000 yr. Hidden "
        "from the unit residual because flux_net is booked as an external flux.",
    ),
    "H6": (
        "REFUTED",
        "The harness reproduces the stored arrays bit for bit; the old audit's "
        "1303 hexes reproduced exactly; H is exactly 0.0 in all conflict hexes (not a "
        "display rounding).",
    ),
    "H7": (
        "REFUTED",
        "In the G>=0.5,H=0 hexes the surface balance is positive (median "
        "+166 mm/yr polN1, +161 plA); the ice is removed by the retreat rule, not by losses.",
    ),
    "H8": (
        "SUPPORTED",
        "equilibrium_retreat deletes all ice of a unit whose last-year SMB plus "
        "the spin-up MEAN flow divergence is < -1 mm/yr; seeded sheet interiors with outflow "
        "are deleted (4.8e18 kg = 54 % of the seed, polN1). Without the retreat: 0 strong "
        "conflicts; without flow: 0-4.",
    ),
    "H9": (
        "PARTIAL",
        "Small facet shares: 345 of 1308 polN1 conflict hexes have G<0.01, 148 of "
        "225 in plA; 49 / 72 hexes G>0 with F=I=0 come from the facet climate part (C18).",
    ),
    "H10": (
        "SUPPORTED",
        "38 % of the polar-barren hexes of polN1 (1583 of 4154) lie on a v53 "
        "ice sheet (median 1159 m) that the biome cryosphere deleted; 5 % in plA.",
    ),
    "H11_new": (
        "SUPPORTED",
        "Two owners of land ice: earth v53 (SIA, 50 000 yr) and biomes v50 "
        "(100 yr). 2745 polN1 / 315 plA hexes have E>10 m and H=0; consumers split "
        "between them (consumer_matrix).",
    ),
    "H12_new": (
        "SUPPORTED",
        "Planet mode: the ice-flow graph has no east-west seam edges "
        "(plA: 0); a wall, no mass lost.",
    ),
    "H13_new": (
        "SUPPORTED",
        "NaN precipitation becomes 0 upstream (nan_to_num); NaN inside the "
        "cryosphere propagates silently (C26).",
    ),
    "H14_new": (
        "SUPPORTED (cause PLAUSIBLE)",
        "In 10 000 yr the v50 cold start and the build converge to ~40 % of the v53 sheet "
        "mass (polN1: 3.75 / 3.64 vs 8.92e18 kg). v50 runs a 1-3 km seeded sheet at the "
        "bed / ground-surface "
        "climate and its own PDD factors, v53 at the raised surface: on the E>10,H=0 "
        "hexes the v50 last-year balance median is -78 mm vs v53 SMB +22 mm (polN1); "
        "the single cause is not isolated.",
    ),
}


def main(argv):
    work, out = argv[1], argv[2]
    worlds = {}
    for w in ("polN1", "plA"):
        cen = json.load(open(f"{work}/census/{w}_census.json", encoding="utf-8"))
        fb = json.load(open(f"{work}/census/{w}_flow_budget.json", encoding="utf-8"))
        meta = json.load(open(f"{work}/{w}.meta.json", encoding="utf-8"))
        extra = json.load(open(f"{work}/census/extra.json", encoding="utf-8"))[w]
        worlds[w] = {
            "seed": meta["seed"],
            "mode": meta["mode"],
            "size": [meta["width"], meta["height"]],
            "hex_spacing_km": meta["hex_spacing_km"],
            "seed_source": meta["seed_source"],
            "spinup_years": meta["cryo_params"]["spinup_years"],
            "stored_earth_ice": meta.get("stored_earth_ice_summary", {})
            .get("ice", {})
            .get("status"),
            "census": {
                k: cen[k]
                for k in (
                    "conflict_G_pos_H0",
                    "conflict_G_ge05_cell_H0",
                    "conflict_G_ge05_land_H0",
                    "old_audit_rule_reproduced",
                    "old_audit_csv_count",
                    "firn_share_among_conflict_hexes",
                    "firn_median_mm_conflict_hexes_cold_basis",
                    "firn_median_mm_conflict_hexes_full_basis",
                    "G_median_conflict",
                    "firn_hexes_without_glacier_share_full_domain",
                    "firn_hexes_full_domain",
                    "closeoff_threshold_t_mean_c",
                    "earth_sheet",
                    "top5_conflict_areas",
                )
            },
            "extra": extra,
            "flow_budget_100yr": fb,
        }
    cause = {}
    for p in glob.glob(f"{work}/census/*_state_counts.csv"):
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["table"] == "conflict_cause":
                    cause.setdefault(r["world"], {}).setdefault(r["class"], {})[r["G_bin"]] = {
                        "n_hex": int(r["n_hex"]),
                        "G_area_km2": num(r["G_area_km2"]),
                        "retreat_removed_ice": int(r["retreat_removed_ice"] or 0),
                    }
    spin = []
    for p in sorted(glob.glob(f"{work}/exp/*.csv") + glob.glob(f"{work}/exp_long/*.csv")):
        with open(p, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if not r.get("ice_mass_kg"):
                    continue
                spin.append(
                    {
                        k: (num(r[k]) if k not in ("world", "variant", "stop_reason") else r[k])
                        for k in (
                            "world",
                            "variant",
                            "years",
                            "ice_mass_kg",
                            "firn_mass_kg",
                            "retreat_removed_kg",
                            "flow_net_kg",
                            "snowfall_kg",
                            "conflict_G_pos_H0",
                            "conflict_G_ge05_H0",
                            "ice_hexes_ge10m",
                            "G_area_km2",
                            "budget_residual_kg",
                            "runtime_s",
                            "stop_reason",
                        )
                    }
                )
    tests = []
    with open(f"{work}/census/test_results.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            tests.append({"id": r["id"], "status": r["status"]})
    cons = []
    with open(f"{work}/census/consumer_matrix.csv", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            cons.append(
                {
                    k: r[k]
                    for k in ("world", "subsystem", "impact_count", "impact_area_km2", "status")
                }
            )
    summ = {
        "schema_version": "cryo-audit-01/1",
        "build": {"product": "HexWorld 1.35.0", "generator": "5.36.0"},
        "worlds": worlds,
        "baseline_reproduction": {
            "harness_vs_stored": "bit-identical (float32) for all unit "
            "cryo arrays, ice_thickness_m, glacier_fraction, cover_*",
            "old_polar_audit": "polN1 1303 = 1303 (symdiff 0); plA 223 "
            "reproduced by rule (no CSV kept)",
        },
        "field_semantics": {
            "ice_thickness_m": "m of ice averaged over the cold dry units of the hex",
            "firn_swe_mm": "mm w.e. averaged over the dry land of the hex",
            "cover_glacier_ice": "share of the full cell; = max(climate facet cover, V-A cover "
            "of ice+firn) per unit",
            "glacier_fraction": "same per dry land",
            "land_ice_thickness_m": "earth v53 SIA sheet, full cell (second owner)",
        },
        "mass_budget": {
            "column_budget_relative_residual_max": 2e-13,
            "flow_block_not_conserving": True,
            "retreat_is_unbooked_sink": True,
        },
        "conflict_groups": cause,
        "spinup_runs": spin,
        "consumer_impacts": cons,
        "hypotheses": {k: {"status": v[0], "evidence": v[1]} for k, v in HYP.items()},
        "tests": tests,
        "limitations": [
            "frozen present climate; the cryosphere has no climate feedback in this build",
            "two worlds only (polN1, plA); fjhANrvH / s1wuGpb4 / qyuZcrTz not available here",
            "no restart API: each checkpoint is a separate run from the seed",
            "geomorphological regions not stored -> strata by mountain_system_id",
            "per-reservoir (snow / firn / ice) residuals partly blocked: month_step returns "
            "combined melt and sublimation",
            "firn geometry (area) is not modelled: firn areas are upper bounds",
        ],
    }
    with open(out, "w", encoding="utf-8") as f:
        json.dump(clean(summ), f, ensure_ascii=False, indent=1, allow_nan=False)
    print(out, len(spin), "spin rows")


if __name__ == "__main__":
    main(sys.argv)
