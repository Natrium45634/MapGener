"""CRYO-AUDIT-01 §2 / §9: field inventory and downstream consumer matrix with impact counts.

The producer / consumer sites were traced by reading the code at the audited commit (see
code_evidence.md); the impact counts are computed on the frozen snapshots.
Usage: python tools/cryo_audit/consumers.py SNAP_DIR OUT_DIR
"""

# ruff: noqa: B023 - the row() closures are called inside the loop iteration
from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import harness as Hn  # noqa: E402

F_HEAD = (
    "real_field",
    "module:function:line",
    "producer",
    "stage",
    "unit",
    "dtype",
    "shape",
    "area_basis",
    "time_basis",
    "mask/realm",
    "default/null",
    "consumers",
    "overwrite_sites",
    "save/export",
    "status",
)
FIELDS = [
    (
        "unit snow (state)",
        "biomes/cryosphere.py:month_step:109",
        "month_step",
        "v50 cryosphere",
        "mm w.e.",
        "float64",
        "(U_cold,)",
        "unit plan area",
        "within year; zeroed at year end",
        "cold dry units",
        "0",
        "year_end",
        "-",
        "snow_max_mm only",
        "implemented",
    ),
    (
        "cryo_firn_swe_mm",
        "biomes/cryosphere.py:year_end:153",
        "year_end",
        "v50 cryosphere",
        "mm w.e.",
        "float32 saved",
        "(U,)",
        "unit plan area",
        "state at the end of the spin-up",
        "cold dry units; 0 elsewhere",
        "0",
        "facet_cover (as ice), firn_swe_mm hex layer, subbiomes.classify",
        "-",
        "units cryo_firn_swe_mm",
        "implemented",
    ),
    (
        "cryo_firn_age_yr",
        "biomes/cryosphere.py:year_end:163",
        "year_end",
        "v50 cryosphere",
        "yr",
        "float32 saved",
        "(U,)",
        "-",
        "mass-weighted mean age of the single firn reservoir",
        "cold dry units",
        "0",
        "firn_density",
        "reset to t_c/2 after a conversion (170)",
        "units",
        "partial (no cohorts; oldest layer age unknown)",
    ),
    (
        "cryo_firn_density_kg_m3",
        "biomes/cryosphere.py:firn_density:77",
        "run_cryosphere:303",
        "v50 cryosphere",
        "kg/m3",
        "float32",
        "(U,)",
        "-",
        "from the mean age",
        "NaN where no firn",
        "NaN",
        "pipeline_v50 firn_dense >= 550 (firn vs snow cover)",
        "-",
        "units",
        "implemented (diagnostic; not used for thickness)",
    ),
    (
        "cryo_ice_swe_mm",
        "biomes/cryosphere.py:run_cryosphere:219",
        "year_end + flow block + equilibrium retreat",
        "v50 cryosphere",
        "mm w.e.",
        "float32",
        "(U,)",
        "unit plan area",
        "end of spin-up",
        "cold dry units",
        "0",
        "ice_thickness_m (hex mean)",
        "flow block 263-282, retreat 290-297",
        "units",
        "broken (retreat deletes sheet interiors; flow block loses mass)",
    ),
    (
        "ice_thickness_m (biomes)",
        "biomes/cryosphere.py:run_cryosphere:327 -> pipeline_v50:684",
        "hex_mean(ice_m) over the cold units",
        "v50 biomes",
        "m of ice",
        "float32",
        "(H,W)",
        "cold dry units of the hex (not glacier area, not full cell)",
        "end of spin-up",
        "land with cold units; 0 elsewhere",
        "0",
        "ice_form/ice_id (_ice_forms >=10 m), wonders, "
        "atlas glaciers, polar_diag, regions, hex panel, genlog, world_summary, validate",
        "-",
        "biomes layer, exports",
        "implemented (semantics: cold-unit mean)",
    ),
    (
        "firn_swe_mm (hex)",
        "pipeline_v50.py:run_biomes:688",
        "hmean(firn, dry)",
        "v50 biomes",
        "mm w.e.",
        "float32",
        "(H,W)",
        "dry land of the hex (note: differs from H's cold-unit basis)",
        "end of spin-up",
        "land",
        "NaN where no dry unit",
        "hex panel, views cryo",
        "-",
        "biomes layer",
        "implemented",
    ),
    (
        "facet glacier cover ice_c (unit)",
        "biomes/cryosphere.py:facet_cover:461 -> pipeline_v50:417",
        "max(climate accumulation/AAR, V-A area of ice+firn)",
        "v50 biomes",
        "share",
        "float64",
        "(U,)",
        "unit area",
        "climatological one-year balance (climate) + end-state mass",
        "cold units",
        "0",
        "biome classify is_ice, cover_glacier_ice, glacier_fraction",
        "-",
        "units cover_fractions",
        "implemented (semantics conflict: the "
        "climate part ignores the reservoirs; firn counted as ice in the mass part)",
    ),
    (
        "glacier_fraction",
        "pipeline_v50.py:run_biomes:690",
        "hmean(ice_c, dry)",
        "v50 biomes",
        "share of dry land",
        "float32",
        "(H,W)",
        "dry land",
        "-",
        "land",
        "NaN",
        "biosphere, "
        "hazards GLOF, civ, data_export, geomorphology ice mask, subbiomes, atlas inputs, views",
        "-",
        "biomes layer, exports",
        "implemented",
    ),
    (
        "cover_glacier_ice / cover_firn",
        "pipeline_v50.py:run_biomes:699",
        "hmean(cov_u)",
        "v50 biomes",
        "share of the full cell",
        "float32",
        "(H,W)",
        "full cell (water units 0)",
        "-",
        "all",
        "NaN",
        "polar_diag (old audit), views615.glacier_cover, biosphere",
        "-",
        "biomes layer",
        "implemented",
    ),
    (
        "ice_form / ice_id",
        "pipeline_v50.py:_ice_forms:223",
        "connected H>=10 m bodies",
        "v50 biomes",
        "code",
        "uint8/int32",
        "(H,W)",
        "hex",
        "-",
        "dry land",
        "0 / -1",
        "biome classify (sheet/cap/mountain), wonders, atlas, landscape axes, hex panel",
        "-",
        "biomes layer",
        "implemented",
    ),
    (
        "glacier_state",
        "pipeline_v50.py:run_biomes:695",
        "H>=10 (seeded 2 / grown 1), bal>0 -> 3",
        "v50 biomes",
        "code",
        "uint8",
        "(H,W)",
        "hex",
        "-",
        "-",
        "0",
        "views cryo, hex panel",
        "-",
        "biomes layer",
        "implemented",
    ),
    (
        "ice_mass_balance_mm",
        "pipeline_v50.py:run_biomes:686",
        "hex mean of the LAST spin-up year snowfall - melt - sublimation",
        "v50 biomes",
        "mm w.e./yr",
        "float32",
        "(H,W)",
        "cold units",
        "one year (the last)",
        "land",
        "NaN",
        "views cryo, regions",
        "-",
        "biomes layer",
        "partial (one-year surface balance, no flow)",
    ),
    (
        "land_ice_thickness_m (earth)",
        "pipeline_v53.py:_ice_sheets:160",
        "earth.icesheet.spinup (SIA, own SMB, up to 50 000 yr)",
        "v53 earth",
        "m of ice",
        "float32",
        "(H,W)",
        "full hex",
        "converged / 50 000 yr limit",
        "land (grounded)",
        "0",
        "v50 seed, minerals, "
        "v54 water state, v51 subglacial volcanism, v53 lakes / isostasy / erosion / surface, "
        "civ, hex_report earth section, views icesheet",
        "v50 only reads it",
        "earth layer",
        "implemented (second owner of land ice)",
    ),
    (
        "shelf_thickness_m",
        "pipeline_v53.py:_ice_sheets:161",
        "build_shelves",
        "v53 earth",
        "m",
        "float32",
        "(H,W)",
        "full hex",
        "-",
        "ocean (floating)",
        "0",
        "views, hex_report",
        "-",
        "earth layer",
        "implemented (floating ice never enters the biome cryosphere)",
    ),
    (
        "v53 SMB land_ice_smb_m_yr",
        "earth/icesheet.py:surface_mass_balance:71",
        "PDD k=5, sublimation 0.12 PET, elevation feedback",
        "v53 earth",
        "m ice/yr",
        "float32",
        "(H,W)",
        "hex",
        "climatological",
        "land",
        "NaN",
        "views, hex_report",
        "-",
        "earth layer",
        "implemented (differs from the v50 balance: k 3.5/7, bulk sublimation, bed climate)",
    ),
    (
        "drift (wind snow)",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "polar_diag drift_net_mmwe_yr = 0",
        "absent",
    ),
    (
        "refreezing / liquid retention",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "absent (melt leaves as runoff at once)",
    ),
    (
        "calving / ice into non-cold hexes (v50)",
        "biomes/cryosphere.py:run_cryosphere:271-273",
        "computed as 'lost' and deleted",
        "v50 cryosphere",
        "m",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "not stored",
        "broken (unbooked sink)",
    ),
    (
        "restart / continuation",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "-",
        "absent (always cold / seeded start)",
    ),
]


def main(argv):
    snap_dir, out = argv[1], argv[2]
    with open(f"{out}/field_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(F_HEAD)
        w.writerows(FIELDS)
    rows = []
    for world in ("polN1", "plA"):
        s = Hn.load(f"{snap_dir}/{world}.npz")
        with open(f"{snap_dir}/{world}.meta.json", encoding="utf-8") as f:
            meta = json.load(f)
        A = Hn.hex_area_km2(meta)
        H = s["st_ice_thickness_m"].astype(float)
        E = s["earth_land_ice_thickness_m"].astype(float)
        G = np.nan_to_num(s["st_cover_glacier_ice"].astype(float))
        land = s["land_mask"] & ~s["lake"]
        form = s["st_ice_form"]
        from hexworld.biomes.registry import BIOMES

        ids = np.array([b.id for b in BIOMES])
        db = ids[s["st_dominant_biome"].astype(int)]
        KE = land & (E > 10) & (H <= 0)
        KG = land & (G >= 0.5) & (H <= 0)
        e_bar = KE & np.isin(db, ["barren_polar_rock", "tundra_polar_desert_sparse"])
        e_mtn = KG & (db == "glacier_mountain")
        e_noform = land & (E > 10) & (form == 0)
        km = lambda m: round(float(m.sum() * A), 0)  # noqa: E731

        def row(sub, path, fields, failure, mask, evidence, status):
            rows.append(
                {
                    "world": world,
                    "subsystem": sub,
                    "file/function": path,
                    "consumed_fields": fields,
                    "observed_failure": failure,
                    "impact_count": int(mask.sum()) if mask is not None else None,
                    "impact_area_km2": km(mask) if mask is not None else None,
                    "evidence": evidence,
                    "status": status,
                }
            )

        row(
            "biome classification",
            "biomes/classify.py:classify_units:92-98",
            "ice_cover(G unit), ice_form(H)",
            "ice-sheet interior with H=0 falls to 'glacier_mountain' (ice_form 0)",
            e_mtn,
            "dominant biome on G>=0.5,H=0 hexes",
            "confirmed",
        )
        row(
            "biome classification",
            "biomes/classify.py + pipeline_v50 cover",
            "ice_cover(G), firn/snow cover",
            "v53 sheet >10 m shown as polar desert / sparse polar tundra",
            e_bar,
            "dominant biome on E>10,H=0 hexes",
            "confirmed",
        )
        row(
            "wonders / records",
            "wonders/detect.py:detect_ice:425",
            "ice_form, ice_thickness_m",
            "ice bodies and 'thickest ice' from the biome H only; v53 sheet parts without H "
            f"absent (max H {H.max():.0f} m vs max E {E.max():.0f} m)",
            e_noform,
            "E>10 & ice_form==0",
            "confirmed",
        )
        row(
            "atlas glaciers",
            "atlas/build.py:glaciers:865",
            "ice_id, ice_thickness_m",
            "named glaciers from biome bodies only",
            e_noform,
            "E>10 & ice_form==0",
            "confirmed",
        )
        row(
            "minerals under ice",
            "minerals/stage.py:_ice_thickness:167",
            "land_ice_thickness_m (earth first, biomes fallback)",
            "deposits 'under ice' where the biome map shows no ice",
            KE,
            "E>10 & H==0",
            "confirmed (owner split)",
        )
        row(
            "weather-year water state",
            "pipeline_v54.py:actual_water_state:648",
            "land_ice_thickness_m",
            "glacier storage from E on hexes the biomes show ice-free",
            KE,
            "E>10 & H==0",
            "confirmed (owner split)",
        )
        row(
            "volcanism subglacial",
            "pipeline_v51.py:run_volcanism:163",
            "land_ice_thickness_m",
            "subglacial eruptions under E where biomes have no ice",
            KE,
            "E>10 & H==0",
            "plausible (traced, objects not counted)",
        )
        row(
            "lakes / subglacial, lake ice, isostasy, erosion, sea level",
            "pipeline_v53.py:_ice_sheets / _reconcile_lakes / run_earth",
            "land_ice_thickness_m",
            "internally consistent with E; inconsistent with the biome ice on E>10,H=0",
            KE,
            "same mask",
            "confirmed (owner split)",
        )
        row(
            "geomorphology",
            "geomorphology/analysis.py:178-217",
            "land_surface_with_ice_m (E) + glacier_fraction (G) / ice_thickness_m (H)",
            "ice surface from E, ice mask from G inside one module",
            KE | KG,
            "E>10|G>=0.5 with H=0",
            "confirmed (mixed owners)",
        )
        row(
            "subbiomes (polar 2.1)",
            "subbiomes/classify.py:460-851",
            "glacier_fraction, ice_initial_condition, earth ice_velocity, cryo firn",
            "cold-barren sub-types assigned on the v53 sheet footprint",
            e_bar,
            "barren parents on E>10,H=0",
            "confirmed",
        )
        row(
            "polar_audit export",
            "subbiomes/polar_diag.py:hex_table:85",
            "cover_glacier_ice + cover_firn, ice_thickness_m",
            "ice_thickness_inconsistent errors",
            land & ((G + np.nan_to_num(s["st_cover_firn"])) > 1e-6) & (H <= 0),
            "reproduces the old audit exactly",
            "confirmed",
        )
        row(
            "hazards GLOF",
            "hazards/extra.py:glof:172",
            "glacier_fraction > 0.2",
            "GLOF sources next to G>0.2 cells include H=0 'glaciers'",
            land & (G > 0.2) & (H <= 0),
            "G>0.2 & H==0",
            "plausible (lakes not counted)",
        )
        row(
            "biosphere habitat",
            "biosphere/inputs.py:122-274",
            "glacier_fraction, cover_firn",
            "ice habitat on H=0 cells",
            KG,
            "G>=0.5 & H==0",
            "plausible",
        )
        row(
            "hex panel / report",
            "gui/app.py:2620, hex_report.py:459-735",
            "biome H/firn section + earth E section",
            "the same hex shows 0 m of ice in the "
            "biome block and hundreds of metres in the earth block",
            KE,
            "E>10 & H==0",
            "confirmed (display)",
        )
        row(
            "ice flow / basal erosion (v50)",
            "biomes/cryosphere.py:flow_step:177",
            "hex H (cold-unit basis)",
            "no basal erosion in v50; flow block loses mass (see flow budget)",
            None,
            "flow_budget json",
            "broken (mass)",
        )
        row(
            "refreezing / runoff routing",
            "-",
            "-",
            "absent: melt leaves at once, runoff not routed to hydrology from v50",
            None,
            "-",
            "absent",
        )
    with open(f"{out}/consumer_matrix.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("consumer rows", len(rows))


if __name__ == "__main__":
    main(sys.argv)
