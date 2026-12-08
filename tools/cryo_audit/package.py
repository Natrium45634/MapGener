"""CRYO-AUDIT-01 §13: assemble CRYO_AUDIT_RESULTS.zip from the run outputs.

Usage: python tools/cryo_audit/package.py WORK_DIR PKG_DIR REPORT_MD ZIP_PATH
WORK_DIR holds the snapshots (*.npz, *.meta.json), census/, exp/, exp_long/.
"""

from __future__ import annotations

import csv
import glob
import hashlib
import json
import os
import shutil
import subprocess
import sys
import zipfile


def read_csv(path):
    with open(path, encoding="utf-8") as f:
        return list(csv.DictReader(f))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        w.writerows(rows)


def merge(pattern, out):
    rows = []
    for p in sorted(glob.glob(pattern)):
        rows += read_csv(p)
    write_csv(out, rows)
    return rows


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main(argv):  # noqa: C901 - one assembly
    work, pkg, report, zpath = argv[1:5]
    os.makedirs(f"{pkg}/maps", exist_ok=True)
    c = f"{work}/census"
    merge(f"{c}/*_state_counts.csv", f"{pkg}/state_counts.csv")
    merge(f"{c}/*_state_quantiles.csv", f"{pkg}/state_quantiles.csv")
    merge(f"{c}/*_firn_groups.csv", f"{pkg}/firn_groups.csv")
    merge(f"{c}/*_conflict_hexes.csv", f"{pkg}/conflict_hexes.csv")
    merge(f"{c}/*_sample_traces.csv", f"{pkg}/sample_traces.csv")
    merge(f"{c}/*_counterfactuals.csv", f"{pkg}/counterfactuals.csv")
    shutil.copy(f"{c}/test_results.csv", f"{pkg}/test_results.csv")
    shutil.copy(f"{c}/consumer_matrix.csv", f"{pkg}/consumer_matrix.csv")
    shutil.copy(f"{c}/field_inventory.csv", f"{pkg}/field_inventory.csv")
    for p in glob.glob(f"{c}/maps/*.png"):
        shutil.copy(p, f"{pkg}/maps/")
    # spin-up checkpoints (+ the long runs)
    sp = []
    for p in sorted(glob.glob(f"{work}/exp/*.csv") + glob.glob(f"{work}/exp_long/*.csv")):
        sp += [r for r in read_csv(p) if r.get("ice_mass_kg")]
    sp.sort(key=lambda r: (r["world"], r["variant"], int(r["years"])))
    write_csv(f"{pkg}/spinup_checkpoints.csv", sp)
    budget_keys = (
        "world",
        "variant",
        "years",
        "seed_mass_kg",
        "snowfall_kg",
        "melt_kg",
        "sublimation_kg",
        "to_ice_total_kg",
        "flow_net_kg",
        "retreat_removed_kg",
        "firn_mass_kg",
        "ice_mass_kg",
        "budget_residual_kg",
        "unit_residual_mm_max",
    )
    mb = []
    for r in sp:
        row = {k: r[k] for k in budget_keys}
        tot = float(r["seed_mass_kg"]) + float(r["snowfall_kg"])
        row["relative_residual"] = abs(float(r["budget_residual_kg"])) / max(tot, 1.0)
        row["flow_loss_share_of_snowfall"] = -float(r["flow_net_kg"]) / max(
            float(r["snowfall_kg"]), 1.0
        )
        row["retreat_share_of_seed"] = float(r["retreat_removed_kg"]) / max(
            float(r["seed_mass_kg"]), 1.0
        )
        mb.append(row)
    for w in ("polN1", "plA"):
        fb = json.load(open(f"{c}/{w}_flow_budget.json", encoding="utf-8"))
        mb.append(
            {
                "world": w,
                "variant": "prod_flow_decomposition",
                "years": fb["years"],
                **{k: v for k, v in fb.items() if k not in ("years",)},
            }
        )
    write_csv(f"{pkg}/mass_budget.csv", mb)
    # baseline polar audit (old script output, untouched) + reproduction
    base = {}
    for w in ("polN1", "plA"):
        p = f"docs/polar/data/{w}/polar_audit.json"
        cen = json.load(open(f"{c}/{w}_census.json", encoding="utf-8"))
        base[w] = {
            "old_polar_audit_raw": json.load(open(p, encoding="utf-8"))
            if os.path.exists(p)
            else None,
            "reproduced_rule_count": cen["old_audit_rule_reproduced"],
            "csv_count": cen["old_audit_csv_count"],
            "symmetric_difference_vs_csv": cen["old_audit_csv_vs_reproduced_symdiff"],
        }
    json.dump(base, open(f"{pkg}/baseline_polar_audit.json", "w", encoding="utf-8"), indent=1)
    shutil.copy(f"{work}/pkg/code_evidence.md", f"{pkg}/code_evidence.md")
    shutil.copy(report, f"{pkg}/REPORT.md")
    shutil.copy(f"{work}/summary.json", f"{pkg}/summary.json")
    # manifest
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "src"], text=True).strip()
    snaps = {}
    for w in ("polN1", "plA"):
        m = json.load(open(f"{work}/{w}.meta.json", encoding="utf-8"))
        snaps[w] = {
            k: m[k]
            for k in (
                "world_id",
                "seed",
                "mode",
                "width",
                "height",
                "hex_spacing_km",
                "hex_area_km2",
                "latitude_layout",
                "lat_range_deg",
                "n_hex",
                "n_units",
                "n_cold_units",
                "cryo_params",
                "seed_source",
                "sea_level_m",
                "stored_cryo_summary",
                "earth_cfg",
                "stored_timings_s",
                "hashes",
            )
        }
        snaps[w]["snapshot_npz_sha256"] = sha(f"{work}/{w}.npz")
    files = {}
    for p in sorted(glob.glob(f"{pkg}/**/*", recursive=True)):
        if os.path.isfile(p) and not p.endswith("manifest.json"):
            files[os.path.relpath(p, pkg)] = sha(p)
    manifest = {
        "schema_version": "cryo-audit-01/1",
        "build": {
            "commit": head,
            "src_dirty": bool(dirty),
            "product": "HexWorld 1.35.0",
            "generator": "5.36.0",
            "audit_tools": "tools/cryo_audit/*.py",
        },
        "worlds": snaps,
        "units": {
            "SWE": "mm water equivalent = kg/m2 on the plan area of the basis",
            "mass": "kg (SWE x basis area; basis of each field in field_inventory.csv)",
            "ice_thickness_m (biomes)": "m of ice (rho 917) averaged over the cold dry units "
            "of the hex",
            "land_ice_thickness_m (earth)": "m of ice over the full hex",
            "G cover_glacier_ice": "share of the full cell; glacier_fraction: share of dry land",
            "time": "years of spin-up (frozen present climate)",
        },
        "eps": {
            "EPS_NUM_MM": 1e-6,
            "EPS_PHYS_MM": 1.0,
            "G_tol": 1e-3,
            "H_tol_m": 1e-3,
            "why": "production unit mass residual ~1e-7 mm; 1 mm w.e. is below every "
            "displayed rounding; G 1e-3 = the first TZ bin edge",
        },
        "environment": {"cpu_threads_per_run": 1, "machine": "4 vCPU, 15 GB (cloud container)"},
        "files_sha256": files,
        "reproduce": "python tools/cryo_audit/extract.py WORLD.pkl SNAP.npz; then census.py, "
        "budget.py, spinup.py, synthetic.py, counterfactual.py, consumers.py, package.py "
        "(see REPORT.md §Reproduction)",
    }
    json.dump(manifest, open(f"{pkg}/manifest.json", "w", encoding="utf-8"), indent=1)
    if os.path.exists(zpath):
        os.remove(zpath)
    with zipfile.ZipFile(zpath, "w", zipfile.ZIP_DEFLATED) as z:
        for p in sorted(glob.glob(f"{pkg}/**/*", recursive=True)):
            if os.path.isfile(p):
                z.write(p, os.path.relpath(p, pkg))
    with zipfile.ZipFile(zpath) as z:
        bad = z.testzip()
        names = z.namelist()
    print(zpath, len(names), "files; testzip:", bad, "size", os.path.getsize(zpath))


if __name__ == "__main__":
    main(sys.argv)
