"""GWC 1.1 HYD-01 / SYS-00: automatic part of the water audit of a built world.

Usage: python tools/gwc_hyd/audit.py WORLD.pkl LABEL OUT_DIR

Writes (read-only on the world and the code):
* OUT_DIR/LABEL_water_field_inventory.csv - every water / cryosphere / moisture layer of
  every project container: owner container, dtype, shape, unit from the name suffix,
  land / sea statistics, NaN share;
* OUT_DIR/hyd_consumer_matrix.csv - for every inventoried layer name, the source modules
  of ``src/hexworld`` that mention it as a string literal (static text search: a mention is
  a writer or a reader, the column ``role`` is a heuristic from assignment patterns);
* OUT_DIR/LABEL_baseline_budget.csv - the annual land water budget the published layers
  imply (precipitation, actual evapotranspiration, runoff, river outflow to the coast,
  closed-basin loss, ice stocks), in km3/yr and Gt, with the residual of each closure;
* OUT_DIR/LABEL_baseline_manifest.json - world identity, config, code revision, the
  hashes of the inventoried layers.
Nothing is tuned; numbers are what the current code produced.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import re
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src" / "hexworld"
KW = re.compile(
    r"precip|rain|evap|runoff|snow|swe|soil_w|moist|groundwater|aquifer|lake|river|"
    r"discharge|flow|ocean|sea_|_sea|ice|firn|glac|cryo|pet|aet|wet|salin|water|vapou?r|"
    r"humid|drain|recharge|permafrost|basin|marsh|spring|delta|estuar|calv|melt|subl|"
    r"shore|coast|outflow|inflow|swamp"
)
UNITS = [
    ("_mm_yr", "mm/yr (= kg/m2/yr)"), ("_mm_day", "mm/day"), ("_mm", "mm"),
    ("_kg_m2_yr", "kg/m2/yr"), ("_kg_yr", "kg/yr"), ("_kg_m3", "kg/m3"), ("_kg", "kg"),
    ("_m3_s", "m3/s"), ("_m3_yr", "m3/yr"), ("_km2", "km2"), ("_m2", "m2"), ("_m_yr", "m/yr"),
    ("_ms", "m/s"), ("_m", "m"), ("_c", "degC"), ("_psu", "psu"), ("_ds_m", "dS/m"),
    ("_fraction", "fraction 0..1"), ("_frac", "fraction 0..1"), ("_share", "fraction 0..1"),
    ("_mask", "bool"), ("_id", "id"), ("_months", "months"), ("_index", "index"),
]  # fmt: skip


def unit_of(name):
    for suf, u in UNITS:
        if name.endswith(suf) or f"{suf}_" in name:
            return u
    return ""


def layer_hash(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(str(a.dtype).encode() + str(a.shape).encode()
                          + a.view(np.uint8).tobytes()).hexdigest()[:16]  # fmt: skip


def inventory(p):
    n = p.layout.width * p.layout.height
    ocean = np.asarray(p.hydro.layers["ocean_mask"], bool).ravel()
    rows = []
    for owner, cont in vars(p).items():
        lay = getattr(cont, "layers", None)
        if not isinstance(lay, dict):
            continue
        for name, a in lay.items():
            if not KW.search(name) or not isinstance(a, np.ndarray) or a.dtype == object:
                continue
            row = {"owner": owner, "layer": name, "dtype": str(a.dtype),
                   "shape": "x".join(map(str, a.shape)), "unit_from_name": unit_of(name),
                   "hash": layer_hash(a)}  # fmt: skip
            if a.size == n and a.dtype.kind in "fiub":
                v = a.astype(np.float64).ravel()
                for tag, m in (("land", ~ocean), ("sea", ocean)):
                    x = v[m]
                    fin = x[np.isfinite(x)]
                    row[f"{tag}_mean"] = round(float(fin.mean()), 6) if fin.size else ""
                    row[f"{tag}_max"] = round(float(fin.max()), 6) if fin.size else ""
                    row[f"{tag}_nonzero_share"] = (
                        round(float((fin != 0).mean()), 4) if fin.size else ""
                    )
                row["nan_share"] = round(float(np.isnan(v).mean()), 4)
            rows.append(row)
    return rows


def consumers(names):
    files = sorted(SRC.rglob("*.py"))
    text = {f: f.read_text(encoding="utf-8", errors="replace") for f in files}
    rows = []
    for name in sorted(set(names)):
        pat = re.compile(r"[\"']" + re.escape(name) + r"[\"']")
        wpat = re.compile(r"[\"']" + re.escape(name) + r"[\"']\s*(\]\s*=[^=]|:)")
        for f, t in text.items():
            hits = pat.findall(t)
            if not hits:
                continue
            role = "writer?" if wpat.search(t) else "reader"
            rows.append({"layer": name, "module": str(f.relative_to(SRC)), "mentions": len(hits),
                         "role": role})  # fmt: skip
    return rows


def budget(p):
    """Annual land water budget implied by the published hydro / cryo layers."""
    H = p.hydro.layers
    lay = p.layout
    n = lay.width * lay.height
    area = None
    if p.earth is not None and "cryo_cell_area_m2" in p.earth.layers:
        area = np.asarray(p.earth.layers["cryo_cell_area_m2"], np.float64).ravel()
    if area is None or not np.isfinite(area).all():
        km = float(p.config.hex_spacing_km)
        area = np.full(n, km * km * np.sqrt(3) / 2 * 1e6)
    ocean = np.asarray(H["ocean_mask"], bool).ravel()
    land = ~ocean

    def tot(name, mask=land, src=H):
        if name not in src:
            return None
        v = np.nan_to_num(np.asarray(src[name], np.float64).ravel())
        return float((v * area)[mask].sum() / 1e12)  # mm/yr * m2 = kg/yr ... /1e12 = km3/yr

    rows = []
    P = tot("precipitation_mm_yr")
    E = tot("actual_evapotranspiration_mm_yr")
    R = tot("runoff_mm_yr")
    rows += [("land precipitation", P, "km3/yr", "hydro.precipitation_mm_yr"),
             ("land actual evapotranspiration", E, "km3/yr",
              "hydro.actual_evapotranspiration_mm_yr"),
             ("land runoff", R, "km3/yr", "hydro.runoff_mm_yr")]  # fmt: skip
    if None not in (P, E, R):
        rows.append(("closure P - AET - R (steady state)", P - E - R, "km3/yr", "residual"))
    q = np.nan_to_num(np.asarray(H.get("coastal_discharge_m3_s", np.zeros(n)), np.float64)).ravel()
    out_coast = float(q.sum() * 365.25 * 86400 / 1e9)
    rows.append(("river outflow to the coast", out_coast, "km3/yr", "hydro.coastal_discharge_m3_s"))
    if R is not None:
        rows.append(("closure runoff - coastal outflow (= closed basins, lakes, losses)",
                     R - out_coast, "km3/yr", "residual"))  # fmt: skip
    if "groundwater_recharge_annual_mm" in p.env.layers:
        gw = tot("groundwater_recharge_annual_mm", src=p.env.layers)
        rows.append(("groundwater recharge", gw, "km3/yr", "env.groundwater_recharge_annual_mm"))
    if "lake_depth_m" in H and "lake_fraction" in H:
        d = np.nan_to_num(np.asarray(H["lake_depth_m"], np.float64)).ravel()
        f = np.nan_to_num(np.asarray(H["lake_fraction"], np.float64)).ravel()
        rows.append(("lake volume (cell lake fraction x depth)", float((d * f * area).sum() / 1e9),
                     "km3", "hydro.lake_depth_m*lake_fraction"))  # fmt: skip
    if p.earth is not None:
        E_ = p.earth.layers
        for k in ("cryo_ice_mass_kg", "cryo_firn_on_body_kg", "cryo_standalone_firn_kg"):
            if k in E_:
                rows.append((k.replace("cryo_", "").replace("_kg", "") + " stock",
                             float(np.nan_to_num(np.asarray(E_[k], np.float64)).sum() / 1e12),
                             "Gt", f"earth.{k}"))  # fmt: skip
        for k in (
            "cryo_handoff_melt_kg_yr",
            "cryo_handoff_sublimation_kg_yr",
            "cryo_handoff_calving_receiver_kg_yr",
            "cryo_handoff_accumulation_kg_yr",
        ):
            if k in E_:
                rows.append((k.replace("cryo_handoff_", "ice handoff ").replace("_kg_yr", ""),
                             float(np.nan_to_num(np.asarray(E_[k], np.float64)).sum() / 1e12),
                             "Gt/yr", f"earth.{k}"))  # fmt: skip
    return [{"quantity": a, "value": None if b is None else round(b, 6), "unit": c, "source": d}
            for a, b, c, d in rows]  # fmt: skip


def write_csv(path, rows):
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(pkl, label, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = pickle.load(open(pkl, "rb"))
    inv = inventory(p)
    write_csv(out / f"{label}_water_field_inventory.csv", inv)
    write_csv(out / "hyd_consumer_matrix.csv", consumers([r["layer"] for r in inv]))
    bud = budget(p)
    write_csv(out / f"{label}_baseline_budget.csv", bud)
    rev = subprocess.run(["git", "-C", str(ROOT), "rev-parse", "--short", "HEAD"],
                         capture_output=True, text=True).stdout.strip()  # fmt: skip
    man = {"label": label, "world_pickle": str(pkl), "code_revision_now": rev,
           "seed": p.config.seed, "size": f"{p.layout.width}x{p.layout.height}",
           "hex_spacing_km": p.config.hex_spacing_km, "layers": len(inv),
           "layer_hashes": {f"{r['owner']}.{r['layer']}": r["hash"] for r in inv}}  # fmt: skip
    json.dump(man, open(out / f"{label}_baseline_manifest.json", "w"), indent=1)
    print(json.dumps({"label": label, "layers": len(inv),
                      "budget": {b["quantity"]: b["value"] for b in bud}}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:4])
