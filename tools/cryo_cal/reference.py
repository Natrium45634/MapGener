"""CRYO-CAL-02 CAL41/42: what Earth reference exists locally, and the one conditional
comparison it allows (mountain glacier share by latitude x elevation band vs RGI 7.0).

The RGI 7.0 band table was built in the glacier audit of release 1.27 (RGI 7.0 outlines and
ETOPO relief aggregated to 25 km hexes; docs/tg2/runs/w21/glaciers_1_27). Ice sheets are
excluded on both sides (the game side drops cells of sheet bodies). Calibration of the
sheets (BedMachine, MAR/RACMO SMB, firn cores) needs data that is not in this container.

Usage: python tools/cryo_cal/reference.py OUT_DIR AUDIT_DIR WORLD=PKL [WORLD=PKL ...]
Writes OUT_DIR/reference_comparison.csv and OUT_DIR/reference_data_manifest.json.
"""

from __future__ import annotations

import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

import numpy as np

REF = Path("docs/tg2/runs/w21/glaciers_1_27/lat_alt_bands_earth_rgi7.json")


def band_edges(key):
    lat, alt = key.split()
    a0, a1 = (float(x) for x in lat.split("-"))
    z0, z1 = (float(x) for x in alt.split("-"))
    return a0, a1, z0, z1


def main(out, audit_dir, pairs):
    ref = json.load(open(REF, encoding="utf-8"))
    rows = []
    for pair in pairs:
        world, pkl = pair.split("=", 1)
        F = np.load(Path(audit_dir) / world / "fields.npz")
        p = pickle.load(open(pkl, "rb"))
        hy = p.hydro.layers
        lat = np.abs(np.asarray(hy["latitude_deg"], float).ravel())
        z = np.asarray(hy["elevation_m"], float).ravel() - float(p.hydro.sea_level_m or 0.0)
        land = ~np.asarray(hy["ocean_mask"]).ravel().astype(bool)
        # CRYO-FIX-02 N10: ``~ocean_mask`` also holds lake cells; the RGI share is a share of
        # land area, so the support is the cell area without its open-lake share, and the
        # band mean is weighted by that support (the old mean was unweighted over cells)
        lake = np.zeros(land.size)
        if "lake_fraction" in hy:
            lake = np.clip(np.nan_to_num(np.asarray(hy["lake_fraction"], float).ravel()), 0, 1)
            if "lake_subglacial_mask" in hy:
                lake[np.asarray(hy["lake_subglacial_mask"]).ravel().astype(bool)] = 0.0
        area = None
        for st in (getattr(p, "earth", None), getattr(p, "biomes", None)):
            if area is None and st is not None and "cryo_cell_area_m2" in st.layers:
                area = np.asarray(st.layers["cryo_cell_area_m2"], float).ravel()
        area_basis = "cryo_cell_area_m2" if area is not None else "uniform (no area layer)"
        if area is None:
            area = np.ones(land.size)
        support = area * (1.0 - lake)
        f = F["body_fraction_cell"].ravel().astype(float)
        f_land = np.where(support > 0, np.minimum(f * area / np.maximum(support, 1e-30), 1), 0)
        form = F["ice_form"].ravel()
        del p
        for key, r in ref.items():
            a0, a1, z0, z1 = band_edges(key)
            m = land & (lat >= a0) & (lat < a1) & (z >= z0) & (z < z1)
            m_ns = m & (form != 3)  # without ice-sheet cells
            row = dict(
                world=world,
                band=key,
                earth_n=r["n"],
                earth_mean_share=r["mean"],
                earth_share_gt05=r["share_gt05"],
                earth_ice_free=r["ice_free"],
                game_cells=int(m.sum()),
                game_cells_outside_sheets=int(m_ns.sum()),
            )
            if m_ns.sum() >= 5:
                g = f_land[m_ns]
                w = support[m_ns]
                wm = float((g * w).sum() / max(w.sum(), 1e-30))
                row.update(
                    game_mean_share=wm,
                    game_mean_share_unweighted_cell=float(f[m_ns].mean()),
                    game_share_gt05=float((g > 0.5).mean()),
                    game_ice_free=float((g <= 0).mean()),
                    ratio_mean=wm / r["mean"] if r["mean"] > 0 else None,
                    comparable=bool(r["n"] >= 10),
                    support="land area without open lakes, area-weighted",
                    area_basis=area_basis,
                )
            else:
                row.update(comparable=False, note="fewer than 5 game cells outside sheets")
            rows.append(row)
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "reference_comparison.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    man = {
        "earth_calibration": "OPEN",
        "available": [
            {
                "name": "RGI 7.0 glacier share by |lat| x elevation band (25 km hexes, ETOPO)",
                "path": str(REF),
                "sha256": hashlib.sha256(REF.read_bytes()).hexdigest(),
                "built_in": "glacier audit of release 1.27",
                "used_for": "CAL41 partial: conditional mountain-glacier share, sheets excluded",
                "caveats": "different hex size (25 vs 40 km); band from the hex mean relief; "
                "Earth climate vs game climate differs by band (TZ 1.27 item 8)",
            },
            {
                "name": "Herron & Langway (1980) firn densification",
                "kind": "analytic",
                "used_for": "CAL11 firn columns",
            },
            {
                "name": "Halfar (1981) similarity solution, n=3",
                "kind": "analytic",
                "used_for": "CAL15-17 flow benchmarks",
            },
            {"name": "Calov & Greve (2005) PDD integral", "kind": "analytic", "used_for": "CAL23"},
        ],
        "not_available": [
            {
                "name": "BedMachine Greenland v5 / Antarctica v3 (bed, thickness)",
                "reason": "NASA Earthdata login required; no credentials in this session",
                "blocks": "CAL41 sheet hypsometry / thickness distribution",
            },
            {
                "name": "MAR / RACMO surface mass balance of Greenland",
                "reason": "large gridded products behind registration; not attempted",
                "blocks": "CAL42 SMB-elevation profile",
            },
            {
                "name": "ERA5 monthly climate",
                "reason": "Copernicus CDS login required",
                "blocks": "driving the kernel with Earth forcing (a real-Earth replay)",
            },
            {
                "name": "SUMup / firn core density profiles",
                "reason": "not attempted (time)",
                "blocks": "CAL11 against data instead of the HL model",
            },
            {
                "name": "GlaThiDa / Farinotti 2019 consensus thickness",
                "reason": "not attempted (time)",
                "blocks": "volume-area check of CAL05/36",
            },
        ],
        "conclusion": "no Earth calibration of the ice-sheet scale; mountain-glacier share "
        "compared conditionally only (game climate is not Earth climate)",
    }
    json.dump(man, open(Path(out) / "reference_data_manifest.json", "w"), indent=1)
    comp = [r for r in rows if r.get("comparable")]
    print(len(rows), "bands,", len(comp), "comparable")
    for r in comp:
        print(r["world"], r["band"], r["earth_mean_share"], round(r["game_mean_share"], 3))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3:])
