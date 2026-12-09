"""TG-01 (audit of five worlds): causal classification of dry land far below the sea.

Every connected group of dry-land hexes deeper than ``--depth`` below the sea surface gets
a cause and a water budget:

* ``edge_pit`` - touches the window border with no deeper interior: the window cut it
  (fixed in tg2-m3-6 for exits; anything left here is a finding).
* ``arid_closed_basin`` - a closed (endorheic) basin whose catchment runoff is too small
  to keep a lake larger than the one the hydrology made: the water budget explains why the
  floor is dry (Qattara, Turfan, the Messinian Mediterranean).
* ``starved_basin_with_lake`` - the same with a terminal lake on part of the floor.
* ``unexplained`` - none of the above (a defect to fix).

Water budget per group: catchment area (hydro ``flow_accumulation_area_km2`` at the
lowest hex), inflow ``Q_in`` = runoff summed over the catchment, open-water evaporation
``E_lake`` = mean PET of the floor; the equilibrium lake area is ``Q_in / (E_lake - P)``
(net evaporation on the lake). A floor that the equilibrium lake would drown is not
explained by aridity.

Usage::

    python tools/audit5/deep_dry_cells.py WORLD_DIR [--depth 1000] [--out deep.json]
    python tools/audit5/deep_dry_cells.py --seed U86XCyHj --size 1000x800 --through v4
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy import ndimage

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

YEAR_S = 365.25 * 86400.0


def _arr(layers, key, shape):
    v = layers.get(key)
    return None if v is None else np.asarray(v).reshape(shape)


def classify(project, depth_m: float = 1000.0) -> dict:
    """The groups of dry hexes deeper than ``depth_m`` below the sea, with cause and budget."""
    H = project.hydro.layers
    lay = project.layout
    shape = (lay.height, lay.width)
    sl = float(project.hydro.sea_level_m)
    z = _arr(H, "elevation_m", shape).astype(np.float64)
    dry = _arr(H, "dry_land_mask", shape).astype(bool)
    rel = z - sl
    deep = dry & (rel < -float(depth_m))
    hex_km2 = float(lay.hex_area_km2)
    runoff = _arr(H, "runoff_mm_yr", shape)
    pre = _arr(H, "precipitation_mm_yr", shape)
    pet = _arr(H, "potential_evapotranspiration_mm_yr", shape)
    acc = _arr(H, "flow_accumulation_area_km2", shape)
    endo = _arr(H, "endorheic_mask", shape)
    lake = _arr(H, "inland_water_mask", shape)
    playa = _arr(H, "playa_mask", shape)
    basin = _arr(H, "basin_id", shape)
    T = getattr(project, "terrain", None)
    TL = T.layers if T is not None else {}
    subs = _arr(TL, "basin_subsidence_m", shape)
    fillm = _arr(TL, "basin_fill_m", shape)
    rows, cols = np.indices(shape)
    edge_d = np.minimum.reduce([rows, shape[0] - 1 - rows, cols, shape[1] - 1 - cols])
    lab, n = ndimage.label(deep, structure=np.ones((3, 3), bool))
    groups = []
    for k in range(1, n + 1):
        m = lab == k
        i = np.unravel_index(np.argmin(np.where(m, rel, np.inf)), shape)
        g = {
            "hexes": int(m.sum()),
            "min_rel_m": round(float(rel[i]), 1),
            "at_row_col": [int(i[0]), int(i[1])],
            "edge_distance_hexes": int(edge_d[m].min()),
            "endorheic_share": None if endo is None else round(float(endo[m].mean()), 3),
            "playa_share": None if playa is None else round(float(playa[m].mean()), 3),
        }
        # the closed basin that holds the group: its hydro basin id, else the group itself
        if basin is not None and basin[i] >= 0:
            bm = basin == basin[i]
        else:
            bm = m
        floor = bm & (rel < -float(depth_m) * 0.5)
        floor = floor if floor.any() else m
        p_floor = float(pre[floor].mean()) if pre is not None else float("nan")
        e_floor = float(pet[floor].mean()) if pet is not None else float("nan")
        q_in = (
            float(np.nansum(runoff[bm]) * hex_km2 * 1e6 / 1000.0 / YEAR_S)
            if runoff is not None
            else float("nan")
        )
        net = max(e_floor - p_floor, 1.0)  # mm/yr net evaporation on open water
        lake_eq_km2 = q_in * YEAR_S / (net / 1000.0) / 1e6
        lake_now_km2 = float(lake[bm].sum() * hex_km2) if lake is not None else 0.0
        g.update(
            {
                "basin_hexes": int(bm.sum()),
                "catchment_km2": None if acc is None else round(float(acc[i]), 0),
                "precip_floor_mm_yr": round(p_floor, 1),
                "pet_floor_mm_yr": round(e_floor, 1),
                "inflow_m3_s": round(q_in, 2),
                "equilibrium_lake_km2": round(lake_eq_km2, 0),
                "lake_now_km2": round(lake_now_km2, 0),
                "deep_floor_km2": round(float(m.sum() * hex_km2), 0),
                "tectonic_subsidence_m": None if subs is None else round(float(subs[m].mean()), 0),
                "basin_fill_m": None if fillm is None else round(float(fillm[m].mean()), 0),
            }
        )
        closed = g["endorheic_share"] is not None and g["endorheic_share"] >= 0.5
        if g["edge_distance_hexes"] == 0 and not closed:
            cause = "edge_pit"
        elif closed and lake_eq_km2 < max(g["deep_floor_km2"], hex_km2):
            cause = "starved_basin_with_lake" if lake_now_km2 > 0 else "arid_closed_basin"
        else:
            cause = "unexplained"
        g["cause"] = cause
        groups.append(g)
    groups.sort(key=lambda g: g["min_rel_m"])
    counts: dict[str, int] = {}
    for g in groups:
        counts[g["cause"]] = counts.get(g["cause"], 0) + g["hexes"]
    return {
        "depth_threshold_m": float(depth_m),
        "sea_level_m": sl,
        "dry_hexes_below": int(deep.sum()),
        "hexes_by_cause": counts,
        "groups": groups,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("world", nargs="?", help="saved world folder")
    ap.add_argument("--seed")
    ap.add_argument("--size", default="200x150")
    ap.add_argument("--through", default="v4")
    ap.add_argument("--depth", type=float, default=1000.0)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.world:
        from hexworld.io import load_project

        project = load_project(a.world)
    else:
        from hexworld import Config
        from hexworld.pipeline import generate

        w, h = (int(v) for v in a.size.lower().split("x"))
        project = generate(Config(seed=a.seed, width=w, height=h), through=a.through)
    res = classify(project, a.depth)
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    print(json.dumps({k: v for k, v in res.items() if k != "groups"}, ensure_ascii=False))
    for g in res["groups"][:10]:
        print(json.dumps(g, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
