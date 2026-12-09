"""HY-01 (audit of five worlds): water budget and hydraulics of every large inland water body.

For each hydraulically connected inland water body (hex 6-neighbourhood) the report gives:

* geometry: hexes, area, surface level (min/max/range of bed + depth), depth, volume, the
  share of the bed below the ocean surface;
* spill: the level at which the depression that holds the body overflows (priority flood
  from the ocean and, separately, from the ocean plus the window border), the outlet hex
  and whether that outlet is the ocean or the artificial window edge;
* the hypsometric curve ``A(h), V(h)`` of the depression from its floor to the spill level;
* the water budget: catchment (hydro ``basin_id`` of the body), inflow ``Q_in`` = runoff
  summed over the catchment land, precipitation and open-water evaporation (PET) on the
  body, and the equilibrium area ``A_eq = Q_in / (E - P)`` that the budget can keep;
* palaeogeography: the share of the body that was ocean in the terrain stage before the v4
  erosion pass (a relict sea cut off by sea level or relief) and in the plate history;
* a verdict: ``open_overflowing`` (surface at spill, outflow), ``closed_balanced`` (surface
  below spill and the budget keeps about this area), ``closed_overfilled`` (more water than
  the budget can keep: a level/volume defect or a missing outlet), ``closed_underfilled``
  (the budget could keep a larger lake), ``edge_controlled`` (the spill goes through the
  window border: the domain edge decides the level); without climate layers (a trace dump)
  a closed body is ``closed_below_spill_no_budget_data``.

No threshold of lake size is applied; a large inland sea is legitimate when its budget closes.

Usage::

    python tools/audit5/inland_water_budget.py WORLD_DIR [--min-hexes 20] [--out hy01.json]
    python tools/audit5/inland_water_budget.py --trace TRACE.npz --sea 52.7   # gen_trace dump
"""

from __future__ import annotations

import argparse
import heapq
import json
import sys
from pathlib import Path

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

YEAR_S = 365.25 * 86400.0


def neighbour_table(h: int, w: int) -> np.ndarray:
    """(h*w, 6) flat indices of the odd-q neighbours, -1 outside the window."""
    from hexworld.hexgrid import offset_neighbor

    rows, cols = np.indices((h, w))
    out = np.full((h * w, 6), -1, np.int64)
    for d in range(6):
        c2, r2 = offset_neighbor(cols.ravel(), rows.ravel(), d)
        c2, r2 = np.asarray(c2), np.asarray(r2)
        ok = (c2 >= 0) & (c2 < w) & (r2 >= 0) & (r2 < h)
        out[ok, d] = r2[ok] * w + c2[ok]
    return out


def components(mask: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Labels (-1 outside ``mask``) of the 6-connected components of a flat mask."""
    idx = np.nonzero(mask)[0]
    src, dst = [], []
    for d in (0, 1, 5):
        j = nb[idx, d]
        ok = j >= 0
        ok[ok] &= mask[j[ok]]
        src.append(idx[ok])
        dst.append(j[ok])
    s, t = np.concatenate(src), np.concatenate(dst)
    n = mask.size
    g = coo_matrix((np.ones(len(s), np.int8), (s, t)), shape=(n, n))
    _, lab = connected_components(g, directed=False)
    out = np.full(n, -1, np.int64)
    out[idx] = lab[idx]
    return out


def priority_flood(z: np.ndarray, seeds: np.ndarray, seed_level: np.ndarray, nb: np.ndarray):
    """Spill surface ``F`` (lowest level from which every hex drains to a seed) and, for
    every hex, the seed its drainage path ends at."""
    n = z.size
    F = np.full(n, np.inf)
    origin = np.full(n, -1, np.int64)
    heap = []
    for i in np.nonzero(seeds)[0]:
        F[i] = seed_level[i]
        origin[i] = i
        heap.append((F[i], int(i)))
    heapq.heapify(heap)
    done = np.zeros(n, bool)
    while heap:
        f, i = heapq.heappop(heap)
        if done[i]:
            continue
        done[i] = True
        for j in nb[i]:
            if j < 0 or done[j]:
                continue
            fj = max(f, z[j])
            if fj < F[j]:
                F[j] = fj
                origin[j] = origin[i]
                heapq.heappush(heap, (fj, int(j)))
    return F, origin


def hypsometry(z, depression, levels, hex_km2):
    out = []
    for h in levels:
        m = depression & (z < h)
        out.append(
            {
                "level_m": round(float(h), 2),
                "area_km2": round(float(m.sum() * hex_km2), 0),
                "volume_km3": round(float(np.sum(h - z[m]) * hex_km2 / 1000.0), 1),
            }
        )
    return out


def analyse(L: dict, h: int, w: int, sea: float, hex_km2: float, min_hexes: int = 20) -> dict:
    f = {k: (None if v is None else np.asarray(v).reshape(-1)) for k, v in L.items()}
    z = f["elevation_m"].astype(np.float64)
    ocean = f["ocean_mask"].astype(bool)
    lake = f["inland_water_mask"].astype(bool)
    depth = f.get("water_depth_m")
    depth = np.zeros_like(z) if depth is None else np.nan_to_num(depth.astype(np.float64))
    nb = neighbour_table(h, w)
    border = (nb < 0).any(axis=1)
    rows, cols = np.divmod(np.arange(z.size), w)
    edge_d = np.minimum.reduce([rows, h - 1 - rows, cols, w - 1 - cols])
    # spill surfaces: ocean only; ocean + window border (border hexes drain off-window)
    F_oc, org_oc = priority_flood(z, ocean, np.full(z.size, sea), nb)
    seeds_b = ocean | (border & ~lake)
    lvl_b = np.where(ocean, sea, z)
    F_b, org_b = priority_flood(z, seeds_b, lvl_b, nb)
    lab = components(lake, nb)
    ids, cnt = np.unique(lab[lab >= 0], return_counts=True)
    order = np.argsort(-cnt)
    basin = f.get("basin_id")
    runoff, pre, pet = f.get("runoff_mm_yr"), f.get("precipitation_mm_yr"), None
    pet = f.get("potential_evapotranspiration_mm_yr")
    pre_v4 = f.get("ocean_mask_pre_v4")
    hist_land = f.get("hist_land_mask")
    bodies = []
    for k in order:
        if cnt[k] < min_hexes:
            break
        m = lab == ids[k]
        surf = z[m] + depth[m]
        level = float(np.median(surf))
        # the depression: hexes whose spill level (with the border open) is the body's spill
        spill_b = float(F_b[m].max())
        spill_oc = float(F_oc[m].max())
        dep = (F_b <= spill_b + 1e-6) & (z < spill_b) & ~ocean
        # keep only the depression part connected to the body
        dl = components(dep | m, nb)
        dep = np.isin(dl, np.unique(dl[m]))
        out_i = int(org_b[np.argmax(np.where(m, F_b, -np.inf))])
        outlet_is_edge = bool(out_i >= 0 and not ocean[out_i])
        lo = float(z[dep].min())
        levels = np.linspace(lo, spill_b, 9)[1:]
        # budget over the catchment that drains into the body
        if basin is not None:
            bid = np.unique(basin[m])
            bid = bid[bid >= 0]
            catch = np.isin(basin, bid) if len(bid) else m
        else:
            catch = dep
        land = catch & ~m & ~ocean
        q_in = (
            float(np.nansum(runoff[land]) * hex_km2 * 1e6 / 1000.0 / YEAR_S)
            if runoff is not None
            else float("nan")
        )
        p_l = float(np.nanmean(pre[m])) if pre is not None else float("nan")
        e_l = float(np.nanmean(pet[m])) if pet is not None else float("nan")
        net = e_l - p_l
        area = float(m.sum() * hex_km2)
        a_eq = q_in * YEAR_S / (net / 1000.0) / 1e6 if net > 0 else float("inf")
        at_spill = level >= spill_b - 1.0
        b = {
            "id": int(ids[k]),
            "hexes": int(m.sum()),
            "area_km2": round(area, 0),
            "bbox_rows_cols": [
                int(rows[m].min()),
                int(rows[m].max()),
                int(cols[m].min()),
                int(cols[m].max()),
            ],  # fmt: skip
            "surface_m": {
                "median": round(level, 3),
                "min": round(float(surf.min()), 3),
                "max": round(float(surf.max()), 3),
                "range": round(float(surf.max() - surf.min()), 4),
            },
            "surface_rel_ocean_m": round(level - sea, 2),
            "depth_m": {
                "mean": round(float(depth[m].mean()), 1),
                "max": round(float(depth[m].max()), 1),
            },  # fmt: skip
            "volume_km3": round(float(depth[m].sum() * hex_km2 / 1000.0), 1),
            "bed_below_ocean_share": round(float((z[m] < sea).mean()), 3),
            "edge_distance_hexes": int(edge_d[m].min()),
            "spill_level_m": round(spill_b, 2),
            "spill_level_ocean_only_m": round(spill_oc, 2),
            "outlet_rc": [int(rows[out_i]), int(cols[out_i])] if out_i >= 0 else None,
            "outlet_is_window_edge": outlet_is_edge,
            "surface_below_spill_m": round(spill_b - level, 2),
            "depression_floor_m": round(lo, 1),
            "hypsometry": hypsometry(z, dep, levels, hex_km2),
            "catchment_km2": round(float(catch.sum() * hex_km2), 0),
            "inflow_m3_s": round(q_in, 1),
            "precip_on_lake_mm_yr": round(p_l, 1),
            "pet_on_lake_mm_yr": round(e_l, 1),
            "equilibrium_area_km2": None if not np.isfinite(a_eq) else round(a_eq, 0),
            "area_to_equilibrium": None
            if not np.isfinite(a_eq) or a_eq <= 0
            else round(area / a_eq, 3),  # fmt: skip
            "was_ocean_before_v4_share": None
            if pre_v4 is None
            else round(float(pre_v4[m].astype(bool).mean()), 3),  # fmt: skip
            "was_sea_in_plate_history_share": None
            if hist_land is None
            else round(float((~hist_land[m].astype(bool)).mean()), 3),  # fmt: skip
        }
        if at_spill and outlet_is_edge and spill_oc > spill_b + 1.0:
            verdict = "edge_controlled"
        elif at_spill:
            verdict = "open_overflowing"
        elif not (np.isfinite(q_in) and np.isfinite(net)):
            verdict = "closed_below_spill_no_budget_data"
        elif not np.isfinite(a_eq):
            verdict = "closed_overfilled"  # P > E on the lake: it must spill
        elif area > 1.5 * a_eq:
            verdict = "closed_overfilled"
        elif area < a_eq / 1.5:
            verdict = "closed_underfilled"
        else:
            verdict = "closed_balanced"
        b["verdict"] = verdict
        bodies.append(b)
    return {
        "sea_level_m": sea,
        "hex_area_km2": hex_km2,
        "inland_water_hexes": int(lake.sum()),
        "bodies_reported": len(bodies),
        "bodies": bodies,
    }


def from_project(project, min_hexes: int) -> dict:
    H = project.hydro.layers
    lay = project.layout
    keys = (
        "elevation_m",
        "ocean_mask",
        "inland_water_mask",
        "water_depth_m",
        "basin_id",
        "runoff_mm_yr",
        "precipitation_mm_yr",
        "potential_evapotranspiration_mm_yr",
    )
    L = {k: H.get(k) for k in keys}
    T = getattr(project, "terrain", None)
    L["ocean_mask_pre_v4"] = None if T is None else T.layers.get("ocean_mask_pre_v4")
    hist = getattr(project, "hist", None)
    L["hist_land_mask"] = None if hist is None else hist.layers.get("land_mask")
    return analyse(L, lay.height, lay.width, float(project.hydro.sea_level_m),
                   float(lay.hex_area_km2), min_hexes)  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("world", nargs="?", help="saved world folder")
    ap.add_argument("--trace", help="npz written by the audit trace dump (hydro__*/terrain__*)")
    ap.add_argument("--sea", type=float, help="sea level for --trace")
    ap.add_argument("--hex-km2", type=float, default=541.265877)
    ap.add_argument("--seed")
    ap.add_argument("--size", default="200x150")
    ap.add_argument("--min-hexes", type=int, default=20)
    ap.add_argument("--out")
    a = ap.parse_args(argv)
    if a.trace:
        d = np.load(a.trace)
        L = {k.split("__", 1)[1]: d[k] for k in d.files if k.startswith("hydro__")}
        for k, src in (("ocean_mask_pre_v4", "terrain__ocean_mask_pre_v4"),
                       ("hist_land_mask", "hist__land_mask")):  # fmt: skip
            L[k] = d[src] if src in d.files else None
        h, w = L["elevation_m"].shape
        res = analyse(L, h, w, float(a.sea), a.hex_km2, a.min_hexes)
    else:
        if a.world:
            from hexworld.io import load_project

            project = load_project(a.world)
        else:
            from hexworld import Config
            from hexworld.pipeline import generate

            wd, ht = (int(v) for v in a.size.lower().split("x"))
            project = generate(Config(seed=a.seed, width=wd, height=ht))
        res = from_project(project, a.min_hexes)
    text = json.dumps(res, indent=1, ensure_ascii=False)
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    for b in res["bodies"][:12]:
        print(json.dumps({k: v for k, v in b.items() if k != "hypsometry"}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
