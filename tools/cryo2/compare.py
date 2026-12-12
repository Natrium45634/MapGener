"""Compare two cryosphere spin-ups of ``tools/cryo2/ref_run.py`` by the pre-registered
metrics of ``docs/cryo2/CR_PLAN.md`` section 6 (fixed before any comparison).

    python tools/cryo2/compare.py CAND REF [--json OUT] [--scale 1.0] [--time T]

``CAND`` and ``REF`` are run folders of the same world. The final state of ``CAND`` is
compared with the snapshot of ``REF`` at the same model year (or ``--time``); the
trajectories at every common snapshot. ``--scale 3`` divides every threshold by three: the
self-convergence test of the references (``dt/2`` against ``dt/4``).
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import deque
from pathlib import Path

import numpy as np

RHO_ICE = 917.0
SHEET_MIN_KM2 = 50000.0
DETECT_MIN_KM2 = 1.0

#: (name, threshold, kind): kind "max" = value must be <= threshold, "min" = >=
THRESHOLDS = {
    "mass_rel": 0.01,
    "area_rel": 0.02,
    "region_mass_rel_max": 0.03,
    "runoff_rel": 0.02,
    "region_runoff_rel_max": 0.03,
    "iou_body": 0.95,
    "iou_display": 0.95,
    "sle_abs_m": 0.5,
    "firn_mass_rel": 0.02,
    "standalone_area_rel": 0.03,
    "firn_age_rel": 0.05,
    "local_count_diff": None,  # max(2, 10 % of the reference count), set per comparison
    "local_mass_rel": 0.03,
    "lost_major_components": 0,
    "thickness_mae_rel": 0.05,
    "thickness_p95_rel": 0.15,
    "margin_p95_hex": 1.0,
    "band_lat_max_rel": 0.05,
    "band_alt_max_rel": 0.05,
    "traj_mass_rel_max": 0.01,
    "traj_area_rel_max": 0.02,
}
MIN_KIND = {"iou_body", "iou_display"}


def rel(x, x_ref, floor):
    return abs(x - x_ref) / max(abs(x_ref), floor)


def load_run(folder: Path):
    run = json.loads((folder / "run.json").read_text())
    grid = dict(np.load(folder / "grid.npz"))
    return run, grid


def snap_at(folder: Path, run: dict, t: float):
    for s in run["snapshots"]:
        if abs(s["t"] - t) < 1e-6:
            return dict(np.load(folder / s["file"]))
    raise KeyError(f"{folder}: no snapshot at t={t}")


def components(mask, nbr):
    """Connected components (labels 0..k-1, -1 outside) of ``mask`` over ``nbr`` (n, 6)."""
    lab = -np.ones(mask.size, dtype=np.int64)
    k = 0
    for c in np.nonzero(mask)[0]:
        if lab[c] >= 0:
            continue
        lab[c] = k
        q = deque([c])
        while q:
            a = q.popleft()
            for b in nbr[a]:
                if b >= 0 and mask[b] and lab[b] < 0:
                    lab[b] = k
                    q.append(b)
        k += 1
    return lab, k


def hex_distance_to(mask_from, mask_to, nbr, limit=50):
    """Graph distance (hex steps) from every cell of ``mask_from`` to ``mask_to``."""
    dist = np.full(mask_to.size, np.inf)
    src = np.nonzero(mask_to)[0]
    if src.size == 0:
        return np.full(int(mask_from.sum()), np.inf)
    dist[src] = 0
    front = src
    d = 0
    while front.size and d < limit:
        d += 1
        nb = nbr[front].ravel()
        nb = nb[nb >= 0]
        nb = np.unique(nb[np.isinf(dist[nb])])
        dist[nb] = d
        front = nb
    return dist[mask_from]


def metrics(c: dict, r: dict, grid: dict, runoff_c=None, runoff_r=None):
    nbr = np.asarray(grid["nbr"])
    A = grid["A"]
    hex_area = float(grid["hex_area_m2"])
    ocean_area = float(grid["ocean_area_m2"])
    out = {}
    m_c = c["ice_kg"] + c["firn_kg_cell"]
    m_r = r["ice_kg"] + r["firn_kg_cell"]
    M_r = float(m_r.sum())
    mass_floor = max(1e12, 1e-3 * M_r)
    out["mass_rel"] = rel(float(m_c.sum()), M_r, mass_floor)
    a_c, a_r = c["body_area_m2"], r["body_area_m2"]
    A_r = float(a_r.sum())
    area_floor = max(100e6, 1e-3 * A_r)
    out["area_rel"] = rel(float(a_c.sum()), A_r, area_floor)
    # regions of the reference (connected f > 0)
    ice_r = r["f"] > 0
    ice_c = c["f"] > 0
    lab, k = components(ice_r, nbr)
    comp_mass = np.bincount(lab[ice_r], weights=m_r[ice_r], minlength=k)
    comp_area = np.bincount(lab[ice_r], weights=a_r[ice_r], minlength=k)
    signif = np.nonzero((comp_mass >= 0.01 * M_r) | (comp_area >= 1000e6))[0]
    in_sig = np.isin(lab, signif) & ice_r
    regions = []
    for j in signif:
        cells = lab == j
        regions.append(
            {
                "region": int(j),
                "cells": int(cells.sum()),
                "mass_ref_kg": float(m_r[cells].sum()),
                "mass_rel": rel(float(m_c[cells].sum()), float(m_r[cells].sum()), mass_floor),
            }
        )
    other = ~in_sig
    regions.append(
        {
            "region": "other",
            "cells": int((other & (ice_r | ice_c)).sum()),
            "mass_ref_kg": float(m_r[other].sum()),
            "mass_rel": rel(float(m_c[other].sum()), float(m_r[other].sum()), mass_floor),
        }
    )
    out["regions"] = regions
    out["region_mass_rel_max"] = max(x["mass_rel"] for x in regions)
    # runoff
    if runoff_c is not None and runoff_r is not None:
        R_r = float(runoff_r.sum())
        rf = max(1e9, 1e-3 * R_r)
        out["runoff_rel"] = rel(float(runoff_c.sum()), R_r, rf)
        rr = [rel(float(runoff_c[lab == j].sum()), float(runoff_r[lab == j].sum()), rf)
              for j in signif]  # fmt: skip
        rr.append(rel(float(runoff_c[other].sum()), float(runoff_r[other].sum()), rf))
        out["region_runoff_rel_max"] = max(rr)
    # IoU
    den = float(np.maximum(a_c, a_r).sum())
    if den == 0:
        out["iou_body"], out["iou_body_note"] = 1.0, "both_empty"
    else:
        out["iou_body"] = float(np.minimum(a_c, a_r).sum()) / den
    disp_c = (c["f"] >= 0.5) & (c["body_thickness_on_body_m"] > 10.0)
    disp_r = (r["f"] >= 0.5) & (r["body_thickness_on_body_m"] > 10.0)
    un = float(A[disp_c | disp_r].sum())
    if un == 0:
        out["iou_display"], out["iou_display_note"] = 1.0, "both_empty"
    else:
        out["iou_display"] = float(A[disp_c & disp_r].sum()) / un
    # sea level
    sle = lambda s: float((s["above_flotation_m"] * hex_area).sum()) * RHO_ICE / 1000.0 / ocean_area  # noqa: E731
    out["sle_c_m"], out["sle_r_m"] = sle(c), sle(r)
    out["sle_abs_m"] = abs(out["sle_c_m"] - out["sle_r_m"])
    # firn and snow
    F_r = float(r["firn_kg_cell"].sum())
    out["firn_mass_rel"] = rel(float(c["firn_kg_cell"].sum()), F_r, mass_floor)
    S_r = float(r["standalone_area_m2"].sum())
    out["standalone_area_rel"] = rel(float(c["standalone_area_m2"].sum()), S_r, area_floor)
    age_c = float(c["firn_age_kg_yr"].sum()) / max(float(c["firn_kg_cell"].sum()), 1e-30)
    age_r = float(r["firn_age_kg_yr"].sum()) / max(F_r, 1e-30)
    out["firn_age_yr"] = (age_c, age_r)
    out["firn_age_rel"] = rel(age_c, age_r, 1e-9)
    # local glaciers: detectable bodies below the sheet size

    def local_bodies(s, ice):
        lb, kk = components(ice, nbr)
        ar = np.bincount(lb[ice], weights=s["body_area_m2"][ice], minlength=kk) / 1e6
        keep = np.nonzero((ar >= DETECT_MIN_KM2) & (ar < SHEET_MIN_KM2))[0]
        return lb, keep

    lb_r, loc_r = local_bodies(r, ice_r)
    _, loc_c = local_bodies(c, ice_c)
    out["local_count"] = (int(loc_c.size), int(loc_r.size))
    out["local_count_diff"] = abs(int(loc_c.size) - int(loc_r.size))
    THR = dict(THRESHOLDS)
    THR["local_count_diff"] = max(2.0, 0.10 * loc_r.size)
    loc_cells = np.isin(lb_r, loc_r) & ice_r
    out["local_mass_rel"] = rel(float(m_c[loc_cells].sum()), float(m_r[loc_cells].sum()),
                                mass_floor)  # fmt: skip
    # lost major components of the reference
    lost = 0
    for j in np.nonzero(comp_mass >= 0.01 * M_r)[0]:
        if not ice_c[lab == j].any():
            lost += 1
    out["lost_major_components"] = lost
    lab_c, k_c = components(ice_c, nbr)
    new_c = [j for j in range(k_c) if not ice_r[lab_c == j].any()]
    out["new_components"] = len(new_c)
    out["lost_components_any"] = int(sum(1 for j in range(k) if not ice_c[lab == j].any()))
    # thickness on the union
    h_c = c["ice_kg"] / (RHO_ICE * A)
    h_r = r["ice_kg"] / (RHO_ICE * A)
    union = ice_c | ice_r
    err = np.abs(h_c - h_r)[union]
    mean_r = float(h_r[ice_r].mean()) if ice_r.any() else 0.0
    p95_r = float(np.percentile(h_r[ice_r], 95)) if ice_r.any() else 0.0
    out["thickness_mae_m"] = float(err.mean()) if err.size else 0.0
    out["thickness_rmse_m"] = float(np.sqrt((err**2).mean())) if err.size else 0.0
    out["thickness_p95_m"] = float(np.percentile(err, 95)) if err.size else 0.0
    out["thickness_p99_m"] = float(np.percentile(err, 99)) if err.size else 0.0
    out["thickness_mae_rel"] = out["thickness_mae_m"] / max(mean_r, 1e-9)
    out["thickness_p95_rel"] = out["thickness_p95_m"] / max(p95_r, 1e-9)
    # margins
    only_c = ice_c & ~ice_r
    only_r = ice_r & ~ice_c
    d = np.concatenate([hex_distance_to(only_c, ice_r, nbr), hex_distance_to(only_r, ice_c, nbr)])
    out["margin_cells"] = int(d.size)
    out["margin_p95_hex"] = float(np.percentile(d, 95)) if d.size else 0.0
    out["margin_max_hex"] = float(d.max()) if d.size else 0.0
    out["margin_p95_km"] = out["margin_p95_hex"] * float(grid["spacing_km"])
    # latitude / altitude bands
    lat = grid["lat"]
    z = grid["z"]

    def band_max(key, width):
        b = np.floor(key / width).astype(np.int64)
        b -= b.min()
        bc = np.bincount(b, weights=a_c, minlength=b.max() + 1)
        br = np.bincount(b, weights=a_r, minlength=b.max() + 1)
        return float(np.abs(bc - br).max()) / max(A_r, area_floor)

    out["band_lat_max_rel"] = band_max(lat, 5.0)
    out["band_alt_max_rel"] = band_max(z, 500.0)
    # finiteness / positivity
    out["finite_nonnegative"] = bool(
        np.all(np.isfinite(m_c)) and np.all(c["ice_kg"] >= 0) and np.all(c["firn_kg_cell"] >= 0)
    )
    return out, THR


def verdict(out, thr, scale=1.0):
    rows = []
    ok_all = True
    for k, t in thr.items():
        if k not in out or t is None:
            continue
        v = out[k]
        if k in MIN_KIND:
            lim = 1.0 - (1.0 - t) / scale
            ok = v >= lim
        else:
            lim = t / scale
            ok = v <= lim + 1e-12
        rows.append({"metric": k, "value": v, "limit": lim, "pass": bool(ok)})
        ok_all &= bool(ok)
    return ok_all, rows


def run_compare(cand, ref, scale: float = 1.0, time: float | None = None) -> dict:
    """The comparison of run folder ``cand`` with ``ref`` (``main`` without the printing)."""
    cdir, rdir = Path(cand), Path(ref)
    run_c, grid = load_run(cdir)
    run_r, _ = load_run(rdir)
    t = time if time is not None else run_c["time_yr"]
    c = snap_at(cdir, run_c, t)
    r = snap_at(rdir, run_r, t)
    ro_c = ro_r = None
    if (cdir / "runoff.npz").exists() and abs(run_r["time_yr"] - t) < 1e-6:
        if (rdir / "runoff.npz").exists():
            ro_c = np.load(cdir / "runoff.npz")["melt_kg"]
            ro_r = np.load(rdir / "runoff.npz")["melt_kg"]
    out, thr = metrics(c, r, grid, ro_c, ro_r)
    # trajectories
    tr = []
    for s in run_c["snapshots"]:
        if s["t"] > t + 1e-6:
            continue
        try:
            rs = snap_at(rdir, run_r, s["t"])
        except KeyError:
            continue
        cs = dict(np.load(cdir / s["file"]))
        m_r = float((rs["ice_kg"] + rs["firn_kg_cell"]).sum())
        a_r = float(rs["body_area_m2"].sum())
        tr.append(
            {
                "t": s["t"],
                "mass_rel": rel(float((cs["ice_kg"] + cs["firn_kg_cell"]).sum()), m_r,
                                max(1e12, 1e-3 * m_r)),
                "area_rel": rel(float(cs["body_area_m2"].sum()), a_r, max(100e6, 1e-3 * a_r)),
            }
        )  # fmt: skip
    out["trajectory"] = tr
    out["traj_mass_rel_max"] = max((x["mass_rel"] for x in tr), default=0.0)
    out["traj_area_rel_max"] = max((x["area_rel"] for x in tr), default=0.0)
    led = run_c["ledger"]
    out["ledger_relative_residual"] = float(led.get("relative_residual", np.nan))
    out["status"] = run_c["status"]
    ok, rows = verdict(out, thr, scale)
    ok &= out["finite_nonnegative"] and out["ledger_relative_residual"] < 1e-9
    ok &= run_c["status"] != "NUMERICAL_FAILURE"
    res = {"cand": str(cdir), "ref": str(rdir), "time_yr": t, "scale": scale,
           "pass": bool(ok), "rows": rows, "metrics": out}  # fmt: skip
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cand")
    ap.add_argument("ref")
    ap.add_argument("--json")
    ap.add_argument("--scale", type=float, default=1.0)
    ap.add_argument("--time", type=float, default=None)
    args = ap.parse_args(argv)
    res = run_compare(args.cand, args.ref, args.scale, args.time)
    if args.json:
        Path(args.json).write_text(json.dumps(res, indent=1, default=float))
    cdir, rdir, t, ok, rows = (
        Path(args.cand),
        Path(args.ref),
        res["time_yr"],
        res["pass"],
        res["rows"],
    )
    print(f"{cdir.name} vs {rdir.name} at t={t:g} (thresholds / {args.scale:g}): "
          f"{'PASS' if ok else 'FAIL'}")  # fmt: skip
    for row in rows:
        mark = "ok " if row["pass"] else "BAD"
        print(f"  {mark} {row['metric']:24s} {row['value']:.4g}  (limit {row['limit']:.4g})")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
