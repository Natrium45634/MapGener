"""Cryosphere 4.0 A4: compare runs of ``tools/cryo2/ref_run.py`` (BENCHMARK_PLAN section 15).

Each run directory holds ``run.json``, ``grid.npz``, the final ``snap_*.npz`` and
``runoff.npz`` (30-yr handoff window). The reference is a run directory of the same world.

Metric roles follow section 15.2: HARD and FUNCTIONAL are checked on every run; ACCEPTANCE
(STANDARD) only against a valid reference, otherwise the status is UNRESOLVED_REFERENCE and
the numbers are DIAGNOSTIC. A metric that cannot be computed is UNKNOWN, never a pass.

    python tools/cryo4/a4_compare.py OUT.json --ref DIR [--ref-valid] RUN_DIR [RUN_DIR ...]
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

RHO_ICE = 917.0
THIN_M = 1.0
SIGNIFICANT_SHARE = 0.01  # of the global ice mass
SIGNIFICANT_AREA_M2 = 1000.0e6
GONE_SHARE = 0.10  # a significant system keeps less than this share of its mass: disappeared

#: STANDARD tolerances of BENCHMARK_PLAN 15.2 (frozen before the runs)
TOL = {
    "global_mass_rel": 0.05,
    "system_mass_rel": 0.08,
    "system_small_m3": 0.01e9,
    "area_rel": 0.05,
    "nrms_thickness": 0.10,
    "iou_min": 0.90,
    "runoff_rel": 0.05,
    "basin_runoff_rel": 0.10,
    "basin_small_share": 0.001,
}


def _final_snapshot(d: Path):
    snaps = sorted(d.glob("snap_*.npz"))
    if not snaps:
        return None, None
    return snaps[-1].name, np.load(snaps[-1])


def _components(mask, nbr):
    """Connected components of ``mask`` on the neighbour table ``nbr`` (n, k), -1 = none."""
    n = mask.size
    lab = np.full(n, -1, np.int64)
    k = 0
    for s in np.nonzero(mask)[0]:
        if lab[s] >= 0:
            continue
        stack = [s]
        lab[s] = k
        while stack:
            c = stack.pop()
            for m in nbr[c]:
                if m >= 0 and mask[m] and lab[m] < 0:
                    lab[m] = k
                    stack.append(m)
        k += 1
    return lab, k


def _dilate(mask, nbr):
    out = mask.copy()
    idx = nbr[mask]
    out[idx[idx >= 0]] = True
    return out


def load(d: Path) -> dict:
    d = Path(d)
    rec = json.loads((d / "run.json").read_text())
    g = np.load(d / "grid.npz")
    name, snap = _final_snapshot(d)
    ro = np.load(d / "runoff.npz") if (d / "runoff.npz").exists() else None
    out = {"dir": str(d), "run": rec, "grid": g, "snap_name": name, "snap": snap, "runoff": ro}
    if snap is not None:
        A = np.asarray(g["A"], float)
        out["h"] = np.asarray(snap["ice_kg"], float) / (RHO_ICE * A)
        out["mass"] = np.asarray(snap["ice_kg"], float) + np.asarray(snap["firn_kg_cell"], float)
    return out


def _rel(a, b):
    return abs(a - b) / max(abs(b), 1e-30)


def compare(run: dict, ref: dict, ref_valid: bool, basin_id=None) -> dict:
    g = run["grid"]
    A = np.asarray(g["A"], float)
    nbr = np.asarray(g["nbr"])
    land = np.asarray(g["land"], bool)
    res: dict = {"role": "ACCEPTANCE" if ref_valid else "DIAGNOSTIC"}
    if run.get("snap") is None or ref.get("snap") is None:
        res["status"] = "UNKNOWN_NO_SNAPSHOT"
        return res
    h, hr = run["h"], ref["h"]
    m, mr = run["mass"], ref["mass"]
    M, Mr = float(m.sum()), float(mr.sum())
    res["global_mass_kg"] = M
    res["ref_global_mass_kg"] = Mr
    res["global_mass_rel"] = _rel(M, Mr)
    res["ice_only_mass_rel"] = _rel(float(run["snap"]["ice_kg"].sum()),
                                    float(ref["snap"]["ice_kg"].sum()))  # fmt: skip
    a = float(np.asarray(run["snap"]["body_area_m2"]).sum())
    ar = float(np.asarray(ref["snap"]["body_area_m2"]).sum())
    res["area_m2"], res["ref_area_m2"], res["area_rel"] = a, ar, _rel(a, ar)
    ice, icer = h > THIN_M, hr > THIN_M
    union = ice | icer
    inter = ice & icer
    res["iou"] = float(A[inter].sum() / A[union].sum()) if union.any() else 1.0
    if icer.any():
        res["nrms_thickness"] = float(
            np.sqrt(np.mean((h[union] - hr[union]) ** 2)) / max(float(hr[icer].mean()), 1e-9)
        )
    else:
        res["nrms_thickness"] = None
    # SLE (DIAGNOSTIC in STANDARD)
    hex_a = float(g["hex_area_m2"])
    ocean_a = float(g["ocean_area_m2"])

    def sle(s):
        return float(np.asarray(s["above_flotation_m"]).sum() * hex_a * RHO_ICE / 1000.0 / ocean_a)

    res["sle_m"], res["ref_sle_m"] = sle(run["snap"]), sle(ref["snap"])
    res["sle_diff_m"] = res["sle_m"] - res["ref_sle_m"]
    # systems of the reference; regional mass on the system dilated by one ring, all cells
    # (no thickness threshold: thin margin cells count, plan 15.2 / H3.1 note)
    lab, k = _components(icer, nbr)
    systems = []
    taken = np.zeros(lab.size, bool)
    for s in range(k):
        cells = lab == s
        reg = _dilate(cells, nbr) & ~taken
        taken |= reg
        ms_ref = float(mr[reg].sum())
        ms = float(m[reg].sum())
        area = float(A[cells].sum())
        vol_ref = ms_ref / RHO_ICE
        signif = ms_ref >= SIGNIFICANT_SHARE * Mr or area >= SIGNIFICANT_AREA_M2
        if vol_ref < TOL["system_small_m3"]:
            ok = abs(ms - ms_ref) / RHO_ICE <= TOL["system_small_m3"]
        else:
            ok = _rel(ms, ms_ref) <= TOL["system_mass_rel"]
        systems.append(dict(id=s, cells=int(cells.sum()), area_m2=area, ref_mass_kg=ms_ref,
                            mass_kg=ms, rel=_rel(ms, ms_ref), significant=bool(signif),
                            ok=bool(ok),
                            disappeared=bool(signif and ms < GONE_SHARE * ms_ref)))  # fmt: skip
    res["systems"] = systems
    res["systems_n"] = len(systems)
    res["systems_significant"] = sum(s["significant"] for s in systems)
    res["systems_failed"] = sum((not s["ok"]) for s in systems)
    res["systems_failed_significant"] = sum((not s["ok"]) and s["significant"] for s in systems)
    res["systems_max_rel_significant"] = max(
        [s["rel"] for s in systems if s["significant"]], default=0.0
    )
    res["disappeared"] = sum(s["disappeared"] for s in systems)
    # appeared: significant run systems with little reference mass on them
    lab_r, kr = _components(ice, nbr)
    appeared = 0
    for s in range(kr):
        cells = lab_r == s
        reg = _dilate(cells, nbr)
        ms = float(m[reg].sum())
        signif = ms >= SIGNIFICANT_SHARE * Mr or float(A[cells].sum()) >= SIGNIFICANT_AREA_M2
        if signif and float(mr[reg].sum()) < GONE_SHARE * ms:
            appeared += 1
    res["appeared"] = appeared
    # runoff (melt to the hydrosphere) and calving
    if run.get("runoff") is not None and ref.get("runoff") is not None:
        q, qr = np.asarray(run["runoff"]["melt_kg"]), np.asarray(ref["runoff"]["melt_kg"])
        Q, Qr = float(q.sum()), float(qr.sum())
        res["runoff_kg_yr"], res["ref_runoff_kg_yr"], res["runoff_rel"] = Q, Qr, _rel(Q, Qr)
        res["calving_kg_yr"] = float(np.asarray(run["runoff"]["calving_kg"]).sum())
        res["ref_calving_kg_yr"] = float(np.asarray(ref["runoff"]["calving_kg"]).sum())
        if basin_id is not None and np.any(basin_id >= 0):
            ok_b = basin_id >= 0
            nb = int(basin_id[ok_b].max()) + 1
            qb = np.bincount(basin_id[ok_b], weights=q[ok_b], minlength=nb)
            qbr = np.bincount(basin_id[ok_b], weights=qr[ok_b], minlength=nb)
            big = qbr >= TOL["basin_small_share"] * Qr
            relb = np.abs(qb - qbr) / np.maximum(qbr, 1e-30)
            small_ok = np.abs(qb - qbr) <= TOL["basin_small_share"] * Qr
            fail = np.where(big, relb > TOL["basin_runoff_rel"], ~small_ok)
            res["basins_with_runoff"] = int(((qb > 0) | (qbr > 0)).sum())
            res["basins_large"] = int(big.sum())
            res["basins_failed"] = int(fail.sum())
            res["basin_max_rel_large"] = float(relb[big].max()) if big.any() else 0.0
            res["basin_runoff_off_basin_share"] = float(q[~ok_b].sum() / max(Q, 1e-30))
        else:
            res["basins_failed"] = None
    else:
        res["runoff_rel"] = None
        res["basins_failed"] = None
    # biome proxy (DIAGNOSTIC): ice cover class changes on land
    f, fr = np.asarray(run["snap"]["f"], float), np.asarray(ref["snap"]["f"], float)
    land_a = float(A[land].sum())
    res["biome_proxy"] = {
        "ice_presence_changed_land_share": float(A[land & (ice != icer)].sum() / land_a),
        "cover_half_crossed_land_share": float(
            A[land & ((f >= 0.5) != (fr >= 0.5))].sum() / land_a
        ),  # fmt: skip
    }
    # verdict (STANDARD only against a valid reference)
    checks = {
        "global_mass": res["global_mass_rel"] <= TOL["global_mass_rel"],
        "system_mass": res["systems_failed"] == 0,
        "area": res["area_rel"] <= TOL["area_rel"],
        "nrms_thickness": res["nrms_thickness"] is not None
        and res["nrms_thickness"] <= TOL["nrms_thickness"],
        "iou": res["iou"] >= TOL["iou_min"],
        "runoff": res["runoff_rel"] is not None and res["runoff_rel"] <= TOL["runoff_rel"],
        "basin_runoff": res["basins_failed"] is not None and res["basins_failed"] == 0,
        "no_appear_disappear": res["appeared"] == 0 and res["disappeared"] == 0,
    }
    res["checks"] = checks
    if not ref_valid:
        res["status"] = "UNRESOLVED_REFERENCE"
    else:
        res["status"] = "PASS" if all(checks.values()) else "FAIL"
    return res


def run_record(r: dict) -> dict:
    j = r["run"]
    sm = j.get("seed_meta") or {}
    led = j.get("ledger", {})
    ice_cls = [s for s in sm.get("systems", []) if s.get("class") == "ICE_DOMINATED"]
    return {
        "dir": r["dir"],
        "init": j.get("init", "legacy"),
        "status": j.get("status"),
        "time_yr": j.get("time_yr"),
        "phases": j.get("phases"),
        "wall_build_s": j.get("wall_build_s"),
        "wall_seed_s": j.get("wall_seed_s"),
        "seed_timing_s": sm.get("timing_s"),
        "wall_refine_s": j.get("wall_refine_s", j.get("wall_spinup_s")),
        "snapshot_overhead_s": j.get("snapshot_overhead_s"),
        "handoff_s": j.get("handoff_s"),
        "stage_s": sum(
            float(j.get(k) or 0.0) for k in ("wall_build_s", "wall_seed_s", "handoff_s")
        )  # fmt: skip
        + float(j.get("wall_refine_s", j.get("wall_spinup_s")) or 0.0),
        "steps": j.get("steps"),
        "peak_rss_gb": j.get("peak_rss_gb"),
        "ledger_relative_residual": led.get("relative_residual"),
        "classes": sm.get("classes"),
        "seeds": sm.get("seeds"),
        "fallbacks_to_d0": sm.get("fallbacks_to_d0"),
        "systems_seeded": len(sm.get("systems", [])),
        "ice_dominated_cells": sum(int(s.get("cells", 0)) for s in ice_cls),
        "unknown_at_seed": sm.get("unknown_at_seed"),
        "state_sha": j.get("state_sha"),
        "snapshot": r["snap_name"],
    }


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--ref", required=True)
    ap.add_argument("--ref-valid", action="store_true")
    ap.add_argument("--ref-label", default="")
    args = ap.parse_args(argv)
    ref = load(Path(args.ref))
    out = {"ref": args.ref, "ref_label": args.ref_label, "ref_valid": args.ref_valid,
           "ref_status": ref["run"].get("status"), "tolerances": TOL, "runs": []}  # fmt: skip
    for d in args.runs:
        r = load(Path(d))
        bid = np.asarray(r["grid"]["basin_id"]) if "basin_id" in r["grid"].files else None
        rec = run_record(r)
        rec["vs_ref"] = compare(r, ref, args.ref_valid, bid)
        out["runs"].append(rec)
        v = rec["vs_ref"]
        print(f"{d}: {rec['status']} t={rec['time_yr']} stage={rec['stage_s']:.1f}s "
              f"mass={v.get('global_mass_rel', float('nan')):.4f} "
              f"iou={v.get('iou', float('nan')):.3f} -> {v.get('status')}")  # fmt: skip
    Path(args.out).write_text(json.dumps(out, indent=1, default=float))
    return 0


if __name__ == "__main__":
    sys.exit(main())
