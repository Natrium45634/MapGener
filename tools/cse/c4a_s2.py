"""CSE C4a-1, second candidate S2 (BENCHMARK_PLAN section 4): balance-flux dome on a known area
against exact solutions and the stored O2 equilibrium references of Cryo 4.0.

    python tools/cse/c4a_s2.py analytic OUT.json    # Vialov 25/40/75 km, EISMINT radial 25 km
    python tools/cse/c4a_s2.py dev OUT.json         # Y1@40, Y2@75 (code debugging only)
    python tools/cse/c4a_s2.py eval OUT.json        # holdout, resolution, OOD (report only)

Every configuration is run twice (determinism); the operator residual of O2 at the S2 state is
a diagnostic.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "cryo3"))
sys.path.insert(0, str(ROOT / "tools" / "cse"))

DEV = (("Y1", 40), ("Y2", 75))
HOLDOUT = (("Y3", 25), ("Y4", 40), ("Y4", 75), ("Y5", 25))
RESOLUTION = (("Y1", 25), ("Y1", 75), ("Y2", 25))
OOD = (("W1", 25),)  # W5@25 dropped to stay within 15 configurations (log 025)


def _run(g, allowed, op):
    from hexworld.cryo_state import sheet_s1 as S1
    from hexworld.cryo_state import sheet_s2 as S2

    t0 = time.perf_counter()
    ring2, _sp = S1.second_ring(g.x, g.y, g.nbr)
    t_ring = time.perf_counter() - t0
    r1 = S2.build_sheet(g.geom, g.x, g.y, g.nbr, ring2, allowed, op)
    r2 = S2.build_sheet(g.geom, g.x, g.y, g.nbr, ring2, allowed, op)
    det = bool(np.array_equal(r1.h, r2.h) and np.array_equal(r1.s, r2.s))
    return r1, det, t_ring


def _hard(r, allowed):
    led = r.ledger
    return {
        "finite": bool(np.isfinite(r.h).all() and np.isfinite(r.s).all()),
        "nonneg": bool((r.h >= 0).all()),
        "ice_outside_area": int(((r.h > 0) & ~allowed).sum()),
        "closure_rel": led.get("closure_rel"),
        "blocked_m3_yr": led.get("blocked_m3_yr"),
        "status": r.status,
    }


def _hard_ok(hd, det):
    return bool(
        hd["finite"]
        and hd["nonneg"]
        and hd["ice_outside_area"] == 0
        and abs(hd["closure_rel"]) <= 1e-9
        and hd["status"] == "CONVERGED"
        and det
    )


def _common(r, det, t_ring):
    return {
        "status": r.status,
        "iterations": r.iterations,
        "deterministic": det,
        "ledger": r.ledger,
        "history": r.history,
        "timings_s": r.timings,
        "ring2_s": t_ring,
        "s2_s": r.timings["total_s"],
    }


def analytic(out):
    import minilab as ML

    rec = {"cases": {}}
    gam = ML.gamma()
    for name, res in (("vialov", 25), ("vialov", 40), ("vialov", 75), ("eismint", 25)):
        g = ML.window(500, 500, res) if name == "vialov" else ML.window(800, 800, res)
        r = np.hypot(g.x, g.y)
        n = g.geom.n
        if name == "vialov":
            L, M = 400e3, 0.3
            exact = ML.vialov(r, M=M, L=L, gam=gam)
            body = r < L
            allowed = body
            b = np.full(n, M)
        else:
            rr, Hr, R = ML.radial_steady(ML.eismint_mm_b, gam=gam)
            exact = np.interp(r, rr, Hr, right=0.0)
            body = r < R
            allowed = r < R + res * 1e3
            b = ML.eismint_mm_b(r)
        one = np.ones(n)
        bed = np.zeros(n)
        op = SimpleNamespace(f_of=lambda h, _o=one: _o, zb_of=lambda h, _b=bed: _b,
                             source_of=lambda h, _b=b: _b)  # fmt: skip
        res_, det, t_ring = _run(g, allowed, op)
        H = res_.h
        A = g.geom.area_m2
        nb_out = np.where(g.nbr >= 0, ~body[np.maximum(g.nbr, 0)], True).any(axis=1)
        inner = body & ~nb_out
        rms = math.sqrt(float((A[inner] * (H[inner] - exact[inner]) ** 2).sum() / A[inner].sum()))
        mean_ex = float((A[inner] * exact[inner]).sum() / A[inner].sum())
        V, Ve = float((A * H).sum()), float((A * exact).sum())
        hd = _hard(res_, allowed)
        row = {
            "cells": int(body.sum()),
            "rms_rel_inner": rms / mean_ex,
            "volume_rel": V / Ve - 1,
            "max_rel_inner": float(np.max(np.abs(H[inner] - exact[inner]) / exact[inner])),
            "ice_cells": int((H > 0).sum()),
            "exact_cells": int(body.sum()),
            "hard": hd,
            "G5-1": "PASS" if _hard_ok(hd, det) else "FAIL",
        }
        row["G5-2"] = (
            "PASS" if (row["rms_rel_inner"] <= 0.03 and abs(V / Ve - 1) <= 0.03) else "FAIL"
        )
        row.update(_common(res_, det, t_ring))
        key = f"{name}@{res}"
        rec["cases"][key] = row
        print(key, row["G5-1"], row["G5-2"], round(row["rms_rel_inner"], 4),
              round(row["volume_rel"], 4), res_.status, res_.iterations,
              round(row["s2_s"], 3), flush=True)  # fmt: skip
    Path(out).write_text(json.dumps(rec, indent=1, default=float))


def task(case, res):
    from c4a_s1 import load_case

    from hexworld.cryo.seed_plus import OperatorView, operator_check

    g, f_ref, zb, body, href, Href, meta = load_case(case, res)
    import minilab as ML

    _g, _bed, prob = ML.build(case, float(res))
    op = SimpleNamespace(f_of=prob.f_of, zb_of=prob.zb_of, source_of=prob.source_of)
    r, det, t_ring = _run(g, body, op)
    A = g.geom.area_m2
    w = A * f_ref
    V, Vr = float((A * r.h).sum()), float((A * href).sum())
    a_s, a_r = float((A * r.f).sum()), float((A * f_ref).sum())
    mean_r = float((w * Href).sum() / w.sum())
    rms = math.sqrt(float((w * (r.H - Href) ** 2).sum() / w.sum()))
    ice, ref_ice = r.h > 0, href > 0
    iou = float(A[ice & ref_ice].sum() / max(A[ice | ref_ice].sum(), 1e-30))
    sref = zb + Href
    srms = math.sqrt(float((w * (np.where(body, r.s, 0) - np.where(body, sref, 0)) ** 2).sum()
                           / w.sum()))  # fmt: skip
    hd = _hard(r, body)
    chk, _tend = operator_check(g.geom, r.h, OperatorView(prob.f_of, prob.zb_of, prob.source_of))
    row = {
        "case": f"{case}@{res}",
        "volume_rel": V / Vr - 1,
        "area_rel": a_s / a_r - 1,
        "rms_thickness_rel": rms / mean_r,
        "iou": iou,
        "surface_rms_m": srms,
        "mean_H_ref_m": mean_r,
        "area_cells": int(body.sum()),
        "ice_cells": int(ice.sum()),
        "ref_status": meta.get("status"),
        "ref_wall_s": meta.get("wall_s"),
        "hard": hd,
        "G5-1": "PASS" if _hard_ok(hd, det) else "FAIL",
        "operator_residual": {
            k: chk.get(k)
            for k in (
                "J",
                "net_over_acc",
                "p95_rel",
                "p99_rel",
                "max_rel",
                "integrated_abs_over_acc",
                "bare_positive_m3",
            )
        },  # fmt: skip
    }
    row["G5-3"] = (
        "PASS"
        if abs(row["volume_rel"]) <= 0.05
        and abs(row["area_rel"]) <= 0.05
        and row["rms_thickness_rel"] <= 0.10
        and iou >= 0.90
        else "FAIL"
    )
    row.update(_common(r, det, t_ring))
    print(row["case"], row["G5-1"], row["G5-3"], round(row["volume_rel"], 4),
          round(row["area_rel"], 4), round(row["rms_thickness_rel"], 4), round(iou, 3),
          r.status, r.iterations, round(row["s2_s"], 3), flush=True)  # fmt: skip
    return row


def run_group(out, groups):
    rec = {"groups": {}}
    for name, group in groups:
        rec["groups"][name] = [task(c, r) for c, r in group]
    if "holdout" in rec["groups"]:
        gate = rec["groups"]["holdout"] + rec["groups"]["resolution"]
        allr = [r for k in rec["groups"] for r in rec["groups"][k]]
        t25 = [r for r in gate if r["case"].endswith("@25")]
        rec["gates"] = {
            "G5-1": "PASS" if all(r["G5-1"] == "PASS" for r in allr) else "FAIL",
            "G5-3": "PASS" if all(r["G5-3"] == "PASS" for r in gate) else "FAIL",
            "G5-4": "PASS"
            if all(r["s2_s"] <= 0.5 and r["s2_s"] <= 0.05 * r["ref_wall_s"] for r in t25)
            else "FAIL",  # fmt: skip
            "G5-4_rows": [(r["case"], r["s2_s"], r["ref_wall_s"]) for r in t25],
        }
        print(json.dumps(rec["gates"]))
    Path(out).write_text(json.dumps(rec, indent=1, default=float))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("analytic", "dev", "eval"))
    ap.add_argument("out")
    a = ap.parse_args(argv)
    if a.cmd == "analytic":
        analytic(a.out)
    elif a.cmd == "dev":
        run_group(a.out, (("dev", DEV),))
    else:
        run_group(a.out, (("holdout", HOLDOUT), ("resolution", RESOLUTION),
                          ("ood_report_only", OOD)))  # fmt: skip


if __name__ == "__main__":
    main()
