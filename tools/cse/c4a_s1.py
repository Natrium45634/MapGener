"""CSE C4a-1 (BENCHMARK_PLAN section 2): S1 plastic sheet geometry on a known contour against
the stored O2 equilibrium references of Cryo 4.0 (no new long references).

    python tools/cse/c4a_s1.py analytic OUT.json            # flat bed, circle, 25/40/75 km
    python tools/cse/c4a_s1.py fit OUT.json                 # tau on Y1@40 + Y2@75 only
    python tools/cse/c4a_s1.py eval OUT.json --tau-json TAU  # holdout, resolution, OOD
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools" / "cryo3"))
REF_Y = ROOT / "docs" / "cryo4" / "d" / "refs"
REF_W = Path("/tmp/claude-0/-home-user-MapGener/23310dff-d18c-5271-bddc-9fbae3326f36/"
             "scratchpad/cryo4/h3/refs")  # fmt: skip

DEV = (("Y1", 40), ("Y2", 75))
HOLDOUT = (("Y3", 25), ("Y4", 40), ("Y4", 75), ("Y5", 25))
RESOLUTION = (("Y1", 25), ("Y1", 75), ("Y2", 25))
OOD = (("W1", 25), ("W4", 25), ("W5", 25))
TAU_LO, TAU_HI = 10e3, 300e3
MAX_EVALS = 40


def _ring(g):
    from hexworld.cryo_state import sheet_s1 as S1

    return S1.second_ring(g.x, g.y, g.nbr)


def analytic(out):
    import minilab as ML

    from hexworld.cryo_state import sheet_s1 as S1

    R = 400e3
    tau = 100e3
    c = tau / (S1.RHO_ICE * S1.G)
    rec = {"R_km": 400, "tau_pa": tau, "cases": {}}
    for res in (25, 40, 75):
        g = ML.window(500, 500, res)
        r = np.hypot(g.x, g.y)
        body = r < R
        bed = np.zeros(g.geom.n)
        ring2, sp = _ring(g)
        t0 = time.perf_counter()
        s, H = S1.plastic_surface(g.x, g.y, g.nbr, ring2, body, bed, tau, sp)
        t = time.perf_counter() - t0
        exact = np.where(body, np.sqrt(2 * c * np.maximum(R - r, 0.0)), 0.0)
        nb_out = np.where(g.nbr >= 0, ~body[np.maximum(g.nbr, 0)], True).any(axis=1)
        inner = body & ~nb_out
        A = g.geom.area_m2
        rms = math.sqrt(float((A[inner] * (H[inner] - exact[inner]) ** 2).sum() / A[inner].sum()))
        mean_ex = float((A[inner] * exact[inner]).sum() / A[inner].sum())
        V, Ve = float((A * H).sum()), float((A * exact).sum())
        ok = rms / mean_ex <= 0.03 and abs(V / Ve - 1) <= 0.03
        rec["cases"][str(res)] = {"cells": int(body.sum()), "rms_rel_inner": rms / mean_ex,
                                  "volume_rel": V / Ve - 1, "s1_s": t,
                                  "max_rel_inner": float(np.max(np.abs(H[inner] - exact[inner])
                                                                / exact[inner])),
                                  "G4-2": "PASS" if ok else "FAIL"}  # fmt: skip
        print(res, rec["cases"][str(res)], flush=True)
    Path(out).write_text(json.dumps(rec, indent=1))


def load_case(case, res):
    import minilab as ML

    g, _bed, prob = ML.build(case, float(res))
    base = REF_Y if case.startswith("Y") else REF_W
    p = base / f"{case}_r{res}_dt10.npz"
    meta = json.loads((base / f"{case}_r{res}_dt10.json").read_text())
    href = np.load(p)["h"]
    f = np.asarray(prob.f_of(href), float)
    zb = np.asarray(prob.zb_of(href), float)
    body = f > 0
    Href = np.where(body, href / np.maximum(f, 1e-300), 0.0)
    return g, f, zb, body, href, Href, meta


def score(g, f, zb, body, href, Href, H, s):
    A = g.geom.area_m2
    w = A * f
    V, Vr = float((w * H).sum()), float((A * href).sum())
    mean_r = float((w * Href).sum() / w.sum())
    rms = math.sqrt(float((w * (H - Href) ** 2).sum() / w.sum()))
    sref = zb + Href
    srms = math.sqrt(float((w * (np.where(body, s, 0) - np.where(body, sref, 0)) ** 2).sum()
                           / w.sum()))  # fmt: skip
    return {"volume_rel": V / Vr - 1, "rms_thickness_rel": rms / mean_r, "surface_rms_m": srms,
            "body_cells": int(body.sum()), "mean_H_ref_m": mean_r}  # fmt: skip


def run_case(case, res, tau, repeat_check=False):
    from hexworld.cryo_state import sheet_s1 as S1

    g, f, zb, body, href, Href, meta = load_case(case, res)
    t0 = time.perf_counter()
    ring2, sp = _ring(g)
    t1 = time.perf_counter()
    s, H = S1.plastic_surface(g.x, g.y, g.nbr, ring2, body, zb, tau, sp)
    t2 = time.perf_counter()
    rec = score(g, f, zb, body, href, Href, H, s)
    rec.update({"case": f"{case}@{res}", "ref_status": meta.get("status"),
                "ref_wall_s": meta.get("wall_s"), "ring_s": t1 - t0, "s1_s": t2 - t1,
                "total_s": t2 - t0, "finite": bool(np.isfinite(H).all()),
                "nonneg": bool((H >= 0).all()),
                "interior_zero_not_nunatak": int((body & (H <= 0) & (s > zb + 1e-9)).sum()),
                "nunatak_cells": int((body & (H <= 0)).sum())})  # fmt: skip
    if repeat_check:
        s2, H2 = S1.plastic_surface(g.x, g.y, g.nbr, ring2, body, zb, tau, sp)
        rec["deterministic"] = bool(np.array_equal(H, H2) and np.array_equal(s, s2, equal_nan=True))
    return rec


def fit(out):
    cache = {cr: load_case(*cr) for cr in DEV}
    from hexworld.cryo_state import sheet_s1 as S1

    rings = {cr: _ring(cache[cr][0]) for cr in DEV}
    evals = []

    def obj(lt):
        tau = math.exp(lt)
        tot = 0.0
        for cr in DEV:
            g, f, zb, body, href, Href, _m = cache[cr]
            ring2, sp = rings[cr]
            s, H = S1.plastic_surface(g.x, g.y, g.nbr, ring2, body, zb, tau, sp)
            v = score(g, f, zb, body, href, Href, H, s)["volume_rel"]
            tot += math.log(1 + v) ** 2
        evals.append({"tau_pa": tau, "objective": tot})
        return tot

    a, b = math.log(TAU_LO), math.log(TAU_HI)
    gr = (math.sqrt(5) - 1) / 2
    c, d = b - gr * (b - a), a + gr * (b - a)
    fc, fd = obj(c), obj(d)
    while len(evals) < MAX_EVALS:
        if fc < fd:
            b, d, fd = d, c, fc
            c = b - gr * (b - a)
            fc = obj(c)
        else:
            a, c, fc = c, d, fd
            d = a + gr * (b - a)
            fd = obj(d)
    best = min(evals, key=lambda e: e["objective"])
    rec = {"dev": [f"{c}@{r}" for c, r in DEV], "tau_eff_pa": best["tau_pa"],
           "objective": best["objective"], "evaluations": len(evals), "trace": evals,
           "bounds_pa": [TAU_LO, TAU_HI],
           "at_bound": not TAU_LO * 1.05 <= best["tau_pa"] <= TAU_HI / 1.05}  # fmt: skip
    Path(out).write_text(json.dumps(rec, indent=1))
    print("tau_eff", best["tau_pa"], "obj", best["objective"])


def evaluate(out, tau_json):
    tau = json.loads(Path(tau_json).read_text())["tau_eff_pa"]
    rec = {"tau_eff_pa": tau, "groups": {}}
    for name, group in (("dev", DEV), ("holdout", HOLDOUT), ("resolution", RESOLUTION),
                        ("ood_report_only", OOD)):  # fmt: skip
        rows = []
        for case, res in group:
            r = run_case(case, res, tau, repeat_check=True)
            r["G4-3"] = ("PASS" if abs(r["volume_rel"]) <= 0.05 and r["rms_thickness_rel"] <= 0.10
                         else "FAIL")  # fmt: skip
            rows.append(r)
            print(name, r["case"], round(r["volume_rel"], 4), round(r["rms_thickness_rel"], 4),
                  round(r["s1_s"], 4), flush=True)  # fmt: skip
        rec["groups"][name] = rows
    gate = [r for k in ("holdout", "resolution") for r in rec["groups"][k]]
    g41 = all(r["finite"] and r["nonneg"] and r["interior_zero_not_nunatak"] == 0
              and r["deterministic"] for k in rec["groups"] for r in rec["groups"][k])  # fmt: skip
    vols = [abs(r["volume_rel"]) for r in gate]
    rmss = [r["rms_thickness_rel"] for r in gate]
    g43 = all(r["G4-3"] == "PASS" for r in gate)
    partial = (not g43) and np.median(vols) <= 0.05 and np.median(rmss) <= 0.10 and \
        max(vols) <= 0.10 and max(rmss) <= 0.20  # fmt: skip
    t25 = [r for r in gate if r["case"].endswith("@25")]
    g44 = all(r["s1_s"] <= 0.5 and r["s1_s"] <= 0.05 * r["ref_wall_s"] for r in t25)
    rec["gates"] = {"G4-1": "PASS" if g41 else "FAIL",
                    "G4-3": "PASS" if g43 else ("PARTIAL" if partial else "FAIL"),
                    "G4-4": "PASS" if g44 else "FAIL",
                    "G4-4_rows": [(r["case"], r["s1_s"], r["ref_wall_s"])
                                  for r in t25]}  # fmt: skip
    Path(out).write_text(json.dumps(rec, indent=1, default=float))
    print(json.dumps(rec["gates"]))


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("analytic", "fit", "eval"))
    ap.add_argument("out")
    ap.add_argument("--tau-json")
    a = ap.parse_args(argv)
    if a.cmd == "analytic":
        analytic(a.out)
    elif a.cmd == "fit":
        fit(a.out)
    else:
        evaluate(a.out, a.tau_json)


if __name__ == "__main__":
    main()
