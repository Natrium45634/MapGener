"""Cryo 4.0 H3: calibration of the classifier thresholds (BENCHMARK_PLAN section 11.4).

    PYTHONPATH=src python tools/cryo4/h3_calib.py OUT_DIR CASE:RES [CASE:RES ...]
    python tools/cryo4/h3_calib.py --derive OUT.json DIR [DIR ...]

The first form writes, per calibration task, the systems, their features (before A′) and the
label U (A′ built on the system alone; not part of any timed seed). The second applies the
threshold rule of section 11.4 to all recorded systems and writes the frozen thresholds.
"""

from __future__ import annotations

import importlib.util
import json
import math
import sys
import time
from pathlib import Path

_spec = importlib.util.spec_from_file_location(
    "minilab", Path(__file__).resolve().parents[1] / "cryo3" / "minilab.py"
)
ML = importlib.util.module_from_spec(_spec)
sys.modules["minilab"] = ML
_spec.loader.exec_module(ML)

from hexworld.cryo import seed_plus as SP  # noqa: E402
from hexworld.cryo import seed_select as SS  # noqa: E402

BAND = 1.25
A2_PARAMS = Path(__file__).with_name("a2_params_frozen.json")


def evaluate(case, res):
    params = SP.SeedParams(**json.load(open(A2_PARAMS)))
    g, bed, prob = ML.build(case, res)
    n = g.geom.n
    op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
    tic = time.perf_counter()
    out = dict(case=case, res_km=res, cells=int(n))
    if SS.no_new_ice(op, n):
        out["no_ice"] = True
        out["systems"] = []
        return out
    h_d0 = ML.start_state("d0", g, prob, bed)
    _labels, feats, _h = SS.label_systems(g.geom, bed, prob.balance_at, op, h_d0, params)
    out["no_ice"] = False
    out["systems"] = feats
    out["wall_s"] = time.perf_counter() - tic
    return out


def derive(dirs):
    rows = []
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            r = json.load(open(p))
            for s in r.get("systems", []):
                if s["d0_cells"] > 0:  # rule input: systems with a D0 seed (section 11.4)
                    rows.append(dict(task=f"{r['case']}@{r['res_km']:g}", **s))
    res = dict(systems=len(rows), features={})
    best = None
    for feat in ("rho", "pi"):
        u = [r[feat] for r in rows if r["usable"] and math.isfinite(r[feat])]
        nu = [r[feat] for r in rows if not r["usable"] and math.isfinite(r[feat])]
        if not u or not nu:
            res["features"][feat] = dict(n_usable=len(u), n_not=len(nu), separable=None)
            continue
        lo, hi = max(nu), min(u)
        gap = math.log(hi / lo) if lo > 0 and hi > 0 else float("-inf")
        res["features"][feat] = dict(
            n_usable=len(u), n_not=len(nu), lo=lo, hi=hi, log_gap=gap, separable=lo < hi
        )
        if best is None or gap > res["features"][best]["log_gap"]:
            best = feat
    if best is None:
        res["thresholds"] = None
        return res
    fz = res["features"][best]
    lo, hi = fz["lo"], fz["hi"]
    if lo < hi:  # separable: MIXED on the gap widened by BAND
        ice_max, bed_min = lo / BAND, hi * BAND
    else:  # overlap: MIXED on the overlap widened by BAND
        ice_max, bed_min = hi / BAND, lo * BAND
    res["thresholds"] = dict(feature=best, ice_max=ice_max, bed_min=bed_min)
    # secondary features: separation only (report)
    for feat in ("aar_bed", "accumulation_components", "d0_share", "bed_relief_m", "cells"):
        u = [r[feat] for r in rows if r["usable"]]
        nu = [r[feat] for r in rows if not r["usable"]]
        res["features"][feat] = dict(
            usable_min=min(u) if u else None,
            usable_max=max(u) if u else None,
            not_min=min(nu) if nu else None,
            not_max=max(nu) if nu else None,
        )
    res["rows"] = [
        {k: r[k] for k in ("task", "system", "rho", "pi", "usable", "J_a2", "J_d0", "osc_a2")}
        for r in rows
    ]
    return res


def main(argv=None):
    a = argv or sys.argv[1:]
    if a[0] == "--derive":
        r = derive(a[2:])
        json.dump(r, open(a[1], "w"), indent=1)
        print(json.dumps({k: v for k, v in r.items() if k != "rows"}, indent=1))
        return
    out = Path(a[0])
    out.mkdir(parents=True, exist_ok=True)
    for spec in a[1:]:
        c, r = spec.split(":")
        p = out / f"{c}_r{float(r):g}.json"
        if p.exists():
            continue
        res = evaluate(c, float(r))
        json.dump(res, open(p, "w"), indent=1, default=float)
        print(
            c,
            r,
            "no_ice" if res["no_ice"] else "",
            [
                (s["system"], s["cells"], round(s["rho"], 3), round(s["pi"], 2), s["usable"])
                for s in res["systems"]
            ],
            f"{res.get('wall_s', 0):.1f}s",
            flush=True,
        )


if __name__ == "__main__":
    main()
