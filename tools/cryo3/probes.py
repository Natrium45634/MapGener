"""Diagnostics behind DECISION_LOG 018, 020 and the transient time-to-tolerance.

    PYTHONPATH=src python tools/cryo3/probes.py window RUN_DIR OUT.json
    PYTHONPATH=src python tools/cryo3/probes.py d1 OUT.json
    PYTHONPATH=src python tools/cryo3/probes.py ttol REF_DIR OUT.json

``window``: check-window drift of steady solutions against the step of the checking Lie
transient (splitting error of the check itself). ``d1``: the first continuation stage of D1
(eps = 1) on V05 with the production operator O2 and with f ≡ 1 (V05o1), with and without
Anderson mixing. ``ttol``: earliest time after which a transient reference stays within the
V05 tolerance (volume 1 %, area 2 %) of its final state, and the wall time to reach it.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).parent
_spec = importlib.util.spec_from_file_location("analyze", _here / "analyze.py")
AN = importlib.util.module_from_spec(_spec)
sys.modules["analyze"] = AN
_spec.loader.exec_module(AN)
ML = AN.ML
from hexworld.cryo import steady as ST  # noqa: E402

WINDOW_CASES = (
    ("V04_r4_d1_zero", "V04", 4.0, ((1.0, 500), (0.25, 500), (0.0625, 500))),
    ("V04_r2_d1_zero", "V04", 2.0, ((1.0, 500), (0.25, 500))),
    ("V09_r50_d3_zero", "V09", 50.0, ((10.0, 5000), (2.5, 5000), (1.0, 5000))),
)


def window(run_dir, out):
    res = {}
    for tag, case, rk, cfg in WINDOW_CASES:
        h0 = np.load(Path(run_dir) / f"{tag}.npz")["h"]
        g, _bed, prob = ML.build(case, rk)
        n = g.geom.n
        land, no, ws = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
        href = ML.reference(case, g)
        for dt, years in cfg:
            x, t = h0.copy(), 0.0
            while t < years - 1e-9:
                x, _s, _u = ML.lie_step(prob, g, x, dt, land, no, ws)
                t += dt
            res[f"{tag}_dt{dt:g}"] = dict(window=AN.geo(g, x, h0), end_vs_exact=AN.geo(g, x, href))
            w = res[f"{tag}_dt{dt:g}"]["window"]
            print(tag, dt, f"dV {w['volume_rel']:.2e} dA {w['area_rel']:.2e} iou {w['iou']:.3f}")
    Path(out).write_text(json.dumps(res, indent=1))


def d1(out):
    res = []
    for case in ("V05", "V05o1"):
        g, bed, prob = ML.build(case, 4.0)
        A = g.geom.area_m2
        for anderson in (5, 0):
            for relax in (0.5, 0.2):
                opt = ST.Options()
                opt.anderson, opt.relax, opt.max_iter, opt.stall = anderson, relax, 400, 100
                cnt = ST.Counters()
                h0 = np.zeros(g.geom.n)
                h, ok, why, worst = ST.inner_solve(prob, h0, None, ST.INF, 1.0, opt, cnt)
                r, _q, s = ST.residual(prob, h, None, ST.INF, 1.0)
                _v, vi, vf = ST.comp_norm(prob, h, r)
                i = int(np.argmax(np.where(h > 0, np.abs(r) / A, np.maximum(-r / A, 0))))
                row = dict(
                    case=case,
                    anderson=anderson,
                    relax=relax,
                    ok=ok,
                    reason=why,
                    iterations=cnt.iterations,
                    worst=worst,
                    ice=vi,
                    free=vf,
                    worst_cell=dict(
                        h=float(h[i]),
                        src=float(s[i]),
                        bed=float(bed[i]),
                        r_km=float(np.hypot(g.x[i], g.y[i]) / 1e3),
                        window_edge=bool((g.nbr[i] < 0).any()),
                    ),
                )
                res.append(row)
                print(case, anderson, relax, ok, why, cnt.iterations, f"{worst:.3f}")
    Path(out).write_text(json.dumps(res, indent=1, default=float))


def ttol_of(t, m, a, vm=0.01, va=0.02):
    ok = (np.abs(m - m[-1]) <= vm * abs(m[-1])) & (np.abs(a - a[-1]) <= va * max(a[-1], 1.0))
    bad = np.where(~ok)[0]
    if bad.size == 0:
        return float(t[0])
    return float(t[bad[-1] + 1]) if bad[-1] + 1 < t.size else float("nan")


def ttol(ref_dir, out):
    res = {}
    for f in sorted(Path(ref_dir).glob("*.json")):
        meta = json.loads(f.read_text())
        z = np.load(f.with_suffix(".npz"))
        t_tol = ttol_of(z["times"], z["mass"], z["area"])
        res[f.stem] = dict(
            status=meta["status"],
            years=meta["years"],
            wall_s=meta["wall_s"],
            t_tol_years=t_tol,
            wall_to_tol_s=meta["wall_s"] * t_tol / meta["years"],
        )
        r = res[f.stem]
        print(f.stem, r["status"], r["t_tol_years"], f"{r['wall_to_tol_s']:.1f}")
    Path(out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    cmd = sys.argv[1]
    {"window": window, "d1": d1, "ttol": ttol}[cmd](*sys.argv[2:])
