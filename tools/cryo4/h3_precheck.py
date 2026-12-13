"""Cryo 4.0 H3: forcing and boundary pre-check of the W tasks (BENCHMARK_PLAN section 11.5).

    PYTHONPATH=src python tools/cryo4/h3_precheck.py OUT.json W1:25 W1:75 ...

(a) on the 2-cell ring at the closed window edge ``b(zb + 1500 m) < 0``; (b) W6:
``src(0) <= 0`` everywhere. Also reports the grid size, the accumulation at bed level and the
cost of one transient step (for the budget). No seed and no candidate is run here.
"""

from __future__ import annotations

import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "minilab", Path(__file__).resolve().parents[1] / "cryo3" / "minilab.py"
)
ML = importlib.util.module_from_spec(_spec)
sys.modules["minilab"] = ML
_spec.loader.exec_module(ML)

H_TEST = 1500.0


def check(case, res):
    g, bed, prob = ML.build(case, res)
    n = g.geom.n
    nb = g.nbr
    ring = (nb < 0).any(axis=1)
    for _ in range(1):  # widen to 2 cells
        ring = ring | np.array([ring[nb[i][nb[i] >= 0]].any() for i in range(n)])
    b_ring = np.asarray(prob.balance_at(bed + H_TEST), float)[ring]
    src0 = np.asarray(prob.source_of(np.zeros(n)), float)
    b_bed = np.asarray(prob.balance_at(bed), float)
    h = np.zeros(n)
    land, no, ws = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
    dt = float(ML.SCEN[case].get("dt", 1.0))
    h = np.where(src0 > 0, 50.0, 0.0)
    tic = time.perf_counter()
    for _ in range(5):
        h, _s, _u = ML.lie_step(prob, g, h, dt, land, no, ws)
    step_ms = (time.perf_counter() - tic) / 5 * 1e3
    out = dict(
        case=case,
        res_km=res,
        cells=int(n),
        ring_cells=int(ring.sum()),
        ring_b_at_zb_plus_1500_max=float(b_ring.max()),
        check_a_edge_bounded=bool(b_ring.max() < 0.0),
        src0_max=float(src0.max()),
        accumulation_cells_at_bed=int((b_bed > 0).sum()),
        bed_min=float(bed.min()),
        bed_max=float(bed.max()),
        step_ms_with_thin_ice=step_ms,
    )
    if case == "W6":
        out["check_b_no_ice"] = bool(src0.max() <= 0.0)
    return out


def main(argv=None):
    a = argv or sys.argv[1:]
    res = []
    for spec in a[1:]:
        c, r = spec.split(":")
        o = check(c, float(r))
        print(json.dumps(o))
        res.append(o)
    json.dump(res, open(a[0], "w"), indent=1)


if __name__ == "__main__":
    main()
