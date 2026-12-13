"""Cryo 4.0 H3 diagnostic probe (untimed), see docs/cryo4/REPORT_H3.md."""

import importlib.util
import json
import sys

import numpy as np

sys.path.insert(0, "src")
sp = importlib.util.spec_from_file_location("minilab", "tools/cryo3/minilab.py")
ML = importlib.util.module_from_spec(sp)
sys.modules["minilab"] = ML
sp.loader.exec_module(ML)
from hexworld.cryo import seed_plus as SP  # noqa: E402
from hexworld.cryo import seed_select as SS  # noqa: E402

g, bed, prob = ML.build("S-cplx", 4.0)
op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
thr = SS.Thresholds(**json.load(open("tools/cryo4/h3_thresholds_frozen.json")))
params = SP.SeedParams(**json.load(open("tools/cryo4/a2_params_frozen.json")))
r = SS.seed_h3(
    g.geom, bed, prob.balance_at, op, lambda: ML.start_state("d0", g, prob, bed), thr, params
)
q, tend = SP.operator_check(g.geom, r.h, op)
h = r.h
ice = h > 0
A = g.geom.area_m2
t2 = tend[ice] ** 2
order = np.argsort(-t2)
cum = np.cumsum(t2[order]) / t2.sum()
print(
    "J",
    q["J"],
    "ice cells",
    int(ice.sum()),
    "cells for 50/90/99% of sum tend^2:",
    [int(np.searchsorted(cum, x)) + 1 for x in (0.5, 0.9, 0.99)],
)
idx = np.where(ice)[0][order[:5]]
f = np.asarray(prob.f_of(h))
src = np.asarray(prob.source_of(h))
for i in idx:
    print(f"cell {i}: h {h[i]:.2f} f {f[i]:.3f} src {src[i]:+.3f} tend {tend[i]:+.2f} m/yr")
vol_rate = float((A * tend)[ice].sum())
acc = float((A * np.maximum(src, 0)).sum())
print(
    "global dV/dt / accumulation:",
    vol_rate / acc,
    "mean|b| on ice",
    float(np.mean(np.abs(src[ice]))),
)
print("thin cells h<1m among ice:", int(((h > 0) & (h < 1)).sum()))
