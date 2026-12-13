"""Cryo 4.0 H3 diagnostic probe (untimed), see docs/cryo4/REPORT_H3.md."""

import importlib.util
import json
import sys

import numpy as np

sys.path.insert(0, "src")


def mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


ML = mod("minilab", "tools/cryo3/minilab.py")
from hexworld.cryo import seed_plus as SP  # noqa: E402
from hexworld.cryo import seed_select as SS  # noqa: E402

S = sys.argv[1]
g, bed, prob = ML.build("W1", 75.0)
n = g.geom.n
A = g.geom.area_m2
op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
thr = SS.Thresholds(**json.load(open("tools/cryo4/h3_thresholds_frozen.json")))
params = SP.SeedParams(**json.load(open("tools/cryo4/a2_params_frozen.json")))
r = SS.seed_h3(
    g.geom, bed, prob.balance_at, op, lambda: ML.start_state("d0", g, prob, bed), thr, params
)
href = np.load(S + "/cryo4/h3/refs/W1_r75_dt10.npz")["h"]
land, no, ws = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)


def run(h, years, dt=10.0):
    t = 0.0
    out = {}
    while t < years - 1e-9:
        h, *_ = ML.lie_step(prob, g, h, dt, land, no, ws)
        t += dt
        if abs(t % 10000) < 1e-6:
            out[int(t)] = float((A * h).sum())
    return h, out


hA, trA = run(r.h.copy(), 60000)
print("A' path volume/ref:", {k: round(v / float((A * href).sum()), 5) for k, v in trA.items()})
d = hA - href
ice = (hA > 1) | (href > 1)
idx = np.argsort(-np.abs(d))[:8]
src = np.asarray(prob.source_of(hA))
srcr = np.asarray(prob.source_of(href))
fA, fR = np.asarray(prob.f_of(hA)), np.asarray(prob.f_of(href))
for i in idx:
    print(
        f"cell {i}: hA {hA[i]:8.1f} href {href[i]:8.1f} bed {bed[i]:7.1f}",
        f"srcA {src[i]:+.3f} srcR {srcr[i]:+.3f}",
        f"fA {fA[i]:.3f} fR {fR[i]:.3f}",
    )
print("cells differing >1 m:", int((np.abs(d) > 1).sum()), "of ice", int(ice.sum()))
# perturbation test: reference + the A' difference scaled 0.5 -> which state does it go to?
for a in (0.25, 0.5, 0.75):
    hp, tr = run(np.maximum(href + a * d, 0), 30000)
    print(
        "mix",
        a,
        "-> vol/ref",
        round(float((A * hp).sum() / (A * href).sum()), 5),
        "max|h-href|",
        round(float(np.abs(hp - href).max()), 1),
        "max|h-hA|",
        round(float(np.abs(hp - hA).max()), 1),
    )
np.savez(S + "/cryo4/h3/w175/fields.npz", hA=hA, href=href, seed=r.h, bed=bed)
