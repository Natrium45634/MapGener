"""Cryo 4.0 A′: why the operator check rejects a seed (cells with the largest tendency).

    PYTHONPATH=src python tools/cryo4/a2_diag.py CASE RES_KM OUT.npy

Prints the A′ seed cells with the largest |dh/dt| of the working operator and the volume
history of the surface iterations; saves the seed thickness. Diagnostic only (log 020).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location(
    "minilab", Path(__file__).resolve().parents[1] / "cryo3" / "minilab.py"
)
ML = importlib.util.module_from_spec(_spec)
sys.modules["minilab"] = ML
_spec.loader.exec_module(ML)

from hexworld.cryo import seed_plus as SP  # noqa: E402


def main(argv=None):
    a = argv or sys.argv[1:]
    case, res = a[0], float(a[1])
    frozen = Path(__file__).with_name("a2_params_frozen.json")
    params = SP.SeedParams(**json.load(open(frozen)))
    g, bed, prob = ML.build(case, res)
    op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
    h_d0 = ML.start_state("d0", g, prob, bed)
    r = SP.balance_flux_seed_v2(g.geom, bed, prob.balance_at, op, h_d0=h_d0, params=params)
    h = r.h
    _q, t = SP.operator_check(g.geom, h, op)
    f = np.asarray(prob.f_of(h))
    src = np.asarray(prob.source_of(h))
    print("cells", int((h > 0).sum()), "h max", float(h.max()))
    for i in np.argsort(-np.abs(t))[:8]:
        print(
            f"cell {i} h {h[i]:.1f} f {f[i]:.3f} bed {bed[i]:.1f} dh/dt {t[i]:.3g} src {src[i]:.3f}"
        )
    hist = [round(x.get("volume_m3", 0.0) / 1e9, 3) for x in r.budget["history"]]
    print("volume by iteration, km3:", hist)
    np.save(a[2], h)


if __name__ == "__main__":
    main()
