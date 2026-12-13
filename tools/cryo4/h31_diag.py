"""Cryo 4.0 H3.1 diagnosis of multiple steady states (docs/cryo4/BENCHMARK_PLAN.md 12.1).

    PYTHONPATH=src python tools/cryo4/h31_diag.py OUT CASE:RES:DT:START[:ORDER] ...

START is ``zero``, ``d0``, ``h3`` (H3 seed, frozen thresholds and A' params) or ``U``
(1.5 x the from-zero end state of the same CASE:RES:DT:ORDER, which must be in OUT).
ORDER is ``sf`` (production, source first) or ``tf`` (transport first, D4). Each trajectory
runs until the reference criterion of section 7.4 (mass drift <= 1e-4 over the last 10 % of
the time, mask unchanged) or 60 000 years. Untimed diagnostics, report only.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def _mod(name, path):
    sp = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(sp)
    sys.modules[name] = m
    sp.loader.exec_module(m)
    return m


ML = _mod("minilab", HERE.parent / "cryo3" / "minilab.py")
RF = _mod("refs", HERE.parent / "cryo3" / "refs.py")
from hexworld.cryo import seed_plus as SP  # noqa: E402
from hexworld.cryo import seed_select as SS  # noqa: E402


def tag_of(case, res, dt, start, order):
    return f"{case}_r{res:g}_dt{dt:g}_{start}_{order}"


def start_h(case, res, dt, start, order, out):
    g, bed, prob = ML.build(case, res)
    if start == "U":
        z = np.load(out / f"{tag_of(case, res, dt, 'zero', order)}.npz")["h"]
        return 1.5 * z
    if start == "h3":
        op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
        thr = SS.Thresholds(**json.loads((HERE / "h3_thresholds_frozen.json").read_text()))
        params = SP.SeedParams(**json.loads((HERE / "a2_params_frozen.json").read_text()))
        r = SS.seed_h3(
            g.geom,
            bed,
            prob.balance_at,
            op,
            lambda: ML.start_state("d0", g, prob, bed),
            thr,
            params,
        )
        return r.h
    return ML.start_state(start, g, prob, bed)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0])
    out.mkdir(parents=True, exist_ok=True)
    for spec in argv[1:]:
        parts = spec.split(":")
        case, res, dt, start = parts[0], float(parts[1]), float(parts[2]), parts[3]
        order = parts[4] if len(parts) > 4 else "sf"
        tag = tag_of(case, res, dt, start, order)
        if (out / f"{tag}.json").exists():
            continue
        ML.LIE_ORDER = "transport_first" if order == "tf" else "source_first"
        h0 = start_h(case, res, dt, start, order, out)
        r = RF.run(case, res, dt, 2000.0, 60000.0, 10.0, start, h0=h0)
        area = r["g"].geom.area_m2
        m = r["meta"]
        m.update(
            order=order,
            volume_m3=float((area * r["h"]).sum()),
            start_volume_m3=float((area * h0).sum()),
            ice_cells=int((r["h"] > 1.0).sum()),
        )
        np.savez_compressed(out / f"{tag}.npz", h=r["h"], times=r["times"], mass=r["mass"])
        (out / f"{tag}.json").write_text(json.dumps(m, indent=1))
        print(
            f"{tag} {m['status']} years {m['years']:g} vol {m['volume_m3']:.4e} "
            f"cells {m['ice_cells']} wall {m['wall_s']:.1f}s",
            flush=True,
        )
    ML.LIE_ORDER = "source_first"
    print("DIAG_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
