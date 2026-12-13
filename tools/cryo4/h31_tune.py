"""Cryo 4.0 H3.1: GC parameter choice on the development tasks (BENCHMARK_PLAN 12.2).

    PYTHONPATH=src python tools/cryo4/h31_tune.py OUT --refs DIR [DIR ...] [--count-only]

Builds the GC seed for every parameter set of the family on every development task, groups
identical seeds (an identical seed gives an identical run), and for each distinct seed runs
the H2/H3 runner (``h2.py``, cap 5000 yr) and, on the W tasks, the run to equilibrium from
the seed (branch check, 60 000 yr cap). Writes ``tune.json`` with the selection of 12.2.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h31_diag as HD  # noqa: E402

ML, RF, SP, SS = HD.ML, HD.RF, HD.SP, HD.SS
DEV = (("W1", 50.0), ("W1", 75.0), ("W1", 100.0), ("W1", 25.0), ("V05", 4.0), ("S-val", 4.0))
GRID = [
    dict(k=k, s=s, u_max=u) for k, s, u in itertools.product((1, 2, 3), (0.0, 0.5), (0.1, 0.2, 1.0))
]


def seed(case, res, p):
    g, bed, prob = ML.build(case, res)
    op = SP.OperatorView(prob.f_of, prob.zb_of, prob.source_of)
    thr = SS.Thresholds(**json.loads((HERE / "h3_thresholds_frozen.json").read_text()))
    params = SP.SeedParams(**json.loads((HERE / "a2_params_frozen.json").read_text()))
    r = SS.seed_gc(
        g.geom, bed, prob.balance_at, op, lambda: ML.start_state("d0", g, prob, bed), thr,
        params, SS.GCParams(**p),
    )  # fmt: skip
    return r


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--refs", nargs="+", required=True)
    ap.add_argument("--count-only", action="store_true")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows, distinct = [], {}
    for case, res in DEV:
        for i, p in enumerate(GRID):
            r = seed(case, res, p)
            hsh = hashlib.sha1(np.round(r.h, 9).tobytes()).hexdigest()[:12]
            key = (case, res, hsh)
            distinct.setdefault(key, i)
            gcs = [(f.get("seed"), f.get("gc"), f.get("gc_ring_share")) for f in r.systems]
            rows.append(dict(case=case, res=res, set=i, params=p, seed_hash=hsh, systems=gcs))
    print("distinct seeds:", len(distinct), "of", len(rows), flush=True)
    if a.count_only:
        json.dump(dict(rows=rows, distinct=len(distinct)), open(out / "count.json", "w"), indent=1)
        return 0
    res_by_key = {}
    for (case, res, hsh), i in distinct.items():
        pf = out / f"gc_{i}.json"
        pf.write_text(json.dumps(GRID[i]))
        jf = out / f"{case}_r{res:g}_{hsh}.json"
        if not jf.exists():
            cmd = [sys.executable, str(HERE / "h2.py"), case, f"{res:g}", "gc", str(jf),
                   "--params", str(HERE / "a2_params_frozen.json"),
                   "--thresholds", str(HERE / "h3_thresholds_frozen.json"),
                   "--gc", str(pf), "--refs", *a.refs]  # fmt: skip
            subprocess.run(cmd, check=True)
        d = json.load(open(jf))
        e = dict(final=d.get("final_vs_ref_pass"), t_target=d["target"]["time_s"],
                 is_pass=d.get("is_state_vs_ref_pass"))  # fmt: skip
        if case == "W1":  # branch check: run to equilibrium from the seed
            bf = out / f"{case}_r{res:g}_{hsh}_eq.json"
            if not bf.exists():
                h0 = seed(case, res, GRID[i]).h
                rr = RF.run(case, res, 10.0, 2000.0, 60000.0, 10.0, "gc", h0=h0)
                g = rr["g"]
                href, _st, _p = HD_ref(case, res, a.refs)
                ok, m = _vs_ref(case, g, rr["h"], href)
                bf.write_text(json.dumps(dict(status=rr["meta"]["status"], pass_=ok, m=m),
                                         default=float))  # fmt: skip
            b = json.load(open(bf))
            e["equilibrium_pass"] = bool(b["pass_"]) and b["status"] == "equilibrium"
        res_by_key[(case, res, hsh)] = e
    sel = []
    for i, p in enumerate(GRID):
        ev = [res_by_key[(r["case"], r["res"], r["seed_hash"])] for r in rows if r["set"] == i]
        ok = all(x["final"] and x.get("equilibrium_pass", True) for x in ev)
        tt = [x["t_target"] for x in ev]
        med = float(np.median([t for t in tt if t is not None])) if all(
            t is not None for t in tt) else None  # fmt: skip
        sel.append(dict(set=i, params=p, all_dev_pass=ok, median_time_to_tol_s=med,
                        per_task=ev))  # fmt: skip
    cand = [x for x in sel if x["all_dev_pass"] and x["median_time_to_tol_s"] is not None]
    cand.sort(key=lambda x: (x["median_time_to_tol_s"], x["params"]["k"], -x["params"]["s"]))
    json.dump(dict(rows=rows, sets=sel, chosen=cand[0] if cand else None),
              open(out / "tune.json", "w"), indent=1, default=str)  # fmt: skip
    print("chosen:", cand[0]["params"] if cand else None, flush=True)
    return 0


H2 = None


def HD_ref(case, res, dirs):
    global H2
    if H2 is None:
        H2 = HD._mod("h2run", HERE / "h2.py")
    return H2.load_ref(case, res, dirs, 10.0)


def _vs_ref(case, g, h, href):
    return H2.vs_ref(case, g, h, href)


if __name__ == "__main__":
    sys.exit(main())
