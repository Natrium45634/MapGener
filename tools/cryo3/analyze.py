"""Check C3-2a runs against BENCHMARK_PLAN §7.3–7.5 (criteria fixed before the runs).

    PYTHONPATH=src python tools/cryo3/analyze.py RUN_DIR [RUN_DIR ...] --refs REF_DIR --out OUT

For every ``<tag>.json`` with its ``<tag>.npz`` (written by ``minilab.py run``):

* §7.5 items 1–3 from the run itself (residual on ice, complementarity, global and
  per-system balance);
* §7.5 item 4: a check window — the production Lie transient from the steady state (500 yr at
  dt 1; V09 5000 yr at dt 10), with mass, area, IoU, max |ΔH| and margin shift;
* comparison with the reference: exact solution where it exists, else the transient
  reference of §7.4 (``refs.py``), whose own status is carried over (UNRESOLVED_REFERENCE when
  it did not reach equilibrium); S-multi also per system (§7.5 item 5);
* §7.3 branches: runs of one case/resolution from different starts are one branch when
  volumes agree to 0.1 % and IoU ≥ 0.99 and every run passes §7.5.

Writes ``OUT/runs.json``, ``OUT/runs.csv`` and ``OUT/branches.json``.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

_spec = importlib.util.spec_from_file_location("minilab", Path(__file__).with_name("minilab.py"))
ML = importlib.util.module_from_spec(_spec)
sys.modules["minilab"] = ML
_spec.loader.exec_module(ML)

TOL_STEADY = 1e-3  # m/yr, §7.5 items 1–2
TOL_BAL = 1e-6  # §7.5 item 3
WIN = dict(mass=1e-3, area=5e-3, iou=0.99, margin_p95=1.0)  # §7.5 item 4
TOL_SYS = 0.01  # §7.5 item 5
BR = dict(volume=1e-3, iou=0.99)  # §7.3
THIN = 1.0  # m, ice mask for geometry metrics
PEAKS = ((-40e3, -20e3), (0.0, 25e3), (40e3, -20e3))


def boundary(g, mask):
    nb = g.nbr
    out = np.zeros_like(mask)
    for d in range(nb.shape[1]):
        k = nb[:, d]
        out |= mask & ((k < 0) | ~mask[np.maximum(k, 0)])
    return out


def margin_shift(g, a, b):
    """Symmetric distance between the margins of two masks, in cell spacings (p95, max)."""
    ba, bb = boundary(g, a), boundary(g, b)
    if not ba.any() or not bb.any():
        return (0.0, 0.0) if ba.any() == bb.any() else (float("inf"), float("inf"))
    pa = np.c_[g.x[ba], g.y[ba]]
    pb = np.c_[g.x[bb], g.y[bb]]
    d = np.r_[cKDTree(pb).query(pa)[0], cKDTree(pa).query(pb)[0]] / g.geom.spacing_m
    return float(np.percentile(d, 95)), float(d.max())


def geo(g, h, href):
    A = g.geom.area_m2
    a, b = h > THIN, href > THIN
    v, vr = float((A * h).sum()), float((A * href).sum())
    ar, arr = float(A[a].sum()), float(A[b].sum())
    union = float(A[a | b].sum())
    p95, mx = margin_shift(g, a, b)
    return dict(
        volume_rel=(v - vr) / vr if vr else (0.0 if v == 0 else float("inf")),
        area_rel=(ar - arr) / arr if arr else (0.0 if ar == 0 else float("inf")),
        iou=float(A[a & b].sum()) / union if union else 1.0,
        dh_max_m=float(np.abs(h - href).max()),
        margin_p95=p95,
        margin_max=mx,
    )


def per_system(g, h, href):
    A = g.geom.area_m2
    lab = np.argmin([(g.x - cx) ** 2 + (g.y - cy) ** 2 for cx, cy in PEAKS], axis=0)
    out = []
    for k in range(len(PEAKS)):
        m = lab == k
        v, vr = float((A * h)[m].sum()), float((A * href)[m].sum())
        ar, arr = float(A[m & (h > THIN)].sum()), float(A[m & (href > THIN)].sum())
        out.append(dict(volume_rel=(v - vr) / vr if vr else 0.0, area_rel=(ar - arr) / arr))
    return out


def check_window(case, res, h):
    years, dt = (5000.0, 10.0) if case == "V09" else (500.0, 1.0)
    g, _bed, prob = ML.build(case, res)
    n = g.geom.n
    land, no, ws = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
    x = h.copy()
    t = unconv = 0
    while t < years - 1e-9:
        x, _s, u = ML.lie_step(prob, g, x, dt, land, no, ws)
        unconv += u
        t += dt
    r = geo(g, x, h)
    r.update(years=years, dt=dt, unconverged=unconv)
    r["pass"] = bool(
        abs(r["volume_rel"]) <= WIN["mass"]
        and abs(r["area_rel"]) <= WIN["area"]
        and r["iou"] >= WIN["iou"]
        and r["margin_p95"] <= WIN["margin_p95"]
    )
    return r


def ref_for(case, res, g, refs):
    ex = ML.reference(case, g)
    if ex is not None:
        return ex, "exact", "exact"
    f = Path(refs) / f"{case}_r{res:g}_dt1.json"
    if not f.exists():
        return None, "missing", "missing"
    meta = json.loads(f.read_text())
    h = np.load(f.with_suffix(".npz"))["h"]
    st = "transient_dt1" if meta["status"] == "equilibrium" else "UNRESOLVED_REFERENCE"
    return h, st, meta["status"]


def analyse(path, refs, window=True):
    d = json.loads(path.read_text())
    if d.get("status") != "converged":
        return dict(
            tag=path.stem,
            case=d["case"],
            res=d["res_km"],
            solver=d["solver"],
            start=d["start"],
            status=d.get("status"),
            wall_s=d.get("wall_s"),
            steady_pass=False,
        )
    h = np.load(path.with_suffix(".npz"))["h"]
    g, _bed, _prob = ML.build(d["case"], d["res_km"])
    bal = d["balance"]
    sys_rel = max((s["rel"] for s in bal["systems"]), default=0.0)
    out = dict(
        tag=path.stem,
        case=d["case"],
        res=d["res_km"],
        solver=d["solver"],
        start=d["start"],
        status=d["status"],
        wall_s=d["wall_s"],
        iterations=d["counters"].get("iterations"),
        steady_ice=d["steady_ice"],
        steady_free=d["steady_free"],
        min_h=d["min_h"],
        bal_rel=bal["rel"],
        bal_sys_rel_max=sys_rel,
        n_systems=len(bal["systems"]),
        unrealised_ablation_m3yr=bal["unrealised_ablation_m3yr"],
        peak_rss_mb=d.get("peak_rss_mb"),
    )
    out["c1_residual"] = d["steady_ice"] <= TOL_STEADY
    out["c2_complementarity"] = d["steady_free"] <= TOL_STEADY and d["min_h"] >= 0.0
    out["c3_balance"] = bal["rel"] <= TOL_BAL and sys_rel <= TOL_BAL
    if window:
        w = check_window(d["case"], d["res_km"], h)
        out["window"] = w
        out["c4_window"] = w["pass"]
    href, rst, rstatus = ref_for(d["case"], d["res_km"], g, refs)
    out["ref_kind"] = rst
    if href is not None:
        out["vs_ref"] = geo(g, h, href)
        if d["case"] == "S-multi":
            ps = per_system(g, h, href)
            out["vs_ref_systems"] = ps
            out["c5_systems"] = all(
                abs(s["volume_rel"]) <= TOL_SYS and abs(s["area_rel"]) <= TOL_SYS for s in ps
            )
    out["steady_pass"] = bool(
        out["c1_residual"]
        and out["c2_complementarity"]
        and out["c3_balance"]
        and out.get("c4_window", True)
    )
    return out


def branches(rows, run_dirs):
    groups = {}
    for r in rows:
        groups.setdefault((r["case"], r["res"]), []).append(r)
    res = []
    for (case, rk), rs in sorted(groups.items()):
        ok = [r for r in rs if r.get("status") == "converged"]
        if len(rs) < 2:
            continue
        hs = {}
        for r in ok:
            for d in run_dirs:
                f = Path(d) / f"{r['tag']}.npz"
                if f.exists():
                    hs[r["tag"]] = np.load(f)["h"]
        g, _b, _p = ML.build(case, rk)
        tags = list(hs)
        clusters = []
        for t in tags:
            for c in clusters:
                q = geo(g, hs[t], hs[c[0]])
                if abs(q["volume_rel"]) <= BR["volume"] and q["iou"] >= BR["iou"]:
                    c.append(t)
                    break
            else:
                clusters.append([t])
        res.append(
            dict(
                case=case,
                res=rk,
                runs=len(rs),
                converged=len(ok),
                failed=[r["tag"] for r in rs if r.get("status") != "converged"],
                clusters=clusters,
                one_branch=len(clusters) == 1
                and len(ok) == len(rs)
                and all(r["steady_pass"] for r in ok),
                volumes_m3={t: float((g.geom.area_m2 * hs[t]).sum()) for t in tags},
            )
        )
    return res


def flat(r):
    o = {k: v for k, v in r.items() if not isinstance(v, (dict, list))}
    for key in ("window", "vs_ref"):
        for k, v in (r.get(key) or {}).items():
            o[f"{key}.{k}"] = v
    return o


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("runs", nargs="+")
    p.add_argument("--refs", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--no-window", action="store_true")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for d in a.runs:
        for f in sorted(Path(d).glob("*.json")):
            if "_rep" in f.stem:
                continue
            rows.append(analyse(f, a.refs, window=not a.no_window))
            print(f.stem, rows[-1].get("steady_pass"), flush=True)
    (out / "runs.json").write_text(json.dumps(rows, indent=1, default=float))
    fl = [flat(r) for r in rows]
    keys = sorted({k for r in fl for k in r})
    with open(out / "runs.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, keys)
        w.writeheader()
        w.writerows(fl)
    br = branches(rows, a.runs)
    (out / "branches.json").write_text(json.dumps(br, indent=1, default=float))
    print("ANALYSE_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
