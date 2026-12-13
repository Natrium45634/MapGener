"""Cryo 4.0 A′: gates of docs/cryo4/BENCHMARK_PLAN.md section 10.4 from the run JSONs.

    python tools/cryo4/a2_analyze.py OUT.json DIR [DIR ...]

Candidate: ``a2f`` (A′ with the automatic selector). D0 of the old tasks comes from the H2
directories (same operator and D0 code), its timing repeats from the A′ repeats.
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

NEW = [("S-ridge", 4.0), ("S-plat", 4.0), ("S-twin", 2.0), ("S-world", 40.0)]
DEV = {("V05", 4.0), ("S-val", 4.0)}
EMPTY = {"V01", "S-dry"}


def load(dirs):
    out = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            r = json.load(open(p))
            if "case" not in r:
                continue
            out.setdefault((r["case"], float(r["res_km"]), r["seed"]), []).append(r)
    return out


def med(rs, key):
    v = [key(r) for r in rs if key(r) is not None]
    return (statistics.median(v), min(v), max(v)) if v else (None, None, None)


def t_target(r):
    return r["target"]["time_s"]


def t_is(r):
    return r["initialized_standard"]["time_s"]


def main(argv=None):
    a = argv or sys.argv[1:]
    runs = load(a[1:])
    tasks = sorted({(c, res) for c, res, s in runs if s in ("a2", "a2f")})
    rows = []
    for c, res in tasks:
        role = "independent" if (c, res) in NEW else ("dev" if (c, res) in DEV else "regression")
        row = dict(case=c, res_km=res, role=role)
        for s in ("zero", "d0", "a", "a2", "a2f"):
            rs = runs.get((c, res, s))
            if not rs:
                continue
            r0 = rs[0]
            sq = r0["seed_quality"]
            row[s] = dict(
                n=len(rs),
                ref_status=r0["reference"]["status"],
                target=med(rs, t_target),
                target_years=r0["target"]["years"],
                target_status=r0["target"]["status"],
                is_time=med(rs, t_is),
                is_years=r0["initialized_standard"]["years"],
                is_status=r0["initialized_standard"]["status"],
                is_state_pass=r0.get("is_state_vs_ref_pass"),
                is_state=r0.get("is_state_vs_ref"),
                final_pass=r0.get("final_vs_ref_pass"),
                seed_s=sq["wall_s"],
                seed_vs_ref=sq.get("vs_ref"),
                seed_vs_ref_pass=sq.get("vs_ref_pass"),
                operator=sq.get("operator"),
                selector=r0.get("seed_info", {}).get("selector"),
                budget={
                    k: v
                    for k, v in (r0.get("seed_info", {}).get("budget") or {}).items()
                    if k != "history"
                },
                methods=[x["method"] for x in r0.get("seed_info", {}).get("systems", [])],
                empty_case=r0.get("empty_case"),
                unconverged=r0["unconverged"],
                peak_rss_mb=max(r["peak_rss_mb"] for r in rs),
                years=r0["years"],
            )
        d, x = row.get("d0"), row.get("a2f")
        if d and x and d["target"][0] and x["target"][0]:
            row["speedup_target"] = d["target"][0] / x["target"][0]
        if d and x and d["is_time"][0] and x["is_time"][0]:
            row["speedup_is"] = d["is_time"][0] / x["is_time"][0]
        rows.append(row)

    g = {}
    eligible = [
        r
        for r in rows
        if r["role"] == "independent" and r.get("a2f", {}).get("ref_status") == "equilibrium"
    ]
    g["g1_speedup_independent"] = {
        f"{r['case']} {r['res_km']:g}": r.get("speedup_target") for r in eligible
    }
    g["g1_pass"] = any((v or 0) >= 1.5 for v in g["g1_speedup_independent"].values())
    slow = []
    for r in rows:
        if r["role"] == "dev" or "speedup_target" not in r:
            continue
        d, x = r["d0"]["target"], r["a2f"]["target"]
        spread = max(d[2] - d[1], x[2] - x[1])
        if x[0] > 1.10 * d[0] and x[0] - d[0] > spread:
            slow.append(f"{r['case']} {r['res_km']:g} ({r['role']})")
    g["g2_slower_by_10pct"] = slow
    g["g2_pass"] = not slow
    bad = []
    for r in rows:
        x = r.get("a2f")
        if not x:
            continue
        if r["case"] in EMPTY:
            ok = bool(x["empty_case"]) and x["empty_case"]["max_volume_m3"] == 0.0
        elif x["ref_status"] == "equilibrium":
            ok = bool(x["final_pass"])
        else:
            continue
        if not ok:
            bad.append(f"{r['case']} {r['res_km']:g}")
    g["g3_failures"] = bad
    g["g3_pass"] = not bad
    worst_close, worst_cell = 0.0, 0.0
    for r in rows:
        b = (r.get("a2") or {}).get("budget") or {}
        if b:
            worst_close = max(worst_close, abs(b["residual_m3"]) / max(b["accumulation_m3"], 1.0))
            worst_cell = max(worst_cell, b["cell_residual_max_rel"])
    g["g4_flux_graph_residual_max"] = worst_close
    g["g4_cell_residual_max_all"] = worst_cell
    gated = [  # N4 without an equilibrium reference is report-only (section 10.3)
        r
        for r in rows
        if not (r["role"] == "independent" and r.get("a2", {}).get("ref_status") != "equilibrium")
    ]
    g["g4_cell_residual_max"] = max(
        (r["a2"]["budget"].get("cell_residual_max_rel", 0.0) for r in gated if r.get("a2")),
        default=0.0,
    )
    g["g4_pass"] = worst_close <= 1e-10 and g["g4_cell_residual_max"] <= 1e-6
    g["all_pass"] = all(g[k] for k in ("g1_pass", "g2_pass", "g3_pass", "g4_pass"))
    json.dump(dict(rows=rows, gates=g), open(a[0], "w"), indent=1, default=float)

    def f(v, fmt):
        return "—" if v is None else format(v, fmt)

    print("task | role | D0 tgt | A2F tgt | x | D0 IS | A2F IS | sel | vol/IoU d0 a2 | J d0/a2")
    for r in rows:
        d, x, p = r.get("d0", {}), r.get("a2f", {}), r.get("a2", {})
        sel = (x.get("selector") or {}).get("selected")
        dq = d.get("seed_vs_ref") or {}
        pq = p.get("seed_vs_ref") or {}
        print(
            f"{r['case']} {r['res_km']:g} | {r['role'][:5]} | "
            f"{f(d.get('target', [None])[0], '.2f')} | {f(x.get('target', [None])[0], '.2f')} | "
            f"{f(r.get('speedup_target'), '.2f')} | {f(d.get('is_time', [None])[0], '.2f')} | "
            f"{f(x.get('is_time', [None])[0], '.2f')} | {sel} | "
            f"{f(dq.get('volume_rel'), '+.3f')}/{f(dq.get('iou'), '.2f')} "
            f"{f(pq.get('volume_rel'), '+.3f')}/{f(pq.get('iou'), '.2f')} | "
            f"{f((x.get('selector') or {}).get('J_d0'), '.2f')}/"
            f"{f((x.get('selector') or {}).get('J_a2'), '.2f')}"
        )
    print(json.dumps(g, indent=1, default=float))


if __name__ == "__main__":
    main()
