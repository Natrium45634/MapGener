"""Cryo 4.0 H2: gates of docs/cryo4/BENCHMARK_PLAN.md section 6 from the run JSONs.

python tools/cryo4/h2_analyze.py MATRIX_DIR REPEATS_DIR OUT.json
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

DEV = {("V05", 4.0), ("S-val", 4.0)}
HARD = [("V05", 2.0), ("S-cplx", 4.0), ("S-abl", 4.0)]
EMPTY = {"V01", "S-dry"}


def load(d):
    out = {}
    for p in sorted(Path(d).glob("*.json")):
        r = json.load(open(p))
        out.setdefault((r["case"], float(r["res_km"]), r["seed"]), []).append(r)
    return out


def tt(r):
    return r["target"]["time_s"]


def main(argv=None):
    a = argv or sys.argv[1:]
    runs = load(a[0])
    for k, v in load(a[1]).items():
        runs.setdefault(k, []).extend(v)
    tasks = sorted({(c, res) for c, res, _s in runs})
    rows = []
    for c, res in tasks:
        row = dict(case=c, res_km=res, role="dev" if (c, res) in DEV else "holdout")
        for s in ("zero", "d0", "a"):
            rs = runs.get((c, res, s))
            if not rs:
                continue
            t = [tt(r) for r in rs if tt(r) is not None]
            r0 = rs[0]
            q = r0["seed_quality"].get("vs_ref", {})
            row[s] = dict(
                n=len(rs),
                target_status=r0["target"]["status"],
                target_years=r0["target"]["years"],
                time_median_s=statistics.median(t) if t else None,
                time_min_s=min(t) if t else None,
                time_max_s=max(t) if t else None,
                seed_s=r0["seed_quality"]["wall_s"],
                seed_volume_rel=q.get("volume_rel"),
                seed_area_rel=q.get("area_rel"),
                seed_iou=q.get("iou"),
                seed_net_over_acc=r0["seed_quality"].get("net_over_acc"),
                is_status=r0["initialized_standard"]["status"],
                is_years=r0["initialized_standard"]["years"],
                is_time_s=r0["initialized_standard"]["time_s"],
                is_state_pass=r0.get("is_state_vs_ref_pass"),
                is_state_volume_rel=(r0.get("is_state_vs_ref") or {}).get("volume_rel"),
                is_state_iou=(r0.get("is_state_vs_ref") or {}).get("iou"),
                final_pass=r0.get("final_vs_ref_pass"),
                empty_case=r0.get("empty_case"),
                methods=[x["method"] for x in r0.get("seed_info", {}).get("systems", [])],
                budget_residual_rel=(
                    abs(r0["seed_info"]["budget"]["residual_m3"])
                    / max(r0["seed_info"]["budget"]["accumulation_m3"], 1.0)
                    if r0.get("seed_info", {}).get("budget")
                    else None
                ),
                unconverged=r0["unconverged"],
                peak_rss_mb=max(r["peak_rss_mb"] for r in rs),
                ref_status=r0["reference"]["status"],
            )
        d, x = row.get("d0", {}), row.get("a", {})
        if d.get("time_median_s") and x.get("time_median_s"):
            row["speedup_d0_over_a"] = d["time_median_s"] / x["time_median_s"]
        rows.append(row)

    gates = {}
    hard = [r for r in rows if (r["case"], r["res_km"]) in HARD]
    gates["g1_speedup_hard"] = {
        f"{r['case']} {r['res_km']:g} km": r.get("speedup_d0_over_a") for r in hard
    }
    gates["g1_pass"] = any((s or 0) >= 1.5 for s in gates["g1_speedup_hard"].values())
    slow = []
    for r in rows:
        if r["role"] != "holdout" or "speedup_d0_over_a" not in r:
            continue
        d, x = r["d0"], r["a"]
        spread = max(d["time_max_s"] - d["time_min_s"], x["time_max_s"] - x["time_min_s"])
        if x["time_median_s"] > 1.10 * d["time_median_s"] and (
            x["time_median_s"] - d["time_median_s"] > spread
        ):
            slow.append(f"{r['case']} {r['res_km']:g}")
    gates["g2_slower_than_d0_by_10pct"] = slow
    gates["g2_pass"] = not slow
    bad = []
    for r in rows:
        x = r.get("a")
        if not x:
            continue
        if r["case"] in EMPTY:
            ok = x["empty_case"] and x["empty_case"]["max_volume_m3"] == 0.0
            ok = ok and not x["methods"]
        elif x["ref_status"] == "equilibrium":
            ok = bool(x["final_pass"])
        else:
            continue
        if not ok:
            bad.append(f"{r['case']} {r['res_km']:g}")
    gates["g3_failures"] = bad
    gates["g3_pass"] = not bad
    res = [r["a"]["budget_residual_rel"] for r in rows if r.get("a", {}).get("budget_residual_rel")]
    gates["g4_seed_budget_residual_max"] = max(res) if res else 0.0
    gates["g4_fallbacks"] = {
        f"{r['case']} {r['res_km']:g}": r["a"]["methods"]
        for r in rows
        if r.get("a") and any(m != "A" for m in r["a"]["methods"])
    }
    gates["g4_pass"] = gates["g4_seed_budget_residual_max"] <= 1e-10
    gates["all_pass"] = all(gates[k] for k in ("g1_pass", "g2_pass", "g3_pass", "g4_pass"))
    out = dict(rows=rows, gates=gates)
    json.dump(out, open(a[2], "w"), indent=1, default=float)

    def f(v, fmt):
        return "—" if v is None else format(v, fmt)

    print("task | role | D0 t (min–max) | A t (min–max) | x | seed vol/IoU D0 | A | IS yr D0/A")
    for r in rows:
        d, x = r.get("d0", {}), r.get("a", {})
        print(
            f"{r['case']} {r['res_km']:g} | {r['role']} | "
            f"{f(d.get('time_median_s'), '.2f')} ({f(d.get('time_min_s'), '.2f')}–"
            f"{f(d.get('time_max_s'), '.2f')}) | {f(x.get('time_median_s'), '.2f')} "
            f"({f(x.get('time_min_s'), '.2f')}–{f(x.get('time_max_s'), '.2f')}) | "
            f"{f(r.get('speedup_d0_over_a'), '.2f')} | "
            f"{f(d.get('seed_volume_rel'), '+.2f')}/{f(d.get('seed_iou'), '.2f')} | "
            f"{f(x.get('seed_volume_rel'), '+.2f')}/{f(x.get('seed_iou'), '.2f')} | "
            f"{d.get('is_years')}/{x.get('is_years')}"
        )
    print(json.dumps(gates, indent=1, default=float))


if __name__ == "__main__":
    main()
