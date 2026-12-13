"""Cryo 4.0 H3: gates of docs/cryo4/BENCHMARK_PLAN.md section 11.7 from the run JSONs.

    python tools/cryo4/h3_analyze.py OUT.json --labels DIR [DIR ...] --runs DIR [DIR ...]

Candidate: ``h3`` (classifier + per-system seed). D0 of the regression tasks comes from the
H2/A′ directories (same operator and D0 code, decision-log entry 026). Labels U / not-U come
from ``h3_calib.py`` evaluations (untimed): the calibration set for the regression tasks and a
separate evaluation of the W tasks. Systems are matched by index (same system count required);
cell-count differences are listed (H3 does not build A′, hence no reach regrow, on ICE systems).
"""

from __future__ import annotations

import json
import statistics
import sys
from pathlib import Path

W_TASKS = [
    ("W1", 25.0),
    ("W1", 75.0),
    ("W2", 40.0),
    ("W2", 75.0),
    ("W2b", 40.0),
    ("W2b", 75.0),
    ("W3", 40.0),
    ("W4", 25.0),
    ("W5", 25.0),
    ("W6", 40.0),
]
EMPTY_GATE = {("V01", 4.0), ("S-dry", 4.0), ("W6", 40.0)}  # gate 5
EMPTY_ALL = EMPTY_GATE | {("W2", 40.0), ("W2", 75.0)}
OVERHEAD_MAX_S = 0.010


REGRESSION = [
    ("S-ridge", 4.0),
    ("S-plat", 4.0),
    ("S-twin", 2.0),
    ("S-world", 40.0),
    ("V01", 4.0),
    ("S-dry", 4.0),
    ("V04", 4.0),
    ("V05", 4.0),
    ("V05", 2.0),
    ("S-abl", 4.0),
    ("S-abl", 2.0),
    ("S-val", 4.0),
    ("S-cplx", 4.0),
    ("S-multi", 4.0),
    ("S-multi", 2.0),
    ("S-small", 4.0),
]
EXPECTED = W_TASKS + REGRESSION  # section 11.8 plan: every task must appear in the result

# Task statuses (regulation of the user decision on H3, item 8): each outcome is distinct.
REACHED = "REACHED"  # final state within the reference tolerance, tolerance reached in time
NOT_REACHED = "NOT_REACHED"  # reference exists, the run never reached its tolerance
OUT_OF_TOLERANCE = "FINAL_OUT_OF_TOLERANCE"  # reached the tolerance once, left it by the end
NO_REFERENCE = "NO_REFERENCE"  # reference missing or not converged: report only
RUN_FAILED = "RUN_FAILED"  # the task ran, but this seed's run is missing or reports an error
MISSING_TASK = "MISSING_TASK"  # the planned task has no runs at all
EMPTY_OK = "EMPTY_OK"  # empty task stayed ice-free
PHANTOM_ICE = "PHANTOM_ICE"  # empty task grew ice
FAILING = {NOT_REACHED, OUT_OF_TOLERANCE, RUN_FAILED, MISSING_TASK, PHANTOM_ICE}


def task_status(runs, case, res, seed, empty=False):
    """Status of one (task, seed) from the run dictionary; see the constants above."""
    if not any(k[0] == case and k[1] == res for k in runs):
        return MISSING_TASK
    rs = runs.get((case, res, seed))
    if not rs or any(r.get("error") for r in rs):
        return RUN_FAILED
    r0 = rs[0]
    if empty:
        e = r0.get("empty_case")
        return EMPTY_OK if e and e["max_volume_m3"] == 0.0 else PHANTOM_ICE
    if r0["reference"]["status"] != "equilibrium":
        return NO_REFERENCE
    if any(r["target"]["time_s"] is None for r in rs):
        return NOT_REACHED
    if not r0.get("final_vs_ref_pass"):
        return OUT_OF_TOLERANCE
    return REACHED


def load_runs(dirs):
    out = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            r = json.load(open(p))
            if "case" not in r or "seed" not in r:
                continue
            out.setdefault((r["case"], float(r["res_km"]), r["seed"]), []).append(r)
    return out


def load_labels(dirs):
    out = {}
    for d in dirs:
        for p in sorted(Path(d).glob("*.json")):
            r = json.load(open(p))
            if "systems" in r and "no_ice" in r:
                out[(r["case"], float(r["res_km"]))] = r
    return out


def med(vals):
    v = [x for x in vals if x is not None]
    return (statistics.median(v), min(v), max(v), len(v)) if v else (None, None, None, 0)


def summary(rs):
    r0 = rs[0]
    sq = r0["seed_quality"]
    si = r0.get("seed_info") or {}
    return dict(
        n=len(rs),
        ref_status=r0["reference"]["status"],
        target=med([r["target"]["time_s"] for r in rs]),
        target_years=r0["target"]["years"],
        target_status=r0["target"]["status"],
        is_time=med([r["initialized_standard"]["time_s"] for r in rs]),
        is_years=r0["initialized_standard"]["years"],
        is_status=r0["initialized_standard"]["status"],
        is_state_pass=r0.get("is_state_vs_ref_pass"),
        final_pass=r0.get("final_vs_ref_pass"),
        seed_s=med([r["seed_quality"]["wall_s"] for r in rs]),
        seed_vs_ref=sq.get("vs_ref"),
        seed_vs_ref_pass=sq.get("vs_ref_pass"),
        operator_J=(sq.get("operator") or {}).get("J"),
        status=si.get("status"),
        timing=si.get("timing"),
        systems=[
            {k: s.get(k) for k in ("system", "cells", "class", "morphology", "seed", "pi", "rho")}
            | dict(J_a2=s.get("J_a2"), J_d0=s.get("J_d0"), osc=s.get("osc_a2"))
            for s in si.get("systems", [])
        ],
        empty_case=r0.get("empty_case"),
        unconverged=r0["unconverged"],
        peak_rss_mb=max(r["peak_rss_mb"] for r in rs),
    )


def main(argv=None):
    a = argv if argv is not None else sys.argv[1:]
    out_path = a[0]
    i_l, i_r = a.index("--labels"), a.index("--runs")
    label_dirs = a[i_l + 1 : i_r] if i_l < i_r else a[i_l + 1 :]
    run_dirs = a[i_r + 1 : i_l] if i_r < i_l else a[i_r + 1 :]
    runs, labels = load_runs(run_dirs), load_labels(label_dirs)
    tasks = sorted({(c, res) for c, res, s in runs if s == "h3"} | set(EXPECTED))
    rows, mismatch, cells_diff = [], [], []
    for c, res in tasks:
        role = "W" if (c, res) in W_TASKS else "regression"
        row = dict(case=c, res_km=res, role=role)
        row["status"] = {
            sd: task_status(runs, c, res, sd, (c, res) in EMPTY_ALL) for sd in ("d0", "h3")
        }
        for s in ("d0", "a2f", "h3"):
            if runs.get((c, res, s)):
                row[s] = summary(runs[(c, res, s)])
        lab = labels.get((c, res))
        row["labels"] = None
        if lab is not None and "h3" in row:
            ls = {x["system"]: x for x in lab["systems"]}
            for s in row["h3"]["systems"]:
                lx = ls.get(s["system"])
                if lx is None or len(ls) != len(row["h3"]["systems"]):
                    mismatch.append(f"{c} {res:g} system {s['system']} (no counterpart)")
                    s["usable"] = None
                    continue
                if lx["cells"] != s["cells"]:  # H3 skips the A′ reach regrow on ICE systems
                    cells_diff.append(
                        f"{c} {res:g}#{s['system']}: H3 {s['cells']} / label {lx['cells']} "
                        f"({s['class']}, {s['seed']})"
                    )
                s["usable"] = bool(lx["usable"])
            row["labels"] = "no_ice" if lab["no_ice"] else len(lab["systems"])
        d, x = row.get("d0"), row.get("h3")
        if d and x and d["target"][0] and x["target"][0]:
            row["speedup_target"] = d["target"][0] / x["target"][0]
        if d and x and d["is_time"][0] and x["is_time"][0]:
            row["speedup_is"] = d["is_time"][0] / x["is_time"][0]
        rows.append(row)

    g = dict(label_mismatch=mismatch, label_cells_differ=cells_diff)
    systems = [(r, s) for r in rows if r.get("h3") for s in r["h3"]["systems"]]
    g["g1_notU_as_BED"] = [
        f"{r['case']} {r['res_km']:g}#{s['system']}"
        for r, s in systems
        if s.get("usable") is False and s["class"] == "BED_DOMINATED"
    ]
    g["g1_notU_with_A2"] = [
        f"{r['case']} {r['res_km']:g}#{s['system']}"
        for r, s in systems
        if s.get("usable") is False and s["seed"] == "A2"
    ]
    g["g1_unlabelled"] = [
        f"{r['case']} {r['res_km']:g}#{s['system']}" for r, s in systems if s.get("usable") is None
    ]
    g["g1_pass"] = not g["g1_notU_as_BED"] and not g["g1_notU_with_A2"] and not mismatch
    wu = [(r, s) for r, s in systems if r["role"] == "W" and s.get("usable")]
    g["g2_W_U_systems"] = len(wu)
    g["g2_W_U_with_A2"] = sum(1 for _r, s in wu if s["seed"] == "A2")
    g["g2_share"] = g["g2_W_U_with_A2"] / len(wu) if wu else None
    g["g2_report_only"] = len(wu) < 4
    g["g2_pass"] = True if len(wu) < 4 else g["g2_share"] >= 0.75

    bad, is_h3, is_d0, unresolved = [], 0, 0, []
    for r in rows:
        x, st = r.get("h3"), r["status"]["h3"]
        if st in FAILING:
            bad.append(f"{r['case']} {r['res_km']:g} ({st})")
        if st == NO_REFERENCE:
            unresolved.append(f"{r['case']} {r['res_km']:g}")
        if st in (NO_REFERENCE, EMPTY_OK, PHANTOM_ICE, MISSING_TASK):
            continue  # IS count: every task with a converged reference (RUN_FAILED counts 0)
        is_h3 += bool((x or {}).get("is_state_pass"))
        is_d0 += bool((r.get("d0") or {}).get("is_state_pass"))
    g["g3_failures"] = bad
    g["status_counts"] = {
        sd: {k: sum(1 for r in rows if r["status"][sd] == k) for k in sorted(
            {r["status"][sd] for r in rows})}
        for sd in ("d0", "h3")
    }  # fmt: skip
    g["g3_is_in_tolerance_h3"] = is_h3
    g["g3_is_in_tolerance_d0"] = is_d0
    g["g3_unresolved_report_only"] = unresolved
    g["g3_pass"] = not bad and is_h3 >= is_d0

    slow, w_speed = [], {}
    for r in rows:
        key = (r["case"], r["res_km"])
        st = r["status"]
        if key in EMPTY_ALL or NO_REFERENCE in st.values():
            continue
        bad_st = {k: v for k, v in st.items() if v in (NOT_REACHED, RUN_FAILED, MISSING_TASK)}
        if bad_st:  # a missing or never-converging run cannot count as "not slower"
            slow.append(f"{r['case']} {r['res_km']:g} {bad_st}")
            continue
        if "speedup_target" not in r:
            continue
        d, x = r["d0"]["target"], r["h3"]["target"]
        spread = max(d[2] - d[1], x[2] - x[1])
        if x[0] > 1.10 * d[0] and x[0] - d[0] > spread:
            slow.append(f"{r['case']} {r['res_km']:g}")
        if r["role"] == "W":
            w_speed[f"{r['case']} {r['res_km']:g}"] = r["speedup_target"]
    g["g4_slower_by_10pct"] = slow
    g["g4_W_speedup"] = w_speed
    g["g4_pass"] = not slow and any(v >= 1.5 for v in w_speed.values())

    e5 = {}
    for r in rows:
        key = (r["case"], r["res_km"])
        if key not in EMPTY_GATE:
            continue
        x, d = r.get("h3"), r.get("d0")
        ov = x["seed_s"][0] - d["seed_s"][0] if x and d else None
        e5[f"{r['case']} {r['res_km']:g}"] = dict(
            status=r["status"]["h3"],
            no_ice=bool(x) and x["status"] == "NO_ICE",
            ice_free=r["status"]["h3"] == EMPTY_OK,
            overhead_s=ov,
            n_h3=x["seed_s"][3] if x else 0,
            n_d0=d["seed_s"][3] if d else 0,
        )
    g["g5_empty"] = e5
    g["g5_pass"] = bool(e5) and all(
        v["no_ice"] and v["ice_free"] and v["overhead_s"] is not None
        and v["overhead_s"] <= OVERHEAD_MAX_S
        for v in e5.values()
    )  # fmt: skip
    g["all_pass"] = all(g[f"g{k}_pass"] for k in range(1, 6))
    json.dump(dict(rows=rows, gates=g), open(out_path, "w"), indent=1, default=float)

    def f(v, fmt):
        return "—" if v is None else format(v, fmt)

    print("task | D0 tgt | A2F tgt | H3 tgt | x | IS d0/h3 | classes/seeds")
    for r in rows:
        d, p, x = r.get("d0", {}), r.get("a2f", {}), r.get("h3", {})
        cs = ",".join(
            f"{(s['class'] or '?')[:3]}:{s['seed']}:{'U' if s.get('usable') else 'n'}"
            for s in x.get("systems", [])
        )
        print(
            f"{r['case']} {r['res_km']:g} | {f(d.get('target', [None])[0], '.2f')} | "
            f"{f(p.get('target', [None])[0], '.2f')} | {f(x.get('target', [None])[0], '.2f')} | "
            f"{f(r.get('speedup_target'), '.2f')} | {d.get('is_state_pass')}/"
            f"{x.get('is_state_pass')} | {x.get('status')} {cs}"
        )
    print(json.dumps(g, indent=1, default=float))


if __name__ == "__main__":
    main()
