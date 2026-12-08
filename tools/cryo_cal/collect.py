"""CRYO-CAL-02: assemble the results package from the run outputs.

Usage: python tools/cryo_cal/collect.py WORK_DIR PKG_DIR
WORK_DIR holds exp/ (polN1 experiments), exp_calCold/, out2/ (fixtures), audit/<world>/,
res/ (resolution), ref/ (Earth reference), worlds/*.run.json, synthetic_C.csv, pytest.log,
pytest_cryo_v.log. Tables that need a verdict (hypotheses, cal_tests, field_contract) are
written by verdicts.py; this script only merges measured outputs.
"""

from __future__ import annotations

import csv
import glob
import json
import re
import shutil
import sys
from pathlib import Path

WORLDS = ("polN1", "calCold", "calWet", "calWarm")


def read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def write(path, rows, first=()):
    keys = list(first)
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def merge(pattern, out, extra=None, first=()):
    rows = []
    for p in sorted(glob.glob(pattern)):
        for r in read(p):
            if extra:
                r = dict(extra(p), **r)
            rows.append(r)
    write(out, rows, first)
    return rows


def main(work, pkg):
    W, P = Path(work), Path(pkg)
    P.mkdir(parents=True, exist_ok=True)
    (P / "maps").mkdir(exist_ok=True)
    (P / "worlds").mkdir(exist_ok=True)
    src = lambda p: {"source": Path(p).parent.name + "/" + Path(p).name}  # noqa: E731
    # experiments of every section and world
    exp = merge(
        str(W / "exp*/experiments_*.csv"), P / "experiments.csv", src, first=("run_id", "seed")
    )
    # sensitivity = the perturbation runs (transient + equilibria)
    sens = [r for r in exp if r["run_id"].startswith(("tr_", "equil_"))]
    write(P / "sensitivity.csv", sens, first=("run_id", "varied_parameter", "value"))
    # convergence: published histories + every trajectory
    conv = []
    for w in WORLDS:
        sj = W / "audit" / w / "world_metrics.json"
        if sj.exists():
            m = json.load(open(sj))
            conv.append(
                dict(
                    seed=w,
                    run_id="published",
                    status=m["status"],
                    year=m["years"],
                    windows=m["windows"],
                    residual=m["relative_residual"],
                )
            )
    for p in sorted(glob.glob(str(W / "exp*/traj_*.csv"))):
        for r in read(p):
            conv.append(
                dict(seed=Path(p).parent.name.replace("exp_", "").replace("exp", "polN1"), **r)
            )
    write(P / "convergence.csv", conv, first=("seed", "run_id"))
    # boundary / calving
    bc = [r for r in exp if r["run_id"].startswith("coast_")]
    cj = W / "exp" / "coast_diagnostic.json"
    if cj.exists():
        for k, v in json.load(open(cj)).items():
            bc.append(dict(run_id="coast_diagnostic", varied_parameter=k, value=json.dumps(v)))
    write(P / "boundary_calving.csv", bc, first=("run_id",))
    # fixtures
    for name in ("firn_columns.csv", "flow_benchmarks.csv"):
        shutil.copy(W / "out2" / name, P / name)
    shutil.copy(W / "res" / "resolution_study.csv", P / "resolution_study.csv")
    for name in ("reference_comparison.csv", "reference_data_manifest.json"):
        shutil.copy(W / "ref" / name, P / name)
    # per-world tables
    wm = []
    for name in (
        "mass_budget",
        "conditional_coverage",
        "body_catalog",
        "polar_subbiomes",
        "anomalous_cells",
        "consumer_matrix",
        "water_handoff",
    ):
        rows = []
        for w in WORLDS:
            f = W / "audit" / w / f"{name}.csv"
            if f.exists() and f.stat().st_size:
                rows += [dict(seed=w, **r) for r in read(f)]
        write(P / f"{name}.csv", rows, first=("seed",))
    for w in WORLDS:
        d = W / "audit" / w
        if not d.exists():
            continue
        m = json.load(open(d / "world_metrics.json"))
        rj = W / "worlds" / f"{w}.run.json"
        if rj.exists():
            r = json.load(open(rj))
            m["generate_s"] = r.get("generate_s")
            m["generate_peak_rss_mb"] = r.get("rss_mb")
        geo = json.load(open(d / "polar_geothermal_off.json"))
        m["polar_geothermal_off"] = geo["summary"]
        wm.append({k: (json.dumps(v) if isinstance(v, (dict, list)) else v) for k, v in m.items()})
        (P / "worlds" / w).mkdir(parents=True, exist_ok=True)
        for f in ("snapshot_manifest.json", "fields.npz", "polar_geothermal_off.json"):
            shutil.copy(d / f, P / "worlds" / w / f)
        for f in glob.glob(str(d / "cell_stack_*.csv")):
            shutil.copy(f, P / "worlds" / w / Path(f).name)
        for f in glob.glob(str(d / f"{w}_*.png")):
            shutil.copy(f, P / "maps" / Path(f).name)
    write(P / "world_metrics.csv", wm, first=("world",))
    # performance
    perf = []
    for w in WORLDS:
        rj = W / "worlds" / f"{w}.run.json"
        m = next((x for x in wm if x["world"] == w), {})
        perf.append(
            dict(
                item=f"generate {w}",
                runtime_s=json.load(open(rj))["generate_s"] if rj.exists() else None,
                peak_rss_mb=json.load(open(rj))["rss_mb"] if rj.exists() else None,
                kernel_runtime_s=m.get("kernel_runtime_s"),
                status=m.get("status"),
                years=m.get("years"),
            )
        )
    for r in exp:
        perf.append(
            dict(
                item=f"{r.get('seed')}:{r['run_id']}",
                runtime_s=r.get("runtime_s"),
                peak_rss_mb=r.get("peak_RSS_mb"),
                status=r.get("status"),
                years=r.get("duration"),
            )
        )
    for r in read(W / "res" / "resolution_study.csv"):
        perf.append(
            dict(
                item=f"resolution {r['spacing_km']} km {r['subgrid']}",
                runtime_s=r["runtime_s"],
                status=r["status"],
                years=r["years"],
            )
        )
    write(P / "performance.csv", perf, first=("item",))
    # regression C / U
    reg = [dict(suite="C (synthetic.py)", **r) for r in read(W / "synthetic_C.csv")]
    ulog = W / "pytest_cryo_v.log"
    if ulog.exists():
        for line in ulog.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"(tests/\S+::(\S+))\s+(PASSED|FAILED|SKIPPED|XFAIL|XPASS|ERROR)", line)
            if m:
                reg.append(
                    dict(suite="U (pytest)", id=m.group(2), status=m.group(3), fixture=m.group(1))
                )
    write(P / "regression_C_U.csv", reg, first=("suite", "id", "status"))
    for name in ("pytest.log",):
        if (W / name).exists():
            shutil.copy(W / name, P / name)
    if ulog.exists():
        shutil.copy(ulog, P / "pytest_cryo_verbose.log")
    print("collected", len(exp), "experiment rows")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
