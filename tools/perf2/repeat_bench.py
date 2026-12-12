"""Repeated timings of Performance 2.0 (docs/perf2/STAGE5_PLAN.md).

    python tools/perf2/repeat_bench.py --world B05 --out DIR [--repeats 3] [--only CASES]

Every run is a fresh process (``hexworld.cli dev run``), one at a time. Cases:

* ``full``      whole world, no checkpoints (``--no-cache``)
* ``build``     whole world writing every checkpoint into the store of this bench (once)
* ``load``      every group loaded from that store, nothing computed
* ``from_v47``  partial generation: groups up to v54 loaded, v47 and later recomputed
* ``sys_v53``   one subsystem again: up to v45 loaded, only v53 (glaciers, ocean) computed
* ``from_v47_nocache`` as ``from_v47`` with the sub-hex detail cache off
* ``sys_v4`` / ``sys_v4_w1``  only v4 (world climate, ocean, hydrology), default threads / one

``load``, ``from_v47`` and ``sys_v53`` never write to the store (``--save-groups none``),
so all their repeats start from the same checkpoints. ``summary.json`` holds, per case,
the median and the range (min..max) of the wall time and of every stage.
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

CASES = {
    "full": ["--no-cache"],
    "build": [],
    "load": ["--save-groups", "none"],
    "from_v47": ["--from", "v47", "--save-groups", "none"],
    "sys_v53": ["--from", "v53", "--system", "v53", "--save-groups", "none"],
    # stage 5 (P4): the same partial generation without the sub-hex detail cache
    "from_v47_nocache": ["--from", "v47", "--save-groups", "none"],
    # threads under the memory limit: the hydrology group (world climate, ocean) only,
    # with the default thread count and with one thread
    "sys_v4": ["--from", "v4", "--system", "v4", "--save-groups", "none"],
    "sys_v4_w1": ["--from", "v4", "--system", "v4", "--save-groups", "none"],
}
ENV = {"from_v47_nocache": {"HEXWORLD_SUBHEX_CACHE": "0"}, "sys_v4_w1": {"HEXWORLD_WORKERS": "1"}}


def run_once(world: str, case: str, rep: int, out: Path, store: Path) -> dict:
    d = out / f"{case}_{rep}"
    d.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, "-m", "hexworld.cli", "dev", "run", "--world", world,
           "--cache-dir", str(store), "--quota-gb", "40", "--perf-report", str(d),
           "--fingerprint", str(d / "fingerprint.json"), "--quiet", *CASES[case]]  # fmt: skip
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"), **ENV.get(case, {}))
    t0 = time.perf_counter()
    res = subprocess.run(cmd, cwd=ROOT, env=env, capture_output=True, text=True)
    wall_process = time.perf_counter() - t0
    (d / "stdout.txt").write_text(res.stdout + "\n--- stderr ---\n" + res.stderr)
    row = {"case": case, "repeat": rep, "rc": res.returncode,
           "process_wall_s": round(wall_process, 2)}  # fmt: skip
    rp = d / "performance_report.json"
    if rp.exists():
        r = json.loads(rp.read_text())
        row.update(
            wall_s=r.get("wall_s"),
            peak_rss_gb=round((r.get("peak_rss_bytes") or 0) / 1e9, 3),
            stages={s["stage"]: s["wall_s"] for s in r.get("stages", [])},
            checkpoint_loaded=r.get("checkpoint_loaded"),
        )
    fp = d / "fingerprint.json"
    if fp.exists():
        row["fingerprint"] = json.loads(fp.read_text())["digest"]
    return row


def _stat(values):
    v = [x for x in values if x is not None]
    if not v:
        return None
    return {"median": round(statistics.median(v), 2), "min": round(min(v), 2),
            "max": round(max(v), 2), "n": len(v)}  # fmt: skip


def summarise(rows: list[dict]) -> dict:
    out = {}
    for case in CASES:
        rs = [r for r in rows if r["case"] == case and r.get("rc") == 0]
        if not rs:
            continue
        stages = sorted({k for r in rs for k in r.get("stages", {})})
        out[case] = {
            "wall_s": _stat([r.get("wall_s") for r in rs]),
            "process_wall_s": _stat([r["process_wall_s"] for r in rs]),
            "peak_rss_gb": _stat([r.get("peak_rss_gb") for r in rs]),
            "fingerprints": sorted({r.get("fingerprint") for r in rs if r.get("fingerprint")}),
            "stages": {s: _stat([r.get("stages", {}).get(s) for r in rs]) for s in stages},
        }
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--world", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--only", help="comma list of cases (default: all, in order)")
    p.add_argument("--store", help="checkpoint store to use (default: OUT/store)")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    store = Path(a.store) if a.store else out / "store"
    cases = a.only.split(",") if a.only else list(CASES)
    log = out / "runs.jsonl"
    rows = [json.loads(x) for x in log.read_text().splitlines()] if log.exists() else []
    done = {(r["case"], r["repeat"]) for r in rows if r.get("rc") == 0}
    for case in cases:
        reps = 1 if case == "build" else a.repeats
        for rep in range(reps):
            if (case, rep) in done:
                continue
            row = run_once(a.world, case, rep, out, store)
            rows.append(row)
            with log.open("a") as f:
                f.write(json.dumps(row) + "\n")
            print(f"{a.world} {case} #{rep}: {row.get('wall_s')} s, rc {row['rc']}, "
                  f"fp {row.get('fingerprint')}", flush=True)  # fmt: skip
    (out / "summary.json").write_text(json.dumps(summarise(rows), indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
