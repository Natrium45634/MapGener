"""Collect the CR0 measurements into ``docs/cryo2`` (TSG Cryosphere Solver 2.0, §2.2, §13).

Reads the output folders of ``cr0_instrument.py`` and of ``tools/perf2/repeat_bench.py``
(``--only sys_v53``) and writes ``cryo_baseline.json`` (the §13 record per world),
``cryo_steps_<world>.csv`` (one row per attempted step) and ``cryo_probes_B05.csv``.

Usage::

    python tools/cryo2/cr0_collect.py RUNS_DIR OUT_DIR
"""

from __future__ import annotations

import collections
import csv
import json
import platform
import shutil
import subprocess
import sys
from pathlib import Path


def _rows(path: Path) -> list[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def _commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def world_record(runs: Path, world: str) -> dict:
    inst = runs / f"{world}_r1"
    d = json.loads((inst / "spinups.json").read_text())
    sp = d["spinups"][0]
    led = sp["ledger"]
    steps = _rows(inst / "steps.csv")
    spin = [r for r in steps if r["caller"] == "spinup"]
    hand = [r for r in steps if r["caller"] == "handoff"]
    bench = json.loads((runs / f"bench_{world}" / "summary.json").read_text())["sys_v53"]
    runs_b = [
        json.loads(line)
        for line in (runs / f"bench_{world}" / "runs.jsonl").read_text().splitlines()
        if line.strip()
    ]
    fp = json.loads((inst / "fp.json").read_text())["digest"]
    hist = collections.Counter(r["dt_reason"] for r in spin)
    dt_hist = collections.Counter(float(r["dt_yr"]) for r in spin)
    acc = [r for r in spin if r["accepted"] == "True"]
    tot = collections.defaultdict(float)
    for r in spin:
        for k in ("wall_s", "smb_firn_s", "transport_s", "coefficients_s", "lu_solve_s",
                  "residual_s", "local_geometry_s", "ring_masks_s", "pileup_check_s"):  # fmt: skip
            tot[k] += float(r[k])
    act = [int(r["window_cells"]) / sp["cells"] for r in acc if int(r["window_cells"]) > 0]
    return {
        "world": world,
        "mode": "isolated_v53",
        "backend": "legacy",
        "change_class": "baseline",
        "commit": _commit(),
        "input_fingerprint": "checkpoint store of the world bank (v2..v45 loaded)",
        "config_fingerprint": f"world bank {world}, defaults (earth.ice_spinup=fast)",
        "output_fingerprint_unfinished_project": fp,
        "physical_time_start": 0.0,
        "physical_time_end": sp["years"],
        "spinup_status": sp["status"],
        "spinup_params": sp["params"],
        "wall_seconds": [r["wall_s"] for r in runs_b],
        "median_seconds": bench["wall_s"]["median"],
        "min_seconds": bench["wall_s"]["min"],
        "max_seconds": bench["wall_s"]["max"],
        "v53_earth_stage_seconds": bench["stages"]["v53_earth"],
        "peak_ram_gb": bench["peak_rss_gb"],
        "fingerprints_of_repeats": bench["fingerprints"],
        "steps_attempted_spinup": len(spin),
        "steps_accepted": int(led["steps_accepted"]),
        "steps_rejected": int(led["steps_rejected"]),
        "steps_handoff": len(hand),
        "picard_iterations": int(led["transport_iterations"]),
        "dt_limit_histogram": dict(hist),
        "dt_histogram_yr": {str(k): v for k, v in sorted(dt_hist.items())},
        "active_cell_fraction_window": {
            "min": min(act) if act else 0.0,
            "max": max(act) if act else 0.0,
        },
        "mass_residual_relative": led["relative_residual"],
        "mass_residual_kg": led["residual_kg"],
        "clamp_correction_kg": led["clamp_correction_kg"],
        "dust_removed_kg": led.get("dust_removed_kg", 0.0),
        "instrumented_run": {
            "process_wall_s": d["process_wall_s"],
            "cryo_stage_run_s": d["world"]["stage_run_wall_s"][0],
            "spinup_s": sp["wall_s"],
            "handoff_s": d["world"]["handoff_wall_s"],
            "spinup_step_time_split_s": {k: round(v, 3) for k, v in tot.items()},
        },
        "world_stats": {k: v for k, v in d["world"].items() if k not in ("owners",)},
        "convergence_history": sp["history"],
        "status": "measured",
    }


def main(argv) -> int:
    runs, out = Path(argv[0]), Path(argv[1])
    out.mkdir(parents=True, exist_ok=True)
    rec = {
        "environment": {
            "python": platform.python_version(),
            "machine": platform.machine(),
            "cpu_count": __import__("os").cpu_count(),
            "numpy": __import__("numpy").__version__,
            "scipy": __import__("scipy").__version__,
        },
        "worlds": [world_record(runs, w) for w in ("B05", "B01")],
    }
    (out / "cryo_baseline.json").write_text(json.dumps(rec, indent=1, default=str))
    for w in ("B05", "B01"):
        shutil.copy(runs / f"{w}_r1" / "steps.csv", out / f"cryo_steps_{w}.csv")
    probe = runs / "B05_probe" / "probes.csv"
    if probe.exists():
        shutil.copy(probe, out / "cryo_probes_B05.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
