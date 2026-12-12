"""Why was a cryo spin-up step not longer? Histogram of step-length limits from steps.csv.

For every accepted step of length d starting at t the next longer step 2d is checked in order:

- ``cap``        — 2d exceeds the largest allowed step (``step_years`` of the run);
- ``window``     — t + 2d crosses the end of a 500-year convergence window;
- then by controller:
  - ``legacy``: ``iteration_lock`` when the step needed more Picard iterations than the
    "easy" limit ``picard // 3`` (such a step never counts towards growth), otherwise
    ``streak`` (waiting for 3 easy steps in a row, or for an aligned start);
  - ``adaptive_v2``: ``backoff`` when a step of length >= 2d was rejected earlier and no
    step of that length has been accepted since, otherwise ``streak``.

Usage: python tools/cryo2/dt_reasons.py RUN_DIR [RUN_DIR ...] [--json OUT]
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from pathlib import Path


def classify(run_dir: Path) -> dict:
    meta = json.loads((run_dir / "run.json").read_text())
    p = meta["params"]
    cap = float(p["step_years"])
    window = float(p.get("window_years") or 500.0)
    easy = int(p.get("picard") or 30) // 3
    ctrl = p.get("dt_controller") or "legacy"
    rows = list(csv.DictReader((run_dir / "steps.csv").open()))
    reasons: Counter = Counter()
    years: Counter = Counter()
    blocked: dict[float, bool] = {}
    for r in rows:
        t, d = float(r["t_start"]), float(r["dt"])
        ok, it = r["accepted"] == "1", int(r["iterations"])
        if not ok:
            blocked[d] = True
            continue
        for k in list(blocked):
            if k <= d:
                blocked.pop(k)
        d2 = 2.0 * d
        if d2 > cap + 1e-9:
            why = "cap"
        elif (t // window + 1) * window < t + d2 - 1e-9:
            why = "window"
        elif ctrl == "legacy":
            why = "iteration_lock" if it > easy else "streak"
        else:
            why = "backoff" if any(k >= d2 - 1e-9 for k in blocked) else "streak"
        reasons[why] += 1
        years[why] += d
    total_years = sum(years.values()) or 1.0
    acc = sum(reasons.values())
    return {
        "run": run_dir.name,
        "controller": ctrl,
        "cap_years": cap,
        "accepted": acc,
        "rejected": sum(1 for r in rows if r["accepted"] != "1"),
        "steps": dict(reasons),
        "share_of_steps": {k: v / max(acc, 1) for k, v in reasons.items()},
        "share_of_years": {k: v / total_years for k, v in years.items()},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("runs", nargs="+", type=Path)
    ap.add_argument("--json", type=Path)
    a = ap.parse_args()
    out = [classify(r) for r in a.runs if (r / "steps.csv").exists()]
    keys = ["cap", "window", "iteration_lock", "backoff", "streak"]
    print("| run | acc/rej | " + " | ".join(keys) + " |")
    print("|---|---|" + "---|" * len(keys))
    for o in out:
        cells = [str(o["steps"].get(k, 0)) for k in keys]
        print(f"| {o['run']} | {o['accepted']}/{o['rejected']} | " + " | ".join(cells) + " |")
    if a.json:
        a.json.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
