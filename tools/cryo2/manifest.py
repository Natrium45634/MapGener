"""Manifest of the Cryo 2.0 reference bank: every run with its parameters and snapshot hashes.

The snapshots themselves stay in the local world bank (outside the repository); the manifest
records what was computed so a later run can be checked against it.

    python tools/cryo2/manifest.py ROOT --out docs/cryo2/REF_BANK_MANIFEST.json

ROOT holds run folders in subfolders (``ref/``, ``cand/``, ``full/``, ``tail/``, ...), each with
``run.json`` and ``snap_*.npz`` written by ``tools/cryo2/ref_run.py``.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def build(root: Path) -> list[dict]:
    runs = []
    for run_json in sorted(root.glob("*/*/run.json")):
        d = json.loads(run_json.read_text())
        rd = run_json.parent
        snaps = sorted(rd.glob("snap_*.npz"))
        led = d.get("ledger") or {}
        runs.append(
            {
                "group": rd.parent.name,
                "run": rd.name,
                "world": d.get("world"),
                "spinup_mode": d.get("spinup_mode"),
                "overrides": d.get("overrides"),
                "params": d.get("params"),
                "phases": d.get("phases"),
                "status": d.get("status"),
                "time_yr": d.get("time_yr"),
                "state_sha": d.get("state_sha"),
                "wall_spinup_s": d.get("wall_spinup_s"),
                "peak_rss_gb": d.get("peak_rss_gb"),
                "steps_accepted": led.get("steps_accepted"),
                "steps_rejected": led.get("steps_rejected"),
                "transport_iterations": led.get("transport_iterations"),
                "relative_residual": led.get("relative_residual"),
                "snapshots": {s.stem.removeprefix("snap_"): _sha(s) for s in snaps},
            }
        )
    return runs


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("root", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    runs = build(a.root)
    a.out.write_text(json.dumps({"runs": runs}, indent=1, ensure_ascii=False) + "\n")
    print(f"{len(runs)} runs -> {a.out}")


if __name__ == "__main__":
    main()
