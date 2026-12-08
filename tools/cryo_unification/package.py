"""CRYO-FIX-01: assemble CRYO_UNIFICATION_RESULTS.zip from the regression outputs.

Usage: python tools/cryo_unification/package.py WORK_DIR OUT_ZIP
WORK_DIR holds <world>/ from regress.py, perf.json, pytest_unified.txt; the static tables come
from docs/cryo_unification/.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import zipfile
from pathlib import Path

DOCS = Path("docs/cryo_unification")
AUDIT_ZIP = Path("docs/cryo_audit/CRYO_AUDIT_RESULTS.zip")
WORLD_FILES = (
    "summary.json",
    "mass_budget.csv",
    "convergence.csv",
    "body_table.csv",
    "state_counts.csv",
    "edge_budget_sample.csv",
    "polar_audit.json",
    "actual_vs_potential.png",
)
BASELINE_FROM_AUDIT = (
    "mass_budget.csv",
    "state_counts.csv",
    "spinup_checkpoints.csv",
    "test_results.csv",
    "baseline_polar_audit.json",
    "maps/polN1_panel.png",
    "maps/plA_panel.png",
)


def main(work, out_zip):
    from hexworld.version import GENERATOR_VERSION, PRODUCT_VERSION

    work = Path(work)
    files: dict[str, bytes] = {}
    files["REPORT.md"] = (DOCS / "REPORT.md").read_bytes()
    for name in ("field_inventory.csv", "consumer_matrix.csv", "synthetic_unified.csv"):
        files[f"corrected/{name}"] = (DOCS / name).read_bytes()
    for w in ("polN1", "plA"):
        for name in WORLD_FILES:
            p = work / w / name
            if p.exists():
                files[f"corrected/{w}/{name}"] = p.read_bytes()
    for name in ("perf.json", "pytest_unified.txt"):
        p = work / name
        if p.exists():
            files[f"corrected/{name}"] = p.read_bytes()
    for src in sorted(Path("tools/cryo_unification").glob("*.py")):
        files[f"scripts/{src.name}"] = src.read_bytes()
    with zipfile.ZipFile(AUDIT_ZIP) as z:
        for name in BASELINE_FROM_AUDIT:
            files[f"baseline/{name}"] = z.read(name)
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    dirty = subprocess.check_output(["git", "status", "--porcelain", "src"], text=True).strip()
    manifest = {
        "schema_version": "cryo-fix-01/1",
        "task": "CRYO-FIX-01 (TerraSpan TZ Cryosphere Unification 3.0)",
        "build": {
            "commit": head,
            "src_dirty": bool(dirty),
            "product": f"HexWorld {PRODUCT_VERSION}",
            "generator": GENERATOR_VERSION,
            "tools": "tools/cryo_unification/*.py",
        },
        "baseline": "CRYO-AUDIT-01 (docs/cryo_audit/CRYO_AUDIT_RESULTS.zip, build e827b7e)",
        "environment": {"python": platform.python_version(), "machine": platform.machine()},
        "files_sha256": {k: hashlib.sha256(v).hexdigest() for k, v in sorted(files.items())},
        "reproduce": [
            "python tools/cryo_unification/synthetic.py synthetic_unified.csv",
            "generate polN1 (240x160, 40 km, north_hemisphere) and plA (planet, 120 km)",
            "python tools/cryo_unification/regress.py WORLD BASELINE.npz WORLD.pkl WORK",
            "python tools/cryo_unification/package.py WORK CRYO_UNIFICATION_RESULTS.zip",
        ],
    }
    files["manifest.json"] = json.dumps(manifest, indent=1, ensure_ascii=False).encode()
    with zipfile.ZipFile(out_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for k in sorted(files):
            z.writestr(k, files[k])
    print(out_zip, len(files), "files")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
