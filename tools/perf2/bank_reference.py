"""Reference runs of the world bank B01..B10 (TSG Performance 2.0, P11).

One world at a time, each in its own process (never two worlds in RAM). B08 runs only
when the memory forecast fits. Writes per world ``metrics.json`` (with the indicators),
``performance_report.json``, the bitwise fingerprint, and a summary
``worldbank_reference.json``.

    python tools/perf2/bank_reference.py OUT [--store DIR] [--save-groups LIST]
        [--worlds B01,B02] [--skip-heavy]
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--store", help="checkpoint store (default: none saved)")
    ap.add_argument("--save-groups", default="none")
    ap.add_argument("--worlds", default="")
    ap.add_argument("--skip-heavy", action="store_true")
    a = ap.parse_args(argv)
    sys.path.insert(0, str(ROOT / "src"))
    from hexworld.perf import worldbank as wb

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    names = [n.strip().upper() for n in a.worlds.split(",") if n.strip()] or list(wb.WORLDS)
    summary_path = out / "worldbank_reference.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    env = dict(os.environ, PYTHONPATH=str(ROOT / "src"))
    for name in names:
        w = wb.world(name)
        d = out / name
        if w.heavy and a.skip_heavy:
            summary[name] = {"status": "skipped (heavy, --skip-heavy)"}
            continue
        cmd = [sys.executable, "-m", "hexworld", "dev", "run", "--world", name, "--quiet",
               "--export", "minimal", "--export-dir", str(d),
               "--fingerprint", str(d / "fingerprint.json")]  # fmt: skip
        if a.store and a.save_groups != "none":
            cmd += ["--cache-dir", a.store, "--save-groups", a.save_groups]
        else:
            cmd += ["--no-cache"]
        t0 = time.time()
        print(f"[{time.strftime('%H:%M:%S')}] {name} {w.size} {w.purpose}", flush=True)
        r = subprocess.run(cmd, env=env, capture_output=True, text=True)
        d.mkdir(parents=True, exist_ok=True)
        (d / "run.log").write_text(r.stdout + "\n--- stderr ---\n" + r.stderr[-20000:])
        row = {"rc": r.returncode, "wall_s": round(time.time() - t0, 1), "size": w.size,
               "seed": w.seed, "purpose": w.purpose}  # fmt: skip
        if r.returncode == 3:
            row["status"] = "blocked: memory forecast does not fit"
            row["message"] = r.stderr.strip()[-400:]
        elif r.returncode == 0 and (d / "metrics.json").exists():
            m = json.loads((d / "metrics.json").read_text())
            rep = json.loads((d / "performance_report.json").read_text())
            fp = json.loads((d / "fingerprint.json").read_text())
            row.update(status="ok", ok=m["ok"], indicators=m["indicators"],
                       digest=fp["digest"], peak_rss_gb=round(rep["peak_rss_bytes"] / 1e9, 2),
                       generate_s=rep.get("wall_s"),
                       stages_top=sorted(((x["stage"], x["wall_s"]) for x in rep["stages"]),
                                         key=lambda t: -t[1])[:8])  # fmt: skip
        else:
            row["status"] = "failed"
            row["message"] = r.stderr.strip()[-1500:]
        summary[name] = row
        summary_path.write_text(json.dumps(summary, indent=1, default=str))
        print(f"   -> {row['status']} {row['wall_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
