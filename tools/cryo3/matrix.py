"""Run the C3-2a matrix of BENCHMARK_PLAN §7 sequentially, one process per run.

    PYTHONPATH=src python tools/cryo3/matrix.py PHASE OUT_DIR

Phases: ``exact`` (V01, V02b, V04, V09, V06), ``starts`` (V12 on V05, S-abl, S-multi),
``scenarios`` (S-inc, S-val, S-cplx), ``timing`` (3 repeats of the headline runs).
An existing output is skipped, so an interrupted phase resumes.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from pathlib import Path

LAB = Path(__file__).with_name("minilab.py")
SOLVERS = ("d1", "d3", "d13")
STARTS = ("zero", "thin", "d0", "d0x2", "s2")


def jobs(phase):
    if phase == "exact":
        for res in (4.0,):
            for c in ("V01", "V02b"):
                for s in SOLVERS:
                    yield ("run", c, res, s, "zero", 0)
        for c, ress in (
            ("V04", (4.0, 2.0, 1.0)),
            ("V09", (50.0, 25.0, 12.5)),
            ("V06", (1.0, 0.5, 0.25)),
        ):
            for res in ress:
                for s in SOLVERS:
                    yield ("run", c, res, s, "zero", 0)
    elif phase == "starts":
        for c in ("V05", "S-abl", "S-multi"):
            for res in (4.0, 2.0):
                for s in SOLVERS:
                    for st in STARTS:
                        yield ("run", c, res, s, st, 0)
    elif phase == "scenarios":
        for c in ("S-inc", "S-val", "S-cplx"):
            for res in (4.0, 2.0):
                for s in SOLVERS:
                    yield ("run", c, res, s, "zero", 0)
    elif phase == "timing":
        for rep in (1, 2, 3):
            for c, res in (("V04", 1.0), ("V09", 12.5), ("V05", 4.0), ("V05", 2.0)):
                for s in SOLVERS:
                    yield ("run", c, res, s, "zero", rep)
    else:
        raise SystemExit(f"unknown phase {phase}")


def main(phase, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    for _kind, c, res, s, st, rep in jobs(phase):
        tag = f"{c}_r{res:g}_{s}_{st}" + (f"_rep{rep}" if rep else "")
        f = out / f"{tag}.json"
        if f.exists():
            continue
        tic = time.perf_counter()
        cmd = [
            sys.executable,
            str(LAB),
            "run",
            c,
            "--res",
            str(res),
            "--solver",
            s,
            "--start",
            st,
            str(f),
        ]
        p = subprocess.run(cmd, env=env, capture_output=True, text=True, timeout=3600)
        line = (p.stdout.strip().splitlines() or [""])[-1]
        print(
            f"[{time.strftime('%H:%M:%S')}] {tag} rc={p.returncode} "
            f"{time.perf_counter() - tic:.1f}s :: {line}",
            flush=True,
        )
        if p.returncode:
            (out / f"{tag}.err").write_text(p.stderr[-4000:])
    print("PHASE_DONE", phase, flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
