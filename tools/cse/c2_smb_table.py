"""CSE C2-T (BENCHMARK_PLAN section 1.4): SMB of an ice surface over the surface rise on 4, 8
and 16 elevation classes against the direct evaluation, on the active columns of a world.

The SMB of a column at rise ``r`` is the facet-weighted bare-ice balance of ``smb.annual`` with
``rise_m = r`` (``facet_balance_bare``: surviving snow - k_ice * degree days left - sublimation
left), the kernel's own formula. The table holds it at ``K`` equally spaced rises in
[0, 4000] m and is read by linear interpolation. Reference: 50 random rises per column
(seed 7). A measurement for C3/C4, not a gate.

    python tools/cse/c2_smb_table.py OUT.json --world B01 --store STORE
"""

from __future__ import annotations

import argparse
import json
import time
import tracemalloc
from pathlib import Path

RISE_MAX = 4000.0
SAMPLES = 50
SEED = 7


def hex_smb(S, f, cols, sp, rise):
    pot = S.annual(f.t_m[:, cols], f.p_m[:, cols], f.sub_m[:, cols], f.sigma_m[cols],
                   KF[1], sp, rise_m=rise)  # fmt: skip
    return (S.FACET_W[:, None] * S.facet_balance_bare(pot, sp)).sum(axis=0)


KF: dict = {}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    args = ap.parse_args(argv)

    import numpy as np

    from hexworld.cryo import smb as S
    from hexworld.cryo import stage as CS
    from hexworld.cryo_state import detection as DT
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    config = world_config(args.world)
    project, _ = run_with_checkpoints(config, CheckpointStore(args.store), until="v45")
    geom, f, _nbr, _inv = CS.build(config, project)
    sp = CS.params(config, "earth_v53").smb
    det = DT.detect(f, sp)
    cols = np.nonzero(det.active)[0]
    rec = {"world": args.world, "detector": det.status, "active_columns": int(cols.size)}
    if cols.size == 0:
        Path(args.out).write_text(json.dumps(rec, indent=1))
        print(rec)
        return 0
    KF[1] = S.radiation_factors(f.lat_deg[cols], f.sigma_m[cols], sp)
    rng = np.random.default_rng(SEED)
    r_ref = rng.uniform(0.0, RISE_MAX, size=(SAMPLES, cols.size))
    t0 = time.perf_counter()
    ref = np.stack([hex_smb(S, f, cols, sp, r_ref[k]) for k in range(SAMPLES)])
    t_ref = time.perf_counter() - t0
    rms_smb = float(np.sqrt(np.mean(ref**2)))
    rec["reference"] = {"samples_per_column": SAMPLES, "time_s": round(t_ref, 4),
                        "rms_abs_smb_mm": rms_smb, "min_mm": float(ref.min()),
                        "max_mm": float(ref.max())}  # fmt: skip
    rec["tables"] = {}
    for K in (4, 8, 16):
        tracemalloc.start()
        t0 = time.perf_counter()
        nodes = np.linspace(0.0, RISE_MAX, K)
        tab = np.stack([hex_smb(S, f, cols, sp, np.full(cols.size, r)) for r in nodes])  # (K, m)
        t_build = time.perf_counter() - t0
        _c, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        t0 = time.perf_counter()
        pos = r_ref / (RISE_MAX / (K - 1))
        i0 = np.clip(np.floor(pos).astype(int), 0, K - 2)
        w = pos - i0
        j = np.arange(cols.size)[None, :]
        est = tab[i0, j] * (1 - w) + tab[i0 + 1, j] * w
        t_read = time.perf_counter() - t0
        err = est - ref
        rms = float(np.sqrt(np.mean(err**2)))
        mx = float(np.abs(err).max())
        rec["tables"][str(K)] = {
            "build_s": round(t_build, 4), "read_s": round(t_read, 5),
            "table_bytes": int(tab.nbytes), "tracemalloc_peak_mb": round(peak / 2**20, 2),
            "rms_err_mm": rms, "max_err_mm": mx, "rms_err_rel": rms / max(rms_smb, 1e-12),
            "orient_8_classes_met": (K != 8) or (rms <= 0.01 * rms_smb and mx <= 50.0),
        }  # fmt: skip
    Path(args.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec["tables"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
