"""CSE C0: time of the whole land-ice part of the Earth stage on a stored world.

Loads the world up to v45 from a checkpoint store (generating and storing it first when the
store has none), then runs the land-ice part of the Earth stage (``pipeline_v53._ice_sheets``:
the canonical cryosphere ``cryo.stage.run`` plus shelves, isostasy, erosion and the
sea-level diagnostic) ``--repeats`` times in one process. Each run is split into its phases by
timing wrappers (no code of the stage is changed): forcing and geometry (``build``), the
initial state, the spin-up (O2), the derived views, the flux handoff, the rest of the stage.
Steps, iterations and the O2 call count come from the kernel ledger.

    python tools/cse/c0_stage_time.py OUT.json --world B01 --store STORE [--repeats 3]
"""

from __future__ import annotations

import argparse
import json
import resource
import statistics
import time
from collections import defaultdict
from pathlib import Path

T: dict = defaultdict(float)
N: dict = defaultdict(int)


# the kernel ledger counters (cryo.model spin-up ledger)
SOLVER_KEYS = (
    "steps_accepted", "steps_attempted", "steps_rejected", "rejected_linear",
    "rejected_nonlinear", "rejected_pileup", "transport_iterations", "flow_substeps",
    "flow_unconverged_substeps", "dt_min_yr", "dt_max_yr", "relative_residual",
)  # fmt: skip


def _timed(obj, name: str, key: str) -> None:
    orig = getattr(obj, name)

    def wrapped(*a, **kw):
        t0 = time.perf_counter()
        try:
            return orig(*a, **kw)
        finally:
            T[key] += time.perf_counter() - t0
            N[key] += 1

    setattr(obj, name, wrapped)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    args = ap.parse_args(argv)

    import numpy as np

    from hexworld import pipeline_v53 as P53
    from hexworld.cryo import handoff as HO
    from hexworld.cryo import model as M
    from hexworld.cryo import stage as CS
    from hexworld.cryo import views as V
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    config = world_config(args.world)
    t0 = time.perf_counter()
    project, dec = run_with_checkpoints(config, CheckpointStore(args.store), until="v45")
    t_load = time.perf_counter() - t0
    rss_loaded = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024

    _timed(CS, "build", "build")
    _timed(M.Cryosphere, "initial_state", "initial_state")
    _timed(M.Cryosphere, "spinup", "spinup_O2")
    _timed(V, "derive", "derive_views")
    _timed(HO, "handoff", "handoff")
    lay = project.layout
    shape = (lay.height, lay.width)
    ocean = np.asarray(project.hydro.layers["ocean_mask"]).astype(bool).reshape(shape)
    runs = []
    for r in range(args.repeats):
        T.clear()
        N.clear()
        out: dict = {}
        t0 = time.perf_counter()
        csum = P53._ice_sheets(config, project, out, ocean, shape)
        wall = time.perf_counter() - t0
        led = csum.get("ledger", {})
        phases = {k: round(v, 3) for k, v in T.items()}
        phases["rest_of_stage"] = round(wall - sum(T.values()), 3)
        runs.append({
            "repeat": r,
            "wall_s": round(wall, 3),
            "phases_s": phases,
            "calls": dict(N),
            "status": csum.get("status"),
            "solver": {k: led.get(k) for k in SOLVER_KEYS},
            "body_hexes": csum.get("body_hexes"),
            "volume_km3": csum.get("volume_km3"),
            "layers_written": len(out),
            "layer_bytes": int(sum(np.asarray(v).nbytes for v in out.values())),
        })  # fmt: skip
        print(args.world, r, runs[-1]["wall_s"], phases, flush=True)
    walls = [x["wall_s"] for x in runs]
    rec = {
        "world": args.world,
        "size": f"{lay.width}x{lay.height}",
        "base_group": getattr(dec, "group", None),
        "load_s": round(t_load, 1),
        "peak_rss_after_load_mb": round(rss_loaded),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "rss_note": "process peak (loading included); not the stage's own allocation",
        "wall_median_s": round(statistics.median(walls), 3),
        "wall_min_s": min(walls),
        "wall_max_s": max(walls),
        "runs": runs,
        "ledger_keys": sorted(csum.get("ledger", {}).keys()),
    }
    Path(args.out).write_text(json.dumps(rec, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
