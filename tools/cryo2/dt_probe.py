"""Which ice limits the step: trial transport solves on saved states, whole world and per system.

    python tools/cryo2/dt_probe.py RUN_DIR --world B05 --store STORE [--times 1000 2500 4500]

``RUN_DIR`` is a ``ref_run.py`` output (its ``snap_*.npz`` give the ice). For every chosen
snapshot and step length a single implicit solve is tried (no halving) on the whole world and
then on every connected ice system alone (the other systems removed): systems that also fail
alone are the ones that limit the step. Writes ``dt_probe.json`` into ``RUN_DIR``.
"""

from __future__ import annotations

import argparse
import json
import time
from collections import deque
from pathlib import Path

import numpy as np


def components(nbr, mask):
    lab = -np.ones(mask.size, dtype=np.int64)
    k = 0
    for s in np.nonzero(mask)[0]:
        if lab[s] >= 0:
            continue
        lab[s] = k
        q = deque([s])
        while q:
            a = q.popleft()
            for b in nbr[a]:
                if b >= 0 and mask[b] and lab[b] < 0:
                    lab[b] = k
                    q.append(b)
        k += 1
    return lab, k


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("run")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--times", type=float, nargs="+", default=[1000.0, 2500.0, 4500.0])
    ap.add_argument("--dts", type=float, nargs="+", default=[15.625, 31.25, 62.5, 125.0, 250.0])
    args = ap.parse_args(argv)

    from hexworld.cryo import model as M
    from hexworld.cryo import stage as CS
    from hexworld.cryo.smb import RHO_ICE
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    run = Path(args.run)
    config = world_config(args.world)
    project, _ = run_with_checkpoints(config, CheckpointStore(args.store), until="v45",
                                      save_groups=[])  # fmt: skip
    geom, forcing, nbr, _ = CS.build(config, project)
    cr = M.Cryosphere(geom, forcing, CS.params(config, "earth_v53"), nbr=nbr)
    nbr = np.asarray(nbr)
    lat = np.asarray(forcing.lat_deg)
    z = np.asarray(forcing.z_m)
    deep = cr.p.max_flow_splits
    out = []
    for t in args.times:
        snap = np.load(run / f"snap_{t:09.3f}.npz")
        ice = np.asarray(snap["ice_kg"], dtype=np.float64)
        h = ice / (RHO_ICE * cr.A)
        lab, nc = components(nbr, (h > 0) & cr.land)
        mass = np.bincount(lab[lab >= 0], weights=ice[lab >= 0], minlength=nc)
        rec = {"t": t, "systems": int(nc), "mass_kg": float(ice.sum()), "dts": []}
        for dt in args.dts:
            t0 = time.perf_counter()
            _, info = cr.transport(h, dt, deep)
            whole = {"valid": info["unconverged_substeps"] == 0, "reason": info["reason"],
                     "iterations": int(info["iterations"]),
                     "wall_s": round(time.perf_counter() - t0, 3)}  # fmt: skip
            fails = []
            if not whole["valid"]:
                t0 = time.perf_counter()
                for c in np.argsort(-mass):
                    hc = np.where(lab == c, h, 0.0)
                    _, ic = cr.transport(hc, dt, deep)
                    if ic["unconverged_substeps"]:
                        cells = np.nonzero(lab == c)[0]
                        fails.append({
                            "system": int(c), "cells": int(cells.size),
                            "mass_share": float(mass[c] / ice.sum()),
                            "reason": ic["reason"], "iterations": int(ic["iterations"]),
                            "lat_mean": float(lat[cells].mean()),
                            "z_max_m": float(z[cells].max()),
                            "h_max_m": float(h[cells].max()),
                        })  # fmt: skip
                whole["per_system_wall_s"] = round(time.perf_counter() - t0, 2)
                # all failing systems together, the others removed
                if fails:
                    keep = np.isin(lab, [f["system"] for f in fails])
                    _, ik = cr.transport(np.where(keep, h, 0.0), dt, deep)
                    whole["failing_together_valid"] = ik["unconverged_substeps"] == 0
                    # and the world without them
                    _, io = cr.transport(np.where(keep | (lab < 0), 0.0, h), dt, deep)
                    whole["rest_valid"] = io["unconverged_substeps"] == 0
            whole.update(dt=dt, failing_systems=fails)
            rec["dts"].append(whole)
            print(t, dt, whole["valid"], whole["reason"], len(fails),
                  [(f["cells"], round(f["mass_share"], 3), f["reason"]) for f in fails[:6]],
                  flush=True)  # fmt: skip
        out.append(rec)
    (run / "dt_probe.json").write_text(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
