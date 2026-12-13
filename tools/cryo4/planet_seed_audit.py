"""H0: the production seed D0 of a bank world against later states of its own spin-up.

    PYTHONPATH=src python tools/cryo4/planet_seed_audit.py OUT.json --world B05 --store STORE
        --snap LABEL=PATH/snap_XXXXX.npz [--snap ...]

Loads the project up to v45 from the checkpoint store (as ``tools/cryo2/ref_run.py``), builds
the canonical cryosphere kernel and its initial state (``analytic_steady_seed`` = D0) and
compares the seed with each snapshot saved by ``ref_run.py`` (ice + firn mass, body area):
mass ratio, body-area ratio, IoU of the cells holding ice, the share of the snapshot body
area (and mass) in cells whose bare-ice balance is negative (the ablation zone D0 never
seeds), the net bare balance over the seeded cells, the number of seeded regions and of
connected bodies. Diagnostics only: nothing is changed, the spin-up is not run.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np


def components(mask, i, j):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = mask.size
    keep = mask[i] & mask[j]
    g = coo_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(n, n))
    _nc, lab = connected_components(g, directed=False)
    return np.unique(lab[mask]).size if mask.any() else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--snap", action="append", default=[])
    a = ap.parse_args(argv)

    from hexworld.cryo import model as M
    from hexworld.cryo import stage as CS
    from hexworld.cryo.smb import RHO_ICE
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    config = world_config(a.world)
    project, _ = run_with_checkpoints(config, CheckpointStore(a.store), until="v45",
                                      save_groups=[])  # fmt: skip
    geom, forcing, nbr, _ = CS.build(config, project)
    cp = CS.params(config, "earth_v53")
    cr = M.Cryosphere(geom, forcing, cp, nbr=nbr)
    t0 = time.perf_counter()
    st0 = cr.initial_state()
    t_seed = time.perf_counter() - t0
    A = cr.A
    land = np.asarray(forcing.land, bool)
    b_m = np.where(land, cr.hex_bare_balance_mm() / RHO_ICE, np.nan)  # m ice / yr
    h0 = st0.ice_kg / (RHO_ICE * A)
    seed = h0 > 0
    i, j = cr.g.i, cr.g.j
    rec = {
        "world": a.world,
        "cells": int(cr.n),
        "land_cells": int(land.sum()),
        "seed_wall_s": round(t_seed, 4),
        "seed_mass_kg": float(st0.ice_kg.sum()),
        "seed_cells": int(seed.sum()),
        "seed_regions": components(seed, i, j),
        "positive_bare_balance_cells": int(np.nansum(b_m > 0)),
        "seed_h_max_m": float(h0.max()),
        "net_bare_balance_seed_m3_yr": float(np.nansum((b_m * A)[seed])),
        "accum_bare_balance_seed_m3_yr": float(np.nansum((np.maximum(b_m, 0) * A)[seed])),
        "snapshots": {},
    }
    for s in a.snap:
        label, path = s.split("=", 1)
        d = np.load(path)
        mass = d["ice_kg"] + d["firn_kg_cell"]
        body_area = d["body_area_m2"]
        has = mass > 0
        body = body_area > 0
        neg = land & (np.nan_to_num(b_m, nan=0.0) < 0)
        inter, union = (has & seed).sum(), (has | seed).sum()
        rec["snapshots"][label] = {
            "path": path,
            "mass_kg": float(mass.sum()),
            "seed_over_mass": float(st0.ice_kg.sum() / max(mass.sum(), 1.0)),
            "body_area_km2": float(body_area.sum() / 1e6),
            "cells_with_ice": int(has.sum()),
            "iou_cells_seed_vs_ice": float(inter / max(union, 1)),
            "ice_cells_not_seeded": int((has & ~seed).sum()),
            "seeded_cells_without_ice": int((seed & ~has).sum()),
            "body_area_share_negative_bare_balance": float(body_area[neg].sum()
                                                           / max(body_area.sum(), 1.0)),
            "mass_share_negative_bare_balance": float(mass[neg].sum() / max(mass.sum(), 1.0)),
            "bodies": components(body, i, j),
        }  # fmt: skip
    Path(a.out).write_text(json.dumps(rec, indent=1))
    print(json.dumps(rec, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
