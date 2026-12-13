"""Cryo 4.0 H5 preparation: local runs of the production cryosphere kernel on a subgraph.

    PYTHONPATH=src python tools/cryo4/h5_local.py OUT --world B05 --store STORE [--top 2]

Plan: docs/cryo4/BENCHMARK_PLAN.md section 13. The project is loaded from saved checkpoints
(up to v45), the canonical kernel ``hexworld.cryo.model.Cryosphere`` is built on the whole
map (run G) and on subgraphs of it (same forcing, parameters and cell geometry; the edges to
cells outside the subgraph do not exist, i.e. a closed boundary). Every local run starts from
the restriction of the global D0 state at t = 0 and replays the accepted steps of G, so the
time steps are identical. Nothing in the generator, the project or the store is changed.

E0 seed components vs bodies of G; E1 REGIONAL_EXACT (all ice + 3 rings, bitwise check);
E2 one body at a time from its seed components + 2 rings, grown by 3 rings and restarted
whenever ice reaches the outer ring (merges included).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import numpy as np

WINDOW = 500.0
YEARS = 5000.0


def components(mask, i, j):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = mask.size
    keep = mask[i] & mask[j]
    g = coo_matrix((np.ones(int(keep.sum())), (i[keep], j[keep])), shape=(n, n))
    _nc, lab = connected_components(g, directed=False)
    out = np.full(n, -1)
    if mask.any():
        u, inv = np.unique(lab[mask], return_inverse=True)
        out[mask] = inv
    return out


def rings(geom, mask, k):
    from hexworld.cryo.transport import ring_masks

    return ring_masks(geom, mask, k)[-1] if k > 0 else np.asarray(mask, bool).copy()


def subset(geom, forcing, nbr, cells):
    from hexworld.cryo import geometry as CG
    from hexworld.cryo import model as M

    idx = np.nonzero(cells)[0]
    pos = -np.ones(geom.n, dtype=np.int64)
    pos[idx] = np.arange(idx.size)
    e = cells[geom.i] & cells[geom.j]
    g2 = CG.CryoGeometry(
        n=int(idx.size),
        i=pos[geom.i[e]],
        j=pos[geom.j[e]],
        length_m=geom.length_m[e],
        face_m=geom.face_m[e],
        area_m2=geom.area_m2[idx],
        seam=geom.seam[e],
        wrap_x=geom.wrap_x,
        spacing_m=geom.spacing_m,
    )
    f = forcing
    f2 = M.Forcing(
        t_m=f.t_m[:, idx], p_m=f.p_m[:, idx], sub_m=f.sub_m[:, idx], lat_deg=f.lat_deg[idx],
        sigma_m=f.sigma_m[idx], z_m=f.z_m[idx], land=f.land[idx], ocean=f.ocean[idx],
        lake=f.lake[idx], water_surface_m=f.water_surface_m[idx],
        sublimation_scheme=f.sublimation_scheme,
    )  # fmt: skip
    nb = np.asarray(nbr)[idx]
    nb2 = np.where(nb >= 0, pos[np.maximum(nb, 0)], -1)
    return g2, f2, nb2, idx


def restrict(st, idx):
    from hexworld.cryo import model as M

    return M.CryoState(
        st.ice_kg[idx].copy(), st.firn_kg[:, idx].copy(), st.span_yr[:, idx].copy(),
        st.time_yr, st.revision, st.seed_kg, st.init_mode, st.dt_level, st.dt_streak,
        st.dt_backoff, st.dt_probe_cap,
    )  # fmt: skip


def run_global(cr, st, years=YEARS, window=WINDOW):
    """Windows of 500 yr with the production step controller; logs the accepted steps."""
    log = []
    orig = cr.advance

    def advance(trial, dt, ledger=None, diag=None, **kw):
        t0 = trial.time_yr
        ok = orig(trial, dt, ledger, diag, **kw)
        if ok and kw.get("flow") is not False:
            log.append((t0, dt))
        return ok

    cr.advance = advance
    snaps = {}
    tic = time.perf_counter()
    try:
        while st.time_yr < years - 1e-9:
            st, _ = cr.run(st, window)
            snaps[round(st.time_yr)] = (st.ice_kg.copy(), st.firn_kg.copy())
    finally:
        cr.advance = orig
    return st, snaps, log, time.perf_counter() - tic


def replay(cr, st, log, watch=None, window=WINDOW):
    """Replay the accepted steps of G. ``watch(state)`` after each window may return True to
    abort (domain expansion). Returns (state, snaps, failed steps, aborted at, wall)."""
    snaps = {}
    failed = []
    tic = time.perf_counter()
    next_w = window
    for t0, dt in log:
        if abs(st.time_yr - t0) > 1e-6:
            raise AssertionError(f"replay out of step: {st.time_yr} vs {t0}")
        trial = st.fork()
        d = {}
        ok = cr.advance(trial, dt, None, d, split_transport=False)
        if not ok:
            trial.rollback()
            trial.__dict__.pop("_undo", None)
            failed.append((t0, dt))
            st, _ = cr.run(st, dt)  # adaptive fallback for this step only
        else:
            trial.__dict__.pop("_undo", None)
            st.assign(trial)
        if st.time_yr >= next_w - 1e-6:
            snaps[round(st.time_yr)] = (st.ice_kg.copy(), st.firn_kg.copy())
            next_w += window
            if watch is not None and watch(st):
                return st, snaps, failed, st.time_yr, time.perf_counter() - tic
    return st, snaps, failed, None, time.perf_counter() - tic


def compare(local_ice, global_ice, A, rho):
    h_l = local_ice / (rho * A)
    h_g = global_ice / (rho * A)
    il, ig = h_l > 0, h_g > 0
    union = (il | ig).sum()
    return dict(
        mass_rel=float((local_ice.sum() - global_ice.sum()) / max(global_ice.sum(), 1.0)),
        iou=float((il & ig).sum() / union) if union else 1.0,
        max_abs_dh_m=float(np.abs(h_l - h_g).max()),
        bitwise=bool(np.array_equal(local_ice, global_ice)),
    )


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--top", type=int, default=2)
    ap.add_argument("--skip-e2", action="store_true")
    a = ap.parse_args(argv)
    from hexworld.cryo import model as M
    from hexworld.cryo import stage as CS
    from hexworld.cryo.smb import RHO_ICE
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    config = world_config(a.world)
    project, _ = run_with_checkpoints(config, CheckpointStore(a.store), until="v45",
                                      save_groups=[])  # fmt: skip
    geom, forcing, nbr, _ = CS.build(config, project)
    cp = CS.params(config, "earth_v53")
    cp = dataclasses.replace(cp, windows_needed=10**9, polish_step_years=None)
    rec = {"world": a.world, "cells": int(geom.n)}

    # G: global run
    cr = M.Cryosphere(geom, forcing, cp, nbr=nbr)
    st0 = cr.initial_state()
    st_init = st0.copy()
    stG, snG, log, wallG = run_global(cr, st0)
    rec["G"] = dict(wall_s=wallG, steps=len(log), mass_kg=float(stG.ice_kg.sum()))
    i, j = geom.i, geom.j
    A = geom.area_m2
    seed = st_init.ice_kg > 0
    body = stG.ice_kg > 0
    ever = seed.copy()
    for ice, _f in snG.values():
        ever |= ice > 0

    # E0: seed components vs final bodies
    cs, cb = components(seed, i, j), components(body, i, j)
    e0 = []
    for b in range(cb.max() + 1):
        mb = cb == b
        seeds_in = np.unique(cs[mb & seed])
        row = dict(
            body=b,
            cells=int(mb.sum()),
            area_km2=float(A[mb].sum() / 1e6),
            mass_kg=float(stG.ice_kg[mb].sum()),
            seed_components=int(seeds_in.size),
        )
        sm = np.isin(cs, seeds_in) & seed
        for k in (0, 2, 4, 8):
            cov = rings(geom, sm, k)
            row[f"area_outside_seed_r{k}"] = float(A[mb & ~cov].sum() / max(A[mb].sum(), 1))
        e0.append(row)
    e0.sort(key=lambda r: -r["mass_kg"])
    rec["E0"] = dict(seed_components=int(cs.max() + 1), bodies=int(cb.max() + 1), rows=e0)
    print("E0", rec["E0"]["seed_components"], "seed comps ->", rec["E0"]["bodies"], "bodies",
          flush=True)  # fmt: skip

    # E1: REGIONAL_EXACT on all ice + 3 rings
    dom = rings(geom, ever, 3)
    g2, f2, nb2, idx = subset(geom, forcing, nbr, dom)
    cr2 = M.Cryosphere(g2, f2, cp, nbr=nb2)
    stL, snL, failed, _ab, wallL = replay(cr2, restrict(st_init, idx), log)
    e1 = dict(cells=int(idx.size), wall_s=wallL, failed_steps=len(failed), windows={})
    for t, (ice, firn) in snL.items():
        gi, gf = snG[t]
        c = compare(ice, gi[idx], g2.area_m2, RHO_ICE)
        c["firn_bitwise"] = bool(np.array_equal(firn, gf[:, idx]))
        c["outside_ice_kg_global"] = float(gi[~dom].sum())
        e1["windows"][t] = c
    e1["all_bitwise"] = all(w["bitwise"] and w["firn_bitwise"] for w in e1["windows"].values())
    rec["E1"] = e1
    print("E1 cells", e1["cells"], "bitwise", e1["all_bitwise"], f"wall {wallL:.1f}s vs G "
          f"{wallG:.1f}s", flush=True)  # fmt: skip

    # E2: one body at a time, naive seed domain + expansion with restart
    rec["E2"] = []
    if not a.skip_e2:
        for row in e0[: a.top]:
            mb = cb == row["body"]
            sm = np.isin(cs, np.unique(cs[mb & seed])) & seed
            dom = rings(geom, sm, 2)
            core = sm.copy()
            tries, total = [], 0.0
            while True:
                g2, f2, nb2, idx = subset(geom, forcing, nbr, dom)
                edge = dom & rings(geom, ~dom, 1)  # domain cells next to the outside
                edge_l = edge[idx]
                cr2 = M.Cryosphere(g2, f2, cp, nbr=nb2)

                def watch(s, _e=edge_l):
                    return bool((s.ice_kg[_e] > 0).any())

                stL, snL, failed, ab, wall = replay(cr2, restrict(st_init, idx), log, watch)
                total += wall
                tries.append(dict(cells=int(idx.size), aborted_at=ab, wall_s=wall,
                                  failed_steps=len(failed)))  # fmt: skip
                if ab is None or len(tries) >= 6:
                    break
                grown = rings(geom, dom, 3)
                merged = np.isin(cs, np.unique(cs[grown & seed])) & seed
                core |= merged
                dom = grown | rings(geom, merged, 2)
            gi = stG.ice_kg[idx]
            # an aborted last try holds the state at the abort time, not at the horizon:
            # it is not compared with G (status EXPANSION_LIMIT, fallback to the global run)
            c = compare(stL.ice_kg, gi, g2.area_m2, RHO_ICE) if ab is None else {}
            c["status"] = "COMPLETED" if ab is None else "EXPANSION_LIMIT"
            c.update(body=row["body"], tries=tries, total_wall_s=total,
                     expansions=len(tries) - 1, final_cells=int(idx.size),
                     edge_ice_kg=float(stL.ice_kg[edge_l].sum()),
                     global_mass_outside_domain_kg=float(stG.ice_kg[mb & ~dom].sum()),
                     seed_components_merged=int(np.unique(cs[core & seed]).size))  # fmt: skip
            rec["E2"].append(c)
            print("E2 body", row["body"], c["status"], "expansions", c["expansions"],
                  "mass_rel", c.get("mass_rel"), "iou", c.get("iou"), f"wall {total:.1f}s",
                  flush=True)  # fmt: skip
    rec["peak_rss_gb"] = __import__("resource").getrusage(0).ru_maxrss / 1e6
    (out / f"h5_{a.world}.json").write_text(json.dumps(rec, indent=1, default=float))
    print("H5_DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
