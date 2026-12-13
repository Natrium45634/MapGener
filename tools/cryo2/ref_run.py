"""Cryosphere spin-up with snapshots for the Cryo Solver 2.0 references and comparisons.

Loads the project up to v45 from a checkpoint store, builds the canonical cryosphere kernel
(``hexworld.cryo.stage``) and runs its spin-up with optional parameter overrides. At every
window end (500 yr) and at the end it saves the state and the fields the comparison needs
(``docs/cryo2/CR_PLAN.md`` section 6). The final state also gets the 30-yr flux handoff
window (glacier runoff). Nothing in the project or in the store is changed.

    python tools/cryo2/ref_run.py OUT --world B05 --store STORE [--set step_years=7.8125]
        [--horizon 5000] [--no-stop] [--spinup full]

``--no-stop``: no early stop on convergence and no refined phase (the references run the
whole horizon). Without it the spin-up behaves exactly as in the pipeline.

``--init`` (Cryo 4.0 A4, BENCHMARK_PLAN section 15.3): ``legacy`` (default, the pipeline),
``d0_is`` (the D0 seed and the INITIALIZED_STANDARD stop of ``cryo.auto_init``) or ``auto``
(the experimental AUTO seed and stop). The snapshot overhead is timed apart
(``snapshot_overhead_s``) and left out of ``wall_refine_s``.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import json
import pickle
import resource
import sys
import time
from pathlib import Path

import numpy as np


def _cast(v: str):
    for f in (int, float):
        try:
            return f(v)
        except ValueError:
            pass
    return {"none": None, "true": True, "false": False}.get(v.lower(), v)


def _sha(*arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:16]


def snapshot_fields(cr, st, lay, ocean, bed, V, RHO_ICE):
    v = V.derive(cr, st)
    firn = np.asarray(v["firn_mass_kg"], dtype=np.float64)
    age = np.zeros(cr.n)
    age[cr.on] = (st.firn_kg[:, cr.on] * st.span_yr[:, cr.on]).sum(axis=0)
    load_ie = (st.ice_kg + firn) / (RHO_ICE * cr.A)
    above = np.maximum(load_ie + np.minimum(bed, 0.0) * 1028.0 / 917.0, 0.0)
    return {
        "ice_kg": st.ice_kg.copy(),
        "firn_kg_cell": firn,
        "firn_age_kg_yr": age,
        "f": np.asarray(v["body_fraction_cell"], dtype=np.float64),
        "body_area_m2": np.asarray(v["body_area_m2"], dtype=np.float64),
        "body_thickness_on_body_m": np.asarray(v["body_thickness_on_body_m"], dtype=np.float64),
        "standalone_area_m2": (
            np.asarray(v["standalone_firn_fraction_cell"], dtype=np.float64)
            + np.asarray(v["perennial_snow_fraction_cell"], dtype=np.float64)
        )
        * cr.A,
        "above_flotation_m": above,
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--set", action="append", default=[], help="CryoParams override k=v")
    ap.add_argument("--horizon", type=float, default=None, help="max_years override")
    ap.add_argument("--no-stop", action="store_true")
    ap.add_argument("--spinup", choices=("fast", "full"), default=None)
    ap.add_argument("--no-handoff", action="store_true")
    ap.add_argument("--init", choices=("legacy", "d0_is", "auto"), default="legacy")
    ap.add_argument("--no-snaps", action="store_true", help="no per-window snapshots")
    ap.add_argument(
        "--inputs-cache",
        default=None,
        help="pickle of the stage inputs: written on the first run, read later",
    )
    ap.add_argument("--tail", type=float, nargs=2, metavar=("YEARS", "STEP"), default=None,
                    help="stop the spin-up YEARS before its horizon, then run YEARS with "
                         "steps of at most STEP (fine-step tail)")  # fmt: skip
    args = ap.parse_args(argv)

    from hexworld.cryo import handoff as HO
    from hexworld.cryo import model as M
    from hexworld.cryo import stage as CS
    from hexworld.cryo import views as V
    from hexworld.cryo.smb import RHO_ICE
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = world_config(args.world)
    if args.spinup:
        config = dataclasses.replace(
            config, earth=dataclasses.replace(config.earth, ice_spinup=args.spinup)
        )
    t0 = time.perf_counter()
    cache = Path(args.inputs_cache) if args.inputs_cache else None
    if cache is not None and cache.exists():
        with open(cache, "rb") as fh:
            geom, forcing, nbr, lay, Lc, sea_level_m = pickle.load(fh)
        t_load = time.perf_counter() - t0
        t0 = time.perf_counter()
    else:
        project, _ = run_with_checkpoints(config, CheckpointStore(args.store), until="v45",
                                          save_groups=[])  # fmt: skip
        t_load = time.perf_counter() - t0
        t0 = time.perf_counter()
        geom, forcing, nbr, _ = CS.build(config, project)
        lay = project.layout
        HL = project.hydro.layers
        Lc = {k: np.asarray(HL[k]) for k in ("ocean_mask", "elevation_m", "basin_id") if k in HL}
        sea_level_m = project.hydro.sea_level_m
        if cache is not None:
            with open(cache, "wb") as fh:
                pickle.dump((geom, forcing, nbr, lay, Lc, sea_level_m), fh)
    cp = CS.params(config, "earth_v53")
    over = {}
    for kv in args.set:
        k, v = kv.split("=", 1)
        over[k] = _cast(v)
    if args.horizon is not None:
        over["max_years"] = float(args.horizon)
    if args.tail is not None:
        horizon = over.get("max_years", cp.max_years)
        over["max_years"] = horizon - args.tail[0]
        over["min_years"] = min(cp.min_years, over["max_years"])
    if args.no_stop:
        over["windows_needed"] = 10**9
        over["polish_step_years"] = None
    cp = dataclasses.replace(cp, **over)
    cr = M.Cryosphere(geom, forcing, cp, nbr=nbr)
    t_build = time.perf_counter() - t0
    t0 = time.perf_counter()
    seed_meta = None
    if args.init == "auto":
        from hexworld.cryo import auto_init as AI

        st0, seed_meta = AI.seed(cr)
        labels = seed_meta.pop("labels", None)
        if labels is not None:
            np.save(out / "seed_labels.npy", np.asarray(labels, np.int32))
    else:
        st0 = cr.initial_state()
    t_seed = time.perf_counter() - t0
    np.save(out / "seed_h.npy", st0.ice_kg / (RHO_ICE * cr.A))

    L = Lc
    ocean = np.asarray(L["ocean_mask"]).ravel().astype(bool)
    bed = (np.asarray(L["elevation_m"], dtype=np.float64) - sea_level_m).ravel()
    sea_share = float(ocean.mean())
    ocean_area = max(sea_share, 0.05) * 4.0 * np.pi * (config.earth.planet_radius_km * 1e3) ** 2
    np.savez_compressed(
        out / "grid.npz",
        nbr=np.asarray(nbr),
        A=cr.A,
        lat=np.asarray(forcing.lat_deg),
        z=np.asarray(forcing.z_m),
        land=np.asarray(forcing.land),
        hex_area_m2=np.float64(lay.hex_area_km2 * 1e6),
        ocean_area_m2=np.float64(ocean_area),
        width=lay.width,
        height=lay.height,
        spacing_km=np.float64(lay.spacing_km),
        basin_id=np.asarray(L["basin_id"]).ravel().astype(np.int32)
        if "basin_id" in L
        else np.full(cr.n, -2, np.int32),
    )

    snaps = []
    steps_log = []
    orig_run = cr.run
    orig_advance = cr.advance

    def advance(st, dt, ledger=None, diag=None, **kw):
        t_start = st.time_yr
        ok = orig_advance(st, dt, ledger, diag, **kw)
        if kw.get("flow") is False:  # the SMB halves of a Strang step: not a step
            return ok
        ti = (diag or {}).get("transport_info", {})
        steps_log.append((t_start, dt, bool(ok), ti.get("iterations") or 0, st.dt_level))
        return ok

    snap_over = [0.0]

    def run(st, years, ledger=None, progress=None, **kw):
        res = orig_run(st, years, ledger, progress, **kw)
        if args.no_snaps:
            return res
        t_snap = time.perf_counter()
        s = res[0]
        fld = snapshot_fields(cr, s, lay, ocean, bed, V, RHO_ICE)
        name = f"snap_{s.time_yr:09.3f}.npz"
        np.savez_compressed(out / name, **fld, firn_on=s.firn_kg[:, cr.on],
                            span_on=s.span_yr[:, cr.on])  # fmt: skip
        snaps.append({
            "t": round(s.time_yr, 6),
            "file": name,
            "mass_kg": float(s.ice_kg.sum() + fld["firn_kg_cell"].sum()),
            "body_area_km2": float(fld["body_area_m2"].sum() / 1e6),
            "sle_m": float((fld["above_flotation_m"] * float(lay.hex_area_km2 * 1e6)).sum()
                           * RHO_ICE / 1000.0 / ocean_area),
            "dt_level": int(s.dt_level),
            "wall_s": round(time.perf_counter() - t_spin, 3),
        })  # fmt: skip
        snap_over[0] += time.perf_counter() - t_snap
        return res

    cr.advance = advance
    cr.run = run
    t_spin = time.perf_counter()
    if args.init == "legacy":
        res = cr.spinup(st0)
    else:
        from hexworld.cryo import auto_init as AI

        res = AI.refine(cr, st0)
    params = {k: v for k, v in dataclasses.asdict(cr.p).items() if k != "smb"}
    if args.tail is not None:
        years, step = args.tail
        cr.p = dataclasses.replace(cr.p, step_years=step, max_years=cr.p.max_years + years)
        res.state.dt_level = 0
        res.state.dt_streak = 0
        cr.run(res.state, years, res.ledger)
        M.close_ledger(res.ledger, res.state)
        res.phases["tail"] = {"years": years, "step_years": step}
    wall_spin = time.perf_counter() - t_spin
    cr.run = orig_run
    cr.advance = orig_advance
    st = res.state
    rec = {
        "world": args.world,
        "overrides": over,
        "spinup_mode": getattr(config.earth, "ice_spinup", "full"),
        "params": params,
        "status": res.status,
        "time_yr": st.time_yr,
        "phases": res.phases,
        "wall_load_s": round(t_load, 2),
        "wall_build_s": round(t_build, 2),
        "wall_spinup_s": round(wall_spin, 2),
        "init": args.init,
        "wall_seed_s": round(t_seed, 3),
        "snapshot_overhead_s": round(snap_over[0], 3),
        "wall_refine_s": round(wall_spin - snap_over[0], 3),
        "seed_meta": seed_meta,
        "seed_kg": float(st0.seed_kg),
        "ledger": {
            k: (float(v) if isinstance(v, (int, float, np.number)) else v)
            for k, v in res.ledger.items()
        },  # fmt: skip
        "history": res.history,
        "snapshots": snaps,
        "state_sha": _sha(st.ice_kg, st.firn_kg, st.span_yr),
        "steps": {
            "attempted": len(steps_log),
            "accepted": sum(1 for s in steps_log if s[2]),
            "rejected": sum(1 for s in steps_log if not s[2]),
            "iterations": int(sum(s[3] for s in steps_log)),
        },
    }
    with open(out / "steps.csv", "w") as fh:
        fh.write("t_start,dt,accepted,iterations,dt_level_after\n")
        for s in steps_log:
            fh.write(f"{s[0]:.6f},{s[1]:.6f},{int(s[2])},{s[3]},{s[4]}\n")
    if not args.no_handoff:
        t0 = time.perf_counter()
        acc, hrec = HO.window(cr, st, 30.0, step_cap=HO.WINDOW_STEP_CAP_YR)
        rec["handoff_s"] = round(time.perf_counter() - t0, 2)
        rec["handoff"] = {k: v for k, v in hrec.items() if k != "solver"}
        np.savez_compressed(out / "runoff.npz",
                            melt_kg=(acc["firn_melt"] + acc["ice_melt"]) / 30.0,
                            calving_kg=(acc["calving_sea"] + acc["calving_lake"]) / 30.0,
                            accumulation_kg=acc["accumulation"] / 30.0)  # fmt: skip
    rec["peak_rss_gb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 3)
    (out / "run.json").write_text(json.dumps(rec, indent=1, default=str))
    print(f"{args.world} {over} status={res.status} t={st.time_yr:.1f} "
          f"spinup={wall_spin:.1f}s steps={rec['steps']} sha={rec['state_sha']}")  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
