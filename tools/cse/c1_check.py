"""CSE C1: CryosphereState v1 of a stored world through the LEGACY adapter, and its checks.

Loads the world bank checkpoints up to the Earth stage (a stage whose code changed is
regenerated), builds the state,
runs the HARD / FUNCTIONAL / DIAGNOSTIC checks and writes them as JSON. The flux handoff is
requested first (K5); ``--drop-handoff`` leaves it unrequested, to show that a missing
source makes the ledger INDETERMINATE, not 0.

    python tools/cse/c1_check.py out.json --world B01 --store <bank>/B01/store
"""

from __future__ import annotations

import argparse
import json
import time


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--until", default="v53")
    ap.add_argument("--drop-handoff", action="store_true", help="leave the handoff unrequested")
    a = ap.parse_args()

    from hexworld.cryo import stage as CS
    from hexworld.cryo_state import adapter, validate
    from hexworld.cryo_state import contract as C
    from hexworld.cryo_state.ledger import from_handoff
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    project, _ = run_with_checkpoints(
        world_config(a.world), CheckpointStore(a.store), until=a.until, save_groups=[]
    )
    if not a.drop_handoff:  # the ledger needs the handoff window: computed on request (K5)
        from hexworld.cryo import handoff as HO

        HO.ensure(project)
    t0 = time.perf_counter()
    st = adapter.from_project(project)
    t_adapt = time.perf_counter() - t0
    t0 = time.perf_counter()
    res = validate.check(st, project)
    t_check = time.perf_counter() - t0
    led = from_handoff(CS.canonical(project)[1])
    out = {
        "world": a.world,
        "provenance": {k: v for k, v in st.provenance.items() if k != "quality"},
        "verdict": validate.verdict(res),
        "checks": res,
        "ledger_1yr": {
            "terms": led.terms,
            "status": led.status,
            "numerical_kg": led.numerical_kg,
            "storage_change_kg": led.storage_change_kg,
            "closure": led.closure(),
        },  # fmt: skip
        "field_status": {f.name: st.field_status(f.name) for f in C.FIELDS},
        "reasons": st.reason,
        "na_cells": {k: int(v.sum()) for k, v in st.na_mask.items()},
        "adapter_s": round(t_adapt, 3),
        "check_s": round(t_check, 3),
    }
    with open(a.out, "w") as fh:
        json.dump(out, fh, indent=1, default=str)
    brief = [(r["check"], r["status"]) for r in res if r["role"] != "DIAGNOSTIC"]
    print(a.world, out["verdict"], brief)


if __name__ == "__main__":
    main()
