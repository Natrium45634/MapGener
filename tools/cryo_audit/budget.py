"""CRYO-AUDIT-01 §6: where the ice-flow mass goes (production 100-year spin-up, frozen climate).

``run_cryosphere`` moves hex ice with ``flow_step`` (volume-conserving on full hex cells) and
then writes the change back to the cold units of each hex. Recorded per flow call (wrapper,
outputs untouched):

* ``flow_step_volume_change``   sum (h_new - h) * A over all hexes (conservation of flow_step);
* ``lost_to_hexes_without_cold_units`` ice that flowed into a hex with no cold dry unit
  (sea, lake, warm land) and is zeroed (``np.where(hex_w > 0, h_new, 0)``; ``lost`` deleted);
* ``basis_mismatch`` sum (h_new - h) * (1 - hex_w) * A on hexes with 0 < hex_w < 1: the flow
  treats the cold-unit thickness as a full-cell thickness;
* the actual change of the unit ice mass, from the state before / after each flow block.

Usage: python tools/cryo_audit/budget.py SNAP_DIR WORLD OUT_JSON [YEARS]
"""

from __future__ import annotations

import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import harness as Hn  # noqa: E402

from hexworld.biomes import cryosphere as C  # noqa: E402


def main(argv):
    snap_dir, world, out = argv[1], argv[2], argv[3]
    years = int(argv[4]) if len(argv) > 4 else None
    s = Hn.load(f"{snap_dir}/{world}.npz")
    with open(f"{snap_dir}/{world}.meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    c = s["cidx"]
    n = int(meta["n_hex"])
    A = Hn.hex_area_km2(meta) * 1e6
    hex_w = np.bincount(s["u_hex"][c], weights=s["u_w"][c], minlength=n)
    land = s["land_mask"] & ~s["lake"]
    ocean_like = ~land
    kg = Hn.RHO_ICE * A  # 1 m of ice on a full cell
    acc = {
        "calls": 0,
        "flow_step_volume_change_kg": 0.0,
        "lost_to_hexes_without_cold_units_kg": 0.0,
        "lost_into_sea_or_lake_hexes_kg": 0.0,
        "lost_into_warm_land_hexes_kg": 0.0,
        "basis_mismatch_kg": 0.0,
        "first_year_flow_mass_change_kg": None,
    }
    orig = C.flow_step

    def flow_step(h, z, nbr, spacing_km, a, dt):
        h_new, capped = orig(h, z, nbr, spacing_km, a, dt)
        d = h_new - h
        acc["calls"] += 1
        acc["flow_step_volume_change_kg"] += float(d.sum() * kg)
        nc = hex_w <= 0
        acc["lost_to_hexes_without_cold_units_kg"] += float(h_new[nc].sum() * kg)
        acc["lost_into_sea_or_lake_hexes_kg"] += float(h_new[nc & ocean_like].sum() * kg)
        acc["lost_into_warm_land_hexes_kg"] += float(h_new[nc & land].sum() * kg)
        part = (hex_w > 0) & (hex_w < 1)
        bm = float((d * (1 - hex_w))[part].sum() * kg)
        acc["basis_mismatch_kg"] += bm
        if acc["first_year_flow_mass_change_kg"] is None:
            acc["first_year_flow_mass_change_kg"] = float(
                (np.where(hex_w > 0, d, 0) * hex_w).sum() * kg
            )
        return h_new, capped

    C.flow_step = flow_step
    try:
        res, sec = Hn.run(s, meta, years=years)
    finally:
        C.flow_step = orig
    w = s["u_w"][c]
    yrs = years or Hn.params(meta).spinup_years
    flux_total = float(w @ res.unit["ice_flux_net_mm_yr"]) * yrs * A  # kg
    acc["unit_ice_flux_net_total_kg"] = flux_total
    acc["expected_from_decomposition_kg"] = -(
        acc["lost_to_hexes_without_cold_units_kg"] + acc["basis_mismatch_kg"]
    )
    acc["unexplained_kg (clamps)"] = flux_total - acc["expected_from_decomposition_kg"]
    acc["retreat_removed_kg"] = float(w @ res.unit["ice_retreat_mm"]) * A
    acc["hex_w_partial_hexes_with_ice"] = int(
        ((hex_w > 0) & (hex_w < 1) & (res.hex["ice_thickness_m"] > 0)).sum()
    )
    acc["years"] = yrs
    acc["runtime_s"] = round(sec, 2)
    with open(out, "w", encoding="utf-8") as f:
        json.dump(acc, f, indent=1)
    print(world, json.dumps(acc, indent=1))


if __name__ == "__main__":
    main(sys.argv)
