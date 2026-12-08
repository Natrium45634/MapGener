"""CRYO-AUDIT-01 §7: spin-up length experiments on a frozen snapshot (frozen climate).

Every checkpoint is a separate production ``run_cryosphere`` with ``spinup_years = N`` (a
parameter-only counterfactual, what the build would give with that limit, including the
end-of-run equilibrium retreat). Variants:

* ``prod``       seed (v53 sheet / paleo seed) + flow + equilibrium retreat (the build);
* ``no_retreat`` as prod, ``equilibrium_retreat=False``;
* ``cold_start`` no seed, flow and retreat on (pure accumulation from zero);
* ``no_flow``    as prod, ``flow=False``.

The climate is frozen (the cryosphere has no feedback on T / P in this build). A global
budget in kg is accumulated by wrapping ``month_step`` (area-weighted sums only; the
returned fluxes are untouched). Usage:
python tools/cryo_audit/spinup.py SNAP_DIR WORLD VARIANT[,VARIANT] OUT_DIR [YEARS,...]
"""

from __future__ import annotations

import csv
import json
import os
import resource
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import harness as Hn  # noqa: E402

from hexworld.biomes import cryosphere as C  # noqa: E402

YEARS = (1, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000)
VARIANTS = {
    "prod": {},
    "no_retreat": {"equilibrium_retreat": False},
    "cold_start": {"_seed": False},
    "no_flow": {"flow": False},
}
BUDGET_S = 900.0  # one full-world diagnostic run (TZ §7.1 suggestion)


def one(s, meta, years, variant):
    over = dict(VARIANTS[variant])
    seed = over.pop("_seed", True)
    c = s["cidx"]
    A = Hn.hex_area_km2(meta) * 1e6
    w = s["u_w"][c]
    acc = {"snowfall": 0.0, "melt": 0.0, "sublimation": 0.0, "rain": 0.0}
    to_ice = {"total": 0.0, "last": 0.0}
    orig_ms, orig_ye = C.month_step, C.year_end
    seed_mm = None

    def month_step(state, *a, **k):
        fl = orig_ms(state, *a, **k)
        for key in acc:
            acc[key] += float(w @ fl[key])
        return fl

    def year_end(state, t_mean, cp):
        out = orig_ye(state, t_mean, cp)
        v = float(w @ out)
        to_ice["total"] += v
        to_ice["last"] = v
        return out

    C.month_step, C.year_end = month_step, year_end
    try:
        res, sec = Hn.run(s, meta, years=years, seed=seed, **over)
    finally:
        C.month_step, C.year_end = orig_ms, orig_ye
    u = res.unit
    if seed:
        seed_mm = np.where(True, s["seed"][s["u_hex"][c]] * Hn.RHO_ICE / Hn.RHO_W * 1000.0, 0.0)
    m0 = float(w @ seed_mm) if seed_mm is not None else 0.0
    m_f = float(w @ u["firn_swe_mm"])
    m_i = float(w @ u["ice_swe_mm"])
    retreat = float(w @ u["ice_retreat_mm"])
    flow_net = float(w @ u["ice_flux_net_mm_yr"]) * max(years, 1)
    # closed budget of the cold-unit column (snow ends every year at 0): kg
    resid = (m_f + m_i) - (
        m0 + acc["snowfall"] - acc["melt"] - acc["sublimation"] + flow_net - retreat
    )
    hx = Hn.hex_state(s, meta, u)
    cv = Hn.cover(s, meta, u["ice_swe_mm"], u["firn_swe_mm"], u["firn_density_kg_m3"])
    H = res.hex["ice_thickness_m"]
    G = np.nan_to_num(cv["cover_glacier_ice"])
    land = s["land_mask"] & ~s["lake"]
    Ah = Hn.hex_area_km2(meta)
    row = {
        "years": years,
        "runtime_s": round(sec, 2),
        "rss_peak_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "stop_reason": "spinup_years_reached",
        "firn_mass_kg": m_f * A,
        "ice_mass_kg": m_i * A,
        "seed_mass_kg": m0 * A,
        "snowfall_kg": acc["snowfall"] * A,
        "melt_kg": acc["melt"] * A,
        "sublimation_kg": acc["sublimation"] * A,
        "to_ice_total_kg": to_ice["total"] * A,
        "to_ice_last_year_kg": to_ice["last"] * A,
        "retreat_removed_kg": retreat * A,
        "flow_net_kg": flow_net * A,
        "budget_residual_kg": resid * A,
        "unit_residual_mm_max": res.summary["mass_residual_mm_max"],
        "firn_area_km2": float((hx["firn_swe_mm"] > Hn.EPS_PHYS_MM).sum() * Ah),
        "ice_area_hex_km2": float((H > 0).sum() * Ah),
        "ice_hexes_ge10m": int((H >= 10).sum()),
        "G_area_km2": float((G * Ah).sum()),
        "G_ge05_hexes": int((G >= 0.5).sum()),
        "H_mean_m_icehex": float(H[H > 0].mean()) if (H > 0).any() else 0.0,
        "H_max_m": float(H.max()),
        "smb_last_year_kg": float(w @ u["annual_balance_mm"]) * A,
        "conflict_G_pos_H0": int(((G > Hn.EPS_G) & (H <= 0) & land).sum()),
        "conflict_G_ge05_H0": int(((G >= 0.5) & (H <= 0) & land).sum()),
        "conflict_G_area_km2": float((G * Ah)[(G > Hn.EPS_G) & (H <= 0) & land].sum()),
        "G_climate_area_km2": float(
            (np.nan_to_num(cv["climate_fraction"]) * cv["dry_share"] * Ah).sum()
        ),
        "G_mass_area_km2": float((np.nan_to_num(cv["mass_fraction"]) * cv["dry_share"] * Ah).sum()),
        "flow_capped_edges": res.summary["flow_d_capped_edges"],
    }
    maps = {
        "H": H.astype(np.float32),
        "F": hx["firn_swe_mm"].astype(np.float32),
        "G": G.astype(np.float32),
        "I": hx["ice_swe_mm"].astype(np.float32),
    }
    return row, maps


def main(argv):
    snap_dir, world, variants, out = argv[1], argv[2], argv[3].split(","), argv[4]
    years = tuple(int(y) for y in argv[5].split(",")) if len(argv) > 5 else YEARS
    os.makedirs(out, exist_ok=True)
    s = Hn.load(f"{snap_dir}/{world}.npz")
    with open(f"{snap_dir}/{world}.meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    rows = []
    for v in variants:
        rate = None
        for y in years:
            if rate is not None and rate * y > BUDGET_S:
                rows.append(
                    {
                        "world": world,
                        "variant": v,
                        "years": y,
                        "stop_reason": f"skipped_budget_est_{rate * y:.0f}s",
                    }
                )
                continue
            t = time.time()
            row, maps = one(s, meta, y, v)
            # per-year cost of the longest run so far (a 1-year run is dominated by the fixed
            # cover / setup cost and would over-estimate the long runs)
            rate = (time.time() - t) / max(y, 1)
            row = {"world": world, "variant": v, **row}
            rows.append(row)
            np.savez_compressed(f"{out}/{world}_{v}_{y}.npz", **maps)
            print(
                json.dumps(
                    {
                        k: row[k]
                        for k in (
                            "world",
                            "variant",
                            "years",
                            "runtime_s",
                            "ice_mass_kg",
                            "firn_mass_kg",
                            "conflict_G_pos_H0",
                            "budget_residual_kg",
                        )
                    }
                ),
                flush=True,
            )
    keys = sorted(
        {k for r in rows for k in r}, key=lambda k: (k not in ("world", "variant", "years"), k)
    )
    with open(f"{out}/{world}_{'_'.join(variants)}.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main(sys.argv)
