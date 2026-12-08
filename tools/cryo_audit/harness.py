"""CRYO-AUDIT-01 diagnostic harness: production cryosphere functions on a frozen snapshot.

Nothing here changes production code or parameters. ``run`` calls the production
``run_cryosphere`` with a :class:`CryoParams` whose fields may be overridden for a
**parameter-only counterfactual** (``spinup_years``, ``equilibrium_retreat``, ``flow``) and
optionally without the seed. ``cover`` re-applies the inline facet-cover block of
``pipeline_v50.run_biomes`` (lines 397-426, copied) to a cryosphere state. ``instrument``
wraps the module functions ``year_end`` / ``flow_step`` / ``month_step`` to record the
transfers the production loop discards (``to_ice``, the ice that flows into a hex without
cold dry units); the wrapped functions return exactly what the originals return.
"""

from __future__ import annotations

import contextlib
import time
from dataclasses import replace

import numpy as np

from hexworld.biomes import cryosphere as C

EPS_NUM_MM = 1e-6  # >> the production mass residual (~1e-7 mm): a numerically real mass
EPS_PHYS_MM = 1.0  # 1 mm w.e. (~1.1 mm of ice): below every rounding shown anywhere
EPS_G = 1e-6  # cover share: numerically positive
RHO_W = C.RHO_W
RHO_ICE = C.RHO_ICE


def load(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def params(meta: dict, **over) -> C.CryoParams:
    cp = C.CryoParams(**meta["cryo_params"])
    return replace(cp, **over) if over else cp


def hex_area_km2(meta) -> float:
    return float(meta["hex_area_km2"])


@contextlib.contextmanager
def instrument(sample_units=None, record_years=True):
    """Record per-year totals of the transfers the production loop does not keep."""
    rec = {"to_ice": [], "to_ice_sample": [], "flow_lost": [], "flow_calls": 0}
    orig_ye, orig_fs = C.year_end, C.flow_step

    def year_end(state, t_mean, cp):
        firn_before = state["firn"] + state["snow"]
        out = orig_ye(state, t_mean, cp)
        rec["to_ice"].append(out.copy() if record_years else out.sum())
        if sample_units is not None:
            rec["to_ice_sample"].append(
                {
                    "to_ice": out[sample_units].copy(),
                    "firn_in": firn_before[sample_units].copy(),
                    "firn": state["firn"][sample_units].copy(),
                    "age": state["firn_age"][sample_units].copy(),
                    "ice": state["ice"][sample_units].copy(),
                }
            )
        return out

    def flow_step(h, z, nbr, spacing_km, a, dt):
        h_new, capped = orig_fs(h, z, nbr, spacing_km, a, dt)
        rec["flow_calls"] += 1
        rec["flow_last"] = (np.asarray(h).copy(), h_new.copy())
        return h_new, capped

    C.year_end, C.flow_step = year_end, flow_step
    try:
        yield rec
    finally:
        C.year_end, C.flow_step = orig_ye, orig_fs


def run(s: dict, meta: dict, years: int | None = None, seed: bool = True, **over):
    """Production ``run_cryosphere`` on the snapshot; returns (CryoResult, seconds)."""
    cp = params(meta, **({"spinup_years": years} if years is not None else {}), **over)
    c = s["cidx"]
    n_hex = int(meta["n_hex"])
    use_seed = seed and (cp.paleo_ice or meta["seed_source"] == "v53_ice_sheet")
    t0 = time.perf_counter()
    res = C.run_cryosphere(
        s["u_hex"][c],
        s["u_w"][c],
        np.ones(c.size, dtype=bool),
        s["t_m"],
        s["p_m"],
        s["pet_m"],
        s["z_hex"],
        s["nbr"],
        float(meta["hex_spacing_km"]),
        n_hex,
        cp,
        seed_ice_hex=s["seed"] if use_seed else None,
        sub_m=s["sub_m"] if s["sub_m"].size else None,
    )
    return res, time.perf_counter() - t0


def cover(s: dict, meta: dict, ice_mm, firn_mm, firn_density, cp=None) -> dict:
    """Glacier / firn / snow cover of every unit and hex from a cryosphere state of the cold
    units (production facet_cover + the firn-density split, pipeline_v50 397-426)."""
    cp = cp or params(meta)
    c = s["cidx"]
    U = s["u_hex"].size
    n_hex = int(meta["n_hex"])
    ice_c = np.zeros(U)
    perennial_c = np.zeros(U)
    acc_c = np.zeros(U)
    clim = np.zeros(U)
    mass = np.zeros(U)
    if c.size:
        fc = C.facet_cover(
            s["t_m"],
            s["p_m"],
            s["pet_m"],
            s["u_lat"][c],
            s["u_sig"][c],
            s["u_w"][c] * hex_area_km2(meta),
            ice_mm + firn_mm,
            cp,
            rh_m=s["rh_m"] if s["rh_m"].size else None,
            wind_ms=s["wind"] if s["wind"].size else None,
            z_m=s["z_rel"],
        )
        ice_c[c] = fc["glacier"]
        perennial_c[c] = fc["snowfield"]
        acc_c[c] = np.minimum(fc["accumulation"], fc["glacier"])
        clim[c] = fc["climate"]
        mass[c] = fc["mass"]
    dens = np.full(U, np.nan)
    dens[c] = firn_density
    firn_dense = np.nan_to_num(dens) >= 550.0
    firn_c = np.where(firn_dense, perennial_c, 0.0)
    snow_c = np.where(firn_dense, 0.0, perennial_c)
    dry = s["u_dry"]
    w = s["u_w"]
    uh = s["u_hex"]

    def hmean(v, mask=None):
        ww = w if mask is None else w * mask
        den = np.bincount(uh, weights=ww, minlength=n_hex)
        num = np.bincount(uh, weights=ww * np.nan_to_num(v), minlength=n_hex)
        return np.where(den > 0, num / np.maximum(den, 1e-12), np.nan)

    water = ~dry
    full = lambda v: hmean(np.where(water, 0.0, v))  # noqa: E731 - cover_* basis (all units)
    return {
        "u_glacier": ice_c,
        "u_firn_c": firn_c,
        "u_snow_c": snow_c,
        "u_acc": acc_c,
        "u_climate": clim,
        "u_mass": mass,
        "glacier_fraction": hmean(ice_c, dry),
        "cover_glacier_ice": full(ice_c),
        "cover_firn": full(firn_c),
        "cover_snow_perennial": full(snow_c),
        "climate_fraction": hmean(clim, dry),
        "mass_fraction": hmean(mass, dry),
        "dry_share": np.bincount(uh, weights=w * dry, minlength=n_hex)
        / np.maximum(np.bincount(uh, weights=w, minlength=n_hex), 1e-12),
    }


def hex_state(s: dict, meta: dict, unit: dict) -> dict:
    """Hex means of the cold-unit reservoirs, on the production basis (the cold dry units of
    the hex) and on the full-hex basis (mass spread over the whole cell)."""
    c = s["cidx"]
    n_hex = int(meta["n_hex"])
    uh = s["u_hex"][c]
    w = s["u_w"][c]
    hw_cold = np.bincount(uh, weights=w, minlength=n_hex)
    w_all = np.bincount(s["u_hex"], weights=s["u_w"], minlength=n_hex)
    out = {"cold_w": hw_cold, "all_w": w_all}
    for k in (
        "ice_swe_mm",
        "firn_swe_mm",
        "snow_max_mm",
        "annual_balance_mm",
        "annual_melt_mm",
        "annual_snowfall_mm",
        "annual_sublimation_mm",
        "ice_flux_net_mm_yr",
        "ice_retreat_mm",
    ):
        if k not in unit:
            continue
        tot = np.bincount(uh, weights=w * unit[k], minlength=n_hex)
        out[k] = np.where(hw_cold > 0, tot / np.maximum(hw_cold, 1e-12), 0.0)  # cold basis
        out[k + "_full"] = np.where(w_all > 0, tot / np.maximum(w_all, 1e-12), 0.0)
    if "firn_age_yr" in unit:
        fm = np.bincount(uh, weights=w * unit["firn_swe_mm"], minlength=n_hex)
        fa = np.bincount(uh, weights=w * unit["firn_swe_mm"] * unit["firn_age_yr"], minlength=n_hex)
        out["firn_age_mass_w"] = np.where(fm > 0, fa / np.maximum(fm, 1e-12), np.nan)
    return out


def verify(s: dict, meta: dict) -> dict:
    """Re-run the production spin-up on the snapshot and compare with the stored arrays."""
    res, sec = run(s, meta)
    c = s["cidx"]
    out = {"runtime_s": round(sec, 2)}
    for k in (
        "ice_swe_mm",
        "firn_swe_mm",
        "firn_age_yr",
        "annual_balance_mm",
        "annual_sublimation_mm",
        "snow_max_mm",
    ):
        st = s.get(f"st_unit_{k}")
        if st is None:
            out[k] = "not_stored"
            continue
        a = np.asarray(st, dtype=np.float64)[c]
        b = np.asarray(res.unit[k], dtype=np.float64)
        # stored as float32 in the project: compare at float32 precision
        d = np.abs(a - b.astype(np.float32).astype(np.float64))
        out[k] = {
            "max_abs_diff": float(np.nanmax(d)) if d.size else 0.0,
            "exact_f32": bool(np.all((d == 0) | (np.isnan(a) & np.isnan(b)))),
        }
    h = np.asarray(s["st_ice_thickness_m"], dtype=np.float64)
    out["hex_ice_thickness_max_abs_diff_m"] = float(
        np.abs(h - res.hex["ice_thickness_m"].astype(np.float32)).max()
    )
    cv = cover(
        s, meta, res.unit["ice_swe_mm"], res.unit["firn_swe_mm"], res.unit["firn_density_kg_m3"]
    )
    for k in ("glacier_fraction", "cover_glacier_ice", "cover_firn"):
        st = np.asarray(s[f"st_{k}"], dtype=np.float64)
        d = np.abs(np.nan_to_num(st) - np.nan_to_num(cv[k]).astype(np.float32))
        out[f"{k}_max_abs_diff"] = float(d.max())
    out["summary_match"] = {
        k: [meta["stored_cryo_summary"].get(k), res.summary.get(k)]
        for k in (
            "ice_hexes",
            "max_ice_thickness_m",
            "equilibrium_retreat_units",
            "mass_residual_mm_max",
        )
    }
    return out
