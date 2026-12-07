"""DUST-01: dust emission, transport and deposition with one mass budget.

Emission (monthly climatology)

* friction speed of a neutral log profile ``u* = kappa U(10 m) / ln(10 / z0)``;
* the monthly mean wind is not the gust: daily winds follow a Weibull law (k = 2) with
  the monthly mean, and the flux is integrated over it;
* threshold ``u*t`` of fine sand (0.25 m/s on a dry bare surface) raised by soil moisture
  (Fecan-like factor on the moisture above the clay-dependent residual) and by the cover
  (Raupach-like drag partition of the plant cover);
* saltation ``q = C (rho/g) u*^3 (1 - (u*t/u*)^2)`` for ``u* > u*t``, else zero (D01);
  ``C = 2.6``; vertical fine dust ``F = alpha q`` with ``alpha`` from the clay share;
* only the erodible part of the hex emits (bare soil, sand, salt and playa crust; not
  rock, ice, snow, water, nor frozen soil in months below 0 C; vegetation suppresses);
  a hex cannot give more than the loose fine material it holds over the period (supply
  limit, D03).

Transport: each source hex sends its monthly dust down the monthly low-level wind in a
Gaussian puff (same conservative kernel as ash) with a fixed mean travel time per size
class; deposition over the sea is counted as water, past an open edge as boundary out,
and the very fine share as airborne (D05). Sources and sinks are different hexes (D04).

``dust_event_days`` is the expected number of days with ``u* > u*t`` on an erodible hex -
a climatological expectation from the Weibull law, not a counted weather series.
"""

from __future__ import annotations

import math

import numpy as np

from . import core

KAPPA = 0.4
RHO_AIR = 1.2
G = 9.81
C_SALT = 2.6
USTAR_T_DRY = 0.25  # m/s
#: transport classes of emitted dust: (mean travel h, mass share); the rest stays airborne
DUST_CLASSES = ((6.0, 0.45), (24.0, 0.30), (72.0, 0.17))
DUST_AIRBORNE = 0.08
#: mobile fine material available per m^2 of erodible surface over a year, kg/m^2: the
#: persistent preferential sources of the Earth give ~0.2-1 kg/m^2/yr (Sahara-Sahel ~700
#: Tg/yr from ~10 % of its area; Ginoux et al. 2012); hotspots such as the Bodele exceed it
SUPPLY_KG_M2_YR = 1.0
WEIBULL_K = 2.0


def friction_speed(u10, z0_m):
    return KAPPA * np.asarray(u10, dtype=np.float64) / np.log(10.0 / np.asarray(z0_m))


def saltation_flux(ustar, ustar_t):
    """Horizontal saltation flux, kg/(m s); zero at or below the threshold."""
    u = np.asarray(ustar, dtype=np.float64)
    ut = np.asarray(ustar_t, dtype=np.float64)
    q = C_SALT * RHO_AIR / G * u**3 * (1.0 - (ut / np.maximum(u, 1e-9)) ** 2)
    return np.where(u > ut, q, 0.0)


def threshold_ustar(soil_moisture_vol, clay_frac, cover_frac):
    """u*t raised by moisture above the residual (Fecan) and by the plant cover."""
    w = np.asarray(soil_moisture_vol, dtype=np.float64) * 100.0  # gravimetric-ish %
    clay = np.asarray(clay_frac, dtype=np.float64) * 100.0
    w_res = 0.0014 * clay**2 + 0.17 * clay
    f_w = np.where(w > w_res, np.sqrt(1.0 + 1.21 * np.maximum(w - w_res, 0.0) ** 0.68), 1.0)
    cov = np.clip(np.asarray(cover_frac, dtype=np.float64), 0.0, 0.95)
    lam = -np.log1p(-cov)  # frontal area index proxy of the cover
    f_r = np.sqrt((1.0 + 90.0 * lam) * (1.0 - 0.5 * np.minimum(lam, 1.0)))
    return USTAR_T_DRY * f_w * f_r


def weibull_flux_and_days(u_mean, z0, ustar_t, days, nq: int = 24):
    """Mean saltation flux and days above the threshold over a Weibull wind law."""
    u_mean = np.asarray(u_mean, dtype=np.float64)
    lam = u_mean / math.gamma(1.0 + 1.0 / WEIBULL_K)
    qs = (np.arange(nq) + 0.5) / nq
    q_mean = np.zeros_like(u_mean)
    p_above = np.zeros_like(u_mean)
    for q in qs:
        u = lam * (-math.log(1.0 - q)) ** (1.0 / WEIBULL_K)
        us = friction_speed(u, z0)
        flux = saltation_flux(us, ustar_t)
        q_mean += flux / nq
        p_above += (us > ustar_t) / nq
    return q_mean, p_above * days


def erodible_fraction(project) -> np.ndarray:
    b = getattr(project, "biomes", None)
    lay = project.layout
    shape = (lay.height, lay.width)
    if b is None:
        return np.zeros(shape)
    L = b.layers
    bare = np.zeros(shape)
    for k in ("cover_bare_soil", "cover_sand", "cover_salt"):
        if k in L:
            bare = bare + np.nan_to_num(L[k].astype(np.float64))
    land = project.hydro.layers["land_mask"].astype(bool)
    return np.where(land, np.clip(bare, 0.0, 1.0), 0.0)


def dust_atlas(project, report=None) -> dict:
    rep = report or (lambda f: None)
    lay = project.layout
    n = lay.width * lay.height
    shape = (lay.height, lay.width)
    env = getattr(project, "env", None)
    if env is None or getattr(project, "biomes", None) is None:
        return {"available": False, "reason": "soils (4.5) or biomes (5.0) not computed"}
    from .climate import month_days, surface_wind_monthly

    days = month_days(project)
    E = env.layers
    clay = np.nan_to_num(E["clay_frac"].astype(np.float64), nan=0.2)
    sand = np.nan_to_num(E["sand_frac"].astype(np.float64), nan=0.4)
    porosity = np.nan_to_num(E["porosity_vol"].astype(np.float64), nan=0.45)
    soil_mm = np.nan_to_num(env.monthly["soil_storage_monthly_mm"].astype(np.float64))
    depth = np.maximum(np.nan_to_num(E["soil_depth_m"].astype(np.float64), nan=0.5), 0.1)
    snow = env.monthly.get("snowpack_monthly_swe_mm")
    tmon = env.monthly.get("temperature_monthly_c")
    if tmon is not None:
        tmon = np.nan_to_num(tmon.astype(np.float64), nan=10.0)
    erod = erodible_fraction(project)
    cover = np.nan_to_num(project.biomes.layers["vegetation_fraction"].astype(np.float64))
    # fine material in the bare part: sand-silt soils and salt or playa crusts
    fines = np.clip(1.0 - np.nan_to_num(E["coarse_fragment_frac"].astype(np.float64)), 0, 1)
    texture = np.clip(1.2 * sand + 0.6 * (1 - sand - clay), 0.0, 1.0) * fines
    z0 = np.where(cover > 0.3, 0.05, 1.0e-3)
    ws = surface_wind_monthly(project)
    alpha = 10.0 ** (13.4 * np.clip(clay, 0.0, 0.2) - 6.0)  # 1/m (Marticorena-Bergametti)
    hex_m2 = lay.hex_area_km2 * 1e6
    side_m = math.sqrt(hex_m2)
    emis_m = np.zeros((12,) + shape)
    event_days = np.zeros(shape)
    for m in range(12):
        theta = np.clip(soil_mm[m] / (depth * 1000.0), 0.0, 1.0) * porosity
        ut = threshold_ustar(theta, clay, cover)
        if snow is not None:
            ut = np.where(np.nan_to_num(snow[m]) > 5.0, np.inf, ut)  # snow shields
        if tmon is not None:
            ut = np.where(tmon[m] < 0.0, np.inf, ut)  # frozen soil holds its grains
        q, d_above = weibull_flux_and_days(ws[m], z0, ut, days[m])
        # vertical flux over the erodible fines of the hex, kg/m^2 per month
        f = alpha * q * texture * erod * days[m] * 86400.0
        emis_m[m] = f
        event_days += np.where(erod * texture > 0.05, d_above, 0.0)
    # supply limit over the year: no more than the loose fine material
    supply = SUPPLY_KG_M2_YR * texture * erod
    annual = emis_m.sum(axis=0)
    scale = np.where(annual > supply, supply / np.maximum(annual, 1e-30), 1.0)
    emis_m *= scale[None]
    emis_m = np.nan_to_num(emis_m)
    rep(0.4)
    # transport and deposition
    wrap = core.wraps_east_west(project)
    water = ~project.hydro.layers["land_mask"].astype(bool).ravel()
    dep = np.zeros(n)
    led = core.Ledger("mineral_dust")
    winds = _low_level_wind(project)
    hx, hy = lay.centers()
    fx, fy = hx.ravel(), hy.ravel()
    # sources are gathered in blocks of about 60 km (mass-weighted centre and wind)
    blk = max(1, int(round(60.0 / lay.spacing_km)))
    rows, cols = np.divmod(np.arange(n), lay.width)
    nbx = (lay.width + blk - 1) // blk
    block = (rows // blk) * nbx + cols // blk
    nblocks = int(block.max()) + 1
    for m in range(12):
        mass_h = emis_m[m].ravel() * hex_m2
        u, v = winds[m]
        bm = np.bincount(block, mass_h, nblocks)
        keep = np.nonzero(bm > 1e3)[0]  # >= 1 t per block and month
        led.emitted_kg += float(mass_h.sum())
        led.truncated_kg += float(bm.sum() - bm[keep].sum())
        if keep.size == 0:
            continue
        bx = np.bincount(block, mass_h * fx, nblocks)[keep] / bm[keep]
        by = np.bincount(block, mass_h * fy, nblocks)[keep] / bm[keep]
        bu = np.bincount(block, mass_h * u.ravel(), nblocks)[keep] / bm[keep]
        bv = np.bincount(block, mass_h * v.ravel(), nblocks)[keep] / bm[keep]
        for mass, x0, y0, u0, v0 in zip(bm[keep], bx, by, bu, bv, strict=True):
            for t_h, share in DUST_CLASSES:
                t = t_h * 3600.0
                cx = x0 + u0 * t / 1000.0
                cy = y0 - v0 * t / 1000.0
                sig = math.sqrt((0.6 * blk * side_m / 1000.0) ** 2 + 2.0 * 2.0e4 * t / 1e6)
                idx, w, outside = core.gaussian_kernel(lay, cx, cy, sig, wrap=wrap)
                np.add.at(dep, idx, mass * share * w)
                led.boundary_out_kg += mass * share * outside
            led.airborne_kg += mass * DUST_AIRBORNE
    led.water_kg = float(dep[water].sum())
    led.land_kg = float(dep.sum()) - led.water_kg
    rep(1.0)
    deposition = dep / hex_m2
    emission = emis_m.sum(axis=0)
    # soil effect: losing fines on sources, gaining P / K with dust on land sinks
    p_dust, k_dust = 0.0008, 0.02
    gain = np.where(water.reshape(shape), 0.0, deposition.reshape(shape))
    delta = np.clip(gain / 0.5, 0.0, 1.0) * 0.5 - np.clip(emission / 1.0, 0.0, 1.0) * 0.5
    return {
        "available": True,
        "emission_kg_m2_yr": emission.astype(np.float32),
        "emission_monthly_kg_m2": emis_m.astype(np.float32),
        "deposition_kg_m2_yr": deposition.reshape(shape).astype(np.float32),
        "event_days_yr": event_days.astype(np.float32),
        "erodible_fraction": erod.astype(np.float32),
        "fertility_delta": np.where(project.hydro.layers["land_mask"], delta, 0.0).astype(
            np.float32
        ),
        "p_input_kg_m2_yr": (gain * p_dust).astype(np.float32),
        "k_input_kg_m2_yr": (gain * k_dust).astype(np.float32),
        "ledger": led.to_dict(),
        "quality": "threshold_saltation_weibull_wind_gaussian_transport_proxy",
    }


def _low_level_wind(project):
    """Monthly (u, v) near the surface on the hexes, m/s."""
    lay = project.layout
    shape = (lay.height, lay.width)
    atm = getattr(project, "atmosphere", None)
    if atm is not None and getattr(atm, "grid_fields", None):
        from ..pipeline_v54 import sample

        G_ = atm.grid_fields
        hx, hy = lay.centers()
        out = []
        for m in range(12):
            u = sample(atm.grid, G_["wind_u_ms"][m, 1], hx, hy).reshape(shape)
            v = sample(atm.grid, G_["wind_v_ms"][m, 1], hx, hy).reshape(shape)
            out.append((u, v))
        return out
    u = project.hydro.layers["wind_u_ms"].astype(np.float64)
    v = project.hydro.layers["wind_v_ms"].astype(np.float64)
    return [(u, v)] * 12
