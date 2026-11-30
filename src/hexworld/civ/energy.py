"""Natural energy potential (TZ 6.0 §8.4, 6.0.1 §25, C35).

* Hydro: ``P = ρ g Q_use H η`` on the *distinct* local drop of every river link (never the
  cumulative drop times the downstream Q); ``Q_use`` = monthly Q minus the environmental
  reserve; firm power = the lowest month; zero head -> zero (N14, N39, T57).
  Theoretical stream power ``ρ g Q Δz`` is reported separately from the technical one.
* Biomass: sustainable fuelwood increment (5.5 harvest cap) × lower heating value; the
  standing stock is never an annual flow.
* Fossil: in-situ energy of accessible lots = a stock (J), never a power.
* Wind: ``0.5 ρ E[v³]`` from the four seasonal surface winds as an equal-duration
  distribution (proxy: no sub-seasonal distribution; N16).
* Solar: monthly surface radiation × suitable area × η of the scenario.
* Geothermal: the owner's heat flow (MW) as a proxy, reservoir lots as stocks.
"""

from __future__ import annotations

import numpy as np

from . import numerics as N
from .adapter import DAYS

ENV_RESERVE = 0.3  # share of the monthly flow left in the river [К]
ETA = {"mill": 0.3, "turbine": 0.8}  # mechanical mill vs modern turbine [К]
#: a mill diverts a small flow over a local weir; a turbine uses the link's flow and drop [К]
MILL_Q_MAX = 2.0  # m³/s
MILL_HEAD_MAX = 5.0  # m
WOOD_LHV_J_PER_KG = 15.5e6
PV_ETA = 0.15
AIR_RHO = 1.2
#: lower heating values of fossil commodities, J/kg [Ф typical]
LHV = {
    "peat": 10e6,
    "lignite": 14e6,
    "bituminous_coal": 27e6,
    "anthracite": 30e6,
    "oil": 42e6,
    "condensate": 44e6,
    "natural_gas": 48e6,
    "shale_gas": 48e6,
    "tight_oil": 42e6,
    "coalbed_methane": 48e6,
    "bitumen": 38e6,
    "oil_shale": 8e6,
    "gas_hydrate": 6e6,
}


def hydro(ctx, links, eta_key: str = "mill") -> dict:
    """Per-link and per-hex hydro potential on distinct local heads."""
    head = np.maximum(links.slope * links.length_m, 0.0)  # m, local drop of the link only
    qm = links.q_monthly
    q_use = np.maximum(qm * (1.0 - ENV_RESERVE), 0.0)
    if eta_key == "mill":
        head = np.minimum(head, MILL_HEAD_MAX)
        q_use = np.minimum(q_use, MILL_Q_MAX)
    eta = ETA[eta_key]
    p_m = N.RHO_WATER * N.G_EARTH * q_use * head[:, None] * eta  # W per month
    firm = p_m.min(axis=1)
    hours = DAYS * 24.0
    e_kwh = (p_m * hours[None, :]).sum(axis=1) / 1000.0
    theory = N.RHO_WATER * N.G_EARTH * links.q * head  # W
    n = ctx.n
    per_hex_firm = np.bincount(links.src, weights=firm, minlength=n)
    per_hex_e = np.bincount(links.src, weights=e_kwh, minlength=n)
    per_hex_theory = np.bincount(links.src, weights=theory, minlength=n)
    return {
        "head_m": head,
        "firm_w": firm,
        "annual_kwh": e_kwh,
        "theoretical_w": theory,
        "hex_firm_w": per_hex_firm,
        "hex_annual_kwh": per_hex_e,
        "hex_theoretical_w": per_hex_theory,
        "eta": eta,
        "basis": "distinct local drop per link × monthly Q after a 30 % environmental reserve",
    }


def biomass(ctx) -> np.ndarray:
    """Sustainable fuelwood power, W per hex (5.5 harvest cap × LHV)."""
    lay = ctx.bio.get("layers", {})
    if not lay:
        return np.full(ctx.n, np.nan)  # biosphere 5.5 missing: unknown, not zero
    t = np.asarray(lay.get("fuelwood_harvest_t_cap_yr", np.zeros(ctx.n)), dtype=np.float64)
    return t * 1000.0 * WOOD_LHV_J_PER_KG / (365.0 * 86400.0)


def wind(ctx) -> dict:
    u = ctx.monthly.get("season_wind_surface_u_seasonal_ms")
    v = ctx.monthly.get("season_wind_surface_v_seasonal_ms")
    if u is None or v is None:
        return {"w_m2": None, "status": "missing"}
    sp = np.hypot(np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64))
    ev3 = (sp**3).mean(axis=0)
    return {
        "w_m2": 0.5 * AIR_RHO * ev3,
        "mean_cubed_w_m2": 0.5 * AIR_RHO * sp.mean(axis=0) ** 3,
        "status": "proxy: four seasonal means as equal-duration states (no gust distribution)",
    }


def solar(ctx, area_km2) -> np.ndarray | None:
    r = ctx.monthly.get("radiation_mj_m2_day")
    if r is None:
        return None
    mj_yr = (np.asarray(r, dtype=np.float64) * DAYS[:, None]).sum(axis=0)
    return mj_yr * 1e6 * np.asarray(area_km2) * 1e6 * PV_ETA / (365.0 * 86400.0)  # W


def fossil_stock(lots: list) -> dict:
    """Accessible in-situ energy per hex (J): stock, not flow (T58)."""
    out: dict = {}
    for x in lots:
        lhv = LHV.get(x["commodity_id"])
        if lhv is None or x["technical_t"] <= 0:
            continue
        out[x["hex"]] = out.get(x["hex"], 0.0) + x["technical_t"] * 1000.0 * lhv
    return out
