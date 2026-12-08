"""One surface mass balance for every support of the land cryosphere (CRYO-09, D9).

A hex is split into 3 x 3 facets: three heights (3-point Gauss-Hermite nodes of the sub-hex
height spread ``sigma``) times three aspects (poleward, level, equatorward slopes). Every
facet gets the hex forcing moved to its own height **once** (the forcing refers to the mean
bare surface of the hex)::

    T_f = T + lapse * (dz_f + rise),   rise = (1 - rho_i / rho_m) * H_body (ice-covered part)
    P_f = P * exp(-PRECIP_CC * lapse * rise)     (Clausius-Clapeyron, ice surface only)

The snowfall of the hex is shared out evenly over the facets (no snow from the air in the
downscaling). The year starts after the locally warmest month; each month: snowfall by the
air-temperature phase, sublimation, degree-day melt of the snow (``k_snow``, scaled by the
clear-sky radiation of the facet). What is left of the year after the snow is gone is the
**ablation potential** of a bare firn / ice surface: the effective degree days ``e_left``
(K day, melts firn with ``k_firn`` and ice with ``k_ice``) and the sublimation left over.
The snow that survives the year becomes firn. Melt and rain leave as runoff (no refreezing
in this version: ``no_refreeze``).

The degree-day factors are the calibrated mountain set of TerraSpan 1.27 (snow 3.5, ice
7 mm w.e. per K day; firn melts like snow); the former earth v5.3 ice-sheet model used a
single factor 5 for snow and ice. Monthly means with a 4 K daily spread make a PDD proxy, not
measured daily degree days.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stages.environment import MONTH_DAYS, positive_degree_days

RHO_W = 1000.0
RHO_ICE = 917.0
RHO_MANTLE = 3300.0
LAPSE = 0.0065  # K/m, cooling with height
PRECIP_CC = 0.07  # 1/K
SURFACE_RISE_SHARE = 1.0 - RHO_ICE / RHO_MANTLE

_GH_DZ = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])
_GH_W = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
_ASPECT_K = np.array([1.0, 0.0, -1.0])  # poleward, level, equatorward
_ASPECT_W = np.array([0.25, 0.5, 0.25])
#: facet table: height node, aspect class and plan-area weight of each of the 9 facets
FACET_DZ = np.repeat(_GH_DZ, 3)
FACET_ASPECT = np.tile(_ASPECT_K, 3)
FACET_W = np.repeat(_GH_W, 3) * np.tile(_ASPECT_W, 3)
N_FACETS = 9


@dataclass(frozen=True)
class SMBParams:
    k_snow_mm: float = 3.5
    k_firn_mm: float = 3.5
    k_ice_mm: float = 7.0
    daily_sd_c: float = 4.0
    sublimation_share: float = 0.12  # of PET in freezing months, when no humidity / wind
    radiative_share: float = 0.6
    slope_length_m: float = 800.0
    #: environmental lapse rate (K/m) of the sub-hex height and ice-surface corrections; the
    #: hex forcing already holds the climate lapse at the mean bare surface, so this applies
    #: only to departures from that surface (no double count). Set from
    #: ``config.climate.lapse_rate_c_per_km`` by the stage.
    lapse_k_per_m: float = LAPSE
    slope_max_deg: float = 40.0


class ForcingError(ValueError):
    """Invalid forcing on an active support (D8): carries reason codes and the cells."""

    def __init__(self, reasons: dict):
        self.reasons = reasons
        super().__init__("; ".join(f"{k}: {v['cells']} cells" for k, v in reasons.items()))


def validate_forcing(active, **fields) -> dict:
    """Reason codes for non-finite or impossible forcing on the active cells.

    ``fields``: name -> array whose last axis is the cell axis. Precipitation, PET and
    sublimation must be finite and >= 0, temperature finite, sigma finite and >= 0.
    Returns {} when valid; otherwise {code: {"cells": count, "first": [indices]}}.
    """
    act = np.asarray(active, dtype=bool)
    out = {}
    for name, arr in fields.items():
        if arr is None:
            continue
        a = np.asarray(arr, dtype=np.float64)
        bad = ~np.isfinite(a)
        if name in ("precip", "pet", "sublimation", "sigma"):
            bad |= a < 0
        bad = bad.reshape(-1, a.shape[-1]).any(axis=0) & act
        if bad.any():
            idx = np.nonzero(bad)[0]
            out[f"invalid_{name}"] = {"cells": int(idx.size), "first": idx[:10].tolist()}
    return out


def sublimation_monthly(t_m, pet_m, sp: SMBParams, rh_m=None, wind_ms=None, z_m=None):
    """Monthly sublimation potential (mm w.e.): bulk-aerodynamic when humidity and wind are
    known, else ``sublimation_share`` of PET in freezing months - one scheme per world."""
    if rh_m is not None and wind_ms is not None and z_m is not None:
        from ..biomes.cryosphere import sublimation_potential

        return sublimation_potential(t_m, rh_m, wind_ms, z_m), "bulk_aerodynamic"
    return np.where(np.asarray(t_m) < 0.0, sp.sublimation_share * np.asarray(pet_m), 0.0), (
        "pet_share"
    )


def radiation_factors(lat_deg, sigma_m, sp: SMBParams):
    """(9, 12, m) degree-day scaling of every facet by its clear-sky radiation."""
    from ..topoclimate.solar import REPRESENTATIVE_DOY, ra_analytic, ra_ns_slope

    lat = np.asarray(lat_deg, dtype=np.float64)
    m = lat.size
    sig = np.maximum(np.nan_to_num(np.asarray(sigma_m, dtype=np.float64)), 0.0)
    hemi = np.where(lat >= 0.0, 1.0, -1.0)
    s_deg = np.minimum(np.degrees(np.arctan(sig / sp.slope_length_m)), sp.slope_max_deg)
    ra0 = np.stack([ra_analytic(np.radians(lat), REPRESENTATIVE_DOY[k, 1]) for k in range(12)])
    per_aspect = []
    for a_k in _ASPECT_K:
        if a_k == 0.0:
            per_aspect.append(np.ones((12, m)))
            continue
        lat_eq = np.clip(lat + a_k * hemi * s_deg, -90.0, 90.0)
        ra = np.stack(
            [
                ra_ns_slope(np.radians(lat), np.radians(lat_eq), REPRESENTATIVE_DOY[k, 1])
                for k in range(12)
            ]
        )
        ratio = np.where(ra0 > 0.5, ra / np.maximum(ra0, 1e-9), 1.0)
        per_aspect.append(1.0 - sp.radiative_share + sp.radiative_share * np.clip(ratio, 0, 3))
    return np.stack([per_aspect[k % 3] for k in range(N_FACETS)])


def _phase(t):
    x = np.clip((t + 1.0) / 3.0, 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)


def annual(t_m, p_m, sub_m, sigma_m, kf, sp: SMBParams, rise_m=None):
    """Annual facet potentials, every array (9, m), mm w.e. / K day per year.

    ``rise_m`` (m,) surface rise of an ice-covered facet (None: bare surface).
    Returns dict: snowfall, rain, surviving (snow left at the end of the year), snow_melt,
    snow_sublimation, e_left (effective degree days after the snow), sub_left (sublimation
    potential after the snow), t_mean (annual mean facet temperature).
    """
    t_m = np.asarray(t_m, dtype=np.float64)
    p_m = np.asarray(p_m, dtype=np.float64)
    m = t_m.shape[1]
    sig = np.maximum(np.asarray(sigma_m, dtype=np.float64), 0.0)
    dz = FACET_DZ[:, None] * sig[None, :]  # (9, m)
    rise = np.zeros(m) if rise_m is None else np.maximum(np.asarray(rise_m, np.float64), 0.0)
    lapse = float(sp.lapse_k_per_m)
    dt_c = -lapse * (dz + rise[None, :])  # (9, m)
    p_scale = np.exp(-PRECIP_CC * lapse * rise)[None, :]
    start = (np.argmax(t_m, axis=0) + 1) % 12
    cols = np.arange(m)
    snow = np.zeros((N_FACETS, m))
    out = {
        k: np.zeros((N_FACETS, m))
        for k in ("snowfall", "rain", "snow_melt", "snow_sublimation", "e_left", "sub_left")
    }
    days_all = np.asarray(MONTH_DAYS, dtype=np.float64)
    for step in range(12):
        mi = (start + step) % 12
        t = t_m[mi, cols][None, :] + dt_c
        p = p_m[mi, cols][None, :] * p_scale
        sf = p * _phase(t)
        snow = snow + sf
        sub_pot = np.broadcast_to(np.asarray(sub_m, dtype=np.float64)[mi, cols][None, :], t.shape)
        sub = np.minimum(sub_pot, snow)
        snow = snow - sub
        pdd = positive_degree_days(t, sp.daily_sd_c, days_all[mi][None, :])
        kfm = kf[:, mi, cols]
        pot = sp.k_snow_mm * kfm * pdd
        melt = np.minimum(snow, pot)
        snow = snow - melt
        left = np.where(pot > 0, 1.0 - melt / np.maximum(pot, 1e-12), 0.0)
        out["snowfall"] += sf
        out["rain"] += p - sf
        out["snow_melt"] += melt
        out["snow_sublimation"] += sub
        out["e_left"] += np.clip(left, 0.0, 1.0) * kfm * pdd
        out["sub_left"] += sub_pot - sub
    out["surviving"] = snow
    out["t_mean"] = t_m.mean(axis=0)[None, :] + dt_c
    return out


def facet_balance_bare(pot, sp: SMBParams):
    """(9, m) climatological net balance of a bare ice surface (mm w.e./yr): accumulation
    minus the ablation potential with unlimited ice under the snow (diagnostic only)."""
    return pot["surviving"] - sp.k_ice_mm * pot["e_left"] - pot["sub_left"]
