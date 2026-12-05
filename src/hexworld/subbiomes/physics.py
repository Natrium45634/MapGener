"""Reduced-order relations of TZ 6.1.5 (MAIN §§2-7), SI units, each with a numeric
reference in the acceptance matrix (N01-N16). [Ф] definitions / physical relations,
[А] reduced HexWorld models, [К] provisional settings. Nothing here is calibrated physics
of a real site; the functions refuse to invent a number where an input is unknown.
"""

from __future__ import annotations

import math

import numpy as np

RHO_W = 1000.0  # kg m-3
CP_W = 4180.0  # J kg-1 K-1
L_F = 334_000.0  # J kg-1


# -- areas and denominators (N01-N03) -------------------------------------------------------
def shares(area_patch_m2: float, area_hex_m2: float, area_land_m2: float) -> tuple:
    """[Ф] ``f_patch = A/A_hex`` and ``f_land = A/A_land`` - two different denominators."""
    f_hex = area_patch_m2 / area_hex_m2 if area_hex_m2 > 0 else math.nan
    f_land = area_patch_m2 / area_land_m2 if area_land_m2 > 0 else math.nan
    return f_hex, f_land


def partition_total(areas, overlays=()) -> float:
    """Non-overlapping patches add up; overlays never add area (N02)."""
    del overlays
    return float(sum(areas))


def union_two(a: float, b: float, overlap: float) -> float:
    """Area of two complexes that share ``overlap`` (N03): never the plain sum."""
    if overlap < 0 or overlap > min(a, b):
        raise ValueError("overlap outside [0, min(a, b)]")
    return a + b - overlap


# -- degree days (N04) ------------------------------------------------------------------------
def gdd(t_daily_c, base: float = 5.0) -> float:
    """[Ф] growing degree days ``sum max(0, T - b)`` in K day."""
    t = np.asarray(t_daily_c, dtype=float)
    return float(np.maximum(0.0, t - base).sum())


def tdd_fdd(t_ground_daily_c) -> tuple[float, float]:
    """[Ф] thawing / freezing degree days of the ground (K day)."""
    t = np.asarray(t_ground_daily_c, dtype=float)
    return float(np.maximum(0.0, t).sum()), float(np.maximum(0.0, -t).sum())


# -- water, salt, snow, thaw (N05-N08) ------------------------------------------------------
def water_balance_m3(
    area_m2, p_liquid_m, aet_m, melt_snow_m3, melt_ice_m3, q_in_m3, q_out_m3, freeze_m3,
    g_in_m3=0.0, g_out_m3=0.0,
) -> float:  # fmt: skip
    """[Ф] ``dW = P A + M_snow + M_ice + Q_in + G_in - AET A - Q_out - G_out - Freeze`` (m3)."""
    vals = (area_m2, p_liquid_m, aet_m, melt_snow_m3, melt_ice_m3, q_in_m3, q_out_m3, freeze_m3)
    if any(v is None for v in vals):
        raise ValueError("unknown flux: the balance is not computed (unknown Q is not 0)")
    return (
        p_liquid_m * area_m2 + melt_snow_m3 + melt_ice_m3 + q_in_m3 + g_in_m3
        - aet_m * area_m2 - q_out_m3 - g_out_m3 - freeze_m3
    )  # fmt: skip


def concentration_kg_m3(dissolved_kg: float, liquid_m3: float) -> float | None:
    """[Ф] ``C = M/V``; a dry residue (V = 0) has no concentration (None, never inf)."""
    if liquid_m3 <= 0:
        return None
    return dissolved_kg / liquid_m3


def snow_resistance(h_snow_m: float, k_snow: float) -> float:
    """[Ф] ``R_snow = h/k`` (m2 K W-1); no snow -> 0, k <= 0 is rejected."""
    if h_snow_m <= 0:
        return 0.0
    if k_snow <= 0:
        raise ValueError("snow conductivity must be positive")
    return h_snow_m / k_snow


def stefan_depth_m(k_w_mk: float, i_t_ks: float, theta_ice: float) -> float | None:
    """[А] idealised Stefan thaw depth ``sqrt(2 k I_T / (rho_w L_f theta_i))``; not applied
    without ground ice (theta_i <= 0 -> None) - a proxy, never an exact active layer."""
    if theta_ice <= 0 or i_t_ks <= 0:
        return None
    return math.sqrt(2.0 * k_w_mk * i_t_ks / (RHO_W * L_F * theta_ice))


# -- strips, nutrients, heat (N09-N15) ------------------------------------------------------
def strip_area_m2(length_m: float, width_m: float) -> float:
    """[А] candidate area of a wet strip ``L w`` before clipping and union."""
    return max(length_m, 0.0) * max(width_m, 0.0)


def nitrogen_input_kg(birds, active_days, kg_n_per_bird_day, fraction_here) -> float:
    """[А] ornithogenic N delivery per step (kg)."""
    return birds * active_days * kg_n_per_bird_day * fraction_here


def advective_heat_w(q_m3_s, t_src_c, t_ref_c, rho=RHO_W, cp=CP_W) -> float | None:
    """[А] sensible heat of a spring ``rho cp Q max(0, Tsrc - Tref)`` (W); unknown -> None."""
    if q_m3_s is None or t_src_c is None or t_ref_c is None:
        return None
    return rho * cp * q_m3_s * max(0.0, t_src_c - t_ref_c)


def distribute_heat(p_available_w: float, weights, areas_m2) -> tuple[np.ndarray, float]:
    """[А] ``P_i = P w_i A_i / sum(w_j A_j)``; returns the shares and the unallocated rest
    (losses / export), so the budget is never exceeded nor lost."""
    w = np.asarray(weights, float) * np.asarray(areas_m2, float)
    s = w.sum()
    if s <= 0 or p_available_w <= 0:
        return np.zeros_like(w), max(p_available_w, 0.0)
    p = p_available_w * w / s
    return p, p_available_w - float(p.sum())


def warming_k(power_w: float, u_w_m2k: float, area_m2: float) -> float | None:
    """[А] steady warming ``dT = P / (U A)``; U, A must be positive."""
    if u_w_m2k <= 0 or area_m2 <= 0:
        return None
    return power_w / (u_w_m2k * area_m2)


def outflow_excess_k(dt0_k, h_w_m2k, perimeter_m, x_m, q_m3_s, rho=RHO_W, cp=CP_W):
    """[А] cooling of a thermal outflow ``(T0-Ta) exp(-h P x / (rho cp Q))``; Q = 0 means no
    flowing outflow at all (None)."""
    if not q_m3_s or q_m3_s <= 0:
        return None
    return dt0_k * math.exp(-h_w_m2k * perimeter_m * x_m / (rho * cp * q_m3_s))


def melt_cap_kg(energy_j: float, ice_available_kg: float | None = None) -> float:
    """[Ф] ``M_melt L_f <= E``; also capped by the ice that exists."""
    m = max(energy_j, 0.0) / L_F
    return m if ice_available_kg is None else min(m, max(ice_available_kg, 0.0))


def array_bytes(n_cells: int, n_fields: int, bytes_per: int = 4, months: int = 1) -> int:
    """Memory of dense float32 fields (N16, decimal units in the report)."""
    return n_cells * n_fields * bytes_per * months


#: [К] steady loss coefficient of warmed ground (W m-2 K-1) and the warming that defines a
#: "warm ground" patch; the heated area of a source is ``A = P / (U dT_patch)``
U_GROUND = 10.0
DT_WARM_K = 10.0


def heated_area_m2(heat_w: float) -> float:
    """[А] area a source of ``heat_w`` can keep ``DT_WARM_K`` above ambient (m2)."""
    return max(heat_w, 0.0) / (U_GROUND * DT_WARM_K)
