"""Factors in [0, 1], livelihood scores and epoch suitability (TZ 6.0 §§2, 7, livelihood
profiles). Same formula as :func:`numerics.combine`, vectorized over hexes:

``S = 100 · G · ((1-λ) Σ w f + λ Π f^w)``; an unknown factor (NaN) gives the interval with
f = 0 and f = 1 (no renormalisation of weights, ``base`` = NaN); a gate 0 gives 0, an
unknown gate gives ``[0, upper]``. Indices are "баллы из 100", not probabilities.
"""

from __future__ import annotations

import numpy as np

from . import numerics as N
from .profiles import load


def combine_arrays(weights: dict, factors: dict, lam: float, gate=None) -> dict:
    w = {k: float(v) for k, v in weights.items() if float(v) > 0}
    tot = sum(w.values())
    if abs(tot - 1.0) > 1e-6:
        raise ValueError("weights must sum to 1")
    shape = np.shape(next(iter(factors.values())))

    def u(sub):
        ar = np.zeros(shape)
        geo = np.ones(shape)
        for k, wk in w.items():
            x = np.clip(sub[k], 0.0, 1.0)
            ar = ar + wk * x
            geo = geo * np.where(x > 0, np.power(np.maximum(x, 1e-300), wk), 0.0)
        return 100.0 * ((1.0 - lam) * ar + lam * geo)

    fs = {k: np.asarray(factors[k], dtype=np.float64) for k in w}
    unknown = np.zeros(shape, dtype=bool)
    for k in w:
        unknown |= ~np.isfinite(fs[k])
    lo = u({k: np.nan_to_num(v, nan=0.0) for k, v in fs.items()})
    hi = u({k: np.nan_to_num(v, nan=1.0) for k, v in fs.items()})
    cov = sum(w[k] * np.isfinite(fs[k]) for k in w)
    base = np.where(unknown, np.nan, lo)
    if gate is not None:
        g = np.asarray(gate, dtype=np.float64)
        closed = g == 0
        ung = ~np.isfinite(g)
        base = np.where(closed, 0.0, np.where(ung, np.nan, base))
        lo = np.where(closed | ung, 0.0, lo)
        hi = np.where(closed, 0.0, hi)
    f32 = np.float32
    return {
        "base": base.astype(f32),
        "lower": lo.astype(f32),
        "upper": hi.astype(f32),
        "coverage": np.asarray(cov, dtype=f32),
    }


def gate_from(*essentials):
    """Hard gate from essential factors: any known 0 -> 0; any unknown -> NaN; else 1."""
    g = np.ones(np.shape(essentials[0]))
    for e in essentials:
        e = np.asarray(e, dtype=np.float64)
        g = np.where(np.isfinite(g) & (e <= 0), 0.0, g)
    for e in essentials:
        e = np.asarray(e, dtype=np.float64)
        g = np.where((g != 0) & ~np.isfinite(e), np.nan, g)
    return g


def ring_mean(ctx, x, rings: int = 2):
    """Neighbourhood mean smoothed over ``rings`` hex rings (proxy of a catchment)."""
    nbr = np.asarray(ctx.nbr)
    acc = np.nan_to_num(np.asarray(x, dtype=np.float64))
    for _ in range(rings):
        s = acc.copy()
        c = np.ones_like(acc)
        for d in range(6):
            j = nbr[:, d]
            ok = j >= 0
            s[ok] += acc[j[ok]]
            c[ok] += 1
        acc = s / c
    return acc


LIVELIHOOD_FACTORS = {
    "foraging": ("wild_food", "water", "shelter", "mobility", "seasonal_reliability"),
    "aquatic_food": ("aquatic_food", "water", "shore_access", "storage", "seasonal_reliability"),
    "independent_cultivation": (
        "crop_precursor",
        "crop_suitability",
        "water",
        "storage",
        "buildable_land",
    ),
    "rainfed_farm": ("rainfed_yield", "soil_water", "storage", "resilience"),
    "pastoral": ("forage", "water", "mobility", "seasonal_reliability"),
    "mixed_farm": ("food_portfolio", "water", "storage", "buildable_land", "resilience"),
    "forest_economy": ("sustainable_wood", "wild_food", "access", "water", "resilience"),
    "metal_cluster": ("material_supply", "process_water", "energy", "access", "buildable_land"),
    "hydro_cluster": (
        "hydro_energy",
        "process_water",
        "material_supply",
        "access",
        "buildable_land",
    ),
    "mining_frontier": (
        "technical_stock",
        "access",
        "supplied_water",
        "supplied_food",
        "risk_residual",
    ),
    "maritime_exchange": (
        "shore_access",
        "maritime_connectivity",
        "catchment_opportunity",
        "redundancy",
        "seasonal_reliability",
    ),
}


def livelihood_scores(fac: dict) -> dict:
    """All livelihood profiles on the factor library ``fac`` (arrays)."""
    out = {}
    for p in load("livelihood_profiles")["profiles"]:
        f = {k: fac[k] for k in p["factor_weights"]}
        ess = [
            fac["crop_suitability"] if e == "crop_suitability" else fac[e]
            for e in p["essential_factors"]
        ]
        g = gate_from(*ess)
        out[p["id"]] = combine_arrays(p["factor_weights"], f, float(p["lambda"]), g)
        out[p["id"]]["gate"] = g
    return out


def era_score(era: dict, fac: dict, gate) -> dict:
    w = era["weights"]
    f = {k: fac[k] for k in w if float(w[k]) > 0}
    return combine_arrays(w, f, float(era["blend_lambda"]), gate)


def explain_hex(weights: dict, fac: dict, h: int, lam: float, gate) -> dict:
    """Explanation of one hex reconstructed by the same algorithm (T12)."""
    vals = {
        k: (None if not np.isfinite(fac[k][h]) else float(fac[k][h]))
        for k in weights
        if float(weights[k]) > 0
    }
    g = None if gate is None else gate[h]
    gg = True if g is None or g == 1 else (False if g == 0 else None)
    return N.explain_combination({k: weights[k] for k in vals}, vals, lam, gg)
