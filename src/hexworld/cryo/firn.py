"""Firn reservoir and its conversion to dense ice (CRYO-09 firn part, U40-U41).

The firn of a facet is one reservoir: mass ``F`` (kg) spread evenly over the ages
``0 .. S`` (``S`` the age span, years) - the age approximation of TerraSpan 5.0 (there the
span was twice the mass-weighted mean age). Firn older than the pore close-off age ``t_c``
(the density reaches 830 kg/m3, Herron-Langway below) becomes ice. One step of
``dt`` years with a steady accumulation ``a`` (kg/yr) ages the column by ``dt``::

    old firn   F / S per year of age, now at ages dt .. S + dt
    new layer  a per year of age, at ages 0 .. dt
    to ice     everything older than t_c

so a step of any length moves mass exactly (no mass is created or lost, U40) and a cold
start makes no ice before the firn reaches the close-off age (no age shortcut, U41). Under
a steady accumulation the span reaches ``t_c``, ``F = a t_c`` and the ice production equals
the accumulation. After the merge the mass is again assumed evenly spread over ``0 .. S'``
(approximation: real firn has layers; quality ``mean_age_span_approximation``).

Densification (CRYO-FIX-02 N07): the dry-firn model of Herron & Langway (1980), two stages
with rates ``c1 = k0 b`` below 550 kg/m3 and ``c2 = k1 sqrt(b)`` above,
``k0 = 11 exp(-10160 / R T)``, ``k1 = 575 exp(-21400 / R T)``, ``b`` the **accumulation** of
the firn surface in m w.e./yr (the snow that survives the year, not the snowfall), ``T`` the
mean annual temperature (K)::

    t_550 = ln((rho_i - rho_0) / (rho_i - 550)) / c1
    t_c   = t_550 + ln((rho_i - 550) / (rho_i - 830)) / c2

Without new accumulation the column keeps its age and mass: the rate is the larger of the
current accumulation and the column's own loading rate ``F / (S A)`` (its mean accumulation
over its age span), floored at ``B_FLOOR`` - no division by zero and no instant conversion
when ``b`` drops. Dry-firn only: refreezing of melt and wind drift are ``not_implemented``.
The former temperature-only close-off age (``close_off_age``) is kept for the legacy biome
cryosphere.
"""

from __future__ import annotations

import numpy as np

from ..biomes.cryosphere import RHO_CLOSE, RHO_ICE, RHO_SNOW, close_off_age  # noqa: F401


def step(firn, span, acc_per_yr, dt, t_c):
    """Returns ``(firn', span', to_ice)``; all arrays broadcast, kg and years."""
    F = np.asarray(firn, dtype=np.float64)
    S = np.asarray(span, dtype=np.float64)
    a = np.maximum(np.asarray(acc_per_yr, dtype=np.float64), 0.0)
    tc = np.maximum(np.asarray(t_c, dtype=np.float64), 1e-6)
    dt = float(dt)
    has_old = (F > 0) & (S > 0)
    over_old = np.where(has_old, np.clip((S + dt - tc) / np.where(S > 0, S, 1.0), 0.0, 1.0), 0.0)
    conv_old = F * over_old
    # firn without an age span (cannot happen after a step, guard for inputs) converts whole
    # when the step alone passes the close-off age
    conv_old = np.where((F > 0) & (S <= 0) & (dt >= tc), F, conv_old)
    new = a * dt
    conv_new = a * np.maximum(dt - tc, 0.0)
    to_ice = conv_old + conv_new
    F1 = F - conv_old + new - conv_new
    F1 = np.maximum(F1, 0.0)  # round-off only (each part is bounded by its source)
    old_left = (F - conv_old) > 0
    S1 = np.where(old_left, np.minimum(S + dt, tc), np.where(new > 0, np.minimum(dt, tc), 0.0))
    S1 = np.where(F1 > 0, S1, 0.0)
    return F1, S1, to_ice


def density(span, t_mean_c, tau0=15.0):
    """Mean firn density (kg/m3) of a column spread evenly over ages ``0 .. span``."""
    tau = np.clip(tau0 * np.exp(-0.05 * np.asarray(t_mean_c, dtype=np.float64)), 3.0, 200.0)
    S = np.maximum(np.asarray(span, dtype=np.float64), 0.0)
    # mean of rho(age) over the span: rho_i - (rho_i - rho_s) tau (1 - exp(-S/tau)) / S
    with np.errstate(divide="ignore", invalid="ignore"):
        mean_exp = np.where(S > 1e-9, tau * (1.0 - np.exp(-S / tau)) / np.maximum(S, 1e-9), 1.0)
    return RHO_ICE - (RHO_ICE - RHO_SNOW) * mean_exp


R_GAS = 8.314
RHO_550 = 550.0
#: accumulation floor of the densification rate (m w.e./yr): 1 mm/yr
B_FLOOR = 1e-3
_L1 = float(np.log((RHO_ICE - RHO_SNOW) / (RHO_ICE - RHO_550)))
_L2 = float(np.log((RHO_ICE - RHO_550) / (RHO_ICE - RHO_CLOSE)))


def hl_rates(t_mean_c, b_mwe):
    """Herron-Langway stage rates ``(c1, c2)`` (1/yr) for temperature (C) and accumulation
    (m w.e./yr, floored at ``B_FLOOR``)."""
    tk = np.asarray(t_mean_c, dtype=np.float64) + 273.15
    b = np.maximum(np.asarray(b_mwe, dtype=np.float64), B_FLOOR)
    k0 = 11.0 * np.exp(-10160.0 / (R_GAS * tk))
    k1 = 575.0 * np.exp(-21400.0 / (R_GAS * tk))
    return k0 * b, k1 * np.sqrt(b)


def close_off_age_hl(t_mean_c, b_mwe):
    """Age (yr) at which dry firn reaches the pore close-off density (830 kg/m3)."""
    c1, c2 = hl_rates(t_mean_c, b_mwe)
    return _L1 / c1 + _L2 / c2


def density_hl(span, t_mean_c, b_mwe):
    """Mean density (kg/m3) of a firn column spread evenly over the ages ``0 .. span``."""
    c1, c2 = hl_rates(t_mean_c, b_mwe)
    S = np.maximum(np.asarray(span, dtype=np.float64), 0.0)
    t550 = _L1 / c1
    s1 = np.minimum(S, t550)
    s2 = np.maximum(S - t550, 0.0)
    # integrals of rho(age) over each stage
    i1 = RHO_ICE * s1 - (RHO_ICE - RHO_SNOW) * (1.0 - np.exp(-c1 * s1)) / c1
    i2 = RHO_ICE * s2 - (RHO_ICE - RHO_550) * (1.0 - np.exp(-c2 * s2)) / c2
    with np.errstate(divide="ignore", invalid="ignore"):
        mean = np.where(S > 1e-9, (i1 + i2) / np.maximum(S, 1e-9), RHO_SNOW)
    return np.clip(mean, RHO_SNOW, RHO_ICE)


def accumulation_mwe(acc_kg_yr, firn_kg, span_yr, area_m2):
    """Densification accumulation (m w.e./yr) of a facet: the current accumulation or the
    column's own mean loading rate ``F / S`` when it is larger (relic firn), per m2."""
    A = np.maximum(np.asarray(area_m2, dtype=np.float64), 1e-30)
    cur = np.maximum(np.asarray(acc_kg_yr, dtype=np.float64), 0.0) / A
    F = np.asarray(firn_kg, dtype=np.float64)
    S = np.asarray(span_yr, dtype=np.float64)
    own = np.where((F > 0) & (S > 0), F / np.maximum(S, 1e-9), 0.0) / A
    return np.maximum(cur, own) / 1000.0
