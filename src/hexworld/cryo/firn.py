"""Firn reservoir and its conversion to dense ice (CRYO-09 firn part, U40-U41).

The firn of a facet is one reservoir: mass ``F`` (kg) spread evenly over the ages
``0 .. S`` (``S`` the age span, years) - the age approximation of TerraSpan 5.0 (there the
span was twice the mass-weighted mean age). Firn older than the pore close-off age ``t_c``
(the density reaches 830 kg/m3; :func:`close_off_age`, unchanged) becomes ice. One step of
``dt`` years with a steady accumulation ``a`` (kg/yr) ages the column by ``dt``::

    old firn   F / S per year of age, now at ages dt .. S + dt
    new layer  a per year of age, at ages 0 .. dt
    to ice     everything older than t_c

so a step of any length moves mass exactly (no mass is created or lost, U40) and a cold
start makes no ice before the firn reaches the close-off age (no age shortcut, U41). Under
a steady accumulation the span reaches ``t_c``, ``F = a t_c`` and the ice production equals
the accumulation. After the merge the mass is again assumed evenly spread over ``0 .. S'``
(approximation: real firn has layers; quality ``mean_age_span_approximation``).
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
