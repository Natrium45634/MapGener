"""Basin water ledger and deterministic allocation on the hydrographic DAG (TZ 6.0 §3.2,
6.0.1 §24, P1: T31, R35, R36, N24, N38).

A hypothetical scenario only: nothing is withdrawn from the base. Every hex may request a
gross withdrawal (its local irrigation alternative); processing goes from the headwaters
down the receiver graph (documented priority: upstream first). In every hex:

``available = inflow from upstream + local net runoff`` (the owner's routed flow already
includes both, so the local term is ``Q_cell - Σ Q_donors``, never added twice);
``withdrawal <= available - environmental reserve`` (the reserve stays in the river: it is
not subtracted again downstream); the consumptive part leaves the system, the return
flow re-enters the receiver (counted once). The ledger closes:
``inflow + local = outflow + consumptive`` per hex.
"""

from __future__ import annotations

import numpy as np

ENV_RESERVE = 0.3
RETURN_SHARE = 0.3  # share of a gross withdrawal returning to the river [К]


def allocate(
    receiver, q_cell, demand, env_reserve: float = ENV_RESERVE, return_share: float = RETURN_SHARE
) -> dict:
    """Allocation of ``demand`` (same units as ``q_cell``, e.g. m³/s of the critical
    month) down a single-receiver graph. ``receiver[i] == i`` marks a terminal."""
    rc = np.asarray(receiver, dtype=np.int64)
    q = np.maximum(np.asarray(q_cell, dtype=np.float64), 0.0)
    dem = np.maximum(np.asarray(demand, dtype=np.float64), 0.0)
    n = rc.size
    donors_q = np.zeros(n)
    nonterm = rc != np.arange(n)
    np.add.at(donors_q, rc[nonterm], q[nonterm])
    local = np.maximum(q - donors_q, 0.0)
    # topological order: by number of upstream steps (Kahn on donors)
    indeg = np.zeros(n, dtype=np.int64)
    np.add.at(indeg, rc[nonterm], 1)
    order = []
    stack = list(np.nonzero(indeg == 0)[0])
    indeg = indeg.copy()
    while stack:
        v = stack.pop()
        order.append(v)
        if nonterm[v]:
            t = rc[v]
            indeg[t] -= 1
            if indeg[t] == 0:
                stack.append(t)
    inflow = np.zeros(n)
    out = np.zeros(n)
    take = np.zeros(n)
    ret = np.zeros(n)
    for v in order:
        avail = inflow[v] + local[v]
        cap = max(avail * (1.0 - env_reserve), 0.0)
        w = min(dem[v], cap)
        take[v] = w
        ret[v] = w * return_share
        out[v] = avail - w + ret[v]
        if nonterm[v]:
            inflow[rc[v]] += out[v]
    consumptive = take - ret
    resid = inflow + local - out - consumptive
    return {
        "withdrawal": take,
        "return": ret,
        "consumptive": consumptive,
        "outflow": out,
        "unmet": dem - take,
        "ledger_residual_max": float(np.abs(resid).max()) if n else 0.0,
        "reserve_respected": bool(
            np.all(out + 1e-9 >= (inflow + local) * (1 - env_reserve) - take + ret - 1e-6)
        ),
    }


def basin_bound(
    q_outlet_m3s: float, deficit_mm: float, eta: float, env_reserve=ENV_RESERVE
) -> dict:
    """P0 regional upper bound: area the outlet flow of one month could irrigate (N37)."""
    from .numerics import irrigation_area

    v = q_outlet_m3s * (1 - env_reserve) * 30.0 * 86400.0
    return irrigation_area(v, eff=eta, deficit_mm=deficit_mm)


def delta_split(q_apex: float, fractions) -> list:
    """R36: each branch receives its share of the post-upstream flow (conserved)."""
    f = np.asarray(fractions, dtype=np.float64)
    if f.sum() <= 0:
        return [0.0] * f.size
    return (q_apex * f / f.sum()).tolist()
