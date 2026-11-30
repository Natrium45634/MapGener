"""Hypothetical engineering options: canal / lock screening and virtual edges (TZ 6.0
§11.3, 6.0.1 §22 P1; N21, N22, T74-T76, R41).

Nothing is built. A candidate connects two water nodes across land; the screen uses the
actual elevations along the land path relative to both water levels, counts lifts on the
ascending and descending sides separately (N21), and needs a water budget for the summit
(lock chamber volume per transit vs the flow available near the summit). At hex
resolution the status is never ``design``: ``screened_corridor`` / ``unresolved_detail`` /
``scenario_feasible`` / ``scenario_infeasible``. A toggled option adds **virtual edges to a
separate graph revision**; the natural graph, terrain, water and biology are untouched.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import csr_matrix

from . import numerics as N

LOCK_LIFT_M = 10.0  # [К]
CHAMBER_M3 = 3e4  # lock chamber volume per transit [К]
TRANSITS_PER_DAY = 10
MAX_CUT_M = 30.0  # sea-level cut deeper than this is unresolved at hex scale [К]


def screen_canal(
    ctx, path_hexes, water_level_a: float, water_level_b: float, summit_q_m3s: float | None
) -> dict:
    z = np.asarray(ctx.f["elevation_m"], dtype=np.float64)[np.asarray(path_hexes, dtype=np.int64)]
    summit = float(z.max())
    lifts = N.lock_lifts(summit, water_level_a, water_level_b, LOCK_LIFT_M)
    need = lifts["total"] * CHAMBER_M3 * TRANSITS_PER_DAY / 86400.0  # m³/s at the summit
    reasons = []
    if summit - max(water_level_a, water_level_b) <= MAX_CUT_M:
        kind = "sea_level_cut_candidate"
    else:
        kind = "summit_lock_canal"
    if summit_q_m3s is None:
        status = "unresolved_detail"
        reasons.append("summit water supply unknown")
    elif kind == "summit_lock_canal" and summit_q_m3s < need:
        status = "scenario_infeasible"
        reasons.append(f"summit supply {summit_q_m3s:.2f} m³/s < lock demand {need:.2f} m³/s")
    else:
        status = "screened_corridor" if ctx.spacing_km > 5 else "scenario_feasible"
        reasons.append("hex resolution: geology, seepage and cross-section unresolved")
    return {
        "kind": kind,
        "summit_m": summit,
        "lifts": lifts,
        "water_need_m3s": need,
        "status": status,
        "reasons": reasons,
        "not_built": True,
        "length_km": len(path_hexes) * ctx.spacing_km,
    }


def with_virtual_edges(g, edges) -> tuple:
    """A *separate* graph revision with added virtual edges ``(a, b, cost)``; returns the
    new CSR and the revision record. ``g`` itself is not modified."""
    coo = g.tocoo()
    a = np.array([e[0] for e in edges], dtype=np.int64)
    b = np.array([e[1] for e in edges], dtype=np.int64)
    c = np.array([e[2] for e in edges], dtype=np.float64)
    rows = np.concatenate([coo.row, a])
    cols = np.concatenate([coo.col, b])
    data = np.concatenate([coo.data, c])
    key = rows * g.shape[0] + cols
    order = np.lexsort((data, key))
    key, rows, cols, data = key[order], rows[order], cols[order], data[order]
    first = np.ones(key.size, dtype=bool)
    first[1:] = key[1:] != key[:-1]
    g2 = csr_matrix((data[first], (rows[first], cols[first])), shape=g.shape)
    return g2, {"virtual_edges": len(edges), "not_built": True, "revision": "virtual"}
