"""Cryo 4.0 D0+ A: balance-flux seed of the ice thickness (research prototype).

Not imported by the pipeline. Definition: ``docs/cryo4/DECISION_LOG.md`` entries 003 and 012;
checks: ``docs/cryo4/BENCHMARK_PLAN.md`` sections 4.1 and 9.5.

The seed is an initial condition, not a history: it moves no mass in time and creates no
firn, snow or meltwater (those fields are NaN with status UNKNOWN, section 9.6).

Outline (one outer iteration, repeated ``iterations`` times on a relaxed surface):

1. routing surface ``s = zb + H`` (first ``zb + h_D0``): the ice surface, not the bed;
2. priority-flood fill of ``s`` from the outlets (window edge, sea/lake cells);
3. multiple-flow routing down the filled surface with shares ``w S^n`` (O2 flux shape);
4. balance flux in descending surface order ``Q_out = max(0, Q_in + b A)``; a cell where the
   inflow is ablated is a terminus with covered share ``phi = Q_in / (-b A)``;
5. body thickness from the O2 flux law with a slope floor ``S_min``.

Cell-mean thickness ``h = phi H``. Systems without a terminus or sink outflow, or where
more than ``flat_share_max`` of the flux cells are flatter than ``S_min``, fall back to D0.
"""

from __future__ import annotations

import hashlib
import heapq
import time
from dataclasses import dataclass, field

import numpy as np

from hexworld.cryo.transport import SLOPE_EPS, glen_gamma

RHO_ICE = 917.0
FILL_MIN_M = 1.0  # a routing-surface depression deeper than this is filled with ice
UNKNOWN_FIELDS = ("firn_m", "firn_age_yr", "snow_m", "meltwater_m")


@dataclass
class SeedParams:
    s_min: float = 1.0e-3  # slope floor of the thickness law (frozen, log 016)
    iterations: int = 4  # outer surface iterations K (frozen after the dev set, log 016)
    relax: float = 0.5  # surface relaxation (dev set only)
    fill_eps_m: float = 1.0e-3  # priority-flood epsilon
    flat_share_max: float = 0.5  # fallback when more flux cells are flatter than s_min
    a_yr: float = 1.0e-16  # Glen A (Pa^-3 yr^-1), as O2
    n: int = 3
    rho_ice: float = RHO_ICE


@dataclass
class SeedResult:
    h: np.ndarray  # cell-mean dense ice thickness (m)
    H: np.ndarray  # body thickness (m), diagnostic
    phi: np.ndarray  # covered share reached by the flux (0..1), diagnostic
    surface: np.ndarray  # routing surface of the last iteration (m)
    system_id: np.ndarray  # -1: no ice
    systems: list = field(default_factory=list)  # per system: id, method, cells, budget
    q_in: np.ndarray | None = None
    q_out: np.ndarray | None = None
    budget: dict = field(default_factory=dict)
    seed_kg: float = 0.0
    wall_s: float = 0.0
    pseudo_iterations: int = 0
    physical_time_yr: float = 0.0
    initialization_mode: str = "D0PLUS_A"
    unknown: dict = field(default_factory=dict)  # name -> NaN array, status UNKNOWN

    def sha(self) -> str:
        return hashlib.sha256(np.ascontiguousarray(self.h).tobytes()).hexdigest()[:16]


# -- graph ---------------------------------------------------------------------------------
def adjacency(geom):
    """CSR of both edge directions: (indptr, nbr, face_m, length_m, degree)."""
    n = int(geom.n)
    a = np.concatenate([geom.i, geom.j]).astype(np.int64)
    b = np.concatenate([geom.j, geom.i]).astype(np.int64)
    w = np.concatenate([geom.face_m, geom.face_m]).astype(float)
    ln = np.concatenate([geom.length_m, geom.length_m]).astype(float)
    order = np.lexsort((b, a))
    a, b, w, ln = a[order], b[order], w[order], ln[order]
    deg = np.bincount(a, minlength=n)
    indptr = np.concatenate([[0], np.cumsum(deg)])
    return indptr, b, w, ln, deg


def priority_fill(surface, indptr, nbr, outlet, eps):
    """Filled surface: every cell drains to an outlet along a strictly descending path."""
    n = surface.size
    filled = np.array(surface, dtype=float)
    done = np.zeros(n, bool)
    heap = [(float(filled[c]), int(c)) for c in np.nonzero(outlet)[0]]
    heapq.heapify(heap)
    for c in np.nonzero(outlet)[0]:
        done[c] = True
    if not heap:  # closed graph without outlets: the lowest cell drains everything
        c = int(np.argmin(filled))
        heap = [(float(filled[c]), c)]
        done[c] = True
    while heap:
        z, c = heapq.heappop(heap)
        for k in range(indptr[c], indptr[c + 1]):
            m = nbr[k]
            if done[m]:
                continue
            done[m] = True
            if filled[m] < z + eps:
                filled[m] = z + eps
            heapq.heappush(heap, (float(filled[m]), int(m)))
    return filled


def components(mask, indptr, nbr):
    """Connected components of ``mask`` (-1 outside), ids by first cell index."""
    n = mask.size
    cid = -np.ones(n, dtype=np.int64)
    k = 0
    for c0 in np.nonzero(mask)[0]:
        if cid[c0] >= 0:
            continue
        stack = [int(c0)]
        cid[c0] = k
        while stack:
            c = stack.pop()
            for e in range(indptr[c], indptr[c + 1]):
                m = nbr[e]
                if mask[m] and cid[m] < 0:
                    cid[m] = k
                    stack.append(int(m))
        k += 1
    return cid


# -- one pass of the balance flux ----------------------------------------------------------
def _route(filled, b, area, indptr, nbr, face, length, outlet, sink, land, n_glen):
    n = filled.size
    order = np.lexsort((np.arange(n), -filled))  # descending surface, ties by index
    q_in = np.zeros(n)
    q_out = np.zeros(n)
    phi = np.zeros(n)
    terminus = np.zeros(n, bool)
    sink_out = np.zeros(n)  # flux received by each sea/lake cell (calving)
    edge_out = np.zeros(n)  # flux leaving at each window-edge cell
    for c in order:
        if sink[c] or not land[c]:
            if q_in[c] > 0:
                sink_out[c] = q_in[c]
            continue
        bA = b[c] * area[c]
        net = q_in[c] + bA
        if net > 0:
            phi[c] = 1.0
            q_out[c] = net
            if outlet[c]:
                edge_out[c] = net
                continue
            lo = indptr[c]
            hi = indptr[c + 1]
            ks = [k for k in range(lo, hi) if filled[nbr[k]] < filled[c]]
            if not ks:  # cannot happen after the fill except at an outlet
                edge_out[c] = net
                continue
            wts = np.array(
                [face[k] * ((filled[c] - filled[nbr[k]]) / length[k]) ** n_glen for k in ks]
            )
            tot = wts.sum()
            if tot <= 0:
                wts = np.array([face[k] for k in ks])
                tot = wts.sum()
            for k, wk in zip(ks, wts, strict=True):
                q_in[nbr[k]] += net * wk / tot
        elif q_in[c] > 0:
            terminus[c] = True
            phi[c] = min(1.0, q_in[c] / max(-bA, 1e-300))
    return q_in, q_out, phi, terminus, sink_out, edge_out


def _thickness(filled, s_route, zb, q_in, b, area, phi, terminus, indptr, nbr, face, length, p):
    n = filled.size
    gam = glen_gamma(p.a_yr, p.n)
    H = np.zeros(n)
    steep = np.zeros(n, bool)
    for c in np.nonzero(phi > 0)[0]:
        qc = 0.5 * q_in[c] if terminus[c] else q_in[c] + 0.5 * b[c] * area[c]
        if qc <= 0:
            continue
        cond = 0.0
        smax = 0.0
        for k in range(indptr[c], indptr[c + 1]):
            m = nbr[k]
            if filled[m] < filled[c]:
                s = (filled[c] - filled[m]) / length[k]
                smax = max(smax, s)
                se = max(s, p.s_min)
                cond += face[k] * se * (se * se + SLOPE_EPS**2) ** ((p.n - 1) / 2.0)
        if cond == 0.0:  # no lower neighbour (outlet): the floor on the widest face
            k = indptr[c] + int(np.argmax(face[indptr[c] : indptr[c + 1]]))
            se = p.s_min
            cond = face[k] * se * (se * se + SLOPE_EPS**2) ** ((p.n - 1) / 2.0)
        steep[c] = smax >= p.s_min
        H[c] = (qc / (gam * max(phi[c], 1e-12) * cond)) ** (1.0 / (p.n + 2))
    # the ice surface fills the depressions of the routing surface it flows through (only
    # where the fill is deeper than FILL_MIN_M: the eps-fill of flats is not a depression,
    # and ``filled - zb`` elsewhere would only ratchet H up between iterations)
    pit = (filled - s_route) > FILL_MIN_M
    H = np.where(phi > 0, np.where(pit, np.maximum(H, filled - zb), H), 0.0)
    return H, steep


# -- public --------------------------------------------------------------------------------
def balance_flux_seed(
    geom,
    bed,
    balance_at,
    land=None,
    sink=None,
    edge=None,
    h_d0=None,
    params: SeedParams | None = None,
) -> SeedResult:
    """D0+ A seed on ``geom`` for the bed ``bed`` (m) and the balance ``balance_at(s)``
    (m ice/yr on a fully ice-covered surface ``s``). ``sink``: sea/lake cells (calving);
    ``edge``: window-edge cells where flux leaves (default: cells with fewer neighbours
    than the most connected cell); ``h_d0``: the D0 seed (first routing surface, fallback)."""
    p = params or SeedParams()
    tic = time.perf_counter()
    n = int(geom.n)
    zb = np.asarray(bed, dtype=float)
    land = np.ones(n, bool) if land is None else np.asarray(land, bool)
    sink = np.zeros(n, bool) if sink is None else np.asarray(sink, bool)
    indptr, nbr, face, length, deg = adjacency(geom)
    if edge is None:
        edge = deg < deg.max()
    edge = np.asarray(edge, bool)
    outlet = edge | sink | ~land
    area = np.asarray(geom.area_m2, dtype=float)
    h0 = np.zeros(n) if h_d0 is None else np.maximum(np.asarray(h_d0, float), 0.0)
    H_route = np.where(land & ~sink, h0, 0.0)

    for _it in range(max(1, int(p.iterations))):
        s = zb + H_route
        filled = priority_fill(s, indptr, nbr, outlet, p.fill_eps_m)
        b = np.asarray(balance_at(s), dtype=float)
        q_in, q_out, phi, term, sink_out, edge_out = _route(
            filled, b, area, indptr, nbr, face, length, outlet, sink, land, p.n
        )
        H_new, steep = _thickness(
            filled, s, zb, q_in, b, area, phi, term, indptr, nbr, face, length, p
        )
        H_route = p.relax * H_route + (1.0 - p.relax) * H_new

    H = H_new
    h = np.where(land & ~sink, phi * H, 0.0)
    ice = h > 0
    cid = components(ice, indptr, nbr)
    systems = []
    out_h = h.copy()
    method = {}
    for k in range(int(cid.max()) + 1 if ice.any() else 0):
        cells = cid == k
        # flux leaving the system: sea/lake cells and window edge touched by it
        nb_sink = np.zeros(n, bool)
        for c in np.nonzero(cells)[0]:
            nb_sink[nbr[indptr[c] : indptr[c + 1]]] = True
        s_out = float(sink_out[nb_sink & (sink | ~land)].sum())
        e_out = float(edge_out[cells].sum())
        n_term = int((term & cells).sum())
        flux_cells = cells & (q_out + q_in > 0)
        flat_share = float((~steep[flux_cells]).mean()) if flux_cells.any() else 1.0
        acc = float((np.maximum(b, 0.0) * area * phi)[cells].sum())
        net = float((b * area * phi)[cells].sum())
        degenerate = (n_term == 0 and s_out <= 0.0) or flat_share > p.flat_share_max
        m = "A"
        if degenerate:
            m = "fallback-D0" if h_d0 is not None else "fallback-none"
            out_h[cells] = h0[cells] if h_d0 is not None else 0.0
        method[k] = m
        systems.append(
            dict(
                id=k,
                method=m,
                cells=int(cells.sum()),
                termini=int(n_term),
                flat_share=flat_share,
                accumulation_m3=acc,
                net_balance_m3=net,
                sink_out_m3=s_out,
                edge_out_m3=e_out,
                residual_m3=net - s_out - e_out,
            )
        )
    # D0 ice outside any A system (D0 balance at the bed but A sees none) is not added:
    # A decides where ice is; such cells are reported.
    d0_only = int(((h0 > 0) & ~ice).sum()) if h_d0 is not None else 0
    net_all = float((b * area * phi).sum())
    budget = dict(
        net_balance_m3=net_all,
        sink_out_m3=float(sink_out.sum()),
        edge_out_m3=float(edge_out.sum()),
        residual_m3=net_all - float(sink_out.sum()) - float(edge_out.sum()),
        accumulation_m3=float((np.maximum(b, 0.0) * area * phi).sum()),
        d0_only_cells=d0_only,
    )
    out_h = np.where(land & ~sink, np.maximum(out_h, 0.0), 0.0)
    seed_kg = float((p.rho_ice * out_h * area).sum())
    sys_id = np.where(out_h > 0, cid, -1)
    return SeedResult(
        h=out_h,
        H=H,
        phi=phi,
        surface=zb + H,
        system_id=sys_id,
        systems=systems,
        q_in=q_in,
        q_out=q_out,
        budget=budget,
        seed_kg=seed_kg,
        wall_s=time.perf_counter() - tic,
        pseudo_iterations=int(p.iterations),
        unknown={k: np.full(n, np.nan) for k in UNKNOWN_FIELDS},
    )
