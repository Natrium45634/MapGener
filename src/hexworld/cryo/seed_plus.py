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

from hexworld.cryo import transport as T
from hexworld.cryo.transport import F_FLOOR, SLOPE_EPS, glen_gamma

RHO_ICE = 917.0
FILL_MIN_M = 1.0  # a routing-surface depression deeper than this is filled with ice
UNKNOWN_FIELDS = ("firn_m", "firn_age_yr", "snow_m", "meltwater_m")


@dataclass
class SeedParams:
    s_min: float = 1.0e-3  # slope floor of the thickness law (frozen, log 016)
    iterations: int = 4  # outer surface iterations K (frozen after the dev set, log 016)
    relax: float = 0.5  # surface relaxation (A; A′ uses 0.75, log 019)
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
    extra: dict = field(default_factory=dict)  # per-cell diagnostics (H3: region leak)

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


# == A′: the same balance flux, thickness/cover/balance of the working operator ===========
# docs/cryo4/BENCHMARK_PLAN.md section 10.1. The operator is given by the three functions of
# the run (cell-local: the value in a cell depends only on its own h): body fraction f(h),
# bed under the body zb(h) and source src(h) (m ice/yr applied to the cell mean).

H_GRID = np.concatenate([[0.0], np.geomspace(1e-2, 2e4, 127)])  # m, cell-mean thickness
TONGUE_BISECT = 40
CONV_VOLUME = 0.005
CONV_DH_P95 = 0.01
K_MAX = 16
REROUTE_MAX = 5


@dataclass
class OperatorView:
    f_of: object
    zb_of: object
    source_of: object
    land: np.ndarray | None = None
    ocean: np.ndarray | None = None
    lake: np.ndarray | None = None
    water_surface: np.ndarray | None = None


def _tables(op, n):
    """(K, n) operator values on H_GRID: clipped body fraction, surface, source."""
    fe = np.empty((H_GRID.size, n))
    srf = np.empty((H_GRID.size, n))
    src = np.empty((H_GRID.size, n))
    for k, hk in enumerate(H_GRID):
        h = np.full(n, hk)
        f = np.clip(np.asarray(op.f_of(h), float), F_FLOOR, 1.0)
        fe[k] = f
        srf[k] = np.asarray(op.zb_of(h), float) + hk / f
        src[k] = np.asarray(op.source_of(h), float)
    return fe, srf, src


def _interp_cross(vals, target):
    """Per column: h on H_GRID (log-linear) where ``vals`` (K, m), increasing in k, first
    reaches ``target`` (m,); NaN where it never does."""
    K, m = vals.shape
    ge = vals >= target[None, :]
    has = ge.any(axis=0)
    k1 = np.argmax(ge, axis=0)
    out = np.full(m, np.nan)
    ok = has & (k1 > 0)
    cols = np.nonzero(ok)[0]
    k = k1[cols]
    v0, v1 = vals[k - 1, cols], vals[k, cols]
    w = np.clip((target[cols] - v0) / np.where(v1 > v0, v1 - v0, 1.0), 0.0, 1.0)
    h0 = np.maximum(H_GRID[k - 1], 1e-3)
    out[cols] = np.exp(np.log(h0) + w * (np.log(H_GRID[k]) - np.log(h0)))
    out[has & (k1 == 0)] = 0.0
    return out


def _conductance(filled, indptr, nbr, face, length, p, n):
    """Per cell: sum over lower neighbours of w g(max(S, S_min)); steepest slope."""
    src_c = np.repeat(np.arange(n), np.diff(indptr))
    d = filled[src_c] - filled[nbr]
    down = d > 0
    S = np.where(down, d / length, 0.0)
    se = np.maximum(S, p.s_min)
    g = face * se * (se * se + SLOPE_EPS**2) ** ((p.n - 1) / 2.0)
    cond = np.zeros(n)
    np.add.at(cond, src_c[down], g[down])
    smax = np.zeros(n)
    np.maximum.at(smax, src_c[down], S[down])
    # outlets without a lower neighbour: the floor on the widest face
    wide = np.zeros(n)
    np.maximum.at(wide, src_c, face)
    gfl = wide * p.s_min * (p.s_min**2 + SLOPE_EPS**2) ** ((p.n - 1) / 2.0)
    return np.where(cond > 0, cond, gfl), smax


def _tongue_exact(op, cells, q_in, area, h_lo, h_hi, n):
    """Bisection of src(h) A + Q_in = 0 on the operator itself (cells evaluated together;
    the functions are cell-local). Assumes a sign change on [h_lo, h_hi]."""
    lo, hi = h_lo.copy(), h_hi.copy()
    for _ in range(TONGUE_BISECT):
        mid = 0.5 * (lo + hi)
        h = np.zeros(n)
        h[cells] = mid
        g = np.asarray(op.source_of(h), float)[cells] * area[cells] + q_in[cells]
        pos = g > 0
        lo = np.where(pos, mid, lo)
        hi = np.where(pos, hi, mid)
    h = np.zeros(n)
    h[cells] = 0.5 * (lo + hi)
    g = np.asarray(op.source_of(h), float)[cells] * area[cells] + q_in[cells]
    return 0.5 * (lo + hi), g


def operator_check(geom, h, op: OperatorView):
    """Seed through the working operator (section 10.2): tendency dh/dt = src - div Q / A."""
    n = int(geom.n)
    h = np.maximum(np.asarray(h, float), 0.0)
    land = np.ones(n, bool) if op.land is None else op.land
    no = np.zeros(n, bool)
    ocean = no if op.ocean is None else op.ocean
    lake = no if op.lake is None else op.lake
    ws = np.zeros(n) if op.water_surface is None else op.water_surface
    A = np.asarray(geom.area_m2, float)
    src = np.asarray(op.source_of(h), float)
    if (h > 0).any():
        div = T.residual(geom, h, h, op.f_of, op.zb_of, land, ocean, lake, ws, 1.0)
    else:
        div = np.zeros(n)
    tend = np.where(land, src - div / A, 0.0)
    ice = h > 0
    acc = float((np.maximum(src, 0.0) * A)[ice].sum())
    out = dict(
        cells=int(ice.sum()),
        accumulation_m3=acc,
        ablation_m3=float((np.maximum(-src, 0.0) * A)[ice].sum()),
        net_tendency_m3=float((tend * A)[ice].sum()),
        excess_m3=float((np.maximum(-tend, 0.0) * A)[ice].sum()),
        deficit_m3=float((np.maximum(tend, 0.0) * A)[ice].sum()),
    )
    if ice.any():
        mean_b = float(np.mean(np.abs(src[ice])))
        out["J"] = float(np.sqrt(np.mean(tend[ice] ** 2)) / max(mean_b, 1e-12))
        out["net_over_acc"] = out["net_tendency_m3"] / max(acc, 1e-30)
    else:
        out["J"] = 0.0
        out["net_over_acc"] = 0.0
    # cells without ice where the operator would grow ice at once (missing accumulation)
    out["bare_positive_m3"] = float((np.maximum(src, 0.0) * A)[~ice & land].sum())
    out.update(readiness_metrics(geom, h, tend, src, op))
    return out, tend


def readiness_metrics(geom, h, tend, src, op: OperatorView):
    """Readiness metrics beside J (user decision on H3, item 4); J itself is unchanged.

    Tail of the per-cell tendency (p95, p99, maximum and its cell, all over mean |b| on ice),
    integrated absolute imbalance sum |dh/dt| A over the accumulation, and the margin: ice
    cells with a bare land neighbour or a partial body fraction f(h) < 1."""
    A = np.asarray(geom.area_m2, float)
    ice = h > 0
    if not ice.any():
        return dict(p95_rel=0.0, p99_rel=0.0, max_rel=0.0, max_cell=-1,
                    integrated_abs_over_acc=0.0, margin=dict(cells=0))  # fmt: skip
    mean_b = max(float(np.mean(np.abs(src[ice]))), 1e-12)
    acc = max(float((np.maximum(src, 0.0) * A)[ice].sum()), 1e-30)
    r = np.abs(tend) / mean_b
    ri = r[ice]
    k = int(np.flatnonzero(ice)[int(np.argmax(ri))])
    n = int(geom.n)
    _ip, nbr, _f, _l, deg = adjacency(geom)
    land = np.ones(n, bool) if op.land is None else op.land
    bare = ~ice & land
    rows = np.repeat(np.arange(n), deg)
    bare_nb = np.bincount(rows, weights=bare[nbr].astype(float), minlength=n) > 0
    f = np.asarray(op.f_of(h), float)
    margin = ice & (bare_nb | (f < 1.0 - 1e-12))
    m = dict(cells=int(margin.sum()))
    t2 = float((tend[ice] ** 2).sum())
    if margin.any():
        m.update(
            rms_rel=float(np.sqrt(np.mean(r[margin] ** 2))),
            max_rel=float(r[margin].max()),
            net_tendency_over_acc=float((tend * A)[margin].sum()) / acc,
            abs_tendency_over_acc=float((np.abs(tend) * A)[margin].sum()) / acc,
            share_of_squared_tendency=float((tend[margin] ** 2).sum() / max(t2, 1e-300)),
        )  # fmt: skip
    return dict(
        p95_rel=float(np.percentile(ri, 95)),
        p99_rel=float(np.percentile(ri, 99)),
        max_rel=float(ri.max()),
        max_cell=k,
        integrated_abs_over_acc=float((np.abs(tend) * A)[ice].sum()) / acc,
        margin=m,
    )


def _route_solve(filled, cond, area, indptr, nbr, face, length, outlet, sink, land,
                 flux_t, src_t, q_cut, n_glen):  # fmt: skip
    """Balance flux with the operator cell equation, in descending surface order: each cell
    takes the thinnest h with ``flux(h) cond = Q_in + src(h) A`` (O2 law of the donor cell,
    operator source); a cell whose source at the thinnest ice already ablates the inflow
    stays empty (margin melt); outflow below ``q_cut`` is cut (recorded)."""
    n = filled.size
    order = np.lexsort((np.arange(n), -filled))
    lh = np.log(np.maximum(H_GRID, 1e-3))
    q_in = np.zeros(n)
    q_out = np.zeros(n)
    h = np.zeros(n)
    kk = -np.ones(n, dtype=np.int64)
    sink_out = np.zeros(n)
    edge_out = np.zeros(n)
    melt = np.zeros(n)
    cut = np.zeros(n)
    for c in order:
        qi = q_in[c]
        if sink[c] or not land[c]:
            if qi > 0:
                sink_out[c] = qi
            continue
        rhs = qi + src_t[:, c] * area[c]
        if rhs[0] <= 0.0 and rhs[1] <= 0.0:
            if qi > 0:
                melt[c] = qi
            continue
        G = flux_t[:, c] * cond[c] - rhs
        k = int(np.argmax(G >= 0))
        if G[k] < 0:
            k = G.size - 1
        if k == 0:
            if qi > 0:
                melt[c] = qi
            continue
        w = -G[k - 1] / (G[k] - G[k - 1])
        if k == 1:
            hc = w * H_GRID[1]
        else:
            hc = float(np.exp(lh[k - 1] + w * (lh[k] - lh[k - 1])))
        qo = float(rhs[k - 1] + w * (rhs[k] - rhs[k - 1]))
        if qo <= 0.0:  # ablation catches up inside the interval: thin tongue, no outflow
            qo = 0.0
        h[c] = hc
        kk[c] = k
        q_out[c] = qo
        if qo <= 0.0:
            continue
        if qo < q_cut:
            cut[c] = qo
            continue
        if outlet[c]:
            edge_out[c] = qo
            continue
        lo, hi = indptr[c], indptr[c + 1]
        ks = [e for e in range(lo, hi) if filled[nbr[e]] < filled[c]]
        if not ks:
            edge_out[c] = qo
            continue
        wts = np.array([face[e] * ((filled[c] - filled[nbr[e]]) / length[e]) ** n_glen for e in ks])
        tot = wts.sum()
        if tot <= 0:
            wts = np.array([face[e] for e in ks])
            tot = wts.sum()
        for e, we in zip(ks, wts, strict=True):
            q_in[nbr[e]] += qo * we / tot
    return h, kk, q_in, q_out, sink_out, edge_out, melt, cut


def _refine(op, cells, q_in, cond, area, gam, p, n, lo, hi):
    """Bisection of the cell equation on the operator itself (cells together, cell-local)."""
    for _ in range(TONGUE_BISECT):
        mid = 0.5 * (lo + hi)
        x = np.zeros(n)
        x[cells] = mid
        fe = np.clip(np.asarray(op.f_of(x), float), F_FLOOR, 1.0)[cells]
        src = np.asarray(op.source_of(x), float)[cells]
        G = gam * fe * (mid / fe) ** (p.n + 2) * cond[cells] - q_in[cells] - src * area[cells]
        neg = G < 0
        lo = np.where(neg, mid, lo)
        hi = np.where(neg, hi, mid)
    return 0.5 * (lo + hi)


def balance_flux_seed_v2(
    geom,
    bed,
    balance_at,
    op: OperatorView,
    sink=None,
    edge=None,
    h_d0=None,
    params: SeedParams | None = None,
    region=None,
    labels=None,
) -> SeedResult:
    """D0+ A′ (section 10.1): balance-flux routing on the ice surface, with the thickness,
    cover and balance of the working operator ``op`` (``balance_at`` is not used for the
    mass: it is kept in the signature of A for the D0 fallback interface).

    H3 (section 11.3): ``region`` (bool) restricts the seed to these cells; cells outside
    take what flows into them as a sink, recorded per cell as ``extra['region_leak']``.
    ``labels`` (int, -1 none) adds the volume of each label to the iteration history."""
    p = params or SeedParams()
    tic = time.perf_counter()
    n = int(geom.n)
    zb0 = np.asarray(bed, dtype=float)
    land = np.ones(n, bool) if op.land is None else np.asarray(op.land, bool)
    sink = np.zeros(n, bool) if sink is None else np.asarray(sink, bool)
    sink_true = sink.copy()
    if region is not None:
        sink = sink | ~np.asarray(region, bool)
    if labels is not None:
        labels = np.asarray(labels, dtype=np.int64)
        n_lab = int(labels.max()) + 1 if (labels >= 0).any() else 0
    indptr, nbr, face, length, deg = adjacency(geom)
    if edge is None:
        edge = deg < deg.max()
    edge = np.asarray(edge, bool)
    outlet = edge | sink | ~land
    area = np.asarray(geom.area_m2, dtype=float)
    gam = glen_gamma(p.a_yr, p.n)
    fe_t, _srf_t, src_t = _tables(op, n)  # noqa: RUF059
    flux_t = gam * fe_t * (H_GRID[:, None] / fe_t) ** (p.n + 2)
    acc_scale = float((np.maximum(src_t.max(axis=0), 0.0) * area).sum())
    q_cut = 1e-9 * max(acc_scale, 1.0)
    h0 = np.zeros(n) if h_d0 is None else np.maximum(np.asarray(h_d0, float), 0.0)
    h = np.where(land & ~sink, h0, 0.0)

    def surface(x):
        fx = np.clip(np.asarray(op.f_of(x), float), F_FLOOR, 1.0)
        return np.where(x > 0, np.asarray(op.zb_of(x), float) + x / fx, zb0)

    s_route = surface(h)
    hist = []
    status = "NOT_CONVERGED"
    for it in range(K_MAX):
        filled = priority_fill(s_route, indptr, nbr, outlet, p.fill_eps_m)
        cond, smax = _conductance(filled, indptr, nbr, face, length, p, n)
        h_new, kk, q_in, q_out, sink_out, edge_out, melt, cut = _route_solve(
            filled, cond, area, indptr, nbr, face, length, outlet, sink, land,
            flux_t, src_t, q_cut, p.n,
        )  # fmt: skip
        # the ice surface fills the depressions it flows through (deeper than 1 m only). The
        # spill level is that of the flux-law surface of this pass, not of the previous
        # (already filled) routing surface: a fill cannot raise the next fill (no ratchet)
        s_law = surface(h_new)
        f_law = priority_fill(s_law, indptr, nbr, outlet, p.fill_eps_m)
        pit = (h_new > 0) & ((f_law - s_law) > FILL_MIN_M)
        if pit.any():
            pc = np.nonzero(pit)[0]
            hf = _interp_cross(_srf_t[:, pc], f_law[pc])
            h_new[pc] = np.maximum(h_new[pc], np.where(np.isnan(hf), h_new[pc], hf))
        vol0 = float((h * area).sum())
        vol1 = float((h_new * area).sum())
        ice0, ice1 = h > THIN_M, h_new > THIN_M
        both = ice0 & ice1
        dh95 = (
            float(np.percentile(np.abs(h_new - h)[both] / h_new[both], 95)) if both.any() else 1.0
        )
        rec = dict(
            it=it,
            volume_m3=vol1,
            area_m2=float(area[ice1].sum()),
            dvol_rel=abs(vol1 - vol0) / max(vol1, 1e-30),
            mask_changed=int((ice0 != ice1).sum()),
            dh_p95_rel=dh95,
            margin_melt_cells=int((melt > 0).sum()),
        )
        if labels is not None:
            ok = labels >= 0
            rec["volume_by_label_m3"] = np.bincount(
                labels[ok], weights=(h_new * area)[ok], minlength=n_lab
            ).tolist()
        hist.append(rec)
        h = h_new
        if it > 0 and rec["dvol_rel"] <= CONV_VOLUME and rec["mask_changed"] == 0:
            if rec["dh_p95_rel"] <= CONV_DH_P95:
                status = "CONVERGED"
                break
        s_route = p.relax * s_route + (1.0 - p.relax) * surface(h)

    # final: each ice cell solved on the operator itself for its inflow (table bracket)
    ice = h > 0
    cells = np.nonzero(ice)[0]
    route_mismatch = 0.0
    cell_res = np.zeros(0)
    if cells.size:
        k = kk[cells]
        lo = H_GRID[np.maximum(k - 1, 0)]
        hi = H_GRID[np.minimum(k, H_GRID.size - 1)]
        lo = np.minimum(lo, h[cells])
        hi = np.maximum(hi, h[cells])
        hr = _refine(op, cells, q_in, cond, area, gam, p, n, lo, hi)
        x = np.zeros(n)
        x[cells] = hr
        fe = np.clip(np.asarray(op.f_of(x), float), F_FLOOR, 1.0)[cells]
        src = np.asarray(op.source_of(x), float)[cells]
        flux = gam * fe * (hr / fe) ** (p.n + 2) * cond[cells]
        rhs = q_in[cells] + src * area[cells]
        qo = np.maximum(rhs, 0.0)
        cell_res = np.abs(np.where(rhs > 0, flux - rhs, 0.0)) / np.maximum(
            np.maximum(q_in[cells], np.abs(src) * area[cells]), 1e-30
        )
        route_mismatch = float(np.abs(qo - q_out[cells]).sum())
        h = x
    steep = smax >= p.s_min
    cid = components(h > 0, indptr, nbr)
    systems = []
    out_h = h.copy()
    for k in range(int(cid.max()) + 1 if (h > 0).any() else 0):
        cells_k = cid == k
        nb = np.zeros(n, bool)
        for c in np.nonzero(cells_k)[0]:
            nb[nbr[indptr[c] : indptr[c + 1]]] = True
        s_out = float(sink_out[nb & (sink | ~land)].sum())
        e_out = float(edge_out[cells_k].sum())
        # where the flux ends: no outflow, outflow cut below q_cut, or margin melt next door
        n_term = (
            int(((q_out <= 0) & cells_k).sum())
            + int(((cut > 0) & cells_k).sum())
            + int((melt > 0)[nb].sum())
        )
        flux_cells = cells_k & (q_out + q_in > 0)
        flat_share = float((~steep[flux_cells]).mean()) if flux_cells.any() else 1.0
        degenerate = (n_term == 0 and s_out <= 0.0) or flat_share > p.flat_share_max
        m = "A2"
        if degenerate:
            m = "fallback-D0" if h_d0 is not None else "fallback-none"
            out_h[cells_k] = h0[cells_k] if h_d0 is not None else 0.0
        systems.append(
            dict(
                id=k,
                method=m,
                cells=int(cells_k.sum()),
                termini=n_term,
                flat_share=flat_share,
                sink_out_m3=s_out,
                edge_out_m3=e_out,
            )  # fmt: skip
        )
    landc = land & ~sink
    gained = float((q_out - q_in)[landc].sum())
    budget = dict(
        net_source_m3=gained,
        sink_out_m3=float(sink_out.sum()),
        edge_out_m3=float(edge_out.sum()),
        margin_melt_m3=float(melt.sum()),
        cut_m3=float(cut.sum()),
        accumulation_m3=float((np.maximum(q_out - q_in, 0.0))[landc].sum()),
        margin_melt_cells=int((melt > 0).sum()),
        cell_residual_max_rel=float(cell_res.max()) if cell_res.size else 0.0,
        route_mismatch_m3=route_mismatch,
        iterations=len(hist),
        status=status,
        history=hist,
    )
    # closure of the routed graph: what the cells gained left through sinks, edge and cut
    budget["residual_m3"] = gained - budget["sink_out_m3"] - budget["edge_out_m3"] - budget[
        "cut_m3"
    ]  # fmt: skip
    out_h = np.where(landc, np.maximum(out_h, 0.0), 0.0)
    extra = {}
    if region is not None:
        leak = np.where(sink & ~sink_true & land, sink_out, 0.0)
        extra["region_leak"] = leak
        budget["region_leak_m3"] = float(leak.sum())
    fo = np.clip(np.asarray(op.f_of(out_h), float), F_FLOOR, 1.0)
    return SeedResult(
        h=out_h,
        H=out_h / fo,
        phi=np.asarray(op.f_of(out_h), float),
        surface=s_route,
        system_id=np.where(out_h > 0, cid, -1),
        systems=systems,
        q_in=q_in,
        q_out=q_out,
        budget=budget,
        seed_kg=float((p.rho_ice * out_h * area).sum()),
        wall_s=time.perf_counter() - tic,
        pseudo_iterations=len(hist),
        initialization_mode="D0PLUS_A2",
        unknown={k: np.full(n, np.nan) for k in UNKNOWN_FIELDS},
        extra=extra,
    )


THIN_M = 1.0
