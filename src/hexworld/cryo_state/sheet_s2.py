"""CSE C4a-1, second candidate S2: ice dome from the balance flux (BENCHMARK_PLAN section 4).

Principle (Bueler et al. 2005, eq. 19): in a steady state the flux through a section equals the
balance accumulated upstream along the flowline, and the thickness follows from the flow law.
Here on the hex graph of the working operator O2:

* flowlines go down the distance ``D`` to the known contour (Dijkstra on 12 neighbours); the flux
  edges are the 6 operator edges towards a smaller ``D`` (a fixed acyclic graph);
* routing in decreasing ``D``: ``Q_out = Q_in + src(h) A``; where the inflow is ablated the cell
  is a terminus with ``src(h) A + Q_in = 0`` on the operator's body fraction ``f(h)``;
* thickness in increasing ``D`` (graph levels solved together): ``h`` solves
  ``sum_j k_ij(h) (s_i(h) - s_j) = Q_out`` with ``k`` of ``transport._coefficients``;
* the flux split follows ``k (s_i - s_j)`` of the previous iteration; the elevation-balance
  feedback is iterated with damping on ``h``.

No time stepping, no spin-up, no call of the O2 solver: only the shared physics (flow law, body
fraction, bed under the body, balance). Snow, firn, meltwater and their history are not built.
"""

from __future__ import annotations

import heapq
import time
from dataclasses import dataclass, field

import numpy as np

from ..cryo.transport import F_FLOOR, SLOPE_EPS, glen_gamma

CONVERGED = "CONVERGED"
TONGUE_SCAN = 48  # log points of the root scan of the terminus equation
TONGUE_BISECT = 50
NOT_CONVERGED = "NOT_CONVERGED"


@dataclass
class S2Params:
    damping: float = 0.5
    max_iter: int = 30
    tol_m: float = 1.0
    a_yr: float = 1.0e-16
    n: int = 3
    h_lo: float = 1.0e-3
    h_hi: float = 2.0e4
    bisect: int = 40
    table: int = 256  # log-spaced h samples of f(h), zb(h) per cell
    split: str = "geometric"  # "geometric": w dD / l (log 024); "flux": k (s_i - s_j), cycles


@dataclass
class S2Result:
    h: np.ndarray  # cell-mean dense ice thickness (m)
    H: np.ndarray  # thickness on the covered part (m)
    f: np.ndarray  # body fraction
    s: np.ndarray  # ice surface (bed where no ice)
    status: str
    iterations: int
    ledger: dict
    terminus: np.ndarray
    D: np.ndarray
    history: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)


def edges_csr(geom):
    n = int(geom.n)
    a = np.concatenate([geom.i, geom.j]).astype(np.int64)
    b = np.concatenate([geom.j, geom.i]).astype(np.int64)
    w = np.concatenate([geom.face_m, geom.face_m]).astype(float)
    ln = np.concatenate([geom.length_m, geom.length_m]).astype(float)
    order = np.lexsort((b, a))
    a, b, w, ln = a[order], b[order], w[order], ln[order]
    indptr = np.concatenate([[0], np.cumsum(np.bincount(a, minlength=n))])
    return indptr, a, b, w, ln


def distance_to_contour(x, y, nbr6, ring2, allowed):
    """``D`` (m): Dijkstra on 6 + 6 neighbours from the faces of the contour. Seeds are the
    allowed cells with an existing neighbour outside the area (``D`` = half spacing); a window
    edge is not a front (the references have closed window edges)."""
    n = allowed.size
    D = np.full(n, np.inf)
    nb_ok = nbr6 >= 0
    out_nb = nb_ok & ~np.where(nb_ok, allowed[np.maximum(nbr6, 0)], True)
    seed = allowed & out_nb.any(axis=1)
    heap = []
    for i in np.nonzero(seed)[0]:
        j = nbr6[i][out_nb[i]][0]
        D[i] = 0.5 * float(np.hypot(x[j] - x[i], y[j] - y[i]))
        heap.append((D[i], int(i)))
    heapq.heapify(heap)
    nb_all = np.concatenate([nbr6, ring2], axis=1)
    done = np.zeros(n, bool)
    while heap:
        d, i = heapq.heappop(heap)
        if done[i] or d > D[i]:
            continue
        done[i] = True
        for j in nb_all[i]:
            if j < 0 or done[j] or not allowed[j]:
                continue
            dj = d + float(np.hypot(x[j] - x[i], y[j] - y[i]))
            if dj < D[j]:
                D[j] = dj
                heapq.heappush(heap, (dj, int(j)))
    return D, seed


class _Tables:
    """Per cell of the area: ``f(h)`` (clipped as O2) and ``zb(h)`` on a log grid of ``h``."""

    def __init__(self, op, cells, n, p: S2Params):
        self.lg = np.linspace(np.log(p.h_lo), np.log(p.h_hi), p.table)
        self.d = self.lg[1] - self.lg[0]
        K = p.table
        self.f = np.empty((K, cells.size))
        self.zb = np.empty((K, cells.size))
        for k, lh in enumerate(self.lg):
            h = np.zeros(n)
            h[cells] = np.exp(lh)
            self.f[k] = np.clip(np.asarray(op.f_of(h), float)[cells], F_FLOOR, 1.0)
            self.zb[k] = np.asarray(op.zb_of(h), float)[cells]

    def at(self, loc, lh):
        """f, zb at ``log h`` for the local cell indices ``loc``."""
        t = np.clip((lh - self.lg[0]) / self.d, 0.0, self.lg.size - 1 - 1e-9)
        k = t.astype(np.int64)
        w = t - k
        f = self.f[k, loc] * (1 - w) + self.f[k + 1, loc] * w
        zb = self.zb[k, loc] * (1 - w) + self.zb[k + 1, loc] * w
        return f, zb


def build_sheet(geom, x, y, nbr6, ring2, allowed, op, p: S2Params | None = None) -> S2Result:
    """S2 state on the known area ``allowed`` (n,) bool. ``op`` has ``f_of``, ``zb_of`` and
    ``source_of`` (cell-mean ``h`` -> m ice/yr) of the working operator."""
    p = S2Params() if p is None else p
    t0 = time.perf_counter()
    n = int(geom.n)
    A = np.asarray(geom.area_m2, float)
    gam = glen_gamma(p.a_yr, p.n)
    nn = p.n
    D, seed = distance_to_contour(x, y, nbr6, ring2, allowed)
    t_d = time.perf_counter()
    cells = np.nonzero(allowed)[0]
    loc_of = -np.ones(n, np.int64)
    loc_of[cells] = np.arange(cells.size)
    tab = _Tables(op, cells, n, p)
    bed0 = np.asarray(op.zb_of(np.zeros(n)), float)
    t_tab = time.perf_counter()

    # flux edges: operator edges towards a smaller D inside the area, terminal edges to outside
    _ip, ea, eb, ew, el = edges_csr(geom)
    inside = allowed[ea] & allowed[eb] & (D[eb] < D[ea])
    term = allowed[ea] & ~allowed[eb]
    src_e, dst_e, w_e, l_e = ea[inside], eb[inside], ew[inside], el[inside]
    src_t, w_t, l_t = ea[term], ew[term], 0.5 * el[term]
    zface_t = 0.5 * (bed0[ea[term]] + bed0[eb[term]])
    # levels: level 0 has no inside edge downstream; level = 1 + max(level of downstream)
    level = np.zeros(n, np.int64)
    order_up = cells[np.argsort(D[cells], kind="stable")]
    down_of = {}
    for k in range(src_e.size):
        down_of.setdefault(int(src_e[k]), []).append(int(dst_e[k]))
    for i in order_up:
        ds = down_of.get(int(i))
        if ds:
            level[i] = 1 + max(level[j] for j in ds)
    nlev = int(level[cells].max()) + 1 if cells.size else 0
    lev_cells = [cells[level[cells] == L] for L in range(nlev)]
    # edges grouped by the level of their source
    e_lev = level[src_e]
    t_lev = level[src_t]
    e_by = [np.nonzero(e_lev == L)[0] for L in range(nlev)]
    t_by = [np.nonzero(t_lev == L)[0] for L in range(nlev)]

    h = np.zeros(n)
    s = bed0.copy()
    share_e = None
    share_t = None
    fr_prev = None
    history = []
    status = NOT_CONVERGED
    led = {}
    it = 0
    term_cell = np.zeros(n, bool)
    for it in range(1, p.max_iter + 1):
        # -- split of the outflow of every source cell over its downstream edges ----------------
        geo_e = w_e * np.maximum(D[src_e] - D[dst_e], 0.0) / l_e
        geo_t = w_t * np.maximum(D[src_t], 0.0) / l_t
        if share_e is None or p.split == "geometric":
            g_e, g_t = geo_e, geo_t
        else:
            # k (s_i - s_j) of the previous state; a cell without any downhill edge there (it
            # was bare) takes the geometric split
            tk = np.bincount(src_e, share_e, minlength=n) + np.bincount(src_t, share_t, minlength=n)
            g_e = np.where(tk[src_e] > 0, share_e, geo_e)
            g_t = np.where(tk[src_t] > 0, share_t, geo_t)
        tot = np.bincount(src_e, g_e, minlength=n) + np.bincount(src_t, g_t, minlength=n)
        fr_e = np.where(tot[src_e] > 0, g_e / np.where(tot[src_e] > 0, tot[src_e], 1.0), 0.0)
        fr_t = np.where(tot[src_t] > 0, g_t / np.where(tot[src_t] > 0, tot[src_t], 1.0), 0.0)
        if fr_prev is not None:
            # the split is damped like h: a margin cell that flips between terminus and
            # through-flow would otherwise make a 2-cycle (log 024)
            fr_e = p.damping * fr_e + (1 - p.damping) * fr_prev[0]
            fr_t = p.damping * fr_t + (1 - p.damping) * fr_prev[1]
        fr_prev = (fr_e, fr_t)
        # -- routing in decreasing D ---------------------------------------------------------------
        src = np.where(allowed, np.asarray(op.source_of(h), float), 0.0)
        q_in = np.zeros(n)
        q_out = np.zeros(n)
        melt_tongue = np.zeros(n)
        term_cell = np.zeros(n, bool)
        for L in range(nlev - 1, -1, -1):
            c = lev_cells[L]
            net = q_in[c] + src[c] * A[c]
            pos = net > 0
            q_out[c] = np.where(pos, net, 0.0)
            tc = c[~pos & (q_in[c] > 0)]
            term_cell[tc] = True
            melt_tongue[tc] = q_in[tc]
            ee = e_by[L]
            if ee.size:
                np.add.at(q_in, dst_e[ee], q_out[src_e[ee]] * fr_e[ee])
        q_term = q_out[src_t] * fr_t
        # a source cell without any downstream edge keeps its outflow: blocked (mass error)
        no_down = allowed & (q_out > 0) & (tot <= 0)
        acc = float((np.maximum(src, 0.0) * A)[allowed & ((q_out > 0) | term_cell)].sum())
        abl = float((np.maximum(-src, 0.0) * A)[allowed & (q_out > 0)].sum())
        led = {
            "accumulation_m3_yr": acc,
            "ablation_through_m3_yr": abl,
            "terminus_melt_m3_yr": float(melt_tongue.sum()),
            "terminal_flux_m3_yr": float(q_term.sum()),
            "blocked_m3_yr": float(q_out[no_down].sum()),
            "terminus_cells": int(term_cell.sum()),
        }
        # bare accumulation of cells with no inflow is in q_out (they start the flowline)
        led["closure_rel"] = (
            acc - abl - led["terminus_melt_m3_yr"] - led["terminal_flux_m3_yr"]
            - led["blocked_m3_yr"]
        ) / max(acc, 1e-30)  # fmt: skip
        # -- thickness in increasing D -------------------------------------------------------------
        h_new = np.zeros(n)
        s_new = bed0.copy()
        # termini first (they depend on the inflow only): src(h) A + Q_in = 0 on the operator
        tc = np.nonzero(term_cell)[0]
        led["tongue_residual_rel"] = 0.0
        led["tongue_unresolved_cells"] = 0
        if tc.size:
            ht, res, unres = _tongue(op, tc, q_in, A, n, p, tab, loc_of)
            led["tongue_residual_rel"] = float(np.abs(res).sum()) / max(acc, 1e-30)
            led["tongue_unresolved_cells"] = int(unres.sum())
            h_new[tc] = ht
            f, zb = tab.at(loc_of[tc], np.log(np.maximum(ht, p.h_lo)))
            s_new[tc] = np.where(ht > 0, zb + ht / f, bed0[tc])
        for L in range(nlev):
            c = lev_cells[L]
            need = c[q_out[c] > 0]
            if need.size == 0:
                continue
            ee, tt = e_by[L], t_by[L]
            lh = _solve_level(need, q_out, ee, tt, src_e, dst_e, w_e, l_e, src_t, w_t, l_t,
                              zface_t, s_new, tab, loc_of, gam, nn, p, n)  # fmt: skip
            hv = np.exp(lh)
            f, zb = tab.at(loc_of[need], lh)
            h_new[need] = hv
            s_new[need] = zb + hv / f
        # -- damping and convergence -----------------------------------------------------------
        h_next = h_new if it == 1 else p.damping * h_new + (1 - p.damping) * h
        s_next = _surface(h_next, tab, loc_of, bed0, cells, p)
        ds = float(np.max(np.abs(s_next - s)[cells])) if cells.size else 0.0
        history.append({"iteration": it, "max_ds_m": ds, "volume_m3": float((A * h_next).sum()),
                        "terminal_flux_m3_yr": led["terminal_flux_m3_yr"]})  # fmt: skip
        h, s = h_next, s_next
        # split of the next iteration: k (s_i - s_j) at the current state
        share_e, share_t = _edge_flux(h, s, src_e, dst_e, w_e, l_e, src_t, w_t, l_t, zface_t,
                                      tab, loc_of, gam, nn, p)  # fmt: skip
        if ds < p.tol_m:
            status = CONVERGED
            break
    f_final = np.zeros(n)
    if cells.size:
        f_c, _zb = tab.at(np.arange(cells.size), np.log(np.maximum(h[cells], p.h_lo)))
        f_final[cells] = np.where(h[cells] > 0, f_c, 0.0)
    H = np.where(f_final > 0, h / np.maximum(f_final, 1e-300), 0.0)
    t_end = time.perf_counter()
    return S2Result(h=h, H=H, f=f_final, s=s, status=status, iterations=it, ledger=led,
                    terminus=term_cell, D=D, history=history,
                    timings={"distance_s": t_d - t0, "tables_s": t_tab - t_d,
                             "iterate_s": t_end - t_tab, "total_s": t_end - t0})  # fmt: skip


def _surface(h, tab, loc_of, bed0, cells, p):
    s = bed0.copy()
    hc = h[cells]
    on = hc > 0
    if on.any():
        lh = np.log(np.maximum(hc[on], p.h_lo))
        f, zb = tab.at(loc_of[cells[on]], lh)
        s[cells[on]] = zb + hc[on] / f
    return s


def _k(H, f, slope, w, ln, gam, nn):
    return gam * H ** (nn + 2) * (slope * slope + SLOPE_EPS**2) ** ((nn - 1) / 2.0) * w * f / ln


def _edge_flux(h, s, src_e, dst_e, w_e, l_e, src_t, w_t, l_t, zface_t, tab, loc_of, gam, nn, p):
    lh = np.log(np.maximum(h, p.h_lo))
    fe, _ = tab.at(loc_of[src_e], lh[src_e])
    He = np.where(h[src_e] > 0, h[src_e] / fe, 0.0)
    dse = np.maximum(s[src_e] - s[dst_e], 0.0)
    qe = _k(He, fe, dse / l_e, w_e, l_e, gam, nn) * dse
    ft, _ = tab.at(loc_of[src_t], lh[src_t])
    Ht = np.where(h[src_t] > 0, h[src_t] / ft, 0.0)
    dst = np.maximum(s[src_t] - zface_t, 0.0)
    qt = _k(Ht, ft, dst / l_t, w_t, l_t, gam, nn) * dst
    return qe, qt


def _solve_level(need, q_out, ee, tt, src_e, dst_e, w_e, l_e, src_t, w_t, l_t, zface_t, s,
                 tab, loc_of, gam, nn, p, n):  # fmt: skip
    """Vectorised bisection in ``log h`` of ``sum_j k_ij (s_i - s_j) = Q_out`` per cell."""
    m = need.size
    slot = -np.ones(n, np.int64)
    slot[need] = np.arange(m)
    e = ee[slot[src_e[ee]] >= 0]
    t = tt[slot[src_t[tt]] >= 0]
    se, st = slot[src_e[e]], slot[src_t[t]]
    sj, zt = s[dst_e[e]], zface_t[t]
    target = q_out[need]
    lo = np.full(m, np.log(p.h_lo))
    hi = np.full(m, np.log(p.h_hi))
    loc = loc_of[need]
    for _ in range(p.bisect):
        mid = 0.5 * (lo + hi)
        f, zb = tab.at(loc, mid)
        hv = np.exp(mid)
        H = hv / f
        si = zb + H
        de = np.maximum(si[se] - sj, 0.0)
        dt_ = np.maximum(si[st] - zt, 0.0)
        q = np.zeros(m)
        q += np.bincount(se, _k(H[se], f[se], de / l_e[e], w_e[e], l_e[e], gam, nn) * de,
                         minlength=m)  # fmt: skip
        q += np.bincount(st, _k(H[st], f[st], dt_ / l_t[t], w_t[t], l_t[t], gam, nn) * dt_,
                         minlength=m)  # fmt: skip
        big = q > target
        hi = np.where(big, mid, hi)
        lo = np.where(big, lo, mid)
    return 0.5 * (lo + hi)


def _tongue(op, tc, q_in, A, n, p, tab, loc_of):
    """Terminus: the **first** root from below of ``src(h) A + Q_in = 0`` on the operator.

    ``g(h) = src(h) A + Q_in`` starts at ``Q_in > 0`` (no cover, no ablation), falls as the
    covered share grows, and rises again once a thick body lifts the surface above the ELA:
    the root is bracketed by a log scan from below, then bisected (cell-local functions,
    cells together).

    * O1 (``f = 1``, ablation independent of ``h``): ``g`` does not depend on ``h`` and is
      negative: no partial cover, ``h = 0`` and the inflow melts there;
    * no sign change on the scan: unresolved (counted); ``h`` at the minimum of ``g``."""
    m = tc.size

    def g(hv):
        h = np.zeros(n)
        h[tc] = hv
        return np.asarray(op.source_of(h), float)[tc] * A[tc] + q_in[tc]

    g0 = g(np.zeros(m))
    grid = np.concatenate([[0.0], np.geomspace(p.h_lo, p.h_hi, TONGUE_SCAN)])
    lo = np.zeros(m)
    hi = np.full(m, np.nan)
    gmin = g0.copy()
    hmin = np.zeros(m)
    prev = grid[0]
    for hk in grid[1:]:
        gk = g(np.full(m, hk))
        new = np.isnan(hi) & (gk <= 0)
        hi = np.where(new, hk, hi)
        lo = np.where(new, prev, lo)
        better = np.isnan(hi) & (gk < gmin)
        gmin = np.where(better, gk, gmin)
        hmin = np.where(better, hk, hmin)
        prev = hk
    found = ~np.isnan(hi)
    hi = np.where(found, hi, 0.0)
    for _ in range(TONGUE_BISECT):
        mid = 0.5 * (lo + hi)
        pos = g(mid) > 0
        lo = np.where(found & pos, mid, lo)
        hi = np.where(found & ~pos, mid, hi)
    ht = np.where(found, 0.5 * (lo + hi), hmin)
    res = np.where(found, g(ht), 0.0)
    # O1-like: the ablation does not need a cover, g < 0 already at h = 0
    no_partial = g0 <= 0
    ht = np.where(no_partial, 0.0, ht)
    res = np.where(no_partial, 0.0, res)
    unres = ~found & ~no_partial
    return ht, res, unres
