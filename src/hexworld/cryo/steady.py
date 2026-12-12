"""Experimental steady-state ice solvers (Cryo 3.0 C3-2a). **Not used by the generator.**

A research prototype of ``docs/cryo3/BENCHMARK_PLAN.md`` §3, §7: it shares the flux law of
:mod:`hexworld.cryo.transport` (the same face conductance ``k = D w / l`` with the upwind
body thickness, the same surface ``s = z_b + h / f``) and solves for the ice that is in
balance with a prescribed source instead of integrating a history.

Steady problem (nonlinear complementarity, Jouvet & Bueler 2012; Bueler 2016 eq. 32)::

    h >= 0,   R(h) >= 0,   h * R(h) = 0,     R_a(h) = sum_b Q_ab(h) - A_a src_a(h)   (m3/yr)

``src`` is the cell-mean ice source (m/yr); on an ice-free cell ``R >= 0`` means the
potential ablation there exceeds the inflow (the inflow melts, the rest of the potential
ablation is not realised and is not booked as melt).

Solvers (same inner iteration):

* **D1** - the steady problem directly (``dtau = inf``), globalised by continuation in the
  diffusivity ``D(eps) = (1 - eps) D_SIA + eps D0`` over ``eps = 0.1^(i/3)``, i = 0..11, then
  0 (Bueler 2016 §3.5; the exponent ``n`` is not continued - a simplification);
* **D3** - pseudo-transient continuation: implicit pseudo-steps
  ``A (h - h_prev) / dtau + R(h) = 0`` with the source inside the implicit equation, ``dtau``
  grown by switched evolution relaxation; pseudo-time is not physical time;
* **D1+D3** - D1, then D3 from the last converged continuation stage (the recovery strategy
  of Bueler 2016 §3.6).

Inner iteration: Picard on the frozen coefficients (conductances, body fraction, bed,
source) with a primal-dual active set for ``h >= 0`` and Anderson mixing, solved with the
shared :class:`~hexworld.cryo.transport.PatternLU`. Every evaluation is counted
(assemblies, factorizations, source calls, residual calls) for BENCHMARK_PLAN §7.6.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix

from .transport import GLEN_A_YR, GLEN_N, PatternLU, _coefficients

INF = float("inf")
EPS_STAGES = tuple(0.1 ** (i / 3.0) for i in range(12)) + (0.0,)


@dataclass
class Problem:
    """A closed window: every cell can hold ice, no flux leaves the window.

    ``f_of(h)`` body fraction (n,), ``zb_of(h)`` bed under the body (n,) m, ``source_of(h)``
    cell-mean ice source (n,) m/yr (positive = accumulation)."""

    geom: object
    f_of: object
    zb_of: object
    source_of: object
    a_yr: float = GLEN_A_YR
    n: int = GLEN_N
    d0: float = 3.0e5  # continuation diffusivity (m2/yr)

    def __post_init__(self):
        g = self.geom
        self.e = np.arange(g.i.size)
        self.water = np.zeros(g.n, dtype=bool)
        self.ws = np.zeros(g.n)
        self.k_lin = self.d0 * g.face_m / g.length_m


@dataclass
class Counters:
    assemblies: int = 0
    factorizations: int = 0
    source_calls: int = 0
    residual_calls: int = 0
    iterations: int = 0
    pseudo_steps: int = 0
    rejected_pseudo_steps: int = 0
    stages: int = 0

    def as_dict(self):
        return dict(self.__dict__)


@dataclass
class Options:
    tol_r: float = 1.0e-3  # steady residual, m/yr of ice over the cell (BENCHMARK_PLAN §7.5)
    max_iter: int = 200  # inner Picard iterations per solve
    stall: int = 25  # iterations without halving the worst residual -> stagnation
    anderson: int = 5
    relax: float = 0.5
    dtau0: float = 10.0
    dtau_max: float = 1.0e9
    dtau_min: float = 1.0e-3
    max_pseudo: int = 400
    h_floor: float = 1.0  # thickness of a free cell with no conductance (m), only to build k
    dtau_reg: float = 1.0e9  # regularising pseudo-step of a steady linear solve (yr)


@dataclass
class Result:
    h: np.ndarray
    status: str
    counters: Counters
    wall_s: float
    history: list = field(default_factory=list)
    info: dict = field(default_factory=dict)


# -- residual ------------------------------------------------------------------------------
def fluxes(prob: Problem, h, eps=0.0, cnt: Counters | None = None):
    """Edge fluxes ``q`` (m3/yr, + from ``geom.i`` to ``geom.j``) at state ``h``."""
    g = prob.geom
    k, fe, zb, s = _coefficients(
        g, prob.e, h, prob.f_of, prob.zb_of, prob.water, prob.ws, prob.a_yr, prob.n
    )
    if eps:
        k = (1.0 - eps) * k + eps * prob.k_lin
    return k * (s[g.i] - s[g.j]), k, fe, zb


def residual(prob: Problem, h, h_prev=None, dtau=INF, eps=0.0, cnt: Counters | None = None):
    """``R`` (m3/yr per cell), the edge fluxes and the source at ``h``."""
    g = prob.geom
    h = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
    q, _k, _fe, _zb = fluxes(prob, h, eps)
    src = np.asarray(prob.source_of(h), dtype=np.float64)
    if cnt is not None:
        cnt.residual_calls += 1
        cnt.source_calls += 1
    net = np.bincount(g.i, q, g.n) - np.bincount(g.j, q, g.n)
    r = net - g.area_m2 * src
    if np.isfinite(dtau):
        r = r + g.area_m2 * (h - h_prev) / dtau
    return r, q, src


def comp_norm(prob, h, r):
    """Worst violation (m/yr): ``|R|/A`` on ice cells, ``max(-R/A, 0)`` on ice-free cells."""
    ra = r / prob.geom.area_m2
    ice = h > 0
    v_ice = float(np.abs(ra[ice]).max()) if ice.any() else 0.0
    v_free = float(np.maximum(-ra[~ice], 0.0).max()) if (~ice).any() else 0.0
    return max(v_ice, v_free), v_ice, v_free


def comp_l2(prob, h, r):
    ra = r / prob.geom.area_m2
    phi = np.where(h > 0, ra, np.minimum(ra, 0.0))
    w = prob.geom.area_m2
    return float(np.sqrt((w * phi * phi).sum() / w.sum()))


# -- inner solve ---------------------------------------------------------------------------
def _assemble(prob, k, fe, zb, src, free, h_prev, dtau):
    """Linear system of the frozen coefficients; rows of non-free cells fix ``h = 0``."""
    g = prob.geom
    A = g.area_m2
    nn = g.n
    i, j = g.i, g.j
    diag = np.zeros(nn)
    if np.isfinite(dtau):
        diag += A / dtau
    # row a: sum_b k (h_a/fe_a - h_b/fe_b) + sum_b k (zb_a - zb_b)
    diag += np.bincount(i, k / fe[i], nn) + np.bincount(j, k / fe[j], nn)
    rhs = A * src - (
        np.bincount(i, k * (zb[i] - zb[j]), nn) + np.bincount(j, k * (zb[j] - zb[i]), nn)
    )
    if np.isfinite(dtau):
        rhs += A * h_prev / dtau
    both = free[i] & free[j]
    ri = np.concatenate([i[both], j[both]])
    ci = np.concatenate([j[both], i[both]])
    vals = np.concatenate([-k[both] / fe[j[both]], -k[both] / fe[i[both]]])
    d = np.where(free, diag, 1.0)
    rhs = np.where(free, rhs, 0.0)
    idx = np.arange(nn)
    rows = np.concatenate([idx, ri])
    cols = np.concatenate([idx, ci])
    data = np.concatenate([d, vals])
    mat = coo_matrix((data, (rows, cols)), shape=(nn, nn)).tocsc()
    return mat, rhs


def inner_solve(
    prob,
    h0,
    h_prev=None,
    dtau=INF,
    eps=0.0,
    opt: Options | None = None,
    cnt: Counters | None = None,
    tol=None,
):
    """Solve ``A (h - h_prev)/dtau + R(h) = 0`` with ``h >= 0`` (complementarity).

    Returns ``(h, ok, reason, worst)``."""
    opt = opt or Options()
    cnt = cnt or Counters()
    g = prob.geom
    A = g.area_m2
    tol = opt.tol_r if tol is None else tol
    lu = PatternLU()
    h_it = np.maximum(np.asarray(h0, dtype=np.float64), 0.0)
    r, _q, _s = residual(prob, h_it, h_prev, dtau, eps, cnt)
    free = (h_it > 0) | (r < 0)
    X, Gs, Fs = [], [], []
    hist = []
    best = (INF, h_it)
    for it in range(opt.max_iter):
        cnt.iterations += 1
        hb = h_it.copy()
        # a free cell with no conductance at all: build its coefficients at a floor thickness
        _q0, k, fe, zb = fluxes(prob, hb, eps)
        cond = np.bincount(g.i, k, g.n) + np.bincount(g.j, k, g.n)
        dead = free & (cond <= 0) & ~np.isfinite(dtau)
        if dead.any():
            hb[dead] = np.maximum(hb[dead], opt.h_floor)
            _q0, k, fe, zb = fluxes(prob, hb, eps)
        src = np.asarray(prob.source_of(h_it), dtype=np.float64)
        cnt.source_calls += 1
        # a steady solve on a closed free region is a pure-Neumann (singular) system: a very
        # weak pseudo-mass term about the current iterate regularises it and vanishes at the
        # fixed point (the residual below is the true one, without it)
        if np.isfinite(dtau):
            mat, rhs = _assemble(prob, k, fe, zb, src, free, h_prev, dtau)
        else:
            mat, rhs = _assemble(prob, k, fe, zb, src, free, h_it, opt.dtau_reg)
        cnt.assemblies += 1
        x = lu.solve(mat, rhs)
        cnt.factorizations += 1
        if not np.all(np.isfinite(x)):
            return h_it, False, "linear_fail", INF
        new = np.where(free, np.maximum(x, 0.0), 0.0)
        r, _q, _s = residual(prob, new, h_prev, dtau, eps, cnt)
        worst, _wi, _wf = comp_norm(prob, new, r)
        hist.append(worst)
        if worst < best[0]:
            best = (worst, new)
        if worst <= tol:
            return new, True, "converged", worst
        if len(hist) > opt.stall and hist[-1] > 0.5 * min(hist[: -opt.stall]):
            return best[1], False, "stagnation", best[0]
        free_new = (free & (x > 0)) | ((new <= 0) & (r < -tol * A))
        # Anderson mixing of the Picard map h_it -> new
        fx = new - h_it
        X.append(h_it)
        Gs.append(new)
        Fs.append(fx)
        if len(Fs) > opt.anderson + 1:
            X.pop(0)
            Gs.pop(0)
            Fs.pop(0)
        nxt = None
        if opt.anderson and len(Fs) >= 2:
            dF = np.stack([Fs[m + 1] - Fs[m] for m in range(len(Fs) - 1)], axis=1)
            dG = np.stack([Gs[m + 1] - Gs[m] for m in range(len(Gs) - 1)], axis=1)
            try:
                gam = np.linalg.lstsq(dF, fx, rcond=1e-10)[0]
                cand = new - dG @ gam
                if np.all(np.isfinite(cand)):
                    nxt = cand
            except np.linalg.LinAlgError:
                nxt = None
        if nxt is None:
            nxt = new if it == 0 else opt.relax * new + (1.0 - opt.relax) * h_it
        free = free_new
        h_it = np.where(free, np.maximum(nxt, 0.0), 0.0)
        free = free | (h_it > 0)
    return best[1], False, "max_iter", best[0]


# -- solvers -------------------------------------------------------------------------------
def no_steady_state(prob, h):
    """A closed window has no steady state when the source is positive on every cell for the
    current ice and for 1 km more (no cell can ablate the inflow)."""
    s0 = np.asarray(prob.source_of(h))
    s1 = np.asarray(prob.source_of(h + 1000.0))
    return bool((s0 > 0).all() and (s1 > 0).all())


def solve_d1(prob, h0, opt: Options | None = None, stages=EPS_STAGES):
    """D1: direct steady solve with diffusivity continuation."""
    opt = opt or Options()
    t0 = time.perf_counter()
    cnt = Counters()
    h = np.maximum(np.asarray(h0, dtype=np.float64), 0.0)
    if no_steady_state(prob, h):
        return Result(h, "no_steady_state", cnt, time.perf_counter() - t0)
    hist = []
    last_ok = None
    for eps in stages:
        cnt.stages += 1
        h_new, ok, why, worst = inner_solve(prob, h, None, INF, eps, opt, cnt)
        hist.append(dict(eps=eps, ok=ok, reason=why, worst=worst, iterations=cnt.iterations))
        if not ok:
            res = Result(
                h_new, f"d1_failed_eps_{eps:.3g}_{why}", cnt, time.perf_counter() - t0, hist
            )
            res.info["last_ok"] = last_ok
            return res
        h = h_new
        last_ok = (eps, h.copy())
    res = Result(h, "converged", cnt, time.perf_counter() - t0, hist)
    res.info["last_ok"] = last_ok
    return res


def solve_d3(prob, h0, opt: Options | None = None, cnt: Counters | None = None, t0=None):
    """D3: pseudo-transient continuation with SER growth of the pseudo-step."""
    opt = opt or Options()
    t0 = time.perf_counter() if t0 is None else t0
    cnt = cnt or Counters()
    h = np.maximum(np.asarray(h0, dtype=np.float64), 0.0)
    if no_steady_state(prob, h):
        return Result(h, "no_steady_state", cnt, time.perf_counter() - t0)
    r, _q, _s = residual(prob, h, cnt=cnt)
    rn_prev = comp_l2(prob, h, r)
    dtau = opt.dtau0
    hist = []
    for _ in range(opt.max_pseudo):
        if dtau >= opt.dtau_max:
            dtau = INF
        tol_in = opt.tol_r
        h_new, ok, why, worst = inner_solve(prob, h, h, dtau, 0.0, opt, cnt, tol=tol_in)
        if not ok:
            cnt.rejected_pseudo_steps += 1
            hist.append(dict(dtau=dtau, ok=False, reason=why))
            if not np.isfinite(dtau):
                dtau = opt.dtau_max / 10.0
                continue
            dtau /= 4.0
            if dtau < opt.dtau_min:
                return Result(h, f"d3_failed_{why}", cnt, time.perf_counter() - t0, hist)
            continue
        cnt.pseudo_steps += 1
        h = h_new
        r, _q, _s = residual(prob, h, cnt=cnt)
        vmax, _vi, _vf = comp_norm(prob, h, r)
        rn = comp_l2(prob, h, r)
        hist.append(
            dict(
                dtau=dtau,
                ok=True,
                steady_max=vmax,
                steady_l2=rn,
                volume_m3=float((h * prob.geom.area_m2).sum()),
            )
        )
        if vmax <= opt.tol_r:
            return Result(h, "converged", cnt, time.perf_counter() - t0, hist)
        if not np.isfinite(dtau):
            dtau = opt.dtau_max / 10.0
            continue
        if no_steady_state(prob, h):
            return Result(h, "no_steady_state", cnt, time.perf_counter() - t0, hist)
        dtau = dtau * float(np.clip(rn_prev / max(rn, 1e-300), 0.5, 10.0))
        rn_prev = rn
    return Result(h, "d3_max_pseudo", cnt, time.perf_counter() - t0, hist)


def solve_d1_d3(prob, h0, opt: Options | None = None):
    """D1+D3: continuation as far as it converges, then pseudo-transient refinement."""
    opt = opt or Options()
    t0 = time.perf_counter()
    r1 = solve_d1(prob, h0, opt)
    if r1.status in ("converged", "no_steady_state"):
        r1.info["phase"] = "d1"
        return r1
    start = r1.info["last_ok"][1] if r1.info.get("last_ok") else np.asarray(h0, dtype=float)
    r3 = solve_d3(prob, start, opt, cnt=r1.counters, t0=t0)
    r3.history = r1.history + r3.history
    r3.info["phase"] = "d1+d3"
    r3.info["d1_status"] = r1.status
    r3.info["d1_last_eps"] = r1.info["last_ok"][0] if r1.info.get("last_ok") else None
    return r3


# -- diagnostics ---------------------------------------------------------------------------
def systems(geom, ice):
    """Label of the connected ice system of every cell (-1 without ice)."""
    from scipy.sparse.csgraph import connected_components

    keep = ice[geom.i] & ice[geom.j]
    adj = coo_matrix(
        (np.ones(int(keep.sum())), (geom.i[keep], geom.j[keep])), shape=(geom.n, geom.n)
    )
    _nc, lab = connected_components(adj, directed=False)
    out = np.where(ice, lab, -1)
    # renumber 0..k-1 in order of first cell
    ids = {v: m for m, v in enumerate(dict.fromkeys(out[out >= 0].tolist()))}
    return np.array([ids.get(v, -1) for v in out.tolist()], dtype=np.int64)


def balance(prob, h):
    """Steady mass budget (m3/yr): realised source on ice cells, inflow absorbed by ice-free
    cells, unrealised potential ablation, globally and per connected system."""
    g = prob.geom
    A = g.area_m2
    r, q, src = residual(prob, h)
    ice = h > 0
    inflow = np.bincount(g.j, np.maximum(q, 0.0), g.n) + np.bincount(g.i, np.maximum(-q, 0.0), g.n)
    realised = np.where(ice, A * src, -inflow)  # an ice-free cell melts what flows in
    unrealised = np.where(ice, 0.0, np.maximum(-A * src - inflow, 0.0))
    scale = float(np.abs(A * src)[ice | (inflow > 0)].sum()) or 1.0
    # systems: an ice-free cell fed by a system belongs to it
    lab = systems(g, ice)
    lab_ext = lab.copy()
    for a, b in ((g.i, g.j), (g.j, g.i)):
        feed = (lab[a] >= 0) & (lab[b] < 0) & (np.where(a is g.i, q, -q) > 0)
        lab_ext[b[feed]] = lab[a[feed]]
    per = []
    for s_id in range(int(lab.max()) + 1 if (lab >= 0).any() else 0):
        m = lab_ext == s_id
        tot = float(realised[m].sum())
        sc = float(np.abs(A * src)[m & ice].sum() + inflow[m & ~ice].sum()) or 1.0
        per.append(
            dict(
                system=s_id,
                cells=int((lab == s_id).sum()),
                net_m3yr=tot,
                rel=abs(tot) / sc,
                volume_m3=float((A * h)[lab == s_id].sum()),
            )
        )
    return dict(
        net_m3yr=float(realised.sum()),
        rel=abs(float(realised.sum())) / scale,
        unrealised_ablation_m3yr=float(unrealised.sum()),
        systems=per,
    )
