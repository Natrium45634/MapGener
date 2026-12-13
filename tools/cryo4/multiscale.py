"""Cryo 4.0 A2: multiscale sheet seed D (docs/cryo4/BENCHMARK_PLAN.md section 14.1).

Coarse grid (spacing 2r) -> D0 seed -> O2 to INITIALIZED_STANDARD -> conservative transfer to
the fine grid. The fine refinement is the ordinary runner loop. Research tool only: the
production generator does not import it.
"""

from __future__ import annotations

import time

import numpy as np

FACTOR = 2.0


def nearest(xf, yf, xc, yc, chunk=4096):
    """Index of the nearest coarse centre for every fine centre (brute force, chunked)."""
    out = np.empty(xf.size, dtype=np.int64)
    for a in range(0, xf.size, chunk):
        b = min(a + chunk, xf.size)
        d2 = (xf[a:b, None] - xc[None, :]) ** 2 + (yf[a:b, None] - yc[None, :]) ** 2
        out[a:b] = np.argmin(d2, axis=1)
    return out


def transfer(h_c, area_c, xc, yc, area_f, xf, yf):
    """Mass-conserving transfer of coarse thickness to the fine grid (section 14.1 item 3).

    Every fine cell belongs to its nearest coarse centre; the coarse mass A_c h_c is spread
    as a uniform thickness over its fine cells. A coarse cell without fine cells gives its
    mass to the fine cell nearest to its centre. Returns (h_f, relative mass residual)."""
    h_c = np.asarray(h_c, float)
    owner = nearest(xf, yf, xc, yc)
    m_c = area_c * h_c
    a_sum = np.bincount(owner, weights=area_f, minlength=h_c.size)
    h_f = np.zeros(xf.size)
    has = a_sum > 0
    h_f = np.where(has[owner], m_c[owner] / np.where(a_sum[owner] > 0, a_sum[owner], 1.0), 0.0)
    orphan = np.flatnonzero(~has & (m_c > 0))
    if orphan.size:
        tgt = nearest(xc[orphan], yc[orphan], xf, yf)
        np.add.at(h_f, tgt, m_c[orphan] / area_f[tgt])
    m0 = float(m_c.sum())
    m1 = float((area_f * h_f).sum())
    res = abs(m1 - m0) / m0 if m0 > 0 else abs(m1)
    return h_f, res


def coarse_stage(ML, H2, case, res, cap):
    """Run the coarse stage; returns (h_coarse or None, info). ``ML`` is minilab, ``H2`` the
    runner module (for ``is_window`` and the IS window length)."""
    from hexworld.cryo import seed_plus as SP

    tic = time.perf_counter()
    gc, bedc, probc = ML.build(case, FACTOR * res)
    n = gc.geom.n
    dt = float(ML.SCEN[case].get("dt", 1.0))
    W = H2.IS["window"] if dt == 1.0 else 500.0
    h = ML.start_state("d0", gc, probc, bedc)
    info = dict(coarse_res_km=FACTOR * res, coarse_cells=int(n), d0_coarse_m3=float(
        (gc.geom.area_m2 * h).sum()))  # fmt: skip
    if not (h > 0).any():
        info.update(status="COARSE_EMPTY", wall_s=time.perf_counter() - tic)
        return None, gc, info
    land, no, ws = np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
    indptr, nbr, _f, _l, _d = SP.adjacency(gc.geom)
    t, prev_ok, h_win, steps = 0.0, False, h.copy(), 0
    t_is = None
    while t < cap - 1e-9:
        h, s_, _u = ML.lie_step(probc, gc, h, dt, land, no, ws)
        steps += s_
        t += dt
        if int(round(t / dt)) % int(round(W / dt)) == 0:
            ok, _m = H2.is_window(gc, probc, h_win, h, indptr, nbr, W)
            h_win = h.copy()
            if ok and prev_ok and t >= 2 * W - 1e-9:
                t_is = t
                break
            prev_ok = ok
    info.update(
        coarse_years=t,
        coarse_steps=steps,
        status="COARSE_QUASI_STEADY" if t_is is not None else "COARSE_BUDGET_STOP",
        wall_s=time.perf_counter() - tic,
    )
    if t_is is None or not (h > 0).any():
        return None, gc, info
    return h, gc, info
