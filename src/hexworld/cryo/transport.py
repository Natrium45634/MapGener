"""Conservative finite-volume shallow-ice transport on the hex graph (CRYO-02, D2).

Control volume of a cell ``a`` (area ``A_a``), dense ice volume ``V_a = A_a h_a`` (``h`` the
cell-mean thickness)::

    V_a' = V_a - dt * sum_b Q_ab,     Q_ab = k_ab (s_a - s_b),   Q_ba = -Q_ab

``s = z_b + H_body`` is the physical ice surface: ``H_body = h / f`` the thickness on the
body support (``f`` the body fraction of the cell, lagged), ``z_b`` the mean bed under the
body. ``k = D w / l`` with the SIA diffusivity ``D = Gamma H_up^(n+2) (|grad s|^2 +
eps^2)^((n-1)/2)`` of the upstream body, the face ``w`` scaled by the upstream body fraction
(ice crosses the part of the face it occupies) and the physical centre distance ``l``.

* backward Euler in ``h`` with ``k`` and ``f`` lagged, under-relaxed Picard iterations;
* every edge flux is booked once with a sign (``edge_ledger``): what leaves a donor enters
  its receiver, the total volume changes only by the fluxes into receivers outside the land
  system;
* receivers: any land cell (a warm valley gets a tongue, the ice then melts there by the
  balance - no climate mask deletes it); a sea cell takes the ice as **calving into the
  sea**, a lake cell as **calving into the lake** (separate reservoirs, the ice is not
  deleted); an edge to outside a regional window does not exist (closed, no flux);
* a margin over-drained by the lagged coefficients is corrected by **scaling the donor's
  outgoing edge fluxes** (the receivers get less), so the ledger stays antisymmetric; a
  round-off remainder is reported as ``clamp_correction_m3``.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.linalg import spsolve

from .smb import RHO_ICE

G = 9.81
GLEN_A_YR = 1.0e-16
GLEN_N = 3
SLOPE_EPS = 3.0e-4
F_FLOOR = 0.02  # body fraction assumed for an ice-free receiver (surface of a new tongue)


def glen_gamma(a_yr=GLEN_A_YR, n=GLEN_N):
    return 2.0 * a_yr / (n + 2) * (RHO_ICE * G) ** n


def step(
    geom, h, f_of, zb_of, land, ocean, lake, water_surface, dt, picard=6, a_yr=GLEN_A_YR, n=GLEN_N
):
    """One implicit transport step. ``h`` (n,) m cell-mean dense ice.

    ``f_of(h) -> (n,)`` body fraction of the cell, ``zb_of(h) -> (n,)`` mean bed under the
    body (m, sea level datum); ``land`` (n,) cells that can hold grounded ice; ``ocean`` /
    ``lake`` receivers; ``water_surface`` (n,) their surface (m). Returns ``(h', info)`` with
    the edge ledger (indices into ``geom.i/j`` and signed volumes, m3 over the step), the
    calving into the sea / lakes per cell (m3) and the corrections.
    """
    h = np.asarray(h, dtype=np.float64)
    nn = h.size
    A = geom.area_m2
    gi, gj = geom.i, geom.j
    has = (h > 0) & land
    info = {
        "edges": np.zeros(0, dtype=np.int64),
        "q_m3": np.zeros(0),
        "calving_sea_m3": np.zeros(nn),
        "calving_lake_m3": np.zeros(nn),
        "clamp_correction_m3": 0.0,
        "converged": False,
        "picard_change_m": 0.0,
        "limited_donors": 0,
        "iterations": 0,
    }
    if not has.any() or dt <= 0:
        return h.copy(), info
    # unknowns: ice cells and the land ring around them; receivers: water next to them
    ring = np.zeros(nn, dtype=bool)
    ring[gj[has[gi]]] = True
    ring[gi[has[gj]]] = True
    act = (has | ring) & land
    water = ocean | lake
    use = (act[gi] & (act[gj] | water[gj])) | (act[gj] & (act[gi] | water[gi]))
    e = np.nonzero(use)[0]
    ea, eb = gi[e], gj[e]
    L, W = geom.length_m[e], geom.face_m[e]
    idx = -np.ones(nn, dtype=np.int64)
    m = int(act.sum())
    idx[act] = np.arange(m)
    gam = glen_gamma(a_yr, n)
    ws = np.asarray(water_surface, dtype=np.float64)
    h_it = h.copy()
    k = np.zeros(e.size)
    fe = np.ones(nn)
    zb = np.zeros(nn)
    sol_h = h.copy()
    for it in range(max(1, picard)):
        fe = np.clip(np.asarray(f_of(h_it), dtype=np.float64), F_FLOOR, 1.0)
        zb = np.asarray(zb_of(h_it), dtype=np.float64)
        s = np.where(water, ws, zb + h_it / fe)
        sa, sb = s[ea], s[eb]
        up_a = sa >= sb
        up = np.where(up_a, ea, eb)
        H_up = np.where(water[up], 0.0, h_it[up] / fe[up])
        grad = (sb - sa) / L
        d = gam * H_up ** (n + 2) * (grad * grad + SLOPE_EPS**2) ** ((n - 1) / 2.0)
        k = d * W * fe[up] / L  # m2/yr
        # matrix of the unknowns: A h' + dt sum k (s'_a - s'_b) = A h
        rows, cols, vals = [], [], []
        rhs = A[act] * h[act]
        for p, q in ((ea, eb), (eb, ea)):
            ok = act[p]
            ip = idx[p[ok]]
            kk = k[ok] * dt
            rows.append(ip)
            cols.append(ip)
            vals.append(kk / fe[p[ok]])
            qa = act[q[ok]]
            rows.append(ip[qa])
            cols.append(idx[q[ok][qa]])
            vals.append(-kk[qa] / fe[q[ok][qa]])
            # known parts: the beds, and the water surface of a receiver
            known = zb[p[ok]] - np.where(qa, zb[q[ok]], ws[q[ok]])
            np.add.at(rhs, ip, -kk * known)
        diag = coo_matrix((A[act], (np.arange(m), np.arange(m))), shape=(m, m))
        mat = (
            diag
            + coo_matrix(
                (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m)
            )
        ).tocsc()
        x = spsolve(mat, rhs)
        new = h.copy()
        new[act] = x
        prev = h_it
        h_it = new if it == 0 else 0.5 * (new + prev)
        sol_h = new
        info["iterations"] = it + 1
        change = float(np.abs(new[act] - prev[act]).max())
        info["picard_change_m"] = change
        if it and change < max(0.05, 1e-3 * float(new[act].max())):
            info["converged"] = True
            break
    # edge fluxes of the solved system (same k, fe, zb): exactly what the matrix moved
    s_new = np.where(water, ws, zb + sol_h / fe)
    q = k * (s_new[ea] - s_new[eb]) * dt  # m3 over the step, + from a to b
    # a water receiver holds no ice: it can never be a donor (the lagged upstream of a
    # coastal cell whose bed lies below the water surface can flip the sign of the solved
    # flux; without this the water cell would give ice it does not have)
    q = np.where(water[eb], np.maximum(q, 0.0), q)
    q = np.where(water[ea], np.minimum(q, 0.0), q)
    # positivity: scale the outgoing fluxes of over-drained donors (receivers get less)
    for _ in range(30):
        vol = A * h
        out = np.zeros(nn)
        inn = np.zeros(nn)
        np.add.at(out, ea, np.maximum(q, 0.0))
        np.add.at(out, eb, np.maximum(-q, 0.0))
        np.add.at(inn, eb, np.maximum(q, 0.0))
        np.add.at(inn, ea, np.maximum(-q, 0.0))
        v_new = vol - out + inn
        neg = (v_new < -1e-9 * np.maximum(vol, 1.0)) & act & (out > 0)
        if not neg.any():
            break
        info["limited_donors"] += int(neg.sum())
        r = np.ones(nn)
        r[neg] = np.clip((vol[neg] + inn[neg]) / out[neg], 0.0, 1.0)
        q = np.where(q > 0, q * r[ea], q * r[eb])
    vol = A * h
    dv = np.zeros(nn)
    np.add.at(dv, ea, -q)
    np.add.at(dv, eb, q)
    v_new = vol + dv
    # what entered water cells left the land system as calving
    calv = np.where(water, np.maximum(v_new, 0.0), 0.0)
    info["calving_sea_m3"] = np.where(ocean, calv, 0.0)
    info["calving_lake_m3"] = np.where(lake & ~ocean, calv, 0.0)
    v_land = np.where(water, 0.0, v_new)
    clamp = float(-np.minimum(v_land, 0.0).sum())
    info["clamp_correction_m3"] = clamp
    v_land = np.maximum(v_land, 0.0)
    info["edges"] = e
    info["q_m3"] = q
    return v_land / A, info
