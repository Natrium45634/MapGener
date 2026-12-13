"""CSE C4a-1: plastic ice-sheet geometry for a known contour (S1, BENCHMARK_PLAN section 2).

A perfectly plastic sheet keeps its basal shear stress at the yield value ``tau``:
``rho g H |grad s| = tau``. On a flat bed this gives ``H(d) = sqrt(2 tau d / (rho g))`` at the
distance ``d`` from the margin. Here the surface is built from the margin inwards by a
Dijkstra sweep in increasing surface elevation on the hex graph with its first and second
rings (6 + 6 neighbours: the second ring at sqrt(3) spacing cuts the anisotropy of the hex
metric). Across an edge of length ``L`` the trapezoid rule
``(s_i - s_j) (H_i + H_j) / 2 = L tau / (rho g)`` is solved for ``s_i`` (exact on a flat bed);
a bed above the root is a nunatak (``H = 0``). Cost O(K log K) in the body cells; no time
stepping, no flow solver.
"""

from __future__ import annotations

import heapq

import numpy as np

RHO_ICE = 917.0
G = 9.81


def second_ring(x, y, nbr):
    """(n, 6) second-ring neighbours at sqrt(3) spacing (-1 where absent)."""
    n = nbr.shape[0]
    d1 = np.full(n, np.nan)
    j = nbr[:, 0]
    ok = j >= 0
    d1[ok] = np.hypot(x[j[ok]] - x[ok], y[j[ok]] - y[ok])
    spacing = float(np.nanmedian(d1))
    target = np.sqrt(3.0) * spacing
    out = -np.ones((n, 6), dtype=np.int64)
    for i in range(n):
        cand = set()
        for a in nbr[i]:
            if a < 0:
                continue
            for b in nbr[a]:
                if b >= 0 and b != i:
                    cand.add(int(b))
        cand -= set(int(a) for a in nbr[i] if a >= 0)
        k = 0
        for b in sorted(cand):
            d = np.hypot(x[b] - x[i], y[b] - y[i])
            if abs(d - target) < 0.05 * spacing and k < 6:
                out[i, k] = b
                k += 1
    return out, spacing


def plastic_surface(x, y, nbr, ring2, body, bed, tau_pa, spacing):
    """Surface ``s`` and covered thickness ``H`` (m) of a plastic body on the known contour.

    ``body`` (n,) bool cells of the body; ``bed`` (n,) bed under the body (m). Cells outside
    the body get NaN surface and zero thickness. Margin cells (a neighbour outside the body
    or outside the grid) start at ``H0 = sqrt(2 tau (spacing/2) / (rho g))``.
    """
    n = body.size
    c = tau_pa / (RHO_ICE * G)  # m
    s = np.full(n, np.inf)
    done = np.zeros(n, bool)
    margin = body & ((nbr < 0).any(axis=1) | ~np.where(nbr >= 0, body[nbr], False).all(axis=1))
    h0 = np.sqrt(2.0 * c * 0.5 * spacing)
    heap = []
    for i in np.nonzero(margin)[0]:
        s[i] = bed[i] + h0
        heap.append((s[i], int(i)))
    heapq.heapify(heap)
    nb_all = np.concatenate([nbr, ring2], axis=1)
    while heap:
        sj, j = heapq.heappop(heap)
        if done[j] or sj > s[j]:
            continue
        done[j] = True
        hj = s[j] - bed[j]
        for i in nb_all[j]:
            if i < 0 or done[i] or not body[i]:
                continue
            L = np.hypot(x[i] - x[j], y[i] - y[j])
            # (u - s_j) (u - bed_i + H_j) = 2 c L, larger root
            b = hj - bed[i] - sj
            cc = -sj * (hj - bed[i]) - 2.0 * c * L
            u = 0.5 * (-b + np.sqrt(max(b * b - 4.0 * cc, 0.0)))
            u = max(u, bed[i])  # the larger root exceeds s_j; a higher bed is a nunatak
            if u < s[i]:
                s[i] = u
                heapq.heappush(heap, (u, int(i)))
    H = np.where(body, np.maximum(s - bed, 0.0), 0.0)
    s = np.where(body, s, np.nan)
    return s, H
