"""Exact region geometry (GM-10): hex sides between different regions, chained into
polylines for drawing and export. The authoritative region is the set of hex ids; the
lines follow hex sides exactly (real hex steps, no smoothing, no sub-hex coastline).
"""

from __future__ import annotations

import numpy as np

from .. import hexgrid


def side_segments(res, level: int, internal_only: bool = True):
    """Every side between two hexes of different regions of ``level`` exactly once:
    ``(starts (k, 2), ends (k, 2), rid_a, rid_b)``. With ``internal_only`` sides to the sea,
    lakes and the window rim are left out (the coast has its own overlay)."""
    g = res._graph
    rid = res.region_id[level].ravel()
    half = 0.5 * g.spacing_km / np.sqrt(3.0)
    st, en, ra, rb = [], [], [], []
    for d in hexgrid.HALF_DIRECTIONS:
        j = g.nb[:, d]
        ok = (rid > 0) & (j >= 0)
        other = np.where(j >= 0, rid[np.maximum(j, 0)], 0)
        b = ok & (other != rid)
        if internal_only:
            b &= other > 0
        c = np.flatnonzero(b)
        ux, uy = g.dirs[d]
        mx = g.x[c] + ux * 0.5 * g.spacing_km
        my = g.y[c] + uy * 0.5 * g.spacing_km
        px, py = -uy * half, ux * half
        st.append(np.column_stack([mx - px, my - py]))
        en.append(np.column_stack([mx + px, my + py]))
        ra.append(rid[c])
        rb.append(other[c])
    return (np.concatenate(st), np.concatenate(en), np.concatenate(ra), np.concatenate(rb))


def chain(starts, ends, tol_km=1e-3):
    """Join segments sharing end points into polylines: list of (xs, ys)."""
    if len(starts) == 0:
        return []
    q = 1.0 / tol_km
    ka = [tuple(v) for v in np.rint(starts * q).astype(np.int64).tolist()]
    kb = [tuple(v) for v in np.rint(ends * q).astype(np.int64).tolist()]
    adj: dict = {}
    for i, (a, b) in enumerate(zip(ka, kb, strict=True)):
        adj.setdefault(a, []).append(i)
        adj.setdefault(b, []).append(i)
    used = np.zeros(len(ka), bool)
    pts = {}
    for i, (a, b) in enumerate(zip(ka, kb, strict=True)):
        pts[a] = starts[i]
        pts[b] = ends[i]
    lines = []

    def walk(v0, e0):
        path = [v0]
        v, e = v0, e0
        while True:
            used[e] = True
            v = kb[e] if ka[e] == v else ka[e]
            path.append(v)
            nxt = [k for k in adj[v] if not used[k]]
            if len(adj[v]) != 2 or not nxt:
                break
            e = nxt[0]
        xy = np.array([pts[p] for p in path])
        lines.append((xy[:, 0], xy[:, 1]))

    # open chains start at junctions / ends (degree != 2), then the remaining rings
    for v, es in adj.items():
        if len(es) != 2:
            for e in es:
                if not used[e]:
                    walk(v, e)
    for e in range(len(ka)):
        if not used[e]:
            walk(ka[e], e)
    return lines


def boundary_lines(res, level: int):
    """Cached polylines of all internal region borders of ``level``."""
    cache = res._edges.setdefault("lines", {})
    if level not in cache:
        st, en, _a, _b = side_segments(res, level)
        cache[level] = chain(st, en)
    return cache[level]


def region_lines(res, rid: int):
    """Polylines of the full outline of one region (land, coast and lake sides; window-rim
    sides stay open), chained from the cached boundary-edge index."""
    st, en = res.outline(rid)
    return chain(st, en)
