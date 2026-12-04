"""Hex-grid geometry of the wonder catalogue (TZ 6.1.3 §3): neighbours, connected supports,
summit prominence by a descending union-find and isolation. Pure functions on flat arrays,
so they run the same on a generated world and on synthetic fixtures (W02–W04, N01)."""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from .. import hexgrid


def neighbours(width: int, height: int) -> np.ndarray:
    """(n, 6) flat indices of the six neighbours of every hex (-1 outside the grid)."""
    cols = np.arange(width, dtype=np.int64)[None, :]
    rows = np.arange(height, dtype=np.int64)[:, None]
    out = np.full((width * height, 6), -1, dtype=np.int64)
    for d in range(6):
        nc, nr = hexgrid.offset_neighbor(cols, rows, d)
        nc = np.broadcast_to(nc, (height, width))
        nr = np.broadcast_to(nr, (height, width))
        ok = (nc >= 0) & (nc < width) & (nr >= 0) & (nr < height)
        out[:, d] = np.where(ok, nr * width + nc, -1).ravel()
    return out


def components(mask: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Label of the edge-connected component of every hex in ``mask`` (-1 elsewhere).
    Labels are ordered by the smallest member index (stable for the same mask)."""
    mask = np.asarray(mask, bool).ravel()
    n = mask.size
    src, dst = [], []
    for d in range(6):
        b = nb[:, d]
        ok = mask & (b >= 0)
        ok[ok] &= mask[b[ok]]
        s = np.nonzero(ok)[0]
        src.append(s)
        dst.append(b[s])
    s, t = np.concatenate(src), np.concatenate(dst)
    g = coo_matrix((np.ones(s.size, np.int8), (s, t)), shape=(n, n))
    _k, lab = connected_components(g, directed=False)
    out = np.full(n, -1, dtype=np.int64)
    idx = np.nonzero(mask)[0]
    if idx.size == 0:
        return out
    raw = lab[idx]
    # renumber by first appearance (smallest hex index first)
    _u, first = np.unique(raw, return_index=True)
    order = np.argsort(first)
    remap = np.empty(order.size, dtype=np.int64)
    remap[order] = np.arange(order.size)
    out[idx] = remap[np.searchsorted(_u, raw)]
    return out


def groups(labels: np.ndarray) -> list:
    """Member hex arrays of every component label (0..k-1)."""
    lab = np.asarray(labels)
    idx = np.nonzero(lab >= 0)[0]
    if idx.size == 0:
        return []
    order = idx[np.argsort(lab[idx], kind="stable")]
    cuts = np.nonzero(np.diff(lab[order]))[0] + 1
    return np.split(order, cuts)


def prominence(z: np.ndarray, valid: np.ndarray, nb: np.ndarray):
    """Topographic prominence of every local summit on the hex graph.

    Descending union-find [Ф]: hexes are added from the highest down (ties by index, so a
    flat plateau is one summit, W02). When two components meet at hex ``c``, the lower of
    their two peaks gets prominence = z(peak) − z(c): ``c`` is its key col (N01). Peaks
    that never merge (the highest point of an island or of a landmass) keep the
    prominence above the lowest valid hex of their component, which for land is reported
    above the sea-level datum by the caller. Returns ``(peak_hexes, prominence_m,
    key_col_hex)``; key col −1 for a component's highest peak."""
    z = np.asarray(z, float).ravel()
    valid = np.asarray(valid, bool).ravel() & np.isfinite(z)
    n = z.size
    order = np.lexsort((np.arange(n), -z))
    order = order[valid[order]]
    parent = np.full(n, -1, dtype=np.int64)
    peak = np.full(n, -1, dtype=np.int64)  # peak hex of a root
    prom: dict = {}
    col: dict = {}

    def find(a):
        root = a
        while parent[root] != root:
            root = parent[root]
        while parent[a] != root:
            parent[a], a = root, parent[a]
        return root

    for c in order.tolist():
        parent[c] = c
        peak[c] = c
        for b in nb[c]:
            if b < 0 or parent[b] < 0:
                continue
            ra, rb = find(c), find(int(b))
            if ra == rb:
                continue
            pa, pb = peak[ra], peak[rb]
            # the lower peak (ties: larger index loses) dies at this col
            if (z[pa], -pa) >= (z[pb], -pb):
                hi, lo = ra, rb
            else:
                hi, lo = rb, ra
            lp = peak[lo]
            if lp != c:  # a single just-added hex is not a summit
                prom[int(lp)] = float(z[lp] - z[c])
                col[int(lp)] = int(c)
            parent[lo] = hi
    roots = {find(int(i)) for i in order.tolist()}
    for r in roots:
        p = int(peak[r])
        prom.setdefault(p, None)  # resolved by the caller (datum)
        col.setdefault(p, -1)
    peaks = np.array(sorted(prom), dtype=np.int64)
    pr = np.array([np.nan if prom[int(p)] is None else prom[int(p)] for p in peaks])
    kc = np.array([col[int(p)] for p in peaks], dtype=np.int64)
    return peaks, pr, kc


def isolation_km(z: np.ndarray, x: np.ndarray, y: np.ndarray, valid: np.ndarray, peaks):
    """Distance from each peak to the nearest strictly higher valid hex (NaN for the
    highest point of the known area: its isolation is not bounded inside the scope)."""
    from scipy.spatial import cKDTree

    z = np.asarray(z, float).ravel()
    ok = np.asarray(valid, bool).ravel() & np.isfinite(z)
    idx = np.nonzero(ok)[0]
    srt = idx[np.argsort(-z[idx], kind="stable")]
    zs = z[srt]
    out = np.full(len(peaks), np.nan)
    pts = np.c_[np.asarray(x, float).ravel()[srt], np.asarray(y, float).ravel()[srt]]
    # peaks in descending order: the set of higher hexes only grows -> one tree per bucket
    order = np.argsort(-z[np.asarray(peaks)], kind="stable")
    cut_prev, tree = -1, None
    for j in order.tolist():
        p = int(peaks[j])
        k = int(np.searchsorted(-zs, -z[p], side="left"))  # count of strictly higher hexes
        if k == 0:
            continue
        if k != cut_prev:
            tree = cKDTree(pts[:k])
            cut_prev = k
        d, _i = tree.query([float(np.asarray(x).ravel()[p]), float(np.asarray(y).ravel()[p])])
        out[j] = float(d)
    return out


def competition_rank(values, descending: bool = True) -> np.ndarray:
    """Rank with exact ties sharing the rank («1, 2, 2, 4»), NaN unranked (W29)."""
    v = np.asarray(values, float)
    out = np.full(v.size, np.nan)
    ok = np.isfinite(v)
    if not ok.any():
        return out
    vv = -v[ok] if descending else v[ok]
    srt = np.sort(vv)
    out[ok] = np.searchsorted(srt, vv, side="left") + 1
    return out


def midrank_percentile(values) -> np.ndarray:
    """P = (count strictly below + 0.5·count equal) / N [А] (N04)."""
    v = np.asarray(values, float)
    srt = np.sort(v)
    below = np.searchsorted(srt, v, side="left")
    equal = np.searchsorted(srt, v, side="right") - below
    return (below + 0.5 * equal) / v.size
