"""Geometry validation and levels of detail of the river lines (TZ 6.1.2 T46, T51).

* :func:`validate_crossings` — two different reaches may meet only at a shared node
  (junction / crossing point). A proper intersection of their lines anywhere else is a
  geometry error: both reaches fall back to the *raw* path through the hex centres, which
  on a D6 tree never crosses another (two centre segments of adjacent hexes cannot cross),
  and the reason is recorded.
* :func:`simplify` — Douglas–Peucker with the anchors fixed: the first and last point of a
  line (sources, junctions, shore crossings) are never moved or dropped, and the simplified
  line stays within ``tol`` of the original (error bound). Levels of detail are a pure
  display hierarchy: every reach is kept at every level (major rivers never vanish), the
  world geometry is unchanged.
"""

from __future__ import annotations

import numpy as np

#: tolerances of the display levels as fractions of the hex spacing [К]
LOD_FRACTIONS = (0.04, 0.12, 0.35)


def simplify(xs, ys, tol: float):
    """Indices kept by Douglas–Peucker (first and last always kept)."""
    xl = np.asarray(xs, dtype=np.float64).tolist()
    yl = np.asarray(ys, dtype=np.float64).tolist()
    n = len(xl)
    if n <= 2 or tol <= 0:
        return np.arange(n)
    keep = [False] * n
    keep[0] = keep[-1] = True
    stack = [(0, n - 1)]
    tol2 = tol * tol
    while stack:
        a, b = stack.pop()
        if b <= a + 1:
            continue
        ax, ay = xl[a], yl[a]
        dx, dy = xl[b] - ax, yl[b] - ay
        ll = dx * dx + dy * dy
        best, bi = -1.0, -1
        for i in range(a + 1, b):
            px, py = xl[i] - ax, yl[i] - ay
            if ll < 1e-18:
                d2 = px * px + py * py
            else:
                t = (px * dx + py * dy) / ll
                t = 0.0 if t < 0.0 else 1.0 if t > 1.0 else t
                ex, ey = px - t * dx, py - t * dy
                d2 = ex * ex + ey * ey
            if d2 > best:
                best, bi = d2, i
        if best > tol2:
            keep[bi] = True
            stack.append((a, bi))
            stack.append((bi, b))
    return np.nonzero(keep)[0]


def max_deviation(xs, ys, kept) -> float:
    """Largest distance of an original point from the simplified line (error bound)."""
    xs = np.asarray(xs, dtype=np.float64)
    ys = np.asarray(ys, dtype=np.float64)
    worst = 0.0
    for a, b in zip(kept[:-1].tolist(), kept[1:].tolist(), strict=True):
        if b <= a + 1:
            continue
        ax, ay, bx, by = xs[a], ys[a], xs[b], ys[b]
        px, py = xs[a + 1 : b], ys[a + 1 : b]
        dx, dy = bx - ax, by - ay
        ll = max(dx * dx + dy * dy, 1e-18)
        t = np.clip(((px - ax) * dx + (py - ay) * dy) / ll, 0.0, 1.0)
        worst = max(worst, float(np.hypot(ax + t * dx - px, ay + t * dy - py).max()))
    return worst


def build_lod(hg, spacing_km: float) -> list[float]:
    """``rec["lod"]``: ``[(tol_km, xs, ys), ...]`` for every reach and delta branch."""
    tols = [f * spacing_km for f in LOD_FRACTIONS]

    def levels(xs, ys):
        # cascaded: level k simplifies level k-1 with the remaining tolerance, so the
        # deviation from the full line stays within tol_k (triangle inequality)
        out = []
        cx, cy, prev = np.asarray(xs), np.asarray(ys), 0.0
        for t in tols:
            k = simplify(cx, cy, t - prev)
            cx, cy, prev = cx[k], cy[k], t
            out.append((t, cx, cy))
        return out

    for rec in hg.reaches:
        if rec.get("xs") is not None and len(rec["xs"]) >= 2:
            rec["lod"] = levels(rec["xs"], rec["ys"])
    for r in hg.rivers:
        for br in (r.get("delta") or {}).get("branches", []):
            br["lod"] = levels(br["xs"], br["ys"])
    return tols


# -- crossings ------------------------------------------------------------------------------
def _segments(hg):
    parts = []
    for r, rec in enumerate(hg.reaches):
        xs, ys = rec.get("xs"), rec.get("ys")
        if xs is None or len(xs) < 2:
            continue
        xs, ys = np.asarray(xs, dtype=np.float64), np.asarray(ys, dtype=np.float64)
        parts.append(np.column_stack([xs[:-1], ys[:-1], xs[1:], ys[1:], np.full(xs.size - 1, r)]))
    return np.concatenate(parts) if parts else np.zeros((0, 5))


def find_crossings(seg, cell_km: float, eps: float = 1e-12) -> list[tuple[int, int]]:
    """Pairs of reaches whose lines properly intersect (not at a shared vertex).

    Vectorised: segments go into a uniform grid (cell ``cell_km``), candidate pairs are the
    segments of different reaches sharing a grid cell, then an exact orientation test."""
    m = seg.shape[0]
    if m < 2:
        return []
    x0, y0, x1, y1 = seg[:, 0], seg[:, 1], seg[:, 2], seg[:, 3]
    gx0 = np.floor(np.minimum(x0, x1) / cell_km).astype(np.int64)
    gx1 = np.floor(np.maximum(x0, x1) / cell_km).astype(np.int64)
    gy0 = np.floor(np.minimum(y0, y1) / cell_km).astype(np.int64)
    gy1 = np.floor(np.maximum(y0, y1) / cell_km).astype(np.int64)
    span = int(max((gx1 - gx0).max(), (gy1 - gy0).max())) + 1
    ids, keys = [], []
    for ox in range(span):
        for oy in range(span):
            ok = (gx0 + ox <= gx1) & (gy0 + oy <= gy1)
            sel = np.nonzero(ok)[0]
            ids.append(sel)
            keys.append((gx0[sel] + ox) * 4_000_003 + (gy0[sel] + oy))
    ids = np.concatenate(ids)
    keys = np.concatenate(keys)
    order = np.lexsort((ids, keys))
    ids, keys = ids[order], keys[order]
    brk = np.r_[True, keys[1:] != keys[:-1]]
    gstart = np.nonzero(brk)[0]
    gsize = np.diff(np.r_[gstart, ids.size])
    grp = np.repeat(np.arange(gstart.size), gsize)
    pos = np.arange(ids.size) - gstart[grp]
    partners = gsize[grp] - pos - 1
    total = int(partners.sum())
    if total == 0:
        return []
    a_e = np.repeat(np.arange(ids.size), partners)
    off = np.arange(total) - np.repeat(np.cumsum(partners) - partners, partners) + 1
    b_e = a_e + off
    i, j = ids[a_e], ids[b_e]
    reach = seg[:, 4].astype(np.int64)
    diff = reach[i] != reach[j]
    i, j = i[diff], j[diff]
    if i.size == 0:
        return []
    lo, hi = np.minimum(i, j), np.maximum(i, j)
    pair = np.unique(lo * m + hi)
    i, j = pair // m, pair % m
    ax, ay, bx, by = x0[i], y0[i], x1[i], y1[i]
    cx, cy, dx, dy = x0[j], y0[j], x1[j], y1[j]

    def orient(px, py, qx, qy, rx, ry):
        return (qx - px) * (ry - py) - (qy - py) * (rx - px)

    o1 = orient(ax, ay, bx, by, cx, cy)
    o2 = orient(ax, ay, bx, by, dx, dy)
    o3 = orient(cx, cy, dx, dy, ax, ay)
    o4 = orient(cx, cy, dx, dy, bx, by)
    cross = (o1 * o2 < -eps) & (o3 * o4 < -eps)
    ra, rb = reach[i[cross]], reach[j[cross]]
    return sorted({(int(min(a, b)), int(max(a, b))) for a, b in zip(ra, rb, strict=True)})


def validate_crossings(hg, layout) -> dict:
    """Reject crossings without a node; offending reaches use the raw centre path."""
    seg = _segments(hg)
    pairs = find_crossings(seg, max(0.5 * layout.spacing_km, 1e-6)) if seg.size else []
    hx, hy = layout.centers()
    cx, cy = hx.ravel(), hy.ravel()
    fallback = sorted({r for p in pairs for r in p})
    for r in fallback:
        rec = hg.reaches[r]
        cells = hg.reach_cells_of(r)
        xs = np.r_[rec["xs"][0], cx[cells], rec["xs"][-1]]
        ys = np.r_[rec["ys"][0], cy[cells], rec["ys"][-1]]
        keep = np.r_[True, np.hypot(np.diff(xs), np.diff(ys)) > 1e-9]
        rec["xs"], rec["ys"] = xs[keep], ys[keep]
        rec["geometry_quality"] = "raw_fallback"
        rec["geometry_reason"] = "crossing without a node"
    report = {"crossings": len(pairs), "raw_fallback_reaches": len(fallback)}
    hg.quality["geometry_validation"] = report
    return report
