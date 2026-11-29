"""Multi-scale relief diagnostics of TZ 6.1.1 §7 on the flat-top odd-q hex grid.

Everything is measured in physical units: window radii in km (the set of hex offsets
whose centres lie within the radius, built per column parity), heights in metres, slopes
in degrees from a least-squares plane through the hex and its six neighbours (physical
centre positions, not index differences). Quantiles are the deterministic weighted
inverse CDF of ``REFERENCE/check_numeric.py``: the smallest value whose cumulative weight
reaches ``q`` of the total (all hexes have equal area on the plane grid, so the weights are
equal and the rule reduces to the ``ceil(q k)``-th sorted value).

A window is *valid* only when its radius is at least ``min_ratio`` centre intervals and it
holds at least ``min_samples`` valid land samples (§7.1, N19); otherwise the value is NaN
(unavailable), never zero. Windows that leave the grid lose samples and are flagged by
their coverage, not padded.

Large windows are sampled on a regular sub-lattice of offsets (equal area per sample), so
the 500-km window at 25 km spacing costs ~150 samples per hex instead of ~1450; the sample
count and stride are reported.
"""

from __future__ import annotations

import math

import numpy as np

from .. import hexgrid

#: engineering triggers of §7.1 [К] (CONFIG/relief_profiles.json "diagnostics")
FLAT_R150_M = 30.0
FLAT_SLOPE_DEG = 0.15
NEAR_CONSTANT_M = 1.0
RADII_KM = (50.0, 150.0, 500.0)
MIN_SAMPLES = 7
MIN_RATIO = 2.0
MAX_OFFSETS = 160


def weighted_quantile(values, weights, q):
    """Inverse CDF: smallest value whose cumulative weight >= q * total (N12, N24)."""
    v = np.asarray(values, dtype=np.float64).ravel()
    w = np.asarray(weights, dtype=np.float64).ravel()
    ok = np.isfinite(v) & (w > 0)
    if not ok.any():
        return float("nan")
    order = np.argsort(v[ok], kind="stable")
    vs, ws = v[ok][order], w[ok][order]
    cum = np.cumsum(ws)
    k = int(np.searchsorted(cum, q * cum[-1] - 1e-12 * cum[-1], side="left"))
    return float(vs[min(k, vs.size - 1)])


def relative_reduction(before_km2, after_km2):
    """``1 - after / before``; None (N/A) when there was nothing to reduce (N14)."""
    if before_km2 <= 0:
        return None
    return 1.0 - after_km2 / before_km2


def equivalent_diameter_km(area_km2):
    """Diameter of the disc of the same area, ``sqrt(4 A / pi)`` (N16)."""
    return math.sqrt(4.0 * area_km2 / math.pi)


def resolvable(radius_km, spacing_km, valid_samples, min_ratio=MIN_RATIO,
               min_samples=MIN_SAMPLES):  # fmt: skip
    """Whether a window of ``radius_km`` can be measured on a grid of ``spacing_km`` (N19)."""
    return radius_km >= min_ratio * spacing_km and valid_samples >= min_samples


def hex_offsets(layout, radius_km: float, max_offsets: int = MAX_OFFSETS):
    """Offsets ``(dc, dr_even, dr_odd)`` of the hexes within ``radius_km`` of a centre.

    The row offset of a column step depends on the parity of the source column (odd-q), so
    two row offsets are returned. Returns ``(dc, dr_even, dr_odd, stride)``."""
    s = layout.spacing_km
    r = layout.radius
    reach_c = int(math.ceil(radius_km / (1.5 * r))) + 1
    reach_r = int(math.ceil(radius_km / s)) + 1
    # the set of physical displacements is the same from every centre; it is built from an
    # even column, and the row offset from an odd column follows from odd-q parity
    rows = []
    for dc in range(-reach_c, reach_c + 1):
        for dr in range(-reach_r, reach_r + 1):
            x = 1.5 * r * dc
            y = s * (dr + 0.5 * (dc & 1))
            if x * x + y * y <= radius_km * radius_km + 1e-9:
                rows.append((dc, dr))
    stride = 1
    if len(rows) > max_offsets:
        # a sub-lattice of columns and rows: equal area per sample
        stride = int(math.ceil(math.sqrt(len(rows) / max_offsets)))
        rows = [t for t in rows if t[0] % stride == 0 and t[1] % stride == 0]
    dc = np.array([t[0] for t in rows], dtype=np.int64)
    dr_e = np.array([t[1] for t in rows], dtype=np.int64)
    dr_o = dr_e + (dc & 1)
    return (dc, dr_e), (dc, dr_o), stride


def _gather(field, valid, layout, offsets_even, offsets_odd, wrap_x=False):
    """(K, N) samples of ``field`` at the window offsets, NaN where invalid / outside."""
    h, w = layout.height, layout.width
    z = np.where(valid, field, np.nan).astype(np.float32).reshape(h, w)
    cols = np.arange(w, dtype=np.int64)
    rows = np.arange(h, dtype=np.int64)
    out = []
    for parity, (dcs, drs) in ((0, offsets_even), (1, offsets_odd)):
        src_c = cols[cols % 2 == parity]
        for dc, dr in zip(dcs, drs, strict=True):
            tc = src_c + dc
            if wrap_x:
                tc = tc % w
                okc = np.ones(tc.size, dtype=bool)
            else:
                okc = (tc >= 0) & (tc < w)
            tr = rows + dr
            okr = (tr >= 0) & (tr < h)
            block = np.full((h, src_c.size), np.nan, dtype=np.float32)
            sub = z[np.clip(tr, 0, h - 1)][:, np.clip(tc, 0, w - 1)]
            block[:] = np.where(okr[:, None] & okc[None, :], sub, np.nan)
            out.append((parity, block))
    k = len(offsets_even[0])
    res = np.full((k, h, w), np.nan, dtype=np.float32)
    ie = io = 0
    for parity, block in out:
        if parity == 0:
            res[ie][:, 0::2] = block
            ie += 1
        else:
            res[io][:, 1::2] = block
            io += 1
    return res.reshape(k, h * w)


def _sorted_quantile(sorted_stack, count, q):
    """Inverse-CDF quantile of each column of a NaN-last sorted stack (equal weights)."""
    k = np.clip(np.ceil(q * count).astype(np.int64) - 1, 0, None)
    k = np.minimum(k, np.maximum(count - 1, 0))
    col = np.arange(sorted_stack.shape[1])
    return sorted_stack[k, col]


def window_relief(field, valid, layout, radius_km, wrap_x=False, min_samples=MIN_SAMPLES):
    """Robust local relief ``R_r = P95 - P05`` and ``Rmax_r`` over the physical window.

    Returns a dict with ``R`` and ``Rmax`` (NaN where unavailable), ``count`` (valid samples),
    ``coverage`` (valid / offsets), ``resolvable`` and the sampling ``stride``."""
    n = layout.width * layout.height
    resolvable = radius_km >= MIN_RATIO * layout.spacing_km
    nan = np.full(n, np.nan)
    if not resolvable:
        return {
            "R": nan,
            "Rmax": nan.copy(),
            "count": np.zeros(n, np.int32),
            "coverage": np.zeros(n),
            "resolvable": False,
            "stride": 0,
            "samples": 0,
        }
    e, o, stride = hex_offsets(layout, radius_km)
    st = _gather(np.asarray(field, np.float64).ravel(), np.asarray(valid).ravel(), layout, e, o,
                 wrap_x)  # fmt: skip
    count = np.sum(np.isfinite(st), axis=0).astype(np.int32)
    st.sort(axis=0)  # NaN sorts last
    p05 = _sorted_quantile(st, count, 0.05)
    p95 = _sorted_quantile(st, count, 0.95)
    lo = st[0]
    hi = _sorted_quantile(st, count, 1.0)
    ok = (count >= min_samples) & np.asarray(valid).ravel()
    R = np.where(ok, p95 - p05, np.nan).astype(np.float64)
    Rmax = np.where(ok, hi - lo, np.nan).astype(np.float64)
    return {"R": R, "Rmax": Rmax, "count": count, "coverage": count / max(len(e[0]), 1),
            "resolvable": True, "stride": stride, "samples": len(e[0])}  # fmt: skip


def neighbour_table(layout):
    """(N, 6) flat neighbour indices, -1 outside the grid."""
    from ..stages.raster import neighbor_index

    cols = []
    for d in range(6):
        nb, ok = neighbor_index(layout, d)
        cols.append(np.where(ok.ravel(), nb.ravel(), -1))
    return np.stack(cols, axis=1).astype(np.int64)


def plane_slope_deg(field, valid, layout, nbr=None):
    """Slope of the least-squares plane through each hex and its valid neighbours (deg).

    Positions are the physical hex centres (km → m); hexes with fewer than 3 valid
    neighbours, or a degenerate (collinear) set, are NaN (N10)."""
    if nbr is None:
        nbr = neighbour_table(layout)
    z = np.asarray(field, np.float64).ravel()
    ok = np.asarray(valid).ravel()
    hx, hy = layout.centers()
    x = hx.ravel() * 1000.0
    y = hy.ravel() * 1000.0
    n = z.size
    sxx = np.zeros(n)
    sxy = np.zeros(n)
    syy = np.zeros(n)
    sxz = np.zeros(n)
    syz = np.zeros(n)
    cnt = np.zeros(n, dtype=np.int32)
    for d in range(6):
        j = nbr[:, d]
        good = ok & (j >= 0)
        jj = np.where(good, j, 0)
        good &= ok[jj]
        dx = np.where(good, x[jj] - x, 0.0)
        dy = np.where(good, y[jj] - y, 0.0)
        dz = np.where(good, z[jj] - z, 0.0)
        sxx += dx * dx
        sxy += dx * dy
        syy += dy * dy
        sxz += dx * dz
        syz += dy * dz
        cnt += good
    det = sxx * syy - sxy * sxy
    scale = np.maximum(sxx * syy, 1e-30)
    fine = ok & (cnt >= 3) & (det > 1e-6 * scale)
    detc = np.where(fine, det, 1.0)
    p = (syy * sxz - sxy * syz) / detc
    q = (sxx * syz - sxy * sxz) / detc
    return np.where(fine, np.degrees(np.arctan(np.hypot(p, q))), np.nan)


def components(mask, layout, nbr=None):
    """6-connected components of ``mask`` (no corner, sea or nodata links).

    Returns ``(labels, sizes)``; labels are -1 outside the mask, components are numbered
    by their smallest flat index (deterministic)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if nbr is None:
        nbr = neighbour_table(layout)
    m = np.asarray(mask).ravel().astype(bool)
    n = m.size
    src_all, dst_all = [], []
    for d in range(len(hexgrid.HALF_DIRECTIONS)):
        j = nbr[:, hexgrid.HALF_DIRECTIONS[d]]
        good = m & (j >= 0)
        good[good] &= m[j[good]]
        s = np.nonzero(good)[0]
        src_all.append(s)
        dst_all.append(j[s])
    src = np.concatenate(src_all)
    dst = np.concatenate(dst_all)
    g = coo_matrix((np.ones(src.size, np.int8), (src, dst)), shape=(n, n))
    _c, lab = connected_components(g, directed=False)
    lab = np.where(m, lab, -1)
    if not m.any():
        return lab, np.zeros(0, dtype=np.int64)
    # renumber by first appearance
    idx = np.nonzero(m)[0]
    _u, first = np.unique(lab[idx], return_index=True)
    order = np.argsort(idx[first])
    remap = np.full(lab.max() + 1, -1, dtype=np.int64)
    remap[_u[order]] = np.arange(_u.size)
    lab = np.where(m, remap[np.maximum(lab, 0)], -1)
    sizes = np.bincount(lab[idx], minlength=_u.size)
    return lab, sizes


def distance_to(mask_from, layout, wrap_x=False):
    """Physical distance (km) from every hex centre to the nearest hex of ``mask_from``
    (inf when the mask is empty)."""
    from scipy.spatial import cKDTree

    hx, hy = layout.centers()
    pts = np.column_stack([hx.ravel(), hy.ravel()])
    src = pts[np.asarray(mask_from).ravel()]
    if src.size == 0:
        return np.full(pts.shape[0], np.inf)
    if wrap_x:
        period = 1.5 * layout.radius * layout.width
        src = np.vstack([src, src + [period, 0.0], src - [period, 0.0]])
    d, _i = cKDTree(src).query(pts, k=1)
    return d


def flat_diagnostics(elev, land, layout, active_boundary=None, wrap_x=False, explained=None):
    """Flat candidates, their 6-connected components and interior statistics (§7.1).

    ``active_boundary``: bool mask of hexes in the current plate interaction zone; the
    interior is land with ``d_boundary >= max(2 d, 200 km)``. ``explained``: optional bool
    mask of hexes whose flatness has a credible process (sediment basin fill, floodplain,
    ice surface, lake...). Returns a dict of arrays and a JSON-able summary."""
    z = np.asarray(elev, np.float64).ravel()
    land = np.asarray(land).ravel().astype(bool)
    nbr = neighbour_table(layout)
    area = layout.hex_area_km2
    out = {}
    windows = {}
    for r in RADII_KM:
        windows[r] = window_relief(z, land, layout, r, wrap_x)
        out[f"R{int(r)}_m"] = windows[r]["R"]
    slope = plane_slope_deg(z, land, layout, nbr)
    out["slope_deg"] = slope
    w150 = windows[150.0]
    if w150["resolvable"]:
        # median local slope over the 150 km window
        e, o, _s = hex_offsets(layout, 150.0)
        st = _gather(np.nan_to_num(slope, nan=np.nan), land & np.isfinite(slope), layout, e, o,
                     wrap_x)  # fmt: skip
        cnt = np.sum(np.isfinite(st), axis=0)
        st.sort(axis=0)
        med = np.where(cnt >= MIN_SAMPLES, _sorted_quantile(st, cnt, 0.5), np.nan)
        del st
    else:
        med = slope
    out["slope_med150_deg"] = med
    R150 = w150["R"]
    flat = (
        land
        & np.isfinite(R150)
        & (R150 <= FLAT_R150_M)
        & np.isfinite(med)
        & (med <= FLAT_SLOPE_DEG)
    )
    out["flat_candidate"] = flat
    near_const = land & np.isfinite(R150) & (windows[150.0]["Rmax"] <= NEAR_CONSTANT_M)
    out["near_constant"] = near_const
    if active_boundary is not None and np.asarray(active_boundary).any():
        d_b = distance_to(active_boundary, layout, wrap_x)
    else:
        d_b = np.full(z.size, np.inf)
    out["d_boundary_km"] = d_b
    interior = land & (d_b >= max(2.0 * layout.spacing_km, 200.0))
    out["interior_far"] = interior
    if explained is None:
        unexpl = flat.copy()
    else:
        unexpl = flat & ~np.asarray(explained).ravel().astype(bool)
    out["unexplained_flat"] = unexpl
    lab, sizes = components(flat, layout, nbr)
    labu, sizesu = components(unexpl, layout, nbr)
    out["flat_component"] = lab
    out["unexplained_component"] = labu
    land_a = land.sum() * area
    inter_a = interior.sum() * area

    def frac(m, of):
        return float(m.sum() * area / of) if of > 0 else float("nan")

    def qd(v, m):
        vv = v[m & np.isfinite(v)]
        if vv.size == 0:
            return None
        return {f"q{int(q*100):02d}": weighted_quantile(vv, np.ones(vv.size), q)
                for q in (0.05, 0.25, 0.5, 0.75, 0.95)}  # fmt: skip

    top = np.sort(sizes)[::-1][:5] * area if sizes.size else np.zeros(0)
    topu = np.sort(sizesu)[::-1][:5] * area if sizesu.size else np.zeros(0)
    summary = {
        "land_km2": float(land_a),
        "interior_far_km2": float(inter_a),
        "flat_fraction_land": frac(flat, land_a),
        "flat_fraction_interior": frac(flat & interior, inter_a),
        "unexplained_flat_km2": float(unexpl.sum() * area),
        "unexplained_fraction_land": frac(unexpl, land_a),
        "unexplained_fraction_interior": frac(unexpl & interior, inter_a),
        "near_constant_km2": float(near_const.sum() * area),
        "flat_components": int(sizes.size),
        "largest_flat_km2": [float(v) for v in top],
        "largest_flat_equiv_diam_km": [float(math.sqrt(4.0 * v / math.pi)) for v in top],
        "largest_unexplained_km2": [float(v) for v in topu],
        "R_land": {f"R{int(r)}": qd(out[f"R{int(r)}_m"], land) for r in RADII_KM},
        "R_interior": {f"R{int(r)}": qd(out[f"R{int(r)}_m"], interior) for r in RADII_KM},
        "slope_land_deg": qd(slope, land),
        "mean_land_elev_m": float(np.mean(z[land])) if land.any() else float("nan"),
        "window_samples": {f"R{int(r)}": windows[r]["samples"] for r in RADII_KM},
        "window_stride": {f"R{int(r)}": windows[r]["stride"] for r in RADII_KM},
        "resolvable": {f"R{int(r)}": bool(windows[r]["resolvable"]) for r in RADII_KM},
    }
    return out, summary
