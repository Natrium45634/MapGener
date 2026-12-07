"""Coast metrics of a land mask on the HexWorld hex grid (TG2-19 diagnosis)."""

import numpy as np
from scipy import ndimage

from hexworld.stages.raster import neighbor_index


def nbrs(layout):
    return [neighbor_index(layout, d) for d in range(6)]


def metrics(land, layout, valid=None):
    land = np.asarray(land, bool)
    H, W = land.shape
    if valid is None:
        valid = np.ones_like(land)
    nb = nbrs(layout)
    sea_n = np.zeros(land.shape, int)
    edges_dir = np.zeros(3)
    edge_len = layout.spacing_km / np.sqrt(3.0)  # hex side for centre spacing d
    for d, (idx, ok) in enumerate(nb):
        other = np.where(ok, land.ravel()[idx.ravel()].reshape(land.shape), land)
        okv = ok & valid & np.where(ok, valid.ravel()[idx.ravel()].reshape(land.shape), False)
        e = land & ~other & okv
        sea_n += np.where(ok, ~other, 0)
        edges_dir[d % 3] += e.sum()
    n_edges = edges_dir.sum()
    perim_km = n_edges * edge_len
    land_n = np.zeros(land.shape, int)
    for idx, ok in nb:
        land_n += np.where(ok, land.ravel()[idx.ravel()].reshape(land.shape), 0)
    tips = land & (sea_n >= 4) & valid  # 1-hex capes / spits
    notches = ~land & (land_n >= 4) & valid  # 1-hex inlets
    # multi-scale perimeter: the coast of the mask smoothed over s hexes (box majority)
    scales = {}
    for s in (1, 3, 5, 9, 17):
        m = (
            land
            if s == 1
            else ndimage.uniform_filter(land.astype(float), size=s, mode="nearest") > 0.5
        )
        e = 0
        for idx, ok in nb:
            other = np.where(ok, m.ravel()[idx.ravel()].reshape(m.shape), m)
            e += (m & ~other & ok & valid).sum()
        scales[s] = e * edge_len
    # coast hexes and the length normalisation
    coast_land = land & (sea_n > 0) & valid
    per1000 = 1000.0 / max(perim_km, 1e-9)
    s_arr = np.array(sorted(scales))
    p_arr = np.array([scales[s] for s in s_arr])
    ok = p_arr > 0
    slope = np.polyfit(np.log(s_arr[ok]), np.log(p_arr[ok]), 1)[0] if ok.sum() >= 3 else np.nan
    return {
        "coast_km": round(float(perim_km), 0),
        "coast_hexes": int(coast_land.sum()),
        "dir_share": [round(float(x / max(n_edges, 1)), 3) for x in edges_dir],
        "tips_per_1000km": round(float(tips.sum() * per1000), 2),
        "notches_per_1000km": round(float(notches.sum() * per1000), 2),
        "perim_ratio_1_to_5": round(float(scales[1] / max(scales[5], 1e-9)), 3),
        "perim_ratio_5_to_17": round(float(scales[5] / max(scales[17], 1e-9)), 3),
        "richardson_D": round(float(1.0 - slope), 3),
        "land_share": round(float(land[valid].mean()), 3),
    }


def straightness(land, layout, valid=None, radius_hex=6, thr=0.03):
    """Share of coast hexes whose coast within radius is a straight line, and of 'step' hexes.

    For each coast hex, PCA of the coast-hex centres within radius: ratio of minor to major
    eigenvalue. Earth coasts at 25 km are rarely ruler-straight over 300 km."""
    from scipy.spatial import cKDTree

    land = np.asarray(land, bool)
    if valid is None:
        valid = np.ones_like(land)
    sea_n = np.zeros(land.shape, int)
    for idx, ok in nbrs(layout):
        other = land.ravel()[idx.ravel()].reshape(land.shape)
        sea_n += ok & ~other
    coast = land & (sea_n > 0)
    x, y = layout.centers()
    x = np.broadcast_to(x, land.shape)
    y = np.broadcast_to(y, land.shape)
    pts = np.c_[x[coast], y[coast]]
    vin = valid[coast]
    if len(pts) < 20:
        return {}
    tree = cKDTree(pts)
    r = radius_hex * layout.spacing_km
    ratios = []
    for i in np.flatnonzero(vin):
        nb = tree.query_ball_point(pts[i], r)
        if len(nb) < radius_hex:
            continue
        q = pts[nb] - pts[nb].mean(0)
        ev = np.linalg.eigvalsh(q.T @ q)
        ratios.append(ev[0] / max(ev[1], 1e-9))
    ratios = np.array(ratios)
    return {
        "straight_share": round(float((ratios < thr).mean()), 3),
        "median_minor_major": round(float(np.median(ratios)), 4),
    }
