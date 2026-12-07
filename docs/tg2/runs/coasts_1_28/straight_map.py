import pickle
import sys

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.spatial import cKDTree

sys.path.insert(0, sys.argv[1])
from coastmetrics import nbrs

S = sys.argv[2]
lay = pickle.load(open(f"{S}/lakes2/layout_cfg.pkl", "rb"))
lay = lay[0] if isinstance(lay, (tuple, list)) else lay
d = np.load(f"{S}/coast/w21_stages.npz")


def coast_ratio(land, lay, R=6):
    sea_n = np.zeros(land.shape, int)
    for idx, ok in nbrs(lay):
        sea_n += ok & ~land.ravel()[idx.ravel()].reshape(land.shape)
    coast = land & (sea_n > 0)
    x, y = lay.centers()
    x = np.broadcast_to(x, land.shape)
    y = np.broadcast_to(y, land.shape)
    pts = np.c_[x[coast], y[coast]]
    t = cKDTree(pts)
    rr = np.full(len(pts), np.nan)
    for i, nb in enumerate(t.query_ball_point(pts, R * lay.spacing_km)):
        if len(nb) >= R:
            q = pts[nb] - pts[nb].mean(0)
            ev = np.linalg.eigvalsh(q.T @ q)
            rr[i] = ev[0] / max(ev[1], 1e-9)
    out = np.full(land.shape, np.nan)
    out[coast] = rr
    return out


fig, axs = plt.subplots(1, 2, figsize=(26, 10.5))
for ax, (k, m) in zip(
    axs,
    [
        ("v2: континенты (маска суши)", d["geo.layers.land_mask"]),
        ("итог 1.27 (после рельефа и эрозии)", ~d["hydro.layers.ocean_mask"]),
    ],
    strict=True,
):
    r = coast_ratio(m, lay)
    img = np.where(m[..., None], np.array([0.86, 0.84, 0.78]), np.array([0.62, 0.72, 0.85]))
    from scipy import ndimage

    red = ndimage.binary_dilation(np.isfinite(r) & (r < 0.03), iterations=2)
    blue = ndimage.binary_dilation(np.isfinite(r) & (r >= 0.03), iterations=2)
    img[blue] = [0.1, 0.25, 0.7]
    img[red] = [0.85, 0.1, 0.1]
    share = np.nanmean(r < 0.03) if np.isfinite(r).any() else 0
    ax.imshow(img, interpolation="nearest")
    ax.set_title(
        f"{k}: гладкий на 300 км берег (красный) {100 * np.mean(r[np.isfinite(r)] < 0.03):.0f} %",
        fontsize=15,
    )
    ax.set_xticks([])
    ax.set_yticks([])
plt.tight_layout()
plt.savefig(sys.argv[3], dpi=60)
