"""Earth: mean height of hexes (25 km) next to the coast, per region.
argv: repo_runs_dir etopo_dir out.json"""

import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from hexworld.geometry import HexLayout
from hexworld.stages.raster import neighbor_index

_ns = {}
src = open(f"{sys.argv[1]}/earth_masks.py").read().split("EARTH = {}")[0]
exec(src, _ns)
REG = _ns["REG"]
D = sys.argv[2]
out = {}
cache = {}
for name, (f, lat_top, lon_left, w, h) in REG.items():
    if f not in cache:
        a = np.loadtxt(f"{D}/{f}", delimiter=",", skiprows=2)
        lats = np.unique(a[:, 0])
        lons = np.unique(a[:, 1])
        cache[f] = (lats, lons, a[:, 2].reshape(lats.size, lons.size))
    lats, lons, grid = cache[f]
    lay = HexLayout(width=w, height=h, spacing_km=25.0, x0=0.0, y0=0.0)
    x, y = lay.centers()
    x = np.broadcast_to(x, (h, w))
    y = np.broadcast_to(y, (h, w))
    latc = lat_top - h * 25.0 * 0.5 / 111.32
    r = 25.0 / np.sqrt(3.0)
    pts = (
        [(0, 0)]
        + [(0.6 * r * np.cos(t), 0.6 * r * np.sin(t)) for t in np.arange(6) * np.pi / 3]
        + [(0.3 * r * np.cos(t + 0.5), 0.3 * r * np.sin(t + 0.5)) for t in np.arange(6) * np.pi / 3]
    )
    zs = []
    for dx, dy in pts:
        lat = lat_top - (y + dy) / 111.32
        lon = lon_left + (x + dx) / (111.32 * np.cos(np.radians(latc)))
        i = np.clip(np.searchsorted(lats, lat), 0, lats.size - 1)
        j = np.clip(np.searchsorted(lons, lon), 0, lons.size - 1)
        zs.append(grid[i, j])
    zs = np.array(zs)
    land = (zs > 0).mean(0) > 0.5
    zm = zs.mean(0)
    nb = [neighbor_index(lay, k) for k in range(6)]

    def nbm(m, nb=nb):
        o = np.zeros_like(m)
        for idx, ok in nb:
            o |= ok & m.ravel()[idx.ravel()].reshape(m.shape)
        return o

    cs = ~land & nbm(land)
    r2 = ~land & nbm(cs) & ~cs
    cl = land & nbm(~land)
    # sub-hex: share of the 13 points below sea level, for land and sea hexes at the coast
    below = (zs <= 0).mean(0)
    out[name] = {
        "coast_land_z_med": float(np.median(zm[cl])),
        "coast_sea_z_med": float(np.median(zm[cs])),
        "sea_ring2_z_med": float(np.median(zm[r2])),
        "coast_sea_shallower_100m": round(float((zm[cs] > -100).mean()), 2),
        "coast_land_sea_share_med": round(float(np.median(below[cl])), 2),
        "coast_land_with_sea_ge_0.25": round(float((below[cl] >= 0.25).mean()), 2),
    }
    print(name, out[name])
json.dump(out, open(sys.argv[3], "w"), indent=1)
