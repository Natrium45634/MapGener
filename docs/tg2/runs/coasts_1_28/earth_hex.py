import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from coastmetrics import metrics

from hexworld.geometry import HexLayout

D = sys.argv[2]
REG = {  # name: (file, lat_top, lon_left, width_hex, height_hex)
    "Norway": ("etopo_N_0.csv", 65.5, 3.0, 26, 34),
    "Greece_Aegean": ("etopo2_N_0.csv", 41.5, 19.0, 36, 30),
    "Italy_Adriatic": ("etopo2_N_0.csv", 46.0, 7.0, 40, 40),
    "Iberia": ("etopo2_N_-60.csv", 44.0, -10.0, 44, 40),
    "Morocco_Atlantic": ("etopo2_N_-60.csv", 36.0, -17.0, 40, 36),
    "US_East": ("etopo2_N_-120.csv", 45.0, -82.0, 56, 60),
    "US_Gulf": ("etopo2_N_-120.csv", 31.5, -98.0, 60, 20),
    "Chile_south": ("etopo2_S_-120.csv", -40.0, -77.0, 28, 40),
    "Argentina_Atl": ("etopo2_S_-120.csv", -36.0, -70.0, 40, 50),
    "Australia_S": ("etopo2_S_120.csv", -30.0, 128.0, 56, 30),
    "Japan_Korea": ("etopo2_N_120.csv", 42.0, 124.0, 60, 56),
    "Brit_Isles": ("etopo_N_-60.csv", 59.0, -11.0, 40, 44),
    "Baltic_Finland": ("etopo_N_0.csv", 66.0, 17.0, 40, 50),
}
out = {}
cache = {}
for name, (f, lat_top, lon_left, w, h) in REG.items():
    if f not in cache:
        a = np.loadtxt(f"{D}/{f}", delimiter=",", skiprows=2)
        lats = np.unique(a[:, 0])
        lons = np.unique(a[:, 1])
        grid = a[:, 2].reshape(lats.size, lons.size)
        cache[f] = (lats, lons, grid)
    lats, lons, grid = cache[f]
    lay = HexLayout(width=w, height=h, spacing_km=25.0, x0=0.0, y0=0.0)
    x, y = lay.centers()
    x = np.broadcast_to(x, (h, w))
    y = np.broadcast_to(y, (h, w))
    latc = lat_top - h * 25.0 * 0.5 / 111.32
    frac = np.zeros((h, w))
    r = 25.0 / np.sqrt(3.0)
    pts = (
        [(0, 0)]
        + [(0.6 * r * np.cos(a), 0.6 * r * np.sin(a)) for a in np.arange(6) * np.pi / 3]
        + [(0.3 * r * np.cos(a + 0.5), 0.3 * r * np.sin(a + 0.5)) for a in np.arange(6) * np.pi / 3]
    )
    for dx, dy in pts:
        lat = lat_top - (y + dy) / 111.32
        lon = lon_left + (x + dx) / (111.32 * np.cos(np.radians(latc)))
        i = np.clip(np.searchsorted(lats, lat), 0, lats.size - 1)
        j = np.clip(np.searchsorted(lons, lon), 0, lons.size - 1)
        frac += grid[i, j] > 0
    land = frac / len(pts) > 0.5
    out[name] = metrics(land, lay)
    print(name, out[name])
json.dump(out, open(sys.argv[3], "w"), indent=1)
