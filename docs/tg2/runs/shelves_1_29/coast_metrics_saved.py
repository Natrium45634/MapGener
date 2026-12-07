"""Coast metrics + coastal heights of a saved world. argv: runs_dir p.pkl out.json"""

import json
import pickle
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from coastmetrics import metrics, straightness

from hexworld.stages.raster import neighbor_index

p = pickle.load(open(sys.argv[2], "rb"))
lay = p.layout
H = p.hydro.layers
land = ~np.asarray(H["ocean_mask"], bool)
z = np.asarray(H["elevation_m"], float) - float(p.hydro.sea_level_m)
out = {"world": metrics(land, lay)}
out["world"].update(straightness(land, lay))
h, w = land.shape
hot = {"N_Fenonor": (35, 61, 67, 73), "Galanzia": (30, 57, 49, 67), "Norengria": (50, 73, 33, 59)}
for k, (x0, x1, y0, y1) in hot.items():
    v = np.zeros_like(land)
    v[int(y0 / 100 * h) : int(y1 / 100 * h), int(x0 / 100 * w) : int(x1 / 100 * w)] = True
    out[k] = metrics(land, lay, valid=v)
nb = [neighbor_index(lay, k) for k in range(6)]


def nbm(m):
    o = np.zeros_like(m)
    for idx, ok in nb:
        o |= ok & m.ravel()[idx.ravel()].reshape(m.shape)
    return o


cs = ~land & nbm(land)
r2 = ~land & nbm(cs) & ~cs
cl = land & nbm(~land)
out["coastal_heights"] = {
    "coast_land_med": float(np.median(z[cl])),
    "coast_sea_med": float(np.median(z[cs])),
    "coast_sea_shallower_100": float((z[cs] > -100).mean()),
    "ring2_med": float(np.median(z[r2])),
    "sea_level_m": float(p.hydro.sea_level_m),
    "land_share": float(land.mean()),
}
geo = getattr(p, "geo", None)
if geo is not None and getattr(geo, "summary", None):
    out["v2"] = {
        k: geo.summary.get(k)
        for k in (
            "continental_crust_fraction_simulation",
            "shelf_fraction_viewport",
            "land_fraction_viewport",
        )
    }
json.dump(out, open(sys.argv[3], "w"), indent=1)
print(json.dumps(out, indent=1))
