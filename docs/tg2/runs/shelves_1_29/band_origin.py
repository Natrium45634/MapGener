import json
import pickle
import sys

import numpy as np

p = pickle.load(open(sys.argv[1], "rb"))
H = p.hydro.layers
sea = float(p.hydro.sea_level_m)
z = np.asarray(p.layer("elevation_m"), float) - sea
ocean = np.asarray(H["ocean_mask"], bool)
land = ~ocean
lat = np.abs(np.asarray(H["latitude_deg"]))
body = np.asarray(H["lake_body_id"])
frac = np.asarray(H["lake_fraction"], float)
A = p.layout.hex_area_km2
scour = np.asarray(H["glacial_scour_m"], float) if "glacial_scour_m" in H else None
slope = np.asarray(H["slope_m_per_km"], float)
out = {}
for lo, hi in ((50, 66), (66, 90)):
    band = land & (lat >= lo) & (lat < hi)
    bl = {}
    for b in p.hydro.lake_bodies:
        if b["area_km2"] < 270 or b.get("subglacial"):
            continue
        m = (body == b["id"]) & band
        if not m.any():
            continue
        a = float((frac * m).sum() * A)
        o = bl.setdefault(b["origin"], [0.0, 0, []])
        o[0] += a
        o[1] += 1
        o[2].append(b["max_depth_m"])
    n = band.sum()
    out[f"{lo}-{hi}"] = {
        "land_Mkm2": round(n * A / 1e6, 2),
        "share_below_200m": round(float((band & (z < 200)).sum() / n), 3),
        "share_below_50m": round(float((band & (z < 50)).sum() / n), 3),
        "median_slope": round(float(np.median(slope[band])), 2),
        "scoured_share": None if scour is None else round(float((band & (scour > 1)).sum() / n), 3),
        "by_origin_pct_land": {
            k: [round(v[0] / (n * A) * 100, 3), v[1], round(float(np.median(v[2])))]
            for k, v in sorted(bl.items(), key=lambda kv: -kv[1][0])
        },
    }
print(json.dumps(out, indent=1))
