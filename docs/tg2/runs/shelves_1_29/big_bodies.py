import pickle
import sys

import numpy as np

from hexworld.stages.raster import neighbor_index

p = pickle.load(open(sys.argv[1], "rb"))
H = p.hydro.layers
lat = np.asarray(H["latitude_deg"])
body = np.asarray(H["lake_body_id"])
sea = float(p.hydro.sea_level_m)
ocean = np.asarray(H["ocean_mask"], bool)
z = np.asarray(p.layer("elevation_m"), float) if True else None
nb = [neighbor_index(p.layout, d) for d in range(6)]


def touch_ocean(m):
    t = np.zeros_like(m)
    for idx, ok in nb:
        t |= ok & ocean.ravel()[idx.ravel()].reshape(m.shape)
    return int((t & m).sum())


tot = 0
bodies = sorted(p.hydro.lake_bodies, key=lambda b: -b["area_km2"])
print("sea", sea, "n", len(bodies), "keys", sorted(bodies[0].keys()))
for b in bodies[:25]:
    m = body == b["id"]
    if not m.any():
        continue
    tot += b["area_km2"]
    sup = b["inflow_m3_s"] * 3.156e7 / (b["area_km2"] * 1e6) * 1000
    print(
        f"id {b['id']:5d} A {b['area_km2']:8.0f} lat {lat[m].mean():6.1f} n {m.sum():5d} "
        f"lvl {b['level_m'] - sea:7.1f} dep {b['max_depth_m']:6.0f} "
        f"in {b['inflow_m3_s']:8.0f} out {b['outflow_m3_s']:8.0f} sup {sup:6.0f} "
        f"ocean_adj {touch_ocean(m):4d} "
        f"zmin {z[m].min() - sea:7.0f} {b.get('origin')} {b.get('mouth_type', b.get('closed'))}"
    )
print("top25 area Mkm2", tot / 1e6)
