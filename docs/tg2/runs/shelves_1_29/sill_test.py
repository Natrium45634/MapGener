import pickle
import sys

import numpy as np

from hexworld.geomorph.surface_water import flood
from hexworld.stages.hydrology import hex_graph

p = pickle.load(open(sys.argv[1], "rb"))
H = p.hydro.layers
sea = float(p.hydro.sea_level_m)
z = np.asarray(p.layer("elevation_m"), float)
ocean = np.asarray(H["ocean_mask"], bool)
body = np.asarray(H["lake_body_id"])
lat = np.abs(np.asarray(H["latitude_deg"]))
frac = np.asarray(H["lake_fraction"], float)
A = p.layout.hex_area_km2
big = {b["id"] for b in p.hydro.lake_bodies if b["area_km2"] >= 270 and not b.get("subglacial")}
isbig = np.isin(body, list(big))
land = ~ocean
g = hex_graph(p.layout)
print("land Mkm2", land.sum() * A / 1e6, "big-lake area Mkm2", (frac * isbig).sum() * A / 1e6)
for tol in (0, 2, 5, 10, 20):
    oc = flood((z <= sea + tol).ravel(), ocean.ravel(), g.nbr).reshape(z.shape) & (z <= sea)
    new = oc & ~ocean
    lost = (frac * isbig * new).sum() * A / 1e6
    ids = np.unique(body[new & (body >= 0)])
    print(
        f"tol {tol:3d} new sea Mkm2 {new.sum() * A / 1e6:6.3f} "
        f"(land share {new.sum() / land.sum():.3%}) "
        f"big-lake area removed {lost:6.3f} bodies touched {len(ids)} "
        f"new sea on non-lake land {(new & (body < 0)).sum() * A / 1e6:.3f}"
    )
