import dataclasses as dc
import json
import sys
import time

import numpy as np

import hexworld.pipeline_v3 as P3
import hexworld.pipeline_v4 as P4
import hexworld.pipeline_v46 as P46
from hexworld import Config, generate
from hexworld.geomorph import surface_water as SW

land_t, sill = float(sys.argv[1]), float(sys.argv[2])
orig = SW.ocean_mask


def om(z, s, nbr, src, sill_m=sill):
    return orig(z, s, nbr, src, sill_m=sill_m)


for m in (P4, P3, P46):
    m.ocean_mask = om
cfg = Config(seed="Shelf1", width=360, height=240)
cfg = dc.replace(cfg, sea=dc.replace(cfg.sea, target_land_fraction=land_t))
t = time.time()
p = generate(cfg, through="v4")
H = p.hydro.layers
ocean = np.asarray(H["ocean_mask"], bool)
body = np.asarray(H["lake_body_id"])
frac = np.asarray(H["lake_fraction"], float)
A = p.layout.hex_area_km2
big = [b for b in p.hydro.lake_bodies if b["area_km2"] >= 270 and not b.get("subglacial")]
isbig = np.isin(body, [b["id"] for b in big])
land = ~ocean
sea = float(p.hydro.sea_level_m)
top = sorted(big, key=lambda b: -b["area_km2"])[:5]
r = {
    "land_t": land_t,
    "sill": sill,
    "gen_s": round(time.time() - t),
    "land_share": round(float(land.mean()), 4),
    "big_lake_pct_land": round(float((frac * isbig).sum() / land.sum() * 100), 3),
    "n_big": len(big),
    "top5": [
        (round(b["area_km2"]), round(b["level_m"] - sea, 1), round(b["max_depth_m"])) for b in top
    ],
}
print(json.dumps(r))
