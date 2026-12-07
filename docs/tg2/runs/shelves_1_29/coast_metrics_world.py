"""Coast metrics (TG2-19) of a generated world. argv: runs_dir w h seed through [land crust]"""

import dataclasses as dc
import json
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from coastmetrics import metrics, straightness

from hexworld import Config, generate

w, h, seed, through = int(sys.argv[2]), int(sys.argv[3]), sys.argv[4], sys.argv[5]
cfg = Config(seed=seed, width=w, height=h)
if len(sys.argv) > 7:
    cfg = dc.replace(
        cfg,
        sea=dc.replace(cfg.sea, target_land_fraction=float(sys.argv[6])),
        crust=dc.replace(cfg.crust, continental_fraction=float(sys.argv[7])),
    )
p = generate(cfg, through=through)
out = {}
for name, obj, key in (
    ("v2", p.geo, "land_mask"),
    ("v3", p.hist, "land_mask"),
    ("final", getattr(p, "hydro", None), "ocean_mask"),
):
    if obj is None or key not in obj.layers:
        continue
    land = np.asarray(obj.layers[key], bool)
    land = ~land if key == "ocean_mask" else land
    m = metrics(land, p.layout)
    m.update(straightness(land, p.layout))
    out[name] = m
    print(
        name,
        {
            k: m[k]
            for k in (
                "richardson_D",
                "perim_ratio_1_to_5",
                "tips_per_1000km",
                "notches_per_1000km",
                "straight_share",
                "land_share",
            )
        },
    )
json.dump(
    out, open(f"{sys.argv[1]}/../coastmet_{seed}_{w}x{h}.json".replace("/../", "/"), "w"), indent=1
) if False else None
