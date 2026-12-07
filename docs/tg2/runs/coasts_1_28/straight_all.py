import json
import pickle
import sys

import numpy as np

sys.path.insert(0, sys.argv[1])
from coastmetrics import straightness

S = sys.argv[2]
out = {}
# Earth: reuse earth_hex land masks by re-running the sampling
_ns: dict = {}
exec(open(f"{sys.argv[1]}/earth_masks.py").read(), _ns)
EARTH = _ns["EARTH"]
for name, (land, lay) in EARTH.items():
    out[name] = straightness(land, lay)
    print(name, out[name])
lay = pickle.load(open(f"{S}/lakes2/layout_cfg.pkl", "rb"))
lay = lay[0] if isinstance(lay, (tuple, list)) else lay
d = np.load(f"{S}/coast/w21_stages.npz")
for k, m in {
    "v2": d["geo.layers.land_mask"],
    "v3": d["hist.layers.land_mask"],
    "final": ~d["hydro.layers.ocean_mask"],
}.items():
    out["w21_" + k] = straightness(m, lay)
    print(k, out["w21_" + k])
json.dump(out, open(f"{S}/coast/straight.json", "w"), indent=1)
