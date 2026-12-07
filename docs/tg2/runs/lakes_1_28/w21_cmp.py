"""World #21 metrics from a saved project. argv: p.pkl out.json out.npz
Lake numbers come from run_one.py (same definitions as the ensemble)."""

import json
import pickle
import sys

import numpy as np

import hexworld
from hexworld.biomes.registry import BIOMES

pkl, out_json, out_npz = sys.argv[1:4]
p = pickle.load(open(pkl, "rb"))
hexworld.generate = lambda cfg: p
ns = {"__name__": "run_one"}
sys.argv = ["x", str(p.config.width), str(p.config.height), p.config.seed, out_json]
exec(open(__file__.replace("w21_cmp.py", "run_one.py")).read(), ns)
res, H, land = ns["res"], ns["H"], ns["land"]

fam = np.array([b.family for b in BIOMES])
dom = np.asarray(p.layer("dominant_biome")).astype(int)
A = ns["A"]
gl = np.nan_to_num(np.asarray(p.layer("glacier_fraction"), float))
ow = np.nan_to_num(np.asarray(p.layer("cover_open_water"), float))
q = np.asarray(H["discharge_m3_s"], float)
rv = np.asarray(H["river_mask"], bool) if "river_mask" in H else q >= 100
wet = land & (fam[np.clip(dom, 0, len(fam) - 1)] == "wetland")
lat = ns["lat"]
mid = (lat >= 27) & (lat < 66)
res["mountain_27_66"] = ns["stats"](ns["mtn"] & mid)
res["lowland_27_66"] = ns["stats"](land & ~ns["mtn"] & mid)
rej = np.asarray(H["lake_rejection_reason"]).ravel() if "lake_rejection_reason" in H else None
res["rejections"] = np.bincount(rej, minlength=8).tolist() if rej is not None else None
res["impact"] = {
    "river_hexes": int((rv & land).sum()),
    "river_hexes_q_ge_1000": int(((q >= 1000) & land).sum()),
    "glacier_area_Mkm2": round(float((gl * land).sum() * A / 1e6), 3),
    "open_water_cover_Mkm2": round(float((ow * land).sum() * A / 1e6), 3),
    "wetland_dominant_hexes": int(wet.sum()),
    "endorheic_hexes": int(np.asarray(H["endorheic_mask"], bool).sum())
    if "endorheic_mask" in H
    else None,
    "playa_hexes": int(np.asarray(H["playa_mask"], bool).sum()) if "playa_mask" in H else None,
}
json.dump(res, open(out_json, "w"), indent=1)
np.savez_compressed(
    out_npz,
    dom=dom.astype(np.int16),
    land=land,
    lid=np.asarray(H["lake_id"]),
    frac=np.asarray(ns["frac"], np.float32),
    small=np.asarray(ns["small"], np.float32),
    gl=gl.astype(np.float32),
    q=q.astype(np.float32),
    wet=wet,
    lat=np.asarray(ns["lat"], np.float32),
)
print(
    json.dumps(
        {
            k: res[k]
            for k in ("all", "mountain_27_66", "bands", "impact", "artifacts", "rejections")
        },
        indent=None,
    )[:3000]
)
