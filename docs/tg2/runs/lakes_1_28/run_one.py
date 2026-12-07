"""One ensemble world: lake metrics vs HydroLAKES. argv: w h seed out.json"""

import json
import resource
import sys
import time

import numpy as np
from scipy import ndimage

from hexworld import Config, generate

w, h, seed, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
t0 = time.time()
p = generate(Config(seed=seed, width=w, height=h))
gen_s = time.time() - t0
H = p.hydro.layers
A = float(p.layout.hex_area_km2) if hasattr(p.layout, "hex_area_km2") else 625 * np.sqrt(3) / 2
land = ~H["ocean_mask"]
lat = np.abs(H["latitude_deg"]) if "latitude_deg" in H else None
if lat is None:
    for src in (p.env, p.topo, p.biomes):
        if src is not None and "latitude_deg" in getattr(src, "layers", {}):
            lat = np.abs(src.layers["latitude_deg"])
            break
T = p.topo.layers if getattr(p, "topo", None) is not None else {}
z = H["elevation_m"] - p.hydro.sea_level_m if "elevation_m" in H else None
sd = T.get("hyps_z_std_m", np.zeros_like(z))
mtn = land & ((z >= 2500) | ((sd >= 150) & (z >= 300)))
lid = H["lake_id"]
new = "lake_body_id" in H
frac = H["lake_fraction"] if "lake_fraction" in H else (lid >= 0).astype(float)
small = H.get("small_lake_fraction", np.zeros(lid.shape))
if new:
    body = H["lake_body_id"]
    bodies = p.hydro.lake_bodies
    area = {int(b["id"]): float(b["area_km2"]) for b in bodies}
    subgl = {int(b["id"]) for b in bodies if b.get("subglacial")}
else:
    body, n = ndimage.label(lid >= 0, structure=np.ones((3, 3)))
    body = body - 1
    area = {i: float(c) * A for i, c in enumerate(np.bincount(body[body >= 0]))}
    subgl = set()
# per body: deepest/first cell for band
ids = np.unique(body[body >= 0])
first = {}
if ids.size:
    flat = body.ravel()
    order = np.argsort(flat, kind="stable")
    sf = flat[order]
    starts = np.searchsorted(sf, ids)
    for i, s in zip(ids, starts, strict=False):
        first[int(i)] = order[s]


def stats(m):
    la = m.sum() * A
    if la <= 0:
        return None
    sel = [i for i in first if m.ravel()[first[i]] and i not in subgl]
    ar = np.array([area[i] for i in sel]) if sel else np.zeros(0)
    big = ar >= 270
    res_f = float((frac * (body >= 0) * m).sum() * A) if new else float(((lid >= 0) & m).sum() * A)
    return {
        "land_km2": round(la),
        "F_resolved_pct": round(100 * res_f / la, 3),
        "F_small_pct": round(100 * float((small * m).sum() * A) / la, 3),
        "F_ge270_pct": round(100 * float(ar[big].sum()) / la, 3),
        "D_ge270_per1e6": round(float(big.sum()) / la * 1e6, 2),
        "n_bodies": len(sel),
        "classes": np.histogram(ar, [0, 1, 10, 100, 270, 1000, 1e4, 1e9])[0].tolist(),
    }


bands = {"0-27": (0, 27), "27-50": (27, 50), "50-66": (50, 66), "66-90": (66, 91)}
res = {
    "seed": seed,
    "w": w,
    "h": h,
    "gen_s": round(gen_s, 1),
    "peak_rss_gb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 2),
    "land_share": round(float(land.mean()), 3),
    "new_model": new,
    "all": stats(land),
    "mountain": stats(mtn),
    "lowland": stats(land & ~mtn),
    "bands": {},
}
for k, (a, b) in bands.items():
    res["bands"][k] = stats(land & (lat >= a) & (lat < b))
# artifacts (TZ sec. 9): zero-depth lake hexes, duplicate ids, routing
dep = H.get("lake_depth_m")
res["artifacts"] = {
    "zero_depth_lake_hexes": int(((lid >= 0) & (dep <= 0)).sum()) if dep is not None else None,
    "lake_on_ocean": int(((lid >= 0) & H["ocean_mask"]).sum()),
}
if new:
    bid = [int(b["id"]) for b in p.hydro.lake_bodies]
    res["artifacts"]["duplicate_body_ids"] = len(bid) - len(set(bid))
    viol = 0
    for b in p.hydro.lake_bodies:
        if (
            not b.get("closed")
            and b.get("spill_level_m") is not None
            and b["level_m"] > b["spill_level_m"] + 0.5
        ):
            viol += 1
        if b.get("area_km2", 0) > 0 and b.get("volume_km3", 1) <= 0:
            viol += 1
    res["artifacts"]["routing_or_volume_violations"] = viol
    # one id per water surface: hex-adjacent lake hexes (flat-top odd-q) at one level share an id
    lvl = np.asarray(H["lake_level_m"], float)
    hh, ww = lid.shape
    rr, cc = np.mgrid[0:hh, 0:ww]
    odd = cc % 2 == 1
    multi = 0
    for dr_e, dr_o, dc in ((-1, -1, 0), (-1, 0, 1), (0, 1, 1)):  # each hex edge once
        r2 = rr + np.where(odd, dr_o, dr_e)
        c2 = cc + dc
        ok = (r2 >= 0) & (r2 < hh) & (c2 < ww)
        r2c, c2c = np.clip(r2, 0, hh - 1), np.clip(c2, 0, ww - 1)
        both = ok & (lid >= 0) & (lid[r2c, c2c] >= 0)
        diff = both & (body != body[r2c, c2c]) & (np.abs(lvl - lvl[r2c, c2c]) < 0.5)
        multi += int(diff.sum())
    res["artifacts"]["same_level_neighbours_with_two_ids"] = multi
    # lakes dammed by the edge of the map window (L13): bodies with a hex on the border
    edge = np.zeros(lid.shape, bool)
    edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
    eids = set(np.unique(body[edge & (body >= 0)]).tolist())
    tot = sum(area.values()) or 1.0
    res["artifacts"]["edge_lake_bodies"] = len(eids)
    res["artifacts"]["edge_lake_area_share"] = round(
        sum(area[i] for i in eids if i in area) / tot, 3
    )
    res["inventory"] = {k: v for k, v in p.hydro.lake_inventory.items() if not isinstance(v, dict)}
    res["origins"] = p.hydro.lake_inventory.get("origins")
json.dump(res, open(out, "w"), indent=1)
print(
    seed,
    w,
    h,
    round(gen_s),
    "F",
    res["all"] and res["all"]["F_resolved_pct"],
    "D270",
    res["all"] and res["all"]["D_ge270_per1e6"],
)
if new:  # drivers of the statistical small lakes, for the ensemble calibration
    from hexworld.lakes.inventory import drivers_from_layers

    dr = drivers_from_layers(H)
    np.savez_compressed(
        out.replace(".json", ".npz"),
        lat=np.asarray(lat, np.float32),
        land=land,
        mtn=mtn,
        small=np.asarray(small, np.float32),
        frac=np.asarray(frac, np.float32),
        vf=np.asarray(H["valley_fraction"], np.float32) if "valley_fraction" in H else np.zeros(0),
        sd=np.asarray(sd, np.float32),
        z=np.asarray(z, np.float32),
        A=A,
        slope=np.asarray(H["slope_m_per_km"], np.float32),
        ice=drivers_from_layers(H).get("ice"),
        **{k: np.asarray(v).reshape(land.shape) for k, v in dr.items() if k not in ("ice", "land")},
    )
