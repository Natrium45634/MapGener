import json
import pickle
import sys

import numpy as np

from hexworld.lakes.inventory import REJECTIONS

p = pickle.load(open(sys.argv[1], "rb"))
H = p.hydro.layers
T = p.topo.layers if p.topo is not None else {}
A = float(p.layout.hex_area_km2)
land = ~H["ocean_mask"]
lat = np.abs(H["latitude_deg"])
z = H["elevation_m"] - p.hydro.sea_level_m
sd = T.get("hyps_z_std_m", np.zeros_like(z))
mtn = land & ((z >= 2500) | ((sd >= 150) & (z >= 300)))
print(
    "keys",
    sorted(
        k
        for k in H
        if any(
            s in k
            for s in (
                "valley",
                "ridge",
                "scour",
                "lgm",
                "arid",
                "glac",
                "endor",
                "slope",
                "depress",
                "flood",
                "rejection",
                "origin",
            )
        )
    ),
)
body = H["lake_body_id"]
B = p.hydro.lake_bodies
area = {int(b["id"]): float(b["area_km2"]) for b in B}
orig = {int(b["id"]): b.get("origin") for b in B}
lvl = {int(b["id"]): b for b in B}
gl = np.nan_to_num(np.asarray(p.layer("glacier_fraction"), float))
ai = np.asarray(H["aridity_index"], float) if "aridity_index" in H else None
vz = np.asarray(H["valley_floor_m"], float)
rz = np.asarray(H["ridge_m"], float)
vf = np.asarray(H["valley_fraction"], float)
sl = np.asarray(H["slope_m_per_km"], float)
dur = np.asarray(H["lgm_ice_duration"], float)
sc = np.asarray(H["glacial_scour_m"], float)
rej = np.asarray(H["lake_rejection_reason"])
endo = np.asarray(H["endorheic_mask"], bool) if "endorheic_mask" in H else None


def grp(m, name):
    la = m.sum() * A
    out = {
        "land_Mkm2": round(la / 1e6, 2),
        "ice_gt50_share": round(float((gl[m] > 0.5).mean()), 3),
        "lgm_share": round(float((dur[m] > 0).mean()), 3),
        "scour_mean_m": round(float(sc[m].mean()), 1),
        "z_med": round(float(np.median(z[m]))),
        "z_ge2500_share": round(float((z[m] >= 2500).mean()), 3),
        "relief_med": round(float(np.median((rz - vz)[m]))),
        "vf_med": round(float(np.median(vf[m])), 2),
        "slope_med": round(float(np.median(sl[m])), 1),
    }
    if ai is not None:
        out["arid_lt05_share"] = round(float((np.nan_to_num(ai[m]) < 0.5).mean()), 3)
    if endo is not None:
        out["endorheic_share"] = round(float(endo[m].mean()), 3)
    out["rejections_share"] = {
        REJECTIONS[i]: round(float((rej[m] == i).mean()), 4) for i in range(1, len(REJECTIONS))
    }
    ids = np.unique(body[m & (body >= 0)])
    big = [i for i in ids if area.get(int(i), 0) >= 270 and not lvl[int(i)].get("subglacial")]
    by = {}
    for i in big:
        o = orig[int(i)] or "?"
        by[o] = by.get(o, 0) + area[int(i)]
    out["F_ge270_by_origin_pct"] = {
        k: round(100 * v / la, 3) for k, v in sorted(by.items(), key=lambda t: -t[1])
    }
    out["n_ge270"] = len(big)
    # where hexes of this group hold water: resolved frac
    fr = np.asarray(H["lake_fraction"], float)
    out["F_resolved_pct"] = round(100 * float(fr[m].sum()) / m.sum(), 3)
    sm = np.asarray(H.get("small_lake_fraction", np.zeros_like(fr)), float)
    out["F_small_pct"] = round(100 * float(sm[m].sum()) / m.sum(), 3)
    icefree = m & (gl < 0.5)
    out["F_resolved_icefree_pct"] = round(100 * float(fr[icefree].sum()) / max(icefree.sum(), 1), 3)
    out["F_small_icefree_pct"] = round(100 * float(sm[icefree].sum()) / max(icefree.sum(), 1), 3)
    return out


mid = (lat >= 27) & (lat < 66)
res = {
    "mountain_27_66": grp(mtn & mid, "m"),
    "plateau_ge2500_27_66": grp(mtn & mid & (z >= 2500), "p"),
    "lowland_27_66": grp(land & ~mtn & mid, "l"),
    "polar_66_90": grp(land & (lat >= 66), "pol"),
    "band_50_66": grp(land & (lat >= 50) & (lat < 66), "b"),
}
# lakes >=270 in mountains: list
ids = np.unique(body[mtn & mid & (body >= 0)])
L = sorted(((area[int(i)], int(i)) for i in ids if area[int(i)] >= 270), reverse=True)[:15]
res["top_mountain_bodies"] = [
    {
        "area": round(a),
        "origin": orig[i],
        "level": round(lvl[i]["level_m"] - p.hydro.sea_level_m),
        "closed": lvl[i].get("closed"),
    }
    for a, i in L
]
ids = np.unique(body[land & (lat >= 66) & (body >= 0)])
L = sorted(((area[int(i)], int(i)) for i in ids if area[int(i)] >= 270), reverse=True)[:15]
res["top_polar_bodies"] = [
    {
        "area": round(a),
        "origin": orig[i],
        "level": round(lvl[i]["level_m"] - p.hydro.sea_level_m),
        "closed": lvl[i].get("closed"),
    }
    for a, i in L
]
json.dump(res, open(sys.argv[2], "w"), indent=1)
print(json.dumps(res, indent=1))
