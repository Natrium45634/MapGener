import sys

import numpy as np

C = np.load(sys.argv[1])
L = np.load(sys.argv[2])
DLAT = float(C["dlat"])
lat, lon, z, sd, land, key = C["lat"], C["lon"], C["z_land"], C["sd"], C["land"], C["key"]
gr = (lat >= 59) & (lon >= -74) & (lon <= -10)
landc = (land >= 0.5) & ~gr
mtn = landc & ((z >= 2500) | ((sd >= 150) & (z >= 300)))
nat = np.isin(L["Lake_type"], (1, 3))
la, lo, A = L["Pour_lat"], L["Pour_long"], L["Lake_area"]
r = np.floor((la + 90) / DLAT).astype(np.int64)
latc = -90 + (r + 0.5) * DLAT
c = np.floor((lo + 180) / (DLAT / np.cos(np.radians(latc)))).astype(np.int64)
pos = np.clip(np.searchsorted(key, r * 100000 + c), 0, key.size - 1)
ok = (key[pos] == r * 100000 + c) & nat & (np.abs(la) >= 27) & (np.abs(la) < 66)
inm = ok & mtn[pos] & (A >= 270)
area = mtn.sum() * 541.27
print(
    "mountain area Mkm2",
    round(area / 1e6, 2),
    "lakes>=270",
    inm.sum(),
    "F%",
    round(A[inm].sum() / area * 100, 3),
)
o = np.argsort(-A[inm])
idx = np.where(inm)[0][o]
el = L["Elevation"]
res = L["Res_time"]
dis = L["Dis_avg"]
tot = A[inm].sum()
hi = inm & (el >= 2500)
print("share of mountain F>=270 area at elev>=2500 m:", round(A[hi].sum() / tot, 2), "n", hi.sum())
endo = inm & (dis < 1)  # proxy: tiny outflow
print("share with outflow <1 m3/s (closed/near closed):", round(A[endo].sum() / tot, 2))
for i in idx[:25]:
    print(
        f"{A[i]:8.0f} km2 lat {la[i]:6.1f} lon {lo[i]:7.1f} elev {el[i]:5.0f}",
        f"Q {dis[i]:8.1f} depth {L['Depth_avg'][i]:5.1f}",
    )
