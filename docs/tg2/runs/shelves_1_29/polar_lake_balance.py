import pickle
import sys

import numpy as np

p = pickle.load(open(sys.argv[1], "rb"))
H = p.hydro.layers
print(
    "climate-like keys",
    sorted(k for k in H if any(s in k for s in ("evap", "pet", "temp", "precip", "runoff", "ice"))),
)
lat = np.abs(np.asarray(H["latitude_deg"]))
body = np.asarray(H["lake_body_id"])
sea = float(p.hydro.sea_level_m)


def L(name):
    for src in (
        H,
        getattr(p, "env", None) and p.env.layers,
        getattr(p, "climate", None) and getattr(p.climate, "layers", None),
    ):
        if src and name in src:
            return np.asarray(src[name], float)
    try:
        return np.asarray(p.layer(name), float)
    except Exception:
        return None


T = L("temperature_c") if L("temperature_c") is not None else L("mean_annual_temperature_c")
P = L("precipitation_mm_yr")
E = L("potential_evapotranspiration_mm_yr")
lev = L("lake_evaporation_mm_yr")
print("have T", T is not None, "P", P is not None, "PET", E is not None, "lakeE", lev is not None)
for b in sorted(p.hydro.lake_bodies, key=lambda b: -b["area_km2"]):
    if b["area_km2"] < 270 or b.get("subglacial"):
        continue
    m = body == b["id"]
    if not m.any() or lat[m].mean() < 66:
        continue
    sup = b["inflow_m3_s"] * 3.156e7 / (b["area_km2"] * 1e6) * 1000
    print(
        f"id {b['id']:5d} area {b['area_km2']:7.0f} lat {lat[m].mean():5.1f}",
        f"lvl {b['level_m'] - sea:6.0f} depth {b['max_depth_m']:5.0f}",
        f"in {b['inflow_m3_s']:7.1f} out {b['outflow_m3_s']:7.1f} supply/area {sup:6.0f} mm/yr",
        f"P {np.nanmean(P[m]) if P is not None else float('nan'):5.0f}",
        f"PET {np.nanmean(E[m]) if E is not None else float('nan'):5.0f} {b['origin']}",
    )
