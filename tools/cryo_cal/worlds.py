"""CRYO-CAL-02 T2: the independent classic worlds (configs fixed before the runs).

Usage: python tools/cryo_cal/worlds.py NAME OUT_DIR
NAME: polN1 (the regression world of CRYO-FIX-01), calCold, calWet, calWarm, holdout
(CRYO-FIX-02 R35), holdout2 (GWC A0), polN1_noearth.
Writes OUT_DIR/NAME.pkl and NAME.run.json (config, runtime, peak RSS). Production code only.
"""

from __future__ import annotations

import json
import pickle
import resource
import sys
import time
from dataclasses import asdict, replace

from hexworld import Config, generate

#: chosen before any run (no seed search): flat classic maps, 40 km hexes
WORLDS = {
    # the CRYO-FIX-01 regression world
    "polN1": dict(seed="polN1", width=240, height=160, latitude_layout="north_hemisphere"),
    # cold continental: a high-latitude window, colder and drier than the default climate
    "calCold": dict(
        seed="calCold1",
        width=200,
        height=150,
        latitude_layout="custom",
        latitude_center_deg=72.0,
        temperature_offset_c=-2.0,
        precipitation_scale=0.8,
    ),
    # wet maritime mountains: mid-high latitudes, wetter
    "calWet": dict(
        seed="calWet1",
        width=200,
        height=150,
        latitude_layout="custom",
        latitude_center_deg=58.0,
        precipitation_scale=1.5,
    ),
    # temperate / warm control
    "calWarm": dict(
        seed="calWarm1",
        width=200,
        height=150,
        latitude_layout="custom",
        latitude_center_deg=38.0,
    ),
    # CRYO-FIX-02 R35 holdout: fixed after all CRYO-FIX-02 code changes, never used while
    # developing them (measured once, nothing tuned on it)
    "holdout": dict(
        seed="holdout1",
        width=200,
        height=150,
        latitude_layout="custom",
        latitude_center_deg=66.0,
    ),
    # GWC 1.1 A0: additional pre-registered holdout of the supported mode (classic, Earth on).
    # Registered and committed before its first run; the result is kept whatever it is (if
    # its bodies touch the window edge it lands in the blocked mode and the reasons are
    # reported, no other seed is tried)
    "holdout2": dict(
        seed="gwcHoldout2",
        width=200,
        height=150,
        latitude_layout="custom",
        latitude_center_deg=52.0,
    ),
}


def config(name: str) -> Config:
    w = dict(WORLDS[name])
    c = Config(
        seed=w.pop("seed"), width=w.pop("width"), height=w.pop("height"), hex_spacing_km=40.0
    )
    return replace(c, climate=replace(c.climate, **w))


def main(name, out):
    base = name.replace("_noearth", "").replace("_nobio", "")
    c = config(base)
    if "_noearth" in name:
        c = replace(c, earth=replace(c.earth, enabled=False))
        if name.endswith("_nobio"):
            # with earth off, biosphere (v55) fails on the missing marine_benthic_zone
            # (KeyError, CRYO-CAL-02 finding); this variant switches it off as well
            c = replace(c, biosphere=replace(c.biosphere, enabled=False))
    t = time.time()
    p = generate(c)
    dt = time.time() - t
    pickle.dump(p, open(f"{out}/{name}.pkl", "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    ice = (p.earth.summary or {}).get("ice", {}) if p.earth is not None else {}
    info = {
        "name": name,
        "config": asdict(c),
        "generate_s": round(dt, 1),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
        "cryo_owner": ice.get("owner")
        or (p.biomes.summary or {}).get("cryosphere_unified", {}).get("owner"),
        "cryo_status": ice.get("status"),
        "biomes_valid": p.biomes.validation.get("ok"),
    }
    json.dump(info, open(f"{out}/{name}.run.json", "w"), indent=1, default=str)
    print(json.dumps({k: v for k, v in info.items() if k != "config"}, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
