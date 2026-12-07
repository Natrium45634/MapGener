"""Coast-adjacent heights of a generated world. argv: w h seed through [land crust]"""

import dataclasses as dc
import sys

import numpy as np

from hexworld import Config, generate
from hexworld.stages.raster import neighbor_index

w, h, seed, through = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4]
cfg = Config(seed=seed, width=w, height=h)
if len(sys.argv) > 6:
    cfg = dc.replace(
        cfg,
        sea=dc.replace(cfg.sea, target_land_fraction=float(sys.argv[5])),
        crust=dc.replace(cfg.crust, continental_fraction=float(sys.argv[6])),
    )
p = generate(cfg, through=through)
lay = p.layout
for name, obj in (
    ("v2", p.geo),
    ("v3", p.hist),
    ("v46", getattr(p, "terrain", None)),
    ("final", getattr(p, "hydro", None)),
):
    if obj is None:
        continue
    L = obj.layers
    zk = next(
        (k for k in ("surface_elevation_m", "elevation_m", "macro_elevation_m") if k in L), None
    )
    if zk is None:
        continue
    sea = float(
        getattr(obj, "sea_level_m", None) or p.hist.sea_level_m
        if p.hist is not None
        else p.geo.sea_level_m
    )
    z = np.asarray(L[zk], float) - sea
    land = (
        ~np.asarray(L["ocean_mask"], bool)
        if "ocean_mask" in L
        else (np.asarray(L["land_mask"], bool) if "land_mask" in L else z > 0)
    )
    nb = [neighbor_index(lay, k) for k in range(6)]

    def nbm(m, nb=nb):
        o = np.zeros_like(m)
        for idx, ok in nb:
            o |= ok & m.ravel()[idx.ravel()].reshape(m.shape)
        return o

    cs = ~land & nbm(land)
    r2 = ~land & nbm(cs) & ~cs
    print(
        f"{name:5s} land {land.mean():.3f} coast-sea med {np.median(z[cs]):7.0f}",
        f"share>-100 {((z[cs]) > -100).mean():.2f} ring2 {np.median(z[r2]):7.0f}",
        f"shelf(-200..0) share of sea {((z > -200) & ~land).sum() / max((~land).sum(), 1):.3f}",
    )
