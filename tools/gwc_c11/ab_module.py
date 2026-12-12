"""GWC-C1.1 module benchmark and A/B: the hex climate of one synthetic world, per mode.

Usage: PYTHONPATH=<src> python tools/gwc_c11/ab_module.py OUT.npz MODE REPS [WxH]

MODE legacy | conservative_v1 | conservative_v1_1. The world (240 x 160 raster of 60 km,
seeded smooth relief with ridges, hex relief with sub-raster hills) is the same for every
source tree, so two trees give comparable fields (A/B of an optimisation) and times. The
first call is the cold one (kernels and tables built); then REPS warm calls. Writes the
annual and seasonal precipitation and a JSON line with the times to stdout.
"""

from __future__ import annotations

import json
import sys
import time

import numpy as np
from scipy import ndimage

from hexworld.config import ClimateParams
from hexworld.geometry import HexLayout
from hexworld.stages import orography as O
from hexworld.stages.climate import Latitude, _bilinear, hex_climate, world_climate

GRID = {"x0_km": 0.0, "y0_km": 0.0, "cell_km": 60.0}
NY, NX = 160, 240


def build(w, h):
    rng = np.random.default_rng(20261212)
    z = ndimage.gaussian_filter(rng.normal(0, 1, (NY, NX)), 6.0)
    z = z / z.std() * 1200.0 - 300.0
    ys, xs = np.mgrid[0:NY, 0:NX] * 60.0
    for x0, y0, ang, hgt in ((4000, 3000, 0.3, 3500), (9000, 6000, -0.8, 2800),
                             (12000, 2500, 1.2, 4200)):  # fmt: skip
        d = (xs - x0) * np.cos(ang) + (ys - y0) * np.sin(ang)
        along = -(xs - x0) * np.sin(ang) + (ys - y0) * np.cos(ang)
        z += hgt * np.exp(-((d / 150.0) ** 2)) * np.exp(-((along / 1500.0) ** 2))
    cp = ClimateParams(profile="earthlike")
    wc = world_climate(cp, GRID, z, 0.0, Latitude(40.0, 0.5 * NY * 60.0, 111.2, False))
    spacing = min(14400.0 / (1.5 * w / np.sqrt(3.0)), 9600.0 / h) * 0.98
    lay = HexLayout(w, h, spacing, 30.0, 30.0)
    hx, hy = lay.centers()
    zh = _bilinear(z, GRID, hx, hy)
    hills = ndimage.gaussian_filter(rng.normal(0, 1, (h, w)), 1.0)
    zh = zh + np.where(zh > 0, hills / hills.std() * 250.0, 0.0)
    return cp, wc, lay, zh


def main(out, mode, reps, size="360x240"):
    w, h = (int(x) for x in size.split("x"))
    cp, wc, lay, zh = build(w, h)
    spec = None if mode == "legacy" else O.OrographySpec(mode, 120.0, 360.0)
    red = {"n": 0, "s": 0.0}
    orig = O.redistribute

    def timed(*a, **k):
        t = time.perf_counter()
        try:
            return orig(*a, **k)
        finally:
            red["n"] += 1
            red["s"] += time.perf_counter() - t

    O.redistribute = timed
    times = []
    for i in range(int(reps) + 1):
        t = time.perf_counter()
        c = hex_climate(cp, wc, lay, zh, 0.0, orography=spec)
        times.append(time.perf_counter() - t)
        if i == 0:
            cold_red = red["s"]
    warm = times[1:]
    np.savez(out, p=c["precipitation_mm_yr"], ps=np.asarray(c.seasons["p"]))
    print(json.dumps({"mode": mode, "size": size, "spacing_km": lay.spacing_km,
                      "cold_s": times[0], "warm_median_s": float(np.median(warm)),
                      "warm_min_s": float(min(warm)), "warm_max_s": float(max(warm)),
                      "redistribute_cold_s": cold_red,
                      "redistribute_warm_per_call_s": (red["s"] - cold_red)
                      / max(red["n"] - 4, 1) if spec else 0.0}))  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:])
