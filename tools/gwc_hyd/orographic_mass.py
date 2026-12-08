"""GWC 1.1 HYD-C03: how much water the hex-scale orographic factor adds in the window.

Usage: python tools/gwc_hyd/orographic_mass.py PROJECT.pkl [...]

Compares, on the same land hexes, the hex precipitation layer with the world raster
precipitation sampled bilinearly at the hex centres (the factor's input). Hexes have equal
area, so the ratio of the sums is the relative change of the window water mass.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hexworld.stages.climate import _bilinear  # noqa: E402


def measure(path: str) -> dict:
    with open(path, "rb") as fh:
        proj = pickle.load(fh)
    wc = proj.cache["v4_climate"]["world"]
    hx, hy = proj.layout.centers()
    g = wc.grid
    p_hex = np.asarray(proj.hydro.layers["precipitation_mm_yr"], float).reshape(np.shape(hx))
    land = np.asarray(proj.hydro.layers["land_mask"], bool).reshape(np.shape(hx))
    if wc.seasonal_precipitation is not None:
        p_in = (
            sum(
                np.maximum(_bilinear(wc.seasonal_precipitation[s], g, hx, hy), 0.0)
                for s in range(4)
            )
            / 4.0
        )
    else:
        p_in = np.maximum(_bilinear(wc.precipitation, g, hx, hy), 0.0)
    ratio = p_hex[land] / np.maximum(p_in[land], 1e-9)
    return {
        "project": Path(path).stem,
        "land_hexes": int(land.sum()),
        "hex_p_land_mean_mm_yr": float(p_hex[land].mean()),
        "raster_p_bilinear_land_mean_mm_yr": float(p_in[land].mean()),
        "window_mass_change_rel": float(p_hex[land].sum() / p_in[land].sum() - 1.0),
        "factor_p01": float(np.percentile(ratio, 1)),
        "factor_p50": float(np.percentile(ratio, 50)),
        "factor_p99": float(np.percentile(ratio, 99)),
        "share_at_clip": float(np.mean((ratio < 0.401) | (ratio > 1.599))),
    }


if __name__ == "__main__":
    print(json.dumps([measure(a) for a in sys.argv[1:]], indent=1))
