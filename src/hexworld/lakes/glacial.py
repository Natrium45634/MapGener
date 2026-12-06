"""Glacial history of the lake basins (TZ Mountain lakes section 7).

The ice of the last glacial maximum scoured rock basins into its bed and left them empty
only some 15 kyr ago: no river has had time to fill them. That is why the formerly
glaciated lowlands of the Earth (the Canadian and Baltic shields) hold most of its lakes
(4 % of the land at 50-66 deg against 0.6 % in the tropics, HydroLAKES) and why glaciated
mountains hold long trough lakes (Alps, Scandes, Patagonia).

TG2 erodes with water and does not keep these young basins: the scour is added to the
valley floors that the hydrology ponds on (never to the elevation of the map), after the
sediment fill. Two forms:

* areal scour of an ice-sheet bed (low local relief): up to ``SCOUR_SHEET_M``;
* overdeepened troughs of valley glaciers (high local relief): a share
  ``SCOUR_TROUGH_SHARE`` of the relief of the hex, at most ``SCOUR_TROUGH_MAX_M``.

Both grow with the time under ice, measured by the distance inside the LGM margin (a
margin hex was covered only briefly), and vary in space with a seeded noise at the scale
of glacial lobes and basins (resolution independent: a function of position in km).
Whether a basin holds a lake is left to the water balance of the hydrology.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from ..noise import FractalNoise
from ..rng import Stream
from ..stages.coasts import _sampling

SCOUR_SHEET_M = 40.0  # Finnish / Canadian shield basins: mean depth 5-15 m, max 30-100 m
SCOUR_TROUGH_SHARE = 0.15  # Alpine lakes: Geneva 310 m, Como 425 m below the trough rims
SCOUR_TROUGH_MAX_M = 300.0
TROUGH_RELIEF_M = (100.0, 500.0)  # local relief from sheet scour to trough scour
INTERIOR_KM = 200.0  # distance inside the LGM margin of a full scour
NOISE_KM = (300.0, 100.0)
NOISE_AMP = (0.65, 0.35)


def glacial_scour_m(layout, lgm_ice, valley_floor, ridge, sea, seed: str):
    """Depth (m) of the glacial rock basins per hex, the time under ice (0-1, 0 outside
    the LGM ice) and a summary."""
    shape = (layout.height, layout.width)
    lgm = np.asarray(lgm_ice, bool).reshape(shape) & ~np.asarray(sea, bool).reshape(shape)
    out = np.zeros(shape)
    if not lgm.any():
        return out.ravel(), out.ravel(), {"scoured_hexes": 0}
    inside = ndimage.distance_transform_edt(lgm, sampling=_sampling(layout))
    duration = np.clip(inside / INTERIOR_KM, 0.2, 1.0)
    zr = np.asarray(ridge, np.float64).reshape(shape)
    relief = np.maximum(zr - np.asarray(valley_floor, np.float64).reshape(shape), 0.0)
    lo, hi = TROUGH_RELIEF_M
    trough = np.clip((relief - lo) / (hi - lo), 0.0, 1.0)
    depth = (1.0 - trough) * SCOUR_SHEET_M + trough * np.minimum(
        SCOUR_TROUGH_SHARE * relief, SCOUR_TROUGH_MAX_M
    )
    hx, hy = layout.centers()
    noise = FractalNoise(Stream(seed, "lakes/glacial_scour"), NOISE_KM, NOISE_AMP)
    hx, hy = np.broadcast_to(hx, shape), np.broadcast_to(hy, shape)
    u = np.clip(noise(hx, hy) / 0.5, 0.0, 1.0)
    out = np.where(lgm, depth * duration * u, 0.0)
    return (
        out.ravel(),
        np.where(lgm, duration, 0.0).ravel(),
        {
            "scoured_hexes": int((out > 1.0).sum()),
            "mean_scour_m": round(float(out[out > 1.0].mean()), 2) if (out > 1.0).any() else 0.0,
            "lgm_hexes": int(lgm.sum()),
        },
    )
