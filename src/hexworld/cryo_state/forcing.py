"""CSE C2 (fix cycle): the cryosphere forcing on the land columns only.

``cryo.stage.build`` assembles the monthly forcing (12, N) over the whole grid, ocean
included, and the cryosphere geometry graph. The STATE path needs neither the ocean columns
nor the graph: this module evaluates the same expressions, element by element, on the land
columns only. Every operation is elementwise (no reduction across cells), so each land value
is bit-identical to the full-grid one; ``tools/cse/c2_fix_check.py`` checks it on worlds.
Global and compact indices: column ``k`` is cell ``on[k]``.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..cryo.smb import SMBParams, sublimation_monthly


@dataclass
class LandForcing:
    n: int
    on: np.ndarray  # (m,) global cell index of every column (the core's support)
    land: np.ndarray  # (n,) bool support mask (land with a valid forcing)
    t_m: np.ndarray  # (12, m)
    p_m: np.ndarray
    sub_m: np.ndarray
    lat_deg: np.ndarray  # (m,)
    sigma_m: np.ndarray
    z_m: np.ndarray  # (m,) mean bare surface above sea level
    invalid: dict
    sublimation_scheme: str


def cell_area_m2(layout, lat_deg, planet: bool) -> np.ndarray:
    """(n,) cell area of ``cryo.geometry.build`` without building the edge graph."""
    from .. import hexgrid

    n = int(layout.width) * int(layout.height)
    L = float(layout.spacing_km) * 1000.0
    area_planar = 1.5 * hexgrid.SQRT3 * (L / hexgrid.SQRT3) ** 2
    if planet and lat_deg is not None:
        h = int(layout.height)
        lat = np.radians(np.asarray(lat_deg, dtype=np.float64).ravel())
        half = 0.5 * np.pi / max(h, 1)
        lat_c = np.clip(lat, -0.5 * np.pi + half, 0.5 * np.pi - half)
        strip = (np.sin(lat_c + half) - np.sin(lat_c - half)) / (2.0 * half)
        return area_planar * strip
    return np.full(n, area_planar)


def build_land(config, project) -> LandForcing:
    """The forcing of ``cryo.stage.build`` restricted to the land columns."""
    lay = project.layout
    n = lay.width * lay.height
    L = project.hydro.layers
    Mo = project.env.monthly
    flat = lambda a: np.asarray(a).ravel()  # noqa: E731
    sea = float(getattr(project.hydro, "sea_level_m", 0.0) or 0.0)
    ocean = flat(L["ocean_mask"]).astype(bool)
    land = ~ocean
    on = np.nonzero(land)[0]

    def cols(a12):
        return np.asarray(a12).reshape(12, n)[:, on].astype(np.float64)

    t_m = cols(Mo["temperature_monthly_c"])
    p_raw = cols(Mo["precip_monthly_mm"])
    pet_raw = cols(Mo["pet_monthly_mm"])
    z = flat(L["elevation_m"])[on].astype(np.float64) - sea
    lat = flat(L["latitude_deg"])[on].astype(np.float64)
    H = project.hist.layers if getattr(project, "hist", None) is not None else {}
    if "local_relief_m" in H:
        sigma = np.nan_to_num(flat(H["local_relief_m"])[on].astype(np.float64)) / 3.29
    else:
        sigma = np.zeros(on.size)
    tc = config.topoclimate
    E = project.env.layers
    wet = np.maximum(np.nan_to_num(p_raw), 0.0) / np.maximum(np.nan_to_num(pet_raw), 5.0)
    rh_in = np.clip(tc.rh_inland + 0.12 * np.log(np.clip(wet, 0.03, 8.0)), 0.15, 0.92)
    mar = (
        np.nan_to_num(flat(E["coastal_marine_influence"])[on].astype(np.float64))
        if ("coastal_marine_influence" in E)
        else np.zeros(on.size)
    )
    rh = np.clip(rh_in + (tc.rh_marine - rh_in) * mar[None, :], 0.05, 1.0)
    del wet, rh_in
    if "wind_u_ms" in L and "wind_v_ms" in L:
        wind = np.hypot(
            np.nan_to_num(flat(L["wind_u_ms"])[on].astype(np.float64)),
            np.nan_to_num(flat(L["wind_v_ms"])[on].astype(np.float64)),
        )
        sub_m, scheme = sublimation_monthly(t_m, pet_raw, SMBParams(), rh, wind, np.maximum(z, 0))
    else:
        sub_m, scheme = sublimation_monthly(t_m, np.nan_to_num(pet_raw), SMBParams())
    del rh, pet_raw
    bad = (
        ~np.isfinite(t_m).all(axis=0)
        | ~np.isfinite(p_raw).all(axis=0)
        | (p_raw < 0).any(axis=0)
        | ~np.isfinite(sub_m).all(axis=0)
        | ~np.isfinite(z)
    )
    invalid = {"cells": int(bad.sum()), "first": on[np.nonzero(bad)[0][:10]].tolist()}
    if bad.sum() > max(10, 0.01 * land.sum()):
        raise ValueError(f"cryosphere: invalid forcing on {int(bad.sum())} land cells")
    keep = ~bad
    support = np.zeros(n, bool)
    support[on[keep]] = True
    if not keep.all():
        on = on[keep]
        t_m, p_raw, sub_m = t_m[:, keep], p_raw[:, keep], sub_m[:, keep]
        z, lat, sigma = z[keep], lat[keep], sigma[keep]
    return LandForcing(n, on, support, t_m, p_raw, sub_m, lat, sigma, z, invalid, scheme)
