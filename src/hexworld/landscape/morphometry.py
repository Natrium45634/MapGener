"""Multi-scale relief of the land surface and the morphometric terrain class (TZ 6.1 §3).

Windows are discs of a *physical* radius (km of the profile: local / meso / macro), never a
number of hexes or a zoom level. A radius below ``min_resolved_radius_center_spacings`` hex
spacings is not resolvable on the grid: the metric is ``unresolved_at_scale`` (NaN with the
reason), and the sub-hex hypsometry of the 4.7 terrain units stands in for the local scale
where it exists (``source = terrain_units``).

Robust relief ``Q95 - Q05`` is computed from **merged area histograms** of the land heights
(bin width ``BIN_M``; the quantile error is half a bin), never from an average of per-hex
quantiles (T22). Large windows are evaluated on blocks of ``f x f`` hexes so the disc spans
at least ~5 blocks; the result is then the value of the block a hex lies in (declared
support ``f * spacing``). Bathymetry never enters a land metric.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import ndimage
from scipy.signal import fftconvolve

BIN_M = 50.0
#: height bins convolved together (memory: BIN_CHUNK x grid x 16 bytes)
BIN_CHUNK = 12
TERRAIN_CLASSES = (
    "plain",
    "hills",
    "plateau",
    "foothills",
    "mountains",
    "valley_floor",
    "basin_floor",
    "escarpment",
    "coastal_lowland",
    "other",
)


def _blocks(arr, f, fill):
    h, w = arr.shape
    H, W = -(-h // f) * f, -(-w // f) * f
    out = np.full((H, W), fill, dtype=arr.dtype)
    out[:h, :w] = arr
    return out.reshape(H // f, f, W // f, f)


def _disc_kernel(radius_km, dx_km, dy_km):
    rx, ry = radius_km / dx_km, radius_km / dy_km
    nx, ny = int(math.floor(rx)), int(math.floor(ry))
    yy, xx = np.mgrid[-ny : ny + 1, -nx : nx + 1]
    return (((xx * dx_km) ** 2 + (yy * dy_km) ** 2) <= radius_km**2).astype(np.float32)


def window_stats(z, land, spacing_km, radius_km, min_spacings=2.0, quantiles=(0.05, 0.5, 0.95)):
    """Land-only quantiles, mean and land share in a disc of ``radius_km`` around every hex.

    Returns a dict of (H, W) arrays (NaN where not resolvable) plus ``support_km`` and
    ``status``."""
    h, w = z.shape
    if radius_km < min_spacings * spacing_km:
        nan = np.full((h, w), np.nan, dtype=np.float32)
        return {
            "q": {q: nan for q in quantiles},
            "mean": nan,
            "land_share": nan,
            "support_km": spacing_km,
            "status": "unresolved_at_scale",
            "error_m": None,
        }
    f = max(1, int(radius_km // (5.0 * spacing_km)))
    zl = np.where(land, z, np.nan).astype(np.float64)
    finite = np.isfinite(zl)
    if not finite.any():
        nan = np.full((h, w), np.nan, dtype=np.float32)
        return {
            "q": {q: nan for q in quantiles},
            "mean": nan,
            "land_share": nan,
            "support_km": f * spacing_km,
            "status": "no_land",
            "error_m": None,
        }
    lo = math.floor(np.nanmin(zl) / BIN_M) * BIN_M
    hi = math.ceil(np.nanmax(zl) / BIN_M) * BIN_M + BIN_M
    nb = int(round((hi - lo) / BIN_M))
    b = np.where(finite, np.clip((np.nan_to_num(zl, nan=lo) - lo) // BIN_M, 0, nb - 1), -1).astype(
        np.int64
    )
    blk = _blocks(b, f, -1)
    hc, wc = blk.shape[0], blk.shape[2]
    flat = blk.transpose(0, 2, 1, 3).reshape(hc * wc, f * f)
    rows = np.repeat(np.arange(hc * wc), f * f)
    vals = flat.ravel()
    ok = vals >= 0
    hist = np.zeros((nb, hc * wc), dtype=np.float32)
    np.add.at(hist, (vals[ok], rows[ok]), 1.0)
    hist = hist.reshape(nb, hc, wc)
    # physical size of a block: columns 1.5 * side = 0.866 spacing, rows = spacing
    k = _disc_kernel(radius_km, f * spacing_km * math.sqrt(3.0) / 2.0, f * spacing_km)
    # the merged histograms are convolved a few bins at a time (bounded memory on large
    # worlds); the running cumulative count gives each quantile's bin exactly as one pass
    total = np.maximum(fftconvolve(hist.sum(axis=0), k, mode="same"), 0.0)
    cum = np.zeros((hc, wc))
    idx = {q: np.full((hc, wc), nb - 1, dtype=np.int64) for q in quantiles}
    found = {q: np.zeros((hc, wc), dtype=bool) for q in quantiles}
    for b0 in range(0, nb, BIN_CHUNK):
        part = np.maximum(
            fftconvolve(hist[b0 : b0 + BIN_CHUNK], k[None], mode="same", axes=(1, 2)), 0.0
        )
        for j in range(part.shape[0]):
            cum += part[j]
            for q in quantiles:
                hit = ~found[q] & (cum >= q * total - 1e-6)
                idx[q][hit] = b0 + j
                found[q] |= hit
        del part
    centres = lo + (np.arange(nb) + 0.5) * BIN_M
    out_q = {}
    for q in quantiles:
        val = centres[idx[q]].astype(np.float32)
        val = np.where(total > 0.5, val, np.nan)
        out_q[q] = np.repeat(np.repeat(val, f, 0), f, 1)[:h, :w]
    # land-weighted mean and land share (block-exact sums, same disc)
    zs = np.where(finite, zl, 0.0)
    sblk = _blocks(zs, f, 0.0).sum(axis=(1, 3))
    nblk = _blocks(finite.astype(np.float64), f, 0.0).sum(axis=(1, 3))
    cblk = _blocks(np.ones_like(zs), f, 0.0).sum(axis=(1, 3))
    s_c = fftconvolve(sblk, k, mode="same")
    n_c = np.maximum(fftconvolve(nblk, k, mode="same"), 0.0)
    a_c = np.maximum(fftconvolve(cblk, k, mode="same"), 1e-9)
    mean = np.where(n_c > 0.5, s_c / np.maximum(n_c, 1e-9), np.nan)
    up = lambda a: np.repeat(np.repeat(a, f, 0), f, 1)[:h, :w].astype(np.float32)  # noqa: E731
    return {
        "q": out_q,
        "mean": up(mean),
        "land_share": up(n_c / a_c),
        "support_km": f * spacing_km,
        "status": "resolved" if f == 1 else "block_support",
        "error_m": BIN_M / 2.0,
        "block": f,
    }


def disc_any(mask, spacing_km, radius_km):
    """True where any ``mask`` hex lies within ``radius_km`` (same disc, hex support)."""
    k = _disc_kernel(radius_km, spacing_km * math.sqrt(3.0) / 2.0, spacing_km)
    return fftconvolve(mask.astype(np.float32), k, mode="same") > 0.5


def max_neighbour_drop(z, land):
    """Largest height drop to a land neighbour (8-neighbourhood of the offset grid), m."""
    zl = np.where(land, z, np.nan)
    lowest = ndimage.minimum_filter(np.where(land, z, np.inf), size=3, mode="nearest")
    return np.where(land, zl - lowest, np.nan)


def terrain_class(m: dict, prof: dict):
    """Morphometric terrain class code per hex (index into TERRAIN_CLASSES, -1 unknown)
    plus an ``ambiguous`` flag where a threshold is crossed without supporting structure."""
    p = prof["morphometry"]
    local, meso = m["local_relief_m"], m["meso_relief_m"]
    gentle = m["gentle_fraction"]
    land = m["land"]
    massif = m["massif"]
    dissected = m["dissected_fraction"]
    tpi_macro = m["macro_tpi_m"]
    z = m["z"]
    cls = np.full(land.shape, -1, dtype=np.int16)
    amb = np.zeros(land.shape, dtype=bool)
    C = {k: i for i, k in enumerate(TERRAIN_CLASSES)}
    known_meso = np.isfinite(meso)
    rugged_struct = massif | (np.nan_to_num(dissected) >= p["mountain_min_dissected_fraction"])
    mount = (
        land
        & known_meso
        & (meso >= p["mountain_min_meso_relief_m"])
        & (rugged_struct | (meso >= 1.6 * p["mountain_min_meso_relief_m"]))
    )
    amb |= land & known_meso & (meso >= p["mountain_min_meso_relief_m"]) & ~mount
    plain = (
        land
        & known_meso
        & (meso <= p["plain_max_meso_relief_m"])
        & (~np.isfinite(local) | (local <= p["plain_max_local_relief_m"]))
        & (~np.isfinite(gentle) | (gentle >= p["plain_min_gentle_fraction"]))
    )
    plateau = (
        land
        & known_meso
        & (meso <= 1.2 * p["plain_max_meso_relief_m"])
        & np.isfinite(tpi_macro)
        & (tpi_macro >= 300.0)
        & (z >= 500.0)
    )
    basin = land & m["closed_or_structural_basin"] & np.isfinite(tpi_macro) & (tpi_macro < -50.0)
    basin &= ~mount
    coastal = (
        land
        & m["near_ocean"]
        & (z <= 100.0)
        & (~known_meso | (meso <= p["plain_max_meso_relief_m"]))
    )
    near_mount = m["near_mountains"]
    mid = land & known_meso & ~mount & ~plain & ~plateau
    foot = mid & near_mount
    hills = mid & ~near_mount
    cls[hills] = C["hills"]
    cls[foot] = C["foothills"]
    cls[plain] = C["plain"]
    cls[coastal & (cls == C["plain"])] = C["coastal_lowland"]
    cls[plateau] = C["plateau"]
    cls[basin & ~plateau] = C["basin_floor"]
    cls[mount] = C["mountains"]
    esc = land & (cls == C["plateau"]) & (m["max_drop_m"] >= 500.0)
    cls[esc] = C["escarpment"]
    other = land & (cls < 0) & known_meso
    cls[other] = C["other"]
    return cls, amb


def morphometry(project, prof: dict) -> dict:
    """Per-hex relief metrics (land only) of the final surface and the terrain class."""
    lay = project.layout
    L = project.hydro.layers
    z = np.asarray(L["elevation_m"], dtype=np.float64)
    land = np.asarray(L["land_mask"], dtype=bool)
    radii = prof["physical_radii_km"]
    mins = prof["minimum_resolved_radius_center_spacings"]
    out = {"land": land, "z": z, "status": {}}
    loc = window_stats(z, land, lay.spacing_km, radii["local"], mins)
    meso = window_stats(z, land, lay.spacing_km, radii["meso"], mins)
    mac = window_stats(z, land, lay.spacing_km, radii["macro"], mins)
    topo = getattr(project, "topo", None)
    local = loc["q"][0.95] - loc["q"][0.05]
    src_local = loc["status"]
    if loc["status"] == "unresolved_at_scale" and topo is not None and "hyps_q95_m" in topo.layers:
        # the sub-hex hypsometry of the terrain units (4.7) spans one hex: a local-scale
        # robust relief on its own support (hex spacing), not the requested radius
        local = (
            np.asarray(topo.layers["hyps_q95_m"]) - np.asarray(topo.layers["hyps_q05_m"])
        ).astype(np.float32)
        local = np.where(land, local, np.nan)
        src_local = "terrain_units_subhex_hypsometry (support = 1 hex)"
    out["local_relief_m"] = local
    out["meso_relief_m"] = meso["q"][0.95] - meso["q"][0.05]
    out["macro_relief_m"] = mac["q"][0.95] - mac["q"][0.05]
    out["macro_tpi_m"] = np.where(land, z - mac["mean"], np.nan)
    out["meso_tpi_m"] = np.where(land, z - meso["mean"], np.nan)
    out["status"] = {
        "local": src_local,
        "meso": meso["status"],
        "macro": mac["status"],
        "support_km": {
            "local": loc["support_km"],
            "meso": meso["support_km"],
            "macro": mac["support_km"],
        },
        "quantile_error_m": BIN_M / 2.0,
    }
    # slopes of the joint terrain units (area weighted inside each hex)
    n = lay.width * lay.height
    gentle = np.full(n, np.nan)
    dissected = np.full(n, np.nan)
    if topo is not None and topo.units["unit_hex"].size:
        U = topo.units
        dry = U["unit_surface_type"] == 0
        uh = U["unit_hex"][dry].astype(np.int64)
        w = U["unit_weight_hex"][dry].astype(np.float64)
        s = U["slope_deg"][dry].astype(np.float64)
        tot = np.bincount(uh, weights=w, minlength=n)
        g = np.bincount(uh, weights=w * (s < prof["morphometry"]["gentle_slope_deg"]), minlength=n)
        d = np.bincount(uh, weights=w * (s >= 15.0), minlength=n)
        ok = tot > 0
        gentle[ok] = g[ok] / tot[ok]
        dissected[ok] = d[ok] / tot[ok]
    shape = (lay.height, lay.width)
    out["gentle_fraction"] = gentle.reshape(shape)
    out["dissected_fraction"] = dissected.reshape(shape)
    H = project.hist.layers
    out["massif"] = land & (
        (np.asarray(H.get("mountain_class", np.zeros(shape))) > 0)
        | (np.asarray(H.get("mountain_system_id", -np.ones(shape))) >= 0)
    )
    endo = np.asarray(L.get("endorheic_mask", np.zeros(shape, bool)), dtype=bool)
    tb = getattr(project, "terrain", None)
    struct = (
        (np.asarray(tb.layers["basin_id"]) >= 0)
        if tb is not None and "basin_id" in tb.layers
        else np.zeros(shape, bool)
    )
    out["closed_or_structural_basin"] = endo | struct
    ocean = np.asarray(L["ocean_mask"], dtype=bool)
    out["near_ocean"] = disc_any(ocean, lay.spacing_km, 1.6 * lay.spacing_km)
    out["max_drop_m"] = max_neighbour_drop(z, land)
    # terrain class needs "near mountains": two passes (mountains first, then foothills)
    tmp = dict(out)
    tmp["near_mountains"] = np.zeros(shape, dtype=bool)
    cls0, _ = terrain_class(tmp, prof)
    mount = cls0 == TERRAIN_CLASSES.index("mountains")
    out["near_mountains"] = (
        disc_any(mount, lay.spacing_km, max(radii["meso"], 2 * lay.spacing_km)) & ~mount
    )
    cls, amb = terrain_class(out, prof)
    out["terrain"] = cls
    out["ambiguous"] = amb
    # intermontane: a basin floor with mountains on its macro horizon
    share = np.where(
        land,
        fftconvolve(
            mount.astype(np.float32),
            _disc_kernel(radii["macro"], lay.spacing_km * math.sqrt(3) / 2, lay.spacing_km),
            mode="same",
        ),
        0.0,
    )
    kk = _disc_kernel(radii["macro"], lay.spacing_km * math.sqrt(3) / 2, lay.spacing_km).sum()
    out["mountain_share_macro"] = (share / max(kk, 1.0)).astype(np.float32)
    return out
