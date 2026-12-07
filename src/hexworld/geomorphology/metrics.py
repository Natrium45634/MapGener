"""Physically scaled morphometry of the land surface (GM-03).

Windows are discs of a physical radius (km), never a number of hexes. Land-only: ocean
depths never enter a land metric (T24). Disc sums are FFT convolutions of the hex raster
with a disc of the radius on the physical column/row steps (0.866 d / d); the half-row shift
of odd columns is an approximation of at most half a spacing at the disc rim. Quantiles
(P10/P50/P90) come from merged area histograms (``landscape.morphometry.window_stats``,
50 m bins: error +-25 m), never from an average of per-hex quantiles.

A window with radius below ``LOW_SUPPORT_SPACINGS`` hex spacings is ``low_support``
(Codex 295): its value is computed but flagged, and the classifier does not treat it as a
reliable form.

Definitions (units in the names):

* ``relief_<role>`` = P90 - P10 of land heights in the disc, m;
* ``tpi_<role>`` = h - mean, m; ``dev_<role>`` = tpi / max(std_R, EPS_H_M) (DEV-like, locally
  normalised; *not* a z-score of the TPI field);
* ``grad_deg``: least-squares plane z = a + bx + cy through the hex and its land
  neighbours (>= 3 points with rank 3), slope = atan(sqrt(b^2 + c^2)); NaN otherwise;
* ``edge_grade``: max |h_j - h_i| / d over land neighbours (dimensionless; 1000 m over
  25 km = 0.04 = 40 m/km = 2.29 deg, T23) - a step between hex means, not a hillslope;
* ``rugged_m``: RMS(h_j - h_i) over land neighbours (the "neighbour RMS" variant);
* ``flat_frac_<role>``: area share of the disc land with grad_deg < flat_deg(spacing);
* ``upper_flat_frac_<role>``: share of flat hexes among the hexes of the disc lying above
  their own disc median (approximation of "flat area in the upper part of the range");
* ``ridge_axis_deg``: axial bearing [0, 180) of the structure-tensor minor axis of the
  height gradient in the meso disc (ridge/valley trend), NaN where isotropic.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.signal import fftconvolve

from ..landscape.morphometry import _disc_kernel, window_stats

#: candidate radii of the three scale roles (TZ GM-03: 50 / 150 / 500 km), widened on
#: coarse grids so a window never drops below the resolvable 2 spacings
RADII_KM = {"loc": 50.0, "meso": 150.0, "macro": 500.0}
MIN_SPACINGS = {"loc": 2.0, "meso": 4.0, "macro": 10.0}
LOW_SUPPORT_SPACINGS = 4.0
FLAT_DEG = 0.25  # at the 50 km reference spacing


def flat_deg(spacing_km: float) -> float:
    """Scale-aware "flat" slope: the slope between hex centres of a self-similar rough
    surface falls as L^(H-1); with H ~ 0.5 the threshold is 0.25 deg x (50 km / s)^0.5
    (0.35 deg at 25 km, 0.2 deg at 75 km), so a dissected plateau stays a plateau at every
    resolution (T55)."""
    return FLAT_DEG * math.sqrt(50.0 / max(spacing_km, 1e-6))


EPS_H_M = 25.0


def _conv(a, k):
    return fftconvolve(a, k, mode="same")


def disc_mean(v, valid, spacing_km, radius_km):
    """Mean of ``v`` over the valid hexes of a disc; also the valid count share."""
    k = _disc_kernel(radius_km, spacing_km * math.sqrt(3.0) / 2.0, spacing_km)
    w = valid.astype(np.float64)
    s = _conv(np.where(valid, v, 0.0), k)
    n = np.maximum(_conv(w, k), 0.0)
    tot = max(float(k.sum()), 1.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(n > 0.5, s / np.maximum(n, 1e-9), np.nan)
    return m, n / tot


def plane_fit(z, land, g):
    """Plane fit through the hex and its land neighbours: (grad_deg, aspect unit vector)."""
    n = g.n
    zz = z.ravel().astype(np.float64)
    lm = land.ravel()
    sx = np.zeros(n)
    sy = np.zeros(n)
    sxx = np.zeros(n)
    syy = np.zeros(n)
    sxy = np.zeros(n)
    sz = np.zeros(n)
    sxz = np.zeros(n)
    syz = np.zeros(n)
    cnt = np.ones(n)
    sz += np.where(lm, zz, 0.0)
    d_m = g.spacing_km * 1000.0
    for d in range(6):
        j = g.nb[:, d]
        ok = lm & (j >= 0)
        ok[ok] &= lm[j[ok]]
        dx, dy = g.dirs[d] * d_m
        dz = np.zeros(n)
        dz[ok] = zz[j[ok]]
        f = ok.astype(np.float64)
        cnt += f
        sx += f * dx
        sy += f * dy
        sxx += f * dx * dx
        syy += f * dy * dy
        sxy += f * dx * dy
        sz += dz
        sxz += dz * dx
        syz += dz * dy
    # normal equations of z = a + b x + c y (centre at x = y = 0)
    A = np.stack(
        [
            np.stack([cnt, sx, sy], -1),
            np.stack([sx, sxx, sxy], -1),
            np.stack([sy, sxy, syy], -1),
        ],
        -2,
    )
    rhs = np.stack([sz, sxz, syz], -1)
    det = np.linalg.det(A)
    good = lm & (cnt >= 3) & (np.abs(det) > 1e-6 * d_m**4)
    sol = np.full((n, 3), np.nan)
    if good.any():
        sol[good] = np.linalg.solve(A[good], rhs[good][..., None])[..., 0]
    b, c = sol[:, 1], sol[:, 2]
    grad = np.degrees(np.arctan(np.hypot(b, c)))
    return grad.reshape(z.shape), b.reshape(z.shape), c.reshape(z.shape)


def neighbour_steps(z, land, g):
    """(edge_grade max, rugged RMS m, land-neighbour count) over real hex edges."""
    n = g.n
    zz = z.ravel().astype(np.float64)
    lm = land.ravel()
    mx = np.zeros(n)
    s2 = np.zeros(n)
    cnt = np.zeros(n)
    for d in range(6):
        j = g.nb[:, d]
        ok = lm & (j >= 0)
        ok[ok] &= lm[j[ok]]
        dz = np.zeros(n)
        dz[ok] = zz[j[ok]] - zz[ok]
        mx = np.maximum(mx, np.abs(dz))
        s2 += dz * dz
        cnt += ok
    grade = mx / (g.spacing_km * 1000.0)
    with np.errstate(invalid="ignore"):
        rug = np.where(cnt > 0, np.sqrt(s2 / np.maximum(cnt, 1)), np.nan)
    grade = np.where(lm, grade, np.nan)
    rug = np.where(lm, rug, np.nan)
    return grade.reshape(z.shape), rug.reshape(z.shape), cnt.reshape(z.shape)


def scale_radii(spacing_km: float) -> dict:
    """Radius of every scale role on a grid of ``spacing_km`` (km)."""
    return {k: max(r, MIN_SPACINGS[k] * spacing_km) for k, r in RADII_KM.items()}


def morphometry(z, land, g, radii=None, report=None) -> dict:
    """All per-hex metrics of the land surface ``z`` (m above the datum; NaN = unknown).

    Keys carry the scale role (``relief_loc``, ``tpi_macro`` ...); ``support`` gives the
    radius, spacings and the ``low_support`` flag of every role."""
    s = g.spacing_km
    radii = radii or scale_radii(s)
    valid = land & np.isfinite(z)
    zf = np.where(valid, z, 0.0).astype(np.float64)
    out: dict = {"radii_km": {k: float(r) for k, r in radii.items()}, "support": {}}
    grad, b, c = plane_fit(np.where(valid, z, np.nan), valid, g)
    out["grad_deg"] = grad.astype(np.float32)
    out["grad_m_per_km"] = (1000.0 * np.tan(np.radians(grad))).astype(np.float32)
    grade, rug, ncnt = neighbour_steps(zf, valid, g)
    out["edge_grade"] = grade.astype(np.float32)
    out["rugged_m"] = rug.astype(np.float32)
    out["land_neighbours"] = ncnt.astype(np.uint8)
    flat = valid & (np.nan_to_num(grad, nan=90.0) < flat_deg(g.spacing_km))
    for i, (tag, r) in enumerate(radii.items()):
        mean, share = disc_mean(zf, valid, s, r)
        m2, _ = disc_mean(zf * zf, valid, s, r)
        std = np.sqrt(np.maximum(m2 - mean * mean, 0.0))
        ws = window_stats(np.where(valid, z, np.nan), valid, s, r, quantiles=(0.1, 0.5, 0.9))
        p10, p50, p90 = ws["q"][0.1], ws["q"][0.5], ws["q"][0.9]
        out[f"mean_{tag}"] = np.where(valid, mean, np.nan).astype(np.float32)
        out[f"tpi_{tag}"] = np.where(valid, z - mean, np.nan).astype(np.float32)
        out[f"dev_{tag}"] = np.where(valid, (z - mean) / np.maximum(std, EPS_H_M), np.nan).astype(
            np.float32
        )
        out[f"relief_{tag}"] = np.where(valid, p90 - p10, np.nan).astype(np.float32)
        out[f"p50_{tag}"] = np.where(valid, p50, np.nan).astype(np.float32)
        out[f"land_share_{tag}"] = np.where(valid, share, np.nan).astype(np.float32)
        ff, _ = disc_mean(flat.astype(np.float64), valid, s, r)
        out[f"flat_frac_{tag}"] = np.where(valid, ff, np.nan).astype(np.float32)
        # p50 is a 50 m bin centre: compare within half a bin (no false 'below median')
        upper = valid & (z >= p50 - 0.5 * (ws.get("error_m") or 0.0) * 2.0)
        uf_n, _ = disc_mean((flat & upper).astype(np.float64), valid, s, r)
        u_n, _ = disc_mean(upper.astype(np.float64), valid, s, r)
        with np.errstate(invalid="ignore", divide="ignore"):
            uf = np.where(u_n > 1e-6, uf_n / np.maximum(u_n, 1e-9), np.nan)
        out[f"upper_flat_frac_{tag}"] = np.where(valid, uf, np.nan).astype(np.float32)
        out[f"relief_ratio_{tag}"] = (out[f"relief_{tag}"] / (2000.0 * r)).astype(np.float32)
        out["support"][tag] = {
            "radius_km": float(r),
            "spacings": float(r / s),
            "low_support": bool(r < LOW_SUPPORT_SPACINGS * s),
            "quantile_error_m": ws.get("error_m"),
            "quantile_block": int(ws.get("block", 1) or 1),
        }
        if report:
            report(f"morphometry R={tag} km", (i + 1) / (len(radii) + 2))
    # ridge / valley trend: structure tensor of the plane-fit gradient in the meso disc
    bb = np.nan_to_num(b)
    cc = np.nan_to_num(c)
    rm = radii["meso"]
    jxx, _ = disc_mean(bb * bb, valid, s, rm)
    jyy, _ = disc_mean(cc * cc, valid, s, rm)
    jxy, _ = disc_mean(bb * cc, valid, s, rm)
    theta = 0.5 * np.arctan2(2 * jxy, jxx - jyy)  # dominant gradient direction
    aniso = np.sqrt((jxx - jyy) ** 2 + 4 * jxy**2) / np.maximum(jxx + jyy, 1e-12)
    # ridges run across the dominant gradient; y points south, so a bearing from north
    # clockwise of the axis (dx, dy) is atan2(dx, -dy)
    ax = theta + math.pi / 2
    bearing = np.degrees(np.arctan2(np.cos(ax), -np.sin(ax))) % 180.0
    out["ridge_axis_deg"] = np.where(valid & (aniso > 0.3), bearing, np.nan).astype(np.float32)
    out["anisotropy"] = np.where(valid, aniso, np.nan).astype(np.float32)
    return out


def shore_distance_km(ocean, g):
    """Approximate distance from every hex to the nearest open-water hex, km (Euclidean
    on the physical column/row steps; the odd-column half-row shift is ignored)."""
    from scipy import ndimage

    if not ocean.any():
        return np.full(ocean.shape, np.inf, dtype=np.float32)
    d = ndimage.distance_transform_edt(
        ~ocean, sampling=(g.spacing_km, g.spacing_km * math.sqrt(3.0) / 2.0)
    )
    return d.astype(np.float32)
