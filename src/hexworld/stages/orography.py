"""GWC-C1 / HYD-C03: conservative orographic redistribution of the hex precipitation.

The hex-scale windward / leeward correction of :func:`stages.climate.hex_climate`
(``legacy``) multiplies the sampled precipitation by a slope factor: it moves rain onto
windward slopes, but it also **creates or destroys water** (the factor does not average to
one over the land). ``conservative_v1`` keeps the legacy factor as the signal of where the
water wants to go and moves only water that exists:

* per period (season) and land cell ``i``: input ``M0_i = P0_i * A_i * 1e-3`` (m3; P in mm,
  A the physical cell area in m2), the legacy candidate ``Praw_i`` gives the wish
  ``dM_i = (Praw_i - P0_i) * A_i * 1e-3``;
* a leeward cell (``dM < 0``) is a **donor** with the budget ``D_i = min(M0_i, -dM_i)``, a
  windward cell (``dM > 0``) a **receiver** with the demand ``U_i = dM_i``;
* a donor sends to the receivers within ``radius_km`` (true centre distances, flat-top odd-q
  geometry; east-west scaled by cos(latitude) on a planet, whose columns wrap), in
  proportion to ``K(d) * w_dir * U_j`` with ``K = exp(-d^2 / (2 sigma^2))``; ``w_dir`` prefers
  receivers upwind of the donor (the rain a rain shadow misses fell on the slopes upwind of
  it): ``w_dir = 1 - cos(angle(receiver - donor, wind at the donor))``, 2 upwind, 1 across,
  0 downwind, 1 everywhere where the wind is calm;
* a receiver accepts at most its demand (the share it cannot take stays with the donors),
  a donor sends at most its budget; ``ITERATIONS`` bounded rounds offer the remaining
  budgets to the remaining demands (no water is relayed: a donor never receives);
* ``M1 = M0 + accepted - sent``; nothing is rescaled afterwards, the sea is untouched, the
  window is closed (no flux through its edge; a planet wraps east-west).

Each transfer has a donor and a receiver and is counted with opposite signs, so the water
of the land is kept by construction (the residual is float64 rounding). Demand without a
donor in reach stays unmet and budget without a receiver stays where it is: both are
reported (``unmet_receiver_demand_m3``, ``unused_donor_budget_m3``), they are calibration
signals, not losses. This redistributes given precipitation; it does not model the vapour
transport of the atmosphere (that is the world-raster moisture model).
"""

from __future__ import annotations

import functools
import math
import time
from dataclasses import dataclass

import numpy as np

from .. import hexgrid

ALGORITHM_VERSION = "conservative_v1"
SCHEMA = "orography-diag/1"
MODES = ("legacy", "conservative_v1", "conservative_v1_1")
#: the algorithm behind each conservative mode (the diagnostics and the cache keys)
ALGORITHMS = {"conservative_v1": ALGORITHM_VERSION, "conservative_v1_1": "conservative_v1_1"}
#: bounded offer rounds (fixed, not a calibration knob)
ITERATIONS = 3
#: strength of the upwind preference (1: cardioid 0..2; 0 would be isotropic)
WIND_BIAS = 1.0
#: a wind slower than this is calm (isotropic weights), m/s
CALM_MS = 0.1


class OrographyError(ValueError):
    """Invalid input of the conservative redistribution (never silently zeroed)."""


@dataclass(frozen=True)
class OrographySpec:
    """What :func:`hex_climate` needs to know about the orographic mode."""

    mode: str = "legacy"
    sigma_km: float = 120.0
    radius_km: float = 360.0
    planet: bool = False

    @property
    def conservative(self) -> bool:
        return self.mode != "legacy"


def legacy_candidate(p_world, u, v, gxh, gyh, sea, rate):
    """The legacy hex-scale windward / leeward factor of :func:`stages.climate.hex_climate`:
    the ascent ``u . grad(h)`` of the hex relief, band-passed between Gaussians of 1 and 3
    hexes (index units), as ``p * clip(1 + rate * tanh(anomaly / 0.004), 0.4, 1.6)`` on land.
    Kept bit for bit: the ``legacy`` mode and the candidate of ``conservative_v1``."""
    from scipy import ndimage

    w_hex = (u * gxh + v * gyh) / 1000.0  # m/s (gradient is per km)
    anomaly = ndimage.gaussian_filter(w_hex, 1.0) - ndimage.gaussian_filter(w_hex, 3.0)
    p = p_world * np.clip(1.0 + rate * np.tanh(anomaly / 0.004), 0.4, 1.6)
    return np.where(sea, p_world, p)


@functools.lru_cache(maxsize=4)
def _ls_stencil(w: int, h: int, wrap: bool):
    """Neighbour tables of :func:`hex_gradient_ls` for a grid (they depend only on it):
    per direction the flat neighbour index and its validity, and the 2x2 normal matrix."""
    units = hexgrid.direction_unit_vectors()
    cols = np.arange(w, dtype=np.int64)[None, :]
    rows = np.arange(h, dtype=np.int64)[:, None]
    n = w * h
    sxx = np.zeros(n)
    sxy = np.zeros(n)
    syy = np.zeros(n)
    dirs = []
    for d in range(6):
        ncol, nrow = hexgrid.offset_neighbor(cols, rows, d)
        ncol = np.broadcast_to(ncol, (h, w))
        nrow = np.broadcast_to(nrow, (h, w))
        if wrap:
            ncol = ncol % w
        valid = ((ncol >= 0) & (ncol < w) & (nrow >= 0) & (nrow < h)).ravel()
        nb = np.where(valid, (nrow * w + ncol).ravel(), 0)
        ux, uy = units[d]
        vf = valid.astype(np.float64)
        sxx += vf * (ux * ux)
        sxy += vf * (ux * uy)
        syy += vf * (uy * uy)
        dirs.append((nb, valid, ux, uy))
    det = sxx * syy - sxy * sxy
    ok = det > 1e-9
    safe = np.where(ok, det, 1.0)
    for a in (sxx, sxy, syy, ok, safe):
        a.setflags(write=False)
    return tuple(dirs), sxx, sxy, syy, ok, safe


def hex_gradient_ls(values, layout, wrap: bool = False):
    """Least-squares gradient (per km) of a hex layer from the neighbours that exist.

    GWC-C1.1: with all six neighbours it equals :func:`hexworld.views.hex_gradient`; at the
    window edge it fits the plane to the neighbours inside the window instead of counting a
    missing neighbour as a flat one (which halves the slope of the edge hexes and puts a
    false windward / leeward strip along the edge). ``wrap`` joins the first and the last
    column (a planet with an even number of columns)."""
    w, h = int(layout.width), int(layout.height)
    flat = np.asarray(values, dtype=np.float64).ravel()
    dirs, sxx, sxy, syy, ok, safe = _ls_stencil(w, h, bool(wrap))
    bx = np.zeros(flat.size)
    by = np.zeros(flat.size)
    for nb, valid, ux, uy in dirs:
        dz = np.where(valid, flat[nb] - flat, 0.0)
        bx += dz * ux
        by += dz * uy
    s = float(layout.spacing_km)
    gx = np.where(ok, (syy * bx - sxy * by) / safe, 0.0) / s
    gy = np.where(ok, (sxx * by - sxy * bx) / safe, 0.0) / s
    return gx.reshape(np.shape(values)), gy.reshape(np.shape(values))


#: GWC-C1.1: Gaussian sigma of the hex-scale ascent signal, km: the distance over which
#: the condensate of a slope falls out (~10 m/s of wind over ~1 h); at the default 40 km
#: spacing it equals the 1-hex Gaussian of the legacy band-pass
FALLOUT_SIGMA_KM = 40.0


def _smooth_km(field, layout, sigma_km, wrap):
    """Gaussian of ``sigma_km`` (physical length) on the hex array (rows, columns)."""
    from scipy import ndimage

    s = float(layout.spacing_km)
    col_km = 1.5 * s / hexgrid.SQRT3  # distance between the columns
    mode = ("reflect", "wrap" if wrap else "reflect")
    return ndimage.gaussian_filter(field, (sigma_km / s, sigma_km / col_km), mode=mode)


def ascent_gradient_v1_1(land_h, layout, *, wrap=False, resolved_h=None):
    """The relief gradient behind the GWC-C1.1 factor (once per climate call: it does not
    depend on the season): of ``land_h - resolved_h`` when the raster relief is given."""
    if resolved_h is not None:
        z = np.asarray(land_h, dtype=np.float64) - np.asarray(resolved_h, dtype=np.float64)
    else:
        z = land_h
    return hex_gradient_ls(z, layout, wrap)


def factor_v1_1(p_world, u, v, gxh, gyh, sea, layout, rate, *, wrap=False, band=False):
    """The GWC-C1.1 factor of one period from :func:`ascent_gradient_v1_1`; ``band`` is the
    fallback scale split without the raster relief (see :func:`candidate_v1_1`)."""
    w_hex = (u * gxh + v * gyh) / 1000.0  # m/s (gradient is per km)
    anomaly = _smooth_km(w_hex, layout, FALLOUT_SIGMA_KM, wrap)
    if band:
        anomaly = anomaly - _smooth_km(w_hex, layout, 3.0 * FALLOUT_SIGMA_KM, wrap)
    p = p_world * np.clip(1.0 + rate * np.tanh(anomaly / 0.004), 0.4, 1.6)
    return np.where(sea, p_world, p)


def candidate_v1_1(p_world, u, v, land_h, sea, layout, rate, *, wrap=False, resolved_h=None):
    """GWC-C1.1 candidate of the hex-scale windward / leeward factor.

    * the gradient is fitted to the neighbours that exist (no strip along the window edge)
      and, on a planet (``wrap``), joins the first and the last column (no seam);
    * explicit decomposition (TZ C1.1 4.2): ``resolved_h`` is the relief the world raster
      already rains on (its height bilinearly at the hex centres; the raster's own
      orographic ascent is in the input precipitation). Only the rest,
      ``land_h - resolved_h``, drives the hex factor, smoothed over ``FALLOUT_SIGMA_KM``
      (physical length, not hexes). Without ``resolved_h`` (a world climate of an older
      cache) the scale split falls back to a band-pass of 1 and 3 ``FALLOUT_SIGMA_KM``.

    The factor ``clip(1 + rate * tanh(anomaly / 0.004 m/s), 0.4, 1.6)`` is the legacy one;
    the conservative transfer turns it into moved water."""
    gxh, gyh = ascent_gradient_v1_1(land_h, layout, wrap=wrap, resolved_h=resolved_h)
    return factor_v1_1(p_world, u, v, gxh, gyh, sea, layout, rate, wrap=wrap,
                       band=resolved_h is None)  # fmt: skip


def spec_from_config(config) -> OrographySpec:
    """The orography of a :class:`~hexworld.config.Config` (legacy for older settings)."""
    hy = config.hydrology
    return OrographySpec(
        mode=getattr(hy, "orography_mode", "legacy"),
        sigma_km=float(getattr(hy, "orography_sigma_km", 120.0)),
        radius_km=float(getattr(hy, "orography_radius_km", 360.0)),
        planet=getattr(config, "mode", "regional") == "planet",
    )


def stencil(spacing_km: float, radius_km: float, parity: int = 0, x_scale: float = 1.0,
            max_dc: int | None = None):  # fmt: skip
    """Offset-coordinate displacements ``(dc, drow)`` from a hex of column parity
    ``parity`` to the hexes whose centres lie within ``radius_km`` (itself excluded),
    with their plane displacement ``(dx, dy)`` in km (+x east scaled by ``x_scale``,
    +y south), in a fixed order. Flat-top odd-q: odd columns sit half a row lower."""
    radius_hex = spacing_km / hexgrid.SQRT3
    nc = int(math.ceil(radius_km / (1.5 * radius_hex * x_scale))) + 1
    if max_dc is not None:
        nc = min(nc, max_dc)
    nr = int(math.ceil(radius_km / spacing_km)) + 1
    dc, dro = np.meshgrid(np.arange(-nc, nc + 1), np.arange(-nr, nr + 1), indexing="ij")
    dc, dro = dc.ravel(), dro.ravel()
    dx = 1.5 * radius_hex * dc * x_scale
    dy = spacing_km * (dro + 0.5 * (((parity + dc) & 1) - parity))
    d = np.hypot(dx, dy)
    keep = (d <= radius_km * (1.0 + 1e-12)) & ((dc != 0) | (dro != 0))
    return dc[keep].astype(np.int64), dro[keep].astype(np.int64), dx[keep], dy[keep]


def cell_area_m2(layout, lat_deg=None, planet: bool = False) -> np.ndarray:
    """Physical cell area (m2, flat): the nominal flat-top hex on a plane; on a planet the
    latitude strip of the cell, as :func:`hexworld.cryo.geometry.build`."""
    w, h = int(layout.width), int(layout.height)
    spacing_m = float(layout.spacing_km) * 1000.0
    planar = 1.5 * hexgrid.SQRT3 * (spacing_m / hexgrid.SQRT3) ** 2
    if not planet:
        return np.full(w * h, planar)
    if lat_deg is None:
        raise OrographyError("a planet needs the latitude of the cells")
    lat = np.radians(np.asarray(lat_deg, dtype=np.float64).ravel())
    half = 0.5 * np.pi / max(h, 1)
    lat_c = np.clip(lat, -0.5 * np.pi + half, 0.5 * np.pi - half)
    return planar * (np.sin(lat_c + half) - np.sin(lat_c - half)) / (2.0 * half)


def _fsum(a) -> float:
    """Exactly rounded sum (the water ledger of the land)."""
    return math.fsum(np.asarray(a, dtype=np.float64).ravel().tolist())


def _sum(a) -> float:
    """Pairwise float64 sum (diagnostics other than the input and output totals)."""
    return float(np.sum(np.asarray(a, dtype=np.float64)))


#: a planet's rows are grouped into latitude bands whose cos(latitude) stays within this
#: relative range; the east-west distances of a donor use the cos of its band's middle row
BAND_COS_TOLERANCE = 0.02


def _bands(h: int, lat_rad, planet: bool):
    """``[(row0, row1, x_scale)]``: the rows of a plane are one band (scale 1)."""
    if not planet:
        return [(0, h, 1.0)]
    half = 0.5 * np.pi / max(h, 1)
    c = np.maximum(np.cos(np.asarray(lat_rad).reshape(h, -1).mean(axis=1)), np.sin(half))
    bands, r0 = [], 0
    while r0 < h:
        r1 = r0 + 1
        lo = hi = c[r0]
        while r1 < h and max(hi, c[r1]) <= (1.0 + BAND_COS_TOLERANCE) * min(lo, c[r1]):
            lo, hi = min(lo, c[r1]), max(hi, c[r1])
            r1 += 1
        bands.append((r0, r1, float(c[(r0 + r1 - 1) // 2])))
        r0 = r1
    return bands


class _Band:
    """The kernels of one band of donor rows: ``K`` (distance), ``Cx`` / ``Cy`` (the
    upwind terms, multiplied by the donor's wind direction), for both column parities."""

    def __init__(self, w, h, spacing_km, sigma_km, radius_km, band, wrap):
        self.r0, self.r1, self.c = band
        self.w, self.h, self.wrap = w, h, wrap
        max_dc = (w // 2 - 1) if wrap else None
        self.off = []
        for p in (0, 1):
            dc, dro, dx, dy = stencil(spacing_km, radius_km, p, self.c, max_dc)
            d = np.hypot(dx, dy)
            kern = np.exp(-(d * d) / (2.0 * sigma_km * sigma_km))
            cx = -WIND_BIAS * kern * dx / d
            cy = -WIND_BIAS * kern * dy / d
            self.off.append((dc, dro, kern, cx, cy))


class _PairEngine:
    """Reference implementation: every donor-receiver pair of the stencil, one offset at a
    time (one offset is a translation, so its targets are distinct)."""

    def __init__(self, bands, w, h, wrap):
        self.bands, self.w, self.h, self.wrap = bands, w, h, wrap

    def _pairs(self, mask):
        w, h = self.w, self.h
        for b in self.bands:
            rows = np.arange(b.r0, b.r1)
            for p in (0, 1):
                cols = np.arange(p, w, 2)
                rr, cc = np.meshgrid(rows, cols, indexing="ij")
                src = (rr * w + cc).ravel()
                src = src[mask[src]]
                if src.size == 0:
                    continue
                col, row = src % w, src // w
                dc, dro, kern, cx, cy = b.off[p]
                for k in range(dc.size):
                    c2 = col + dc[k]
                    r2 = row + dro[k]
                    if self.wrap:
                        c2 = np.mod(c2, w)
                    ok = (c2 >= 0) & (c2 < w) & (r2 >= 0) & (r2 < h)
                    if not ok.any():
                        continue
                    yield src[ok], r2[ok] * w + c2[ok], kern[k], cx[k], cy[k]

    def pull(self, field, donors, eu, ev):
        """``sum_j G_ij field_j`` for every donor ``i`` (zero elsewhere)."""
        out = np.zeros(field.size)
        for i, j, k, cx, cy in self._pairs(donors):
            out[i] += (k + cx * eu[i] + cy * ev[i]) * field[j]
        return out

    def push(self, scale, donors, eu, ev):
        """``sum_i G_ij scale_i`` for every cell ``j``."""
        out = np.zeros(scale.size)
        for i, j, k, cx, cy in self._pairs(donors):
            np.add.at(out, j, (k + cx * eu[i] + cy * ev[i]) * scale[i])
        return out


class _FFTEngine:
    """The same sums as :class:`_PairEngine` as FFT convolutions: the even and the odd
    columns of the odd-q grid are two rectangular lattices, between which every stencil
    offset is a fixed translation; a band of donor rows shares one kernel."""

    def __init__(self, bands, w, h, wrap):
        from scipy import fft as sfft

        self.fft = sfft
        self.w, self.h, self.wrap = w, h, wrap
        self.w2 = (w + 1) // 2
        self.parts = []
        for b in bands:
            rr = max(int(np.abs(o[1]).max()) if o[1].size else 0 for o in b.off)
            a, z = max(0, b.r0 - rr), min(h, b.r1 + rr)
            hc = z - a
            dcc_all = [(p + o[0]) // 2 for p, o in enumerate(b.off)]
            rc = max(int(np.abs(d).max()) if d.size else 0 for d in dcc_all)
            fr = sfft.next_fast_len(hc + rr + 1, real=True)
            fc = self.w2 if wrap else sfft.next_fast_len(self.w2 + rc + 1, real=True)
            kf = {}
            for p, (dc, dro, kern, cx, cy) in enumerate(b.off):
                dcc, pp_all = (p + dc) // 2, (p + dc) & 1
                for pp in (0, 1):
                    sel = pp_all == pp
                    k3 = np.zeros((3, fr, fc))
                    ri, ci = np.mod(dro[sel], fr), np.mod(dcc[sel], fc)
                    k3[0, ri, ci] = kern[sel]
                    k3[1, ri, ci] = cx[sel]
                    k3[2, ri, ci] = cy[sel]
                    kf[p, pp] = sfft.rfft2(k3, axes=(1, 2))
                    kf["c", p, pp] = np.conj(kf[p, pp])  # correlation = conjugate kernel
            self.parts.append((b, a, z, hc, fr, fc, kf))

    def _sub(self, a2d, p):
        s = a2d[..., p::2]
        pad = self.w2 - s.shape[-1]
        if pad:
            s = np.concatenate([s, np.zeros(s.shape[:-1] + (pad,))], axis=-1)
        return s

    def pull(self, field, donors, eu, ev):
        w, h = self.w, self.h
        f2 = field.reshape(h, w)
        out = np.zeros((h, w))
        for b, a, z, hc, fr, fc, kf in self.parts:
            crop = f2[a:z]
            ff = [self.fft.rfft2(self._sub(crop, pp), s=(fr, fc)) for pp in (0, 1)]
            res = np.zeros((3, hc, w))
            for p in (0, 1):
                acc = kf["c", p, 0] * ff[0]
                acc += kf["c", p, 1] * ff[1]
                r = self.fft.irfft2(acc, s=(fr, fc), axes=(1, 2))[:, :hc, : self.w2]
                res[:, :, p::2] = r[:, :, : (w - p + 1) // 2]
            rows = slice(b.r0 - a, b.r1 - a)
            e2, v2 = eu.reshape(h, w)[b.r0 : b.r1], ev.reshape(h, w)[b.r0 : b.r1]
            out[b.r0 : b.r1] = res[0, rows] + e2 * res[1, rows] + v2 * res[2, rows]
        out = np.maximum(out.ravel(), 0.0)  # weights are >= 0: below zero is FFT rounding
        return np.where(donors, out, 0.0)

    def push(self, scale, donors, eu, ev):
        w, h = self.w, self.h
        s2 = np.where(donors, scale, 0.0).reshape(h, w)
        e2, v2 = eu.reshape(h, w), ev.reshape(h, w)
        out = np.zeros((h, w))
        for b, a, z, hc, fr, fc, kf in self.parts:
            band = np.zeros((3, z - a, w))
            rows = slice(b.r0 - a, b.r1 - a)
            sb = s2[b.r0 : b.r1]
            band[0, rows], band[1, rows], band[2, rows] = (
                sb,
                sb * e2[b.r0 : b.r1],
                sb * v2[b.r0 : b.r1],
            )
            fs = [self.fft.rfft2(self._sub(band, p), s=(fr, fc), axes=(1, 2)) for p in (0, 1)]
            for pp in (0, 1):
                acc = (kf[0, pp] * fs[0]).sum(axis=0) + (kf[1, pp] * fs[1]).sum(axis=0)
                r = self.fft.irfft2(acc, s=(fr, fc))[:hc, : self.w2]
                out[a:z, pp::2] += r[:, : (w - pp + 1) // 2]
        return np.maximum(out.ravel(), 0.0)


_ENGINES: dict = {}


def _engine(method, w, h, spacing_km, sigma_km, radius_km, bands, wrap):
    """The kernels depend only on the grid and the parameters: the last two are kept (the
    erosion loop calls the climate with the same grid several times)."""
    key = (method, w, h, spacing_km, sigma_km, radius_km, bands, wrap)
    eng = _ENGINES.get(key)
    if eng is None:
        bs = [_Band(w, h, spacing_km, sigma_km, radius_km, b, wrap) for b in bands]
        eng = (_FFTEngine if method == "fft" else _PairEngine)(bs, w, h, wrap)
        while len(_ENGINES) >= 2:
            _ENGINES.pop(next(iter(_ENGINES)))
        _ENGINES[key] = eng
    return eng


#: a donor whose reach is below this share of the largest reach has no receiver (the
#: FFT sums carry rounding of ~1e-15 of their terms; both engines use the same rule)
REACH_FLOOR = 1e-11
METHODS = ("fft", "pairs")


def redistribute(p0_mm, praw_mm, land, layout, *, sigma_km, radius_km, wind_u, wind_v,
                 area_m2=None, lat_deg=None, planet=False, period_share=1.0,
                 method="fft"):  # fmt: skip
    """Conservative redistribution of one period.

    ``p0_mm`` the input precipitation (rate; same unit for ``praw_mm``), ``praw_mm`` the
    legacy candidate, ``land`` the cells that exchange water (the others keep ``p0``).
    ``period_share`` converts the rate into the volume of the period (a season = 0.25).
    ``method`` "fft" (convolutions) or "pairs" (the reference loop over the pairs).
    Returns ``(p1_mm, diag)``; ``p1`` has the shape of ``p0``."""
    t0 = time.perf_counter()
    shape = np.shape(p0_mm)
    p0 = np.asarray(p0_mm, dtype=np.float64).ravel()
    praw = np.asarray(praw_mm, dtype=np.float64).ravel()
    land = np.asarray(land, dtype=bool).ravel()
    w, h = int(layout.width), int(layout.height)
    n = p0.size
    if n != w * h or praw.size != n or land.size != n:
        raise OrographyError("p0, praw and the land mask must cover the layout")
    if method not in METHODS:
        raise OrographyError(f"method must be one of {METHODS}")
    if not (sigma_km > 0 and radius_km > 0 and math.isfinite(sigma_km)
            and math.isfinite(radius_km)):  # fmt: skip
        raise OrographyError("sigma_km and radius_km must be finite and > 0")
    lat_rad = None
    if planet:
        if lat_deg is None:
            raise OrographyError("a planet needs the latitude of the cells")
        lat_rad = np.radians(np.asarray(lat_deg, dtype=np.float64).ravel())
    area = cell_area_m2(layout, lat_deg, planet) if area_m2 is None else (
        np.asarray(area_m2, dtype=np.float64).ravel())  # fmt: skip
    bad_area = land & ~(np.isfinite(area) & (area > 0))
    if bad_area.any():
        raise OrographyError(f"invalid cell area on {int(bad_area.sum())} land cells")
    nonfinite = land & ~(np.isfinite(p0) & np.isfinite(praw))
    if nonfinite.any():
        raise OrographyError(f"non-finite precipitation on {int(nonfinite.sum())} land cells")
    negative = land & ((p0 < 0) | (praw < 0))
    if negative.any():
        raise OrographyError(f"negative precipitation on {int(negative.sum())} land cells")
    vol = area * 1e-3 * float(period_share)  # m3 per mm of the rate over the period
    m0 = np.where(land, p0 * vol, 0.0)
    dm = np.where(land, (praw - p0) * vol, 0.0)
    budget = np.minimum(m0, np.maximum(-dm, 0.0))
    demand = np.maximum(dm, 0.0)
    received = np.zeros(n)
    sent = np.zeros(n)
    donors = budget > 0
    rounds = 0
    if donors.any() and (demand > 0).any():
        u = np.asarray(wind_u, dtype=np.float64).ravel()
        v = np.asarray(wind_v, dtype=np.float64).ravel()
        speed = np.hypot(u, v)
        calm = ~(speed >= CALM_MS)
        eu = np.where(calm, 0.0, u / np.where(calm, 1.0, speed))
        ev = np.where(calm, 0.0, v / np.where(calm, 1.0, speed))
        wrap = bool(planet) and w % 2 == 0 and w >= 4
        engine = _engine(method, w, h, float(layout.spacing_km), float(sigma_km),
                         float(radius_km), tuple(_bands(h, lat_rad, planet)), wrap)  # fmt: skip
        for _ in range(ITERATIONS):
            d_left = np.where(donors, budget - sent, 0.0)
            u_left = demand - received
            if not (d_left > 0).any() or not (u_left > 0).any():
                break
            rounds += 1
            active = donors & (d_left > 0)
            # 1. reach of every donor: S_i = sum_j G_ij U_j
            reach = engine.pull(u_left, active, eu, ev)
            floor = REACH_FLOOR * float(reach.max()) if reach.size else 0.0
            ok = active & (reach > floor)
            scale = np.where(ok, d_left / np.where(ok, reach, 1.0), 0.0)
            # 2. offers to every receiver: In_j = U_j * T_j, T_j = sum_i G_ij scale_i
            offered = u_left * engine.push(scale, ok, eu, ev)
            # 3. a receiver takes at most its demand
            accept = np.where(offered > u_left, u_left / np.where(offered > 0, offered, 1.0),
                              1.0)  # fmt: skip
            accept = np.where(offered > 0, accept, 0.0)
            # 4. what every donor sends (bounded by its budget) and what the receivers get
            out = scale * engine.pull(u_left * accept, ok, eu, ev)
            sent += np.minimum(out, d_left)
            received += offered * accept
    m1 = m0 + received - sent
    # the change, not m1 / vol: an untouched cell keeps its input bit for bit
    p1 = np.where(land, p0 + (received - sent) / np.where(land, vol, 1.0), p0)
    neg = int((land & (m1 < 0)).sum())
    if neg:
        # bounded flows cannot overdraw a donor; anything else is a bug, not rounding
        tiny = land & (m1 < 0) & (m1 > -1e-9 * np.maximum(m0, 1.0))
        if int(tiny.sum()) != neg:
            raise OrographyError(f"negative water after the redistribution on {neg} cells")
        p1 = np.where(tiny, 0.0, p1)
    in_sum = _fsum(m0[land])
    out_sum = _fsum(m1[land])
    raw_sum = _sum((praw * vol)[land])
    throughput = max(in_sum, out_sum, 0.0)
    resid = out_sum - in_sum
    diag = {
        "input_m3": in_sum,
        "raw_m3": raw_sum,
        "output_m3": out_sum,
        "legacy_artificial_gain_m3": raw_sum - in_sum,
        "redistributed_m3": _sum(sent),
        "received_m3": _sum(received),
        "boundary_in_m3": 0.0,
        "boundary_out_m3": 0.0,
        "mass_residual_m3": resid,
        "mass_residual_rel": resid / throughput if throughput > 0 else 0.0,
        "unmet_receiver_demand_m3": _sum(demand - received),
        "unused_donor_budget_m3": _sum(budget - sent),
        "demand_m3": _sum(demand),
        "donor_budget_m3": _sum(budget),
        "negative_count": int((land & (p1 < 0)).sum()),
        "nonfinite_count": int((~np.isfinite(p1)).sum()),
        "rounds": rounds,
        "donors": int(donors.sum()),
        "receivers": int((demand > 0).sum()),
        "method": method,
        "runtime_s": time.perf_counter() - t0,
        # float64 work arrays of the call (estimate; the harness measures the real peak)
        "work_memory_mib": 14 * n * 8 / 2**20,
    }
    return p1.reshape(shape), diag


#: TZ GWC-C1 §7.1: the year as stored (float32 layer) must keep the volume within this
STORED_RTOL = 1e-6


def combine(
    periods: list[dict], spec: OrographySpec, layout, *, stored_mm=None, land=None, lat_deg=None
) -> dict:
    """Diagnostics of a whole year from its periods (sums; the residual of the year is the
    sum of the period residuals, its relative value over the year's throughput).

    ``stored_mm`` (the annual layer as saved, e.g. float32) with ``land`` adds the volume of
    the stored year and its residual against the year's input: rounding of storage only."""
    keys = (
        "input_m3",
        "raw_m3",
        "output_m3",
        "legacy_artificial_gain_m3",
        "redistributed_m3",
        "received_m3",
        "boundary_in_m3",
        "boundary_out_m3",
        "mass_residual_m3",
        "unmet_receiver_demand_m3",
        "unused_donor_budget_m3",
        "demand_m3",
        "donor_budget_m3",
        "negative_count",
        "nonfinite_count",
        "runtime_s",
    )
    peak = max(p["work_memory_mib"] for p in periods)  # fmt: skip
    year = {k: (math.fsum(p[k] for p in periods) if isinstance(periods[0][k], float)
                else sum(p[k] for p in periods)) for k in keys}  # fmt: skip
    thr = max(year["input_m3"] + year["boundary_in_m3"],
              year["output_m3"] + year["boundary_out_m3"])  # fmt: skip
    year["mass_residual_rel"] = year["mass_residual_m3"] / thr if thr > 0 else 0.0
    year["max_period_residual_rel"] = max(abs(p["mass_residual_rel"]) for p in periods)
    year["work_memory_mib"] = peak
    if stored_mm is not None and land is not None:
        area = cell_area_m2(layout, lat_deg, spec.planet)
        flat = np.asarray(land, dtype=bool).ravel()
        stored = np.asarray(stored_mm).ravel()[flat].astype(np.float64)
        year["stored_dtype"] = str(np.asarray(stored_mm).dtype)
        year["stored_m3"] = _fsum(stored * area[flat] * 1e-3)
        res = year["stored_m3"] - year["input_m3"]
        res += year["boundary_out_m3"] - year["boundary_in_m3"]
        year["stored_residual_m3"] = res
        year["stored_residual_rel"] = res / thr if thr > 0 else 0.0
        year["stored_rtol"] = STORED_RTOL
    return {
        "schema": SCHEMA,
        "orography_mode": spec.mode,
        "orography_algorithm_version": ALGORITHMS.get(spec.mode, ALGORITHM_VERSION),
        "sigma_km": spec.sigma_km,
        "radius_km": spec.radius_km,
        "hex_spacing_km": float(layout.spacing_km),
        "boundary_policy": "planet_periodic_x" if spec.planet else "closed_window",
        "boundary_note": (
            "east-west wrap, no flux across the poles"
            if spec.planet
            else "no flux through the window edge (F_in = F_out = 0): cells near the edge see "
            "only the donors and receivers inside the window"
        ),  # fmt: skip
        "wind_weighting": f"upwind cardioid, bias {WIND_BIAS}",
        "iterations": ITERATIONS,
        "ocean": "unchanged (redistribution between land cells only)",
        "periods": periods,
        "year": year,
    }
