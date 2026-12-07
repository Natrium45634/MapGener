"""SEIS-01 / SEIS-02: earthquake sources from the plate model, moment budget, ground motion.

Sources are *proxy fault segments* derived from the tectonic deformation (no fault map
exists): boundary hexes of one plate pair and one boundary kind, joined and cut into
segments of at most ``SEGMENT_KM``; only the hexes of the lower plate id are used so a
boundary is never counted twice. The slip rate is the matching component of the relative
plate velocity across the boundary (convergence on thrusts and subduction interfaces,
the tangential part on transforms, opening on rifts and ridges).

* ``M0 = mu A slip`` (N m), ``Mw = 2/3 (log10 M0 - 9.1)``: 30 GPa x 100 x 15 km x 1 m
  -> 4.5e19 N m, Mw 7.04 (S02);
* moment accumulation ``Mdot0 = mu A_fault v chi`` with a seismic coupling ``chi`` per
  source type; a truncated Gutenberg-Richter law (b = 1, Mmin 5) is scaled so that
  ``sum rate_m E[M0_m] = Mdot0`` exactly (S03);
* ``Mmax`` follows the rupture area the segment allows, ``Mw = 4.0 + log10 A[km^2]``
  (about Wells & Coppersmith / Hanks & Bakun), so a short segment cannot host a giant
  event (S04);
* a stable-crust background source has its own small budget (area rate, Mmax 6.5).

Ground motion uses one published attenuation relation for every source,
Fukushima & Tanaka (1990): ``log10 A[cm/s^2] = 0.41 M - log10(R + 0.032 10^(0.41 M))
- 0.0034 R + 1.30``, sigma 0.21 (log10), R the shortest distance to the rupture (km).
It is not regionalised (no separate stable-crust / intraslab models) and the site is a
reference site (no Vs30): the PGA maps are labelled *proxy*. PSHA:
``lambda(PGA > x) = sum_s sum_m rate_s(m) P(PGA > x | m, R)``; ``P_T = 1 - exp(-lambda T)``;
the PGA with 10 % and 2 % in 50 years (return periods ~475 and ~2475 years) are read off
the hazard curve (log-log interpolation, never extrapolated past its ends).

Tsunami: arrival time from the nearest subduction segment able to host Mw >= 8, along
water paths with the long-wave speed ``c = sqrt(g h)`` (4000 m -> 198 m/s); the exposure
is an index - no run-up height.
"""

from __future__ import annotations

import math

import numpy as np

from . import core

MU_PA = 3.0e10
G_STD = 9.80665
SEGMENT_KM = 400.0
M_MIN = 5.0
B_VALUE = 1.0
DM = 0.1
PGA_LEVELS_G = (0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.6, 0.8, 1.2, 2.0)
MAP_LEVELS_G = (0.05, 0.1, 0.2, 0.4)
FT_SIGMA = 0.21
MAX_DISTANCE_KM = 300.0
#: largest magnitude a source type hosts whatever its area: ridge normal faults and oceanic
#: transforms rupture only a thin brittle layer (largest observed about Mw 6.5 / 7.1) [A]
MMAX_CAP = {"spreading_ridge": 6.5, "oceanic_transform": 7.1, "normal_rift": 7.3}

#: source type -> (seismogenic width km, coupling, dip deg, hypocentre depth km)
SOURCE_TYPES = {
    "subduction_interface": (110.0, 0.6, 15.0, 25.0),
    "continental_collision_thrust": (25.0, 0.5, 30.0, 12.0),
    "transform_strike_slip": (15.0, 0.7, 90.0, 8.0),
    # oceanic transforms: thin hot lithosphere, most slip is aseismic (seismic coupling
    # of ~0.15 on mid-ocean transforms, Boettcher & Jordan 2004) [A]
    "oceanic_transform": (8.0, 0.15, 90.0, 5.0),
    "normal_rift": (15.0, 0.4, 60.0, 8.0),
    "spreading_ridge": (6.0, 0.1, 45.0, 5.0),
}
#: background rate of Mw >= 5 per km^2 per year in stable crust [A] (proxy)
BACKGROUND_RATE_KM2 = 2.0e-8
BACKGROUND_MMAX = 6.5


def moment_nm(area_m2, slip_m, mu=MU_PA):
    return mu * float(area_m2) * float(slip_m)


def mw_from_m0(m0):
    return (2.0 / 3.0) * (np.log10(np.asarray(m0, dtype=np.float64)) - 9.1)


def m0_from_mw(mw):
    return 10.0 ** (1.5 * np.asarray(mw, dtype=np.float64) + 9.1)


def mmax_from_area(area_km2):
    return float(np.clip(4.0 + math.log10(max(area_km2, 1.0)), M_MIN + 0.1, 9.5))


def gr_rates(moment_rate, mmax, mmin=M_MIN, b=B_VALUE):
    """Magnitude bins and annual rates of a truncated GR law whose moment sum is
    ``moment_rate`` (N m/yr)."""
    if mmax <= mmin or moment_rate <= 0:
        return np.zeros(0), np.zeros(0)
    edges = np.arange(mmin, mmax + 1e-9, DM)
    if edges[-1] < mmax:
        edges = np.append(edges, mmax)
    beta = b * math.log(10.0)
    cdf = (1 - np.exp(-beta * (edges - mmin))) / (1 - math.exp(-beta * (mmax - mmin)))
    pm = np.diff(cdf)
    mids = 0.5 * (edges[:-1] + edges[1:])
    e_m0 = float((pm * m0_from_mw(mids)).sum())
    n_total = moment_rate / e_m0
    return mids, n_total * pm


def ft1990_log10_pga_gal(mw, r_km):
    """Fukushima & Tanaka (1990) median, log10 of PGA in cm/s^2 (gal)."""
    m = np.asarray(mw, dtype=np.float64)
    r = np.maximum(np.asarray(r_km, dtype=np.float64), 0.1)
    return 0.41 * m - np.log10(r + 0.032 * 10.0 ** (0.41 * m)) - 0.0034 * r + 1.30


def exceedance_given(mw, r_km, level_g):
    """P(PGA > level | M, R) under the log-normal scatter of the relation."""
    from scipy.special import ndtr

    mu = ft1990_log10_pga_gal(mw, r_km)
    x = math.log10(level_g * G_STD * 100.0)
    return ndtr((mu - x) / FT_SIGMA)


# -- sources -----------------------------------------------------------------------------------
def fault_segments(project) -> list[dict]:
    """Proxy fault segments from the plate boundaries (see the module notes)."""
    from ..stages.raster import neighbor_index

    lay = project.layout
    pid = project.layer("plate_id").astype(np.int64).ravel()
    btype = project.layer("boundary_type").astype(np.int64).ravel()
    vx = project.layer("velocity_x").astype(np.float64).ravel()
    vy = project.layer("velocity_y").astype(np.float64).ravel()
    crust = project.layer("crust_type").astype(np.int64).ravel()
    bclass = None
    if project.hist is not None and "boundary_class" in project.hist.layers:
        bclass = project.hist.layers["boundary_class"].astype(np.int64).ravel()
    hx, hy = lay.centers()
    hx = hx.ravel()
    hy = hy.ravel()
    n = pid.size
    other = np.full(n, -1)
    rel_n = np.zeros(n)  # + converging, - opening (mm/yr)
    rel_t = np.zeros(n)
    for d in range(6):
        nb, valid = neighbor_index(lay, d)
        nb = nb.ravel()
        ok = valid.ravel() & (pid[nb] > pid) & (other < 0) & (btype > 0)
        idx = np.nonzero(ok)[0]
        j = nb[idx]
        ex = hx[j] - hx[idx]
        ey = hy[j] - hy[idx]
        norm = np.maximum(np.hypot(ex, ey), 1e-9)
        ex /= norm
        ey /= norm
        dvx = vx[idx] - vx[j]
        dvy = vy[idx] - vy[j]
        rel_n[idx] = dvx * ex + dvy * ey  # self moving towards the neighbour: converging
        rel_t[idx] = np.abs(-dvx * ey + dvy * ex)
        other[idx] = pid[j]
    hexes = np.nonzero(other >= 0)[0]
    segs: list[dict] = []
    if hexes.size == 0:
        return segs
    from scipy import ndimage  # noqa: F401  (kept for clarity of dependencies)

    # group by (plate, other plate, boundary kind) and cut along the main axis
    keys = {}
    for h in hexes:
        keys.setdefault((int(pid[h]), int(other[h]), int(btype[h])), []).append(int(h))
    for (a, b, kind), members in sorted(keys.items()):
        if kind == 4:  # quiet boundary: no active fault
            continue
        m = np.array(members)
        xs, ys = hx[m], hy[m]
        if m.size > 1:
            cx, cy = xs.mean(), ys.mean()
            cov = np.cov(np.vstack([xs - cx, ys - cy]))
            w, vec = np.linalg.eigh(cov)
            ax = vec[:, -1]
            s = (xs - cx) * ax[0] + (ys - cy) * ax[1]
        else:
            s = np.zeros(1)
        order = np.argsort(s, kind="stable")
        m, s = m[order], s[order]
        span = s[-1] - s[0] + lay.spacing_km
        nseg = max(1, int(math.ceil(span / SEGMENT_KM)))
        cut = s[0] + np.arange(1, nseg) * span / nseg
        parts = np.split(np.arange(m.size), np.searchsorted(s, cut))
        for k, part in enumerate(parts):
            if part.size == 0:
                continue
            hh = m[part]
            if kind == 1:
                sub = bclass is not None and bool((bclass[hh] == 2).mean() > 0.3)
                oceanic = bool((crust[hh] == 0).mean() > 0.3)
                st = "subduction_interface" if (sub or oceanic) else "continental_collision_thrust"
                rate = np.clip(rel_n[hh], 0.0, None).mean()
            elif kind == 2:
                st = "spreading_ridge" if (crust[hh] == 0).mean() > 0.5 else "normal_rift"
                rate = np.clip(-rel_n[hh], 0.0, None).mean()
            else:
                oceanic = (crust[hh] == 0).mean() > 0.5
                st = "oceanic_transform" if oceanic else "transform_strike_slip"
                rate = rel_t[hh].mean()
            width, chi, dip, depth = SOURCE_TYPES[st]
            length = hh.size * lay.spacing_km
            rate_m = max(float(rate), 1.0) / 1000.0  # m/yr, at least 1 mm/yr on a boundary
            area_m2 = length * 1e3 * width * 1e3
            mdot = MU_PA * area_m2 * rate_m * chi
            mmax = min(mmax_from_area(length * width), MMAX_CAP.get(st, 9.5))
            mags, rates = gr_rates(mdot, mmax)
            segs.append(
                {
                    "fault_id": f"F-{a}-{b}-{kind}-{k}",
                    "source_type": st,
                    "plates": [a, b],
                    "hexes": hh.tolist(),
                    "length_km": round(length, 1),
                    "width_km": width,
                    "dip_deg": dip,
                    "depth_km": depth,
                    "slip_rate_mm_yr": round(rate_m * 1000.0, 2),
                    "coupling": chi,
                    "aseismic_fraction": round(1.0 - chi, 2),
                    "moment_rate_nm_yr": mdot,
                    "mmax": round(mmax, 2),
                    "mags": mags,
                    "rates": rates,
                    "rate_m6_per_yr": float(rates[mags >= 6.0].sum()) if mags.size else 0.0,
                    "quality": "proxy_from_plate_kinematics",
                }
            )
    return segs


def _trace_points(seg, hx, hy, spacing_km):
    """Points along a segment at least ~25 km apart, each with its share of the rate."""
    h = np.asarray(seg["hexes"])
    step = max(1, int(round(25.0 / spacing_km)))
    pick = h[::step]
    return hx[pick], hy[pick], 1.0 / pick.size


def rupture_length_km(mw, width_km):
    area = 10.0 ** (np.asarray(mw) - 4.0)
    return np.maximum(area / width_km, 1.0)


def psha(project, segments=None, report=None) -> dict:
    """Hazard curves of PGA on every hex and the map products."""
    rep = report or (lambda f: None)
    lay = project.layout
    n = lay.width * lay.height
    shape = (lay.height, lay.width)
    if segments is None:
        segments = fault_segments(project)
    hx, hy = lay.centers()
    fx, fy = hx.ravel(), hy.ravel()
    L = len(PGA_LEVELS_G)
    curve = np.zeros((L, n))
    rate_m6_50 = np.zeros(n)  # rate of Mw >= 6 within 50 km
    wrap = core.wraps_east_west(project)
    width_km = lay.bounds.width
    r_cols = int(MAX_DISTANCE_KM / (1.5 * lay.radius)) + 2
    r_rows = int(MAX_DISTANCE_KM / lay.spacing_km) + 2
    levels_gal = np.log10(np.asarray(PGA_LEVELS_G) * G_STD * 100.0)
    from scipy.special import ndtr

    for si, seg in enumerate(segments):
        rep(si / max(len(segments), 1))
        mags, rates = seg["mags"], seg["rates"]
        if mags.size == 0:
            continue
        px, py, share = _trace_points(seg, fx, fy, lay.spacing_km)
        half = 0.5 * rupture_length_km(mags, seg["width_km"])
        depth = seg["depth_km"]
        for x0, y0 in zip(px, py, strict=True):
            c0, r0 = lay.world_to_offset(x0, y0)
            cols = np.arange(int(c0) - r_cols, int(c0) + r_cols + 1)
            rows = np.arange(max(0, int(r0) - r_rows), min(lay.height, int(r0) + r_rows + 1))
            if not wrap:
                cols = cols[(cols >= 0) & (cols < lay.width)]
            if cols.size == 0 or rows.size == 0:
                continue
            cc, rr = np.meshgrid(cols, rows)
            x, y = lay.center(cc, rr)
            d = np.hypot(x - x0, y - y0).ravel()
            idx = (rr * lay.width + cc % lay.width).ravel()
            near = d <= MAX_DISTANCE_KM
            d, idx = d[near], idx[near]
            # rupture centred on the point extends half its length along the trace
            dist = np.maximum(d[:, None] - half[None, :], 0.0)
            r = np.hypot(dist, depth)
            mu = ft1990_log10_pga_gal(mags[None, :], r)  # (P, M)
            w = rates * share
            for li in range(L):
                pex = ndtr((mu - levels_gal[li]) / FT_SIGMA)
                np.add.at(curve[li], idx, pex @ w)
            close = (r <= 50.0) & (mags[None, :] >= 6.0)
            np.add.at(rate_m6_50, idx, (close * w[None, :]).sum(axis=1))
    del width_km
    # stable-crust background (an area source with its own small budget)
    bg = background_rates(project)
    curve += bg["curve"]
    rate_m6_50 += bg["rate_m6_50"]
    rep(1.0)
    curve = np.maximum.accumulate(curve[::-1], axis=0)[::-1]  # monotone in the level
    out = {
        "levels_g": PGA_LEVELS_G,
        "hazard_curve": curve.reshape((L,) + shape).astype(np.float32),
        "map_levels_g": MAP_LEVELS_G,
        "exceedance_rate": np.stack([curve[PGA_LEVELS_G.index(v)] for v in MAP_LEVELS_G])
        .reshape((len(MAP_LEVELS_G),) + shape)
        .astype(np.float32),
        "pga_10in50_g": pga_at_poe(curve, 0.10, 50.0).reshape(shape).astype(np.float32),
        "pga_2in50_g": pga_at_poe(curve, 0.02, 50.0).reshape(shape).astype(np.float32),
        "rate_m6_within_50km": rate_m6_50.reshape(shape).astype(np.float32),
        "gmpe": "Fukushima_Tanaka_1990_single_relation_reference_site",
    }
    return out


#: Wald & Allen (2007), active tectonic regions: topographic gradient (m/m) at the class
#: bounds of Vs30 (m/s); interpolated in log gradient between the bounds
WA07_GRADIENT = (1.0e-4, 2.2e-3, 6.3e-3, 0.018, 0.050, 0.10, 0.138, 0.30)
WA07_VS30 = (180.0, 240.0, 300.0, 360.0, 490.0, 620.0, 760.0, 900.0)
#: Borcherdt (1994) short-period site exponent ``Fa = (760 / Vs30) ** ma`` at rock PGA
#: 0.1 / 0.2 / 0.3 / 0.4 g (the amplification falls as shaking becomes non-linear)
BORCHERDT_PGA_G = (0.1, 0.2, 0.3, 0.4)
BORCHERDT_MA = (0.35, 0.25, 0.10, -0.05)


def vs30_from_gradient(gradient):
    """Vs30 proxy (m/s) from the topographic gradient (Wald & Allen 2007, active)."""
    g = np.log10(np.maximum(np.asarray(gradient, dtype=np.float64), 1e-6))
    return np.interp(g, np.log10(WA07_GRADIENT), WA07_VS30, left=165.0, right=900.0)


def site_factor(vs30, pga_rock_g):
    """PGA amplification of a site against the 760 m/s reference (Borcherdt 1994)."""
    ma = np.interp(np.asarray(pga_rock_g, dtype=np.float64), BORCHERDT_PGA_G, BORCHERDT_MA)
    return (760.0 / np.asarray(vs30, dtype=np.float64)) ** ma


def site_maps(project, pga10, pga2) -> dict:
    """Vs30 from the hillslope gradient of each land hex and the site-adjusted PGA maps.

    A hex of tens of km has a gentle mean slope, so the gradient is the larger of the hex
    mean slope and the hillslope over the local relief (as for landslides, ``extra``); the
    Wald & Allen relation is for ~1 km gradients [A]. Sea and lake floors keep rock."""
    lay = project.layout
    shape = (lay.height, lay.width)
    H = project.hydro.layers
    land = H["land_mask"].astype(bool)
    env = getattr(project, "env", None)
    slope = np.zeros(shape)
    if env is not None and "slope_deg" in env.layers:
        slope = np.nan_to_num(env.layers["slope_deg"].astype(np.float64))
    relief = H.get("local_relief_m", np.zeros(shape))
    hist = getattr(project, "hist", None)
    if hist is not None and "local_relief_m" in hist.layers:
        relief = hist.layers["local_relief_m"]
    relief = np.maximum(np.nan_to_num(np.asarray(relief, dtype=np.float64)), 0.0)
    hill = np.maximum(slope, 0.6 * np.degrees(np.arctan(relief / 3000.0)))
    vs30 = np.where(land, vs30_from_gradient(np.tan(np.radians(hill))), 760.0)
    f10 = site_factor(vs30, pga10)
    f2 = site_factor(vs30, pga2)
    return {
        "vs30_proxy_m_s": np.where(land, vs30, np.nan).astype(np.float32),
        "site_factor_10in50": f10.astype(np.float32),
        "pga_10in50_site_g": (np.asarray(pga10) * f10).astype(np.float32),
        "pga_2in50_site_g": (np.asarray(pga2) * f2).astype(np.float32),
        "site_model": "Vs30 Wald_Allen_2007 (hillslope proxy) + Borcherdt_1994 Fa",
    }


def pga_at_poe(curve, p, horizon):
    """PGA with probability ``p`` of exceedance in ``horizon`` years (log-log interpolation
    of the hazard curve; below the lowest level -> 0, above the highest -> the highest)."""
    target = float(core.rate_from_prob(p, horizon))
    lv = np.log(np.asarray(PGA_LEVELS_G))
    lam = np.maximum(curve, 1e-30)
    out = np.zeros(curve.shape[1])
    above = lam >= target  # (L, n) True for low levels
    k = above.sum(axis=0)  # number of levels still exceeded at the target rate
    for i in range(1, len(PGA_LEVELS_G)):
        sel = k == i
        if not sel.any():
            continue
        l0, l1 = np.log(lam[i - 1, sel]), np.log(lam[i, sel])
        f = (math.log(target) - l0) / np.where(l1 != l0, l1 - l0, -1e-9)
        out[sel] = np.exp(lv[i - 1] + np.clip(f, 0, 1) * (lv[i] - lv[i - 1]))
    out[k == len(PGA_LEVELS_G)] = PGA_LEVELS_G[-1]
    return out


def background_rates(project) -> dict:
    """Diffuse stable-crust source: each hex is an area source of its own small rate."""
    lay = project.layout
    n = lay.width * lay.height
    area = lay.hex_area_km2
    mags, frac = gr_rates(1.0, BACKGROUND_MMAX)  # shape of the distribution only
    frac = frac / frac.sum()
    age = None
    if project.hist is not None and "basement_age_ma" in project.hist.layers:
        age = np.nan_to_num(project.hist.layers["basement_age_ma"].astype(np.float64)).ravel()
    craton = 1.0 if age is None else np.where(age > 1500.0, 0.3, 1.0)
    rate = BACKGROUND_RATE_KM2 * area * craton * np.ones(n)
    curve = np.zeros((len(PGA_LEVELS_G), n))
    for mi, m in enumerate(mags):
        # a point source within the hex: typical distance ~ half the hex size, depth 10 km
        r = math.hypot(0.5 * lay.spacing_km, 10.0)
        for li, lv in enumerate(PGA_LEVELS_G):
            curve[li] += rate * frac[mi] * exceedance_given(m, r, lv)
    m6 = rate * frac[mags >= 6.0].sum()
    return {"curve": curve, "rate_m6_50": m6 * min(1.0, math.pi * 50.0**2 / area)}


def synthetic_catalog(project, segments, years: float = 500.0, m_min: float = 6.0) -> list[dict]:
    """A stationary Poisson catalogue of Mw >= ``m_min`` events on the segments (synthetic
    time, named stream ``hazards/seismic``): epicentres and rupture lengths for display."""
    from ..rng import Stream

    rng = Stream(project.config.seed, "hazards/seismic/catalog")
    lay = project.layout
    hx, hy = lay.centers()
    fx, fy = hx.ravel(), hy.ravel()
    out = []
    for seg in segments:
        mags, rates = seg["mags"], seg["rates"]
        sel = mags >= m_min
        lam = float(rates[sel].sum()) * years
        if lam <= 0:
            continue
        # Poisson count by inversion on a fixed uniform (no generator algorithms)
        u = float(rng.random())
        k, p, c = 0, math.exp(-lam), math.exp(-lam)
        while u > c and k < 1000:
            k += 1
            p *= lam / k
            c += p
        cdf = np.cumsum(rates[sel]) / rates[sel].sum()
        for _ in range(k):
            m = float(mags[sel][min(np.searchsorted(cdf, float(rng.random())), cdf.size - 1)])
            h = seg["hexes"][int(rng.integer(len(seg["hexes"])))]
            out.append(
                {
                    "event_id": f"EQ-{seg['fault_id']}-{len(out):05d}",
                    "fault_id": seg["fault_id"],
                    "source_type": seg["source_type"],
                    "mw": round(m, 2),
                    "depth_km": seg["depth_km"],
                    "x_km": round(float(fx[h]), 2),
                    "y_km": round(float(fy[h]), 2),
                    "time_yr": round(float(rng.random()) * years, 2),
                    "rupture_length_km": round(float(rupture_length_km(m, seg["width_km"])), 1),
                    "parent_event_id": None,
                }
            )
    out.sort(key=lambda e: (e["time_yr"], e["event_id"]))
    return out


def tsunami(project, segments) -> dict:
    """Arrival time (min) of a long wave from the nearest segment able to host Mw >= 8,
    along the water (``c = sqrt(g h)``), and an exposure index of coastal land."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import dijkstra

    from ..stages.raster import neighbor_index

    lay = project.layout
    shape = (lay.height, lay.width)
    H = project.hydro.layers
    ocean = H["ocean_mask"].astype(bool).ravel()
    depth = np.maximum(-np.nan_to_num(H["elevation_m"].astype(np.float64)).ravel(), 5.0)
    speed = np.sqrt(G_STD * depth)  # m/s
    src = set()
    rate_src = {}
    for seg in segments:
        if seg["source_type"] != "subduction_interface" or seg["mmax"] < 8.0:
            continue
        r8 = float(seg["rates"][seg["mags"] >= 8.0].sum())
        for h in seg["hexes"]:
            # the source hexes and their ocean neighbours
            src.add(int(h))
            rate_src[int(h)] = rate_src.get(int(h), 0.0) + r8 / len(seg["hexes"])
    arrival = np.full(ocean.size, np.inf)
    if src:
        rows, cols, w = [], [], []
        for d in range(6):
            nb, valid = neighbor_index(lay, d)
            nb = nb.ravel()
            ok = valid.ravel() & ocean & ocean[nb]
            i = np.nonzero(ok)[0]
            j = nb[i]
            rows.append(i)
            cols.append(j)
            w.append(lay.spacing_km * 1000.0 / (0.5 * (speed[i] + speed[j])) / 60.0)
        g = coo_matrix(
            (np.concatenate(w), (np.concatenate(rows), np.concatenate(cols))),
            shape=(ocean.size, ocean.size),
        ).tocsr()
        seeds = sorted(s for s in src if ocean[s])
        if not seeds:  # the boundary hexes are on land: start from their ocean neighbours
            for s in src:
                for d in range(6):
                    nb, valid = neighbor_index(lay, d)
                    if valid.ravel()[s] and ocean[nb.ravel()[s]]:
                        seeds.append(int(nb.ravel()[s]))
            seeds = sorted(set(seeds))
        if seeds:
            arrival = dijkstra(g, indices=seeds, min_only=True)
    land = ~ocean
    coast_arr = np.full(ocean.size, np.inf)
    for d in range(6):
        nb, valid = neighbor_index(lay, d)
        nb = nb.ravel()
        coast_arr = np.where(
            valid.ravel() & land & ocean[nb], np.minimum(coast_arr, arrival[nb]), coast_arr
        )
    total_rate = sum(rate_src.values())
    z = np.nan_to_num(H["elevation_m"].astype(np.float64)).ravel()
    low = np.clip(1.0 - z / 30.0, 0.0, 1.0)
    reach = np.isfinite(coast_arr)
    expo = np.where(reach, low * np.exp(-np.where(reach, coast_arr, 0) / 600.0), 0.0)
    return {
        "arrival_min": np.where(np.isfinite(arrival), arrival, np.nan)
        .reshape(shape)
        .astype(np.float32),
        "coastal_arrival_min": np.where(reach, coast_arr, np.nan).reshape(shape).astype(np.float32),
        "exposure_index": expo.reshape(shape).astype(np.float32),
        "source_rate_m8_per_yr": total_rate,
        "note": "long-wave travel time along water paths; exposure is an index, no run-up",
    }


def susceptibility(project, segments) -> np.ndarray:
    """0..1 tectonic susceptibility (no frequency): moment release density near the hex."""
    from scipy import ndimage

    lay = project.layout
    n = lay.width * lay.height
    dens = np.zeros(n)
    for seg in segments:
        h = np.asarray(seg["hexes"])
        dens[h] += seg["moment_rate_nm_yr"] / max(h.size, 1)
    dens = dens.reshape(lay.height, lay.width)
    sig = max(1.0, 100.0 / lay.spacing_km)
    sm = ndimage.gaussian_filter(
        dens, sig, mode="wrap" if core.wraps_east_west(project) else "constant"
    )
    s = np.log10(np.maximum(sm, 1.0))
    return np.clip((s - 14.0) / 5.0, 0.0, 1.0).astype(np.float32)
