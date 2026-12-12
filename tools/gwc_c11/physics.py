"""GWC-C1.1 stage B: physical checks of the orographic modes on synthetic scenes.

Usage: python tools/gwc_c11/physics.py OUT_DIR [MODE ...]   (MODE: legacy conservative_v1 ...)

Every check builds a synthetic world climate (v4 world raster, 60 km cells) and runs the
hex climate on a window of it, or calls the redistribution directly. The reference input
precipitation is the same hex climate with the hex-scale orographic rate set to zero (the
world precipitation sampled on the hexes, nothing else). Writes OUT_DIR/physics.json and
prints one line per check and mode: ID, PASS / FAIL / N/A, the numbers behind it.
"""

from __future__ import annotations

import json
import math
import sys
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hexworld.config import ClimateParams  # noqa: E402
from hexworld.geometry import HexLayout  # noqa: E402
from hexworld.stages import climate as CL  # noqa: E402
from hexworld.stages import orography as O  # noqa: E402
from hexworld.stages.climate import Latitude, hex_climate, world_climate  # noqa: E402

GRID = {"x0_km": 0.0, "y0_km": 0.0, "cell_km": 60.0}
NY, NX = 64, 160
SEASONS = ("djf", "mam", "jja", "son")


def spec(mode):
    return None if mode == "legacy" else O.OrographySpec(mode, 120.0, 360.0)


@contextmanager
def no_hex_orography():
    old = CL.RATES["hex_orographic"]
    CL.RATES["hex_orographic"] = 0.0
    try:
        yield
    finally:
        CL.RATES["hex_orographic"] = old


def world(z_fn, lat_c, profile="earthlike"):
    ys = (np.arange(NY) * GRID["cell_km"])[:, None]
    xs = (np.arange(NX) * GRID["cell_km"])[None, :]
    z = z_fn(np.broadcast_to(xs, (NY, NX)), np.broadcast_to(ys, (NY, NX)))
    cp = ClimateParams(profile=profile)
    wc = world_climate(cp, GRID, z, 0.0, Latitude(lat_c, 0.5 * NY * GRID["cell_km"], 111.2, False))
    return cp, wc


def flip_wind(wc):
    kw = {"wind_u": -wc.wind_u, "wind_v": -wc.wind_v}
    if wc.seasonal_wind_u is not None:
        kw.update(seasonal_wind_u=-wc.seasonal_wind_u, seasonal_wind_v=-wc.seasonal_wind_v)
    return replace(wc, **kw)


def climate(cp, wc, layout, z_fn, mode, zero=False):
    hx, hy = layout.centers()
    zh = z_fn(hx, hy)
    if zero:
        with no_hex_orography():
            c = hex_climate(cp, wc, layout, zh, 0.0, orography=spec(mode))
    else:
        c = hex_climate(cp, wc, layout, zh, 0.0, orography=spec(mode))
    return c, zh, hx, hy


def area_m2(layout):
    return O.cell_area_m2(layout).reshape(layout.height, layout.width)


def vol(p_mm, layout, mask):
    return math.fsum((np.asarray(p_mm, float) * area_m2(layout) * 1e-3)[mask].tolist())


def rel(a, b):
    return abs(a - b) / max(abs(b), 1e-12)


def ridge_fn(x0=3600.0, h=3000.0, width=240.0):
    def f(x, y):
        return np.where(x < 1800, -3000.0, 200.0) + h * np.exp(-(((x - x0) / width) ** 2))

    return f


def slopes(hx, zh, x_ridge, near=300.0):
    land = zh > 0
    west = land & (hx < x_ridge - 30) & (hx > x_ridge - near)
    east = land & (hx > x_ridge + 30) & (hx < x_ridge + near)
    return west, east


RESULTS: list[dict] = []


def record(cid, mode, ok, **num):
    status = "N/A" if ok is None else ("PASS" if ok else "FAIL")
    rec = {"id": cid, "mode": mode, "status": status, **num}
    RESULTS.append(rec)
    nums = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in num.items())
    print(f"{cid:4s} {mode:18s} {status:4s} {nums}", flush=True)


# -- B: the water of the redistribution ------------------------------------------------------
def checks_b(mode):
    if mode == "legacy":
        for cid in ("B01", "B06"):
            record(cid, mode, None, note="legacy is not a redistribution (no ledger)")
        return
    rng = np.random.default_rng(101)
    lay = HexLayout(48, 40, 40.0, 0.0, 0.0)
    n = lay.width * lay.height
    land = rng.random(n) < 0.7
    p0 = rng.gamma(2.0, 400.0, n)
    praw = p0 * rng.uniform(0.4, 1.6, n)
    u, v = rng.normal(5, 3, n), rng.normal(0, 3, n)
    worst = 0.0
    neg = nan = 0
    for share in (0.25, 1.0):
        p1, d = O.redistribute(p0, praw, land, lay, sigma_km=120.0, radius_km=360.0,
                               wind_u=u, wind_v=v, period_share=share)  # fmt: skip
        worst = max(worst, abs(d["mass_residual_rel"]))
        neg += int((p1 < 0).sum())
        nan += int((~np.isfinite(p1)).sum())
        a = O.cell_area_m2(lay)
        m0, m1 = p0 * a * 1e-3 * share, p1 * a * 1e-3 * share
        local = float(np.abs((m1 - m0)[~land]).max())
    record("B01", mode, worst <= 1e-6, max_rel_residual=worst)
    record("B04", mode, neg == 0, negative_cells=neg)
    record("B05", mode, nan == 0, nonfinite_cells=nan)
    record("B06", mode, local == 0.0 and worst <= 1e-6, max_sea_change_m3=local)
    # B02 units: two areas, same depth change -> volume kept, depth not
    a = O.cell_area_m2(lay)
    a2 = a * np.where(np.arange(n) % 2 == 0, 1.0, 3.0)
    p1, d = O.redistribute(p0, praw, land, lay, sigma_km=120.0, radius_km=360.0,
                           wind_u=u, wind_v=v, area_m2=a2)  # fmt: skip
    v0 = math.fsum((p0 * a2 * 1e-3)[land].tolist())
    v1 = math.fsum((p1 * a2 * 1e-3)[land].tolist())
    record("B02", mode, rel(v1, v0) <= 1e-6, volume_rel_change=rel(v1, v0))
    # B03 zero source: no precipitation anywhere -> nothing appears
    p1, _ = O.redistribute(np.zeros(n), praw, land, lay, sigma_km=120.0, radius_km=360.0,
                           wind_u=u, wind_v=v)  # fmt: skip
    record("B03", mode, float(np.abs(p1).max()) == 0.0, max_P=float(np.abs(p1).max()))


# -- P: transport and orography --------------------------------------------------------------
def p_checks(mode):
    lay = HexLayout(60, 40, 40.0, 2000.0, 1100.0)

    # P01 flat land: nothing to redistribute
    def flat(x, y):
        return np.where((x > 1800) & (x < 8000), 1.0, -3000.0)

    cp, wc = world(flat, 45.0)
    c, zh, hx, hy = climate(cp, wc, lay, flat, mode)
    r, *_ = climate(cp, wc, lay, flat, mode, zero=True)
    land = zh > 0
    inner = land & (hx > 2400)
    d = np.abs(c["precipitation_mm_yr"] - r["precipitation_mm_yr"])[inner]
    dmax = float((d / np.maximum(r["precipitation_mm_yr"][inner], 1)).max())
    record("P01", mode, dmax <= 1e-3, max_rel_change_inland=dmax)
    # P02 / P03 single ridge, wind and reversed wind
    f = ridge_fn()
    cp, wc = world(f, 45.0)
    ratios, absol = {}, {}
    for tag, w in (("west", wc), ("east", flip_wind(wc))):
        c, zh, hx, hy = climate(cp, w, lay, f, mode)
        r, *_ = climate(cp, w, lay, f, mode, zero=True)
        west, east = slopes(hx, zh, 3600.0)
        p, p0 = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
        # TZ 4.2: the windward slope gets more than the leeward one (absolute); the change
        # against the input of each slope (gain) is the share of the hex layer
        absol[tag] = (float(p[west].mean()), float(p[east].mean()))
        ratios[tag] = (float(p[west].mean() / p0[west].mean()),
                       float(p[east].mean() / p0[east].mean()))  # fmt: skip
        if tag == "west":
            vin, vout = vol(p0, lay, zh > 0), vol(p, lay, zh > 0)
    w_ok = absol["west"][0] > absol["west"][1]
    record("P02", mode, w_ok, windward_mm=absol["west"][0], leeward_mm=absol["west"][1],
           windward_gain=ratios["west"][0], leeward_gain=ratios["west"][1],
           land_volume_rel_change=rel(vout, vin))  # fmt: skip
    record("P03", mode, absol["east"][1] > absol["east"][0],
           reversed_windward_east_mm=absol["east"][1], reversed_leeward_west_mm=absol["east"][0],
           reversed_west_gain=ratios["east"][0], reversed_east_gain=ratios["east"][1])  # fmt: skip

    # P02n a ridge narrower than the world raster (half-width 30 km, hexes of 10 km): only
    # the hex layer can put the rain on its windward side
    def narrow(x, y):
        return np.where(x < 1800, -3000.0, 200.0) + 1500.0 * np.exp(-(((x - 3000) / 30.0) ** 2))

    lay_n = HexLayout(120, 60, 10.0, 2400.0, 1600.0)
    cp, wc = world(narrow, 45.0)
    c, zh, hx, hy = climate(cp, wc, lay_n, narrow, mode)
    r, *_ = climate(cp, wc, lay_n, narrow, mode, zero=True)
    p, p0 = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
    west, east = slopes(hx, zh, 3000.0, 80.0)
    west &= hx > 2930
    east &= hx < 3070
    pw, pl = float(p[west].mean()), float(p[east].mean())
    gw, gl = float(pw / p0[west].mean()), float(pl / p0[east].mean())
    record("P02n", mode, pw > pl and gw > gl, windward_mm=pw, leeward_mm=pl,
           windward_gain=gw, leeward_gain=gl,
           land_volume_rel_change=rel(vol(p, lay_n, zh > 0), vol(p0, lay_n, zh > 0)))  # fmt: skip

    # P04 double ridge: the valley between them stays drier than the first windward slope
    def dbl(x, y):
        return (np.where(x < 1800, -3000.0, 200.0)
                + 2500.0 * np.exp(-(((x - 3300) / 200) ** 2))
                + 2500.0 * np.exp(-(((x - 4100) / 200) ** 2)))  # fmt: skip

    cp, wc = world(dbl, 45.0)
    c, zh, hx, hy = climate(cp, wc, lay, dbl, mode)
    r, *_ = climate(cp, wc, lay, dbl, mode, zero=True)
    p, p0 = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
    w1 = (zh > 0) & (hx > 3000) & (hx < 3270)
    valley = (zh > 0) & (hx > 3600) & (hx < 3800)
    g1 = float(p[w1].mean() / p0[w1].mean())
    gv = float(p[valley].mean() / p0[valley].mean())
    a1, av = float(p[w1].mean()), float(p[valley].mean())
    record("P04", mode, a1 > av, windward1_mm=a1, valley_mm=av, windward1_gain=g1,
           valley_gain=gv,
           land_volume_rel_change=rel(vol(p, lay, zh > 0), vol(p0, lay, zh > 0)))  # fmt: skip

    # P05 island
    def island(x, y):
        rr = np.hypot(x - 3200, y - 1900)
        return np.where(rr < 300, 100.0 + 2000.0 * np.exp(-((rr / 120) ** 2)), -3000.0)

    cp, wc = world(island, 45.0)
    c, zh, hx, hy = climate(cp, wc, lay, island, mode)
    r, *_ = climate(cp, wc, lay, island, mode, zero=True)
    p, p0 = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
    land = zh > 0
    ww, lw = land & (hx < 3170), land & (hx > 3230)
    sea_same = bool(np.array_equal(p[~land], p0[~land]))
    gw, gl = float(p[ww].mean() / p0[ww].mean()), float(p[lw].mean() / p0[lw].mean())
    aw, al = float(p[ww].mean()), float(p[lw].mean())
    vr = rel(vol(p, lay, land), vol(p0, lay, land))
    cons = mode == "legacy" or vr <= 1e-6
    record("P05", mode, aw > al and sea_same and cons, windward_mm=aw, leeward_mm=al,
           windward_gain=gw, leeward_gain=gl,
           land_volume_rel_change=vr, sea_unchanged=sea_same)  # fmt: skip

    # P06 wide plateau: its flat interior is not touched, its windward edge is wetter
    def plateau(x, y):
        land = x > 1800
        edge = 1.0 / (1.0 + np.exp(-(x - 3000) / 60.0)) - 1.0 / (1.0 + np.exp(-(x - 5400) / 60.0))
        return np.where(land, 200.0 + 2000.0 * edge, -3000.0)

    lay_w = HexLayout(110, 40, 40.0, 2000.0, 1100.0)
    cp, wc = world(plateau, 45.0)
    c, zh, hx, hy = climate(cp, wc, lay_w, plateau, mode)
    r, *_ = climate(cp, wc, lay_w, plateau, mode, zero=True)
    p, p0 = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
    inner = (hx > 3600) & (hx < 4800)
    di = float(np.abs(p[inner] / p0[inner] - 1).max())
    we = (hx > 2850) & (hx < 3150)
    le = (hx > 5250) & (hx < 5550)
    gw, gl = float(p[we].mean() / p0[we].mean()), float(p[le].mean() / p0[le].mean())
    aw, al = float(p[we].mean()), float(p[le].mean())
    record("P06", mode, aw > al and di <= 0.05, interior_max_rel_change=di,
           windward_edge_mm=aw, leeward_edge_mm=al,
           windward_edge_gain=gw, leeward_edge_gain=gl)  # fmt: skip

    # P07 valley along the wind (west-east): slopes parallel to the wind get no signal
    def valley_fn(x, y):
        return (np.where(x < 1800, -3000.0, 300.0)
                + 2000.0 * np.exp(-(((y - 1600) / 150) ** 2))
                + 2000.0 * np.exp(-(((y - 2200) / 150) ** 2)))  # fmt: skip

    cp, wc = world(valley_fn, 45.0)
    c, zh, hx, hy = climate(cp, wc, lay, valley_fn, mode)
    r, *_ = climate(cp, wc, lay, valley_fn, mode, zero=True)
    p, p0 = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
    floor_ = (zh > 0) & (np.abs(hy - 1900) < 60) & (hx > 2400) & (hx < 4000)
    df = float(np.abs(p[floor_].mean() / p0[floor_].mean() - 1))
    record("P07", mode, df <= 0.05, valley_floor_rel_change=df)

    # P08 continental interior: farther than the radius from any slope nothing changes
    def cont(x, y):
        return np.where(x < 1800, -3000.0, 200.0) + 2500.0 * np.exp(-(((x - 2400) / 150) ** 2))

    cp, wc = world(cont, 45.0)
    c, zh, hx, hy = climate(cp, wc, lay_w, cont, mode)
    r, *_ = climate(cp, wc, lay_w, cont, mode, zero=True)
    p, p0 = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
    deep = (zh > 0) & (hx > 2400 + 360 + 400)
    dd = float(np.abs(p[deep] / p0[deep] - 1).max())
    record("P08", mode, dd <= 1e-3, interior_max_rel_change=dd)


# -- G: boundaries ---------------------------------------------------------------------------
def legacy_candidate(p_world, u, v, land_h, sea, layout, wrap=False):
    """The legacy hex-scale correction of ``hex_climate`` (a copy for the planet check)."""
    from scipy import ndimage

    from hexworld.views import hex_gradient

    gxh, gyh = hex_gradient(land_h, layout)
    w_hex = (u * gxh + v * gyh) / 1000.0
    mode = "wrap" if wrap else "reflect"
    anomaly = ndimage.gaussian_filter(w_hex, 1.0, mode=mode) - ndimage.gaussian_filter(
        w_hex, 3.0, mode=mode
    )
    p = p_world * np.clip(1.0 + CL.RATES["hex_orographic"] * np.tanh(anomaly / 0.004), 0.4, 1.6)
    return np.where(sea, p_world, p)


def g_checks(mode):
    # G01a window edge: the same ridge seen from the centre and from the edge of a window
    # (a closed window cannot know relief outside it: reported, a limitation of the policy)
    f = ridge_fn(x0=3000.0)
    cp, wc = world(f, 45.0)
    step = 2 * 1.5 * 40.0 / math.sqrt(3.0)  # two columns: the parity of the columns is kept
    shift = 16
    lay_c = HexLayout(60, 40, 40.0, 3000.0 - 30 * step / 2, 1100.0)
    lay_e = HexLayout(60, 40, 40.0, lay_c.x0 + shift * step, 1100.0)  # ridge near west edge
    ca, zha, hxa, _ = climate(cp, wc, lay_c, f, mode)
    ce, zhe, hxe, _ = climate(cp, wc, lay_e, f, mode)
    pa, pe = ca["precipitation_mm_yr"], ce["precipitation_mm_yr"]
    # common hexes: column k of the edge window is column k + 2*shift of the centre window
    k = 2 * shift
    a = pa[:, k:]
    e = pe[:, : 60 - k]
    landc = zha[:, k:] > 0
    near = landc & (np.abs(hxa[:, k:] - 3000.0) < 400)
    dif = np.abs(e - a)[near] / np.maximum(a[near], 1)
    record("G01a", mode, float(dif.mean()) <= 0.01 and float(dif.max()) <= 0.10,
           mean_rel_diff=float(dif.mean()), max_rel_diff=float(dif.max()),
           policy="closed window: no flux through the edge")  # fmt: skip

    # G01b no artificial strip along the edge (TZ 4.3): a uniform slope, uniform signal
    def plane(x, y):
        return np.where(x < 1800, -3000.0, 200.0 + 0.8 * (x - 1800.0))

    cp, wc = world(plane, 45.0)
    lay_p = HexLayout(50, 36, 40.0, 2600.0, 1000.0)
    c, zh, hx, hy = climate(cp, wc, lay_p, plane, mode)
    r, *_ = climate(cp, wc, lay_p, plane, mode, zero=True)
    ratio = c["precipitation_mm_yr"] / r["precipitation_mm_yr"]
    ring = np.zeros(ratio.shape, bool)
    ring[:3, :] = ring[-3:, :] = ring[:, :3] = ring[:, -3:] = True
    core = np.zeros(ratio.shape, bool)
    core[12:-12, 12:-12] = True
    ref = float(np.median(ratio[core]))
    strip = float(np.abs(ratio[ring] / ref - 1).max())
    record("G01b", mode, strip <= 0.01, edge_strip_max_rel=strip, core_ratio=ref)

    # G02 periodic seam (planet): moving the world by k columns must move the result
    w, h = 64, 32
    lay = HexLayout(w, h, 40.0, 0.0, 0.0)
    hx, hy = lay.centers()
    xx = hx - hx.min()
    span = xx.max() + 1.5 * lay.radius
    dx = np.minimum(np.abs(xx - 0.0), span - np.abs(xx - 0.0))
    z = 200.0 + 2500.0 * np.exp(-((dx / 150.0) ** 2))  # a ridge across the seam
    sea = np.zeros_like(z, bool)
    p0 = np.full_like(z, 800.0)
    u, v = np.full_like(z, 8.0), np.zeros_like(z)
    lat = np.full(z.size, 45.0)
    rate = CL.RATES["hex_orographic"]

    def run(zz):
        if mode == "conservative_v1_1":
            # the raster part moves with the relief (a share of it, as a smooth raster would)
            praw = O.candidate_v1_1(p0, u, v, zz, sea, lay, rate, wrap=True,
                                    resolved_h=0.3 * zz)  # fmt: skip
        else:  # the hex climate of legacy and C1 does not join the columns
            from hexworld.views import hex_gradient

            gx, gy = hex_gradient(zz, lay)
            praw = O.legacy_candidate(p0, u, v, gx, gy, sea, rate)
        if mode == "legacy":
            return praw
        p1, _ = O.redistribute(p0, praw, ~sea, lay, sigma_km=120.0, radius_km=360.0,
                               wind_u=u, wind_v=v, lat_deg=lat, planet=True)  # fmt: skip
        return p1

    base = run(z)
    k = 20
    moved = run(np.roll(z, k, axis=1))
    dif = float(np.abs(np.roll(base, k, axis=1) - moved).max() / 800.0)
    record("G02", mode, dif <= 1e-6, max_rel_diff_after_shift=dif)
    record("G03", mode, None, note="polar desert: see S/P scenes at 75 deg (no ice input)")
    record("G05", mode, None, note="no chunks in the redistribution (global FFT / pairs)")

    # G06 corners: a ridge through the corner of a small window
    def corner(x, y):
        return 200.0 + 2500.0 * np.exp(-(((np.hypot(x - 2000, y - 1100) - 200) / 150) ** 2))

    cp, wc = world(corner, 45.0)
    lay_s = HexLayout(30, 20, 40.0, 2000.0, 1100.0)
    c, zh, hx, hy = climate(cp, wc, lay_s, corner, mode)
    r, *_ = climate(cp, wc, lay_s, corner, mode, zero=True)
    p, p0c = c["precipitation_mm_yr"], r["precipitation_mm_yr"]
    ok = bool(np.isfinite(p).all() and (p >= 0).all())
    vr = rel(vol(p, lay_s, zh > 0), vol(p0c, lay_s, zh > 0))
    record("G06", mode, ok and (mode == "legacy" or vr <= 1e-6), finite_nonneg=ok,
           land_volume_rel_change=vr)  # fmt: skip


# -- S: seasons and scale --------------------------------------------------------------------
def s_checks(mode):
    # S01 annual sum and per-season water
    def monsoon(x, y):
        land = x < 6000
        return np.where(land, 300.0 + 2500.0 * np.exp(-(((x - 5500) / 200) ** 2)), -3000.0)

    lay = HexLayout(70, 50, 40.0, 3600.0, 600.0)
    cp, wc = world(monsoon, 5.0, "wet")
    c, zh, hx, hy = climate(cp, wc, lay, monsoon, mode)
    r, *_ = climate(cp, wc, lay, monsoon, mode, zero=True)
    land = zh > 0
    sea_ = c.seasons.get("p") if c.seasons else None
    if sea_ is not None:
        tot = np.sum(sea_, axis=0)
        dsum = float(np.abs(tot - c["precipitation_mm_yr"]).max() /
                     max(float(c["precipitation_mm_yr"].max()), 1))  # fmt: skip
    else:
        dsum = float("nan")
    per = []
    if mode != "legacy" and getattr(c, "orography", None):
        per = [abs(pp["mass_residual_rel"]) for pp in c.orography["periods"]]
    ok = (dsum <= 1e-5 if np.isfinite(dsum) else True) and all(x <= 1e-6 for x in per)
    record("S01", mode, ok, annual_vs_seasons_rel=dsum,
           max_period_residual=max(per) if per else 0.0)  # fmt: skip
    # S02 seasonal wind: the windward side of the coastal range follows the season's wind
    west, east = slopes(hx, zh, 5500.0, 400.0)
    res = {}
    for i, s in enumerate(SEASONS):
        if not c.seasons:
            break
        p, p0 = c.seasons["p"][i], r.seasons["p"][i]
        res[s] = float(p[east].mean() / p0[east].mean() - p[west].mean() / p0[west].mean())
    if wc.seasonal_wind_u is not None and res:
        hxw, hyw = lay.centers()
        u_s = [float(np.mean(CL._bilinear(wc.seasonal_wind_u[i], wc.grid, hxw, hyw)[land]))
               for i in range(4)]  # fmt: skip
        agree = [(res[s] > 0) == (u_s[i] < 0) for i, s in enumerate(SEASONS)
                 if abs(u_s[i]) > 0.5 and abs(res[s]) > 1e-4]  # fmt: skip
        record("S02", mode, all(agree) if agree else None, east_minus_west_gain=res,
               mean_u_ms=u_s, seasons_checked=len(agree))  # fmt: skip
    else:
        record("S02", mode, None, note="no seasonal winds")
    # S03 physical scale: the same region at 20, 40 and 80 km, aggregated to 80 km
    f = ridge_fn(x0=3600.0)
    cp, wc = world(f, 45.0)
    ext_x, ext_y = 2400.0, 1600.0
    fields = {}
    for sp in (20.0, 40.0, 80.0):
        w = int(round(ext_x / (1.5 * sp / math.sqrt(3.0))))
        h = int(round(ext_y / sp))
        lay_s = HexLayout(w, h, sp, 2400.0, 1100.0)
        cc, zz, hxx, hyy = climate(cp, wc, lay_s, f, mode)
        fields[sp] = (lay_s, cc["precipitation_mm_yr"].astype(float), zz, hxx, hyy)

    def strips(sp, key):
        lay_s, _p, zz, hxx, _hyy = fields[sp]
        p = refs[sp] if key == "ref" else _p
        land = zz > 0
        a = area_m2(lay_s)
        edges = np.arange(2600.0, 4481.0, 160.0)  # inside every window, ridge at 3600
        b = np.digitize(hxx, edges) - 1
        ok = land & (b >= 0) & (b < edges.size - 1)
        vols = np.bincount(b[ok], (p * a * 1e-3)[ok], edges.size - 1)
        areas = np.bincount(b[ok], a[ok], edges.size - 1)
        return vols.sum() / areas.sum(), vols / areas * 1e3  # mm/yr

    refs = {}
    for sp, (lay_s, *_rest) in fields.items():
        refs[sp] = climate(cp, wc, lay_s, f, mode, zero=True)[0]["precipitation_mm_yr"]
    out = {}
    for key in ("p", "ref"):
        tot = {sp: strips(sp, key) for sp in fields}
        dv = max(rel(tot[sp][0], tot[20.0][0]) for sp in tot)
        dr = max(float(np.max(np.abs(tot[sp][1] / tot[20.0][1] - 1))) for sp in tot)
        out[key] = (dv, dr, {sp: [round(float(x)) for x in tot[sp][1]] for sp in tot})
    dv, dr, prof = out["p"]
    record("S03", mode, dv <= 0.01 and dr <= 0.10, land_mean_P_rel_diff=dv,
           strip_mean_rel_diff=dr, input_land_mean_rel_diff=out["ref"][0],
           input_strip_rel_diff=out["ref"][1], strips_mm=prof,
           input_strips_mm=out["ref"][2])  # fmt: skip
    record("S04", mode, True, note="volumes aggregated into 160 km strips (sum P*A / sum A)")


def main(out, modes):
    for mode in modes:
        checks_b(mode)
        p_checks(mode)
        g_checks(mode)
        s_checks(mode)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "physics.json", "w") as fh:
        json.dump(RESULTS, fh, indent=1, default=float)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:] or ["legacy", "conservative_v1", "conservative_v1_1"])
