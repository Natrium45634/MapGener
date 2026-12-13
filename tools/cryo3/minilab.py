"""Cryo 3.0 C3-2a mini-lab: synthetic hex windows, exact references, solver runs.

Research tool for ``docs/cryo3/BENCHMARK_PLAN.md`` §7 (parameters fixed there before any
run). Every run is a separate process (``run`` / ``transient``) so its peak RSS is its own.

    PYTHONPATH=src python tools/cryo3/minilab.py run V04 --res 4 --solver d1 --start zero OUT.json
    PYTHONPATH=src python tools/cryo3/minilab.py transient V05 --res 4 --dt 1 --years 3000 OUT.npz
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass

import numpy as np

from hexworld import hexgrid
from hexworld.cryo import geometry as G
from hexworld.cryo import steady as ST
from hexworld.cryo import transport as T
from hexworld.geometry import HexLayout

N_GLEN = 3


# -- grids ---------------------------------------------------------------------------------
@dataclass
class Grid:
    lay: HexLayout
    geom: object
    x: np.ndarray  # m, centred
    y: np.ndarray
    nbr: np.ndarray  # (n, 6) neighbour index or -1


def window(half_x_km, half_y_km, spacing_km):
    w = int(round(2 * half_x_km / (1.5 * spacing_km / math.sqrt(3)))) + 1
    h = int(round(2 * half_y_km / spacing_km)) + 1
    lay = HexLayout(w, h, spacing_km, 0.0, 0.0)
    geom = G.build(lay)
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    x, y = lay.center(cols, rows)
    x = np.asarray(x, float) * 1e3
    y = np.asarray(y, float) * 1e3
    nbr = -np.ones((w * h, 6), dtype=np.int64)
    for d in range(6):
        c, r = hexgrid.offset_neighbor(cols, rows, d)
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        nbr[ok, d] = (r * w + c)[ok]
    return Grid(lay, geom, x - x.mean(), y - y.mean(), nbr)


# -- exact references ----------------------------------------------------------------------
def gamma(rho=917.0, a_yr=1e-16, n=N_GLEN):
    return 2.0 * a_yr / (n + 2) * (rho * 9.81) ** n


def vialov(r, M=0.3, L=40e3, gam=None, n=N_GLEN):
    gam = gamma() if gam is None else gam
    u = (
        2.0
        * (M / (2.0 * gam)) ** (1.0 / n)
        * (L ** ((n + 1) / n) - np.minimum(r, L) ** ((n + 1) / n))
    )
    return np.where(r < L, np.maximum(u, 0.0) ** (n / (2 * n + 2)), 0.0)


def eismint_mm_b(d):
    return np.minimum(0.5, 1e-5 * (450e3 - d))


def radial_steady(bfun, gam=None, n=N_GLEN, rmax=800e3, dr=10.0):
    """Exact axisymmetric steady SIA on a flat bed (free margin where the flux vanishes)."""
    gam = gamma() if gam is None else gam
    r = np.arange(0.0, rmax + dr, dr)
    b = bfun(r)
    cum = np.concatenate([[0.0], np.cumsum(0.5 * (b[1:] * r[1:] + b[:-1] * r[:-1]) * dr)])
    q = np.where(r > 0, cum / np.maximum(r, 1e-30), 0.0)
    neg = np.nonzero((q <= 0) & (r > 0))[0]
    im = neg[0] if neg.size else r.size - 1
    R = r[im]
    f = (np.maximum(q[: im + 1], 0.0) / gam) ** (1.0 / n)
    tail = np.concatenate([np.cumsum((0.5 * (f[1:] + f[:-1]) * dr)[::-1])[::-1], [0.0]])
    u = (2 * n + 2) / n * tail
    H = np.zeros_like(r)
    H[: im + 1] = u ** (n / (2 * n + 2))
    return r, H, R


def jarosch_1d(x, xm=20e3, xs=7e3, b0=500.0, m0=2.0, rho=917.0, n=N_GLEN, dx=0.5):
    """Steady SIA over a bedrock step (Jarosch, Schoof & Anslow 2013, eqs. 48, 50, 52) with
    their flux (53) ``Q = m0 x^n (xm - x)^n / xm^(2n-1)`` (zero at the margin xm)."""
    gam = gamma(rho=rho)
    s = np.arange(0.0, xm + dx, dx)
    Q = m0 * s**n * np.abs(xm - s) ** (n - 1) * (xm - s) / xm ** (2 * n - 1)
    f = (np.maximum(Q, 0.0) / gam) ** (1.0 / n)
    c = (2 * n + 2) / n
    seg = 0.5 * (f[1:] + f[:-1]) * dx
    tail = np.concatenate([np.cumsum(seg[::-1])[::-1], [0.0]])  # int_s^xm
    u = c * tail
    h = u ** (n / (2 * n + 2))
    i_s = int(round(xs / dx))
    h_sp = h[i_s]
    h_sm = max(h_sp - b0, 0.0)
    up = s < xs
    u_up = h_sm ** ((2 * n + 2) / n) + c * (tail[up] - tail[i_s])
    h[up] = u_up ** (n / (2 * n + 2))
    xa = np.abs(np.asarray(x, float))
    return np.interp(xa, s, h, right=0.0), s, h


# -- scenarios -----------------------------------------------------------------------------
def smb_elev(beta, ela, bmax=1.0):
    return lambda s: np.minimum(beta * (s - ela), bmax)


def bed_massif(g):
    r = np.hypot(g.x, g.y)
    return 2500.0 * np.exp(-(r**2) / (2 * 25e3**2))


def smooth_field(g, scale_m, amp, seed):
    rng = np.random.default_rng(seed)
    k = 40
    kx = rng.normal(0, 1.0 / scale_m, k)
    ky = rng.normal(0, 1.0 / scale_m, k)
    ph = rng.uniform(0, 2 * np.pi, k)
    f = np.zeros(g.x.size)
    for m in range(k):
        f += np.cos(kx[m] * g.x + ky[m] * g.y + ph[m])
    f /= np.sqrt(k / 2.0)
    return amp * f


SCEN = {
    # id: (half window km, operator, bed, balance kind)
    "V01": dict(half=(64, 64), op="O1"),
    "V02b": dict(half=(64, 64), op="O1"),
    "V04": dict(half=(64, 64), op="O1"),
    "V09": dict(half=(750, 750), op="O1", d0=3.0e7),
    "V06": dict(half=(25, None), op="O1"),
    "V05": dict(half=(64, 64), op="O2"),
    "V05o1": dict(half=(64, 64), op="O1"),
    "S-inc": dict(half=(64, 64), op="O2"),
    "S-val": dict(half=(64, 64), op="O2"),
    "S-abl": dict(half=(64, 64), op="O2"),
    "S-multi": dict(half=(64, 64), op="O2"),
    "S-cplx": dict(half=(64, 64), op="O2"),
    # Cryo 4.0 H2 (docs/cryo4/BENCHMARK_PLAN.md section 9.1)
    "S-small": dict(half=(64, 64), op="O2"),
    "S-dry": dict(half=(64, 64), op="O2"),
    # Cryo 4.0 A' independent tasks (docs/cryo4/BENCHMARK_PLAN.md section 10.3)
    "S-ridge": dict(half=(64, 64), op="O2"),
    "S-plat": dict(half=(64, 64), op="O2"),
    "S-twin": dict(half=(64, 64), op="O2"),
    "S-world": dict(half=(1000, 1000), op="O2", sigma=250.0, dt=10.0),
    # Cryo 4.0 H3 independent world-scale tasks (docs/cryo4/BENCHMARK_PLAN.md section 11.5)
    "W1": dict(half=(600, 600), op="O2", sigma_per_km=6.0, dt=10.0),
    "W2": dict(half=(1100, 1100), op="O2", sigma_per_km=6.0, dt=10.0),
    "W2b": dict(half=(1100, 1100), op="O2", sigma_per_km=6.0, dt=10.0),  # log 023
    "W3": dict(half=(1000, 1000), op="O2", sigma_per_km=6.0, dt=10.0),
    "W4": dict(half=(500, 500), op="O2", sigma_per_km=6.0, dt=10.0),
    "W5": dict(half=(400, 400), op="O2", sigma_per_km=6.0, dt=10.0),
    "W6": dict(half=(600, 600), op="O2", sigma_per_km=6.0, dt=10.0),
    # Cryo 4.0 H3.1 diagnosis variants of W1 (docs/cryo4/BENCHMARK_PLAN.md section 12.1)
    "W1o1": dict(half=(600, 600), op="O1", dt=10.0),
    "W1s0": dict(half=(600, 600), op="O2", sigma=0.0, dt=10.0),
    # Cryo 4.0 H3.1 independent world-scale tasks (section 12.3)
    "Z1": dict(half=(900, 900), op="O2", sigma_per_km=6.0, dt=10.0),
    "Z2": dict(half=(1000, 1000), op="O2", sigma_per_km=6.0, dt=10.0),
    "Z3": dict(half=(800, 800), op="O2", sigma_per_km=6.0, dt=10.0),
    "Z4": dict(half=(1200, 1200), op="O2", sigma_per_km=6.0, dt=10.0),
}
# Cryo 4.0 A2 sheet tasks (docs/cryo4/BENCHMARK_PLAN.md section 14.2)
for _y in ("Y1", "Y2", "Y3", "Y4"):
    SCEN[_y] = dict(half=(900, 900), op="O2", sigma_per_km=6.0, dt=10.0)
SCEN["Y5"] = dict(half=(1100, 800), op="O2", sigma_per_km=6.0, dt=10.0)
# Lie splitting order: "source_first" (production) or "transport_first" (H3.1 diagnosis D4)
LIE_ORDER = "source_first"
# H3 calibration family K (section 11.4): seed-only, half window by resolution
K_AMPS = (0, 100, 250, 500, 1000, 2000, 3500)
for _a in K_AMPS:
    for _kind in ("mass", "ridge"):
        SCEN[f"K-{_kind}-{_a}"] = dict(half=None, op="O2", sigma_per_km=6.0, dt=10.0)


def _sig(v):
    return 1.0 / (1.0 + np.exp(-v))


def _w1_bed(g):
    ridge = np.exp(-(g.y**2) / (2 * 60e3**2) - g.x**2 / (2 * 250e3**2))
    ridge = 3200.0 * ridge * (0.75 + 0.25 * np.cos(2 * np.pi * g.x / 300e3))
    return ridge + smooth_field(g, 50e3, 300.0, 21)


def _w_case(case, g, res_km):
    """Bed and balance of the H3 tasks W1-W6 and of the calibration family K (section 11)."""
    r = np.hypot(g.x, g.y)
    if case in ("W1", "W1o1", "W1s0"):
        return _w1_bed(g), 2300.0 + 1.5e-3 * r, 0.004, 1.0
    if case[0] == "Z":
        return _z_case(case, g, r)
    if case[0] == "Y":
        return _y_case(case, g, r)
    if case == "W6":
        return _w1_bed(g), 4500.0 + 1.5e-3 * r, 0.004, 1.0
    if case == "W2":
        return 300.0 + smooth_field(g, 150e3, 200.0, 22), 300.0 + 2.5e-3 * r, 0.002, 0.4
    if case == "W2b":  # W2 with the ELA 200 m lower: W2 has no accumulation at bed (log 023)
        return 300.0 + smooth_field(g, 150e3, 200.0, 22), 100.0 + 2.5e-3 * r, 0.002, 0.4
    if case == "W3":
        rw = np.hypot(g.x + 450e3, g.y)
        bed = 1300.0 * _sig(-(rw - 350e3) / 40e3)
        bed = bed + 3000.0 * np.exp(-((g.x - 450e3) ** 2) / (2 * 50e3**2) - g.y**2 / (2 * 300e3**2))
        bed = bed + smooth_field(g, 100e3, 200.0, 23)
        ela = 1350.0 + 2e-3 * np.abs(g.y) + 4e-3 * np.maximum(np.abs(g.x) - 800e3, 0.0)
        return bed, ela, 0.003, 0.6
    if case == "W4":
        bed = 100.0 + 1900.0 * _sig(-(r - 250e3) / 15e3)
        win = _sig((r - 120e3) / 10e3) * _sig((420e3 - r) / 10e3)
        for th in np.deg2rad((0.0, 90.0, 180.0, 270.0)):
            along = np.cos(th) * g.x + np.sin(th) * g.y
            perp = -np.sin(th) * g.x + np.cos(th) * g.y
            bed = bed - 1200.0 * np.exp(-(perp**2) / (2 * 20e3**2)) * win * (along > 0)
        return bed, 1700.0 + 3e-3 * np.maximum(r - 200e3, 0.0), 0.003, 0.6
    if case == "W5":
        bed = np.zeros(g.geom.n)
        for cx in (-150e3, 150e3):
            bed += 2800.0 * np.exp(-((g.x - cx) ** 2 + g.y**2) / (2 * 55e3**2))
        bed += 1100.0 * np.exp(-(g.y**2) / (2 * 45e3**2)) * _sig((150e3 - np.abs(g.x)) / 15e3)
        return bed, 1800.0 + 2e-3 * r, 0.004, 1.0
    # calibration family K-<mass|ridge>-<a>
    _k, kind, a = case.split("-")
    a = float(a)
    fine = res_km <= 10.0
    sig = 15e3 if fine else 250e3
    gam = 0.02 if fine else 0.002
    beta, bmax = (0.005, 1.0) if fine else (0.002, 0.5)
    if kind == "mass":
        shape = np.exp(-(r**2) / (2 * sig**2))
    else:
        shape = np.exp(-(g.y**2) / (2 * (sig / 3) ** 2) - g.x**2 / (2 * (2 * sig) ** 2))
    bed = 500.0 + a * shape + smooth_field(g, sig / 2, 0.05 * a + 50.0, 31)
    return bed, 400.0 + 0.6 * a + gam * r, beta, bmax


def _y_case(case, g, r):
    """A2 sheet tasks Y1-Y5 (section 14.2), fixed before any run of the candidate D."""
    if case == "Y1":
        return 300.0 + smooth_field(g, 150e3, 150.0, 51), 6e-3 * r, 0.002, 0.4
    if case == "Y2":
        rng = 1500.0 * np.exp(-(g.x**2) / (2 * 60e3**2) - g.y**2 / (2 * 400e3**2))
        return 300.0 + rng + smooth_field(g, 150e3, 150.0, 52), 200.0 + 6e-3 * r, 0.002, 0.4
    if case == "Y3":
        r1, r2 = np.hypot(g.x + 300e3, g.y), np.hypot(g.x - 300e3, g.y)
        return 300.0 + smooth_field(g, 150e3, 150.0, 53), 6e-3 * np.minimum(r1, r2), 0.002, 0.4
    if case == "Y4":
        bed = 400.0 + 1800.0 * _sig((r - 350e3) / 30e3) * _sig((450e3 - r) / 30e3)
        for th in np.deg2rad((0.0, 120.0, 240.0)):
            along = np.cos(th) * g.x + np.sin(th) * g.y
            perp = -np.sin(th) * g.x + np.cos(th) * g.y
            bed = bed - 1200.0 * np.exp(-(perp**2) / (2 * 30e3**2)) * _sig((r - 300e3) / 20e3) * (
                along > 0
            )
        return bed, 300.0 + 5e-3 * r, 0.002, 0.4
    # Y5: elongated asymmetric sheet
    bed = 200.0 + smooth_field(g, 200e3, 500.0, 55)
    bed = bed + 800.0 * np.exp(-((g.x - 200e3) ** 2) / (2 * 250e3**2) - g.y**2 / (2 * 150e3**2))
    return bed, 100.0 + 6e-3 * np.hypot(g.x / 1.8, g.y), 0.002, 0.4


def _z_case(case, g, r):
    """H3.1 independent tasks Z1-Z4 (section 12.3), fixed before any GC tuning."""
    if case == "Z1":  # branching range: main ridge along x and a branch at 40 degrees
        bed = 3000.0 * np.exp(-(g.y**2) / (2 * 70e3**2) - g.x**2 / (2 * 350e3**2))
        th = np.deg2rad(40.0)
        along = np.cos(th) * g.x + np.sin(th) * g.y
        perp = -np.sin(th) * g.x + np.cos(th) * g.y
        bed = np.maximum(
            bed, 3000.0 * np.exp(-(perp**2) / (2 * 60e3**2) - along**2 / (2 * 250e3**2))
        )
        bed = bed + smooth_field(g, 80e3, 250.0, 41)
        return bed, 2300.0 + 1.5e-3 * r, 0.004, 1.0
    if case == "Z2":  # plateau with three outlet valleys
        bed = 2200.0 * _sig(-(r - 300e3) / 30e3)
        win = _sig((r - 200e3) / 20e3)
        for th in np.deg2rad((30.0, 150.0, 270.0)):
            along = np.cos(th) * g.x + np.sin(th) * g.y
            perp = -np.sin(th) * g.x + np.cos(th) * g.y
            bed = bed - 900.0 * np.exp(-(perp**2) / (2 * 25e3**2)) * win * (along > 0)
        return bed, 2000.0 + 2e-3 * np.maximum(r - 250e3, 0.0), 0.003, 0.6
    if case == "Z3":  # dry high range
        bed = 3000.0 * np.exp(-(g.y**2) / (2 * 80e3**2) - g.x**2 / (2 * 400e3**2))
        return bed + smooth_field(g, 60e3, 200.0, 43), 2400.0 + 1e-3 * r, 0.002, 0.25
    # Z4: broad asymmetric massif, centre shifted 150 km in x
    bed = 3500.0 * np.exp(-((g.x - 150e3) ** 2) / (2 * 300e3**2) - g.y**2 / (2 * 150e3**2))
    return bed + smooth_field(g, 120e3, 300.0, 44), 2600.0 + 1e-3 * r, 0.003, 0.8


def build(case, res_km):
    sc = SCEN[case]
    if sc["half"] is None:  # calibration family K: window by resolution
        hx = hy = 64 if res_km <= 10.0 else 1000
    else:
        hx, hy = sc["half"]
    if case == "V06":
        g = window(hx, 4 * res_km, res_km)  # a strip of ~8 rows
    else:
        g = window(hx, hy, res_km)
    r = np.hypot(g.x, g.y)
    bed = np.zeros(g.geom.n)
    bal = None  # elevation-dependent balance b(s)
    fixed = None  # balance as a function of position only
    if case == "V01":
        fixed = np.full(g.geom.n, -1.0)
    elif case == "V02b":
        fixed = np.full(g.geom.n, 0.3)
    elif case == "V04":
        fixed = np.where(r < 40e3, 0.3, -20.0)
    elif case == "V09":
        fixed = eismint_mm_b(r)
    elif case == "V06":
        bed = np.where(np.abs(g.x) < 7e3, 500.0, 0.0)
        xa, xm = np.abs(g.x), 20e3
        fixed = (
            N_GLEN
            * 2.0
            / xm ** (2 * N_GLEN - 1)
            * xa ** (N_GLEN - 1)
            * np.abs(xm - xa) ** (N_GLEN - 1)
            * (xm - 2 * xa)
        )
    elif case in ("V05", "V05o1", "S-cplx", "S-abl"):
        bed = bed_massif(g)
        if case == "S-cplx":
            bed = bed + smooth_field(g, 6e3, 300.0, 3)
        bal = smb_elev(0.015 if case == "S-abl" else 0.005, 1600.0)
    elif case == "S-inc":
        bed = 1500.0 - 0.01 * g.x
        bal = smb_elev(0.005, 1000.0)
    elif case == "S-val":
        bed = bed_massif(g) - 500.0 * np.exp(-(g.y**2) / (2 * 3e3**2)) * (g.x > 0)
        bal = smb_elev(0.005, 1600.0)
    elif case == "S-small":
        bed = 2700.0 * np.exp(-(r**2) / (2 * 4e3**2))
        bal = smb_elev(0.005, 2300.0)
    elif case == "S-dry":
        bed = np.full(g.geom.n, 1000.0)
        fixed = np.full(g.geom.n, -0.01)
    elif case == "S-ridge":
        bed = 2400.0 * np.exp(-(g.x**2) / (2 * 25e3**2) - g.y**2 / (2 * 8e3**2))
        bal = smb_elev(0.006, 1500.0)
    elif case == "S-plat":
        bed = np.where(r < 18e3, 2000.0, np.maximum(2000.0 - 0.12 * (r - 18e3), 0.0))
        bal = smb_elev(0.004, 1700.0)
    elif case == "S-twin":
        bed = 2600.0 * np.exp(-((g.x + 18e3) ** 2 + g.y**2) / (2 * 10e3**2))
        bed = bed + 1900.0 * np.exp(-((g.x - 18e3) ** 2 + (g.y - 5e3) ** 2) / (2 * 9e3**2))
        bed = bed + smooth_field(g, 6e3, 200.0, 11)
        bal = smb_elev(0.005, 1650.0)
    elif case == "S-world":
        bed = 2200.0 * np.exp(-(r**2) / (2 * 280e3**2)) + smooth_field(g, 150e3, 300.0, 5)
        bal = smb_elev(0.002, 1200.0, bmax=0.5)
    elif case[0] in "WKZY" and case in SCEN:
        bed, ela, beta, bmax = _w_case(case, g, res_km)
        bal = (lambda e, bt, bm: lambda s: np.minimum(bt * (s - e), bm))(ela, beta, bmax)
    elif case == "S-multi":
        bed = np.zeros(g.geom.n)
        for cx, cy in ((-40e3, -20e3), (0.0, 25e3), (40e3, -20e3)):
            bed += 2000.0 * np.exp(-((g.x - cx) ** 2 + (g.y - cy) ** 2) / (2 * 8e3**2))
        bal = smb_elev(0.005, 1500.0)
    op = sc["op"]
    n = g.geom.n
    if op == "O1":
        one = np.ones(n)

        def f_of(h):
            return one

        def zb_of(h):
            return bed

        if fixed is not None:

            def source_of(h):
                return fixed

        else:

            def source_of(h):
                return bal(bed + np.maximum(h, 0.0))

    else:  # O2: body fraction and bed under the body of the production kernel (sigma 0)
        from hexworld.cryo import model as M

        frc = M.Forcing(
            t_m=np.full((12, n), -10.0),
            p_m=np.zeros((12, n)),
            sub_m=np.zeros((12, n)),
            lat_deg=np.full(n, 60.0),
            sigma_m=np.full(n, float(sc.get("sigma", sc.get("sigma_per_km", 0.0) * res_km))),
            z_m=bed.astype(float),
            land=np.ones(n, bool),
            ocean=np.zeros(n, bool),
            lake=np.zeros(n, bool),
            water_surface_m=np.zeros(n),
        )
        cr = M.Cryosphere(g.geom, frc, M.CryoParams(flow=True))

        def f_of(h):
            return cr.body_fraction(h)

        def zb_of(h):
            return cr.bed_under_body(h)

        def source_of(h):
            h = np.maximum(h, 0.0)
            f = cr.body_fraction(h)
            zb = cr.bed_under_body(h)
            s = zb + np.where(f > 0, h / np.maximum(f, 1e-12), 0.0)
            b = bal(s) if bal is not None else fixed
            return np.where(b > 0, b, f * b)

    prob = ST.Problem(g.geom, f_of, zb_of, source_of, d0=sc.get("d0", 3.0e5))
    # the balance on a fully ice-covered surface ``s`` (m ice/yr), for the Cryo 4.0 seeds
    if fixed is not None:
        prob.balance_at = lambda s, _b=fixed: np.asarray(_b, float).copy()
    else:
        prob.balance_at = bal
    return g, bed, prob


def reference(case, g):
    """Exact thickness at the cell centres (None without an exact solution)."""
    r = np.hypot(g.x, g.y)
    if case == "V04":
        return vialov(r)
    if case == "V09":
        rr, H, _R = radial_steady(eismint_mm_b)
        return np.interp(r, rr, H, right=0.0)
    if case == "V06":
        return jarosch_1d(g.x)[0]
    if case in ("V01",):
        return np.zeros(g.geom.n)
    return None


def start_state(kind, g, prob, bed):
    n = g.geom.n
    src0 = np.asarray(prob.source_of(np.zeros(n)))
    if kind == "zero":
        return np.zeros(n)
    if kind == "thin":
        return np.where(src0 > 0, 10.0, 0.0)
    if kind in ("d0", "d0x2"):
        from hexworld.earth.icesheet import seed

        h = seed(
            "analytic_steady_seed", src0, np.zeros(n), np.ones(n, bool), g.nbr, g.geom.spacing_m
        )
        return h * (2.0 if kind == "d0x2" else 1.0)
    if kind == "s2":
        return np.maximum(0.0, 1000.0 * src0)
    raise ValueError(kind)


# -- metrics -------------------------------------------------------------------------------
def compare(g, h, href, thin_m=1.0):
    A = g.geom.area_m2
    vol = float((A * h).sum())
    vref = float((A * href).sum())
    a = h > thin_m
    b = href > thin_m
    inter = float(A[a & b].sum())
    union = float(A[a | b].sum()) or 1.0
    r = np.hypot(g.x, g.y)
    sp = g.geom.spacing_m
    out = dict(
        volume_m3=vol,
        volume_ref_m3=vref,
        volume_rel=(vol - vref) / vref if vref else float("nan"),
        area_m2=float(A[a].sum()),
        area_rel=(float(A[a].sum()) - float(A[b].sum())) / max(float(A[b].sum()), 1.0),
        iou=inter / union,
        h_max=float(h.max()),
        h_max_ref=float(href.max()),
        h_center_rel=(float(h[np.argmin(r)]) - float(href[np.argmin(r)]))
        / max(float(href[np.argmin(r)]), 1e-9),
    )
    # margin position: outermost ice radius per 6 sectors, in cells
    if a.any() and b.any():
        ang = np.floor((np.arctan2(g.y, g.x) + np.pi) / (np.pi / 3)).astype(int) % 6
        d = []
        for k in range(6):
            ma, mb = a & (ang == k), b & (ang == k)
            if ma.any() and mb.any():
                d.append(abs(r[ma].max() - r[mb].max()) / sp)
        out["margin_cells_max"] = float(max(d)) if d else float("nan")
        out["margin_cells_p95"] = float(np.percentile(d, 95)) if d else float("nan")
    return out


def peak_rss_mb():
    try:
        import resource  # not on Windows
    except ImportError:
        return float("nan")
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# -- transient (Lie: source, then the production implicit transport) -----------------------
def lie_step(prob, g, h, dt, land, no, ws, depth=0):
    if LIE_ORDER == "transport_first":  # H3.1 diagnosis D4 only
        tr, info = T.step(g.geom, h, prob.f_of, prob.zb_of, land, no, no, ws, dt)
        out = np.maximum(tr + dt * np.asarray(prob.source_of(tr)), 0.0)
    else:
        src = np.asarray(prob.source_of(h))
        hs = np.maximum(h + dt * src, 0.0)
        out, info = T.step(g.geom, hs, prob.f_of, prob.zb_of, land, no, no, ws, dt)
    if info["converged"] or depth >= 4:
        return out, 1, (0 if info["converged"] else 1)
    h1, a1, u1 = lie_step(prob, g, h, dt / 2, land, no, ws, depth + 1)
    h2, a2, u2 = lie_step(prob, g, h1, dt / 2, land, no, ws, depth + 1)
    return h2, a1 + a2, u1 + u2


def transient(case, res, dt, years, h0=None, snap_every=10.0, check=None):
    g, bed, prob = build(case, res)
    n = g.geom.n
    land = np.ones(n, bool)
    no = np.zeros(n, bool)
    ws = np.zeros(n)
    h = np.zeros(n) if h0 is None else np.asarray(h0, float).copy()
    t = 0.0
    tic = time.perf_counter()
    snaps, times, mass, area = [h.copy()], [0.0], [], []
    steps = unconv = 0
    nsnap = max(1, int(round(snap_every / dt)))
    k = 0
    A = g.geom.area_m2
    while t < years - 1e-9:
        h, s_, u_ = lie_step(prob, g, h, dt, land, no, ws)
        steps += s_
        unconv += u_
        t += dt
        k += 1
        if k % nsnap == 0:
            snaps.append(h.copy())
            times.append(t)
            mass.append(float((A * h).sum()))
            area.append(float(A[h > 1.0].sum()))
    wall = time.perf_counter() - tic
    return dict(
        g=g,
        h=h,
        snaps=np.array(snaps),
        times=np.array(times),
        mass=np.array(mass),
        area=np.array(area),
        wall_s=wall,
        steps=steps,
        unconverged=unconv,
    )


# -- CLI -----------------------------------------------------------------------------------
def cmd_run(a):
    g, bed, prob = build(a.case, a.res)
    h0 = start_state(a.start, g, prob, bed)
    opt = ST.Options()
    if a.case == "V09":
        opt.dtau0 = 100.0
    if a.h0:
        h0 = np.load(a.h0)["h"]
    solver = {"d1": ST.solve_d1, "d3": ST.solve_d3, "d13": ST.solve_d1_d3}[a.solver]
    tic = time.perf_counter()
    res = solver(prob, h0, opt)
    wall = time.perf_counter() - tic
    h = res.h
    r, _q, _s = ST.residual(prob, h)
    vmax, vi, vf = ST.comp_norm(prob, h, r)
    out = dict(
        case=a.case,
        res_km=a.res,
        solver=a.solver,
        start=a.start,
        cells=g.geom.n,
        status=res.status,
        wall_s=wall,
        counters=res.counters.as_dict(),
        steady_max=vmax,
        steady_ice=vi,
        steady_free=vf,
        min_h=float(h.min()),
        balance=ST.balance(prob, h),
        info={k: v for k, v in res.info.items() if k not in ("last_ok",)},
        history=res.history[-60:],
        peak_rss_mb=peak_rss_mb(),
    )
    href = reference(a.case, g)
    if href is not None:
        out["vs_exact"] = compare(g, h, href)
    np.savez_compressed(a.out.replace(".json", ".npz"), h=h)
    json.dump(out, open(a.out, "w"), indent=1, default=float)
    print(
        a.case,
        a.res,
        a.solver,
        a.start,
        res.status,
        f"{wall:.2f}s",
        "steady",
        f"{vmax:.2e}",
        "it",
        res.counters.iterations,
        "vol",
        out.get("vs_exact", {}).get("volume_rel"),
    )


def cmd_transient(a):
    h0 = np.load(a.h0)["h"] if a.h0 else None
    tr = transient(a.case, a.res, a.dt, a.years, h0=h0, snap_every=a.snap)
    out = dict(
        case=a.case,
        res_km=a.res,
        dt=a.dt,
        years=a.years,
        wall_s=tr["wall_s"],
        steps=tr["steps"],
        unconverged=tr["unconverged"],
        peak_rss_mb=peak_rss_mb(),
    )
    np.savez_compressed(
        a.out,
        h=tr["h"],
        snaps=tr["snaps"],
        times=tr["times"],
        mass=tr["mass"],
        area=tr["area"],
        meta=json.dumps(out),
    )
    m = tr["mass"]
    tail = m[int(0.9 * m.size) :] if m.size else m
    drift = float((tail.max() - tail.min()) / max(tail.mean(), 1e-30)) if tail.size else 0.0
    print(
        a.case,
        a.res,
        "dt",
        a.dt,
        f"{tr['wall_s']:.1f}s",
        "steps",
        tr["steps"],
        "unconv",
        tr["unconverged"],
        "mass",
        m[-1] if m.size else 0,
        "tail drift",
        drift,
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("case")
    r.add_argument("--res", type=float, default=4.0)
    r.add_argument("--solver", default="d1")
    r.add_argument("--start", default="zero")
    r.add_argument("--h0", default="")
    r.add_argument("out")
    t = sub.add_parser("transient")
    t.add_argument("case")
    t.add_argument("--res", type=float, default=4.0)
    t.add_argument("--dt", type=float, default=1.0)
    t.add_argument("--years", type=float, default=3000.0)
    t.add_argument("--snap", type=float, default=10.0)
    t.add_argument("--h0", default="")
    t.add_argument("out")
    a = p.parse_args(argv)
    {"run": cmd_run, "transient": cmd_transient}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
