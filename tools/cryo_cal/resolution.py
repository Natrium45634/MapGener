"""CRYO-CAL-02 CAL19: resolution study of the production kernel on an analytic domain.

A closed square window (1600 x 1600 km) with a Gaussian massif (bed 3000 m at the centre,
e-folding radius 400 km), a lapse-rate climate (annual mean -2 degC at sea level, +-12 K
seasonal cycle, 60 mm/month) and the production parameters (balanced step 250 yr), spun up to
equilibrium (capped at 20 000 yr) at 80 / 40 / 20 km. Two sub-grid variants: sigma = 0 (the
pure resolution effect) and a scale-aware sigma (the relief inside the cell grows with the
cell size, sigma = |grad z| * spacing / 3.29, like the production local relief).

Usage: python tools/cryo_cal/resolution.py OUT_DIR  ->  OUT_DIR/resolution_study.csv
"""

from __future__ import annotations

import csv
import math
import sys
import time
from pathlib import Path

import numpy as np

from hexworld.cryo import geometry as G
from hexworld.cryo import model as M
from hexworld.cryo.smb import RHO_ICE
from hexworld.geometry import HexLayout

HALF = 800.0  # km
Z0, R_M = 3000.0, 400e3


def domain(spacing_km):
    w = int(round(2 * HALF / (1.5 * spacing_km / math.sqrt(3)))) + 1
    h = int(round(2 * HALF / spacing_km)) + 1
    lay = HexLayout(w, h, spacing_km, 0.0, 0.0)
    g = G.build(lay)
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    x, y = lay.center(cols, rows)
    x = np.asarray(x) * 1e3
    y = np.asarray(y) * 1e3
    r = np.hypot(x - x.mean(), y - y.mean())
    z = Z0 * np.exp(-((r / R_M) ** 2))
    dzdr = np.abs(-2 * r / R_M**2 * z)
    return g, z, r, dzdr


def forcing(z, sigma):
    n = z.size
    month = np.arange(12)
    seas = -12.0 * np.cos(2 * np.pi * (month - 0.5) / 12.0)  # Jan coldest
    t_m = (-2.0 - 0.0065 * z)[None, :] + seas[:, None]
    return M.Forcing(
        t_m=t_m,
        p_m=np.full((12, n), 60.0),
        sub_m=np.full((12, n), 2.0),
        lat_deg=np.full(n, 65.0),
        sigma_m=sigma,
        z_m=z,
        land=np.ones(n, bool),
        ocean=np.zeros(n, bool),
        lake=np.zeros(n, bool),
        water_surface_m=np.zeros(n),
    )


def run(spacing, variant):
    g, z, r, dzdr = domain(spacing)
    sigma = np.zeros(z.size) if variant == "sigma0" else dzdr * spacing * 1e3 / 3.29
    cr = M.Cryosphere(
        g,
        forcing(z, sigma),
        M.CryoParams(step_years=250.0, max_years=20000.0, init_mode="cold_start"),
    )
    t = time.perf_counter()
    res = cr.spinup(cr.initial_state("cold_start"))
    rt = time.perf_counter() - t
    st = res.state
    h = st.ice_kg / (RHO_ICE * cr.A)
    f = cr.body_fraction(h)
    Ab = f * cr.A
    Hb = np.where(Ab > 0, st.ice_kg / RHO_ICE / np.maximum(Ab, 1e-30), 0.0)
    iced = f > 0
    # ELA proxy: lowest bed of the cells whose bare balance is positive
    bal = cr.hex_bare_balance_mm()
    return dict(
        spacing_km=spacing,
        subgrid=variant,
        cells=int(z.size),
        status=res.status,
        years=st.time_yr,
        runtime_s=round(rt, 1),
        volume_km3=float(st.ice_kg.sum() / RHO_ICE / 1e9),
        body_area_km2=float(Ab.sum() / 1e6),
        H_max_m=float(Hb.max()),
        H_mean_body_m=float((Ab * Hb).sum() / max(Ab.sum(), 1e-30)),
        margin_radius_km=float(r[iced].max() / 1e3) if iced.any() else 0.0,
        bare_balance_zero_radius_km=float(r[bal > 0].max() / 1e3) if (bal > 0).any() else 0.0,
        firn_kg=float(st.firn_kg.sum()),
        relative_residual=res.ledger["relative_residual"],
        flow_substeps=res.ledger.get("flow_substeps"),
    )


def main(out):
    rows = []
    for variant in ("sigma0", "scale_aware_sigma"):
        for sp in (80.0, 40.0, 20.0):
            r = run(sp, variant)
            rows.append(r)
            print(r, flush=True)
    for variant in ("sigma0", "scale_aware_sigma"):
        ref = next(x for x in rows if x["subgrid"] == variant and x["spacing_km"] == 20.0)
        for x in rows:
            if x["subgrid"] == variant:
                for k in ("volume_km3", "body_area_km2", "H_max_m", "margin_radius_km"):
                    x[f"{k}_rel_to_20km"] = x[k] / ref[k] - 1.0 if ref[k] else None
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / "resolution_study.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
