"""CLIM-01..03: seasonal passport of a hex, tropical cyclones, strong convection, other
climate hazards - read from the climate normals (4.5 months, atmosphere 5.4).

* Wet months need *both* a seasonal peak and enough water: a month is wet when it has a
  water surplus (``P >= PET`` and ``P >= 30 mm``) or when its daily rain is at least 1.5
  times the year's mean daily rain *and* at least 60 mm per 30 days. Dry months have
  ``P < PET / 2`` and are not wet. Intervals are cyclic over December-January; an
  equatorial profile keeps its two wet seasons; a hyper-arid hex gets no rainy season
  from a 1-mm peak, an ever-wet one no dry season.
* ``D_m = P_m - PET_m`` (mm/month, potential ET), ``AI = P_ann / PET_ann`` where PET > 0.
* Twelve climatological months give no drought probability: no SPI / SPEI is produced
  (``drought_index_available = False``); the dry-season deficit is a susceptibility.
* Tropical cyclones: synthetic tracks of atmosphere 5.4 (genesis-weighted starts, steering,
  beta drift, intensity from SST / shear / land) with a Rankine-like wind field
  ``V = Vmax r/Rm`` inside ``Rm`` and ``Vmax (Rm/r)^0.5`` outside, plus half the forward
  speed on the right of the motion (left in the south). Winds are 1-minute sustained;
  thresholds 17.5 / 25 / 32.9 / 50 m/s (tropical storm, -, hurricane, major). Each track
  counts once per hex (its maximum along the whole track), so ten steps over the same hex
  are one hit (C10). Exceedance rates fall with the threshold by construction.
* Storm-surge is an index of exposure (onshore wind rate, shallow wide shelf, low coast);
  never a height in metres.
* Convection: ``instability x moisture x lift`` from monthly fields; severe needs shear. No
  CAPE, no tornado or hail frequency is made up: those layers are ``missing_input``.
"""

from __future__ import annotations

import math

import numpy as np

from . import core

TC_THRESHOLDS_MS = (17.5, 25.0, 32.9, 50.0)
TC_WIND_AVERAGING = "1-min sustained, 10 m"
TC_ALPHA = 0.5
REACH_KM = 2500.0
DAYS_DEFAULT = (31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


def month_days(project) -> np.ndarray:
    atm = getattr(project, "atmosphere", None)
    if atm is not None and getattr(atm, "grid", None) and atm.grid.get("month_days"):
        return np.asarray(atm.grid["month_days"], dtype=np.float64)
    return np.asarray(DAYS_DEFAULT, dtype=np.float64)


# -- CLIM-01 passport --------------------------------------------------------------------------
def wet_dry_months(p12, pet12, days):
    """Boolean (12, ...) wet and dry month masks (see the module notes)."""
    p = np.asarray(p12, dtype=np.float64)
    pet = np.asarray(pet12, dtype=np.float64)
    d = np.asarray(days, dtype=np.float64).reshape((12,) + (1,) * (p.ndim - 1))
    p30 = p / d * 30.0
    mean_daily = p.sum(axis=0) / d.sum()
    surplus = (p >= pet) & (p30 >= 30.0)
    peak = (p / d >= 1.5 * mean_daily) & (p30 >= 60.0)
    wet = surplus | peak
    dry = (p < 0.5 * pet) & ~wet
    return wet, dry


def cyclic_intervals(mask12) -> list[tuple[int, int]]:
    """Runs of True in a 12-month cycle as (first, last) months 0..11 (may wrap)."""
    m = [bool(x) for x in mask12]
    if all(m):
        return [(0, 11)]
    if not any(m):
        return []
    start = next(i for i in range(12) if not m[i])  # begin after a False month
    out = []
    run = None
    for k in range(1, 13):
        i = (start + k) % 12
        if m[i] and run is None:
            run = i
        if not m[i] and run is not None:
            out.append((run, (i - 1) % 12))
            run = None
    if run is not None:
        out.append((run, (start + 12) % 12))
    return out


def count_intervals(mask):
    """Number of cyclic runs of True along axis 0 of a (12, ...) mask (vectorised)."""
    m = np.asarray(mask, dtype=bool)
    starts = m & ~np.roll(m, 1, axis=0)
    n = starts.sum(axis=0)
    return np.where(m.all(axis=0), 1, n).astype(np.uint8)


def passport(project) -> dict:
    env = project.env
    M = env.monthly
    days = month_days(project)
    p = np.nan_to_num(M["precip_monthly_mm"].astype(np.float64))
    pet = np.nan_to_num(M["pet_monthly_mm"].astype(np.float64))
    t = M["temperature_monthly_c"].astype(np.float64)
    land = project.hydro.layers["land_mask"].astype(bool)
    wet, dry = wet_dry_months(p, pet, days)
    bits = (1 << np.arange(12)).reshape(12, 1, 1)
    wet_bits = (wet * bits).sum(axis=0).astype(np.uint16)
    dry_bits = (dry * bits).sum(axis=0).astype(np.uint16)
    p_ann = p.sum(axis=0)
    pet_ann = pet.sum(axis=0)
    ai = np.where(pet_ann > 1.0, p_ann / np.maximum(pet_ann, 1.0), np.nan)
    D = p - pet
    dvec = days.reshape(12, 1, 1)
    dry_len = (dry * dvec).sum(axis=0)
    deficit = np.where(dry, np.maximum(-D, 0.0), 0.0).sum(axis=0)
    wet_frac = np.where(p_ann > 0, (p * wet).sum(axis=0) / np.maximum(p_ann, 1e-9), 0.0)
    amp = np.where(p_ann > 0, (p.max(axis=0) - p.min(axis=0)) / np.maximum(p_ann / 12, 1e-9), 0)
    drought = np.clip(deficit / 600.0, 0.0, 1.0)  # dry-season water deficit, susceptibility
    # heat / cold: days beyond a threshold with a normal day-to-day spread around the
    # monthly mean of daily maxima (minima); the spread is an assumption [A], not data
    dtr = np.clip(8.0 + 6.0 * (1.0 - np.clip(ai, 0, 1.5) / 1.5), 6.0, 16.0)
    dtr = np.where(np.isfinite(dtr), dtr, 12.0)
    sd = 3.5
    from scipy.special import ndtr

    tmax = t + 0.5 * dtr[None]
    tmin = t - 0.5 * dtr[None]
    heat_days = (dvec * ndtr((tmax - 35.0) / sd)).astype(np.float32)
    cold_days = (dvec * ndtr((-25.0 - tmin) / sd)).astype(np.float32)
    snow = M.get("snowpack_monthly_swe_mm")
    ws = surface_wind_monthly(project)
    snowy = (t < -1.0) & (p / dvec * 30.0 >= 15.0)
    if snow is not None:
        snowy |= np.nan_to_num(snow.astype(np.float64)) > 20.0
    blizzard = np.where(snowy, np.clip((ws - 4.0) / 6.0, 0.0, 1.0), 0.0) * np.clip(
        -t / 15.0, 0.3, 1.0
    )
    atm = getattr(project, "atmosphere", None)
    L = atm.layers if atm is not None else {}
    nan = np.full(land.shape, np.nan, dtype=np.float32)
    return {
        "wet_season_month_mask": np.where(land, wet_bits, 0).astype(np.uint16),
        "dry_season_month_mask": np.where(land, dry_bits, 0).astype(np.uint16),
        "wet_season_count": np.where(land, count_intervals(wet), 0).astype(np.uint8),
        "wettest_month": (np.argmax(p, axis=0) + 1).astype(np.uint8),
        "dry_length_days": np.where(land, dry_len, 0).astype(np.float32),
        "wet_rain_fraction": wet_frac.astype(np.float32),
        "seasonality_amplitude": amp.astype(np.float32),
        "water_balance_monthly_mm": D.astype(np.float32),
        "aridity_index": ai.astype(np.float32),
        "dry_season_deficit_mm": np.where(land, deficit, 0).astype(np.float32),
        "drought_susceptibility": np.where(land, drought, np.nan).astype(np.float32),
        "monsoon_strength_index": np.asarray(L.get("monsoon_suitability", nan), np.float32),
        "monsoon_onset_month": np.asarray(L.get("monsoon_onset_month", nan)),
        "monsoon_withdrawal_month": np.asarray(L.get("monsoon_withdrawal_month", nan)),
        "heat_days_monthly": np.where(land[None], heat_days, 0).astype(np.float32),
        "cold_days_monthly": np.where(land[None], cold_days, 0).astype(np.float32),
        "blizzard_susceptibility_monthly": np.where(land[None], blizzard, 0).astype(np.float32),
        "drought_index_available": False,
        "monsoon_source": "atmosphere_5_4" if "monsoon_suitability" in L else "missing",
    }


def surface_wind_monthly(project) -> np.ndarray:
    """|wind| near the surface per month (12, H, W), m/s, from the best available field."""
    lay = project.layout
    shape = (lay.height, lay.width)
    atm = getattr(project, "atmosphere", None)
    if atm is not None and getattr(atm, "grid_fields", None):
        from ..pipeline_v54 import sample

        G = atm.grid_fields
        hx, hy = lay.centers()
        u = G["wind_u_ms"][:, 0]
        v = G["wind_v_ms"][:, 0]
        sp = np.hypot(u, v)
        return np.stack([sample(atm.grid, sp[m], hx, hy) for m in range(12)]).reshape((12,) + shape)
    earth = getattr(project, "earth", None)
    if earth is not None and "wind_surface_u_seasonal_ms" in earth.layers:
        u = earth.layers["wind_surface_u_seasonal_ms"].astype(np.float64)
        v = earth.layers["wind_surface_v_seasonal_ms"].astype(np.float64)
        s4 = np.hypot(u, v)
        season = (0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0)
        return np.stack([s4[season[m]] for m in range(12)])
    w = np.hypot(project.hydro.layers["wind_u_ms"], project.hydro.layers["wind_v_ms"])
    return np.broadcast_to(w, (12,) + shape).astype(np.float64)


# -- CLIM-02 tropical cyclones -----------------------------------------------------------------
def rankine_wind(r_km, vmax, rm_km, alpha=TC_ALPHA):
    """Symmetric wind speed at distance ``r_km`` from the centre, m/s."""
    r = np.asarray(r_km, dtype=np.float64)
    inner = vmax * r / rm_km
    outer = vmax * (rm_km / np.maximum(r, 1e-9)) ** alpha
    return np.where(r < rm_km, inner, outer)


def radius_of_max_wind_km(vmax):
    """Rm shrinks as the storm deepens: about 60 km at 20 m/s, 25 km at 60 m/s [A]."""
    return float(np.clip(70.0 - 0.75 * vmax, 20.0, 60.0))


def track_footprint(layout, track, land_flat, wrap=False):
    """Maximum 1-min wind (m/s) on each hex from one track: one value per hex per event."""
    n = layout.width * layout.height
    best = np.zeros(n, dtype=np.float64)
    pts = [p for p in track["points"] if p.get("status") != "left_domain"]
    if len(pts) < 2:
        return best
    step = max(5.0, 0.5 * min(layout.spacing_km, 30.0))
    r_hex = layout.radius
    for a, b in zip(pts[:-1], pts[1:], strict=True):
        vmax = 0.5 * (a["v_ms"] + b["v_ms"])
        if vmax < TC_THRESHOLDS_MS[0]:
            continue
        dx = b["x_km"] - a["x_km"]
        dy = b["y_km"] - a["y_km"]
        dist = math.hypot(dx, dy)
        vt = dist * 1000.0 / (6 * 3600.0)  # forward speed, m/s
        rm = radius_of_max_wind_km(vmax)
        r_out = rm * ((vmax + 0.5 * vt) / TC_THRESHOLDS_MS[0]) ** (1.0 / TC_ALPHA)
        nsub = max(1, int(math.ceil(dist / step)))
        lat_sign = 1.0 if a.get("lat", 1.0) >= 0 else -1.0
        # unit vector to the right of the motion (map y grows south): NH right, SH left
        if dist > 0:
            ex, ny_ = dx / dist, -dy / dist  # east, north components of the motion
            rx, ry_n = ny_ * lat_sign, -ex * lat_sign  # rotate -90 deg (right) in NH
        else:
            rx = ry_n = 0.0
        for k in range(nsub + 1):
            f = k / nsub
            cx = a["x_km"] + f * dx
            cy = a["y_km"] + f * dy
            c_lo = int((cx - r_out - layout.x0) / (1.5 * r_hex)) - 1
            c_hi = int((cx + r_out - layout.x0) / (1.5 * r_hex)) + 2
            r_lo = int((cy - r_out - layout.y0) / layout.spacing_km) - 1
            r_hi = int((cy + r_out - layout.y0) / layout.spacing_km) + 2
            if not wrap:
                c_lo, c_hi = max(c_lo, 0), min(c_hi, layout.width)
            r_lo, r_hi = max(r_lo, 0), min(r_hi, layout.height)
            if c_lo >= c_hi or r_lo >= r_hi:
                continue
            cols = np.arange(c_lo, c_hi)[None, :]
            rows = np.arange(r_lo, r_hi)[:, None]
            x, y = layout.center(cols, rows)
            x = np.broadcast_to(x, (rows.size, cols.size))
            ddx = x - cx
            ddy = y - cy
            r = np.hypot(ddx, ddy)
            v = rankine_wind(r, vmax, rm)
            # translation asymmetry: + half the forward speed on the right-hand side
            cosang = np.where(r > 0, (ddx * rx + (-ddy) * ry_n) / np.maximum(r, 1e-9), 0.0)
            v = v + 0.5 * vt * cosang * np.clip(r / rm, 0.0, 1.0)
            cc = np.broadcast_to(cols, v.shape) % layout.width
            idx = (np.broadcast_to(rows, v.shape) * layout.width + cc).ravel()
            vv = v.ravel()
            vv = np.where(land_flat[idx], 0.8 * vv, vv)  # land roughness
            np.maximum.at(best, idx, vv)
    return best


def cyclones(project, n_tracks: int | None = None, report=None) -> dict:
    """Wind-exceedance rates of tropical cyclones per hex (once per event)."""
    rep = report or (lambda f: None)
    atm = getattr(project, "atmosphere", None)
    if atm is None or not getattr(atm, "grid_fields", None):
        return {"available": False, "reason": "atmosphere 5.4 not computed"}
    G = atm.grid_fields
    if "tc_genesis_index" not in G:
        return {"available": False, "reason": "storm climatology switched off in 5.4"}
    from ..atmosphere import storms
    from ..earth.planet import Planet
    from ..pipeline_v54 import sample

    lay = project.layout
    n = lay.width * lay.height
    shape = (lay.height, lay.width)
    grid = atm.grid
    days = month_days(project)
    planet = Planet.from_params(project.config.earth)
    cell = float(grid["cell_km"])
    lat = G["lat_deg"].astype(np.float64)
    area = np.full(lat.shape, (cell * 1000.0) ** 2)
    gen = G["tc_genesis_index"].astype(np.float64)
    lam_cell = np.stack([gen[m] * storms.LAMBDA0 * area * days[m] * 86400.0 for m in range(12)])
    # only storms born within reach of the map (2500 km) are drawn: the atmosphere domain
    # can be much larger than the map and far-away tracks would never touch a hex
    b = lay.bounds
    gx = grid["x0_km"] + np.arange(lat.shape[1]) * cell
    gy = grid["y0_km"] + np.arange(lat.shape[0]) * cell
    near = ((gy[:, None] > b.ymin - REACH_KM) & (gy[:, None] < b.ymax + REACH_KM)) & (
        (gx[None, :] > b.xmin - REACH_KM) & (gx[None, :] < b.xmax + REACH_KM)
    )
    if not core.wraps_east_west(project):
        lam_cell = lam_cell * near[None]
    total = float(lam_cell.sum())
    hx, hy = lay.centers()
    genesis = sample(grid, lam_cell.sum(axis=0) / (cell * cell) * 1e4, hx, hy).reshape(shape)
    K = len(TC_THRESHOLDS_MS)
    rate = np.zeros((K, n))
    monthly = np.zeros((12, n))
    passage = np.zeros(n)
    land = project.hydro.layers["land_mask"].astype(bool).ravel()
    tracks = []
    if total > 1e-6:
        if n_tracks is None:
            q = getattr(project.config.atmosphere, "quality", "balanced")
            n_tracks = {"fast": 120, "balanced": 240, "high": 600}.get(q, 240)
        rng = storms.EventRng(project.config.seed, "hazards/climate/tc")
        flat_w = (lam_cell).reshape(12, -1)
        p = flat_w.ravel() / flat_w.sum()
        picks = rng.choice(p, n_tracks)
        weight = total / n_tracks
        wrap = core.wraps_east_west(project)
        for k, pick in enumerate(picks):
            rep(k / n_tracks)
            m, ci = divmod(int(pick), lat.size)
            j, i = divmod(ci, lat.shape[1])
            x = grid["x0_km"] + (i + rng.uniform(-0.5, 0.5)) * cell
            y = grid["y0_km"] + (j + rng.uniform(-0.5, 0.5)) * cell
            tf = storms.TrackField(grid, G, m)
            tr = storms.run_track(tf, x, y, rng, planet, event_id=f"TC-{k:04d}")
            for pt in tr["points"]:
                pt["lat"] = (
                    tf.at(G["lat_deg"], pt["x_km"], pt["y_km"])
                    if tf.inside(pt["x_km"], pt["y_km"])
                    else pt.get("lat", 0.0)
                )
            best = track_footprint(lay, tr, land, wrap)
            for t_i, thr in enumerate(TC_THRESHOLDS_MS):
                rate[t_i] += weight * (best >= thr)
            monthly[m] += weight * (best >= TC_THRESHOLDS_MS[0])
            passage += weight * (best >= 0.5 * TC_THRESHOLDS_MS[0])
            tracks.append(
                {
                    "event_id": tr["event_id"],
                    "month": m + 1,
                    "weight_per_yr": weight,
                    "max_wind_ms": round(float(tr["max_wind_ms"]), 2),
                    "final_status": tr["final_status"],
                    "points": [
                        [
                            round(pt["x_km"], 1),
                            round(pt["y_km"], 1),
                            round(pt["v_ms"], 1),
                            pt["status"],
                        ]
                        for pt in tr["points"]
                    ],
                }
            )
    rep(1.0)
    # storm surge exposure on the coast: hurricane rate x shelf shallowness x low land
    surge = surge_index(project, rate[2].reshape(shape))
    note = ""
    if total <= 1e-6:
        sst = getattr(getattr(project, "earth", None), "layers", {}).get("sst_monthly_c")
        warm = float(np.nanmax(sst)) if sst is not None else float("nan")
        note = (
            "Тропических циклонов в этом климате нет: индекс зарождения 5.4 равен нулю"
            + (f" (самая тёплая вода {warm:.1f} °C, нужно около 26 °C)" if warm == warm else "")
        )
    return {
        "available": True,
        "note": note,
        "thresholds_ms": TC_THRESHOLDS_MS,
        "averaging": TC_WIND_AVERAGING,
        "genesis_per_1e4km2_yr": genesis.astype(np.float32),
        "exceedance_rate": rate.reshape((K,) + shape).astype(np.float32),
        "monthly_rate_ts": monthly.reshape((12,) + shape).astype(np.float32),
        "passage_rate": passage.reshape(shape).astype(np.float32),
        "surge_index": surge,
        "genesis_per_yr": total,
        "tracks": tracks,
        "ensemble": len(tracks),
    }


def surge_index(project, hurricane_rate) -> np.ndarray:
    """0..1 exposure of a coastal land hex to storm surge (no height in metres)."""
    from ..stages.raster import neighbor_index

    lay = project.layout
    H = project.hydro.layers
    land = H["land_mask"].astype(bool)
    ocean = H["ocean_mask"].astype(bool)
    coast = np.zeros(land.shape, dtype=bool)
    rate_sea = np.zeros(land.shape)
    for d in range(6):
        nb, valid = neighbor_index(lay, d)
        o = np.where(valid, ocean.ravel()[nb.ravel()].reshape(land.shape), False)
        coast |= o
        rate_sea = np.maximum(
            rate_sea, np.where(o, hurricane_rate.ravel()[nb.ravel()].reshape(land.shape), 0.0)
        )
    coast &= land
    z = np.nan_to_num(H["elevation_m"].astype(np.float64))
    # a 30 km coastal hex averages over the hinterland too: its mean height says how much
    # of it is low, so the exposure decays with an e-folding height of 60 m [A]
    low = np.exp(-np.maximum(z, 0.0) / 60.0)
    shelf = H.get("shelf_width_km")
    wide = np.clip(np.nan_to_num(shelf) / 150.0, 0.2, 1.0) if shelf is not None else 0.6
    freq = 1.0 - np.exp(-np.maximum(rate_sea, hurricane_rate) * 10.0)  # P in a decade
    return np.where(coast, freq * low * wide, 0.0).astype(np.float32)


# -- CLIM-03 convection, ETC, AR ---------------------------------------------------------------
def convection(project) -> dict:
    atm = getattr(project, "atmosphere", None)
    lay = project.layout
    shape = (lay.height, lay.width)
    if atm is None or not getattr(atm, "grid_fields", None):
        return {"available": False, "reason": "atmosphere 5.4 not computed"}
    from ..pipeline_v54 import sample

    G = atm.grid_fields
    hx, hy = lay.centers()
    t = project.env.monthly["temperature_monthly_c"].astype(np.float64)
    days = month_days(project).reshape(12, 1, 1)
    comps = G["precip_components_mm"].astype(np.float64)  # (5, 12, ny, nx)
    conv = np.stack([sample(atm.grid, comps[0, m], hx, hy) for m in range(12)])
    conv = conv.reshape((12,) + shape) / days * 30.0
    rh = np.stack([sample(atm.grid, G["column_rh"][m], hx, hy) for m in range(12)])
    rh = rh.reshape((12,) + shape)
    u = G["wind_u_ms"].astype(np.float64)
    v = G["wind_v_ms"].astype(np.float64)
    sh = np.hypot(u[:, 3] - u[:, 0], v[:, 3] - v[:, 0])
    shear = np.stack([sample(atm.grid, sh[m], hx, hy) for m in range(12)]).reshape((12,) + shape)
    instab = np.clip((t - 8.0) / 20.0, 0.0, 1.0)
    moist = np.clip((rh - 0.35) / 0.35, 0.0, 1.0)
    lift = np.clip(conv / 120.0, 0.0, 1.0)
    potential = instab * moist * lift
    severe = potential * np.clip((shear - 8.0) / 17.0, 0.0, 1.0)
    land = project.hydro.layers["land_mask"].astype(bool)[None]
    return {
        "available": True,
        "convective_potential_monthly": np.where(land, potential, 0.0).astype(np.float32),
        "severe_convective_susceptibility_monthly": np.where(land, severe, 0.0).astype(np.float32),
        "tornado_rate": None,
        "hail_rate": None,
        "note": "susceptibility from monthly fields; no CAPE, no tornado or hail frequency",
    }
