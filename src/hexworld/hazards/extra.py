"""EXT-01: further hazards read from the systems the world already has (no new generators).

Every layer states its meaning; none is a frequency unless it is computed as one.

* ``flood_susceptibility`` - floodplain potential of 4.5 (height above drainage, wetness)
  times the seasonal peak of runoff; an index, no return period (12 normal months give no
  100-year discharge).
* ``flash_flood_susceptibility`` - wet-month rain over the infiltration capacity on steep,
  small catchments; an index.
* ``landslide_fs`` - infinite-slope factor of safety
  ``FS = (c' + (sigma_n - u) tan phi') / tau`` with ``sigma_n = rho g z cos^2 theta``,
  ``tau = rho g z sin theta cos theta``; ``theta`` the steep part of the hex (mean slope
  plus a spread from the local relief), ``z`` the soil depth, ``c'`` and ``phi'`` from
  texture, ``u`` from the wettest month's saturation. FS < 1 is conditional instability,
  not a yearly probability; ``landslide_affected_fraction`` is the share of the hex steeper
  than the critical angle. The seismic case adds a pseudo-static push ``k = PGA/2``.
* ``avalanche_susceptibility`` - snow pack on slopes of 28-50 degrees.
* ``fire_weather_index`` - fuel present x dry months x warmth x wind; zero without fuel
  (E04); an index, not a fire frequency (no lightning climatology).
* ``coastal_flood_exposure`` - storm-surge index x low coast.
* ``sea_ice_hazard`` - months of sea ice (navigation / ice-push exposure), from 5.3.
* ``glof_source`` - lakes touching glacier ice; their water volume bounds any outburst
  (E02): no lake, no outburst; the downstream path follows the flow receivers.
"""

from __future__ import annotations

import numpy as np

RHO_SOIL = 1900.0
RHO_W = 1000.0
G = 9.81


def infinite_slope_fs(theta_deg, z_m, c_pa, phi_deg, saturation, k_seismic=0.0):
    """Factor of safety of an infinite slope (water table at ``saturation`` of the depth)."""
    th = np.radians(np.asarray(theta_deg, dtype=np.float64))
    z = np.maximum(np.asarray(z_m, dtype=np.float64), 0.05)
    sig_n = RHO_SOIL * G * z * np.cos(th) ** 2
    tau = RHO_SOIL * G * z * np.sin(th) * np.cos(th)
    u = RHO_W * G * z * np.clip(saturation, 0, 1) * np.cos(th) ** 2
    # pseudo-static shaking: extra shear and less normal stress
    tau = tau + k_seismic * RHO_SOIL * G * z * np.cos(th) ** 2
    sig_n = sig_n - k_seismic * RHO_SOIL * G * z * np.sin(th) * np.cos(th)
    res = np.asarray(c_pa) + np.maximum(sig_n - u, 0.0) * np.tan(np.radians(phi_deg))
    return np.where(tau > 0, res / np.maximum(tau, 1e-9), np.inf)


def critical_angle_deg(z_m, c_pa, phi_deg, saturation, k_seismic=0.0, max_deg=60):
    """Smallest slope angle (whole degrees, up to ``max_deg``) with FS < 1; 90 if none.
    A scan, not a bisection: with a vertical thickness the shear of an infinite slope
    peaks at 45 degrees and falls again towards a cliff, so FS is not monotonic."""
    out = np.full(np.shape(z_m), 90.0)
    for ang in range(max_deg, 0, -1):
        fs = infinite_slope_fs(float(ang), z_m, c_pa, phi_deg, saturation, k_seismic)
        out = np.where(fs < 1.0, float(ang), out)
    return out


def steep_share(mean_slope_deg, relief_m, spacing_km, angle_deg):
    """Share of a hex steeper than ``angle_deg``. A hex of tens of km has a gentle mean
    slope even in high mountains, so the slopes inside it are modelled as an exponential
    law whose mean is the larger of the hex mean slope and ``0.6 atan(relief / 3 km)``
    (hillslopes of about 3 km over the local relief) - not the hex mean alone."""
    mean = np.maximum(np.asarray(mean_slope_deg, dtype=np.float64), 0.1)
    rel = np.maximum(np.nan_to_num(np.asarray(relief_m, dtype=np.float64)), 0.0)
    scale = np.maximum(mean, 0.6 * np.degrees(np.arctan(rel / 3000.0)))
    share = np.exp(-np.asarray(angle_deg, dtype=np.float64) / np.maximum(scale, 0.1))
    return np.where(np.asarray(angle_deg) < 90.0, np.clip(share, 0.0, 1.0), 0.0)


def compute(project, pga_10in50_g=None, surge_index=None) -> dict:
    lay = project.layout
    shape = (lay.height, lay.width)
    H = project.hydro.layers
    land = H["land_mask"].astype(bool)
    env = project.env
    E = env.layers
    M = env.monthly
    out: dict = {}
    # -- floods ---------------------------------------------------------------------------
    fp = np.nan_to_num(E["floodplain_potential"].astype(np.float64))
    ro = np.nan_to_num(M["runoff_monthly_mm"].astype(np.float64))
    peak = ro.max(axis=0) / np.maximum(ro.mean(axis=0), 1.0)
    out["flood_susceptibility"] = np.where(land, fp * np.clip(peak / 4.0, 0.2, 1.0), np.nan)
    p = np.nan_to_num(M["precip_monthly_mm"].astype(np.float64))
    inf_cap = np.nan_to_num(E["infiltration_capacity_mm_day"].astype(np.float64), nan=20.0)
    slope = np.nan_to_num(E["slope_deg"].astype(np.float64))
    rain_day = p.max(axis=0) / 30.0 * 3.0  # heavy days carry ~3x the mean daily rain [A]
    excess = np.clip((rain_day - inf_cap) / np.maximum(inf_cap, 1.0) + 0.3, 0.0, 1.0)
    out["flash_flood_susceptibility"] = np.where(
        land, excess * np.clip(slope / 15.0, 0.0, 1.0), np.nan
    )
    # -- landslides -----------------------------------------------------------------------
    clay = np.nan_to_num(E["clay_frac"].astype(np.float64), nan=0.2)
    z = np.clip(np.nan_to_num(E["soil_depth_m"].astype(np.float64), nan=1.0), 0.2, 5.0)
    c_pa = 1000.0 + 8000.0 * clay  # effective cohesion incl. roots, Pa [A]
    phi = 36.0 - 14.0 * clay  # friction angle, deg [A]
    soil = np.nan_to_num(M["soil_storage_monthly_mm"].astype(np.float64))
    awc = np.maximum(np.nan_to_num(E["awc_mm"].astype(np.float64), nan=100.0), 1.0)
    sat = np.clip(soil.max(axis=0) / awc, 0.0, 1.0) * np.clip(
        np.nan_to_num(E["wetness_potential"].astype(np.float64), nan=0.5) * 1.5, 0.2, 1.0
    )
    relief = H.get("local_relief_m", np.zeros(shape))
    if project.hist is not None and "local_relief_m" in project.hist.layers:
        relief = project.hist.layers["local_relief_m"]
    crit = critical_angle_deg(z, c_pa, phi, sat)
    share = steep_share(slope, relief, lay.spacing_km, crit)
    out["landslide_critical_angle_deg"] = np.where(land, crit, np.nan)
    out["landslide_affected_fraction"] = np.where(land, share, np.nan)
    out["landslide_fs_mean_slope"] = np.where(
        land, np.minimum(infinite_slope_fs(slope, z, c_pa, phi, sat), 10.0), np.nan
    )
    if pga_10in50_g is not None:
        k = 0.5 * np.nan_to_num(np.asarray(pga_10in50_g, dtype=np.float64))
        crit_eq = critical_angle_deg(z, c_pa, phi, sat, k)
        out["seismic_landslide_affected_fraction"] = np.where(
            land, steep_share(slope, relief, lay.spacing_km, crit_eq), np.nan
        )
    # -- avalanches -----------------------------------------------------------------------
    swe = M.get("snowpack_monthly_swe_mm")
    if swe is not None:
        swe_max = np.nan_to_num(swe.astype(np.float64)).max(axis=0)
        slope_ok = steep_share(slope, relief, lay.spacing_km, 28.0) - steep_share(
            slope, relief, lay.spacing_km, 50.0
        )
        out["avalanche_susceptibility"] = np.where(
            land, np.clip(swe_max / 300.0, 0.0, 1.0) * np.clip(slope_ok * 3.0, 0.0, 1.0), np.nan
        )
    # -- fire weather ----------------------------------------------------------------------
    b = getattr(project, "biomes", None)
    if b is not None:
        fuel = np.nan_to_num(b.layers["fuel_load_kg_c_m2"].astype(np.float64))
        dry = np.nan_to_num(b.layers["dry_season_months"].astype(np.float64))
        t = M["temperature_monthly_c"].astype(np.float64)
        warm = np.clip((t.max(axis=0) - 10.0) / 20.0, 0.0, 1.0)
        from .climate import surface_wind_monthly

        wind = surface_wind_monthly(project).mean(axis=0)
        fwi = np.clip(dry / 6.0, 0.0, 1.0) * warm * np.clip(0.5 + wind / 16.0, 0.5, 1.2)
        fuel_gate = np.clip(fuel / 0.5, 0.0, 1.0)
        out["fire_weather_index"] = np.where(land, np.clip(fwi, 0, 1), np.nan)
        out["fire_susceptibility"] = np.where(land, np.clip(fwi * fuel_gate, 0, 1), np.nan)
    # -- coasts and sea ice -----------------------------------------------------------------
    if surge_index is not None:
        out["coastal_flood_exposure"] = np.asarray(surge_index, dtype=np.float64)
    earth = getattr(project, "earth", None)
    if earth is not None and "sea_ice_concentration_monthly" in earth.layers:
        conc = np.nan_to_num(earth.layers["sea_ice_concentration_monthly"].astype(np.float64))
        ocean = H["ocean_mask"].astype(bool)
        out["sea_ice_months"] = np.where(ocean, (conc > 0.15).sum(axis=0), 0).astype(np.float32)
    # -- glacial lake outbursts -------------------------------------------------------------
    out.update(glof(project))
    return {
        k: (np.asarray(v, dtype=np.float32) if isinstance(v, np.ndarray) else v)
        for k, v in out.items()
    }


def glof(project) -> dict:
    """Lakes in contact with glacier ice; volume of water and the downstream path."""
    from ..stages.raster import neighbor_index

    lay = project.layout
    shape = (lay.height, lay.width)
    H = project.hydro.layers
    b = getattr(project, "biomes", None)
    if b is None or "lake_id" not in H:
        return {}
    lake = np.asarray(H["lake_id"]).ravel() >= 0
    depth = np.nan_to_num(H.get("lake_depth_m", np.zeros(shape)).astype(np.float64)).ravel()
    gl = np.nan_to_num(b.layers["glacier_fraction"].astype(np.float64)).ravel()
    touch = np.zeros(lake.size, dtype=bool)
    for d in range(6):
        nb, valid = neighbor_index(lay, d)
        touch |= valid.ravel() & (gl[nb.ravel()] > 0.2)
    src = lake & (touch | (gl > 0.2)) & (depth > 0)
    vol = np.where(src, depth * lay.hex_area_km2 * 1e6 * 0.3, 0.0)  # m^3, a third drains
    path = np.zeros(lake.size, dtype=np.float32)
    rec = np.asarray(H["flow_receiver"]).ravel()
    for h in np.nonzero(src)[0]:
        q = int(h)
        for step in range(40):  # about 40 hexes downstream
            nxt = int(rec[q])
            if nxt < 0 or nxt == q:
                break
            path[nxt] = max(path[nxt], np.float32(vol[h] / 1e6 / (1 + 0.15 * step)))
            q = nxt
    return {
        "glof_lake_volume_m3": vol.reshape(shape),
        "glof_path_index": np.clip(path / 50.0, 0, 1).reshape(shape),
    }
