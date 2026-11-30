"""Physical habitability, water and hazards (TZ 6.0 §3, 6.0.1 §24).

* Residence classes are separate: permanent, seasonal, transit, supplied outpost (§3.1).
* Patches are the joint terrain units 4.7 (slope, landform, elevation, area share of the
  hex): the habitable share is the area of units that pass *all* conditions at once —
  never a product of independent marginal shares (T05, T36).
* Monthly thermal comfort [К] with clothing / shelter of an earthlike profile and a
  pressure-based altitude stress ``p = p0 exp(-z/H)``, H = 8 km (§3.1); only monthly
  normals exist, so outputs are labelled ``mean_climate_only``.
* Water (§3.2, §24): fresh vs saline / unknown; monthly reliability as bounds (frozen
  months are conditional); access time by walking on the land graph to the nearest fresh
  source; a source inside the hex is "within-cell unresolved", not distance 0.
* Hazards are exposure proxies from physical owners, never annual probabilities; their
  joint exposure is reported as bounds ``[max p_i, min(1, Σ p_i)]`` (T33).
"""

from __future__ import annotations

import numpy as np

from . import numerics as N
from .adapter import DAYS

#: thermal comfort of an earthlike profile with clothing and shelter (monthly mean, °C) [К]
THERMAL = {"cold_zero": -30.0, "cold_one": 0.0, "hot_one": 30.0, "hot_zero": 42.0}
PRESSURE_H_M = 8000.0
ALT_PRESSURE = (0.5, 0.75)  # p/p0 at which the altitude factor is 0 and 1 [К]
LAPSE_K_PER_M = 0.0065
S_MIN = 0.15  # monthly suitability needed to stay in that month [К]
ANNUAL_A = 0.5  # S_annual = a mean + (1-a) q10 [К]
MAX_SLOPE_RESIDENCE = 25.0
MAX_SLOPE_BUILD = 8.0
Q_SOURCE = 0.1  # m³/s: a channel that is a dependable surface source [К]
GROUNDWATER_MM = 30.0  # annual recharge above which wells are a possible source (proxy) [К]
WATER_TIME_REF_H = (0.0, 4.0)  # reference_profile freshwater_access_travel_h
MAX_WATER_H = 24.0  # residence gate: no fresh source within a day of walking [К]


def thermal(t):
    t = np.asarray(t, dtype=np.float64)
    c = THERMAL
    up = np.clip((t - c["cold_zero"]) / (c["cold_one"] - c["cold_zero"]), 0, 1)
    down = np.clip((c["hot_zero"] - t) / (c["hot_zero"] - c["hot_one"]), 0, 1)
    return np.minimum(up, down)


def altitude_factor(z_m):
    p = np.exp(-np.maximum(np.asarray(z_m, dtype=np.float64), 0.0) / PRESSURE_H_M)
    return np.clip((p - ALT_PRESSURE[0]) / (ALT_PRESSURE[1] - ALT_PRESSURE[0]), 0, 1)


def unit_table(ctx):
    """Dry-land patches: (hex, weight of the hex, slope, landform, z) of the terrain units;
    hexes without units get one pseudo-patch from the hex means (flagged)."""
    U = ctx.units
    n = ctx.n
    dry_hex = np.asarray(ctx.f["land_mask"]).ravel() & ~(np.asarray(ctx.f["lake_id"]).ravel() >= 0)
    if U and "unit_hex" in U:
        keep = np.asarray(U["unit_surface_type"]) == 0
        h = np.asarray(U["unit_hex"], dtype=np.int64)[keep]
        w = np.asarray(U["unit_weight_hex"], dtype=np.float64)[keep]
        s = np.asarray(U["slope_deg"], dtype=np.float64)[keep]
        lf = np.asarray(U["unit_landform"], dtype=np.int64)[keep]
        z = np.asarray(U["z_surface_m"], dtype=np.float64)[keep]
        covered = np.zeros(n, dtype=bool)
        covered[h] = True
    else:
        h = np.zeros(0, dtype=np.int64)
        w = s = z = np.zeros(0)
        lf = np.zeros(0, dtype=np.int64)
        covered = np.zeros(n, dtype=bool)
    miss = np.nonzero(dry_hex & ~covered)[0]
    if miss.size:
        frac = np.asarray(ctx.f.get("topo_dry_fraction", np.ones(n)), dtype=np.float64)
        h = np.concatenate([h, miss])
        w = np.concatenate([w, np.clip(frac[miss], 0, 1)])
        s = np.concatenate(
            [s, np.asarray(ctx.f.get("slope_deg", np.zeros(n)), dtype=np.float64)[miss]]
        )
        lf = np.concatenate([lf, np.zeros(miss.size, dtype=np.int64)])
        z = np.concatenate([z, np.asarray(ctx.f["elevation_m"], dtype=np.float64)[miss]])
    proxy = np.zeros(h.size, dtype=bool)
    proxy[h.size - miss.size :] = True
    return {"hex": h, "w": w, "slope": s, "landform": lf, "z": z, "proxy": proxy}


def compute_habitat(ctx) -> dict:
    """Per-hex physical habitability (no graph needed)."""
    n = ctx.n
    f = ctx.f
    ut = unit_table(ctx)
    h, w = ut["hex"], ut["w"]
    zh = np.asarray(f["elevation_m"], dtype=np.float64)
    T = ctx.monthly.get("temperature_monthly_c")
    tm = np.asarray(T, dtype=np.float64)[:, h] - LAPSE_K_PER_M * (ut["z"] - zh[h])[None, :]
    s_m = thermal(tm) * altitude_factor(ut["z"])[None, :]  # (12, units)
    ice = np.asarray(f.get("permanent_ice_mask", np.zeros(n, bool)), dtype=bool)[h]
    steep_rock = ut["landform"] == 3
    ok_ground = ~ice & ~steep_rock & (ut["slope"] < MAX_SLOPE_RESIDENCE)
    min_s = s_m.min(axis=0)
    max_s = s_m.max(axis=0)
    perm = ok_ground & (min_s >= S_MIN)
    seas = ok_ground & (max_s >= S_MIN) & ~perm
    build = ~ice & ~steep_rock & (ut["slope"] < MAX_SLOPE_BUILD)
    area = ctx.hex_area_km2

    def per_hex(mask):
        return np.bincount(h, weights=w * mask, minlength=n)

    dry_share = np.bincount(h, weights=w, minlength=n)
    q10 = np.quantile(s_m, 0.1, axis=0)
    s_ann_u = ANNUAL_A * s_m.mean(axis=0) + (1 - ANNUAL_A) * q10
    wsum = per_hex(perm | seas)
    s_annual = np.where(
        wsum > 0,
        np.bincount(h, weights=w * (perm | seas) * s_ann_u, minlength=n) / np.maximum(wsum, 1e-12),
        0.0,
    )
    monthly_hab = np.zeros((12, n))
    for m in range(12):
        monthly_hab[m] = np.bincount(h, weights=w * ok_ground * (s_m[m] >= S_MIN), minlength=n)
    steep_share = per_hex(ut["slope"] > 30.0)
    out = {
        "dry_share": dry_share,
        "permanent_share": per_hex(perm),
        "seasonal_share": per_hex(seas),
        "buildable_share": per_hex(build),
        "s_annual": s_annual,
        "monthly_habitable_share": monthly_hab,
        "steep_share": steep_share,
        "patch_basis": "joint terrain units 4.7 (area without position)",
        "climate_basis": "mean_climate_only (monthly normals, no extremes)",
        "proxy_patch_hexes": int(np.unique(h[ut["proxy"]]).size),
        "dry_area_km2": dry_share * area,
    }
    cls = np.full(n, 0, dtype=np.int8)  # 0 n/a (water), 1 none, 2 transit, 3 seasonal, 4 permanent
    land = dry_share > 0
    cls[land] = 2
    cls[land & (out["seasonal_share"] > 0)] = 3
    cls[land & (out["permanent_share"] > 0)] = 4
    hex_ice = np.asarray(f.get("permanent_ice_mask", np.zeros(n, bool)), dtype=bool)
    cls[land & hex_ice & (out["permanent_share"] <= 0) & (out["seasonal_share"] <= 0)] = 1
    out["residence_class"] = cls
    out["hazards"] = hazards(ctx, ut)
    return out


RESIDENCE_RU = {
    0: "не суша",
    1: "непригодно (лёд)",
    2: "только транзит",
    3: "сезонное пребывание",
    4: "постоянное проживание",
}


def hazards(ctx, ut) -> dict:
    """Exposure proxies in [0, 1] from physical owners (not probabilities)."""
    f = ctx.f
    n = ctx.n

    def g(k, default=0.0):
        return np.nan_to_num(np.asarray(f.get(k, np.full(n, default)), dtype=np.float64))

    h = ut["hex"]
    steep = np.bincount(h, weights=ut["w"] * (ut["slope"] > 30.0), minlength=n)
    snow = np.clip(g("annual_max_swe_mm") / 500.0, 0, 1)
    out = {
        "flood": np.clip(g("floodplain_potential"), 0, 1),
        "drought": np.clip(g("dry_month_count") / 12.0, 0, 1),
        "cold": N.norm(-g("coldest_month_c", 10.0), 10.0, 40.0),
        "heat": N.norm(g("warmest_month_c", 20.0), 30.0, 40.0),
        "landslide": np.clip(steep, 0, 1),
        "volcanic": np.clip(g("volcanic_hazard_index"), 0, 1),
        "storm": N.norm(g("tc_passage_per_yr"), 0.0, 2.0),
        "surge": np.clip(g("tc_surge_potential_index"), 0, 1),
        "wildfire": np.clip(10.0 * g("burn_fraction_last_decade"), 0, 1),
        "permafrost": np.clip(g("permafrost_potential"), 0, 1),
        "salinity": np.clip(g("soil_salinity_proxy") / 3.0, 0, 1),
        "avalanche": np.clip(steep * snow, 0, 1),
    }
    stack = np.stack(list(out.values()))
    return {
        "layers": out,
        "joint_lower": stack.max(axis=0),
        "joint_upper": np.minimum(1.0, stack.sum(axis=0)),
        "basis": "exposure proxies from owners; joint exposure bounded, no independence",
    }


def water_sources(ctx) -> dict:
    """Fresh-water state per hex and month: True (open fresh source), None (conditional:
    frozen surface water or groundwater proxy), False (none known); saline marked apart."""
    n = ctx.n
    f = ctx.f
    hg = ctx.hg
    T = np.asarray(ctx.monthly["temperature_monthly_c"], dtype=np.float64)
    lake_id = np.asarray(f["lake_id"]).ravel()
    lake = lake_id >= 0
    # a closed (terminal) lake is not a fresh source: salinity unknown / likely saline
    closed_ids = [int(lk["id"]) for lk in (getattr(hg, "lakes", None) or []) if lk.get("closed")]
    saline_lake = lake & np.isin(lake_id, closed_ids)
    fresh_lake = lake & ~saline_lake
    # routed flow of every hex (owner discharge, incl. streams below the network
    # threshold) × a monthly shape: the reach regime on channels, the local runoff regime
    # elsewhere (proxy shape)
    q_ann = np.nan_to_num(np.asarray(f["discharge_m3_s"], dtype=np.float64))
    R = ctx.monthly.get("runoff_monthly_mm")
    if R is not None:
        R = np.nan_to_num(np.asarray(R, dtype=np.float64))
        mean = R.mean(axis=0)
        shape = np.where(mean[None, :] > 0, R / np.maximum(mean[None, :], 1e-9), 1.0)
    else:
        shape = np.ones((12, n))
    q = q_ann[None, :] * shape
    if hg is not None:
        for rec in hg.reaches:
            if rec.get("q_monthly") is None:
                continue
            cells = np.asarray(
                hg.reach_cells[hg.reach_ptr[rec["id"]] : hg.reach_ptr[rec["id"] + 1]]
            )
            qa = float(rec["q_m3s"]) or 1e-9
            sh = np.asarray(rec["q_monthly"], dtype=np.float64) / qa
            q[:, cells] = q_ann[cells][None, :] * sh[:, None]
    gw = (
        np.asarray(f.get("groundwater_recharge_annual_mm", np.zeros(n)), dtype=np.float64)
        > GROUNDWATER_MM
    )
    nbr = np.asarray(ctx.nbr)
    # fresh lake shore: the lake cell and its land neighbours
    fresh_near = fresh_lake.copy()
    for d in range(6):
        j = nbr[:, d]
        ok = j >= 0
        fresh_near[ok] |= fresh_lake[j[ok]]
    state = np.zeros((12, n), dtype=np.int8)  # 0 none, 1 conditional, 2 open fresh
    for m in range(12):
        river_open = q[m] >= Q_SOURCE
        frozen = T[m] < -3.0
        surface = river_open | fresh_near
        s = np.where(surface & ~frozen, 2, np.where(surface & frozen, 1, 0))
        s = np.where((s == 0) & gw, 1, s)
        state[m] = s
    d = DAYS[:, None]
    lower = (d * (state == 2)).sum(axis=0) / d.sum()
    upper = (d * (state >= 1)).sum(axis=0) / d.sum()
    return {
        "state": state,
        "reliability_lower": lower,
        "reliability_upper": upper,
        "saline_lake": saline_lake,
        "fresh_lake": fresh_lake,
        "q_monthly_cell": q,
        "groundwater_proxy": gw,
        "basis": "routed flow of every hex (owner discharge; streams below the 6.1.2 network "
        "threshold included) with the reach or local-runoff monthly shape; fresh lakes; "
        "groundwater = proxy; drinking quality unknown (no water-quality owner)",
    }


def water_access(ctx, topo, g_foot, sources_state, month: int | None = None) -> dict:
    """Walking time (h) from every land node to the nearest fresh source node (annual:
    sources open in at least one month)."""
    from . import graph as G

    st = sources_state["state"]
    src_hex = (st.max(axis=0) == 2) if month is None else (st[month] == 2)
    nodes = []
    for hx in np.nonzero(src_hex)[0].tolist():
        b = topo.base_node[hx]
        if b >= 0:
            nodes.extend(range(int(b), int(b) + int(topo.sectors[hx])))
    if not nodes:
        return {"hours_node": np.full(topo.n_nodes, np.inf), "within_cell": src_hex}
    d = G.shortest(g_foot, np.asarray(nodes), min_only=True)
    return {"hours_node": d, "within_cell": src_hex}
