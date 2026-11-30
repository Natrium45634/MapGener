"""Wild food, aquatic food, agriculture, pasture and domestication opportunity
(TZ 6.0 §§5-6, 6.0.1 §24).

* Wild and aquatic food come only from the renewable increments of 5.5 (harvest caps =
  safe share of the surplus), converted with N08 factors [К]; NPP is never food, a stock
  is never a yearly flow (T37, T38). Marine fish of a near-shore sea hex is split equally
  between its coastal land neighbours (a disjoint split: no stock counted twice).
* Crops: archetypes of ``PROVISIONAL_PROFILES.md`` (§1) evaluated on the monthly
  climatology: a contiguous cyclic growing window (wraps Dec -> Jan) with GDD (N10), a
  root-zone bucket on a *copy* (``W' = clip(W + P - ETa, 0, AWC)``, ``ETa <= ETc``) and
  ``f_w = max(0, 1 - Ky (1 - ΣETa/ΣETc))``; edaphic factor = bottleneck of depth, pH,
  salinity and drainage. **No yields**: without calibrated ``Yref`` only an
  agroclimatic index and the suitable area are reported (T41).
* Irrigation (§6.2, §24): local alternatives per hex from the hex's own monthly flow after
  the environmental reserve, the critical-month deficit and efficiency (N11, N37); never
  summed along a river. Basin allocation is :mod:`water`.
* Pasture (§6.3): forage surplus of 5.5 by season, AU limited by the worst season and by
  water (N13), no stock transfer between seasons.
* Domestication opportunity = wild precursor score of 5.5 (group-level proxy), separate
  from agroclimatic suitability (T40).
"""

from __future__ import annotations

import numpy as np

from . import numerics as N
from .adapter import DAYS, SEASON_OF_MONTH

#: crop archetypes [К] (T base, GDD min, window days, Kc, Ky, frost-sensitive, heat max °C)
CROPS = {
    "short_season_grain": (3.0, 600.0, 90, 0.9, 1.0, False, 32.0),
    "temperate_grain": (5.0, 1000.0, 120, 1.0, 1.0, False, 34.0),
    "warm_season_grain": (10.0, 1400.0, 120, 1.05, 1.1, True, 38.0),
    "dryland_seed_crop": (8.0, 900.0, 100, 0.7, 0.8, False, 40.0),
    "pulse": (5.0, 800.0, 100, 0.9, 1.0, False, 32.0),
    "temperate_tuber": (5.0, 700.0, 100, 1.0, 1.1, False, 30.0),
    "tropical_root": (12.0, 1800.0, 180, 1.0, 0.9, True, 40.0),
    "flood_field_crop": (10.0, 1300.0, 120, 1.2, 1.2, True, 40.0),
}
CROPS_UNKNOWN = ("fruit_nut_tree", "oilseed_fiber", "fodder")
GDD_CAP_C = 30.0
P_EFF = 0.8  # effective share of monthly rain [К]
IRR_ETA = {"ancient": 0.5, "modern": 0.75}
ENV_RESERVE = 0.3
#: N08 conversion factors per food pool [К]: (edible, capture, processing, loss, kcal/kg)
FOOD = {
    "game": (0.5, 0.5, 0.9, 0.1, 1500.0),  # t wet / yr
    # 5.5 "wild fruit" = 5 % of woody NPP: only a small share is human food [К]
    "fruit": (0.05, 0.3, 0.9, 0.15, 3500.0),  # t dry / yr
    "fish_fresh": (0.6, 0.5, 0.9, 0.15, 1000.0),  # t wet / yr
    "fish_marine": (0.6, 0.5, 0.9, 0.15, 1000.0),
}
AU_DM_KG_YR = 4100.0  # dry matter per animal unit per year [К]
WILD_REF = (0.0, 1e6)  # kcal / km² / yr reference for the wild-food factor [К]
AU_REF = (0.0, 5.0)  # AU / km² reference [К]
WOOD_REF = (0.0, 300.0)  # m³ / km² / yr reference [К]


def wild_food(ctx) -> dict:
    """Net edible energy (kcal/yr per hex) of terrestrial, freshwater and near-shore
    marine pools; each pool kept separately (alternatives are not summed into one)."""
    lay = ctx.bio.get("layers", {})
    n = ctx.n
    if not lay:  # biosphere 5.5 not computed: unknown, never zero (T04)
        nan = np.full(n, np.nan)
        return {
            "terrestrial_kcal": nan,
            "game_kcal": nan,
            "fruit_kcal": nan,
            "freshwater_kcal": nan,
            "marine_shore_kcal": nan,
            "marine_unreached_kcal": float("nan"),
            "status": "missing",
            "basis": "biosphere 5.5 not computed for this world",
        }

    def pool(key, kind):
        t = np.asarray(lay.get(key, np.zeros(n)), dtype=np.float64)
        e, c, pr, loss, kcal = FOOD[kind]
        return N.food_energy_kcal(t * 1000.0, 1.0, e, c, pr, loss, kcal)

    game = pool("game_harvest_t_wet_cap_yr", "game")
    fruit = pool("wild_fruit_t_dm_cap_yr", "fruit")
    fresh = pool("fish_fresh_harvest_t_wet_cap_yr", "fish_fresh")
    marine_sea = pool("fish_marine_harvest_t_wet_cap_yr", "fish_marine")
    # split each near-shore sea hex equally between its dry-land neighbours (disjoint)
    land = np.asarray(ctx.f["land_mask"]).ravel() & ~(np.asarray(ctx.f["lake_id"]).ravel() >= 0)
    ocean = np.asarray(ctx.f["ocean_mask"]).ravel()
    nbr = np.asarray(ctx.nbr)
    k = np.zeros(n)
    for d in range(6):
        j = nbr[:, d]
        ok = (j >= 0) & ocean
        ok[ok] &= land[j[ok]]
        k += ok
    marine = np.zeros(n)
    for d in range(6):
        j = nbr[:, d]
        ok = (j >= 0) & ocean & (k > 0)
        ok[ok] &= land[j[ok]]
        np.add.at(marine, j[ok], marine_sea[ok] / k[ok])
    reached = float(marine_sea[ocean & (k > 0)].sum())
    return {
        "terrestrial_kcal": game + fruit,
        "game_kcal": game,
        "fruit_kcal": fruit,
        "freshwater_kcal": fresh,
        "marine_shore_kcal": marine,
        "marine_unreached_kcal": float(marine_sea.sum()) - reached,
        "basis": "5.5 renewable harvest caps × N08 factors [К]; marine: near-shore sea hexes "
        "split equally between coastal land hexes",
    }


def _windows(t):
    """Longest cyclic run of months with ``t`` True: (start month, length) per hex."""
    n = t.shape[1]
    best_len = np.zeros(n, dtype=np.int64)
    best_start = np.zeros(n, dtype=np.int64)
    tt = np.concatenate([t, t], axis=0)
    for s in range(12):
        run = np.ones(n, dtype=bool)
        for L in range(1, 13):
            run &= tt[s + L - 1]
            better = run & (L > best_len)
            best_len = np.where(better, L, best_len)
            best_start = np.where(better, s, best_start)
    return best_start, best_len


def crops(ctx, hab) -> dict:
    """Agroclimatic index per crop archetype (rainfed and irrigation-needs), cultivable
    joint area, edaphic limits. No yields (no calibrated Yref)."""
    n = ctx.n
    f = ctx.f
    T = np.asarray(ctx.monthly["temperature_monthly_c"], dtype=np.float64)
    P = np.asarray(ctx.monthly["precip_monthly_mm"], dtype=np.float64)
    PET = np.asarray(ctx.monthly["pet_monthly_mm"], dtype=np.float64)
    awc = np.nan_to_num(np.asarray(f.get("awc_mm", np.full(n, 100.0)), dtype=np.float64))
    depth = np.asarray(f.get("soil_depth_m", np.full(n, np.nan)), dtype=np.float64)
    ph = np.asarray(f.get("soil_ph", np.full(n, np.nan)), dtype=np.float64)
    ec = np.asarray(f.get("soil_salinity_ec_ds_m", np.full(n, np.nan)), dtype=np.float64)
    drain = np.asarray(f.get("drainage_class", np.zeros(n)), dtype=np.float64)
    f_depth = np.where(np.isfinite(depth), N.norm(depth, 0.15, 0.6), np.nan)
    f_ph = np.where(
        np.isfinite(ph),
        np.minimum(N.norm(ph, 4.5, 5.5), N.norm(ph, 7.5, 8.5, benefit=False)),
        np.nan,
    )
    f_ec = np.where(np.isfinite(ec), N.norm(ec, 4.0, 12.0, benefit=False), np.nan)
    stack = np.stack(
        [
            np.nan_to_num(f_depth, nan=1.0),
            np.nan_to_num(f_ph, nan=1.0),
            np.nan_to_num(f_ec, nan=1.0),
        ]
    )
    f_edaphic = stack.min(axis=0)
    edaphic_unknown = ~(np.isfinite(f_depth) & np.isfinite(f_ph) & np.isfinite(f_ec))
    limiting_edaphic = np.array(["depth", "pH", "salinity"])[stack.argmin(axis=0)]
    poor_drain = drain >= 4  # owner classes: 4+ poorly drained [К]
    land = hab["dry_share"] > 0
    cultivable_km2 = hab["buildable_share"] * ctx.hex_area_km2
    out = {
        "crops": {},
        "edaphic": f_edaphic,
        "edaphic_limiting": limiting_edaphic,
        "edaphic_unknown": edaphic_unknown,
        "cultivable_km2": cultivable_km2,
    }
    for cid, (tb, gdd_min, win, kc, ky, frost_sens, tmax) in CROPS.items():
        warm = T >= (tb + (2.0 if frost_sens else 0.0))
        warm &= T <= tmax + 5.0
        start, length = _windows(warm)
        days = np.zeros(n)
        gdd = np.zeros(n)
        etc = np.zeros(n)
        eta = np.zeros(n)
        deficit = np.zeros(n)
        crit = np.zeros(n)
        W = 0.5 * awc
        for k in range(12):
            m = (start + k) % 12
            inwin = k < length
            dm = DAYS[m]
            days += np.where(inwin, dm, 0.0)
            gdd += np.where(
                inwin, dm * np.maximum(0.0, np.minimum(T[m, np.arange(n)], GDD_CAP_C) - tb), 0.0
            )
            ec_m = kc * PET[m, np.arange(n)]
            avail = W + P_EFF * P[m, np.arange(n)]
            ea = np.minimum(ec_m, avail)
            W = np.where(inwin, np.clip(avail - ea, 0.0, awc), W)
            etc += np.where(inwin, ec_m, 0.0)
            eta += np.where(inwin, ea, 0.0)
            d = np.maximum(ec_m - P_EFF * P[m, np.arange(n)], 0.0)
            deficit += np.where(inwin, d, 0.0)
            crit = np.maximum(crit, np.where(inwin, d, 0.0))
        window_ok = (days >= win) & (gdd >= gdd_min)
        with np.errstate(divide="ignore", invalid="ignore"):
            f_w = np.where(
                etc > 0, np.maximum(0.0, 1.0 - ky * (1.0 - eta / np.maximum(etc, 1e-9))), np.nan
            )
        f_drain = np.where(poor_drain & (cid != "flood_field_crop"), 0.6, 1.0)
        if cid == "flood_field_crop":
            # needs controlled water: rainfed index only where the bucket meets ETc
            f_w = np.where(f_w >= 0.95, f_w, 0.0)
        idx_rain = np.where(land & window_ok, np.nan_to_num(f_w) * f_edaphic * f_drain, 0.0)
        idx_irr = np.where(land & window_ok, f_edaphic * f_drain, 0.0)  # water not limiting
        f32 = np.float32
        out["crops"][cid] = {
            "window_days": days.astype(f32),
            "gdd": gdd.astype(f32),
            "window_ok": window_ok,
            "f_water_rainfed": f_w.astype(f32),
            "index_rainfed": idx_rain.astype(f32),
            "index_irrigated": idx_irr.astype(f32),
            "deficit_mm": deficit.astype(f32),
            "critical_month_deficit_mm": crit.astype(f32),
            "window_start": start.astype(np.int8),
            "window_months": length.astype(np.int8),
        }
    for cid in CROPS_UNKNOWN:
        out["crops"][cid] = {
            "status": "unknown",
            "reason": "requirements not established (no profile)",
        }
    known = [c for c in CROPS]
    rain = np.stack([out["crops"][c]["index_rainfed"] for c in known])
    out["best_rainfed_index"] = rain.max(axis=0)
    out["best_rainfed_crop"] = np.asarray(known)[rain.argmax(axis=0)]
    out["yield_status"] = "no calibrated Yref: agroclimatic index and suitable area only"
    return out


def irrigation_local(
    ctx, crop_out, water, crop: str = "temperate_grain", eta_key="ancient"
) -> dict:
    """Local irrigation alternative per hex: area the hex's own flow can serve in the
    critical month (N37), limited by the cultivable joint area; gravity only where the
    hex has a channel and gentle land (ancient: no pumping). Not additive along rivers."""
    n = ctx.n
    c = crop_out["crops"][crop]
    q = water["q_monthly_cell"]  # (12, n) m³/s
    eta = IRR_ETA[eta_key]
    crit = c["critical_month_deficit_mm"]
    # monthly allocatable volume in the window's worst month: min over window months
    vol = np.full(n, np.inf)
    for k in range(12):
        m = (c["window_start"] + k) % 12
        inwin = k < c["window_months"]
        qm = q[m, np.arange(n)]
        v = qm * (1.0 - ENV_RESERVE) * DAYS[m] * 86400.0
        vol = np.where(inwin, np.minimum(vol, v), vol)
    vol = np.where(np.isfinite(vol), vol, 0.0)
    has_channel = q.max(axis=0) > 0
    with np.errstate(divide="ignore", invalid="ignore"):
        a_m2 = np.where(crit > 0, vol * eta / (crit / 1000.0), np.nan)
    status = np.where(~has_channel, "no_source", np.where(crit <= 0, "not_required", "ok"))
    cult_m2 = crop_out["cultivable_km2"] * 1e6
    area = np.where(status == "ok", np.minimum(np.nan_to_num(a_m2), cult_m2), 0.0)
    return {
        "irrigable_ha": area / 1e4,
        "status": status,
        "crop": crop,
        "eta": eta,
        "basis": "local alternative per hex (critical month, env reserve 30 %); not additive "
        "along a river: see basin allocation",
    }


def pasture(ctx, hab, water) -> dict:
    n = ctx.n
    lay = ctx.bio.get("layers", {})
    forage = (
        np.asarray(lay.get("forage_harvest_t_dm_cap_yr", np.zeros(n)), dtype=np.float64) * 1000.0
    )
    T = np.asarray(ctx.monthly["temperature_monthly_c"], dtype=np.float64)
    P = np.asarray(ctx.monthly["precip_monthly_mm"], dtype=np.float64)
    PET = np.asarray(ctx.monthly["pet_monthly_mm"], dtype=np.float64)
    swe = ctx.monthly.get("snowpack_monthly_swe_mm")
    snow = np.asarray(swe, dtype=np.float64) if swe is not None else np.zeros((12, n))
    growth = np.maximum(T - 2.0, 0.0) * np.minimum(1.0, P / (0.5 * PET + 1.0)) * (snow < 30.0)
    gsum = growth.sum(axis=0)
    share = np.where(gsum > 0, growth / np.maximum(gsum, 1e-12), 0.0)
    # grazeable dry matter per season (no transfer between seasons, N13)
    seas = np.zeros((4, n))
    for m in range(12):
        seas[SEASON_OF_MONTH[m]] += forage * share[m]
    demand = AU_DM_KG_YR / 4.0
    au_seas = seas / demand
    wstate = water["state"]
    water_ok = np.zeros((4, n), dtype=bool)
    for m in range(12):
        water_ok[SEASON_OF_MONTH[m]] |= wstate[m] >= 1
    au_seas = np.where(water_ok, au_seas, 0.0)
    worst = au_seas.min(axis=0)
    best = au_seas.max(axis=0)
    km2 = np.maximum(hab["dry_share"] * ctx.hex_area_km2, 1e-9)
    return {
        "au_by_season": au_seas,
        "au_worst": worst,
        "au_best": best,
        "au_worst_per_km2": worst / km2,
        "au_best_per_km2": best / km2,
        "seasonal_mobility_gain": best - worst,
        "basis": "5.5 forage harvest cap by season (growth ~ warmth × moisture, snow-free); "
        "water = any fresh / conditional source in the season; no stock transfer",
    }


def domestication(ctx) -> dict:
    lay = ctx.bio.get("layers", {})
    if not lay:
        return {
            "opportunity": np.full(ctx.n, np.nan),
            "status": "missing",
            "basis": "biosphere 5.5 not computed for this world",
        }
    s = np.asarray(lay.get("wild_precursor_score", np.zeros(ctx.n)), dtype=np.float64)
    return {
        "opportunity": s,
        "status": "scenario_proxy",
        "basis": "5.5 wild precursor score (functional group traits × presence); "
        "no species traits, no simulated domestication",
    }
