"""VOL-01..03: volcano registry, ash-fall atlas and scenarios, soil effect of ash.

The registry is the v5.1 volcanism stage seen as separate objects: a *magmatic system*
(``volcano_id``, its province and reservoir) carries one *edifice* and its *vents*; a mantle
*hotspot* is an optional parent of the province, never a requirement - an arc volcano has
``hotspot_id = null`` and names its geological cause (``subduction_arc``, rift, ridge, ...).
No volcano is added here: every edifice comes from a source the volcanism stage derived.

Ash fall uses the existing eruption physics (``volcanism.styles``: style, tephra mass,
column height, duration from the magma and the vent environment) and a conservative
advection-settling-diffusion footprint: each grain class falls from the column with its
settling speed, drifts with the monthly wind at its height (atmosphere 5.4 ``windAt``) and
spreads by eddy diffusion; rain washes the finer classes out sooner (mass is moved, not
made). What leaves an open map is ``boundary_out``; the finest share stays airborne.

The *atlas* (climatology) sums all edifices and size classes:
``lambda_i(L) = sum_s lambda_s P(load_i >= L | s)`` with the eruption rate of each system
from the scheduler's intensity, the size distribution of its edifice and the twelve months
weighted by their length; ``P_T = 1 - exp(-lambda T)``. A *scenario* is conditional on the
eruption (``probability_basis = conditional_on_event``), never an eruption probability.
"""

from __future__ import annotations

import math
from dataclasses import fields as dc_fields

import numpy as np

from . import core

#: Grain classes of the falling tephra: (name, settling speed m/s, mass share).
#: The rest (``AIRBORNE_SHARE``) is very fine ash that stays aloft past the map.
GRAIN_CLASSES = (
    ("lapilli", 6.0, 0.22),
    ("coarse_ash", 1.5, 0.26),
    ("medium_ash", 0.45, 0.22),
    ("fine_ash", 0.12, 0.16),
    ("very_fine_ash", 0.035, 0.09),
)
AIRBORNE_SHARE = 0.05
#: Horizontal eddy diffusivity of the drifting cloud, m^2/s.
EDDY_DIFFUSIVITY = 3.0e3
#: Ash load thresholds of the atlas, kg/m^2 (1 kg/m^2 is about 1 mm of fresh ash).
ASH_THRESHOLDS = (1.0, 10.0, 100.0)
#: DRE volume classes of the atlas, m^3 (decades; bin centres at the geometric middle).
VOLUME_EDGES = (1e5, 1e6, 1e7, 1e8, 1e9, 1e10, 1e11, 1e12)
#: Kernel cut: a grain class adds nothing below this load (kg/m^2) to the atlas.
ATLAS_CUT_KG_M2 = 0.05
#: The atlas samples the winds of four representative months, each standing for its
#: season (weights are the season's days); a scenario uses the exact month.
SEASON_MONTHS = ((0, (11, 0, 1)), (3, (2, 3, 4)), (6, (5, 6, 7)), (9, (8, 9, 10)))
#: Size classes rarer than this (eruptions per year) add nothing visible in 100 years.
MIN_CLASS_RATE = 1.0e-6
#: Water depth above which an eruption has no air column (V04).
DEEP_VENT_M = 500.0
#: Mean fraction of K, P, Ca, Mg in ash by magma class (mass share of the tephra).
ASH_NUTRIENTS = {
    "basalt": {"K": 0.005, "P": 0.0012, "Ca": 0.075, "Mg": 0.045},
    "basaltic_andesite": {"K": 0.009, "P": 0.0011, "Ca": 0.060, "Mg": 0.030},
    "andesite": {"K": 0.014, "P": 0.0009, "Ca": 0.045, "Mg": 0.018},
    "dacite": {"K": 0.020, "P": 0.0007, "Ca": 0.030, "Mg": 0.010},
    "rhyolite": {"K": 0.032, "P": 0.0003, "Ca": 0.008, "Mg": 0.002},
}
STATUS_MAP = {
    "active_system": "active_capable",
    "dormant_system": "dormant",
    "uncertain": "uncertain",
    "extinct_system": "extinct_probable",
    "extinct": "extinct_probable",
}


# -- registry ---------------------------------------------------------------------------------
def _hotspot_id(province: dict | None):
    if not province or "hotspot" not in str(province.get("source_type", "")):
        return None
    note = str(province.get("note", ""))
    if note.startswith("hotspot "):
        return note.split()[1]
    return province.get("province_id")


def registry(project) -> list[dict]:
    """Edifices of the volcanism stage as hazard sources (hotspot optional, cause required)."""
    vol = getattr(project, "volcanism", None)
    if vol is None:
        return []
    prov = {p["province_id"]: p for p in vol.provinces}
    out = []
    for i, s in enumerate(vol.systems):
        p = prov.get(s["province_id"])
        mag = s.get("magma") or {}
        hx = s.get("hex")
        out.append(
            {
                "edifice_id": f"ED-{s['volcano_id'][2:]}",
                "index": i,
                "system_id": s["volcano_id"],
                "province_id": s["province_id"],
                "hotspot_id": _hotspot_id(p),
                "cause": s["source_type"],
                "vent_ids": [v.get("vent_id") for v in s.get("vents", [])],
                "x_km": float(s["x_km"]),
                "y_km": float(s["y_km"]),
                "hex": list(hx) if hx is not None else None,
                "type": s["edifice_type"],
                "magma_class": mag.get("magma_class"),
                "environment": s["environment"],
                "depth_m": float(s.get("depth_m", 0.0)),
                "ice_cover": float(s.get("ice_cover", 0.0)),
                "summit_elevation_m": float(s.get("summit_m", 0.0)),
                "footprint_km2": math.pi * float(s.get("radius_km", 10.0)) ** 2,
                "age_start_ma": float(s.get("formed_ma", 0.0)),
                "last_activity_ma": float(s.get("last_activity_ma", 0.0)),
                "last_eruption_age_yr": s.get("last_eruption_years_bp"),
                "current_status": STATUS_MAP.get(s["magmatic_status"], "uncertain"),
                "source_confidence": float(s.get("status_confidence", 0.5)),
                "in_window": bool(s.get("in_window", False)),
            }
        )
    return out


def _system_object(d: dict):
    """A ``VolcanoSystem`` rebuilt from its saved dict (for the eruption-style physics)."""
    from ..volcanism.magma import Magma, Reservoir
    from ..volcanism.systems import VolcanoSystem

    def build(cls, data):
        if not data:
            return None
        names = {f.name for f in dc_fields(cls)}
        return cls(**{k: v for k, v in data.items() if k in names})

    names = {f.name for f in dc_fields(VolcanoSystem)}
    kw = {k: v for k, v in d.items() if k in names and k not in ("magma", "reservoir")}
    if kw.get("hex") is not None:
        kw["hex"] = tuple(kw["hex"])
    s = VolcanoSystem(**kw)
    s.magma = build(Magma, d.get("magma"))
    s.reservoir = build(Reservoir, d.get("reservoir"))
    return s


def eruption_rate(system, params) -> float:
    """Eruptions per year of the system now (scheduler intensity at the reservoir fill)."""
    from ..volcanism.scheduler import intensity, pressure_factor

    lam = intensity(system, params)
    if lam <= 0 or system.reservoir is None:
        return 0.0
    return lam * pressure_factor(system.reservoir.pressure_proxy)


def volume_class_probs(system) -> list[tuple[float, float]]:
    """(DRE m^3 at the bin centre, probability) of an eruption of the system per decade
    bin, from the truncated Pareto of its edifice (scheduler's ``VOLUME``)."""
    from ..volcanism.scheduler import RIDGE_VOLUME, VOLUME

    vmin, vmax, b = VOLUME.get(system.edifice_type, (1e5, 1e10, 0.8))
    if system.source_type == "mid_ocean_ridge":
        vmin, vmax, b = RIDGE_VOLUME
    if system.supereruption_eligible:
        vmax = max(vmax, 1e12)

    def cdf(v):
        v = min(max(v, vmin), vmax)
        p = 1.0 - (v / vmin) ** (-b)
        return 1.0 if v >= vmax else p

    out = []
    for lo, hi in zip(VOLUME_EDGES[:-1], VOLUME_EDGES[1:], strict=True):
        p = cdf(hi) - cdf(lo)
        if hi >= vmax > lo:
            p += 1.0 - cdf(vmax - 1e-9) if vmax < VOLUME_EDGES[-1] else 0.0
        if p > 1e-9:
            mid = math.sqrt(max(lo, vmin) * min(hi, vmax))
            out.append((mid, p))
    tot = sum(p for _v, p in out)
    return [(v, p / tot) for v, p in out] if tot > 0 else []


def eruption_products(system, dre_m3: float, n_styles: int = 4) -> dict:
    """Mean tephra mass, column height and duration of an eruption of ``dre_m3``, over
    ``n_styles`` fixed style draws of the system (the v5.1 style model)."""
    from ..volcanism.hazards import PDC_SHARE, RHO_PDC_DEPOSIT
    from ..volcanism.styles import choose_style, partition

    teph = col = dur = lava = magma = bulk = 0.0
    lava_n = pdc_n = 0
    pdc_vol = pdc_hc = 0.0
    phases_seen = []
    for k in range(n_styles):
        phases, _c = choose_style(system, dre_m3, f"hazard|{system.volcano_id}|{dre_m3:.3e}|{k}")
        pr = partition(system, dre_m3, phases, 30.0)
        teph += pr["tephra_mass_kg"]
        col += pr["plume_height_m"]
        dur += pr["duration_s"]
        magma += pr["magma_mass_kg"]
        bulk += pr["tephra_bulk_volume_m3"]
        if pr["lava_volume_m3"] > 1e4:
            lava_n += 1
            lava += pr["lava_volume_m3"]
        if pr["pdc"]:
            share = max((PDC_SHARE.get(ph, 0.0) for ph in phases), default=0.0)
            v = pr["tephra_mass_kg"] * share / RHO_PDC_DEPOSIT
            if v > 1e4:
                pdc_n += 1
                pdc_vol += v
                dome = "dome_growth_collapse" in phases
                pdc_hc += 600.0 if dome else min(3000.0, 0.15 * pr["plume_height_m"] + 300.0)
        phases_seen.append(phases[0])
    n = float(n_styles)
    return {
        "tephra_mass_kg": teph / n,
        "plume_height_m": col / n,
        "duration_s": dur / n,
        "styles": phases_seen,
        "magma_mass_kg": magma / n,
        "tephra_bulk_volume_m3": bulk / n,
        # lava and currents: share of the style draws that make them, mean size when made
        "lava_share": lava_n / n,
        "lava_volume_m3": lava / max(lava_n, 1),
        "pdc_share": pdc_n / n,
        "pdc_volume_m3": pdc_vol / max(pdc_n, 1),
        "pdc_collapse_m": pdc_hc / max(pdc_n, 1),
    }


# -- footprint ---------------------------------------------------------------------------------
def ash_footprint(
    layout,
    x_km,
    y_km,
    tephra_kg,
    column_m,
    wind_e,
    wind_n,
    rain_mm_day=0.0,
    *,
    wrap=False,
    cut_kg_m2=0.0,
    classes=GRAIN_CLASSES,
):
    """Ash load (kg on each hex, flat float64) of one eruption and its mass ledger.

    Each grain class falls from about 0.75 of the column height in ``h / w_s`` seconds
    (shortened by wash-out ``1 / (1 + Lambda t)`` in rain), drifts ``U t`` downwind and
    spreads as a Gaussian of ``sigma^2 = sigma_0^2 + 2 K t``; ``sigma_0`` grows with the
    column (umbrella cloud). ``wind_*`` may be per class (lower classes see lower winds).
    """
    n = layout.width * layout.height
    out = np.zeros(n, dtype=np.float64)
    led = core.Ledger("tephra", emitted_kg=float(tephra_kg))
    if tephra_kg <= 0:
        led.emitted_kg = 0.0
        return out, led
    if column_m <= 0:
        # effusive: spatter and cinders fall around the vent, no plume to carry them
        idx, w, outside = core.gaussian_kernel(layout, x_km, y_km, 1.0, wrap=wrap)
        np.add.at(out, idx, tephra_kg * w)
        led.land_kg = float(out.sum())
        led.boundary_out_kg = tephra_kg - led.land_kg
        return out, led
    h = 0.75 * float(column_m)
    sigma0 = max(1.0, 2.5 * column_m / 1000.0)  # km
    lam = 1.0e-4 * max(float(rain_mm_day) / 24.0, 0.0) ** 0.8  # wash-out rate, 1/s
    fell = 0.0
    for k, (_name, ws, share) in enumerate(classes):
        m = tephra_kg * share
        fell += m
        t = h / ws
        t_eff = t / (1.0 + lam * t * (1.0 if ws < 1.0 else 0.0))
        ue = float(np.atleast_1d(wind_e)[min(k, np.size(wind_e) - 1)])
        un = float(np.atleast_1d(wind_n)[min(k, np.size(wind_n) - 1)])
        cx = x_km + ue * t_eff / 1000.0
        cy = y_km - un * t_eff / 1000.0  # map y grows southward
        sig = math.sqrt(sigma0**2 + 2.0 * EDDY_DIFFUSIVITY * t_eff / 1e6)
        radius = None
        if cut_kg_m2 > 0:
            peak = m / (2.0 * math.pi * (sig * 1e3) ** 2)
            if peak < cut_kg_m2:
                led.truncated_kg += m  # below the atlas cut: not placed on the map
                continue
            radius = sig * math.sqrt(2.0 * math.log(peak / cut_kg_m2))
        idx, w, outside = core.gaussian_kernel(layout, cx, cy, sig, wrap=wrap, radius_km=radius)
        np.add.at(out, idx, m * w)
        led.boundary_out_kg += m * outside
    rest = tephra_kg - fell
    led.airborne_kg += rest
    deposited = out.sum()
    # land / water split is made by the caller (it knows the ocean); keep all as land here
    led.land_kg = deposited
    led.boundary_out_kg = max(0.0, led.emitted_kg - deposited - led.airborne_kg - led.truncated_kg)
    return out, led


def split_land_water(led: core.Ledger, deposit_kg: np.ndarray, water_flat: np.ndarray):
    led.water_kg = float(deposit_kg[water_flat].sum())
    led.land_kg = float(deposit_kg.sum()) - led.water_kg


def vent_winds(project, x_km, y_km, column_m, month):
    """Wind (east, north) per grain class at the vent for ``month``: the coarse classes
    fall from the column through the lower troposphere, the fine ones drift at the
    column's mean height. Returns (u, v, quality)."""
    atm = getattr(project, "atmosphere", None)
    heights = [max(500.0, 0.75 * column_m * f) for f in (0.35, 0.5, 0.6, 0.7, 0.75)]
    if atm is not None and getattr(atm, "grid_fields", None):
        from ..pipeline_v54 import wind_at_world

        xs = np.full(len(heights), float(x_km))
        ys = np.full(len(heights), float(y_km))
        u, v, _q = wind_at_world(atm, xs, ys, int(month), altitude_m=np.array(heights))
        return np.asarray(u, dtype=np.float64), np.asarray(v, dtype=np.float64), "atmosphere_5_4"
    hyd = getattr(project, "hydro", None)
    if hyd is not None and "wind_u_ms" in hyd.layers:
        c, r = project.layout.world_to_offset(x_km, y_km)
        c = int(np.clip(c, 0, project.layout.width - 1))
        r = int(np.clip(r, 0, project.layout.height - 1))
        u0 = float(hyd.layers["wind_u_ms"][r, c])
        v0 = float(hyd.layers["wind_v_ms"][r, c])
        # the wind strengthens with height (thermal wind): a fixed factor, a proxy
        f = np.array([1.5, 2.0, 2.4, 2.8, 3.0])
        return u0 * f, v0 * f, "surface_wind_scaled_proxy"
    return np.zeros(5), np.zeros(5), "no_wind"


def vent_rain_mm_day(project, x_km, y_km, month) -> float:
    env = getattr(project, "env", None)
    if env is None or "precip_monthly_mm" not in env.monthly:
        return 0.0
    c, r = project.layout.world_to_offset(x_km, y_km)
    c = int(np.clip(c, 0, project.layout.width - 1))
    r = int(np.clip(r, 0, project.layout.height - 1))
    p = float(np.nan_to_num(env.monthly["precip_monthly_mm"][int(month), r, c]))
    return p / 30.4


# -- atlas -------------------------------------------------------------------------------------
def month_weights(project) -> np.ndarray:
    days = None
    atm = getattr(project, "atmosphere", None)
    if atm is not None and getattr(atm, "grid", None):
        days = atm.grid.get("month_days")
    if not days:
        days = [31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    d = np.asarray(days, dtype=np.float64)
    return d / d.sum()


def ash_atlas(project, sources: list[dict] | None = None, report=None) -> dict:
    """Climatological ash-fall atlas of every eruptible edifice (or of ``sources``)."""
    rep = report or (lambda f: None)
    lay = project.layout
    n = lay.width * lay.height
    shape = (lay.height, lay.width)
    vol = getattr(project, "volcanism", None)
    K = len(ASH_THRESHOLDS)
    rate = np.zeros((K, n))
    expected = np.zeros(n)
    by_source_rate = np.zeros(n)  # rate of the >= 1 kg/m^2 level of the leading source
    dominant = np.full(n, -1, dtype=np.int32)
    led_total = core.Ledger("tephra_expected_per_year")
    src_info = []
    if vol is None:
        return {"available": False, "reason": "volcanism (v5.1) not computed"}
    params = project.config.volcanism
    wrap = core.wraps_east_west(project)
    water = ~project.hydro.layers["land_mask"].astype(bool).ravel()
    mw = month_weights(project)
    reg = registry(project) if sources is None else sources
    by_sys = {s["volcano_id"]: s for s in vol.systems}
    for i, ed in enumerate(reg):
        rep(i / max(len(reg), 1))
        sd = by_sys.get(ed["system_id"])
        if sd is None:
            continue
        system = _system_object(sd)
        lam = eruption_rate(system, params)
        entry = {
            "edifice_id": ed["edifice_id"],
            "rate_per_yr": lam,
            "ash_capable": ed["environment"] != "deep_submarine" and ed["depth_m"] < DEEP_VENT_M,
        }
        src_info.append(entry)
        if lam <= 0 or not entry["ash_capable"] or system.magma is None:
            continue
        src_rate = np.zeros(n)
        for dre, p in volume_class_probs(system):
            pr = eruption_products(system, dre)
            if pr["tephra_mass_kg"] <= 0 or pr["plume_height_m"] <= 0:
                continue
            if lam * p < MIN_CLASS_RATE:
                continue
            for m, wm in SEASON_MONTHS:
                u, v, _q = vent_winds(project, ed["x_km"], ed["y_km"], pr["plume_height_m"], m)
                rain = vent_rain_mm_day(project, ed["x_km"], ed["y_km"], m)
                dep, led = ash_footprint(
                    lay,
                    ed["x_km"],
                    ed["y_km"],
                    pr["tephra_mass_kg"],
                    pr["plume_height_m"],
                    u,
                    v,
                    rain,
                    wrap=wrap,
                    cut_kg_m2=ATLAS_CUT_KG_M2,
                )
                w = lam * p * float(mw[list(wm)].sum())
                load = dep / (lay.hex_area_km2 * 1e6)
                hit = np.nonzero(load >= ASH_THRESHOLDS[0])[0]
                if hit.size:
                    for k, thr in enumerate(ASH_THRESHOLDS):
                        sel = hit[load[hit] >= thr]
                        rate[k, sel] += w
                    src_rate[hit] += w
                nz = np.nonzero(dep)[0]
                expected[nz] += w * load[nz]
                split_land_water(led, dep, water)
                for attr in core.Ledger.FIELDS:
                    setattr(led_total, attr, getattr(led_total, attr) + w * getattr(led, attr))
        better = src_rate > by_source_rate
        dominant[better] = i
        by_source_rate = np.maximum(by_source_rate, src_rate)
    rep(1.0)
    return {
        "available": True,
        "thresholds_kg_m2": ASH_THRESHOLDS,
        "exceedance_rate": rate.reshape((K,) + shape).astype(np.float32),
        "expected_kg_m2_yr": expected.reshape(shape).astype(np.float32),
        "dominant_source": dominant.reshape(shape),
        "sources": src_info,
        "ledger_per_year": led_total.to_dict(),
        "cut_kg_m2": ATLAS_CUT_KG_M2,
    }


def ash_scenario(project, edifice: dict, dre_m3: float, month: int) -> dict:
    """Ash load of one eruption of ``dre_m3`` (DRE) at ``edifice`` in ``month``,
    conditional on the eruption happening; full mass ledger (no atlas cut)."""
    lay = project.layout
    shape = (lay.height, lay.width)
    vol = project.volcanism
    sd = next(s for s in vol.systems if s["volcano_id"] == edifice["system_id"])
    system = _system_object(sd)
    pr = eruption_products(system, dre_m3)
    if edifice["environment"] == "deep_submarine" or edifice["depth_m"] >= DEEP_VENT_M:
        pr = dict(pr, tephra_mass_kg=0.0, plume_height_m=0.0)
    u, v, q = vent_winds(project, edifice["x_km"], edifice["y_km"], pr["plume_height_m"], month)
    rain = vent_rain_mm_day(project, edifice["x_km"], edifice["y_km"], month)
    dep, led = ash_footprint(
        lay,
        edifice["x_km"],
        edifice["y_km"],
        pr["tephra_mass_kg"],
        pr["plume_height_m"],
        u,
        v,
        rain,
        wrap=core.wraps_east_west(project),
    )
    water = ~project.hydro.layers["land_mask"].astype(bool).ravel()
    split_land_water(led, dep, water)
    load = dep / (lay.hex_area_km2 * 1e6)
    return {
        "load_kg_m2": load.reshape(shape).astype(np.float32),
        "ledger": led.to_dict(),
        "products": pr,
        "wind_quality": q,
        "wind_ms": [float(np.hypot(a, b)) for a, b in zip(u, v, strict=True)],
        "month": int(month),
        "dre_m3": float(dre_m3),
        "edifice_id": edifice["edifice_id"],
        "probability_basis": "conditional_on_event",
    }


# -- lava, pyroclastic currents, lahars (VOL-02 4.3) ------------------------------------------
LAVA_THICKNESS_M = 5.0  # mean thickness of a flow field [A]
LAVA_WIDTH_KM = 1.0  # width of a single flow lobe [A]
LAHAR_MIN_M3 = 1.0e5


def lava_path(layout, recv, ocean, start: int, length_km: float) -> list[int]:
    """Hexes a lava flow of ``length_km`` covers going down the steepest-descent receivers
    from the vent hex (the vent hex always; stops at the sea or a pit)."""
    out = [int(start)]
    q = int(start)
    run = 0.5 * layout.spacing_km
    while run < length_km:
        nxt = int(recv[q])
        if nxt < 0 or nxt == q or nxt in out or ocean[nxt]:
            break
        out.append(nxt)
        q = nxt
        run += layout.spacing_km
    return out


def lava_length_km(volume_m3: float, environment: str) -> float:
    """Runout of a lava flow field: the shorter of the cooling-limited length of v5.1
    (``1.6 sqrt(Q)``) and the length a ``5 m x 1 km`` lobe of that volume can have."""
    from ..volcanism.lava import cooling_length_km

    effusion = 30.0 * (max(volume_m3, 1.0) / 1e7) ** 0.5  # m^3/s, the v5.1 scaling
    area_len = volume_m3 / (LAVA_THICKNESS_M * LAVA_WIDTH_KM * 1e3) / 1e3
    return float(min(cooling_length_km(effusion, environment), area_len))


def pdc_reach_km(volume_m3: float, collapse_m: float) -> float:
    """Energy-line runout on flat ground (Malin & Sheridan; mobility of Hayashi & Self)."""
    from ..volcanism.hazards import energy_cone_reach_km

    return energy_cone_reach_km(volume_m3, collapse_m)


def lahar_volume(system, products: dict, ice_share: float, precip_mm_yr: float) -> float:
    """Lahar of one eruption: water (melt + one storm) AND loose tephra are both needed."""
    from ..volcanism.lahars import lahar_volume_m3, melt_water_kg
    from ..volcanism.units import RHO_WATER

    rad_m = max(float(system.radius_km), 2.0) * 1000.0
    area = math.pi * rad_m**2
    sediment = (
        0.25 * products["tephra_bulk_volume_m3"] + products["pdc_share"] * products["pdc_volume_m3"]
    )
    ice_kg = ice_share * area * 30.0 * RHO_WATER
    melt = melt_water_kg(products["magma_mass_kg"], system.magma.temperature_c, ice_kg)
    rain = 0.03 * min(1.0, max(precip_mm_yr, 0.0) / 800.0) * area
    return lahar_volume_m3(melt / RHO_WATER + rain, sediment)


def flow_atlas(project, report=None) -> dict:
    """Annual rates of lava inundation, pyroclastic currents and lahars on each hex.

    Every eruptible subaerial edifice, every volume class of its eruption law, the v5.1
    style mix: lava follows the drainage receivers for its runout; a current reaches the
    hexes under its energy line ``z_vent + H_c - mu d > z``; a lahar is routed by v5.1
    ``lahars.route`` (water and loose tephra both required). A hex counts as hit if any
    part of it is reached (``hex_statistic = any_part``); the expected share of the hex
    covered is kept apart (``*_affected_fraction``)."""
    from ..volcanism.lahars import route

    rep = report or (lambda f: None)
    vol = getattr(project, "volcanism", None)
    if vol is None:
        return {"available": False, "reason": "volcanism (v5.1) not computed"}
    lay = project.layout
    n = lay.width * lay.height
    shape = (lay.height, lay.width)
    H = project.hydro.layers
    z = np.nan_to_num(H["elevation_m"].astype(np.float64)).ravel()
    recv = np.asarray(H["flow_receiver"]).ravel()
    ocean = H["ocean_mask"].astype(bool).ravel()
    b = getattr(project, "biomes", None)
    glac = (
        np.nan_to_num(b.layers["glacier_fraction"].astype(np.float64)).ravel()
        if b is not None and "glacier_fraction" in b.layers
        else np.zeros(n)
    )
    pyr = np.nan_to_num(project.env.monthly["precip_monthly_mm"].astype(np.float64)).sum(axis=0)
    pyr = pyr.ravel()
    wrap = core.wraps_east_west(project)
    params = project.config.volcanism
    hex_area = lay.hex_area_km2
    rates = {k: np.zeros(n) for k in ("lava", "pdc", "lahar")}
    frac = {k: np.zeros(n) for k in ("lava", "pdc", "lahar")}
    events = []
    reg = registry(project)
    by_sys = {s["volcano_id"]: s for s in vol.systems}
    for i, ed in enumerate(reg):
        rep(i / max(len(reg), 1))
        sd = by_sys.get(ed["system_id"])
        if (
            sd is None
            or ed["depth_m"] > 0
            or ed["environment"] in ("deep_submarine", "shallow_submarine")
        ):
            continue
        system = _system_object(sd)
        if system.magma is None:
            continue
        lam = eruption_rate(system, params)
        if lam <= 0:
            continue
        c0, r0 = lay.world_to_offset(ed["x_km"], ed["y_km"])
        c0, r0 = int(c0) % lay.width if wrap else int(c0), int(r0)
        if not lay.inside(c0, r0):
            continue  # vent off the map: its flows are not on it either
        vent = r0 * lay.width + c0
        for dre, p in volume_class_probs(system):
            w = lam * p
            if w < MIN_CLASS_RATE:
                continue
            pr = eruption_products(system, dre)
            if pr["lava_share"] > 0:
                L = lava_length_km(pr["lava_volume_m3"], ed["environment"])
                path = lava_path(lay, recv, ocean, vent, L)
                rates["lava"][path] += w * pr["lava_share"]
                cover = pr["lava_volume_m3"] / LAVA_THICKNESS_M / 1e6  # km^2
                frac["lava"][path] += w * pr["lava_share"] * min(1.0, cover / len(path) / hex_area)
            if pr["pdc_share"] > 0:
                reach = pdc_reach_km(pr["pdc_volume_m3"], pr["pdc_collapse_m"])
                idx, d = core.hexes_within(lay, ed["x_km"], ed["y_km"], reach, wrap=wrap)
                mu = pr["pdc_collapse_m"] / max(reach * 1000.0, 1.0)
                z_v = max(ed["summit_elevation_m"], z[vent])
                hit = z_v + pr["pdc_collapse_m"] - mu * d * 1000.0 > np.maximum(z[idx], -50.0)
                hit |= idx == vent
                idx, d = idx[hit], d[hit]
                rates["pdc"][idx] += w * pr["pdc_share"]
                share = np.clip((reach - d) / lay.spacing_km + 0.5, 0.0, 1.0)
                share = np.minimum(share, math.pi * reach**2 / hex_area)
                frac["pdc"][idx] += w * pr["pdc_share"] * share
            parent = f"ER-{ed['edifice_id'][3:]}-{dre:.0e}"
            if w > 1e-4:
                events.append({
                    "event_id": parent,
                    "parent_event_id": None,
                    "type": "eruption_class",
                    "edifice_id": ed["edifice_id"],
                    "conditional_rate_per_yr": w,
                    "dre_volume_m3": dre,
                    "lava_volume_m3": pr["lava_volume_m3"],
                    "pdc_volume_m3": pr["pdc_volume_m3"],
                })  # fmt: skip
            lv = lahar_volume(system, pr, float(glac[vent]), float(pyr[vent]))
            if lv >= LAHAR_MIN_M3:
                rt = route(project, vent, lv)
                rates["lahar"][rt["hex_index"]] += w
                frac["lahar"][rt["hex_index"]] += w * rt["hex_fraction"]
                if w > 1e-4:
                    events.append({
                        "event_id": f"LH-{ed['edifice_id'][3:]}-{dre:.0e}",
                        "parent_event_id": parent,
                        "type": "lahar",
                        "edifice_id": ed["edifice_id"],
                        "conditional_rate_per_yr": w,
                        "volume_m3": lv,
                        "runout_hexes": rt["runout_hexes"],
                        "to_sea_or_lake_m3": rt["to_sea_or_lake_m3"],
                    })  # fmt: skip
    rep(1.0)
    out = {"available": True, "hex_statistic": "any_part", "cascade_events": events}
    for k in rates:
        out[f"{k}_rate_per_yr"] = rates[k].reshape(shape).astype(np.float32)
        # expected covered share of the hex per year (a rate of area, not a probability)
        out[f"{k}_affected_fraction_per_yr"] = frac[k].reshape(shape).astype(np.float32)
    return out


# -- soils (VOL-03) ----------------------------------------------------------------------------
def weathered_share(years, temp_c, precip_mm_yr):
    """Share of fresh glass weathered after ``years``: first order with a rate that grows
    with warmth (Q10 about 2) and water (capped at 1500 mm/yr). Never above one."""
    k = 0.004 * np.exp(0.069 * (np.asarray(temp_c, dtype=np.float64) - 15.0))
    k = k * np.clip(np.asarray(precip_mm_yr, dtype=np.float64) / 1500.0, 0.05, 1.0)
    return -np.expm1(-k * float(years))


def soil_effect(load_kg_m2, magma_class, temp_c, precip_mm_yr, years, soil_k_kg_m2=None):
    """Signed effect of an ash load on the soil after ``years``.

    Returns ``(k_input_kg_m2, k_released_kg_m2, burial_damage, delta)``: the potassium in
    the ash (all of it, never more - V14), the part released by weathering, the burial
    damage (thick ash smothers plants and seals the surface; recovers with time) and the
    signed delta in [-1, 1] (release relative to the soil stock minus the damage)."""
    load = np.asarray(load_kg_m2, dtype=np.float64)
    frac = ASH_NUTRIENTS.get(magma_class or "andesite", ASH_NUTRIENTS["andesite"])
    k_in = load * frac["K"]
    k_rel = k_in * weathered_share(years, temp_c, precip_mm_yr)
    # burial: > 100 kg/m^2 (~10 cm) kills most of the cover; recovers over ~decades
    recovery = np.exp(-float(years) / 25.0)
    damage = np.clip((load - 20.0) / 300.0, 0.0, 1.0) * recovery
    ref = 0.3 if soil_k_kg_m2 is None else np.maximum(soil_k_kg_m2, 0.05)
    gain = np.clip(k_rel / ref, 0.0, 1.0)
    return k_in, k_rel, damage, np.clip(gain - damage, -1.0, 1.0)
