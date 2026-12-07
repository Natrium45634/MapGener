"""Metric semantics of the natural atlas (ATL-05): one value record, the catalogue and the
aggregation rules.

Every number the atlas publishes is a :func:`value` record ``{value, unit, statistic, status,
coverage, support_area_km2, valid_area_km2, method, ...}``. ``value`` is ``None`` (never NaN,
never a string with units) when nothing valid supports it; zero only when it was measured.
Aggregation follows the physical kind of the quantity (§5 table):

* extensive (area, volume, mass, stock): sums of disjoint contributions;
* intensive (height, temperature, index): area-weighted mean / weighted quantiles over the
  valid support, with coverage = valid area / support area;
* depth per year (precipitation mm/yr): the spatial mean of the annual sum; a volume only as
  depth x area (``precip_volume_km3``), never a sum of mm over hexes;
* discharge: a value at one cross-section (outlet), never a sum of reaches;
* grade: mass of the component / mass of the material;
* categorical: area shares of the valid support, Shannon H and exp(H), never a mean of codes;
* direction: mean of vector components (circular resultant), never a mean of angles;
* probability: of one stated event and period, never summed across hexes or events.

The formulas are unit-tested on the fixture numbers of TZ §5.1 (A25-A39).
"""

from __future__ import annotations

import math

import numpy as np

STATUSES = ("known", "estimated", "partial", "unknown", "not_applicable", "invalid", "stale")
#: coverage below this is ``partial`` (the value is shown with its coverage)
FULL_COVERAGE = 0.999


def finite(x):
    """A JSON-safe number: ``None`` for NaN/Inf/None, a plain float/int otherwise (A39)."""
    if x is None:
        return None
    if isinstance(x, (bool, np.bool_)):
        return bool(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def value(
    v,
    unit: str,
    statistic: str = "value",
    *,
    status: str | None = None,
    coverage=None,
    support_area_km2=None,
    valid_area_km2=None,
    method: str = "",
    period: str | None = None,
    reason: str | None = None,
    **extra,
) -> dict:
    """One metric value record. The status is derived when not given: ``invalid`` for a
    non-finite number, ``unknown`` without a value, ``partial`` below full coverage."""
    raw = v
    if isinstance(v, (list, tuple, np.ndarray)):
        vv = [finite(x) for x in np.asarray(v, dtype=np.float64).ravel().tolist()]
        bad = any(x is None for x in vv) and not all(x is None for x in vv)
        v = vv if any(x is not None for x in vv) else None
    else:
        vv = finite(v)
        bad = vv is None and raw is not None and not isinstance(raw, str)
        v = vv
    cov = finite(coverage)
    if status is None:
        if bad and v is None:
            status = "invalid"
            reason = reason or "нечисловое значение (NaN/Inf) в источнике"
        elif v is None:
            status = "unknown"
        elif cov is not None and cov < FULL_COVERAGE:
            status = "partial"
        else:
            status = "known"
    out = {"value": v, "unit": unit, "statistic": statistic, "status": status}
    if cov is not None:
        out["coverage"] = round(cov, 6)
    if support_area_km2 is not None:
        out["support_area_km2"] = finite(support_area_km2)
    if valid_area_km2 is not None:
        out["valid_area_km2"] = finite(valid_area_km2)
    if method:
        out["method"] = method
    if period:
        out["period"] = period
    if reason:
        out["reason"] = reason
    for k, x in extra.items():
        out[k] = x
    return out


def not_applicable(unit: str = "", reason: str = "") -> dict:
    return value(None, unit, status="not_applicable", reason=reason or None)


# -- elementary rules (§5.1) -----------------------------------------------------------------
def weighted_mean(x, w):
    """Mean over the valid support: sum(w x) / sum(w); ``None`` when no weight."""
    x = np.asarray(x, np.float64)
    w = np.asarray(w, np.float64)
    ok = np.isfinite(x) & (w > 0)
    sw = float(w[ok].sum())
    return float((w[ok] * x[ok]).sum() / sw) if sw > 0 else None


def weighted_quantile(x, w, q):
    """Quantile of the weighted CDF (the lower value at the crossing, exact on fixtures)."""
    x = np.asarray(x, np.float64)
    w = np.asarray(w, np.float64)
    ok = np.isfinite(x) & (w > 0)
    if not ok.any():
        return None
    xs, ws = x[ok], w[ok]
    o = np.argsort(xs, kind="stable")
    xs, cw = xs[o], np.cumsum(ws[o])
    k = int(np.searchsorted(cw, q * cw[-1] - 1e-12 * cw[-1], side="left"))
    return float(xs[min(k, xs.size - 1)])


def area_of(cell_area_km2, fraction=None, valid=None):
    """A_R = sum A_i f_i (fraction of the cell inside the feature/support)."""
    a = np.asarray(cell_area_km2, np.float64)
    f = np.ones_like(a) if fraction is None else np.asarray(fraction, np.float64)
    v = np.ones_like(a, bool) if valid is None else np.asarray(valid, bool)
    return float((a * f * v).sum())


def parent_mean(means, areas):
    """Mean of a parent from the children's (mean, area): unknown children reduce coverage,
    they are not zeros (A26). Returns ``(mean, coverage)``."""
    m = np.array([np.nan if v is None else v for v in means], np.float64)
    a = np.asarray(areas, np.float64)
    ok = np.isfinite(m) & (a > 0)
    tot = float(a.sum())
    if not ok.any() or tot <= 0:
        return None, 0.0 if tot > 0 else None
    return float((m[ok] * a[ok]).sum() / a[ok].sum()), float(a[ok].sum() / tot)


def depth_volume_km3(depth_mm, area_km2):
    """volume_km3 = depth_mm x area_km2 x 1e-6 (precipitation volume, not available water)."""
    if depth_mm is None or area_km2 is None:
        return None
    return float(depth_mm) * float(area_km2) * 1e-6


def discharge_volume_km3_yr(q_m3s, days: float = 365.0):
    """Annual volume of a constant discharge over the stated calendar length."""
    if q_m3s is None:
        return None
    return float(q_m3s) * days * 86400.0 / 1e9


def local_inflow(q_upstream, q_downstream):
    """Local gain between two cross-sections of one channel (never their sum, A29)."""
    if q_upstream is None or q_downstream is None:
        return None
    return float(q_downstream) - float(q_upstream)


def contained_mass(lots):
    """``lots``: iterable of (ore_t, grade_fraction). Returns (contained_t, grade) where grade
    is the mass ratio, not the mean of lot grades (A30)."""
    ore = sum(float(t) for t, _g in lots)
    cont = sum(float(t) * float(g) for t, g in lots)
    return cont, (cont / ore if ore > 0 else None)


def stock_mt(density_kg_m2, area_km2):
    """Stock of a density over an area: kg/m2 x km2 x 1e6 m2/km2 -> Mt (1e9 kg)."""
    if density_kg_m2 is None or area_km2 is None:
        return None
    return float(density_kg_m2) * float(area_km2) * 1e6 / 1e9


def poisson_probability(rate_per_yr, years):
    """P(at least one event) of a stationary Poisson process; a conditional model value."""
    return 1.0 - math.exp(-float(rate_per_yr) * float(years))


def shannon(shares):
    """(H, exp H) of area shares of categories (only positive shares count, normalised)."""
    p = np.asarray([s for s in shares if s and s > 0], np.float64)
    if p.size == 0:
        return None, None
    p = p / p.sum()
    h = float(-(p * np.log(p)).sum())
    return h, float(math.exp(h))


def circular_mean_deg(angles_deg, weights=None):
    """Direction of the resultant of unit vectors (359 and 1 -> 0) and its length R."""
    a = np.radians(np.asarray(angles_deg, np.float64))
    w = np.ones_like(a) if weights is None else np.asarray(weights, np.float64)
    s, c = float((w * np.sin(a)).sum()), float((w * np.cos(a)).sum())
    r = math.hypot(s, c) / max(float(w.sum()), 1e-12)
    return (math.degrees(math.atan2(s, c)) % 360.0, r)


def overlap_bounds(fa, fb):
    """Per-cell bounds of the joint fraction of two sub-cell supports whose placement is
    unknown: [max(0, fa + fb - 1), min(fa, fb)] (A24), never fa x fb as exact."""
    fa = np.asarray(fa, np.float64)
    fb = np.asarray(fb, np.float64)
    return np.maximum(0.0, fa + fb - 1.0), np.minimum(fa, fb)


# -- grouped kernels over a membership array (O(N) per field) ------------------------------
def grouped_sum(lab, w, k):
    ok = lab >= 0
    return np.bincount(lab[ok], weights=np.asarray(w, np.float64)[ok], minlength=k)[:k]


def grouped_mean(lab, x, w, k):
    """(mean, valid weight) per group; NaN values leave the support of the mean."""
    x = np.asarray(x, np.float64)
    w = np.asarray(w, np.float64)
    ok = (lab >= 0) & np.isfinite(x) & (w > 0)
    sw = np.bincount(lab[ok], weights=w[ok], minlength=k)[:k]
    sx = np.bincount(lab[ok], weights=w[ok] * x[ok], minlength=k)[:k]
    with np.errstate(invalid="ignore", divide="ignore"):
        m = np.where(sw > 0, sx / np.where(sw > 0, sw, 1.0), np.nan)
    return m, sw


def grouped_quantiles(lab, x, w, k, qs):
    """Weighted quantiles per group from one sort (lexsort by group, value)."""
    x = np.asarray(x, np.float64)
    w = np.asarray(w, np.float64)
    ok = (lab >= 0) & np.isfinite(x) & (w > 0)
    out = np.full((k, len(qs)), np.nan)
    if not ok.any():
        return out
    g, xv, wv = lab[ok], x[ok], w[ok]
    o = np.lexsort((xv, g))
    g, xv, wv = g[o], xv[o], wv[o]
    cw = np.cumsum(wv)
    starts = np.flatnonzero(np.r_[True, g[1:] != g[:-1]])
    ends = np.r_[starts[1:], g.size]
    base = np.where(starts > 0, cw[np.maximum(starts - 1, 0)], 0.0)
    base[0] = 0.0
    tot = cw[ends - 1] - base
    for j, q in enumerate(qs):
        tgt = base + q * tot - 1e-12 * np.maximum(tot, 1e-300)
        pos = np.searchsorted(cw, tgt, side="left")
        pos = np.clip(pos, starts, ends - 1)
        out[g[starts], j] = xv[pos]
    # min / max are exact extremes of the valid support
    return out


def grouped_minmax(lab, x, k):
    x = np.asarray(x, np.float64)
    ok = (lab >= 0) & np.isfinite(x)
    lo = np.full(k, np.inf)
    hi = np.full(k, -np.inf)
    np.minimum.at(lo, lab[ok], x[ok])
    np.maximum.at(hi, lab[ok], x[ok])
    return np.where(np.isfinite(lo), lo, np.nan), np.where(np.isfinite(hi), hi, np.nan)


def grouped_categories(lab, cat, w, k, n_cat):
    """(k, n_cat) area per category and group (valid categories >= 0 only)."""
    cat = np.asarray(cat).astype(np.int64)
    w = np.asarray(w, np.float64)
    ok = (lab >= 0) & (cat >= 0) & (cat < n_cat) & (w > 0)
    flat = lab[ok] * n_cat + cat[ok]
    return np.bincount(flat, weights=w[ok], minlength=k * n_cat)[: k * n_cat].reshape(k, n_cat)


# -- catalogue (ATL-05 MetricRegistry) -------------------------------------------------------
def _m(mid, ru, unit, kind, support, source, aggregation, kinds="polygon", note=""):
    return {
        "id": mid,
        "label_ru": ru,
        "unit": unit,
        "value_type": kind,
        "support": support,
        "source": source,
        "aggregation": aggregation,
        "applies_to": kinds,
        "note": note,
    }


CATALOG = [
    _m("cell_count", "число гексов", "1", "count", "membership", "scheme", "count"),
    _m(
        "area_km2",
        "площадь (вся)",
        "km2",
        "extensive",
        "membership",
        "layout.hex_area_km2",
        "sum A_i over member hexes",
    ),
    _m(
        "dry_land_area_km2",
        "площадь суши",
        "km2",
        "extensive",
        "dry_land",
        "topo.topo_dry_fraction",
        "sum A_i f_dry",
    ),
    _m(
        "inland_water_area_km2",
        "площадь внутренних вод",
        "km2",
        "extensive",
        "inland_water",
        "topo.topo_lake_fraction",
        "sum A_i f_lake",
    ),
    _m(
        "ocean_area_km2",
        "площадь моря",
        "km2",
        "extensive",
        "ocean",
        "topo.topo_ocean_fraction",
        "sum A_i f_ocean",
    ),
    _m(
        "ice_covered_land_km2",
        "суша подо льдом (подмножество суши)",
        "km2",
        "extensive",
        "dry_land",
        "biomes.glacier_fraction",
        "sum A_i f_dry g_i",
        note="ледник на грунте — подмножество площади суши, не прибавляется к ней",
    ),
    _m(
        "elevation_m",
        "высота над уровнем моря",
        "m",
        "intensive",
        "land",
        "hydro.elevation_m",
        "weighted mean / weighted quantiles",
    ),
    _m(
        "water_depth_m",
        "глубина",
        "m",
        "intensive",
        "water",
        "hydro.water_depth_m",
        "weighted mean / quantiles, positive down",
    ),
    _m(
        "temperature_c",
        "средняя годовая температура",
        "degC",
        "intensive",
        "all",
        "env.monthly.temperature_monthly_c",
        "weighted mean of the 12-month mean",
    ),
    _m(
        "temperature_monthly_c",
        "температура по месяцам",
        "degC",
        "intensive",
        "all",
        "env.monthly.temperature_monthly_c",
        "weighted mean per model month",
    ),
    _m(
        "precip_mm_yr",
        "осадки за год (слой)",
        "mm/yr",
        "intensive",
        "all",
        "env.monthly.precip_monthly_mm",
        "spatial weighted mean of the annual sum",
    ),
    _m(
        "precip_monthly_mm",
        "осадки по месяцам",
        "mm/month",
        "intensive",
        "all",
        "env.monthly.precip_monthly_mm",
        "weighted mean per model month",
    ),
    _m(
        "precip_volume_km3_yr",
        "объём осадков",
        "km3/yr",
        "extensive",
        "all",
        "precip_mm_yr x area",
        "depth_mm x area_km2 x 1e-6",
        note="объём осадков, не объём доступной воды",
    ),
    _m(
        "pet_mm_yr",
        "потенциальное испарение",
        "mm/yr",
        "intensive",
        "land",
        "env.monthly.pet_monthly_mm",
        "spatial weighted mean of the annual sum",
    ),
    _m(
        "runoff_mm_yr",
        "сток (слой)",
        "mm/yr",
        "intensive",
        "land",
        "env.monthly.runoff_monthly_mm",
        "spatial weighted mean of the annual sum",
    ),
    _m(
        "runoff_volume_km3_yr",
        "объём местного стока",
        "km3/yr",
        "extensive",
        "land",
        "runoff_mm_yr x area",
        "depth_mm x area_km2 x 1e-6",
        note="генерируемый на территории сток, без транзитного притока",
    ),
    _m(
        "aridity_index",
        "индекс увлажнения P/PET",
        "1",
        "ratio",
        "land",
        "precip / pet",
        "ratio of area sums; PET = 0 -> not applicable",
    ),
    _m(
        "soil_fertility",
        "потенциальное плодородие почв",
        "1",
        "intensive",
        "soil",
        "resources.soil_fertility_potential",
        "weighted mean over the soil support",
    ),
    _m(
        "soil_ph",
        "pH почвы (верхний слой)",
        "pH",
        "distribution",
        "soil",
        "resources.soil_ph",
        "weighted quantiles only (no arithmetic mean of pH)",
    ),
    _m(
        "soc_stock_mt",
        "запас органического углерода почв",
        "Mt C",
        "extensive",
        "soil",
        "resources.soil_soc_kg_m2",
        "sum kg/m2 x A x 1e6 / 1e9 (profile total, layers not added)",
    ),
    _m(
        "biome_composition",
        "состав биомов",
        "share",
        "categorical",
        "land",
        "biomes.dominant_land_biome",
        "area shares of the valid support; H and exp(H)",
    ),
    _m(
        "koppen_composition",
        "климатические типы (Кёппен)",
        "share",
        "categorical",
        "land",
        "biomes.climate_zone_koppen",
        "area shares of the valid support",
    ),
    _m(
        "sst_c",
        "температура поверхности моря",
        "degC",
        "intensive",
        "ocean",
        "hydro.sea_surface_temperature_c",
        "weighted mean",
    ),
    _m(
        "sea_ice_months",
        "месяцев с морским льдом",
        "month",
        "intensive",
        "ocean",
        "biomes.sea_ice_potential_months",
        "weighted mean",
    ),
    _m(
        "wind_surface",
        "приземный ветер (результирующий)",
        "m/s",
        "vector",
        "all",
        "earth.wind_surface_u/v_seasonal_ms",
        "mean of components; speed mean separately",
    ),
    _m(
        "length_km",
        "длина главного русла",
        "km",
        "extensive",
        "line",
        "hydrography.rivers",
        "path length along the main stem",
        kinds="river",
    ),
    _m(
        "discharge_m3s",
        "расход в устье",
        "m3/s",
        "section",
        "line",
        "hydrography.rivers",
        "value at the outlet cross-section",
        kinds="river",
    ),
    _m(
        "discharge_volume_km3_yr",
        "годовой сток в устье",
        "km3/yr",
        "section",
        "line",
        "discharge_m3s",
        "Q x 365 d x 86400 s / 1e9 (model calendar)",
        kinds="river",
    ),
    _m(
        "catchment_area_km2",
        "площадь водосбора",
        "km2",
        "extensive",
        "basin",
        "hydrography.rivers / systems",
        "upstream area at the outlet",
        kinds="river,basin",
    ),
    _m(
        "contained_t",
        "содержание полезного компонента (in situ)",
        "t",
        "extensive",
        "body",
        "minerals.plan.estimates",
        "sum of lots per commodity; never across commodities",
        kinds="mineral_system,polygon",
        note="минерализованная масса без бортового содержания, не запасы",
    ),
    _m(
        "diversity_h",
        "разнообразие классов H",
        "nat",
        "index",
        "land",
        "biome_composition",
        "-sum p ln p",
        note="разнообразие классов, не число видов",
    ),
]
CATALOG_BY_ID = {m["id"]: m for m in CATALOG}
