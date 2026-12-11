"""Evidence predicates of verified meanings (TZ §7.2).

A verified meaning («Белые», «Глубокое», «Малая») may be used only when a predicate over the
feature's own data holds; the record keeps the field, the value, the threshold and the rule
version. Size-like predicates use percentiles of the same feature type in this world (TZ §4:
calibrated percentiles), physical ones use fixed thresholds. A missing value never counts
as zero: the predicate is then unavailable. Predicates without data in TSG (rock colour,
ores, wind) are listed in :data:`UNAVAILABLE` and never hold."""

from __future__ import annotations

import math

RULE_VERSION = "evidence/1"
RULE_VERSION_21 = "evidence/2"
#: Toponymy 2.1: physical volcanic meanings only for land objects; the volcano count of a sea
#: or an ocean is mostly submarine and says nothing about its water or shores (TZ 2.1 §7)
LAND_TYPES = ("continent", "island", "archipelago", "mountain_system", "region", "desert",
              "glacier")  # fmt: skip
#: share of an object's hexes under >= 1 cm of tephra for «Пепельный» (TZ 2.1 §7)
TEPHRA_MIN_FRAC = 0.05
TEPHRA_MIN_M = 0.01
UNAVAILABLE = {"red_rock", "bare_rock", "basalt", "clay", "iron_ore", "copper_ore", "gold_ore",
               "silver_ore", "coal", "windy", "calm", "sunny", "stormy", "forked", "arched",
               "ring", "narrow", "wide", "forest_dense", "green", "salty", "permafrost",
               "geothermal", "steep", "flat", "isolated"}  # fmt: skip

_BIOME_GROUPS = {
    "forest": ("лес", "тайга", "редколесье", "мёомбо"),
    "boreal": ("тайга", "бореальн", "северн"),
    "tropical": ("тропическ", "муссонн", "дождев", "экваториальн"),
    "grass": ("степь", "степи", "луг", "саванн", "прери", "пампа"),
    "desert": ("пустын",),
    "tundra": ("тундр",),
    "wet": ("болот", "топ", "мангр", "марш", "водно-болот"),
}


def _num(x):
    if x is None:
        return None
    try:
        v = float(x)
    except (TypeError, ValueError):
        return None
    return v if math.isfinite(v) else None


def biome_shares(comp: dict | None) -> dict:
    """Share of biome groups in a ``{biome name: share}`` composition."""
    out = {}
    if not comp:
        return out
    for g, keys in _BIOME_GROUPS.items():
        out[g] = sum(s for name, s in comp.items() if any(k in name.lower() for k in keys))
    return out


class Percentiles:
    """Per-type rank of a metric among the world's features of the same type."""

    def __init__(self, contexts):
        self.vals: dict = {}
        for c in contexts:
            for m in ("area_km2", "length_km", "elev_mean", "max_depth_m", "depth_m",
                      "discharge_m3s", "gradient", "precip_mm_yr"):  # fmt: skip
                v = _num(c["metrics"].get(m))
                if v is not None:
                    self.vals.setdefault((c["feature_type"], m), []).append(v)
        for k in self.vals:
            self.vals[k].sort()

    def rank(self, ftype, metric, v):
        arr = self.vals.get((ftype, metric))
        if not arr or len(arr) < 5 or v is None:
            return None  # too few objects of the type: no size class
        lo, hi = 0, len(arr)
        while lo < hi:
            mid = (lo + hi) // 2
            if arr[mid] < v:
                lo = mid + 1
            else:
                hi = mid
        return lo / (len(arr) - 1) if len(arr) > 1 else 0.5


def check(pred: str, ctx: dict, pct: Percentiles) -> dict | None:
    """Evidence record if predicate ``pred`` holds for the feature, else ``None``."""
    if pred in UNAVAILABLE:
        return None
    m = ctx["metrics"]
    ft = ctx["feature_type"]

    def ev(field, value, rule):
        return {"predicate": pred, "field": field, "value": value, "rule": rule,
                "rule_version": RULE_VERSION}  # fmt: skip

    def by_rank(metric, top=True, q=0.8):
        r = pct.rank(ft, metric, _num(m.get(metric)))
        if r is None:
            return None
        ok = r >= q if top else r <= 1 - q
        return ev(metric, _num(m.get(metric)), f"rank {'>=' if top else '<='} "
                  f"{q if top else round(1 - q, 2)} among {ft}") if ok else None  # fmt: skip

    size = "length_km" if ft in ("river", "tributary", "mountain_system") else "area_km2"
    if pred == "large":
        return by_rank(size, True)
    if pred == "small":
        return by_rank(size, False)
    if pred == "long":
        return (
            by_rank("length_km", True) if ft in ("river", "tributary", "mountain_system") else None
        )
    if pred == "high":
        r = by_rank("elev_mean", True)
        e = _num(m.get("elev_mean"))
        return r if r and e is not None and e > 800 else None
    if pred == "low":
        e = _num(m.get("elev_mean"))
        return (
            ev("elev_mean", e, "mean elevation < 200 m")
            if e is not None and e < 200 and ft in ("region", "desert")
            else None
        )
    if pred == "deep":
        d = _num(m.get("max_depth_m") if ft == "lake" else m.get("depth_m"))
        q = by_rank("max_depth_m" if ft == "lake" else "depth_m", True)
        return q if d is not None and q else None
    if pred == "shallow":
        return by_rank("max_depth_m" if ft == "lake" else "depth_m", False)
    if pred in ("snowy", "icy"):
        f = _num(m.get("ice_frac"))
        lim = 0.10 if pred == "snowy" else 0.35
        if f is not None and f >= lim:
            return ev("ice_frac", round(f, 3), f"ice-covered share of land >= {lim}")
        return None
    if pred == "cold":
        t = _num(m.get("temp_mean"))
        return (
            ev("temp_mean", round(t, 1), "mean temperature < -5 C")
            if t is not None and t < -5
            else None
        )
    if pred == "warm":
        t = _num(m.get("temp_mean"))
        return (
            ev("temp_mean", round(t, 1), "mean temperature > 22 C")
            if t is not None and t > 22
            else None
        )
    if pred == "dry":
        a = _num(m.get("aridity"))
        return ev("aridity", round(a, 3), "P/PET < 0.2") if a is not None and a < 0.2 else None
    if pred == "wet":
        a = _num(m.get("aridity"))
        return ev("aridity", round(a, 3), "P/PET > 1.5") if a is not None and a > 1.5 else None
    if pred == "rainy":
        return by_rank("precip_mm_yr", True, 0.85)
    if pred in ("forest", "boreal", "tropical", "grass", "sandy", "tundra"):
        b = m.get("biomes") or {}
        g = {"sandy": "desert"}.get(pred, pred)
        s = _num(b.get(g))
        lim = 0.45
        return (
            ev(f"biome:{g}", round(s, 3), f"share >= {lim}") if s is not None and s >= lim else None
        )
    if pred == "frozen_sea":
        s = _num(m.get("sea_ice_months"))
        return (
            ev("sea_ice_months", s, ">= 6 months of sea ice") if s is not None and s >= 6 else None
        )
    if pred == "tephra":
        if ft not in LAND_TYPES:
            return None
        f = _num(m.get("tephra_frac"))
        if f is None or f < TEPHRA_MIN_FRAC:
            return None
        return ev("tephra_frac", round(f, 4), f"share of hexes with tephra >= {TEPHRA_MIN_M} m "
                  f">= {TEPHRA_MIN_FRAC}")  # fmt: skip
    if pred == "volcanic" and ctx.get("_v21") and ft not in LAND_TYPES:
        return None
    if pred == "volcanic":
        n = _num(m.get("volcanoes"))
        return ev("volcanoes", n, ">= 1 volcano inside") if n is not None and n >= 1 else None
    if pred == "volcanic_active":
        y = _num(m.get("last_eruption_bp"))
        return (
            ev("last_eruption_bp", y, "eruption < 10 ka") if y is not None and y < 10000 else None
        )
    if pred == "swift":
        return by_rank("gradient", True, 0.85)
    if pred == "slow":
        return by_rank("gradient", False, 0.85)
    if pred == "many":
        n = _num(m.get("n_members"))
        return ev("n_members", n, ">= 3 members") if n is not None and n >= 3 else None
    return None


#: units and aggregation of evidence fields (TZ 2.1 §7 evidence_record)
_UNIT = {"area_km2": "km2", "length_km": "km", "elev_mean": "m", "max_depth_m": "m",
         "depth_m": "m", "discharge_m3s": "m3/s", "gradient": "m/km", "precip_mm_yr": "mm/yr",
         "temp_mean": "C", "aridity": "P/PET", "ice_frac": "fraction", "tephra_frac": "fraction",
         "sea_ice_months": "months", "volcanoes": "count", "n_members": "count",
         "last_eruption_bp": "years BP"}  # fmt: skip


def record(ev: dict, ctx: dict) -> dict:
    """``evidence_record`` of Toponymy 2.1 (``semantic_id`` is set by the caller's meaning;
    the v1 keys stay for old readers)."""
    field = str(ev.get("field", ""))
    rule = str(ev.get("rule", ""))
    if rule.startswith("rank"):
        agg = "percentile rank among features of the type in this world"
    elif field.startswith("biome:") or field.endswith("_frac"):
        agg = "share of the feature's hexes"
    elif _UNIT.get(field) == "count":
        agg = "count over the feature"
    else:
        agg = "feature mean (atlas metric)"
    cov = (ctx.get("metrics") or {}).get("tephra_cells") if field == "tephra_frac" else None
    return {
        "semantic_id": ev.get("semantic_id"),
        "predicate": ev.get("predicate"),
        "source_field": field,
        "feature_id": ctx["feature_id"],
        "aggregation": agg,
        "value": ev.get("value"),
        "unit": "fraction" if field.startswith("biome:") else _UNIT.get(field),
        "threshold": rule,
        "coverage": cov,
        "result": True,
        "rule_version": RULE_VERSION_21,
        "reason": rule,
    }
