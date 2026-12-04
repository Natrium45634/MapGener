"""The catalogue of natural wonders and geographic records (TZ 6.1.3 §2-§4).

``build(project)`` is read-only: it runs the detectors on the finished world, ranks every
record metric of every type separately (competition rank, exact ties share the rank), gives
the midrank percentile only for N ≥ 20 [К], estimates rarity with an explicit denominator,
names the features through the toponymy service (legacy and 6.1.2 names kept) and lists
every registry type with an honest status:

* ``detected`` / ``none_found`` - the owner data exist and were searched;
* ``unknown`` - a required input is absent (never «none found»);
* ``potential`` - only the conditions are known (hidden by default, not a wonder);
* ``blocked`` - a local-generation type (P1) without calibration (``calibration_required``)
  or without its upstream prerequisites: nothing is drawn in its place.
"""

from __future__ import annotations

import json
from functools import lru_cache
from importlib import resources

import numpy as np

from . import geom
from .detect import ACTUAL, POTENTIAL, World, detect_all

CATALOG_VERSION = "wonders/v6.1.3"
#: minimum sample for a percentile [К] (W30)
MIN_PERCENTILE_N = 20
#: displayed by default: rank ≤ this for some metric, or percentile ≥ DISPLAY_P [К]
DISPLAY_RANK = 3
DISPLAY_P = 0.99

CATEGORY_RU = {
    "records": "Рекорды",
    "relief": "Рельеф",
    "karst": "Карст",
    "volcanic": "Вулканы и тепло",
    "water": "Вода",
    "ice": "Лёд",
    "aeolian": "Пески и ветер",
    "coast": "Берега",
    "marine": "Морское дно",
    "bio": "Живая природа",
    "geology": "Геология",
}
TYPE_RU = {
    "summit": "вершина",
    "mountain_massif": "горная система",
    "plateau": "плато",
    "below_sea_basin": "впадина ниже уровня моря",
    "sandstone_pillars": "столбчатые горы",
    "river_canyon": "каньон",
    "karst_towers": "карстовые башни",
    "karst_pinnacles": "карстовые иглы",
    "karst_doline": "карстовая воронка",
    "polje": "польё",
    "cave": "пещера",
    "blue_hole": "голубая дыра",
    "rock_arch": "арка",
    "natural_bridge": "природный мост",
    "hoodoo": "останцы-худу",
    "mesa_butte": "меза",
    "red_cliffs": "красные скалы",
    "banded_hills": "полосатые холмы",
    "badlands": "бедленд",
    "inselberg": "инсельберг",
    "columnar_lava": "столбчатая лава",
    "caldera": "кальдера",
    "volcanic_cone": "вулкан",
    "lava_lake": "лавовое озеро",
    "lava_tube": "лавовая трубка",
    "geothermal_field": "геотермальное поле",
    "geyser": "гейзер",
    "travertine": "травертины",
    "impact_crater": "ударный кратер",
    "quartz_erg": "песчаное море (эрг)",
    "gypsum_dunes": "гипсовые дюны",
    "yardangs": "ярданги",
    "salt_pan": "солончак",
    "waterfall": "водопад",
    "cascade": "каскад",
    "river_system": "речная система",
    "delta": "дельта",
    "inland_delta": "внутренняя дельта",
    "lake": "озеро",
    "saline_lake": "солёное озеро",
    "spring": "источник",
    "wetland": "болотный массив",
    "fjord": "фьорд",
    "sea_stack": "морские кекуры",
    "black_beach": "чёрный пляж",
    "sea_cliff": "морские утёсы",
    "atoll": "атолл",
    "reef": "риф",
    "trench": "желоб",
    "seamount": "подводная гора",
    "submarine_canyon": "подводный каньон",
    "vent_field": "гидротермальное поле дна",
    "glacier": "ледник",
    "ice_sheet": "ледниковый щит",
    "ice_shelf": "шельфовый ледник",
    "ice_cave": "ледяная пещера",
    "cirque": "кар",
    "thermokarst": "термокарст",
    "species_richness": "очаг богатства видов",
    "endemism": "очаг эндемизма",
    "ancient_forest": "древний лес",
    "giant_grove": "роща гигантов",
    "bioluminescent_bay": "светящаяся бухта",
    "crystal_cavity": "кристаллическая полость",
    "fossil_site": "местонахождение окаменелостей",
}
#: the generic term of the name of each type (the proper name is stored without it)
GENERIC_RU = {
    "summit": "гора",
    "mountain_massif": "горы",
    "plateau": "плато",
    "below_sea_basin": "впадина",
    "river_system": "река",
    "delta": "дельта",
    "lake": "озеро",
    "saline_lake": "озеро",
    "salt_pan": "солончак",
    "glacier": "ледник",
    "ice_sheet": "ледниковый щит",
    "ice_shelf": "шельфовый ледник",
    "trench": "желоб",
    "seamount": "подводная гора",
    "submarine_canyon": "подводный каньон",
    "volcanic_cone": "вулкан",
    "caldera": "кальдера",
    "lava_lake": "лавовое озеро",
    "geothermal_field": "долина гейзеров",
    "vent_field": "поле курильщиков",
    "quartz_erg": "пески",
    "wetland": "болота",
    "fjord": "фьорд",
    "sea_cliff": "утёсы",
    "reef": "риф",
    "species_richness": "заповедный край",
    "endemism": "заповедный край",
}
#: record metrics with a direction other than «larger is a record»
ASCENDING = {"min_elevation_m", "summit_depth_m"}
#: metrics that are not records (descriptive only)
NOT_RECORD = {
    "hex_mean_elevation_m",
    "activity",
    "seasonal_water_fraction",
    "site_count",
    "reference_area_km2",
}
#: land types: rarity per land area; sea types: per ocean area
SEA_CATEGORIES = {"marine"}
#: names of legacy map labels reused for the matching features (kept, never renamed)
LEGACY_LABEL = {"mountain_massif": "mountains", "lake": "lake"}


@lru_cache(maxsize=1)
def rules() -> dict:
    text = (
        resources.files("hexworld.wonders")
        .joinpath("data/wonder_types.json")
        .read_text(encoding="utf-8")
    )
    d = json.loads(text)
    return {r["id"]: r for r in d["rules"]}


def category_of(type_id: str) -> str:
    return rules().get(type_id, {}).get("category", "relief")


# -- ranks, percentiles, rarity ------------------------------------------------------------------


def rank_features(features: list, scope: str) -> None:
    """Rank every record metric within each type (W29: exact ties share the rank), the
    midrank percentile only for N ≥ ``MIN_PERCENTILE_N`` (W30). Potential features are
    never ranked."""
    by_type: dict = {}
    for f in features:
        if f["status"] == ACTUAL:
            by_type.setdefault(f["type"], []).append(f)
    for f in features:
        f["ranks"] = {}
    for _t, fs in by_type.items():
        keys = sorted({k for f in fs for k in f["metrics"] if k not in NOT_RECORD})
        for k in keys:
            v = np.array([np.nan if f["metrics"].get(k) is None else f["metrics"][k] for f in fs])
            ok = np.isfinite(v)
            if not ok.any():
                continue
            desc = k not in ASCENDING
            r = geom.competition_rank(v, descending=desc)
            n = int(ok.sum())
            vals, cnt = np.unique(v[ok], return_counts=True)
            ties = dict(zip(vals.tolist(), cnt.tolist(), strict=True))
            pct = None
            if n >= MIN_PERCENTILE_N:
                vv = v[ok] if desc else -v[ok]
                p_ok = geom.midrank_percentile(vv)
                pct = np.full(v.size, np.nan)
                pct[ok] = p_ok
            for i, f in enumerate(fs):
                if not ok[i]:
                    continue
                f["ranks"][k] = {
                    "rank": int(r[i]),
                    "of": n,
                    "scope": scope,
                    "percentile": None if pct is None else float(pct[i]),
                    "direction": "desc" if desc else "asc",
                    "ties": int(ties[float(v[i])]),
                }


def rarity(features: list, world) -> dict:
    """Per type: count, sites per 100 000 km² of the exposure area and, for polygon types,
    the share of the eligible known area (children of the same type are not added twice,
    W26). The denominator is explicit (land or ocean of the map; unknown cells are excluded
    from the known area, W28)."""
    land_km2 = float(world.land.sum()) * world.A
    sea_km2 = float(world.ocean.sum()) * world.A
    out: dict = {}
    for f in features:
        if f["status"] != ACTUAL:
            continue
        t = f["type"]
        sea = category_of(t) in SEA_CATEGORIES or "underwater" in f["tags"]
        rec = out.setdefault(
            t,
            {
                "count": 0,
                "area_km2": 0.0,
                "hexes": set(),
                "denominator": "ocean" if sea else "land",
                "eligible_km2": sea_km2 if sea else land_km2,
            },
        )
        rec["count"] += 1
        if f["support"] == "polygon" and not f.get("parent"):
            rec["hexes"].update(f["hexes"].tolist())
    for _t, rec in out.items():
        hx = rec.pop("hexes")
        rec["area_km2"] = len(hx) * world.A
        e = rec["eligible_km2"]
        rec["per_100000_km2"] = rec["count"] / e * 1e5 if e > 0 else None
        rec["area_share"] = rec["area_km2"] / e if e > 0 and rec["area_km2"] > 0 else None
        rec["method"] = "N / exposure area; area share = union of supports / known area"
    return out


# -- names ----------------------------------------------------------------------------------------


def _zone_of(world, h: int) -> str:
    lm = world.get("landmass_id")
    if lm is not None and world.land[h] and lm[h] >= 0:
        return f"land:{int(lm[h])}"
    ob = world.get("ocean_basin_id")
    if ob is not None and ob[h] >= 0:
        return f"ocean:{int(ob[h])}"
    return "world"


def _legacy_names(project) -> dict:
    from ..names import place_labels

    out: dict = {}
    try:
        for lab in place_labels(project):
            out.setdefault(lab.kind, {})[lab.ref] = lab.name
    except Exception:  # noqa: BLE001 - a world without the label owners keeps no names
        return {}
    return out


#: name sources that a name-only regeneration may replace (never owner, legacy or manual)
REGENERABLE = {None, "generated"}


def name_requests(features: list, world, regenerate: bool = False) -> list:
    """Requests to the naming service for the features without an owner name; a declared
    child (a delta of a river) takes the parent's root under its own generic term. With
    ``regenerate`` the generated names are requested again (``current`` = the old name)."""
    by_id = {f["id"]: f for f in features}
    out = []
    for f in features:
        if f["status"] != ACTUAL:
            continue
        if f.get("name") and not (regenerate and f.get("name_source") in REGENERABLE):
            continue
        req = {
            "object_id": f["id"],
            "cls": "summit" if f["type"] == "summit" else "wonder",
            "zone": _zone_of(world, f["hex"]),
            "x_km": f["x_km"],
            "y_km": f["y_km"],
            "major": bool(f.get("display")),
            "current": f.get("name"),
        }
        par = by_id.get(f.get("parent"))
        if par is not None and par.get("name"):
            req["root"] = par["name"]
            req["related_to"] = par["id"]
        out.append(req)
    return out


def assign_names(project, features: list, world) -> dict:
    """Owner names first (6.1.2 rivers, legacy lakes and mountain systems), then the
    registry (manual and persisted), then new names from the service. Returns metrics."""
    from ..names import ru
    from ..toponymy import NameService, quality
    from ..toponymy import registry as treg

    legacy = _legacy_names(project)
    for f in features:
        kind = LEGACY_LABEL.get(f["type"])
        if kind and f["sources"]:
            ref = int(str(f["sources"][0]).rsplit(":", 1)[1])
            nm = legacy.get(kind, {}).get(ref)
            if nm:
                f["name"] = ru(nm)
                f["name_source"] = "legacy"
        elif f.get("name"):
            f["name"] = ru(f["name"])
            f["name_source"] = "6.1.2" if f["type"] == "river_system" else "owner"
    reg = treg.get(project)
    entries = reg["entries"]
    # a delta / lava lake gets its name after the parent is named
    reqs = name_requests(features, world)
    svc = NameService(project.config.seed, reg.get("name_seed", ""))
    new = svc.allocate(reqs, {k: v for k, v in entries.items() if not k.startswith("label:")})
    # generated names are persisted in the registry: a later generator version keeps them
    for oid, e in new.items():
        entries.setdefault(oid, e)
    for f in features:
        e = entries.get(f["id"])
        if e is not None:
            f["name"] = e["name"]
            f["name_source"] = "manual" if e.get("manual") else e.get("source", "generated")
            f["name_style"] = e.get("style")
            f["aliases"] = list(e.get("aliases") or [])
    gen = [e for k, e in entries.items() if e.get("source") == "generated"]
    return {"generated": quality(gen), "fallback_log": svc.log[:50]}


# -- build ----------------------------------------------------------------------------------------


def build(project) -> dict:
    """The whole catalogue (read-only; cached on the project)."""
    cached = getattr(project, "_wonder_catalog", None)
    if cached is not None:
        return cached
    world = World(project)
    features, status = detect_all(world)
    scope = "world" if getattr(project.config, "mode", "regional") == "world" else "window"
    # crop: the highest point of a land component touching the window edge has no bounded
    # prominence inside the window (W05)
    if scope == "window":
        edge = np.zeros(world.n, bool)
        edge.reshape(world.h, world.w)[[0, -1], :] = True
        edge.reshape(world.h, world.w)[:, [0, -1]] = True
        comp = geom.components(world.land, world.nb)
        touching = set(np.unique(comp[edge & world.land]).tolist())
        for f in features:
            if f["type"] == "summit" and "island_or_landmass_high_point" in f["tags"]:
                if comp[f["hex"]] in touching:
                    f["metrics"]["prominence_m"] = None
                    f["tags"].append("prominence_unknown_crop")
    rank_features(features, scope)
    for f in features:
        f["category"] = category_of(f["type"])
        f["display"] = f["status"] == ACTUAL and any(outstanding(r) for r in f["ranks"].values())
        cats = [f["category"]]
        if any(r["rank"] == 1 and r["ties"] <= DISPLAY_RANK for r in f["ranks"].values()):
            cats.append("records")
        f["categories"] = cats
    names_report = assign_names(project, features, world)
    types = type_status(status, world)
    cat = {
        "version": CATALOG_VERSION,
        "scope": scope,
        "crs": {
            "kind": "flat world km",
            "x": "east, km",
            "y": "south, km",
            "note": "not EPSG:4326; the model world is flat",
        },
        "hex_spacing_km": world.spacing,
        "hex_area_km2": world.A,
        "features": features,
        "types": types,
        "rarity": rarity(features, world),
        "names": names_report,
        "missing_inputs": sorted(world.missing),
    }
    try:
        project._wonder_catalog = cat
    except AttributeError:
        pass
    return cat


def outstanding(r: dict) -> bool:
    """A rank that makes a feature stand out: top ``DISPLAY_RANK`` or P ≥ ``DISPLAY_P``,
    and a value shared by at most ``DISPLAY_RANK`` features (a «record» held jointly by
    hundreds of one-hex fields of the same area is not a record)."""
    if r.get("ties", 1) > DISPLAY_RANK:
        return False
    return r["rank"] <= DISPLAY_RANK or (r.get("percentile") or 0.0) >= DISPLAY_P


def type_status(status: dict, world) -> dict:
    """Status of every registry type (§3): what the detectors found, and why the others
    are unknown / potential / blocked."""
    out = {}
    for tid, r in rules().items():
        if tid in status:
            st, n, why = status[tid]
        elif r["mode"] == "local":
            st, n = "blocked", 0
            why = (
                "P1 local generation: calibration_required — preview only; prerequisites: "
                + ", ".join(r["required"])
            )
        else:
            st, n = "unknown", 0
            why = "нет владельца данных для: " + ", ".join(r["required"])
        out[tid] = {
            "status": st,
            "count": int(n),
            "reason": why,
            "mode": r["mode"],
            "category": r.get("category"),
            "required": list(r["required"]),
            "metrics": list(r["metrics"]),
            "title": TYPE_RU.get(tid, tid),
        }
    return out


def visible(
    cat: dict,
    *,
    category: str = "all",
    show_potential: bool = False,
    only_display: bool = False,
    query: str = "",
) -> list:
    """Features for the list and the overlay (filters of §7); hidden ones stay searchable."""
    from ..toponymy import norm

    q = norm(query) if query else ""
    out = []
    for f in cat["features"]:
        if f["status"] == POTENTIAL and not show_potential:
            continue
        if category != "all" and category not in f["categories"]:
            continue
        if only_display and not f["display"] and not q:
            continue
        if q:
            names = [f.get("name") or ""] + list(f.get("aliases") or [])
            if not any(q in norm(n) for n in names) and q not in norm(TYPE_RU.get(f["type"], "")):
                continue
        out.append(f)
    out.sort(
        key=lambda f: (
            f["category"],
            f["type"],
            min((r["rank"] for r in f["ranks"].values()), default=10**9),
            f["id"],
        )
    )
    return out


def title(f: dict) -> str:
    gen = GENERIC_RU.get(f["type"], TYPE_RU.get(f["type"], f["type"]))
    nm = f.get("name")
    if not nm:
        return TYPE_RU.get(f["type"], f["type"]).capitalize()
    if f["type"] in ("river_system",):
        return f"{gen} {nm}".capitalize() if not nm[:1].isupper() else f"Река {nm}"
    return f"{gen[:1].upper() + gen[1:]} {nm}"
