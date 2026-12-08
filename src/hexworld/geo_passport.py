"""Geographic passport of one hex (TZ 6.1.5 §10): three blocks of the main hex panel.

* «Расположение» - where the hex is: landmass, ocean / sea, lake, mountain system, river
  basin, plate, natural regions L1/L3/L5 (from the cached 6.1 atlas only), polar circle.
* «Географические объекты» - what is in the hex (river, lake, volcano, catalogued wonders
  whose support contains the hex) and, separately, what is only nearby (point wonders
  within two hex spacings) - a nearby object is never presented as being in the hex.
* «Подбиомы и локальные среды» - the parent 5.0 biome and the 6.1.5 sub-biome records
  of the hex: actual ones with their area (or "area unknown"), potential ones, and the
  types left unresolved for lack of input.

Qt-free and read-only; every value comes from an existing owner (names, hydrography,
wonder catalogue, sub-biome catalogue). Nothing is invented when an owner is absent: the
row says so instead.
"""

from __future__ import annotations

import numpy as np

POLAR_CIRCLE_DEG = 66.56
#: a world this small builds the wonder catalogue on the first click (about a second);
#: larger worlds use the catalogue only once the «Чудеса природы» tab has built it
WONDER_BUILD_ON_CLICK_MAX_HEX = 120_000
NEAR_HEXES = 2.0

AREA_METHOD_RU = {
    "unit_partition": "доля участков рельефа",
    "overlay_extent": "наложение на участки",
    "unit_union": "комплекс участков",
    "strip_L_x_w": "полоса L×w",
    "heat_budget_equal_split": "тепловой бюджет поля",
    "overlay_heat_extent": "наложение в зоне прогрева",
    "union_of_heated_patches": "объединение прогретых пятен",
    "unknown": "площадь не определена",
    "not_counted": "не учитывается в площади",
}


def _n(v: float) -> str:
    return f"{v:,.0f}".replace(",", " ")


def _area_text(a_m2, hex_m2) -> str:
    """Area and its share of the whole hex (f_patch = A / A_hex, N01); an overlay on ice
    and a habitat on land are compared on the same footing."""
    if a_m2 is None:
        return "площадь не определена"
    km2 = a_m2 / 1e6
    if km2 >= 1:
        km = f"{_n(km2)} км²"
    elif km2 >= 0.01:
        km = f"{km2:.2f} км²".replace(".", ",")
    else:
        km = "< 0,01 км²"
    if hex_m2 and hex_m2 > 0:
        share = 100.0 * a_m2 / hex_m2
        km += f" ({share:.0f} % гекса)" if share >= 1 else " (< 1 % гекса)"
    return km


# -- «Расположение» ------------------------------------------------------------------------
def place_rows(project, col: int, row: int, info: dict) -> list[tuple[str, str]]:
    from . import hex_report as hr
    from . import names

    p = project
    rows: list[tuple[str, str]] = []
    land = bool(info.get("land_mask"))
    lm = hr._landmass(p, info)
    lake = info.get("lake_id", -1)
    is_lake = lake is not None and lake >= 0
    marine = bool(info.get("ocean_mask")) or (not land and not is_lake)
    if lm:
        rows.append(("Материк / остров", lm))
    shares = _realm_shares(p, col, row)
    if not lm and marine:
        part_land = shares is not None and "суша" in shares
        rows.append(
            (
                "Материк / остров",
                "не определён: часть суши гекса не отнесена к массиву суши модели"
                if part_land
                else "не применимо (открытая вода)",
            )
        )
    try:  # GM-09: the geomorphological path right next to the continent / island
        from .geomorphology import panel_rows

        rows += panel_rows(p, col, row, info)
    except Exception as exc:  # noqa: BLE001 - the passport is a convenience
        rows.append(("Геоморфология", f"ошибка: {type(exc).__name__}"))
    try:  # ATL: the natural atlas context (only when the atlas is already built)
        from .atlas import panel_rows as atlas_rows

        rows += atlas_rows(p, col, row)
    except Exception as exc:  # noqa: BLE001 - the passport is a convenience
        rows.append(("Природный атлас", f"ошибка: {type(exc).__name__}"))
    if shares:
        rows.append(("Состав гекса", shares))
    fn = _feature_names(p)
    if marine:
        rows.append(("Акватория", _water_label(p, info)))
    if is_lake:
        nm = fn.get("lake", {}).get(int(lake))
        below = info.get("lake_surface_level_m")
        sea = info.get("sea_level_m", 0.0)
        tail = " (ниже уровня океана, не океан)" if below is not None and below < sea else ""
        rows.append(
            ("Озеро", (f"оз. {names.ru(nm)}" if nm else f"Без названия (ID {lake})") + tail)
        )
    sid = info.get("mountain_system_id", -1)
    if sid is not None and sid >= 0:
        nm = fn.get("mountains", {}).get(int(sid))
        rows.append(("Горная система", names.ru(nm) if nm else hr._mountain_system(p, sid)))
    basin = info.get("basin_id", -1)
    if land and basin is not None and basin >= 0:
        rows.append(("Речной бассейн", _basin_title(p, int(basin), info)))
    if "plate_id" in info:
        try:
            rows.append(("Литосферная плита", p.plate(info["plate_id"])["name"]))
        except (IndexError, KeyError, TypeError):
            pass
    rows += _regions(p, col, row)
    lat = info.get("latitude_deg")
    if lat is not None and abs(lat) >= POLAR_CIRCLE_DEG:
        rows.append(("Полярный круг", "за северным" if lat > 0 else "за южным"))
    return rows


def _feature_names(project) -> dict:
    try:
        from . import names

        return names.feature_names(project)
    except Exception:  # noqa: BLE001 - names need the hydro stage; absent before it
        return {}


def _water_label(project, info) -> str:
    """The named ocean / sea whose label area holds the hex. The generator has no
    water-body hierarchy, so a hex outside every label area is "not defined"; the nearest
    label is given only as a reference with its distance, never as the membership."""
    from . import names

    try:
        labels = [x for x in names.place_labels(project) if x.kind in ("ocean", "sea")]
    except Exception:  # noqa: BLE001
        labels = []
    if not labels:
        return "не определена (названия акваторий не рассчитаны)"
    x, y = info["x_km"], info["y_km"]
    best = min(labels, key=lambda lab: (lab.x_km - x) ** 2 + (lab.y_km - y) ** 2)
    d = ((best.x_km - x) ** 2 + (best.y_km - y) ** 2) ** 0.5
    name = f"{'океан' if best.kind == 'ocean' else 'море'} {names.ru(best.name)}"
    if d <= 0.5 * best.size_km:
        return name
    return f"без названия (ближайшая подпись: {name}, {_n(d)} км — не принадлежность)"


def _realm_shares(project, col, row) -> str | None:
    """Shares of the hex area by realm from the 5.0 relief units: a coastal hex shows both
    its land and its water (and grounded ice) instead of one label."""
    try:
        from .subbiomes.catalog import build
        from .subbiomes.classify import REALM_CODE

        cat = build(project)
    except Exception:  # noqa: BLE001
        return None
    U = cat["unit"]
    h = int(row) * project.layout.width + int(col)
    units = np.flatnonzero(U["hex"] == h)
    if units.size == 0:
        return None
    w = np.asarray(project.biomes.units["unit_weight_hex"], dtype=np.float64)[units]
    tot = w.sum()
    if tot <= 0:
        return None
    titles = {
        "ice_free_land": "суша",
        "grounded_ice": "лёд на суше",
        "inland_water": "внутренние воды",
        "marine_water": "море",
        "floating_ice_shelf": "шельфовый ледник",
    }
    parts = []
    for name, code in REALM_CODE.items():
        f = w[U["realm"][units] == code].sum() / tot
        if f >= 0.005:
            parts.append((f, f"{titles[name]} {100 * f:.0f} %"))
    if len(parts) <= 1:
        return None  # a single realm: the surface type above already says it
    return ", ".join(t for _f, t in sorted(parts, reverse=True))


def _basin_title(project, basin: int, info: dict) -> str:
    names_by_basin = _basin_names(project)
    endo = " (бессточный)" if info.get("endorheic_mask") else ""
    nm = names_by_basin.get(basin)
    return f"бассейн р. {nm}{endo}" if nm else f"№ {basin}{endo}"


def _basin_names(project) -> dict:
    """basin id -> the name of the main river of the basin (the named river with the
    largest discharge), cached on the project."""
    cached = getattr(project, "_basin_river_names", None)
    if cached is not None:
        return cached
    # the river network of 6.1.2 is built by the map (rivers, names) and cached on the
    # project; the passport never starts that build on a click - until it exists, basins
    # stay numbered (and the names appear on the next click)
    hgc = getattr(project, "_hydrography", None)
    if hgc is None:
        return {}
    out: dict = {}
    try:
        from . import names

        hg = hgc[1]
        H = project.hydro.layers
        basin = np.asarray(H["basin_id"]).ravel()
        q = np.asarray(H["discharge_m3_s"], dtype=np.float64).ravel()
        reach = np.asarray(hg.reach_of_cell)
        cells = np.flatnonzero((reach >= 0) & (basin >= 0))
        # per basin the river cell of the largest discharge (its trunk near the outlet)
        order = cells[np.lexsort((-np.nan_to_num(q[cells]), basin[cells]))]
        _b, first = np.unique(basin[order], return_index=True)
        for c in order[first]:
            j, nm = int(hg.reaches[int(reach[c])]["river"]), None
            while j >= 0 and not nm:
                nm = hg.display_name(j)
                j = hg.rivers[j]["parent"]
            if nm:
                out[int(basin[c])] = names.ru(nm)
    except Exception:  # noqa: BLE001 - no hydrography: basins stay numbered
        out = {}
    try:
        project._basin_river_names = out
    except AttributeError:
        pass
    return out


def _regions(project, col, row) -> list[tuple[str, str]]:
    cache = getattr(project, "_landscape_atlas", None) or {}
    atlas = next((a for k, a in cache.items() if k[0] == "actual"), None)
    if atlas is None:
        return [("Природный район", "атлас 6.1 не рассчитан (вкладка «Районирование»)")]
    from .landscape.passport import LEVEL_RU, region_title

    h = int(row) * project.layout.width + int(col)
    out = []
    for realm in ("land", "inland_water", "marine"):
        lab = atlas.regions.get("labels", {}).get(realm, {})
        for lv in (1, 3, 5):
            if lv in lab and lab[lv][h] >= 0:
                rec = atlas.regions["levels"][lv]["records"][int(lab[lv][h])]
                out.append((f"L{lv} {LEVEL_RU[lv]}", region_title(atlas, rec)))
    return out


# -- «Географические объекты» ------------------------------------------------------------
def object_rows(project, col: int, row: int, info: dict) -> list[tuple[str, str]]:
    from . import hex_report as hr
    from . import names

    p = project
    rows: list[tuple[str, str]] = []
    if info.get("river_mask"):
        try:
            nm = names.river_name_at(p, col, row)
        except Exception:  # noqa: BLE001
            nm = None
        rows.append(("Река", f"р. {nm}" if nm else "безымянная малая река"))
    vid = info.get("volcano_id", -1)
    if vid is not None and vid >= 0:
        rows.append(("Вулкан", hr._volcano(p, vid, info)))
    inside, near, note = _wonders_at(p, col, row)
    for t in inside[:8]:
        rows.append(("В гексе", t))
    if len(inside) > 8:
        rows.append(("В гексе", f"и ещё {len(inside) - 8}"))
    for t in near[:5]:
        rows.append(("Рядом (не в гексе)", t))
    if note:
        rows.append(("Чудеса природы", note))
    elif not rows:
        rows.append(("Объекты", "особые географические объекты не зарегистрированы"))
    return rows


def _wonder_index(project):
    cat = getattr(project, "_wonder_catalog", None)
    if cat is None:
        n = project.layout.width * project.layout.height
        if n > WONDER_BUILD_ON_CLICK_MAX_HEX:
            return None, "каталог ещё не построен (вкладка «Чудеса природы»)"
        try:
            from .wonders.catalog import build

            cat = build(project)
        except Exception as exc:  # noqa: BLE001 - the passport never fails on a click
            return None, f"каталог недоступен: {type(exc).__name__}"
    idx = getattr(project, "_wonder_hex_index", None)
    if idx is not None and idx[0] is cat:
        return idx[1], None
    by_hex: dict = {}
    pts = []
    for i, f in enumerate(cat["features"]):
        if f["status"] != "actual":
            continue
        for hx in np.asarray(f["hexes"]).ravel().tolist():
            by_hex.setdefault(int(hx), []).append(i)
        if f["support"] == "point":
            pts.append(i)
    data = {"cat": cat, "by_hex": by_hex, "points": pts}
    try:
        project._wonder_hex_index = (cat, data)
    except AttributeError:
        pass
    return data, None


def wonder_title(f: dict) -> str:
    """Name of a catalogued feature with its kind when the name does not say it."""
    from .wonders.catalog import TYPE_RU, title

    t = title(f)
    kind = TYPE_RU.get(f["type"], f["type"])
    return t if kind.lower() in t.lower() else f"{t} ({kind})"


def _wonders_at(project, col, row):
    data, note = _wonder_index(project)
    if data is None:
        return [], [], note
    cat = data["cat"]
    h = int(row) * project.layout.width + int(col)
    feats = cat["features"]
    label = wonder_title

    ids = data["by_hex"].get(h, [])
    inside = [label(feats[i]) for i in sorted(ids, key=lambda i: (not feats[i]["display"], i))]
    x, y = project.layout.center(col, row)
    lim = NEAR_HEXES * project.layout.spacing_km
    near = []
    for i in data["points"]:
        if i in ids:
            continue
        f = feats[i]
        d = ((f["x_km"] - float(x)) ** 2 + (f["y_km"] - float(y)) ** 2) ** 0.5
        if d <= lim:
            near.append((d, f"{label(f)}, {_n(d)} км"))
    near.sort()
    return inside, [t for _d, t in near], None


# -- «Подбиомы и локальные среды» ----------------------------------------------------------
def subbiome_rows(project, col: int, row: int) -> list[tuple[str, str]]:
    if getattr(project, "biomes", None) is None:
        return []
    from .biomes.registry import BIOMES
    from .subbiomes import registry as R
    from .subbiomes.catalog import MIXED, STATUS_ACTUAL, build

    try:
        cat = build(project)
    except Exception as exc:  # noqa: BLE001
        return [("Подбиомы", f"не рассчитаны: {type(exc).__name__}: {exc}")]
    w = project.layout.width
    h = int(row) * w + int(col)
    rows: list[tuple[str, str]] = []
    parent = int(project.biomes.layers["dominant_land_biome"].ravel()[h])
    if parent > 0:
        rows.append(("Родительский биом (5.0)", BIOMES[parent].ru))
    hex_m2 = float(project.layout.hex_area_km2) * 1e6
    recs = cat["records"].get(h, [])
    names = {t["id"]: t["name_ru"] for t in R.types()}
    disp = int(cat["display"][h])
    if disp == MIXED:
        lead = R.by_code(int(cat["lead"][h]))
        lead_txt = f"; ведущий — {lead['name_ru']}" if lead else ""
        rows.append(("Класс на карте", f"смешанный гекс (нет класса ≥ 55 % суши){lead_txt}"))
    elif disp > 0:
        rows.append(("Класс на карте", R.by_code(disp)["name_ru"]))
    act = [r for r in recs if r["status"] == STATUS_ACTUAL]
    pot = [r for r in recs if r["status"] != STATUS_ACTUAL]
    rows += _polar21_rows(project, h, act, parent, hex_m2, float(cat["land_area_m2"][h]))
    for r in act[:10]:
        txt = _area_text(r["area_m2"], hex_m2)
        extra = []
        if r.get("subtype"):
            extra.append(str(r["subtype"]))
        if r.get("heat_w"):
            extra.append(f"тепло {r['heat_w'] / 1e6:.1f} МВт")
        if r.get("chemistry") and r["chemistry"] != "unknown":
            extra.append(f"химия {r['chemistry']}")
        method = AREA_METHOD_RU.get(r["area_method"], r["area_method"])
        if r["area_m2"] is not None:
            extra.append(method)
        if r.get("quality") == "proxy":
            extra.append("оценка-прокси")
        tail = f" — {'; '.join(extra)}" if extra else ""
        rows.append((names.get(r["type"], r["type"]), txt + tail))
    if len(act) > 10:
        rows.append(("Ещё", f"{len(act) - 10} записей"))
    if pot:
        rows.append(
            (
                "Потенциально (условия есть, присутствие не доказано)",
                ", ".join(names.get(r["type"], r["type"]) for r in pot[:6]),
            )
        )
    unres = _unresolved(cat, h, {r["type"] for r in recs})
    if unres:
        rows.append(("Нет входных данных", "; ".join(unres[:4])))
    if not act and not pot and parent > 0:
        rows.append(("Подтипы 6.1.5", "нет: условия ни одного типа каталога не выполнены"))
    return rows


def _polar21_rows(project, h, act, parent, hex_m2, land_m2) -> list[tuple[str, str]]:
    """Polar 2.1 hover rows of a cold-barren hex: regional / detailed label, the area of the
    sub-type with two denominators (land of the hex, the parent biome in the hex), the
    connected area it belongs to and the physical drivers (summer warmth, snow, ice)."""
    from .subbiomes import regions as G
    from .subbiomes import registry as R
    from .subbiomes.catalog import MIXED

    try:
        s = G.stages(project)
    except Exception:  # noqa: BLE001
        return []
    g = int(s["parent_group"][h])
    if g < 0:
        return []
    out: list[tuple[str, str]] = []
    group = tuple(G.PARENT_GROUPS)[g]
    out.append(("Группа холодной пустыни (2.1)", G.GROUP_RU.get(group, group)))
    raw, reg = int(s["raw"][h]), int(s["regional"][h])
    if reg > 0 and reg != MIXED and reg != raw:
        out.append(("Региональный оттенок", R.by_code(reg)["name_ru"] + " (обобщение района)"))
    fr = project.biomes.fractions
    a, b = int(fr["offsets"][h]), int(fr["offsets"][h + 1])
    same = np.asarray(fr["biome"][a:b]) == parent
    par_m2 = float(np.asarray(fr["fraction"][a:b], dtype=np.float64)[same].sum()) * hex_m2
    lab = raw if raw > 0 and raw != MIXED else 0
    if lab:
        tid = R.by_code(lab)["id"]
        area = sum(r["area_m2"] or 0.0 for r in act if r["type"] == tid)
        if area > 0 and land_m2 > 0:
            t2 = f" · {100 * min(area / par_m2, 1):.0f} % родительского биома" if par_m2 > 0 else ""
            out.append(("Доля подтипа", f"{100 * area / land_m2:.0f} % суши гекса{t2}"))
        comp = G.display_components(project, "detail")
        if comp[h] >= 0:
            n = int((comp == comp[h]).sum())
            km2 = n * hex_m2 / 1e6
            out.append(("Связная область подтипа", f"{n} гекс., ≈ {_n(km2)} км² (щелчок — контур)"))
    drv = G.drivers(project, h)
    if drv:
        out.append(("Условия (2.1)", drv))
    return out


def _unresolved(cat, h: int, have: set) -> list[str]:
    from .subbiomes import registry as R
    from .subbiomes.classify import PREDICATE_SOURCES

    U = cat["unit"]
    units = np.flatnonzero(U["hex"] == h)
    if units.size == 0:
        return []
    out = []
    for ti, row in enumerate(R.types()):
        if row["id"] in have:
            continue
        st = U["status"][ti, units]
        if not (st == R.UNRESOLVED).any():
            continue
        rs = U["reason"][ti, units][st == R.UNRESOLVED]
        names_ = R.reason_names(row)
        why = names_[int(np.bincount(rs[rs >= 0]).argmax())] if (rs >= 0).any() else "?"
        src = PREDICATE_SOURCES.get(why)
        hint = f" ({src[0]})" if src else ""
        out.append(f"{row['name_ru']}: {why}{hint}")
    return out
