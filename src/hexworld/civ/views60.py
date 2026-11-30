"""Map tabs of TZ 6.0.1 «Цивилизационный потенциал» (display only).

Every colour is read from the cached analysis; zoom, pan and tab switches never
recompute anything (T73, T80). Fixed legends (no viewport min/max): indices 0-100 are
"баллы из 100", physical values carry units. Unknown is hatched grey, N/A (sea, ice) shows
the relief. Each legend repeats «Аналитический сценарий — цивилизации не созданы».
"""

from __future__ import annotations

import numpy as np

from ..views import (
    LegendItem,
    Option,
    VectorLayer,
    ViewSpec,
    _ramp_rgb,
    _relief_gray,
    register_view,
)
from . import get_analysis, settings
from .habitat import RESIDENCE_RU

NOTE = "Аналитический сценарий — цивилизации не созданы"
RES_RGB = {0: None, 1: (235, 240, 248), 2: (196, 170, 130), 3: (230, 200, 90), 4: (70, 160, 80)}
MIN_Q_DRAWN = 5.0  # m³/s
STATUS_RGB = {0: (40, 170, 70), 1: (235, 170, 40), 2: (200, 50, 40)}


def _ana(project):
    return get_analysis(project)


def _paint(project, values, lo, hi, valid=None, unknown=None, power=1.0):
    lay = project.layout
    rgb = _relief_gray(project).reshape(-1, 3).astype(np.float64)
    v = np.asarray(values, dtype=np.float64)
    valid = np.isfinite(v) if valid is None else (valid & np.isfinite(v))
    col = _ramp_rgb(v, lo, hi, power).reshape(-1, 3)
    rgb[valid] = col[valid]
    if unknown is not None:
        par = ((np.arange(v.size) % lay.width + np.arange(v.size) // lay.width) % 2) == 0
        rgb[unknown & par] = (150, 150, 150)
        rgb[unknown & ~par] = (190, 190, 190)
    return rgb.reshape(lay.height, lay.width, 3).clip(0, 255).astype(np.uint8)


def _land(ana):
    return ana.base["habitat"]["dry_share"] > 0


def _ramp_legend(title, lo, hi, unit=""):
    items = [LegendItem(title)]
    for t in (0.0, 0.25, 0.5, 0.75, 1.0):
        val = lo + t * (hi - lo)
        items.append(
            LegendItem(
                f"{val:,.4g} {unit}".replace(",", " "),
                tuple(int(c) for c in _ramp_rgb([val], lo, hi)[0]),
            )
        )
    return items


# -- «Обитаемость» --------------------------------------------------------------------------------


def _render_habitat(project, mode, overlays):
    ana = _ana(project)
    b = ana.base
    hab = b["habitat"]
    land = _land(ana)
    lay = project.layout
    if mode == "residence":
        rgb = _relief_gray(project).reshape(-1, 3)
        for k, c in RES_RGB.items():
            if c is not None:
                rgb[hab["residence_class"] == k] = c
        return rgb.reshape(lay.height, lay.width, 3)
    if mode == "water":
        w = b["water"]
        unk = land & (w["reliability_upper"] - w["reliability_lower"] > 0.25)
        return _paint(project, w["reliability_lower"], 0, 1, land, unk)
    if mode == "water_access":
        return _paint(project, np.minimum(b["water_access_h"], 48), 0, 24, land, None, 0.7)
    if mode == "hazards":
        return _paint(project, hab["hazards"]["joint_lower"], 0, 1, land)
    if mode == "buildable":
        return _paint(
            project, hab["buildable_share"] / np.maximum(hab["dry_share"], 1e-12), 0, 1, land
        )
    return _relief_gray(project)


def _legend_habitat(project, mode):
    if mode == "residence":
        items = [LegendItem(RESIDENCE_RU[k], c) for k, c in RES_RGB.items() if c is not None]
        items.append(LegendItem("по месячным нормам (без экстремумов), совместные участки 4.7"))
    elif mode == "water":
        items = _ramp_legend("надёжность пресной воды (нижняя граница, доля месяцев)", 0, 1)
        items.append(
            LegendItem(
                "штриховка: неизвестно (замерзание / только грунтовые воды)", (170, 170, 170)
            )
        )
    elif mode == "water_access":
        items = _ramp_legend("время пешком до пресного источника", 0, 24, "ч")
        items.append(
            LegendItem("источник в гексе: «внутри гекса, не разрешено» (четверть шага пути)")
        )
    elif mode == "hazards":
        items = _ramp_legend("наибольшая опасность (прокси экспозиции, не вероятность)", 0, 1)
    else:
        items = _ramp_legend("доля пригодной для застройки площади (уклон < 8°)", 0, 1)
    items.append(LegendItem(NOTE))
    return items


# -- «Колыбель разумного вида» ---------------------------------------------------------------------


def _render_origin(project, mode, overlays):
    ana = _ana(project)
    o = ana.base["origin"]
    land = _land(ana)
    if mode == "dispersal":
        d = ana.base["dispersal_h"]
        if d is None:
            return _relief_gray(project)
        return _paint(project, np.where(np.isfinite(d), d, np.nan), 0, 2000, land, None, 0.5)
    unk = land & ~np.isfinite(o["score"]) & o["eligible"]
    return _paint(project, o["score"], 0, 100, land & o["eligible"], unk)


def _vectors_origin(project, mode, overlays):
    ana = _ana(project)
    out = []
    xs = [ana.ctx.x_km[c["marker_hex"]] for c in ana.base["origin"]["candidates"][:30]]
    ys = [ana.ctx.y_km[c["marker_hex"]] for c in ana.base["origin"]["candidates"][:30]]
    if xs:
        out.append(
            VectorLayer(
                "points",
                np.asarray(xs),
                np.asarray(ys),
                (250, 250, 250),
                4.0,
                False,
                "origin_markers",
            )
        )
    return out


def _legend_origin(project, mode):
    if mode == "dispersal":
        items = _ramp_legend(
            "минимальное время пути пешком от кандидатов (не хронология)", 0, 2000, "ч"
        )
    else:
        items = _ramp_legend("экран среды (баллы из 100, не вероятность)", 0, 100)
        items.append(LegendItem("○ картографический маркер кандидата, не место рождения"))
        items.append(LegendItem("предковая линия: неизвестна; история: нет — только экран среды"))
    items.append(LegendItem(NOTE))
    return items


# -- «Хозяйство» -----------------------------------------------------------------------------------


def _render_economy(project, mode, overlays):
    ana = _ana(project)
    b = ana.base
    land = _land(ana)
    area = np.maximum(b["habitat"]["dry_share"] * ana.ctx.hex_area_km2, 1e-9)
    if mode == "wild_food":
        f = b["food"]
        return _paint(project, (f["terrestrial_kcal"] + f["freshwater_kcal"]) / area, 0, 1e6, land)
    if mode == "aquatic":
        f = b["food"]
        return _paint(project, (f["freshwater_kcal"] + f["marine_shore_kcal"]) / area, 0, 1e6, land)
    if mode == "crops":
        return _paint(project, b["crops"]["best_rainfed_index"], 0, 1, land)
    if mode == "irrigation":
        return _paint(project, b["irrigation"]["irrigable_ha"] / 100.0 / area, 0, 1, land)
    if mode == "pasture":
        return _paint(project, b["pasture"]["au_best_per_km2"], 0, 5, land)
    if mode == "domestication":
        return _paint(project, b["domestication"]["opportunity"], 0, 1, land)
    s = settings(project)
    e = ana.era(s["era"], month=s["month"])
    lv = e["livelihoods"][s["livelihood"]]
    unk = land & ~np.isfinite(lv["base"])
    return _paint(project, lv["base"], 0, 100, land, unk)


def _legend_economy(project, mode):
    d = {
        "wild_food": (
            "дикая пища суши и рек (5.5, доля безопасного изъятия)",
            0,
            1e6,
            "ккал/км²/год",
        ),
        "aquatic": ("пища вод (реки, озёра, прибрежное море)", 0, 1e6, "ккал/км²/год"),
        "crops": ("агроклиматический индекс лучшей культуры (без урожайности)", 0, 1, ""),
        "irrigation": ("доля площади, орошаемой своим стоком (местная альтернатива)", 0, 1, ""),
        "pasture": ("пастбище, лучший сезон", 0, 5, "усл. голов/км²"),
        "domestication": ("дикие предки культур/животных (прокси 5.5)", 0, 1, ""),
        "livelihood": ("выбранный уклад хозяйства", 0, 100, "баллов"),
    }[mode]
    items = _ramp_legend(*d)
    if mode == "livelihood":
        s = settings(project)
        items.insert(0, LegendItem(f"уклад: {s['livelihood']}; эпоха: {s['era']}"))
        items.append(LegendItem("штриховка: неизвестно (нет обязательного входа)", (170, 170, 170)))
    items.append(LegendItem(NOTE))
    return items


# -- «Сырьё и энергия» -----------------------------------------------------------------------------


def _render_resources(project, mode, overlays):
    ana = _ana(project)
    s = settings(project)
    e = ana.era(s["era"], month=s["month"])
    land = _land(ana)
    if mode == "hydro":
        w = ana.base["hydro"]["turbine"]["hex_firm_w"]
        return _paint(project, np.log10(np.maximum(w, 1.0)), 3, 9, land | (w > 0))
    key = {"raw": "raw_material", "metal": "material_supply", "energy": "energy"}[mode]
    return _paint(project, e["factors"][key], 0, 1, land)


def _legend_resources(project, mode):
    s = settings(project)
    if mode == "hydro":
        items = _ramp_legend("гарантированная гидромощность (турбина), lg Вт", 3, 9)
    else:
        title = {
            "raw": "доступ к сырью ролей эпохи",
            "metal": "доступ к металлам (Cu, Sn, Fe)",
            "energy": "доступная энергия эпохи",
        }[mode]
        items = _ramp_legend(f"{title} ({s['era']})", 0, 1)
        items.append(
            LegendItem("запас лота 5.5.1 × доступная по глубине доля × извлечение; без добычи")
        )
    items.append(LegendItem(NOTE))
    return items


# -- «Транспорт и реки» ----------------------------------------------------------------------------


def _month(project, overlays):
    for o in overlays:
        if isinstance(o, str) and o.startswith("month:"):
            return int(o.split(":")[1])
    return int(settings(project)["month"])


def _render_transport(project, mode, overlays):
    ana = _ana(project)
    s = settings(project)
    m = _month(project, overlays)
    land = _land(ana)
    if mode == "access":
        e = ana.era(s["era"], month=m)
        t = e["connector_time_h"]
        return _paint(
            project, np.where(np.isfinite(t), t, np.nan), 0, 72, land, land & ~np.isfinite(t), 0.7
        )
    rgb = _relief_gray(project).astype(np.float64)
    rgb = 0.6 * rgb + 0.4 * 200.0
    return rgb.clip(0, 255).astype(np.uint8)


def _vectors_transport(project, mode, overlays):
    if mode == "access":
        return []
    ana = _ana(project)
    s = settings(project)
    m = _month(project, overlays)
    r = ana.rivers(s["era"], vessel=s["vessel"], month=m, strict=s["strict"])
    links = ana.topo.links
    cx, cy = ana.ctx.x_km, ana.ctx.y_km
    st = np.minimum(r["screen"]["status_down"][:, m], r["screen"]["status_up"][:, m])
    shown = links.q >= MIN_Q_DRAWN  # display choice only: small streams are not drawn
    out = []
    for code, col in STATUS_RGB.items():
        sel = np.nonzero((st == code) & shown)[0]
        if not sel.size:
            continue
        xs = [np.array([cx[links.src[i]], cx[links.dst[i]]]) for i in sel.tolist()]
        ys = [np.array([cy[links.src[i]], cy[links.dst[i]]]) for i in sel.tolist()]
        out.append(
            VectorLayer(
                "lines",
                xs,
                ys,
                col,
                2.5 if code == 0 else 1.8,
                True,
                f"nav_{code}",
                style="solid" if code == 0 else ("dash" if code == 1 else "dot"),
            )
        )
    one_way = np.nonzero(
        (r["screen"]["status_down"][:, m] == 0) & (r["screen"]["status_up"][:, m] == 2)
    )[0]
    if one_way.size:
        out.append(
            VectorLayer(
                "points",
                cx[links.src[one_way]],
                cy[links.src[one_way]],
                (60, 120, 220),
                2.0,
                True,
                "downstream_only",
            )
        )
    if mode in ("interfaces", "rivers"):
        good = [c for c in r["interfaces"] if c["status"] == "candidate"]
        if good:
            out.append(
                VectorLayer(
                    "points",
                    cx[[c["hex"] for c in good]],
                    cy[[c["hex"] for c in good]],
                    (250, 250, 250),
                    3.5,
                    False,
                    "interfaces",
                )
            )
    if mode == "portages" and r["portages"]:
        xs = [np.array([cx[p["from_hex"]], cx[p["to_hex"]]]) for p in r["portages"]]
        ys = [np.array([cy[p["from_hex"]], cy[p["to_hex"]]]) for p in r["portages"]]
        out.append(VectorLayer("lines", xs, ys, (120, 60, 30), 1.8, True, "portages", style="dash"))
    return out


def _legend_transport(project, mode):
    s = settings(project)
    if mode == "access":
        items = _ramp_legend("время до водного пути (река, озеро, море) для эпохи", 0, 72, "ч")
    else:
        ana = _ana(project)
        r = ana.rivers(s["era"], vessel=s["vessel"], month=s["month"], strict=s["strict"])
        items = [
            LegendItem(
                f"судно: {r['vessel']}; месяц {s['month'] + 1}; "
                f"{'строгий' if s['strict'] else 'оптимистичный'} граф"
            )
        ]
        items += [
            LegendItem("проходимо по модели (оба направления)", STATUS_RGB[0]),
            LegendItem("условно: интервал глубины/течения/уклона", STATUS_RGB[1]),
            LegendItem("закрыто (причина в паспорте)", STATUS_RGB[2]),
            LegendItem("● только вниз по течению", (60, 120, 220)),
        ]
        if mode == "portages":
            items.append(LegendItem("пунктир: возможный волок (не водный путь)", (120, 60, 30)))
        items.append(
            LegendItem(f"русла с Q < {MIN_Q_DRAWN:g} м³/с не показаны (только отображение)")
        )
        items.append(LegendItem("гидравлика — прокси (нет промеров, фарватера и порогов)"))
    items.append(LegendItem(NOTE))
    return items


# -- «Геостратегия» --------------------------------------------------------------------------------


def _render_strategy(project, mode, overlays):
    ana = _ana(project)
    s = settings(project)
    st = ana.strategy(s["era"], month=s["month"])
    rgb = _relief_gray(project).reshape(-1, 3).astype(np.float64)
    rgb = 0.55 * rgb + 0.45 * 210.0
    crit = {f["feature_id"]: f["criticality"] for f in st["criticality"]["features"]}
    usage = st["criticality"]["usage_all"]
    for i, ft in enumerate(st["features"]):
        val = crit.get(ft["id"]) if mode == "criticality" else float(np.nan_to_num(usage[i]))
        if val is None or val <= 0:
            continue
        col = _ramp_rgb([val], 0, 0.3 if mode == "criticality" else 0.5)[0]
        rgb[ft["hexes"]] = col
    lay = project.layout
    return rgb.reshape(lay.height, lay.width, 3).clip(0, 255).astype(np.uint8)


def _vectors_strategy(project, mode, overlays):
    ana = _ana(project)
    s = settings(project)
    st = ana.strategy(s["era"], month=s["month"])
    cx, cy = ana.ctx.x_km, ana.ctx.y_km
    h = [a["hex"] for a in st["anchors"]]
    return [VectorLayer("points", cx[h], cy[h], (30, 30, 30), 3.0, True, "anchors")] if h else []


def _legend_strategy(project, mode):
    s = settings(project)
    items = _ramp_legend(
        "критичность αB+βD+γR" if mode == "criticality" else "использование путями B",
        0,
        0.3 if mode == "criticality" else 0.5,
    )
    items.append(
        LegendItem(f"OD: опорные точки эпохи {s['era']} (не города); ● опорная точка", (30, 30, 30))
    )
    items.append(
        LegendItem("ширина проливов < 1 гекса не разрешена; ранг условен по видимому окну")
    )
    items.append(LegendItem(NOTE))
    return items


# -- «Эпохи» ---------------------------------------------------------------------------------------


def _render_epochs(project, mode, overlays):
    ana = _ana(project)
    s = settings(project)
    land = _land(ana)
    e = ana.era(s["era"] if mode == "selected" else mode, month=s["month"])
    dev = e["development"]
    unk = land & ~np.isfinite(dev["base"])
    return _paint(project, dev["base"], 0, 100, land, unk)


def _legend_epochs(project, mode):
    s = settings(project)
    items = _ramp_legend(
        f"пригодность к освоению: {s['era'] if mode == 'selected' else mode} "
        "(баллы из 100, не вероятность)",
        0,
        100,
    )
    items.append(
        LegendItem(
            "штриховка: неизвестно (нет надёжной пресной воды в пределах дня пути)", (170, 170, 170)
        )
    )
    items.append(LegendItem("эпохи — альтернативы, не лестница; природа одна и та же"))
    items.append(LegendItem(NOTE))
    return items


_STAGE = "v50"
register_view(
    ViewSpec(
        id="civ_habitat",
        title="Цивилизация: обитаемость",
        stage=_STAGE,
        layers=("elevation_m",),
        modes=(
            Option("residence", "Классы пребывания"),
            Option("water", "Надёжность пресной воды"),
            Option("water_access", "Время до воды"),
            Option("hazards", "Опасности (прокси)"),
            Option("buildable", "Пригодная для застройки площадь"),
        ),
        note=NOTE,
        render=_render_habitat,
        legend=_legend_habitat,
    )
)
register_view(
    ViewSpec(
        id="civ_origin",
        title="Цивилизация: колыбель разумного вида",
        stage=_STAGE,
        layers=("elevation_m",),
        modes=(Option("screen", "Экран среды"), Option("dispersal", "Достижимость от кандидатов")),
        note=NOTE + "; условная пригодность среды, не место возникновения",
        render=_render_origin,
        legend=_legend_origin,
        vectors=_vectors_origin,
    )
)
register_view(
    ViewSpec(
        id="civ_economy",
        title="Цивилизация: хозяйство",
        stage=_STAGE,
        layers=("elevation_m",),
        modes=(
            Option("livelihood", "Выбранный уклад"),
            Option("wild_food", "Дикая пища"),
            Option("aquatic", "Пища вод"),
            Option("crops", "Земледелие (индекс)"),
            Option("irrigation", "Орошение (местное)"),
            Option("pasture", "Пастбища"),
            Option("domestication", "Дикие предки"),
        ),
        note=NOTE,
        render=_render_economy,
        legend=_legend_economy,
    )
)
register_view(
    ViewSpec(
        id="civ_resources",
        title="Цивилизация: сырьё и энергия",
        stage=_STAGE,
        layers=("elevation_m",),
        modes=(
            Option("raw", "Сырьё эпохи"),
            Option("metal", "Металлы"),
            Option("energy", "Энергия эпохи"),
            Option("hydro", "Гидроэнергия"),
        ),
        note=NOTE,
        render=_render_resources,
        legend=_legend_resources,
    )
)
register_view(
    ViewSpec(
        id="civ_transport",
        title="Цивилизация: транспорт и реки",
        stage=_STAGE,
        layers=("elevation_m",),
        modes=(
            Option("rivers", "Судоходность рек"),
            Option("access", "Доступ к водным путям"),
            Option("interfaces", "Береговые узлы"),
            Option("portages", "Волоки"),
        ),
        note=NOTE,
        render=_render_transport,
        legend=_legend_transport,
        vectors=_vectors_transport,
        months=True,
    )
)
register_view(
    ViewSpec(
        id="civ_strategy",
        title="Цивилизация: геостратегия",
        stage=_STAGE,
        layers=("elevation_m",),
        modes=(Option("criticality", "Критичность узлов"), Option("usage", "Использование путями")),
        note=NOTE,
        render=_render_strategy,
        legend=_legend_strategy,
        vectors=_vectors_strategy,
    )
)
register_view(
    ViewSpec(
        id="civ_epochs",
        title="Цивилизация: эпохи",
        stage=_STAGE,
        layers=("elevation_m",),
        modes=(
            Option("selected", "Выбранная эпоха"),
            Option("hunter_gatherer", "Охотники-собиратели"),
            Option("early_neolithic", "Ранний неолит"),
            Option("bronze_age", "Бронзовый век"),
            Option("classical_iron", "Античность"),
            Option("medieval_agrarian", "Средневековье"),
            Option("early_modern_oceanic", "Раннее новое время"),
            Option("early_industrial", "Ранняя индустрия"),
            Option("late_industrial", "Поздняя индустрия"),
            Option("modern_technical", "Современность"),
            Option("electrified_low_carbon", "Электрифицированная (сценарий)"),
        ),
        note=NOTE,
        render=_render_epochs,
        legend=_legend_epochs,
    )
)

CIV_VIEWS = (
    "civ_habitat",
    "civ_origin",
    "civ_economy",
    "civ_resources",
    "civ_transport",
    "civ_strategy",
    "civ_epochs",
)
