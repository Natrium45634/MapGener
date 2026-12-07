"""Passport of a feature (ATL-06): a compact header and sections that say what is known,
what is estimated and what is not modelled. Values are metric records (unit, statistic,
status, coverage); linked objects are references (id, name, kind), not copies of their
passports. Hazard numbers come only from the hazard parts already computed and keep their
semantics (a probability of one event and horizon, the maximum over hexes, never a sum).
"""

from __future__ import annotations

import numpy as np

from . import metrics as M
from .build import KIND_RU, SCHEMES

MONTHS_RU = ("янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек")

UNIT_RU = {
    "km2": "км²",
    "km": "км",
    "m": "м",
    "degC": "°C",
    "mm/yr": "мм/год",
    "mm/month": "мм/мес",
    "km3/yr": "км³/год",
    "km3": "км³",
    "m3/s": "м³/с",
    "Mt C": "Мт C",
    "t": "т",
    "share": "",
    "1": "",
    "nat": "",
    "pH": "",
    "m/s": "м/с",
    "month": "мес",
    "yr": "лет",
}

STATUS_RU = {
    "known": "известно",
    "estimated": "оценка",
    "partial": "частично",
    "unknown": "нет данных",
    "not_applicable": "неприменимо",
    "invalid": "недостоверно",
    "stale": "устарело",
}


def fmt_value(v, unit="", digits=None) -> str:
    if v is None:
        return "—"
    if isinstance(v, bool):
        return "да" if v else "нет"
    if isinstance(v, (list, tuple)):
        return ", ".join(fmt_value(x, "", digits) for x in v)
    if unit == "share" and isinstance(v, (int, float, np.integer, np.floating)):
        return f"{100 * float(v):.1f}%"
    if isinstance(v, (int, float, np.integer, np.floating)) and float(v) == 0.0:
        s = "0"
    elif isinstance(v, (int, np.integer)):
        s = f"{int(v):,}".replace(",", " ")
    elif isinstance(v, float):
        a = abs(v)
        d = digits if digits is not None else (0 if a >= 100 else 1 if a >= 10 else 2 if a >= 1
                                               else 3)  # fmt: skip
        s = f"{v:,.{d}f}".replace(",", " ")
    else:
        return str(v)
    u = UNIT_RU.get(unit, unit)
    return f"{s} {u}".strip()


def row(label, m, metric_id="", note="", digits=None, scale=None) -> dict:
    """A passport row from a metric record (or a plain value)."""
    if not isinstance(m, dict):
        m = M.value(m, "")
    v = m.get("value")
    if scale is not None and isinstance(v, (int, float)):
        v = v * scale
    txt = fmt_value(v, m.get("unit", ""), digits)
    cov = m.get("coverage")
    st = m.get("status", "known")
    extra = []
    if st not in ("known",):
        extra.append(STATUS_RU.get(st, st))
    if cov is not None and cov < 0.999:
        extra.append(f"покрытие {100 * cov:.0f}%")
    if extra:
        txt += f" ({', '.join(extra)})"
    return {"label": label, "metric_id": metric_id, "text": txt, "value": M.finite(v)
            if not isinstance(v, list) else v, "unit": m.get("unit", ""), "status": st,
            "coverage": cov, "note": note or m.get("note") or m.get("method") or ""}  # fmt: skip


def _ref(f) -> dict:
    return {"feature_id": f.fid, "name": f.name, "kind": f.kind, "kind_ru": f.kind_ru}


def header(atlas, f) -> dict:
    path = []
    p = f.parent
    while p is not None:
        pf = atlas.features[p]
        path.insert(0, _ref(pf))
        p = pf.parent
    land = f.info.get("landmass")
    if land is not None:
        path.insert(0, _ref(atlas.features[land]))
    chips = []
    if f.anchor is not None:
        for s in ("landmass", "g1", "g2", "basin", "sea", "mountain", "landscape"):
            o = atlas.at(f.anchor[0], f.anchor[1], s)
            if o is not None and o.idx != f.idx and all(o.fid != x["feature_id"] for x in path):
                chips.append(dict(_ref(o), scheme=s, basis="гекс-якорь объекта"))
    loc = {}
    if f.anchor is not None:
        c, r = f.anchor
        loc = {"hex": [int(c), int(r)], "x_km": round(float(atlas._cx[r * atlas.shape[1] + c]), 2),
               "y_km": round(float(atlas._cy[r * atlas.shape[1] + c]), 2),
               "crs": "local-planar-km (x восток, y юг; не WGS84)"}  # fmt: skip
    return {
        "name": f.name,
        "aliases": [a for a in f.aliases if a and a != f.name],
        "kind": f.kind,
        "kind_ru": f.kind_ru,
        "feature_id": f.fid,
        "source": f.source,
        "world_id": atlas.world.get("world_id"),
        "snapshot_id": atlas.world.get("snapshot_id"),
        "geometry": f.geometry,
        "scheme": f.scheme,
        "scheme_ru": SCHEMES.get(f.scheme),
        "location": loc,
        "parent_path": path,
        "context": chips,
        "quality": list(f.quality),
        "named": f.named,
    }


def _sec(sid, title, known=(), estimated=(), not_modeled=(), links=()):
    return {"id": sid, "title": title, "known": [r for r in known if r],
            "estimated": [r for r in estimated if r], "not_modeled": list(not_modeled),
            "links": list(links)}  # fmt: skip


def _m(f, mid):
    return f.metrics.get(mid)


def _rows(f, spec):
    out = []
    for label, mid, *rest in spec:
        m = _m(f, mid)
        if m is not None:
            out.append(row(label, m, mid, *rest))
    return out


def size_section(atlas, f):
    known = _rows(f, [
        ("Число гексов", "cell_count"),
        ("Площадь (гексы целиком)", "area_km2"),
        ("Суша (доли гексов)", "dry_land_area_km2"),
        ("Внутренние воды", "inland_water_area_km2"),
        ("Море в гексах объекта", "ocean_area_km2"),
        ("Суша подо льдом (часть суши)", "ice_covered_land_km2"),
    ])  # fmt: skip
    est = []
    ol = atlas.outline(f.idx) if f.geometry in ("polygon", "group") else None
    if ol is not None and len(ol[0]):
        a, b = ol
        xs = np.concatenate([a[:, 0], b[:, 0]])
        ys = np.concatenate([a[:, 1], b[:, 1]])
        per = float(np.hypot(*(b - a).T).sum())
        known.append(
            row(
                "Граница (стороны гексов)",
                M.value(per, "km", "hex_edge_length", method="масштаб гекса"),
            )
        )
        est.append(
            row(
                "Габарит (bbox)",
                M.value(
                    [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())],
                    "km",
                    "bbox",
                    status="known",
                ),
                note="x_min, y_min, x_max, y_max (локальные км)",
            )
        )
        ar = (_m(f, "area_km2") or {}).get("value")
        if ar and per > 0:
            est.append(
                row(
                    "Компактность 4πA/P²",
                    M.value(4 * np.pi * ar / per**2, "1", status="estimated"),
                    note="зависит от масштаба гекса",
                )
            )
    coast = sum(
        (r["metrics"].get("border_km") or 0)
        for r in atlas.relations_of(f.idx, "adjacent_to")
        if r["scope"] == "coast"
    )
    if coast:
        known.append(row("Береговая линия (по сторонам гексов)", M.value(coast, "km",
                         "hex_edge_length", note="зависит от масштаба")))  # fmt: skip
    return _sec(
        "size",
        "Размер и форма",
        known,
        est,
        ["берег на подгексовом масштабе не моделируется"] if coast else [],
    )


def relief_section(atlas, f):
    known = []
    e = _m(f, "elevation_m")
    if e is not None:
        known.append(row("Средняя высота", e, "elevation_m"))
        for k, lab in (("min", "Минимум (гекс)"), ("p10", "P10"), ("median", "Медиана"),
                       ("p90", "P90"), ("max", "Максимум (гекс)")):  # fmt: skip
            if e.get(k) is not None:
                known.append(row(lab, M.value(e[k], "m"), f"elevation_m.{k}"))
    d = _m(f, "water_depth_m")
    if d is not None:
        known.append(row("Средняя глубина", d, "water_depth_m"))
        if d.get("max") is not None:
            known.append(row("Максимальная глубина (гекс)", M.value(d["max"], "m")))
    if f.kind.startswith("gm_"):
        from ..geomorphology.classify import FAMILY_RU

        rk = f.info.get("relief_kind")
        known.append(row("Тип рельефа", {"value": FAMILY_RU.get(rk, rk), "unit": ""}))
        if f.info.get("subtype"):
            known.append(row("Подтип", {"value": f.info["subtype"], "unit": ""}))
    # GM composition of a landmass / basin / landscape (overlaps with G2)
    comp: dict = {}
    for r in atlas.relations_of(f.idx, "overlaps"):
        o = r["b"] if r["a"] == f.idx else r["a"]
        of = atlas.features[o]
        if of.kind == "gm_g2" and r["scope"] in ("landmassxg2", "g2xbasin", "landscapexg2"):
            rk = of.info.get("relief_kind")
            comp[rk] = comp.get(rk, 0.0) + (r["metrics"].get("area_km2") or 0.0)
    est = []
    if comp:
        from ..geomorphology.classify import FAMILY_RU

        tot = sum(comp.values())
        for k, v in sorted(comp.items(), key=lambda t: -t[1])[:6]:
            est.append(
                row(
                    f"Рельеф: {FAMILY_RU.get(k, k)}",
                    M.value(v / tot, "share"),
                    note="доля площади G2-регионов этого типа",
                )
            )
    return _sec(
        "relief",
        "Рельеф",
        known,
        est,
        ["высоты — средние по гексу (25–75 км), не высоты пиков"] if e else [],
    )


def climate_section(atlas, f):
    known = []
    t = _m(f, "temperature_c")
    if t is not None:
        known.append(row("Средняя годовая температура", t, "temperature_c"))
        if t.get("warmest_month"):
            known.append(
                row(
                    "Самый тёплый месяц",
                    {
                        "value": f"{MONTHS_RU[t['warmest_month'] - 1]}"
                        f" · {fmt_value(t.get('warmest_c'), 'degC')}",
                        "unit": "",
                    },
                )
            )
            known.append(
                row(
                    "Самый холодный месяц",
                    {
                        "value": f"{MONTHS_RU[t['coldest_month'] - 1]}"
                        f" · {fmt_value(t.get('coldest_c'), 'degC')}",
                        "unit": "",
                    },
                )
            )
    known += _rows(f, [
        ("Осадки за год (средний слой)", "precip_mm_yr"),
        ("Объём осадков", "precip_volume_km3_yr"),
        ("Потенциальное испарение", "pet_mm_yr"),
        ("Индекс увлажнения P/PET", "aridity_index"),
        ("Сток (слой)", "runoff_mm_yr"),
        ("Объём местного стока", "runoff_volume_km3_yr"),
        ("Температура поверхности моря", "sst_c"),
        ("Месяцев с морским льдом", "sea_ice_months"),
    ])  # fmt: skip
    w = _m(f, "wind_surface")
    if w is not None and w.get("value") is not None:
        known.append(
            row(
                "Ветер: результирующий вектор",
                w,
                "wind_surface",
                note=f"дует к {w.get('direction_to_deg')}° (с {w.get('direction_from_deg')}°);"
                f" средняя скорость {fmt_value(w.get('mean_speed_ms'), 'm/s')}",
            )
        )
    kp = _m(f, "koppen_composition")
    est = []
    if kp is not None and kp.get("composition"):
        est.append(
            row(
                "Климатические типы (Кёппен)",
                {
                    "value": ", ".join(
                        f"{k} {100 * v:.0f}%" for k, v in list(kp["composition"].items())[:5]
                    ),
                    "unit": "",
                },
                note="адаптер Кёппена для землеподобного профиля",
            )
        )
    charts = {}
    tm, pm = _m(f, "temperature_monthly_c"), _m(f, "precip_monthly_mm")
    if tm is not None and tm.get("value"):
        charts["temperature_monthly_c"] = tm["value"]
    if pm is not None and pm.get("value"):
        charts["precip_monthly_mm"] = pm["value"]
    sec = _sec(
        "climate",
        "Климат",
        known,
        est,
        ["прогноз погоды по нормам не делается", "межгодовая изменчивость не показана"],
    )
    sec["charts"] = charts
    return sec


def biome_section(atlas, f):
    b = _m(f, "biome_composition")
    if b is None:
        return None
    known, est = [], []
    if b.get("value") is not None:
        known.append(row("Преобладающий биом", {"value": f"{b.get('dominant')} "
                         f"({100 * b['value']:.0f}%)", "unit": "", "coverage": b.get("coverage"),
                         "status": b.get("status")}))  # fmt: skip
        for k, v in list((b.get("composition") or {}).items())[:8]:
            est.append(row(k, M.value(v, "share"), note="доля площади суши с данными"))
    d = _m(f, "diversity_h")
    if d is not None and d.get("value") is not None:
        known.append(
            row(
                "Разнообразие биомов H / exp(H)",
                {"value": f"{d['value']:.2f} / {d.get('effective_count', 0):.1f}", "unit": ""},
                note="разнообразие классов, не число видов",
            )
        )
    return _sec("biomes", "Биомы", known, est,
                ["видовой состав и эндемизм требуют модуля биосферы",
                 "доминирующий биом — потенциальный/модельный покров"])  # fmt: skip


def soil_section(atlas, f):
    known = _rows(f, [
        ("Потенциальное плодородие (среднее)", "soil_fertility"),
        ("Доля почв с плодородием ≥ 0,6", "soil_fertility_ge_0_6_share"),
        ("pH (медиана)", "soil_ph"),
        ("Запас органического углерода", "soc_stock_mt"),
    ])  # fmt: skip
    if not known:
        return None
    ph = _m(f, "soil_ph")
    est = []
    if ph is not None and ph.get("p10") is not None:
        est.append(row("pH P10–P90", {"value": f"{ph['p10']:.1f}–{ph['p90']:.1f}", "unit": ""}))
    return _sec(
        "soils",
        "Почвы",
        known,
        est,
        ["урожайность не моделируется", "перевод C в CO₂ не выполняется"],
    )


def water_section(atlas, f):
    known, est, links = [], [], []
    if f.kind == "river":
        known += _rows(f, [
            ("Длина главного русла", "length_km"),
            ("Прямое расстояние исток–устье", "straight_distance_km"),
            ("Расход в устье", "discharge_m3s"),
            ("Годовой сток в устье", "discharge_volume_km3_yr"),
            ("Площадь водосбора", "catchment_area_km2"),
            ("Высота истока", "head_elevation_m"),
            ("Высота устья", "mouth_elevation_m"),
            ("Падение", "drop_m"),
            ("Приток извне окна", "imported_m3s"),
        ])  # fmt: skip
        est += _rows(f, [("Извилистость", "sinuosity")])
        i = f.info
        for lab, k in (("Порядок по Стралеру", "strahler"), ("Размер", "size_label"),
                       ("Режим", "regime"), ("Тип устья", "mouth_type"),
                       ("Притоков всех порядков", "n_tributaries_total")):  # fmt: skip
            if i.get(k) is not None:
                v = i[k]
                if k in ("regime", "mouth_type"):
                    from ..hydrography.model import MOUTH_RU, REGIME_RU

                    v = {**REGIME_RU, **MOUTH_RU}.get(v, v)
                known.append(row(lab, {"value": v, "unit": ""}))
        mm = _m(f, "discharge_monthly_m3s")
        sec = _sec(
            "water",
            "Гидрология",
            known,
            est,
            ["судоходность не моделируется", "водопады по средним высотам не выводятся"],
        )
        if mm is not None and mm.get("value"):
            sec["charts"] = {"discharge_monthly_m3s": mm["value"]}
        return sec
    if f.kind == "lake":
        for lab, k, u in (
            ("Площадь (реестр)", "area_km2", "km2"),
            ("Объём", "volume_km3", "km3"),
            ("Уровень", "level_m", "m"),
            ("Макс. глубина", "max_depth_m", "m"),
            ("Площадь водосбора", "catchment_area_km2", "km2"),
            ("Приток", "inflow_m3_s", "m3/s"),
            ("Сток", "outflow_m3_s", "m3/s"),
        ):
            if f.info.get(k) is not None:
                st = "known" if not (k == "max_depth_m" and not f.info[k]) else "invalid"
                known.append(row(lab, M.value(f.info[k], u, status=st)))
        for lab, k in (("Бессточное", "closed"), ("Сезонное", "seasonal"), ("Баланс", "balance"),
                       ("Происхождение", "origin"), ("Подледное", "subglacial")):  # fmt: skip
            if f.info.get(k) is not None:
                v = f.info[k]
                v = {True: "да", False: "нет", "open": "проточное", "closed": "бессточное",
                     "other": "прочее"}.get(v, v) if isinstance(v, (bool, str)) else v  # fmt: skip
                known.append(row(lab, {"value": v, "unit": ""}))
        return _sec("water", "Озеро", known, est,
                    ["солёность не моделируется — замкнутое озеро не считается пресным "
                     "автоматически"])  # fmt: skip
    if f.kind == "basin":
        i = f.info
        known.append(row("Тип стока", {"value": {"sea": "в море", "endorheic": "бессточный",
                         "window_edge": "за край окна"}.get(i.get("terminal"), i.get("terminal")),
                         "unit": ""}))  # fmt: skip
        if i.get("outlet_q_m3s") is not None:
            known.append(
                row(
                    "Расход в замыкающем створе",
                    M.value(i["outlet_q_m3s"], "m3/s", "outlet_section"),
                )
            )
        rivers = [atlas.features[r["a"]] for r in atlas.relations_of(f.idx, "member_of", "in")
                  if atlas.features[r["a"]].kind == "river"]  # fmt: skip
        known.append(row("Рек в бассейне (идентичности 6.1.2)", M.value(len(rivers), "1")))
        links += [
            _ref(x)
            for x in sorted(
                rivers, key=lambda x: -((_m(x, "discharge_m3s") or {}).get("value") or 0)
            )[:10]
        ]
        return _sec("water", "Водосбор", known, est,
                    ["водный баланс по месяцам — в разделе «Климат» (слой стока)",
                     "водохранилища не моделируются"], links)  # fmt: skip
    # area features: lakes and rivers linked through relations
    lakes = [atlas.features[r["a"]] for r in atlas.relations_of(f.idx, "located_in", "in")
             if atlas.features[r["a"]].kind == "lake"]  # fmt: skip
    src = [atlas.features[r["a"]] for r in atlas.relations_of(f.idx, "originates_in", "in")]
    mouths = [atlas.features[r["a"]] for r in atlas.relations_of(f.idx, "mouth_in", "in")]
    if lakes:
        known.append(row("Озёр", M.value(len(lakes), "1")))
    if src:
        known.append(row("Рек берут начало здесь", M.value(len(src), "1")))
    if mouths:
        known.append(row("Рек впадает сюда (уникальные устья)", M.value(len(mouths), "1")))
        q = sum(
            (_m(x, "discharge_m3s") or {}).get("value") or 0.0
            for x in mouths
            if not any(r["rel"] == "flows_to" for r in atlas.relations_of(x.idx, "flows_to", "out"))
        )
        known.append(row("Речной приток (сумма уникальных устьев)", M.value(q, "m3/s",
                         "sum_unique_outlets")))  # fmt: skip
    if not (lakes or src or mouths):
        return None
    big = sorted(src, key=lambda x: -((_m(x, "discharge_m3s") or {}).get("value") or 0))[:8]
    links += [_ref(x) for x in big] + [_ref(x) for x in lakes[:8]]
    return _sec("water", "Вода", known, est, [], links)


def minerals_section(atlas, f):
    pts = [atlas.features[r["a"]] for r in atlas.relations_of(f.idx, "located_in", "in")
           if atlas.features[r["a"]].kind == "mineral_system"]  # fmt: skip
    if f.kind == "mineral_system":
        i = f.info
        known = [row(lab, {"value": i.get(k), "unit": ""}) for lab, k in (
            ("Модель", "model_id"), ("Среда", "environment"), ("Морфология", "morphology"),
            ("Вмещающие породы", "host"), ("Статус открытия", "discovery_state"),
            ("Возраст, млн лет", "age_ma")) if i.get(k) is not None]  # fmt: skip
        known += _rows(f, [("Кровля тела", "depth_top_m"), ("Толща воды", "water_column_m"),
                           ("Толща льда", "ice_cover_m"), ("Масса минерализованной породы",
                                                           "rock_t")])  # fmt: skip
        est = [row(f"Содержание {c}", M.value(v["contained_t"], "t", "in_situ",
                                              status="estimated"),
                   note=f"группа неаддитивности: {v.get('not_additive_group')}")
               for c, v in (i.get("inventory") or {}).items()]  # fmt: skip
        return _sec(
            "minerals",
            "Минеральная система",
            known,
            est,
            [
                "экономические запасы не оцениваются (нет бортового содержания)",
                "наземные показатели к морским/подлёдным телам не применяются",
            ],
        )
    if not pts:
        return None
    env: dict = {}
    inv: dict = {}
    for p in pts:
        env[p.info.get("environment")] = env.get(p.info.get("environment"), 0) + 1
        for c, v in (p.info.get("inventory") or {}).items():
            inv[c] = inv.get(c, 0.0) + (v.get("contained_t") or 0.0)
    known = [row("Рудных систем (точки в границах)", M.value(len(pts), "1"))]
    known += [row(f"  среда: {k}", M.value(v, "1")) for k, v in sorted(env.items())]
    est = [row(f"Содержание {c} (сумма систем)", M.value(v, "t", "sum_within_commodity",
                                                       status="estimated"))
           for c, v in sorted(inv.items(), key=lambda t: -t[1])[:10]]  # fmt: skip
    links = [_ref(p) for p in sorted(pts, key=lambda p: p.fid)[:10]]
    return _sec("minerals", "Минералы", known, est,
                ["система учитывается в области гекса своего якоря один раз; распределение "
                 "массы тела между областями не моделируется",
                 "компоненты разных групп не складываются; не запасы"], links)  # fmt: skip


def hazards_section(atlas, f, project):
    if project is None or f.geometry not in ("polygon", "group"):
        return None
    try:
        from ..hazards import core
        from ..hazards.atlas import cached
    except Exception:  # noqa: BLE001
        return None
    mask = atlas.mask(f.idx)
    if not mask.any():
        return None
    known, nm = [], []
    v = cached(project, "volcano")
    if v and v.get("available"):
        r = np.asarray(v["exceedance_rate"][0], np.float64)[mask]
        p50 = core.prob_from_rate(r, 50)
        known.append(
            row(
                "Пеплопад ≥1 кг/м²: P за 50 лет, максимум по гексам",
                M.value(float(np.max(p50)), "share", "max_over_hexes"),
                note="вероятность одного события в гексе; не суммируется по территории",
            )
        )
        known.append(row("Доля площади с P(пеплопад ≥1 кг/м², 50 лет) ≥ 10%",
                         M.value(float((p50 >= 0.1).mean()), "share", "area_share_above",
                                 threshold=0.1)))  # fmt: skip
    else:
        nm.append("пеплопад: модель не рассчитана (это не нулевая опасность)")
    s = cached(project, "seismic")
    if s and s.get("available"):
        pga = np.asarray(s["pga_10in50_g"], np.float64)[mask]
        known.append(
            row(
                "PGA 10%/50 лет (прокси): медиана по площади",
                M.value(float(np.median(pga)), "g", "median_over_hexes"),
            )
        )
        known.append(
            row(
                "PGA 10%/50 лет (прокси): максимум",
                M.value(float(pga.max()), "g", "max_over_hexes"),
            )
        )
    else:
        nm.append("сейсмичность: модель не рассчитана")
    fl = cached(project, "vflows")
    if fl and fl.get("available"):
        lr = np.asarray(fl["lava_rate_per_yr"], np.float64)[mask]
        known.append(row("Доля площади, достижимой лавой (частота > 0)",
                         M.value(float((lr > 0).mean()), "share", "area_share_above",
                                 threshold=0.0)))  # fmt: skip
    if not known and not nm:
        return None
    return _sec(
        "hazards", "Природные опасности", known, [], nm + ["ущерб и население не оцениваются"]
    )


def relations_section(atlas, f):
    groups: dict = {}
    for r in atlas.relations_of(f.idx):
        other = r["b"] if r["a"] == f.idx else r["a"]
        o = atlas.features[other]
        direction = "→" if r["a"] == f.idx else "←"
        key = (r["rel"], r["scope"], direction)
        item = dict(_ref(o))
        for k in ("border_km", "area_km2", "fraction_of_a", "fraction_of_b", "length_km"):
            if r["metrics"].get(k) is not None:
                item[k] = r["metrics"][k]
        if r["a"] != f.idx and "fraction_of_a" in item:
            item["fraction_of_this"], item["fraction_of_other"] = item.get("fraction_of_b"), \
                item.get("fraction_of_a")  # fmt: skip
        elif "fraction_of_a" in item:
            item["fraction_of_this"], item["fraction_of_other"] = item.get("fraction_of_a"), \
                item.get("fraction_of_b")  # fmt: skip
        groups.setdefault(key, []).append(item)
    out = []
    for (rel, scope, d), items in sorted(groups.items()):
        items.sort(
            key=lambda x: (
                -(x.get("area_km2") or x.get("border_km") or x.get("length_km") or 0),
                x["feature_id"],
            )
        )
        out.append({"relation": rel, "scope": scope, "direction": d, "title": _rel_title(rel,
                    scope, d, f), "total": len(items), "items": items[:25],
                    "omitted": max(0, len(items) - 25)})  # fmt: skip
    return {"id": "relations", "title": "Связи", "groups": out}


def _rel_title(rel, scope, d, f):
    t = {
        ("parent_of", "→"): "Входят в состав",
        ("parent_of", "←"): "Входит в",
        ("member_of", "→"): "Член группы",
        ("member_of", "←"): "Члены",
        ("overlaps", "→"): "Пересекается с",
        ("overlaps", "←"): "Пересекается с",
        ("adjacent_to", "→"): "Граничит с",
        ("adjacent_to", "←"): "Граничит с",
        ("drains_to", "→"): "Сток в",
        ("drains_to", "←"): "Принимает сток",
        ("flows_to", "→"): "Впадает в реку",
        ("flows_to", "←"): "Притоки",
        ("originates_in", "→"): "Исток в",
        ("originates_in", "←"): "Здесь берут начало",
        ("mouth_in", "→"): "Устье в",
        ("mouth_in", "←"): "Сюда впадают",
        ("located_in", "→"): "Расположен в",
        ("located_in", "←"): "Внутри расположены",
    }.get((rel, d), rel)
    sc = {"coast": " (берег)", "lake_shore": " (берег озера)"}.get(scope, "")
    if scope.startswith("scheme:"):
        sc = ""
    elif "x" in scope and rel == "overlaps":
        sc = f" ({scope.replace('x', ' × ')})"
    return t + sc


def features_section(atlas, f):
    pts = [atlas.features[r["a"]] for r in atlas.relations_of(f.idx, "located_in", "in")
           if atlas.features[r["a"]].kind in ("natural_feature", "volcano")]  # fmt: skip
    if not pts:
        return None
    by: dict = {}
    for p in pts:
        t = p.info.get("type_ru") or p.kind_ru
        by[t] = by.get(t, 0) + 1
    known = [row(k, M.value(v, "1")) for k, v in sorted(by.items(), key=lambda t: -t[1])]
    named = [_ref(p) for p in pts if p.named][:10]
    return _sec(
        "features",
        "Особенности (реестр природных объектов)",
        known,
        [],
        ["объекты обнаружены детекторами, не вставлены вручную"],
        named,
    )


def limits_section(atlas, f, project=None):
    from .validate import validate

    items = [i for i in validate(atlas, project) if f.fid in i["features"]]
    nm = [f"{i['severity']}: {i['title']}" for i in items]
    q = [x for x in f.quality]
    miss = atlas.manifest.get("missing_sources") or {}
    nm += [f"нет данных: {k} — {v}" for k, v in miss.items()]
    return _sec(
        "limits",
        "Ограничения и качество",
        [row("Флаги качества", {"value": ", ".join(q) or "нет", "unit": ""})],
        [],
        nm,
    )


def get_passport(atlas, key, sections=None, project=None) -> dict:
    """The passport of a feature (``key``: id or index). ``sections`` limits the groups."""
    f = atlas.get(key)
    if f is None:
        raise KeyError(key)
    builders = [
        ("size", lambda: size_section(atlas, f)),
        ("relief", lambda: relief_section(atlas, f)),
        ("climate", lambda: climate_section(atlas, f)),
        ("water", lambda: water_section(atlas, f)),
        ("biomes", lambda: biome_section(atlas, f)),
        ("soils", lambda: soil_section(atlas, f)),
        ("minerals", lambda: minerals_section(atlas, f)),
        ("hazards", lambda: hazards_section(atlas, f, project)),
        ("features", lambda: features_section(atlas, f)),
        ("relations", lambda: relations_section(atlas, f)),
        ("limits", lambda: limits_section(atlas, f, project)),
    ]
    out = {"schema_version": atlas.manifest["schema_version"], "header": header(atlas, f),
           "sections": []}  # fmt: skip
    for sid, fn in builders:
        if sections is not None and sid not in sections:
            continue
        s = fn()
        if s is None:
            continue
        if sid not in ("relations",) and not (
            s.get("known") or s.get("estimated") or s.get("links") or s.get("charts")
        ):
            continue
        out["sections"].append(s)
    # point features: their own attributes first
    if f.geometry in ("point", "polygon_cells") and f.kind != "mineral_system":
        own = [row(k, m, k) for k, m in f.metrics.items()]
        own += [row(k, {"value": v, "unit": ""}) for k, v in f.info.items()
                if isinstance(v, (str, int, float)) and k not in ("cells",)]  # fmt: skip
        out["sections"].insert(0, _sec("attributes", KIND_RU.get(f.kind, f.kind).capitalize(),
                                       own))  # fmt: skip
    return out


def passport_text(p: dict) -> str:
    """Plain text of a passport (copy / Markdown export)."""
    h = p["header"]
    lines = [f"# {h['name']}", f"{h['kind_ru']} · {h['feature_id']}"]
    if h["parent_path"]:
        lines.append("Путь: " + " > ".join(x["name"] for x in h["parent_path"]))
    if h["context"]:
        lines.append("Контекст: " + "; ".join(f"{x['kind_ru']}: {x['name']}" for x in h["context"]))
    if h["location"]:
        loc = h["location"]
        lines.append(
            f"Гекс {loc['hex'][0]},{loc['hex'][1]} · x {loc['x_km']} км, y {loc['y_km']}"
            f" км ({loc['crs']})"
        )
    for s in p["sections"]:
        lines.append("")
        lines.append(f"## {s['title']}")
        if s["id"] == "relations":
            for g in s["groups"]:
                names = ", ".join(x["name"] for x in g["items"][:8])
                more = f" … (+{g['total'] - 8})" if g["total"] > 8 else ""
                lines.append(f"- {g['title']}: {names}{more}")
            continue
        for r in s.get("known", []):
            lines.append(f"- {r['label']}: {r['text']}")
        for r in s.get("estimated", []):
            lines.append(f"- {r['label']}: {r['text']}")
        for x in s.get("links", [])[:10]:
            lines.append(f"- → {x['name']} ({x['kind_ru']})")
        for x in s.get("not_modeled", []):
            lines.append(f"- не моделируется: {x}")
    return "\n".join(lines)
