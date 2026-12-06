"""Russian names and the hex-panel text of the lake inventory (TZ Mountain Lakes, sec. 10)."""

from __future__ import annotations

ORIGIN_RU = {
    "none": "нет",
    "glacial_scour": "ледникового выпахивания (щит)",
    "glacial_trough": "ледниковый трог",
    "cirque": "каровое",
    "moraine": "моренная запруда",
    "tectonic": "тектоническая",
    "volcanic": "вулканическая",
    "endorheic": "бессточная котловина",
    "fluvial": "речная (пойма, подпруда наносами)",
    "thermokarst": "термокарст",
    "seasonal_pan": "сезонное озеро сухой котловины",
    "other": "прочее",
}
REJECTION_RU = {
    "none": "",
    "drained_valley_floor": "яма среднего рельефа, но дно долины имеет сток (ущелье)",
    "sediment_filled": "засыпана наносами за один ледниковый цикл (аллювиальная равнина)",
    "shallow": "глубина меньше минимальной глубины озера",
    "evaporated": "бессточная, приток испаряется: сухая котловина",
    "subglacial": "под ледниковым щитом",
}
BALANCE_RU = {
    "open": "проточное (сток наружу)",
    "closed": "бессточное, уровень держит испарение",
    "seasonal": "сезонное: вода только в дождливый сезон",
}


def body_index(bodies) -> dict:
    return {int(b["id"]): b for b in bodies or ()}


def lake_lines(project, info: dict) -> list[str]:
    """Lines about the lakes of one hex for the hex panel (empty when there is nothing)."""
    from .inventory import ORIGINS, REJECTIONS

    hyd = getattr(project, "hydro", None)
    if hyd is None:
        return []
    out = []
    bid = info.get("lake_body_id")
    bodies = getattr(hyd, "lake_bodies", None) or []
    if bid is not None and bid >= 0:
        idx = getattr(project, "_lake_body_index", None)
        if idx is None or len(idx) != len(bodies):
            idx = body_index(bodies)
            try:
                project._lake_body_index = idx
            except AttributeError:
                pass
        b = idx.get(int(bid))
        if b is not None:
            kind = ORIGIN_RU.get(b.get("origin", "other"), "прочее")
            bal = BALANCE_RU.get(b.get("balance", ""), "")
            out.append(f"Озеро №{int(bid)}: {kind}.")
            out.append(
                f"Площадь {b.get('area_km2', 0):.0f} км², наибольшая глубина "
                f"{b.get('max_depth_m', 0):.0f} м, объём {b.get('volume_km3', 0):.2f} км³."
            )
            if bal:
                out.append(f"Водный баланс: {bal}.")
            if b.get("catchment_area_km2"):
                out.append(f"Водосбор {b['catchment_area_km2']:.0f} км².")
            if b.get("spill_level_m") is not None:
                out.append(
                    f"Порог перелива {b['spill_level_m']:.0f} м, глубина котловины до порога "
                    f"{b.get('depression_depth_m', 0):.0f} м."
                )
            if b.get("subglacial"):
                out.append("Подо льдом: в итоговой карте озеро не показано.")
            out.append(
                "Почему сохранено: котловина глубже порога наносов и водный баланс "
                "держит воду; возраст озера не моделируется."
            )
    frac = info.get("lake_fraction_total")
    n = info.get("lake_count")
    if n:
        dom = info.get("dominant_lake_type")
        dom = ORIGIN_RU.get(ORIGINS[dom], "") if dom is not None and dom < len(ORIGINS) else ""
        txt = f"Озёр в гексе: {int(n)}"
        if frac:
            txt += f", вода занимает {100 * frac:.1f} % площади"
        if dom:
            txt += f"; преобладают: {dom}"
        out.append(txt + ".")
    r = info.get("lake_rejection_reason")
    if r and r < len(REJECTIONS):
        out.append("Крупного озера нет: " + REJECTION_RU[REJECTIONS[r]] + ".")
    return out
