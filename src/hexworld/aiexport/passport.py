"""The world passport ``00_WORLD.md`` (TZ 6.1.4 §6, §10): one Markdown file, UTF-8, LF,
the analyst prompt first, then the header, the short summary, the tables and the quality
footer. Deterministic templates only (no LLM, no wall clock); fitted into the character
budget of the profile without cutting a line."""

from __future__ import annotations

from . import core
from .collect import PROMPT_RU
from .core import fmt_num, fmt_share

STATUS_RU = {"ok": "есть", "missing": "нет", "stale": "устарел, исключён", "proxy": "прокси"}
INPUT_RU = {
    "E01": "геометрия и сетка",
    "E02": "рельеф и берег",
    "E03": "климат и почвы",
    "E04": "гидрография 6.1.2",
    "E05": "природа 5.5/6.1",
    "E06": "недра 5.5.1",
    "E07": "цивилизация 6.0.1",
    "E08": "чудеса 6.1.3",
    "E09": "имена",
    "E10": "опасности",
    "E11": "рендерер",
    "E12": "экспорт",
}


def _header(b) -> list:
    m = b.meta
    req = b.request
    w, h = m["grid"]
    x0, y0, x1, y1 = m["extent_km"]
    lines = [
        f"# Паспорт мира {m['world_id'] or '(без имени)'}",
        "",
        "## Задача для аналитика",
        "",
        (req.prompt or PROMPT_RU),
        "",
        "## Как читать",
        "",
        "Текст — источник чисел, карты — взаимное расположение. Не выводи по цвету "
        "недостающие данные и связи берегов. Обозначения: `?` нет данных, `—` неприменимо, "
        "`~` модельная оценка, `0` рассчитанный ноль, `≥` нижняя граница. Мир без "
        "цивилизаций: индексы — сценарный потенциал, не население и не вероятность. Доли — "
        "от указанного знаменателя (обычно суша охвата). Сектора A–H слева направо, 1–6 "
        "сверху вниз; это сетка поиска, не границы.",
        "",
        "| Поле | Значение |",
        "|---|---|",
        f"| Модель | HexWorld {m['product']}, генератор {m['generator']} |",
        f"| Ревизия снимка | {b.digests['natural'][:12]} (хэш природных слоёв) |",
    ]
    if m.get("seed"):
        lines.append(f"| Зерно | {m['seed']} |")
    lines += [
        f"| Охват | {m['scope_title']} |",
        f"| Сетка | {w}×{h} гексов, шаг {fmt_num(m['spacing_km'], 3)} км, гекс "
        f"{fmt_num(m['hex_area_km2'], 3)} км² |",
        f"| Протяжённость мира | {fmt_num(x1 - x0, 3)} × {fmt_num(y1 - y0, 3)} км; плоская карта, "
        "x на восток, y вниз; не WGS84 |",
        f"| Площадь охвата | {fmt_num(m['area_km2'], 3)} км²: суша "
        f"{fmt_share(m['land_km2'] / max(m['area_km2'], 1e-9))}, "
        f"океан {fmt_share(m['ocean_km2'] / max(m['area_km2'], 1e-9))}"
        + (
            f", лёд {fmt_share(m['ice_km2'] / max(m['land_km2'], 1e-9))} суши"
            if m["ice_km2"] is not None
            else ""
        )
        + " |",
    ]
    if m.get("lat"):
        lo, hi, top, bot = m["lat"]
        north = "север" if top > bot else "юг"
        lines.append(
            f"| Широта климата модели | {lo:.0f}…{hi:.0f}° (условная, для климата); "
            f"верх карты — {north} |"
        )
    else:
        lines.append("| Ориентация | верх карты (север модели не задан) |")
    lines += [
        f"| Эпохи | A — {b.eras['A'][1]} (`{b.eras['A'][0]}`), B — {b.eras['B'][1]} "
        f"(`{b.eras['B'][0]}`) |",
        "| Время | климат — многолетние нормы; судоходство — месяц анализа 6.0.1 |",
        "| Сценарий | природная сеть без построенных объектов (волоки и каналы — гипотезы) |",
        "",
    ]
    return lines


def _summary(b) -> list:
    lines = ["## Главное", ""] + [f"- {s}" for s in b.summary] + [""]
    if b.warnings:
        lines += ["Предупреждения: " + "; ".join(b.warnings) + ".", ""]
    return lines


def _footer(b, maps: list, hidden: list) -> list:
    ok = [f"{k} {INPUT_RU.get(k, k)}" for k, (st, _n) in sorted(b.inputs.items()) if st == "ok"]
    rows = [
        [k, INPUT_RU.get(k, k), STATUS_RU.get(st, st), note]
        for k, (st, note) in sorted(b.inputs.items())
        if st != "ok"
    ]
    lines = ["## Охват и качество", ""]
    lines += ["Входы в наличии: " + "; ".join(ok) + ".", ""]
    if rows:
        lines += core.md_table(["Вход", "Что", "Статус", "Примечание"], rows) + [""]
    cnt = []
    for k, title in (
        ("R", "районов"),
        ("V", "рек"),
        ("L", "озёр"),
        ("M", "сырьевых районов"),
        ("G", "узлов"),
        ("S", "морей"),
        ("C", "массивов"),
        ("O", "кандидатов"),
    ):
        shown = len(b.objects.get(k, []))
        total = b.counts.get(f"total_{k}")
        if total is None:
            continue
        cnt.append(f"{title} {shown} из {total}")
    lines.append(
        "Показано: " + ", ".join(cnt) + ". Выборка по нескольким независимым "
        "показателям; не показанное не означает отсутствующее."
    )
    lines.append("")
    if hidden:
        lines.append(
            "Метки, не уместившиеся на картах (marker_hidden): "
            + ", ".join(hidden)
            + "; их место — в таблицах (сектор)."
        )
        lines.append("")
    if maps:
        lines.append("Карты пакета (общая рамка, одинаковый масштаб и сектора):")
        for mp in maps:
            lines.append(f"- `{mp['file']}` — {mp['meaning']}")
        lines.append("")
    reg = []
    for k in "CSRVLMGOW":
        for o in b.objects.get(k, []):
            reg.append(f"{o.short_id}={o.source_id.split(':', 1)[1][:12]}")
    if reg:
        lines.append("Реестр исходных ID (действуют внутри пакета): " + "; ".join(reg) + ".")
        lines.append("")
    return lines


def render(b, maps: list, hidden: list) -> tuple:
    """Markdown text and the budget report; raises BudgetOverflow when the protected part
    does not fit the hard cap."""
    for k in "CSRVLMGOW":
        b.counts.setdefault(f"total_{k}", None)
    pre = _header(b) + _summary(b)
    post = _footer(b, maps, hidden)
    text, info = core.fit_budget(
        pre, b.sections, int(b.prof["text_target_chars"]), int(b.prof["text_cap_chars"]), post
    )
    return text, info
