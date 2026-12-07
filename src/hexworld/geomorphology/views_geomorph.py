"""Tab «Геоморфология» (GM-09 §9.1, §9.3).

Modes: relief types of G1 / G2 / G3 (one colour per family, thin borders separate
neighbours of the same type), named regions (deterministic distinct colours of adjacent
regions, never changing with zoom), local forms (ten geomorphons), morphometry (relief,
slope, TPI with units and radius) and quality. Colour over a black-and-white relief by
default; the ocean is muted. Hover / pin highlighting is drawn by the map widget from the
cached region index (``GeomorphAnalysis.outline``) - no recomputation on a hover.
"""

from __future__ import annotations

import numpy as np

from ..views import LegendItem, Option, VectorLayer, ViewSpec, _relief_gray, register_view
from . import ensure_analysis, get_analysis, surface_of
from .classify import FAMILIES, FAMILY_COLORS, FAMILY_RU
from .forms import FORM_COLORS, FORMS, FORMS_RU

ALPHA = 0.78
#: qualitative palette for named regions (Okabe-Ito + Tableau-like, colour-blind aware)
PALETTE = (
    (230, 159, 0),
    (86, 180, 233),
    (0, 158, 115),
    (240, 228, 66),
    (0, 114, 178),
    (213, 94, 0),
    (204, 121, 167),
    (148, 103, 189),
    (140, 86, 75),
    (127, 188, 65),
)

_MODES = (
    Option("types_g2", "Типы рельефа — регионы (G2)"),
    Option("types_g1", "Типы рельефа — области (G1)"),
    Option("types_g3", "Типы рельефа — подрегионы (G3)"),
    Option("named_g2", "Именованные регионы (G2)"),
    Option("named_g1", "Именованные области (G1)"),
    Option("named_g3", "Именованные подрегионы (G3)"),
    Option("forms", "Локальные формы (геоморфоны)"),
    Option("relief", "Расчленённость P90−P10 (мезо)"),
    Option("slope", "Средний уклон (плоскость по соседям)"),
    Option("tpi", "Относительная высота TPI (макро)"),
    Option("quality", "Достоверность"),
)


def level_of_mode(mode: str | None) -> int:
    if mode and mode[-2:] in ("g1", "g3"):
        return int(mode[-1])
    return 2


def _blend(base, col, mask, alpha=ALPHA):
    out = base.astype(np.float64)
    out[mask] = out[mask] * (1 - alpha) + np.asarray(col, np.float64)[mask] * alpha
    return out


def region_colors(res, level: int) -> np.ndarray:
    """Greedy colouring of the region adjacency graph in id order (deterministic)."""
    # level 3 shows unsplit G2 leaves through the projection: colour them too
    recs = [
        r
        for r in res.records[1:]
        if r["level"] == level or (level == 3 and r["level"] == 2 and r["not_subdivided"])
    ]
    col = {}
    for r in sorted(recs, key=lambda r: r["id"]):
        used = {col[j] for j, _l in r["neighbours"] if j in col}
        k = next((c for c in range(len(PALETTE)) if c not in used), r["id"] % len(PALETTE))
        col[r["id"]] = k
    lut = np.zeros((len(res.records), 3))
    for i, k in col.items():
        lut[i] = PALETTE[k]
    return lut


def _render(project, mode, overlays):
    res = ensure_analysis(project, surface=surface_of(project, overlays))
    lv = level_of_mode(mode)
    base = (
        _relief_gray(project)
        if "relief_bw" in overlays
        else np.full((*res.shape, 3), 200, np.uint8)
    )
    land = res.region_id[2] > 0
    rgb = base.astype(np.float64)
    if mode.startswith("types"):
        rid = res.region_id[lv]
        lut = np.zeros((len(res.records), 3))
        for r in res.records[1:]:
            lut[r["id"]] = FAMILY_COLORS[r["kind"]]
        rgb = _blend(base, lut[rid], land)
    elif mode.startswith("named"):
        lut = region_colors(res, lv)
        rgb = _blend(base, lut[res.region_id[lv]], land)
    elif mode == "forms":
        lut = np.array([FORM_COLORS[f] for f in FORMS], np.float64)
        rgb = _blend(base, lut[res.local_form], land)
    elif mode in ("relief", "slope", "tpi"):
        from ..hazards.views_hazards import YLORRD, _ramp

        if mode == "relief":
            v = np.nan_to_num(res.metrics["relief_meso"]) / 3000.0
            col = _ramp(v, YLORRD)
        elif mode == "slope":
            v = np.nan_to_num(res.metrics["grad_deg"]) / 3.0
            col = _ramp(v, YLORRD)
        else:
            t = np.clip(np.nan_to_num(res.metrics["tpi_macro"]) / 1500.0, -1, 1)
            col = np.where(
                t[..., None] >= 0,
                (1 - t[..., None]) * 247 + t[..., None] * np.array([178, 24, 43]),
                (1 + t[..., None]) * 247 - t[..., None] * np.array([33, 102, 172]),
            )
        rgb = _blend(base, col, land)
    elif mode == "quality":
        q = res.quality
        col = np.zeros((*res.shape, 3)) + (120, 190, 120)
        col[(q & 2) > 0] = (240, 200, 80)
        col[(q & 1) > 0] = (200, 200, 200)
        col[(q & 32) > 0] = (230, 120, 40)
        col[(q & 16) > 0] = (200, 40, 160)
        col[(q & 8) > 0] = (120, 120, 120)
        rgb = _blend(base, col, land)
    sea = ~land
    if "relief_bw" in overlays:
        rgb[sea] = rgb[sea] * 0.85 + 255 * 0.15  # muted ocean
    return np.clip(rgb, 0, 255).astype(np.uint8)


def _vectors(project, mode, overlays):
    res = get_analysis(project, surface_of(project, overlays))
    if res is None or "borders" not in overlays:
        return []
    from .geometry import boundary_lines

    lv = level_of_mode(mode)
    lines = boundary_lines(res, lv)
    out = []
    if lv == 3 and mode.startswith(("types", "named")):
        # the G2 borders stay visible (bolder) under the G3 subdivision
        out.append(
            VectorLayer(
                "lines",
                [x for x, _y in boundary_lines(res, 2)],
                [y for _x, y in boundary_lines(res, 2)],
                (25, 25, 25),
                1.6,
                label="geomorph_g2",
            )
        )
    out.append(
        VectorLayer(
            "lines",
            [x for x, _y in lines],
            [y for _x, y in lines],
            (40, 40, 40),
            0.9 if lv == 3 else 1.2,
            label=f"geomorph_g{lv}",
        )
    )
    return out


def _legend(project, mode):
    surf = surface_of(project)
    res = get_analysis(project, surf)
    lv = level_of_mode(mode)
    out = []
    if surf == "ice":
        out.append(LegendItem("Поверхность: лёд (ледниковый купол — не горы коренных пород)"))
    if mode.startswith("types"):
        out.append(LegendItem(f"Семейство рельефа, уровень G{lv}"))
        present = {r["kind"] for r in res.records[1:] if r["level"] == lv} if res else set()
        for f in FAMILIES:
            if not present or f in present:
                out.append(LegendItem(FAMILY_RU[f], FAMILY_COLORS[f]))
    elif mode.startswith("named"):
        n = sum(1 for r in res.records[1:] if r["level"] == lv) if res else 0
        out.append(LegendItem(f"Регионы уровня G{lv}: {n}; цвета различают соседей"))
    elif mode == "forms":
        out.append(LegendItem("Локальная форма (гекс-геоморфон, 6 направлений)"))
        for f in FORMS[1:]:
            out.append(LegendItem(FORMS_RU[f], FORM_COLORS[f]))
        if res:
            gm = res.manifest.get("geomorphons", {})
            out.append(
                LegendItem(
                    f"поиск {gm.get('search_km', 0):.0f} км, плоско < {gm.get('flat_deg', 0):.2f}°"
                )
            )
    elif mode in ("relief", "slope", "tpi"):
        from ..hazards.views_hazards import YLORRD

        if mode == "relief":
            r = res.metrics["radii_km"]["meso"] if res else 150
            out.append(LegendItem(f"P90 − P10 высот суши в круге R = {r:.0f} км, м"))
            vals = (0, 750, 1500, 2250, 3000)
        elif mode == "slope":
            out.append(LegendItem("Уклон плоскости по центрам гексов, ° (не крутизна склона)"))
            vals = (0, 0.75, 1.5, 2.25, 3.0)
        else:
            r = res.metrics["radii_km"]["macro"] if res else 500
            out.append(LegendItem(f"Высота над средней в круге R = {r:.0f} км, м"))
            out += [
                LegendItem("−1500 (ниже окружения)", (33, 102, 172)),
                LegendItem("0", (247, 247, 247)),
                LegendItem("+1500 (выше окружения)", (178, 24, 43)),
            ]
            return out
        for v, c in zip(vals, YLORRD, strict=True):
            out.append(LegendItem(f"{v:g}", c))
    elif mode == "quality":
        out += [
            LegendItem("Достоверность районирования"),
            LegendItem("достаточная", (120, 190, 120)),
            LegendItem("неоднозначный класс (близкие оценки)", (240, 200, 80)),
            LegendItem("мало поддержки (радиус < 4 шагов)", (200, 200, 200)),
            LegendItem("резкий перепад между гексами > 60 м/км", (230, 120, 40)),
            LegendItem("подозрительная плоская площадка (артефакт?)", (200, 40, 160)),
            LegendItem("нет высоты", (120, 120, 120)),
        ]
    out.append(LegendItem("Наведите курсор — контур региона; щелчок — закрепить, Esc — снять"))
    return out


register_view(
    ViewSpec(
        id="geomorphology",
        title="Геоморфология",
        stage="v4",
        layers=("elevation_m", "land_mask"),
        modes=_MODES,
        overlays=(
            Option("borders", "Границы регионов", True),
            Option("relief_bw", "Ч/б рельеф под цветом", True),
            Option("rivers", "Реки"),
            Option("ice_surface", "Поверхность льда вместо ложа (где есть ледниковый щит)"),
        ),
        note="Сплошное районирование суши: области G1, регионы G2, подрегионы G3; "
        "наведите курсор на сушу — выделится весь регион",
        render=_render,
        legend=_legend,
        vectors=_vectors,
    )
)
