"""Map tab «Чудеса природы» (TZ 6.1.3 §7): black-and-white relief, the areas of the
catalogued features tinted by category and a mark for every point / line feature. Display
only: the catalogue is built once per project and cached; switching modes never rebuilds.
Potential features are hidden unless the overlay asks for them; the selected feature of the
catalogue dialog (``project._wonder_highlight``) is ringed."""

from __future__ import annotations

import numpy as np

from ..views import (
    LegendItem,
    Option,
    VectorLayer,
    ViewSpec,
    _relief_gray,
    id_rim,
    register_view,
)
from .catalog import CATEGORY_RU, build, visible

CATEGORY_RGB = {
    "relief": (150, 85, 45),
    "karst": (170, 160, 110),
    "volcanic": (205, 45, 30),
    "water": (35, 110, 220),
    "ice": (120, 200, 235),
    "aeolian": (235, 170, 40),
    "coast": (20, 160, 150),
    "marine": (40, 55, 160),
    "bio": (45, 150, 55),
    "geology": (140, 80, 160),
    "records": (230, 30, 140),
}
HIGHLIGHT_RGB = (255, 230, 0)


def _features(project, mode, overlays):
    cat = build(project)
    return visible(
        cat,
        category=mode or "all",
        show_potential="potential" in overlays,
        only_display="only_display" in overlays,
    )


#: polygons larger than this many hexes are drawn as a pale tint with an outline, so a
#: plateau or a mountain system never hides the relief and the smaller wonders inside it
BIG_POLYGON = 40


def _render(project, mode, overlays):
    rgb = _relief_gray(project).astype(np.float64)
    h, w = rgb.shape[:2]
    flat = rgb.reshape(-1, 3)
    polys = [f for f in _features(project, mode, overlays) if f["support"] == "polygon"]
    polys.sort(key=lambda f: -np.asarray(f["hexes"]).size)  # small ones on top
    ids = np.full(flat.shape[0], -1, dtype=np.int64)
    alpha = np.zeros(flat.shape[0])
    for i, f in enumerate(polys):
        hx = np.asarray(f["hexes"], dtype=np.int64)
        hx = hx[(hx >= 0) & (hx < flat.shape[0])]
        a = 0.6 if f["display"] else 0.35
        if hx.size > BIG_POLYGON:
            a = 0.2
        if f["status"] != "actual":
            a = 0.15
        ids[hx] = i
        alpha[hx] = a
    if polys:
        cols = np.array([CATEGORY_RGB.get(f["category"], (200, 200, 200)) for f in polys], float)
        rim = id_rim(ids.reshape(h, w), project.layout).ravel() & (ids >= 0)
        alpha = np.where(rim, np.maximum(alpha, 0.85), alpha)
        sel = ids >= 0
        a = alpha[sel][:, None]
        flat[sel] = (1 - a) * flat[sel] + a * cols[ids[sel]]
    return np.clip(flat, 0, 255).astype(np.uint8).reshape(h, w, 3)


def _vectors(project, mode, overlays):
    layers = []
    by_cat: dict = {}
    for f in _features(project, mode, overlays):
        if f["support"] == "polygon" and np.asarray(f["hexes"]).size > 3:
            continue  # areas are drawn as tints; small ones get a mark too
        key = (f["category"], bool(f["display"]), f["status"] == "actual")
        xs, ys = by_cat.setdefault(key, ([], []))
        xs.append(f["x_km"])
        ys.append(f["y_km"])
    for (c, disp, actual), (xs, ys) in sorted(by_cat.items()):
        layers.append(
            VectorLayer(
                "points",
                np.asarray(xs),
                np.asarray(ys),
                CATEGORY_RGB.get(c, (200, 200, 200)),
                size=4.5 if disp else 2.5,
                filled=actual,
                label=CATEGORY_RU.get(c, c),
            )
        )
    hid = getattr(project, "_wonder_highlight", None)
    if hid:
        f = next((f for f in build(project)["features"] if f["id"] == hid), None)
        if f is not None:
            layers.append(
                VectorLayer(
                    "points",
                    np.asarray([f["x_km"]]),
                    np.asarray([f["y_km"]]),
                    HIGHLIGHT_RGB,
                    size=9.0,
                    filled=False,
                    label="выбранный объект",
                )
            )
    return layers


def _legend(project, mode):
    cat = build(project)
    items = [LegendItem("Залитые области и точки — по категориям; крупные — рекорды (ранг ≤ 3)")]
    counts: dict = {}
    for f in cat["features"]:
        if f["status"] == "actual":
            counts[f["category"]] = counts.get(f["category"], 0) + 1
    for c, title in CATEGORY_RU.items():
        if c == "records" or counts.get(c):
            n = sum(1 for f in cat["features"] if "records" in f["categories"])
            items.append(
                LegendItem(f"{title}: {n if c == 'records' else counts[c]}", CATEGORY_RGB[c])
            )
    blocked = sum(1 for t in cat["types"].values() if t["status"] in ("unknown", "blocked"))
    items.append(
        LegendItem(
            f"Охват рангов: {'весь мир' if cat['scope'] == 'world' else 'окно карты'}; "
            f"типов без данных или заблокировано: {blocked}"
        )
    )
    items.append(LegendItem("Пустой кружок — потенциальный объект (не доказан)"))
    return items


register_view(
    ViewSpec(
        id="wonders",
        title="Чудеса природы",
        stage="v50",
        layers=("elevation_m", "land_mask"),
        modes=(Option("all", "Все категории"),)
        + tuple(Option(c, t) for c, t in CATEGORY_RU.items()),
        overlays=(
            Option("only_display", "Только выдающиеся (ранг ≤ 3 или P ≥ 0,99)", True),
            Option("potential", "Потенциальные объекты", False),
        ),
        note="Редкие ландшафты и географические рекорды из уже рассчитанных данных; "
        "каталог, поиск и имена — «Вид → Чудеса природы и топонимика…»",
        render=_render,
        legend=_legend,
        vectors=_vectors,
    )
)
