"""Map tabs of TZ 6.1: «Ландшафты», «Районирование», «Побережья и море».

Display only: every colour is read from the cached atlas (built once per natural snapshot
and view); zoom, tab switches and legends never recompute anything. Unknown areas are
hatched grey (two greys in alternate hexes), mosaics are drawn paler, never as an invented
sub-hex pattern."""

from __future__ import annotations

import math

import numpy as np

from ..views import (
    LegendItem,
    Option,
    VectorLayer,
    ViewSpec,
    _relief_gray,
    _shade,
    id_colors,
    mask_rim,
    register_view,
)
from . import get_atlas
from .atlas import FACET_BASE, UNKNOWN_CLASS
from .morphometry import TERRAIN_CLASSES

COVER_RGB = {
    "forest": (40, 110, 55),
    "woodland": (95, 150, 70),
    "grassland": (190, 205, 120),
    "savanna": (210, 185, 110),
    "shrubland": (150, 150, 90),
    "tundra": (150, 165, 145),
    "sparse": (215, 200, 165),
    "bare": (205, 200, 195),
    "wet_vegetation": (70, 150, 140),
    "forest_steppe": (160, 185, 95),
    "forest_tundra": (110, 140, 115),
    "other": (170, 170, 170),
}
SPECIAL_RGB = {
    "ice": (245, 248, 252),
    "lava": (110, 45, 35),
    "dune": (235, 190, 110),
    "salt": (240, 225, 230),
    "peat": (95, 110, 80),
    "inland_water": (70, 130, 210),
    "estuary": (90, 160, 190),
}
TERRAIN_RGB = {
    "plain": (200, 210, 150),
    "hills": (190, 170, 120),
    "plateau": (215, 160, 95),
    "foothills": (170, 140, 100),
    "mountains": (130, 95, 80),
    "valley_floor": (150, 200, 140),
    "basin_floor": (225, 210, 150),
    "escarpment": (180, 80, 60),
    "coastal_lowland": (160, 215, 190),
    "other": (170, 170, 170),
}
GENESIS_RGB = {
    "fluvial": (90, 150, 210),
    "lacustrine": (110, 180, 200),
    "glacial": (180, 200, 235),
    "glaciofluvial": (150, 190, 220),
    "aeolian": (230, 190, 110),
    "marine": (60, 120, 170),
    "tectonic": (170, 90, 80),
    "volcanic": (150, 60, 50),
    "karst": (200, 200, 160),
    "periglacial": (160, 180, 190),
    "mass_movement": (160, 130, 100),
    "weathering": (190, 160, 120),
    "biogenic": (100, 150, 90),
    "mixed": (170, 150, 170),
}
THERMAL_RGB = {
    "polar": (150, 190, 220),
    "temperate": (60, 120, 180),
    "subtropical": (40, 110, 170),
    "tropical": (20, 90, 160),
}
BOTTOM_RGB = {
    "shelf": (120, 190, 210),
    "slope": (80, 140, 190),
    "rise": (70, 115, 175),
    "abyssal_plain": (40, 70, 140),
    "abyssal_hills": (55, 80, 150),
    "ridge": (150, 110, 170),
    "trench": (20, 25, 70),
    "seamount": (190, 130, 90),
    "guyot": (200, 150, 100),
    "canyon": (90, 60, 120),
    "oceanic_plateau": (110, 130, 170),
    "other": (90, 100, 120),
}
COAST_RGB = {
    "fjord": (60, 60, 160),
    "cliff": (120, 70, 50),
    "sandy_beach": (235, 210, 130),
    "gravel_beach": (170, 160, 140),
    "barrier_lagoon": (100, 190, 200),
    "delta": (90, 160, 70),
    "estuary": (60, 150, 160),
    "reef": (240, 120, 140),
    "mangrove": (30, 110, 60),
    "tidal_flat": (160, 140, 110),
    "ice_front": (230, 240, 250),
    "other": (150, 150, 150),
}


def _class_rgb(atlas, c: int):
    """A colour of a class from its confirmed tokens: special surfaces first, then cover
    tinted by terrain; unnamed facet keys use the same token rules."""
    cat = atlas.catalog
    if c == UNKNOWN_CLASS:
        return (150, 150, 150)
    if c >= FACET_BASE:
        row = atlas.facet_rows[c - FACET_BASE]
        tok = {a: cat.value(a, int(row[j + 1])) for j, a in enumerate(atlas.facet_axes)}
        dom = int(row[0])
    else:
        r = cat.rules[c]
        tok = {a: v[0] and cat.value(a, int(v[0])) for a, v in r.required.items()}
        dom = {"land": 1, "inland_water": 2, "estuary_water": 3, "marine_water": 4}[r.domain]
    if dom == 2:
        return SPECIAL_RGB["inland_water"]
    if dom == 3:
        return SPECIAL_RGB["estuary"]
    if dom == 4:
        return THERMAL_RGB.get(tok.get("ocean_thermal"), (40, 90, 160))
    if tok.get("ice") in ("ice_sheet", "mountain_glacier", "perennial_firn", "perennial_snow"):
        return SPECIAL_RGB["ice"]
    if tok.get("feat_lava") == "yes":
        return SPECIAL_RGB["lava"]
    if tok.get("feat_dune_field") == "yes" or tok.get("feat_coastal_dune") == "yes":
        return SPECIAL_RGB["dune"]
    if tok.get("feat_salt_flat") == "yes":
        return SPECIAL_RGB["salt"]
    if tok.get("substrate") == "peat":
        return SPECIAL_RGB["peat"]
    base = np.array(COVER_RGB.get(tok.get("cover"), (180, 175, 160)), dtype=np.float64)
    t = tok.get("terrain")
    if t in ("mountains", "escarpment"):
        base *= 0.72
    elif t in ("foothills", "hills"):
        base *= 0.86
    elif t == "plateau":
        base = 0.8 * base + 0.2 * np.array([230, 170, 100])
    # stable small hue jitter per class so neighbours of one family stay distinguishable
    jitter = id_colors(1, offset=(c % 97) / 97.0)[0].astype(np.float64)
    return tuple(int(v) for v in np.clip(0.88 * base + 0.12 * jitter, 0, 255))


def _paint_classes(project, atlas, cls_hex, share=None, mosaic=None):
    lay = project.layout
    shape = (lay.height, lay.width)
    rgb = _relief_gray(project).astype(np.float64)
    flat = rgb.reshape(-1, 3)
    uniq = np.unique(cls_hex)
    for c in uniq.tolist():
        m = cls_hex == c
        if c == UNKNOWN_CLASS:
            continue
        flat[m] = _class_rgb(atlas, int(c))
    unknown = cls_hex == UNKNOWN_CLASS
    has = atlas.hex["total_km2"] > 0
    parity = (
        (np.arange(flat.shape[0]) % lay.width + np.arange(flat.shape[0]) // lay.width) % 2
    ) == 0
    flat[unknown & has & parity] = (150, 150, 150)
    flat[unknown & has & ~parity] = (190, 190, 190)
    if mosaic is not None:
        mm = mosaic & ~unknown
        flat[mm] = 0.65 * flat[mm] + 0.35 * 255.0
    return flat.reshape(*shape, 3).clip(0, 255).astype(np.uint8)


def _terrain_hex(atlas):
    t = atlas.morph["terrain"].ravel()
    return t


def _render_land(project, mode, overlays):
    view = "potential" if mode == "potential" else "actual"
    atlas = get_atlas(project, view)
    lay = project.layout
    shape = (lay.height, lay.width)
    land = np.asarray(project.hydro.layers["land_mask"], dtype=bool)
    if mode in ("archetype", "potential"):
        rgb = _paint_classes(project, atlas, atlas.hex["dominant"], mosaic=atlas.hex["mosaic"])
    elif mode == "terrain":
        rgb = _relief_gray(project).copy()
        t = _terrain_hex(atlas).reshape(shape)
        for i, name in enumerate(TERRAIN_CLASSES):
            rgb[t == i] = TERRAIN_RGB[name]
        amb = atlas.morph["ambiguous"]
        rgb[amb & land] = (200, 120, 200)
    elif mode == "genesis":
        # the genesis covering the largest share of the hex area (known evidence only)
        rgb = _relief_gray(project).copy()
        sup = atlas.supports
        g = sup["codes"]["genesis"]
        cat = atlas.catalog
        n = sup["n_hex"]
        names = list(GENESIS_RGB)
        areas = np.stack(
            [
                np.bincount(
                    sup["hex"],
                    weights=sup["area_km2"] * (g == cat.code("genesis", nm)),
                    minlength=n,
                )
                for nm in names
            ]
        )
        best = np.argmax(areas, axis=0)
        has = areas.max(axis=0) > 0
        flat = rgb.reshape(-1, 3)
        for i, nm in enumerate(names):
            flat[has & (best == i)] = GENESIS_RGB[nm]
        rgb = flat.reshape(*shape, 3)
    elif mode == "diversity":
        rgb = _relief_gray(project).copy().astype(np.float64)
        e = atlas.hex["effective_types"].reshape(shape)
        t = np.clip((e - 1.0) / 3.0, 0, 1)
        col = np.stack([250 - 60 * t, 240 - 170 * t, 200 - 170 * t], axis=-1)
        ok = land & (atlas.hex["total_km2"].reshape(shape) > 0)
        rgb[ok] = col[ok]
        rgb = rgb.astype(np.uint8)
    else:  # coverage
        rgb = _relief_gray(project).copy().astype(np.float64)
        c = atlas.hex["known_coverage"].reshape(shape)
        col = np.stack([230 - 180 * c, 90 + 120 * c, 90 + 40 * c], axis=-1)
        ok = atlas.hex["total_km2"].reshape(shape) > 0
        rgb[ok] = col[ok]
        rgb = rgb.astype(np.uint8)
    rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
    reg = get_atlas(project, "actual") if view != "actual" else atlas
    if "regions" in overlays and reg is not None and reg.regions:
        lab = reg.regions["labels"]["land"][3].reshape(shape)
        _region_edges(rgb, lab, lay, 0.5)
    if "coast" in overlays:
        _shade(rgb, mask_rim(land, lay), 0.55)
    return rgb


def _region_edges(rgb, lab, layout, factor):
    from ..stages.raster import neighbor_index

    flat = lab.ravel()
    edge = np.zeros(flat.size, dtype=bool)
    for d in range(6):
        nb, ok = neighbor_index(layout, d)
        nb, ok = nb.ravel(), ok.ravel()
        edge |= ok & (flat >= 0) & (flat[nb] >= 0) & (flat[nb] != flat)
    _shade(rgb, edge.reshape(lab.shape), factor)


def _legend_land(project, mode):
    view = "potential" if mode == "potential" else "actual"
    atlas = get_atlas(project, view)
    items = []
    if atlas is None:
        return [LegendItem("атлас недоступен: нужны биомы 5.0 и топоклимат 4.7")]
    d = atlas.diagnostics
    if mode in ("archetype", "potential"):
        sup = atlas.supports
        land = sup["domain"] == 1
        tot = float(sup["area_km2"][land].sum()) or 1.0
        areas: dict[int, float] = {}
        for c, a in zip(sup["cls"][land].tolist(), sup["area_km2"][land].tolist(), strict=True):
            areas[c] = areas.get(c, 0.0) + a
        for c, a in sorted(areas.items(), key=lambda kv: -kv[1])[:16]:
            items.append(
                LegendItem(
                    f"{atlas.class_label(c)} — {100 * a / tot:.1f} % суши", _class_rgb(atlas, c)
                )
            )
        items.append(
            LegendItem(
                f"всего типов на суше: {len(areas)}; бледнее — мозаика "
                "(лидер < 60 % или разрыв с вторым < 15 %)"
            )
        )
        items.append(LegendItem("серая штриховка — нет данных (не «нет класса»)", (170, 170, 170)))
        if view == "potential":
            items.append(
                LegendItem(
                    "потенциал: без гарей и свежих вулканических пустошей, "
                    "рифы — по потенциалу владельца"
                )
            )
    elif mode == "terrain":
        for name in TERRAIN_CLASSES:
            items.append(LegendItem(name, TERRAIN_RGB[name]))
        items.append(
            LegendItem(
                "сиреневое — порог пересечён без подтверждающей структуры (неоднозначно)",
                (200, 120, 200),
            )
        )
    elif mode == "genesis":
        for name, col in GENESIS_RGB.items():
            items.append(LegendItem(name, col))
        items.append(
            LegendItem(
                "происхождение только по доказательствам владельцев; карст, "
                "термокарст, морские террасы — неизвестны (нет владельца)"
            )
        )
    elif mode == "diversity":
        items.append(LegendItem("эффективное число типов exp(H) в гексе: 1 (светлое) … 4+"))
    else:
        items.append(LegendItem("доля площади с известным классом: зелёное — полная"))
    m = d["morphometry"]
    items.append(
        LegendItem(
            f"масштабы: локальный — {m['local']}; мезо 100 км — {m['meso']}; "
            f"макро 400 км — {m['macro']}"
        )
    )
    items.append(LegendItem("внутри гекса положение участков не разрешено: показан состав"))
    return items


def _render_regions(project, mode, overlays):
    atlas = get_atlas(project)
    lay = project.layout
    shape = (lay.height, lay.width)
    level = int(mode[1:]) if mode.startswith("L") else 3
    rgb = _relief_gray(project).astype(np.float64)
    flat = rgb.reshape(-1, 3)
    if atlas and atlas.regions:
        for realm, alpha in (("land", 0.75), ("inland_water", 0.6), ("marine", 0.35)):
            lab = atlas.regions["labels"][realm][level]
            recs = atlas.regions["levels"][level]["records"]
            ok = lab >= 0
            if not ok.any():
                continue
            ids = np.unique(lab[ok])
            cols = id_colors(int(ids.max()) + 1, offset=0.11 * level)
            tone = cols[lab[ok]].astype(np.float64)
            if realm == "land":
                # tint toward the dominant class colour of the region
                dom = np.array(
                    [
                        _class_rgb(atlas, recs[i]["dominant_class"])
                        if recs[i]["dominant_class"] is not None
                        else (150, 150, 150)
                        for i in range(len(recs))
                    ],
                    dtype=np.float64,
                )
                tone = 0.45 * tone + 0.55 * dom[lab[ok]]
            flat[ok] = (1 - alpha) * flat[ok] + alpha * tone
    rgb = flat.reshape(*shape, 3).clip(0, 255).astype(np.uint8)
    if atlas and atlas.regions:
        for realm in ("land", "marine"):
            lab = atlas.regions["labels"][realm][level].reshape(shape)
            # the level's own borders light, the parent level's borders dark: the nesting
            # reads at a glance
            _region_edges(rgb, lab, lay, 0.72)
            if "parent" in overlays and level < 5:
                up = atlas.regions["labels"][realm][level + 1].reshape(shape)
                _region_edges(rgb, up, lay, 0.3)
    if "coast" in overlays:
        _shade(rgb, mask_rim(np.asarray(project.hydro.layers["land_mask"], bool), lay), 0.55)
    return rgb


def _legend_regions(project, mode):
    atlas = get_atlas(project)
    if atlas is None or not atlas.regions:
        return [LegendItem("районирование недоступно")]
    level = int(mode[1:]) if mode.startswith("L") else 3
    recs = atlas.regions["levels"][level]["records"]
    by = {}
    for r in recs:
        by.setdefault(r["realm"], []).append(r)
    from .passport import LEVEL_RU

    items = [LegendItem(f"уровень L{level}: {LEVEL_RU.get(level, '')}")]
    names = {"land": "суша", "inland_water": "внутренние воды", "marine": "море"}
    for realm, rs in by.items():
        items.append(LegendItem(f"{names[realm]}: {len(rs)} районов"))
    land = sorted(by.get("land", []), key=lambda r: -r["area_km2"])[:10]
    for r in land:
        c = r["dominant_class"]
        items.append(
            LegendItem(
                f"{atlas.class_label(c) if c is not None else '—'}: "
                f"{r['area_km2'] / 1e3:,.0f} тыс. км²".replace(",", " "),
                _class_rgb(atlas, c) if c is not None else None,
            )
        )
    items.append(
        LegendItem(
            "границы — смена района; связи суши только через общие стороны "
            "гексов, через воду районы не соединяются"
        )
    )
    items.append(LegendItem("районы аналитические, не административные; острова — отдельные"))
    return items


def _render_marine(project, mode, overlays):
    atlas = get_atlas(project)
    lay = project.layout
    shape = (lay.height, lay.width)
    rgb = _relief_gray(project).astype(np.float64)
    flat = rgb.reshape(-1, 3)
    cat = atlas.catalog
    if mode == "surface":
        sup = atlas.supports
        n = sup["n_hex"]
        sea = (sup["domain"] == 4) | (sup["domain"] == 3)
        cls = np.full(n, UNKNOWN_CLASS, dtype=np.int64)
        cls[sup["hex"][sea]] = sup["cls"][sea]
        for c in np.unique(cls[cls != UNKNOWN_CLASS]).tolist():
            flat[cls == c] = _surface_rgb(atlas, c)
    elif mode == "seafloor":
        sf = atlas.seafloor
        bf = sf["codes"]["bottom_form"]
        for name, col in BOTTOM_RGB.items():
            m = bf == cat.code("bottom_form", name)
            flat[sf["hex"][m]] = col
        for feat, col in (
            ("feat_vent", (250, 90, 40)),
            ("feat_kelp", (60, 140, 60)),
            ("feat_seagrass", (110, 190, 120)),
        ):
            m = sf["codes"][feat] == cat.code(feat, "yes")
            flat[sf["hex"][m]] = col
    rgb = flat.reshape(*shape, 3).clip(0, 255).astype(np.uint8)
    if "coast" in overlays:
        _shade(rgb, mask_rim(np.asarray(project.hydro.layers["land_mask"], bool), lay), 0.55)
    return rgb


def _surface_rgb(atlas, c):
    if c >= FACET_BASE or c < 0:
        return (60, 100, 160)
    rid = atlas.catalog.rules[c].id
    return {
        "M001": (235, 240, 250),
        "M002": (215, 230, 245),
        "M003": (180, 205, 230),
        "M004": (40, 160, 140),
        "M005": (120, 100, 180),
        "M006": (25, 60, 130),
        "M007": (150, 190, 220),
        "M008": (60, 120, 180),
        "M009": (20, 90, 160),
        "E001": (150, 170, 120),
        "E002": (90, 160, 190),
    }.get(rid, (60, 100, 160))


def _vectors_marine(project, mode, overlays):
    if mode != "shoreline" and "shoreline" not in overlays:
        return []
    atlas = get_atlas(project)
    sh = atlas.shoreline
    lay = project.layout
    hx, hy = lay.centers()
    cx, cy = hx.ravel(), hy.ravel()
    a, b = sh["land_hex"], sh["sea_hex"]
    mx, my = 0.5 * (cx[a] + cx[b]), 0.5 * (cy[a] + cy[b])
    dx, dy = cx[b] - cx[a], cy[b] - cy[a]
    norm = np.maximum(np.hypot(dx, dy), 1e-9)
    px, py = -dy / norm, dx / norm
    half = 0.5 * lay.spacing_km / math.sqrt(3.0)
    out = []
    cat = atlas.catalog
    for name, col in COAST_RGB.items():
        code = cat.code("coast_type", name)
        m = sh["token"] == code
        if not m.any():
            continue
        xs = [np.array([mx[i] - half * px[i], mx[i] + half * px[i]]) for i in np.nonzero(m)[0]]
        ys = [np.array([my[i] - half * py[i], my[i] + half * py[i]]) for i in np.nonzero(m)[0]]
        out.append(VectorLayer("lines", xs, ys, col, 3.0, True, f"coast_{name}"))
    m = sh["token"] == 0
    if m.any():
        xs = [np.array([mx[i] - half * px[i], mx[i] + half * px[i]]) for i in np.nonzero(m)[0]]
        ys = [np.array([my[i] - half * py[i], my[i] + half * py[i]]) for i in np.nonzero(m)[0]]
        out.append(
            VectorLayer("lines", xs, ys, (120, 120, 120), 1.5, True, "coast_unknown", style="dot")
        )
    return out


def _legend_marine(project, mode):
    atlas = get_atlas(project)
    items = []
    if mode == "surface":
        for rid, title in (
            ("M001", "шельфовый ледник"),
            ("M002", "устойчивый морской лёд"),
            ("M003", "сезонный лёд"),
            ("M004", "апвеллинг (модельная вертикальная скорость)"),
            ("M006", "олиготрофные воды (прокси)"),
            ("M007", "полярные открытые воды"),
            ("M008", "умеренные воды"),
            ("M009", "тропические воды"),
            ("E002", "эстуарные воды"),
        ):
            idx = next(r.index for r in atlas.catalog.rules if r.id == rid)
            items.append(LegendItem(title, _surface_rgb(atlas, idx)))
        items.append(
            LegendItem(
                "фронты не моделируются — неизвестны; поверхность и дно — "
                "разные классификации одного места"
            )
        )
    elif mode == "seafloor":
        for name, col in BOTTOM_RGB.items():
            items.append(LegendItem(name, col))
        items.append(LegendItem("гидротермы", (250, 90, 40)))
        items.append(LegendItem("ламинарии / морские травы (классы 5.0)", (60, 140, 60)))
        items.append(
            LegendItem("рифы: у владельца только потенциал — фактический риф не утверждается")
        )
    else:
        for name, col in COAST_RGB.items():
            items.append(LegendItem(name, col))
        items.append(
            LegendItem(
                "пунктир — тип берега не определён (например, пляж без данных о песке)",
                (120, 120, 120),
            )
        )
        sh = atlas.shoreline
        items.append(
            LegendItem(
                f"длина по сторонам гексов: {sh['length_km'].sum():,.0f} км "
                f"(масштаб измерения {sh['measurement_scale_km']:.1f} км); "
                f"участков одного типа: {sh['n_stretches']}".replace(",", " ")
            )
        )
    return items


register_view(
    ViewSpec(
        id="landscapes",
        title="Ландшафты",
        stage="v50",
        layers=("dominant_biome", "elevation_m"),
        modes=(
            Option("archetype", "Природные комплексы (фактические)"),
            Option("potential", "Природные комплексы (потенциальные)"),
            Option("terrain", "Морфология рельефа"),
            Option("genesis", "Происхождение"),
            Option("diversity", "Разнообразие (эффективное число типов)"),
            Option("coverage", "Полнота данных"),
        ),
        overlays=(
            Option("regions", "Границы провинций (L3)", True),
            Option("coast", "Берег", True),
        ),
        note="Комплексный природный ландшафт по совместным терраин-юнитам (6.1); только "
        "подтверждённые признаки",
        render=_render_land,
        legend=_legend_land,
    )
)
register_view(
    ViewSpec(
        id="natural_regions",
        title="Районирование",
        stage="v50",
        layers=("dominant_biome",),
        modes=tuple(
            Option(f"L{lv}", f"L{lv}: {name}")
            for lv, name in (
                (1, "ландшафтные единицы"),
                (2, "районы"),
                (3, "провинции"),
                (4, "области"),
                (5, "природные страны"),
            )
        ),
        overlays=(Option("parent", "Границы уровня выше", False), Option("coast", "Берег", True)),
        note="Связные вложенные природные районы L1–L5 (аналитические, не административные)",
        render=_render_regions,
        legend=_legend_regions,
    )
)
register_view(
    ViewSpec(
        id="coasts_marine",
        title="Побережья и море",
        stage="v50",
        layers=("marine_province",),
        modes=(
            Option("surface", "Поверхность моря"),
            Option("seafloor", "Морское дно"),
            Option("shoreline", "Типы берегов"),
        ),
        overlays=(Option("shoreline", "Линии берегов", False), Option("coast", "Берег", True)),
        note="Поверхность, дно и берег — независимые представления одного места",
        render=_render_marine,
        legend=_legend_marine,
        vectors=_vectors_marine,
    )
)
