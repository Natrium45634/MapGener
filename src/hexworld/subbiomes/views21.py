"""Polar 2.1 display modes of the «Биомы» tab (§4.5, §7): the cartographic hierarchy of the
cold-barren sub-types over the ordinary biome map.

* «Подбиомы — авто»: far zoom - the exact parent colour; middle - regional shades
  (``regions.stages`` ``regional``, small display components in the parent colour); near -
  the confirmed local dominants (``detail``). The tier comes from the real hex diameter on
  screen (the map passes ``lod:<px>``); it changes the drawing only.
* «Подбиомы — все»: the confirmed dominants at any zoom (``detail``).
* «Состав гекса»: the exact area shares of the exclusive surface classes of each hex
  blended with the parent colour (unclassified / unknown area keeps the parent colour).
* «Поверхность ледников»: glacier surface facies in blue-white tones (never the grey of the
  open barren).
* «Модификаторы»: wind-scoured ground, snow-patch mosaic and dry permafrost (overlapping
  modifiers; shown where they cover most of the hex's barren land - never extra area).

Every swatch is the 2.1 prototype moved onto the actual parent colour in OKLab
(``regions.adapted_palette``); the base biome colours are never changed.
"""

from __future__ import annotations

import numpy as np

from ..views import LegendItem
from . import regions as G
from . import registry as R
from .catalog import MIXED, STATUS_ACTUAL, build

MODE_TITLES = {
    "sub_auto": "Подбиомы — авто (по масштабу)",
    "sub_surface": "Подбиомы — все",
    "sub_comp": "Состав гекса (доли подтипов)",
    "sub_ice": "Поверхность ледников",
    "sub_mod": "Модификаторы: выдувание, снежники, сухая мерзлота",
}
ICE_ORDER = (
    "ICE_DEBRIS_COVER",
    "ICE_MARGIN_MORAINE_MOSAIC",
    "ICE_BLUE_ABLATION",
    "ICE_CRYOCONITE_HABITAT",
    "ICE_CREVASSE_ZONE",
    "ICE_WIND_GLAZED",
    "ICE_FIRN_FIELD",
)
MOD_ORDER = ("POLAR_WIND_SCOURED", "POLAR_SNOWPATCH_MOSAIC", "POLAR_DRY_PERMAFROST")
MOD_SHARE = 0.5
ICE_RGB = np.array([236.0, 242.0, 247.0])
TIER_RU = {0: "родительский цвет", 1: "региональные оттенки", 2: "подробные подтипы"}


def _lod_token(overlays) -> tuple[int, float] | None:
    """``(tier, px)`` from the map's ``"lod:<tier>:<px>"`` token (``"lod:<px>"`` also
    accepted: the tier then comes from the thresholds without hysteresis)."""
    for t in overlays:
        if isinstance(t, str) and t.startswith("lod:"):
            parts = t.split(":")[1:]
            try:
                if len(parts) == 2:
                    return int(parts[0]), float(parts[1])
                px = float(parts[0])
                return G.tier_of(px), px
            except ValueError:
                return None
    return None


def _lod(overlays) -> float | None:
    tok = _lod_token(overlays)
    return None if tok is None else tok[1]


def tier(overlays) -> int:
    """Drawing tier; without a zoom token (export, tests) the detailed tier."""
    tok = _lod_token(overlays)
    return 2 if tok is None else tok[0]


def _base(project) -> tuple[np.ndarray, np.ndarray]:
    """Exact biome colours of every hex (``(N, 3)`` float) and the dominant land biome."""
    from ..biomes.registry import BIOME_RGB

    B = project.biomes.layers
    rgb = BIOME_RGB[B["dominant_biome"].astype(int)].reshape(-1, 3).astype(np.float64)
    dom = np.asarray(B["dominant_land_biome"]).ravel().astype(int)
    return rgb, dom


def _palettes(dom: np.ndarray) -> dict:
    from ..biomes.registry import BIOME_RGB

    return {int(b): G.adapted_palette(BIOME_RGB[int(b)]) for b in np.unique(dom)}


def _paint(rgb, dom, codes, mask, parent=None):
    """Colour hexes of ``mask`` by their type code: cold-barren parents (``parent``) with the
    2.1 palette moved onto the parent colour, other parents with the type's own colour."""
    cold = mask if parent is None else mask & parent
    for b, pal in _palettes(dom[cold]).items():
        m = cold & (dom == b)
        rgb[m] = pal[codes[m]]
    other = mask & ~cold
    if other.any():
        own = np.zeros((len(R.types()) + 1, 3))
        for t in R.types():
            own[R.index()[t["id"]]] = R.rgb(t["id"])
        rgb[other] = own[codes[other]]


def render(project, mode: str, overlays: frozenset) -> np.ndarray:
    H, W = project.biomes.layers["dominant_biome"].shape
    rgb, dom = _base(project)
    s = G.stages(project)
    parent = s["parent_group"] >= 0
    if mode in ("sub_auto", "sub_surface"):
        t = tier(overlays) if mode == "sub_auto" else 2
        if t >= 1:
            lab = s["regional"] if t == 1 else s["detail"]
            show = (lab > 0) & (lab != MIXED)
            if t == 1:
                show &= ~G.hidden_small(project, "regional", _lod(overlays) or 0.0)
            _paint(rgb, dom, lab, show, parent)
    elif mode == "sub_comp":
        _composition(project, rgb, dom, parent)
    elif mode == "sub_ice":
        _ice(project, rgb)
    elif mode == "sub_mod":
        _modifiers(project, rgb, dom, parent)
    out = np.clip(rgb, 0, 255).reshape(H, W, 3)
    land = np.asarray(project.hydro.layers["land_mask"], bool)
    if "hillshade" in overlays:
        from ..views import hillshade

        hs = hillshade(np.asarray(project.hydro.layers["elevation_m"], float), project.layout)
        out[land] *= (0.72 + 0.4 * hs[land])[:, None]
    out = np.clip(out, 0, 255).astype(np.uint8)
    if "coast" in overlays:
        from ..views import _shade, mask_rim

        _shade(out, mask_rim(land, project.layout), 0.4)
    return out


def _records(project, ids) -> dict:
    cat = build(project)
    want = set(ids)
    out = {}
    for hx, recs in cat["records"].items():
        for r in recs:
            if r["status"] == STATUS_ACTUAL and r["type"] in want:
                out.setdefault(hx, []).append(r)
    return out


def _composition(project, rgb, dom, parent):
    cat = build(project)
    land = cat["land_area_m2"]
    surf = {t["id"] for t in R.types() if t["axis"] == "surface"} | {"POLAR_CRYPTOGAM_BARREN"}
    code = R.index()
    pals = _palettes(dom[parent])
    for hx, recs in _records(project, surf).items():
        if not parent[hx] or land[hx] <= 0:
            continue
        pal = pals.get(int(dom[hx]))
        if pal is None:
            continue
        acc = np.zeros(3)
        used = 0.0
        seen = set()
        for r in recs:
            if r["type"] in seen or r["area_m2"] is None:
                continue
            seen.add(r["type"])
            f = min(r["area_m2"] / land[hx], 1.0 - used)
            if f <= 0:
                continue
            acc += f * pal[code[r["type"]]]
            used += f
        rgb[hx] = acc + (1.0 - used) * pal[0]


def _pick_first(project, order, share=None, parent=None):
    cat = build(project)
    land = cat["land_area_m2"]
    code = R.index()
    n = land.size
    out = np.zeros(n, dtype=np.int64)
    for hx, recs in _records(project, order).items():
        if parent is not None and not parent[hx]:
            continue
        best = None
        for r in recs:
            if share is not None:
                a = r["area_m2"]
                if a is None or land[hx] <= 0 or a < share * land[hx]:
                    continue
            p = order.index(r["type"])
            best = p if best is None or p < best else best
        if best is not None:
            out[hx] = code[order[best]]
    return out


def _ice(project, rgb):
    from .views615 import glacier_cover

    ice = glacier_cover(project) >= 0.5
    pick = _pick_first(project, ICE_ORDER)
    pal = np.zeros((len(R.types()) + 1, 3))
    for t in R.types():
        pal[R.index()[t["id"]]] = G.swatch(t["id"])
    rgb[ice] = ICE_RGB
    m = (ice | (pick > 0)) & (pick > 0)
    rgb[m] = pal[pick[m]]


def _modifiers(project, rgb, dom, parent):
    pick = _pick_first(project, MOD_ORDER, share=MOD_SHARE, parent=parent)
    m = pick > 0
    _paint(rgb, dom, pick, m, parent)


def legend(project, mode: str, overlays=frozenset()) -> list[LegendItem]:
    from ..biomes.registry import BIOME_RGB, BIOMES

    cat = build(project)
    s = cat["summary"]["types"]
    items: list[LegendItem] = []
    if mode == "sub_auto":
        tok = _lod_token(overlays)
        now = "" if tok is None else f"сейчас {TIER_RU[tok[0]]}; "
        items.append(
            LegendItem(
                f"Режим «авто»: {now}гекс < 4 px — цвет родителя, 4–12 px — региональные "
                "оттенки, ≥ 12 px — подробные подтипы; мелкие области регионального слоя "
                "(< 16 px²) показаны цветом родителя, их доли — в подсказке"
            )
        )
    if mode in ("sub_auto", "sub_surface", "sub_comp", "sub_mod"):
        polar = [b for b in BIOMES if b.id in ("barren_polar_rock", "tundra_polar_desert_sparse")]
        for b in polar:
            items.append(
                LegendItem(f"родитель: {b.ru}", tuple(int(v) for v in BIOME_RGB[BIOMES.index(b)]))
            )
        ref = BIOME_RGB[BIOMES.index(polar[0])] if polar else np.array([146, 153, 158])
        pal = G.adapted_palette(ref)
        ids = (
            G.FRAMEWORK + G.LINEAR + ("POLAR_CRYPTOGAM_BARREN",) if mode != "sub_mod" else MOD_ORDER
        )
        for tid in ids:
            v = s.get(tid, {})
            n_act = v.get("actual_hexes", 0)
            if not n_act:
                continue
            km2 = v.get("actual_area_km2") or 0.0
            area = ", " + f"{km2:,.0f}".replace(",", " ") + " км²" if km2 >= 1 else ""
            name = R.types()[R.index()[tid] - 1]["name_ru"]
            col = tuple(int(c) for c in pal[R.index()[tid]])
            items.append(LegendItem(f"  {name}: гексов {n_act}{area}", col))
        items.append(
            LegendItem(
                "Оттенки — подтипы поверхности внутри того же родительского биома (близкие "
                "серо-пепельные тона палитры 2.1, перенесённые на цвет родителя в OKLab); "
                "смешанный и неопределённый гекс — цвет родителя; площади — точные доли"
            )
        )
    if mode == "sub_ice":
        items.append(LegendItem("ледник без отдельной фации", tuple(int(v) for v in ICE_RGB)))
        for tid in ICE_ORDER:
            v = s.get(tid, {})
            if not v.get("actual_hexes"):
                continue
            name = R.types()[R.index()[tid] - 1]["name_ru"]
            items.append(
                LegendItem(
                    f"{name}: гексов {v['actual_hexes']}", tuple(int(c) for c in G.swatch(tid))
                )
            )
        items.append(LegendItem("надледниковые озёра — нет модели (не рисуются)"))
    return items
