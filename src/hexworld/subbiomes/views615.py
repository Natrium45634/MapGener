"""Sub-biome display modes of the «Биомы» map tab (TZ 6.1.5 §9).

Display only: the catalogue (``catalog.build``) is computed once per project and cached;
switching modes never reclassifies. Land without a sub-type keeps a muted colour of its
parent 5.0 biome, so the sub-types stand out without hiding the biome map. A mixed hex
(no class reaches the display dominance) is a blend of its leading class and the parent
colour. Local types whose area is unknown or far below a hex are drawn as marks, not
fills - a 10 m strip never paints a whole 75 km hex.
"""

from __future__ import annotations

import numpy as np

from ..views import LegendItem, VectorLayer
from . import registry as R
from .catalog import MIXED, STATUS_ACTUAL, STATUS_POTENTIAL, build

MODES = {
    "sub_surface": "Подбиомы поверхности",
    "sub_local": "Локальные экосистемы",
    "sub_geo": "Геотермальные зоны",
    "sub_cryo": "Мерзлота и лёд",
}

#: types of each mode in priority order (rarer / more specific first)
LOCAL_TYPES = (
    "POLAR_ORNITHOGENIC_OASIS",
    "POLAR_GEOTHERMAL_OASIS",
    "POLAR_OASIS",
    "POLAR_MELTWATER_MOSS",
    "POLAR_SNOWBED_COMMUNITY",
    "POLAR_PERMAFROST_LAKE_MOSAIC",
    "POLAR_CRYPTOGAM_BARREN",
)
GEO_TYPES = (
    "GEO_GEYSER_MUDPOT_FIELD",
    "GEO_MINERAL_TERRACES",
    "GEO_HOT_SPRING_POOL",
    "GEO_SUBGLACIAL_MARGIN",
    "POLAR_GEOTHERMAL_OASIS",
    "GEO_WARM_FEN",
    "GEO_WARM_GRASS_HERB",
    "GEO_THERMAL_MOSS_HEATH",
    "GEO_FUMAROLE_SULFUR_FIELD",
    "GEO_ACID_ALTERED_BARREN",
    "GEO_THERMOPHILE_MAT",
    "GEO_THERMAL_OUTFLOW",
    "GEO_WARM_GROUND_BARREN",
)
CRYO_TYPES = (
    "POLAR_NUNATAK_PATCH",
    "ICE_CRYOCONITE_HABITAT",
    "ICE_BLUE_ABLATION",
    "ICE_DEBRIS_COVER",
    "ICE_MARGIN_MORAINE_MOSAIC",
    "ICE_CREVASSE_ZONE",
    "POLAR_MORAINE_DESERT",
    "POLAR_PERMAFROST_LAKE_MOSAIC",
    "POLAR_PATTERNED_GROUND",
    "POLAR_DRY_PERMAFROST",
)
#: a type is a fill in a hex only when its area is at least this share of the land of the
#: hex; smaller (or unknown) areas are marks
FILL_SHARE = 0.05
GLACIER_RGB = np.array([228, 238, 245], dtype=np.float64)
PERMAFROST_RGB = np.array([196, 184, 205], dtype=np.float64)


def _parent_muted(project) -> np.ndarray:
    from ..biomes.registry import BIOME_RGB

    B = project.biomes.layers
    rgb = BIOME_RGB[B["dominant_biome"].astype(int)].astype(np.float64)
    grey = rgb.mean(axis=-1, keepdims=True)
    land = np.asarray(project.hydro.layers["land_mask"], bool)[..., None]
    # land: a light, nearly neutral hint of the biome; water: a flat dark slate
    return np.where(land, 0.15 * rgb + 0.85 * (0.4 * grey + 0.6 * 225.0), 0.3 * grey + 70.0)


def _type_rgb() -> np.ndarray:
    out = np.zeros((len(R.types()) + 1, 3), dtype=np.float64)
    for i, t in enumerate(R.types(), start=1):
        out[i] = R.rgb(t["id"])
    return out


def _pick(cat, ids, land_area, fill_only: bool):
    """Per hex the first type of ``ids`` that is actually present (and, for a fill, large
    enough); 0 where none."""
    code = R.index()
    n = cat["display"].size
    out = np.zeros(n, dtype=np.int16)
    for hx, recs in cat["records"].items():
        best = None
        for r in recs:
            if r["status"] != STATUS_ACTUAL or r["type"] not in ids:
                continue
            if fill_only:
                a = r["area_m2"]
                if a is None or land_area[hx] <= 0 or a < FILL_SHARE * land_area[hx]:
                    continue
            p = ids.index(r["type"])
            if best is None or p < best:
                best = p
        if best is not None:
            out[hx] = code[ids[best]]
    return out


def _mode_types(mode: str) -> tuple:
    if mode == "sub_local":
        return LOCAL_TYPES
    if mode == "sub_geo":
        return GEO_TYPES
    if mode == "sub_cryo":
        return CRYO_TYPES
    return tuple(t["id"] for t in R.types() if t["axis"] == "surface") + ("POLAR_CRYPTOGAM_BARREN",)


def render(project, mode: str, overlays: frozenset) -> np.ndarray:
    cat = build(project)
    H, W = project.biomes.layers["dominant_biome"].shape
    base = _parent_muted(project).reshape(-1, 3)
    pal = _type_rgb()
    if mode == "sub_surface":
        disp = cat["display"].astype(int)
        lead = cat["lead"].astype(int)
        sel = (disp > 0) & (disp != MIXED)
        base[sel] = pal[disp[sel]]
        mix = (disp == MIXED) & (lead > 0)
        base[mix] = 0.55 * pal[lead[mix]] + 0.45 * base[mix]
    else:
        if mode == "sub_cryo":
            _cryo_base(project, base)
        pick = _pick(cat, _mode_types(mode), cat["land_area_m2"], fill_only=True)
        sel = pick > 0
        base[sel] = pal[pick[sel]]
    rgb = np.clip(base, 0, 255).astype(np.uint8).reshape(H, W, 3)
    if "coast" in overlays:
        from ..views import _shade, mask_rim

        land = project.hydro.layers["land_mask"]
        _shade(rgb, mask_rim(land, project.layout), 0.4)
    return rgb


def glacier_cover(project) -> np.ndarray:
    """Glacier-ice cover share of every hex, ``(N,)`` float 0..1."""
    B = project.biomes
    try:
        cov = B.layers.get("cover_glacier_ice")
    except AttributeError:
        cov = None
    if cov is None:
        u = B.units
        from ..biomes.registry import COVER_CLASSES

        gi = COVER_CLASSES.index("glacier_ice")
        n = int(np.asarray(B.layers["dominant_biome"]).size)
        w = np.asarray(u["unit_weight_hex"], dtype=np.float64)
        hx = np.asarray(u["unit_hex"], dtype=np.int64)
        g = np.bincount(hx, w * np.asarray(u["cover_fractions"])[:, gi], minlength=n)
        tot = np.bincount(hx, w, minlength=n)
        cov = np.divide(g, tot, out=np.zeros(n), where=tot > 0)
    return np.asarray(cov, dtype=np.float64).ravel()


def _cryo_base(project, base: np.ndarray) -> None:
    """Glacier ice pale white-blue, permafrost (potential >= 0.5) pale lilac."""
    cov = glacier_cover(project)
    try:
        pf = project.layer("permafrost_potential")
    except KeyError:
        pf = None
    if pf is not None:
        m = (np.asarray(pf).ravel() >= 0.5) & (cov < 0.5)
        base[m] = 0.5 * base[m] + 0.5 * PERMAFROST_RGB
    m = cov >= 0.5
    base[m] = 0.3 * base[m] + 0.7 * GLACIER_RGB


def vectors(project, mode: str, overlays: frozenset) -> list:
    """Marks of the small / unknown-area types of the mode; hollow marks for potential
    ones when the «potential» overlay is on."""
    if mode not in MODES or mode == "sub_surface":
        return []
    cat = build(project)
    ids = _mode_types(mode)
    land_area = cat["land_area_m2"]
    W = project.biomes.layers["dominant_biome"].shape[1]
    pts: dict = {}
    pot: dict = {}
    for hx, recs in cat["records"].items():
        for r in recs:
            t = r["type"]
            if t not in ids:
                continue
            if r["status"] == STATUS_POTENTIAL:
                pot.setdefault(t, []).append(hx)
                continue
            a = r["area_m2"]
            if a is None or land_area[hx] <= 0 or a < FILL_SHARE * land_area[hx]:
                pts.setdefault(t, []).append(hx)
    out = []
    for t in ids:
        for d, filled, size in ((pts, True, 3.5), (pot, False, 4.5)):
            if t not in d or (not filled and "sub_potential" not in overlays):
                continue
            hx = np.asarray(sorted(set(d[t])), dtype=np.int64)
            x, y = project.layout.center(hx % W, hx // W)
            name = R.types()[R.index()[t] - 1]["name_ru"]
            out.append(
                VectorLayer(
                    "points",
                    np.asarray(x, dtype=float),
                    np.asarray(y, dtype=float),
                    R.rgb(t),
                    size=size,
                    filled=filled,
                    label=name if filled else f"{name} (потенциально)",
                )
            )
    return out


def legend(project, mode: str) -> list[LegendItem]:
    cat = build(project)
    s = cat["summary"]["types"]
    items = []
    for t in _mode_types(mode):
        v = s.get(t, {})
        n_act, n_pot = v.get("actual_hexes", 0), v.get("potential_hexes", 0)
        if not (n_act or n_pot):
            continue
        name = R.types()[R.index()[t] - 1]["name_ru"]
        km2 = v.get("actual_area_km2") or 0.0
        area = ", " + f"{km2:,.0f}".replace(",", " ") + " км²" if km2 >= 1 else ""
        items.append(LegendItem(f"{name}: гексов {n_act}{area}; потенц. {n_pot}", R.rgb(t)))
    if mode == "sub_surface":
        items.append(LegendItem("смешанный гекс (нет класса ≥ 55 % суши) — смесь цветов"))
    if mode == "sub_cryo":
        items.append(LegendItem("ледник (лёд ≥ 50 % гекса)", tuple(GLACIER_RGB.astype(int))))
        items.append(LegendItem("мерзлота (потенциал ≥ 0,5)", tuple(PERMAFROST_RGB.astype(int))))
    blocked = cat["summary"].get("blocked_inputs") or {}
    items.append(
        LegendItem(
            "Подтипы — производные метки поверх биомов 5.0 (родительский биом не меняется); "
            "остальная суша — приглушённый цвет биома; значок в центре гекса — локальная "
            "среда меньше 5 % гекса или с нерассчитанной площадью (агрегат по гексу, а не "
            "место внутри него)"
        )
    )
    if blocked:
        items.append(LegendItem("Нет входных моделей: " + ", ".join(sorted(blocked))[:300]))
    return items
