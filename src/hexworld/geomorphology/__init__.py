"""World Intelligence 1.0 — analytical geomorphology and continuous land regionalisation.

A read-only analysis layer on top of a generated world (TZ "Analytical Geomorphology
1.0"): physically scaled morphometry, hex geomorphons, a G1 / G2 / G3 partition that
covers every land hex, region names, exact boundaries, passports, export and a validator.
Not to be confused with ``hexworld.geomorph`` (generator stages of relief and sea floor).

``get_analysis(project)`` returns the cached analysis of the current snapshot (or
``None`` before it is computed); ``ensure_analysis(project)`` computes it.
"""

from __future__ import annotations

import numpy as np

from .analysis import ANALYSIS_VERSION, LEVEL_RU, LEVELS, GeomorphAnalysis, analyse

__all__ = [
    "ANALYSIS_VERSION",
    "LEVELS",
    "LEVEL_RU",
    "GeomorphAnalysis",
    "analyse",
    "ensure_analysis",
    "get_analysis",
]


def _key(project) -> tuple:
    L = project.hydro.layers
    z = L["elevation_m"]
    # identity + cheap content probe: a changed final height invalidates the cache (T37)
    return (id(z), float(z.ravel()[:: max(1, z.size // 4096)].astype("float64").sum()))


def _attr(surface: str) -> str:
    return "_geomorphology" if surface == "ground" else "_geomorphology_" + surface


def has_ice_surface(project) -> bool:
    from .analysis import ice_surface_m

    s = ice_surface_m(project)
    if s is None:
        return False
    z = np.asarray(project.hydro.layers["elevation_m"], np.float64)
    land = np.asarray(project.hydro.layers["land_mask"], bool)
    return bool((land & np.isfinite(s) & (s > z + 1.0)).any())  # NaN off land is not ice


def surface_of(project, overlays=None) -> str:
    """The surface the geomorphology tab shows: ``ice`` when the overlay asks for it and the
    world has an ice sheet, else ``ground``. Remembered on the project (display state, never
    saved) so the hover lookup uses the same analysis as the picture."""
    if overlays is not None:
        surf = "ice" if "ice_surface" in overlays and has_ice_surface(project) else "ground"
        try:
            project._gm_surface = surf
        except AttributeError:
            pass
        return surf
    return getattr(project, "_gm_surface", "ground")


def get_analysis(project, surface: str = "ground"):
    """The analysis of the project's current snapshot, or ``None`` if not computed.

    ``surface`` (T11): ``ground`` (default, solid surface) or ``ice`` (ice-sheet surface);
    the two analyses are cached separately and never mixed."""
    if project is None or getattr(project, "hydro", None) is None:
        return None
    hit = getattr(project, _attr(surface), None)
    if hit is None or hit[0] != _key(project):
        return None
    return hit[1]


def ensure_analysis(project, report=None, surface: str = "ground"):
    """Compute (once per snapshot and surface) and cache the analysis on the project."""
    res = get_analysis(project, surface)
    if res is not None:
        return res
    res = analyse(project, report=report, surface=surface)
    try:
        setattr(project, _attr(surface), (_key(project), res))
    except AttributeError:
        pass
    return res


def ensure_full(project, report=None, surface: str = "ground"):
    """Zoning plus the P1 features (peaks, saddles, depressions, genetic hints)."""
    res = ensure_analysis(project, report, surface)
    from .features import compute_features

    compute_features(project, res)
    return res


def panel_rows(project, col: int, row: int, info: dict | None = None) -> list:
    """Rows of the base information panel (GM-09 §9.2): the region path of a land hex,
    an explicit note for the sea and lakes, «рассчитывается» before the analysis."""
    from .classify import FAMILIES as C_FAMILIES
    from .classify import FAMILY_RU
    from .forms import FORMS, FORMS_RU

    res = get_analysis(project)
    if res is None:
        return [("Геоморфология", "рассчитывается… (вкладка «Геоморфология»)")]
    info = info or {}
    rid2 = int(res.region_id[2][row, col])
    if rid2 <= 0:
        lake = info.get("lake_id", -1)
        if info.get("inland_water_mask") or (
            lake is not None and lake >= 0 and not info.get("land_mask", True)
        ):
            near = _shore_region(res, col, row)
            return [
                (
                    "Геоморфология",
                    "озёрный гекс; районирование суши не применяется"
                    + (f"; берег: {near}" if near else ""),
                )
            ]
        return [("Геоморфология", "морской гекс; районирование суши не применяется")]
    out = []
    g1, g2, g3 = res.path(col, row)
    out.append(("Область (G1)", g1["name"]))
    out.append(("Регион (G2)", g2["name"]))
    sub = g2.get("subtype")
    out.append(("Тип рельефа G2", FAMILY_RU[g2["kind"]] + (f" · {sub}" if sub else "")))
    if g3 is g2 or g3["id"] == g2["id"]:
        out.append(("Подрегион (G3)", "не выделен на этом разрешении"))
    else:
        out.append(("Подрегион (G3)", g3["name"]))
    form = FORMS[int(res.local_form[row, col])]
    out.append(
        (
            "Локальная форма",
            f"{FORMS_RU[form]} · поиск {res.manifest['geomorphons']['search_km']:.0f} км",
        )
    )
    bed = getattr(res, "bed_family", None)
    if bed is not None and int(res.family[row, col]) != int(bed[row, col]):
        out.append(("Ложе подо льдом", FAMILY_RU[C_FAMILIES[int(bed[row, col])]]))
    q = int(res.quality[row, col])
    flags = []
    if q & 1:
        flags.append("ограничено разрешением")
    if q & 2:
        flags.append("переходный, неоднозначный класс")
    if q & 16:
        flags.append("подозрительная плоская площадка")
    if q & 64:
        flags.append("поверхность льда, субстрат не классифицирован")
    out.append(("Качество", "; ".join(flags) if flags else "достаточное"))
    mz = g2["elevation_m"]["mean"]
    out.append(
        (
            "Площадь G2",
            f"{g2['area_land_km2']:,.0f} км²".replace(",", " ")
            + (f" · средняя высота {mz:,.0f} м".replace(",", " ") if mz is not None else ""),
        )
    )
    feats = getattr(res, "_features", None)  # P1, shown once computed (never on hover)
    if feats:
        gen = feats["genesis_g2"].get(g2["code"]) or []
        if gen:
            out.append(("Генезис (гипотеза)", ", ".join(
                f"{t['ru']} ({'модель' if t['status'] == 'modeled' else 'вывод'})"
                if t["status"] != "unknown" else t["ru"] for t in gen[:3])))  # fmt: skip
    return out


def _shore_region(res, col, row) -> str | None:
    g = res._graph
    i = row * res.shape[1] + col
    rid = res.region_id[2].ravel()
    ids = [int(rid[j]) for j in g.nb[i] if j >= 0 and rid[j] > 0]
    if not ids:
        return None
    return res.records[max(set(ids), key=ids.count)]["name"]


def hover_line(project, col: int, row: int) -> str | None:
    res = get_analysis(project)
    if res is None:
        return None
    rid = int(res.region_id[2][row, col])
    if rid <= 0:
        return None
    g1 = res.records[int(res.region_id[1][row, col])]
    return f"рельеф: {res.records[rid]['name']} ({g1['name']})"
