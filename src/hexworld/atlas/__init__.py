"""World Intelligence — Natural Atlas 1.0 (second analytical level, TZ ATL-01 ... ATL-15).

An interactive, queryable, read-only model of the generated nature: a registry of
geographical objects (continents, islands, archipelagos, GM regions G1-G3, mountain systems,
river basins and rivers, lakes, oceans and seas, glaciers, landscape countries, volcanoes,
mineral provinces and systems, natural features), their exact hex-edge boundaries, typed
relations, metric records with units / coverage / status, passports, search, comparison,
a world overview with records and highlights, a validator and exports for people and LLMs.

``get_atlas(project)`` returns the cached atlas of the current snapshot (``None`` before it is
built); ``ensure_atlas(project)`` builds it. The atlas never writes into the world (A57);
cache entries are keyed by the identity and a content probe of the source arrays, so a
changed world is never shown with a stale atlas (A55).
"""

from __future__ import annotations

import numpy as np

from .build import ATLAS_VERSION, SCHEMA_VERSION, SCHEMES, NaturalAtlas, build_atlas

__all__ = [
    "ATLAS_VERSION",
    "SCHEMA_VERSION",
    "SCHEMES",
    "NaturalAtlas",
    "build_atlas",
    "ensure_atlas",
    "get_atlas",
    "panel_rows",
]


def _probe(a) -> float:
    if a is None:
        return 0.0
    a = np.asarray(a)
    return float(a.ravel()[:: max(1, a.size // 4096)].astype("float64").sum())


def part_keys(project) -> dict:
    """Cache keys of the independent parts: terrain / hydrology / climate (``core``) and the
    mineral plan (``minerals``) — a new mineral revision refreshes only the resources (A54)."""
    L = project.hydro.layers
    z = L["elevation_m"]
    env = getattr(project, "env", None)
    mn = getattr(project, "minerals", None)
    plan = getattr(mn, "plan", None) if mn is not None else None
    return {
        "core": (id(z), _probe(z), id(project.hydro), id(env), id(getattr(project, "biomes", 0))),
        "minerals": (id(plan), len(getattr(plan, "systems", None) or []) if plan else 0),
    }


def get_atlas(project):
    """The atlas of the project's current snapshot, or ``None`` (never builds)."""
    if project is None or getattr(project, "hydro", None) is None:
        return None
    hit = getattr(project, "_natural_atlas", None)
    if hit is None:
        return None
    keys = part_keys(project)
    if hit[0]["core"] != keys["core"]:
        return None
    atlas = hit[1]
    if hit[0]["minerals"] != keys["minerals"]:
        from .build import refresh_minerals

        refresh_minerals(atlas, project)
        _store(project, keys, atlas)
    return atlas


def _store(project, keys, atlas):
    try:
        project._natural_atlas = (keys, atlas)
    except AttributeError:
        pass


def ensure_atlas(project, report=None, landscape="cached", wonders: bool = True):
    """Build (once per snapshot) and cache the atlas on the project."""
    hit = get_atlas(project)
    if hit is not None:
        return hit
    atlas = build_atlas(project, report=report, landscape=landscape, wonders=wonders)
    _store(project, part_keys(project), atlas)
    return atlas


def panel_rows(project, col: int, row: int) -> list:
    """Base-panel rows of the natural atlas at a hex (ATL-08 §8.1): the archipelago of the
    island, the landscape country and the feature ids of the hex context. Empty until the
    atlas is built (never builds it: the hex panel stays fast)."""
    atlas = get_atlas(project)
    if atlas is None:
        return []
    rows = []
    lm = atlas.at(col, row, "landmass")
    if lm is not None:
        for r in atlas.relations_of(lm.idx, "member_of", "out"):
            g = atlas.features[r["b"]]
            if g.kind == "archipelago":
                rows.append(("Архипелаг", g.name))
    ls = atlas.at(col, row, "landscape")
    if ls is not None:
        rows.append(("Ландшафтная страна", ls.name))
    ids = [f.fid for s in ("landmass", "g2", "basin", "sea", "lake")
           if (f := atlas.at(col, row, s)) is not None]  # fmt: skip
    if ids:
        rows.append(("Природный атлас", " · ".join(ids) + " (кнопка «🧭 В атласе»)"))
    return rows
