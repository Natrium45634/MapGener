"""Complex natural landscapes and physiographic regionalization (TZ 6.1).

A read-only analytical layer over the natural snapshot of a project: supports and domains,
normalized axes, catalogue classes, hex composition, natural regions L1-L5, thematic links,
passports, coast and marine views, a 6.0 adapter and exports. It never writes into the
natural layers and is not part of the world files.
"""

from .atlas import ATLAS_VERSION, LandscapeAtlas, build_atlas, load_profile, natural_hash
from .catalog import load_catalog


def get_atlas(project, view: str = "actual"):
    """The atlas of a project for ``view`` ("actual" | "potential"), built once per natural
    content and cached on the project (display state never changes it)."""
    if getattr(project, "biomes", None) is None or getattr(project, "topo", None) is None:
        return None
    key = (view, id(project.hydro), id(project.biomes), id(project.topo))
    cache = getattr(project, "_landscape_atlas", None) or {}
    if key in cache:
        return cache[key]
    # regions are a product of the actual view; the potential view only reclassifies
    atlas = build_atlas(project, view=view, regions=(view == "actual"))
    cache = {k: v for k, v in cache.items() if k[1:] == key[1:]}
    cache[key] = atlas
    try:
        project._landscape_atlas = cache
    except Exception:  # noqa: BLE001
        pass
    return atlas


__all__ = [
    "ATLAS_VERSION",
    "LandscapeAtlas",
    "build_atlas",
    "get_atlas",
    "load_catalog",
    "load_profile",
    "natural_hash",
]
