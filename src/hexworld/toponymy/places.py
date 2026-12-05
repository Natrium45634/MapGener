"""Where a hex is, in words: the named feature at the hex (a summit, a volcano, a caldera)
and the named regions that contain it, from the smallest to the largest — «гора Таргар
(4 120 м) · горы Белрат · материк Сарунд», like «Эльбрус, горы Кавказ».

Owners of the names (nothing new is stored in the project):

* summits and volcanoes — the wonder catalogue 6.1.3 (``wonders.catalog.build``): every
  summit with a prominence of at least 300 m and every volcanic edifice gets a name from the
  naming service, manual renames included;
* mountain systems, deserts, glaciers, lakes, seas, oceans, landmasses — the map labels
  (``names.place_labels``);
* plains, uplands and plateaus outside the mountain systems — this module: connected areas
  of one height class (lowland < 200 m, upland 200–500 m, plateau ≥ 500 m above the sea),
  smoothed by a majority filter, small patches joined to the nearest large area of the same
  land; names come from the seed (:func:`names.make_names`, kind ``plain``).

Everything is derived on demand and cached on the project object (Qt-free).
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

#: generic terms of the height classes outside mountain systems
LANDFORM_TERMS = ("низменность", "возвышенность", "плато")
#: upper bounds of the height classes, m above the sea
LANDFORM_BOUNDS_M = (200.0, 500.0)
#: a landform region needs at least this area, km² (and at least ``LANDFORM_MIN_HEXES``)
LANDFORM_MIN_AREA_KM2 = 60_000.0
LANDFORM_MIN_HEXES = 12
#: point features named at their hex, by priority (a volcano wins over the summit it forms)
#: a named summit lower than this above the sea is a hill («холм»), not a mountain
HILL_BELOW_M = 500.0
POINT_TYPES = ("volcanic_cone", "caldera", "lava_lake", "geothermal_field", "summit")


def _cache(project, key, build):
    store = getattr(project, "_place_cache", None)
    if store is None:
        store = {}
        try:
            project._place_cache = store
        except AttributeError:
            pass
    if key not in store:
        store[key] = build()
    return store[key]


def _sea(project) -> float:
    hydro = getattr(project, "hydro", None)
    if hydro is not None:
        return float(hydro.sea_level_m)
    return float(project.current_sea_level_m or 0.0)


def _layer(project, name):
    try:
        return np.asarray(project.layer(name))
    except Exception:  # noqa: BLE001 - a missing owner gives no name, not an error
        return None


# -- points: summits and volcanoes ---------------------------------------------------------------


def _fmt_m(v) -> str:
    return f"{v:,.0f}".replace(",", " ") + " м"


def point_names(project) -> dict:
    """``{hex index: (title, type)}`` of the named summits and volcanic features."""

    def build():
        try:
            from ..wonders.catalog import GENERIC_RU
            from ..wonders.catalog import build as catalog
        except Exception:  # noqa: BLE001
            return {}
        try:
            cat = catalog(project)
        except Exception:  # noqa: BLE001 - worlds without the wonder inputs keep no points
            return {}
        sea = _sea(project)
        ocean = _layer(project, "ocean_mask")
        ocean = ocean.ravel().astype(bool) if ocean is not None else None
        out: dict = {}
        rank = {t: i for i, t in enumerate(POINT_TYPES)}
        for f in cat.get("features", []):
            t = f.get("type")
            if t not in rank or not f.get("name"):
                continue
            term = GENERIC_RU.get(t, "")
            z = (f.get("metrics") or {}).get("elevation_m")
            if t == "summit" and z is not None and z - sea < HILL_BELOW_M:
                term = "холм"
            if t in ("volcanic_cone", "caldera") and ocean is not None and ocean[int(f["hex"])]:
                term = f"подводный {term}" if t == "volcanic_cone" else "подводная кальдера"
            title = f"{term} {f['name']}".strip()
            if t == "summit" and z is not None:
                title += f" ({_fmt_m(z - sea)})"
            hexes = [int(f["hex"])] if t in ("summit", "volcanic_cone") else f["hexes"].tolist()
            for h in hexes:
                old = out.get(h)
                if old is None or rank[t] < rank[old[1]]:
                    out[h] = (title, t)
        # a volcano standing on a named summit hex keeps the summit height
        for f in cat.get("features", []):
            if f.get("type") == "summit" and f.get("name"):
                h = int(f["hex"])
                if h in out and out[h][1] != "summit":
                    z = (f.get("metrics") or {}).get("elevation_m")
                    if z is not None and "м)" not in out[h][0]:
                        out[h] = (f"{out[h][0]} ({_fmt_m(z - sea)})", out[h][1])
        return out

    return _cache(project, "points", build)


# -- landform regions ----------------------------------------------------------------------------


def landform_regions(project) -> tuple[np.ndarray, list[str]] | None:
    """``(region id per hex [h, w], titles)`` of the plains, uplands and plateaus outside the
    mountain systems; −1 for the sea, the mountains and land without a large enough area."""

    def build():
        z = _layer(project, "elevation_m")
        if z is None:
            return None
        sea = _sea(project)
        ocean = _layer(project, "ocean_mask")
        land = ~ocean.astype(bool) if ocean is not None else z > sea
        mount = _layer(project, "mountain_system_id")
        free = land & (mount < 0) if mount is not None else land.copy()
        rel = z - sea
        cls = np.digitize(rel, LANDFORM_BOUNDS_M).astype(np.int64)  # 0, 1, 2
        cls[~free] = -1
        # majority filter (3 passes): one class per area, not a speckle of bands
        for _ in range(3):
            votes = np.stack(
                [
                    ndimage.uniform_filter((cls == k).astype(float), size=3, mode="nearest")
                    for k in range(3)
                ]
            )
            best = votes.argmax(axis=0)
            cls = np.where(free, best, -1)
        lay = project.layout
        min_hexes = max(LANDFORM_MIN_HEXES, int(np.ceil(LANDFORM_MIN_AREA_KM2 / lay.hex_area_km2)))
        lab = np.full(cls.shape, -1, np.int64)
        comps: list[tuple[int, int, int]] = []  # (size, class, label) of the large areas
        nxt = 0
        for k in range(3):
            lk, n = ndimage.label(cls == k, structure=np.ones((3, 3)))
            if n == 0:
                continue
            sizes = np.bincount(lk.ravel())[1:]
            for c in np.flatnonzero(sizes >= min_hexes):
                lab[lk == c + 1] = nxt
                comps.append((int(sizes[c]), k, nxt))
                nxt += 1
        if nxt == 0:
            return None
        # small patches join the nearest large area of the same connected land
        land_comp, _ = ndimage.label(free, structure=np.ones((3, 3)))
        rest = free & (lab < 0)
        if rest.any():
            _, (iy, ix) = ndimage.distance_transform_edt(lab < 0, return_indices=True)
            near = lab[iy, ix]
            same = land_comp[iy, ix] == land_comp
            lab = np.where(rest & same, near, lab)
        from ..names import make_names, ru

        # names in the order of size: the same world always names the same areas alike
        order = sorted(comps, key=lambda c: (-c[0], c[2]))
        names = make_names(project.config.seed, "plain", len(order))
        titles = [""] * nxt
        for (_s, k, idx), name in zip(order, names, strict=True):
            titles[idx] = f"{LANDFORM_TERMS[k]} {ru(name)}"
        return lab, titles

    return _cache(project, "landforms", build)


# -- regions of the map labels -------------------------------------------------------------------


def _label_regions(project) -> dict:
    """Per-hex ids of the desert and glacier label components (as ``names._regions`` labels
    them) and the label titles by kind and ref."""

    def build():
        from ..names import place_labels

        labels = place_labels(project)
        titles: dict = {}
        for lab in labels:
            titles.setdefault(lab.kind, {})[lab.ref] = lab.title_ru
        comps = {}
        bio = getattr(project, "biomes", None)
        if bio is not None:
            from ..biomes.registry import BIOMES

            fam = np.array([b.family for b in BIOMES])
            dom = bio.layers["dominant_land_biome"]
            for kind, family in (("desert", "desert"), ("ice", "ice")):
                comps[kind], _ = ndimage.label(fam[dom] == family)
        seas = [lab for lab in labels if lab.kind in ("sea", "ocean")]
        return {"titles": titles, "comps": comps, "seas": seas}

    return _cache(project, "labels", build)


def _water_owner(project, seas) -> np.ndarray:
    """Which sea or ocean label owns each water hex (-1: land or unreached).

    The water is shared out along paths *through the water* to the label's inscribed circle
    (the label size is twice its distance to land): an additively weighted geodesic Voronoi
    diagram. A strait or a landmass separates a marginal sea from the ocean outside it; the
    old rule (straight distance divided by the label size) let a large ocean label take the
    coastal water of a small sea next to it (the user log of world #20, hex 158,505)."""

    def build():
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra

        from ..stages.hydrology import hex_graph

        ocean = _layer(project, "ocean_mask")
        lay = project.layout
        n = lay.width * lay.height
        owner = np.full(n, -1, dtype=np.int64)
        if ocean is None or not seas:
            return owner
        water = np.asarray(ocean, bool).ravel()
        nbr = hex_graph(lay).nbr
        src = np.repeat(np.arange(n), 6)
        dst = nbr.ravel()
        ok = (dst >= 0) & water[src] & water[np.maximum(dst, 0)]
        src, dst = src[ok], dst[ok]
        cx, cy = lay.centers()
        wx, wy = cx.ravel()[water], cy.ravel()[water]
        widx = np.flatnonzero(water)
        radius = np.array([max(s.size_km, 1.0) / 2.0 for s in seas])
        top = float(radius.max())
        heads, w0 = [], []
        for s, r in zip(seas, radius, strict=True):
            k = int(np.argmin((wx - s.x_km) ** 2 + (wy - s.y_km) ** 2))
            heads.append(int(widx[k]))
            w0.append(top - r + 1e-6)
        v = n  # a virtual source joined to every label hex by (largest radius - radius)
        rows = np.concatenate([src, np.full(len(heads), v)])
        cols = np.concatenate([dst, np.array(heads)])
        wts = np.concatenate([np.full(src.size, float(lay.spacing_km)), np.array(w0)])
        g = coo_matrix((wts, (rows, cols)), shape=(n + 1, n + 1)).tocsr()
        dist, pred = dijkstra(g, indices=v, return_predecessors=True)
        reach = np.flatnonzero(np.isfinite(dist[:n]))
        order = reach[np.argsort(dist[reach], kind="stable")]
        head_of = {h: i for i, h in enumerate(heads)}
        own = np.full(n + 1, -1, dtype=np.int64)
        for node in order:
            pnode = pred[node]
            own[node] = head_of.get(int(node), -1) if pnode == v else own[pnode]
        owner[:] = own[:n]
        return owner

    return _cache(project, "water_owner", build)


def _sea_title(project, col: int, row: int, seas) -> str | None:
    """The sea or ocean whose water the hex belongs to (``_water_owner``); for water that no
    label reaches (an enclosed basin), the nearest label in units of its size."""
    if not seas:
        return None
    k = int(_water_owner(project, seas)[row * project.layout.width + col])
    if k >= 0:
        return seas[k].title_ru
    cx, cy = project.layout.centers()
    x, y = float(cx[row, col]), float(cy[row, col])

    def score(s):
        return ((x - s.x_km) ** 2 + (y - s.y_km) ** 2) ** 0.5 / max(s.size_km, 1.0)

    best = min(seas, key=score)
    return best.title_ru


def _landmass_title(project, col: int, row: int) -> str | None:
    lid = _layer(project, "landmass_id")
    if lid is None or int(lid[row, col]) < 0:
        return None
    k = int(lid[row, col])
    p = project
    lands = p.hist.landmasses if p.hist is not None else (p.geo.landmasses if p.geo else [])
    m = next((m for m in lands if m.get("id") == k), None)
    if m is None or not m.get("name"):
        return None
    from ..names import ru

    area = float(m.get("area_km2", 0.0))
    term = "материк" if area >= 1.0e6 else "остров"
    return f"{term} {ru(m['name'])}"


# -- the place of a hex --------------------------------------------------------------------------


def place_of(project, col: int, row: int) -> dict:
    """``{"name": title of the feature at the hex or None, "regions": [titles, smallest
    first], "line": «name, region, region»}``."""
    w = project.layout.width
    h = row * w + col
    pt = point_names(project).get(h)
    name = pt[0] if pt else None
    regions: list[str] = []
    lr = _label_regions(project)
    titles = lr["titles"]
    ocean = _layer(project, "ocean_mask")
    is_ocean = bool(ocean[row, col]) if ocean is not None else False
    if is_ocean:
        sea = _sea_title(project, col, row, lr["seas"])
        if sea:
            regions.append(sea)
    else:
        lake = _layer(project, "lake_id")
        if lake is not None and int(lake[row, col]) >= 0:
            t = titles.get("lake", {}).get(int(lake[row, col]))
            if t:
                regions.append(t)
        for kind in ("ice", "desert"):
            comp = lr["comps"].get(kind)
            if comp is not None and int(comp[row, col]) > 0:
                t = titles.get(kind, {}).get(int(comp[row, col]))
                if t:
                    regions.append(t)
        mount = _layer(project, "mountain_system_id")
        if mount is not None and int(mount[row, col]) >= 0:
            t = titles.get("mountains", {}).get(int(mount[row, col]))
            if t:
                regions.append(t)
        else:
            lf = landform_regions(project)
            if lf is not None and int(lf[0][row, col]) >= 0:
                regions.append(lf[1][int(lf[0][row, col])])
        land = _landmass_title(project, col, row)
        if land:
            regions.append(land)
    parts = ([name] if name else []) + regions
    return {"name": name, "regions": regions, "line": ", ".join(parts)}
