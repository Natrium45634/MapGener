"""Tab «Природный атлас» (ATL-08 §8.1).

One mode per spatial scheme of the atlas (continents and islands, GM levels, mountain
systems, basins, seas, lakes, glaciers, landscape countries). Every feature of the chosen
scheme gets a deterministic colour that differs from its neighbours (greedy colouring of the
scheme adjacency in feature order - never changes with zoom), over a subdued black-and-white
relief. Hover / pin highlighting is drawn by the map widget from the cached atlas boundary
index (``NaturalAtlas.outline``) - an O(1) label lookup per hover, no recomputation.
"""

from __future__ import annotations

import numpy as np

from ..views import LegendItem, Option, VectorLayer, ViewSpec, _relief_gray, register_view
from . import ensure_atlas, get_atlas
from .build import SCHEMES

ALPHA = 0.62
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
#: the water schemes get blue-green tones, so the sea never looks like land
WATER_PALETTE = (
    (70, 130, 200),
    (40, 170, 190),
    (90, 110, 210),
    (30, 150, 140),
    (120, 160, 230),
    (60, 100, 160),
)
_WATER = {"sea", "lake"}

_MODES = tuple(Option(s, t) for s, t in SCHEMES.items())


def scheme_of_mode(mode: str | None) -> str:
    return mode if mode in SCHEMES else "landmass"


def scheme_colors(atlas, scheme: str) -> np.ndarray:
    """``(n_features, 3)`` colour table of one scheme; neighbours never share a colour where
    the palette allows (deterministic, cached on the atlas)."""
    cache = atlas.__dict__.setdefault("_colors", {})
    if scheme in cache:
        return cache[scheme]
    lab = atlas.schemes[scheme]
    nb = atlas._nb
    pairs = set()
    for d in range(6):
        j = nb[:, d]
        ok = (j >= 0) & (lab >= 0)
        a = lab[ok]
        b = lab[np.maximum(j[ok], 0)]
        m = (b >= 0) & (a != b)
        for x, y in np.unique(np.column_stack([a[m], b[m]]), axis=0).tolist():
            pairs.add((x, y))
    adj: dict = {}
    for x, y in pairs:
        adj.setdefault(x, set()).add(y)
    pal = WATER_PALETTE if scheme in _WATER else PALETTE
    col: dict = {}
    for i in sorted(set(np.unique(lab[lab >= 0]).tolist())):
        used = {col[j] for j in adj.get(i, ()) if j in col}
        col[i] = next((c for c in range(len(pal)) if c not in used), i % len(pal))
    lut = np.zeros((len(atlas.features), 3))
    for i, k in col.items():
        lut[i] = pal[k]
    cache[scheme] = lut
    return lut


def _render(project, mode, overlays):
    atlas = ensure_atlas(project)
    s = scheme_of_mode(mode)
    H, W = atlas.shape
    base = (
        _relief_gray(project).astype(np.float64)
        if "relief_bw" in overlays
        else np.full((H, W, 3), 200.0)
    )
    lab = atlas.schemes.get(s)
    rgb = base.copy()
    if lab is not None:
        lab2 = lab.reshape(H, W)
        m = lab2 >= 0
        lut = scheme_colors(atlas, s)
        rgb[m] = base[m] * (1 - ALPHA) + lut[lab2[m]] * ALPHA
        if "relief_bw" in overlays:
            rgb[~m] = rgb[~m] * 0.8 + 255 * 0.2  # what is outside the scheme is muted
    return np.clip(rgb, 0, 255).astype(np.uint8)


def boundary_lines(atlas, scheme: str):
    """Polylines (km) of every feature border of a scheme: shared sides once, domain edges
    (coast, lake shore) included, window rim left open; cached."""
    cache = atlas.__dict__.setdefault("_blines", {})
    if scheme in cache:
        return cache[scheme]
    from ..geomorphology.geometry import chain
    from .build import side_segments

    e = atlas._boundary(scheme)
    lab = atlas.schemes[scheme]
    c, d = e["cells"], e["dirs"].astype(np.int64)
    j = atlas._nb[c, d]
    other = np.where(j >= 0, lab[np.maximum(j, 0)], -1)
    keep = other < lab[c]  # a shared side is drawn from the higher label only
    st, en = side_segments(atlas, c[keep], d[keep])
    cache[scheme] = chain(st, en)
    return cache[scheme]


def _vectors(project, mode, overlays):
    atlas = get_atlas(project)
    if atlas is None or "borders" not in overlays:
        return []
    s = scheme_of_mode(mode)
    if s not in atlas.schemes:
        return []
    lines = boundary_lines(atlas, s)
    return [
        VectorLayer(
            "lines",
            [x for x, _y in lines],
            [y for _x, y in lines],
            (30, 30, 30),
            1.1,
            label=f"atlas_{s}",
        )
    ]


def _legend(project, mode):
    atlas = get_atlas(project)
    s = scheme_of_mode(mode)
    out = [LegendItem(SCHEMES[s])]
    if atlas is None:
        out.append(LegendItem("атлас ещё не построен"))
        return out
    lab = atlas.schemes.get(s)
    if lab is None:
        why = {"landscape": "ландшафтный атлас ещё не рассчитан (меню «Атлас ландшафтов…»)"}
        out.append(LegendItem("нет данных: " + why.get(s, "источник отсутствует")))
        return out
    ids = np.unique(lab[lab >= 0])
    feats = [atlas.features[i] for i in ids.tolist()]
    feats.sort(key=lambda f: (-(f.area() or 0.0), f.fid))
    lut = scheme_colors(atlas, s)
    out.append(LegendItem(f"объектов: {len(feats)}; цвета различают соседей"))
    for f in feats[:12]:
        a = f.area()
        tail = f" — {a:,.0f} км²".replace(",", " ") if a else ""
        out.append(LegendItem(f"{f.name}{tail}", tuple(int(v) for v in lut[f.idx])))
    if len(feats) > 12:
        out.append(LegendItem(f"… и ещё {len(feats) - 12} (поиск — в окне «Природный атлас»)"))
    out.append(LegendItem("Наведите курсор — контур объекта; щелчок — закрепить, Esc — снять"))
    return out


register_view(
    ViewSpec(
        id="natural_atlas",
        title="Природный атлас",
        stage="v4",
        layers=("elevation_m", "land_mask"),
        modes=_MODES,
        overlays=(
            Option("borders", "Границы объектов", True),
            Option("relief_bw", "Ч/б рельеф под цветом", True),
            Option("rivers", "Реки"),
        ),
        note="Реестр природных объектов: выберите схему районирования; наведите курсор — "
        "выделится весь объект; паспорт, поиск и сравнение — меню «Природный атлас…»",
        render=_render,
        legend=_legend,
        vectors=_vectors,
    )
)
