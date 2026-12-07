"""Canonical hex graph of the analysis (GM-02, GM-14): packed neighbour array, edges and
physical direction vectors. Built from the authoritative ``HexLayout`` topology (flat-top,
odd-q offset). A regional window is **not periodic**: a neighbour outside the window is
``-1`` and a region touching it is ``boundary_truncated``. A whole planet (``mode ==
"planet"``, equirectangular, even width) wraps east-west (``wrap_x``, T18): the first and the
last column are neighbours, so a region crossing the seam is one connected object.

Memory: ``nb`` is ``N x 6`` int32 (19.2 MB at 800k hexes), no Python object per edge.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .. import hexgrid


@dataclass
class HexGraph:
    width: int
    height: int
    spacing_km: float
    hex_area_km2: float
    #: (N, 6) int32 neighbour index per axial direction, -1 outside the window
    nb: np.ndarray
    #: (6, 2) unit vector (x east, y south) of every axial direction in the plane
    dirs: np.ndarray
    #: (N,) x, y of the hex centres, km
    x: np.ndarray
    y: np.ndarray
    #: east-west periodic (planet seam)
    wrap_x: bool = False

    @property
    def n(self) -> int:
        return self.width * self.height

    def ray(self, direction: int, k: int) -> np.ndarray:
        """Index of the hex ``k`` steps away from every hex in ``direction`` (-1 outside).

        A hex ray is exact on the grid: ``k`` steps along one axial direction is the hex at
        physical distance ``k * spacing`` (no interpolation)."""
        qr = self.__dict__.get("_qr")
        if qr is None:  # axial coordinates of every hex, computed once per graph
            cols = np.tile(np.arange(self.width, dtype=np.int64), self.height)
            rows = np.repeat(np.arange(self.height, dtype=np.int64), self.width)
            qr = hexgrid.offset_to_axial(cols, rows)
            object.__setattr__(self, "_qr", qr)
        q, r = qr
        dq, dr = hexgrid.AXIAL_DIRECTIONS[direction]
        c, rr = hexgrid.axial_to_offset(q + k * dq, r + k * dr)
        if self.wrap_x:
            c = np.mod(c, self.width)
        ok = (c >= 0) & (c < self.width) & (rr >= 0) & (rr < self.height)
        return np.where(ok, rr * self.width + c, -1).astype(np.int64)


def build_graph(layout, wrap_x: bool = False) -> HexGraph:
    w, h = int(layout.width), int(layout.height)
    # odd-q parity survives the wrap only for an even number of columns
    wrap_x = bool(wrap_x) and w % 2 == 0 and w >= 4
    cols = np.tile(np.arange(w, dtype=np.int64), h)
    rows = np.repeat(np.arange(h, dtype=np.int64), w)
    nb = np.empty((w * h, 6), dtype=np.int32)
    for d in range(6):
        c, r = hexgrid.offset_neighbor(cols, rows, d)
        if wrap_x:
            c = np.mod(c, w)
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        nb[:, d] = np.where(ok, r * w + c, -1)
    dirs = np.zeros((6, 2))
    for d, (dq, dr) in enumerate(hexgrid.AXIAL_DIRECTIONS):
        x, y = hexgrid.axial_to_plane(dq, dr, 1.0)
        ln = math.hypot(float(x), float(y))
        dirs[d] = (float(x) / ln, float(y) / ln)
    cx, cy = layout.centers()
    return HexGraph(
        w,
        h,
        float(layout.spacing_km),
        float(layout.hex_area_km2),
        nb,
        dirs,
        cx.ravel().astype(np.float64),
        np.asarray(cy, np.float64).ravel(),
        wrap_x,
    )


def edge_list(g: HexGraph, mask: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Every undirected edge ``(i, j)`` with both ends in ``mask`` exactly once (O(N))."""
    a, b = [], []
    for d in hexgrid.HALF_DIRECTIONS:
        j = g.nb[:, d]
        ok = (j >= 0) & mask
        ok[ok] &= mask[j[ok]]
        a.append(np.flatnonzero(ok))
        b.append(j[ok].astype(np.int64))
    return np.concatenate(a), np.concatenate(b)


def components(g: HexGraph, mask: np.ndarray, labels: np.ndarray | None = None) -> np.ndarray:
    """Connected components over real hex edges (never vertex contacts, T17).

    With ``labels``, two hexes join only when their labels are equal. Returns (N,) int64
    component ids 0..k-1 inside ``mask``, -1 outside."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    a, b = edge_list(g, mask)
    if labels is not None:
        same = labels[a] == labels[b]
        a, b = a[same], b[same]
    n = g.n
    m = coo_matrix((np.ones(a.size, np.int8), (a, b)), shape=(n, n))
    _k, lab = connected_components(m, directed=False)
    out = np.full(n, -1, np.int64)
    # renumber in order of the first hex (deterministic, independent of scipy internals)
    sub = lab[mask]
    _u, first, inv = np.unique(sub, return_index=True, return_inverse=True)
    order = np.argsort(first, kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    out[mask] = rank[inv]
    return out
