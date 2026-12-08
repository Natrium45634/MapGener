"""Hex graph of the cryosphere with physical metrics (CRYO-07, D7).

* every undirected edge is stored once (``i < j`` is not required, each pair once), it is
  reciprocal by construction, without duplicates or self edges;
* ``length_m`` is the physical distance of the two centres, ``face_m`` the physical length of
  the shared face, ``area_m2`` the physical cell area;
* a regional window is **closed** (no-flux): an outside neighbour is no edge;
* a whole planet (``mode == "planet"``, equirectangular, even width) wraps east-west: the
  first and the last column are neighbours. On the sphere an east-west kilometre of the map is
  ``cos(lat)`` kilometres: the cell area is the area of its latitude strip (never zero at a
  pole row), the distances and faces are scaled by the latitude of their midpoint. No edge
  crosses a pole and a pole row is not connected all-to-all.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import hexgrid


@dataclass(frozen=True)
class CryoGeometry:
    n: int
    i: np.ndarray  # (E,) int64
    j: np.ndarray  # (E,) int64
    length_m: np.ndarray  # (E,) centre distance
    face_m: np.ndarray  # (E,) shared face length
    area_m2: np.ndarray  # (n,) cell area
    seam: np.ndarray  # (E,) bool: the edge crosses the planet seam
    wrap_x: bool
    spacing_m: float

    @property
    def n_edges(self) -> int:
        return int(self.i.size)

    def validate(self) -> list[str]:
        """Reason codes of a broken graph (empty when the graph is valid)."""
        bad = []
        if self.n_edges:
            if np.any(self.i == self.j):
                bad.append("self_edge")
            key = np.minimum(self.i, self.j) * self.n + np.maximum(self.i, self.j)
            if np.unique(key).size != key.size:
                bad.append("duplicate_edge")
            if not np.all(np.isfinite(self.length_m)) or np.any(self.length_m <= 0):
                bad.append("zero_or_invalid_length")
            if not np.all(np.isfinite(self.face_m)) or np.any(self.face_m <= 0):
                bad.append("zero_or_invalid_face")
        if not np.all(np.isfinite(self.area_m2)) or np.any(self.area_m2 <= 0):
            bad.append("zero_or_invalid_area")
        return bad


def build(layout, lat_deg=None, planet: bool = False) -> CryoGeometry:
    """Graph of ``layout`` (flat-top odd-q); ``lat_deg`` (n,) is needed on a planet."""
    w, h = int(layout.width), int(layout.height)
    n = w * h
    wrap = bool(planet) and w % 2 == 0 and w >= 4
    cols = np.tile(np.arange(w, dtype=np.int64), h)
    rows = np.repeat(np.arange(h, dtype=np.int64), w)
    L = float(layout.spacing_km) * 1000.0
    ii, jj, dxs, dys, seams = [], [], [], [], []
    # three of the six directions give every undirected edge once (the other three are the
    # same pairs seen from the other side)
    for d in (0, 1, 2):
        c, r = hexgrid.offset_neighbor(cols, rows, d)
        crossed = (c < 0) | (c >= w)
        if wrap:
            c = np.mod(c, w)
        ok = (c >= 0) & (c < w) & (r >= 0) & (r < h)
        src = np.nonzero(ok)[0]
        dst = (r * w + c)[ok]
        dq, dr = hexgrid.AXIAL_DIRECTIONS[d]
        x, y = hexgrid.axial_to_plane(dq, dr, L / hexgrid.SQRT3)
        ii.append(src)
        jj.append(dst)
        dxs.append(np.full(src.size, float(x)))
        dys.append(np.full(src.size, float(y)))
        seams.append(crossed[ok])
    i = np.concatenate(ii)
    j = np.concatenate(jj)
    dx = np.concatenate(dxs)
    dy = np.concatenate(dys)
    seam = np.concatenate(seams)
    # a 2 x 2 wrapped grid could pair the same cells twice: keep each pair once
    key = np.minimum(i, j) * n + np.maximum(i, j)
    _u, first = np.unique(key, return_index=True)
    keep = np.zeros(i.size, dtype=bool)
    keep[first] = True
    keep &= i != j
    i, j, dx, dy, seam = i[keep], j[keep], dx[keep], dy[keep], seam[keep]
    area_planar = 1.5 * hexgrid.SQRT3 * (L / hexgrid.SQRT3) ** 2
    face_planar = L / hexgrid.SQRT3
    if planet and lat_deg is not None:
        lat = np.radians(np.asarray(lat_deg, dtype=np.float64).ravel())
        # the row step in latitude (a vertical neighbour is one spacing away)
        half = 0.5 * np.pi / max(h, 1)
        lat_c = np.clip(lat, -0.5 * np.pi + half, 0.5 * np.pi - half)
        strip = (np.sin(lat_c + half) - np.sin(lat_c - half)) / (2.0 * half)
        area = area_planar * strip
        lat_mid = 0.5 * (lat[i] + lat[j])
        cx = np.maximum(np.cos(lat_mid), np.sin(half))  # never zero at the pole row
        length = np.hypot(dx * cx, dy)
        # the face is perpendicular to the centre line: (fx, fy) ~ (-dy, dx)
        fx, fy = -dy / L, dx / L
        face = face_planar * np.hypot(fx * cx, fy)
    else:
        area = np.full(n, area_planar)
        length = np.full(i.size, L)
        face = np.full(i.size, face_planar)
    return CryoGeometry(
        n=n,
        i=i.astype(np.int64),
        j=j.astype(np.int64),
        length_m=length,
        face_m=face,
        area_m2=area,
        seam=seam,
        wrap_x=wrap,
        spacing_m=L,
    )


def edge_distance(g: CryoGeometry, max_ring: int = 64) -> np.ndarray:
    """Graph distance (cells) of every cell to the window edge (cells with fewer than six
    neighbours); ``max_ring + 1`` beyond, and a large value on a wrapped seam-only planet."""
    deg = np.bincount(g.i, minlength=g.n) + np.bincount(g.j, minlength=g.n)
    dist = np.full(g.n, max_ring + 1, dtype=np.int32)
    front = deg < 6
    if not front.any():
        return dist
    dist[front] = 0
    seen = front.copy()
    for r in range(1, max_ring + 1):
        nxt = np.zeros(g.n, dtype=bool)
        nxt[g.j[front[g.i]]] = True
        nxt[g.i[front[g.j]]] = True
        nxt &= ~seen
        if not nxt.any():
            break
        dist[nxt] = r
        seen |= nxt
        front = nxt
    return dist
