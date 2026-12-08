"""Geometry basis of the water cycle (GWC 1.1, §2).

It extends the existing grid, it does not replace it: the hex graph is the one of
:mod:`hexworld.cryo.geometry` (the same edges, centre distances, faces and areas), and the
nominal plane cell area is checked against :attr:`HexLayout.hex_area_km2`.

``HexLayout.spacing_km`` is the distance ``d`` of neighbouring centres, so the flat hex
area is ``A = sqrt(3)/2 * d²`` (with the side ``s = d/sqrt(3)``: ``A = 3*sqrt(3)/2 * s²``).
Latitude is never used to rescale the area of a classic (plane) grid.

A coastal cell may be split into exclusive land / water / ice fractions
(:func:`split_area`); the parts sum to the cell area, so an area is integrated exactly once.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .. import hexgrid
from ..cryo import geometry as cryo_geometry
from .units import WaterUnitError, finite

#: kinds of a cell face
EDGE_INTERIOR = "interior"
EDGE_WINDOW = "window_edge"  # closed (no-flux) unless the mode opens it
EDGE_SEAM = "periodic_seam"  # planet east-west wrap


def nominal_cell_area_m2(spacing_km: float) -> float:
    """Plane flat-top hex area for the centre distance ``spacing_km``."""
    d = float(spacing_km) * 1000.0
    return 0.5 * hexgrid.SQRT3 * d * d


@dataclass(frozen=True)
class WaterGeometry:
    """Cells, edges and areas the water ledger integrates on."""

    width: int
    height: int
    spacing_m: float
    cell_area_m2: np.ndarray  # (n,)
    edge_i: np.ndarray  # (E,)
    edge_j: np.ndarray  # (E,)
    edge_length_m: np.ndarray  # (E,) centre distance
    edge_face_m: np.ndarray  # (E,) shared face length
    edge_kind: np.ndarray  # (E,) str
    boundary_faces: np.ndarray  # (n,) int: faces on the window edge
    planet: bool
    revision: str

    @property
    def n(self) -> int:
        return int(self.cell_area_m2.size)

    @property
    def total_area_m2(self) -> float:
        return float(self.cell_area_m2.sum())

    def validate(self) -> list[str]:
        bad = []
        if not np.all(np.isfinite(self.cell_area_m2)) or np.any(self.cell_area_m2 <= 0):
            bad.append("zero_or_invalid_area")
        if self.edge_i.size:
            if np.any(self.edge_i == self.edge_j):
                bad.append("self_edge")
            key = np.minimum(self.edge_i, self.edge_j) * self.n + np.maximum(
                self.edge_i, self.edge_j
            )
            if np.unique(key).size != key.size:
                bad.append("duplicate_edge")
        # every cell has 6 faces: interior / seam edges count on both ends
        deg = np.bincount(self.edge_i, minlength=self.n) + np.bincount(
            self.edge_j, minlength=self.n
        )
        if np.any(deg + self.boundary_faces != 6):
            bad.append("face_count")
        return bad


def build(layout, lat_deg=None, planet: bool = False) -> WaterGeometry:
    """Water geometry of ``layout`` (the cryosphere graph plus window-edge faces)."""
    g = cryo_geometry.build(layout, lat_deg=lat_deg, planet=planet)
    w, h = int(layout.width), int(layout.height)
    nominal = nominal_cell_area_m2(layout.spacing_km)
    layout_area = float(layout.hex_area_km2) * 1e6
    if abs(nominal - layout_area) > 1e-9 * nominal:
        raise WaterUnitError(
            f"cell area mismatch: sqrt(3)/2*d^2 = {nominal} m2, layout {layout_area} m2"
        )
    if not planet:
        # classic plane grid: every cell has the nominal area, latitude is not used
        area = np.full(w * h, nominal)
    else:
        area = np.asarray(g.area_m2, dtype=np.float64)
    deg = np.bincount(g.i, minlength=g.n) + np.bincount(g.j, minlength=g.n)
    kind = np.where(g.seam, EDGE_SEAM, EDGE_INTERIOR)
    rev = f"geom:{w}x{h}:{float(layout.spacing_km)!r}:{'planet' if planet else 'plane'}"
    return WaterGeometry(
        width=w,
        height=h,
        spacing_m=float(layout.spacing_km) * 1000.0,
        cell_area_m2=area,
        edge_i=np.asarray(g.i),
        edge_j=np.asarray(g.j),
        edge_length_m=np.asarray(g.length_m),
        edge_face_m=np.asarray(g.face_m),
        edge_kind=kind,
        boundary_faces=(6 - deg).astype(np.int64),
        planet=bool(planet),
        revision=rev,
    )


def split_area(cell_area_m2, **fractions) -> dict[str, np.ndarray]:
    """Exclusive areas of a cell split into named fractions (W03).

    The fractions must be finite, in [0, 1] and sum to at most 1 (the rest is returned as
    ``"rest"``). The parts always sum to the cell area: no area is counted twice.
    """
    a = finite("cell_area_m2", cell_area_m2)
    if np.any(a < 0):
        raise WaterUnitError("negative cell area")
    total = np.zeros_like(a)
    out = {}
    for name, f in fractions.items():
        f = finite(name, f)
        if np.any((f < 0) | (f > 1)):
            raise WaterUnitError(f"fraction {name} outside [0, 1]")
        total = total + f
        out[name] = a * f
    if np.any(total > 1.0 + 1e-12):
        raise WaterUnitError("exclusive fractions sum above 1 (an area would be counted twice)")
    out["rest"] = a * np.clip(1.0 - total, 0.0, 1.0)
    return out
