"""What a click on a river selects (TZ 6.1.2 §11.1). Pure functions over the hydrography:
the GUI only draws the result; nothing here changes the world.

Modes:

* ``system`` (default) — the whole river system of the clicked river: the main stem, all
  tributaries of every order, delta branches, rivers through lakes, and the whole basin
  (every land cell draining to the terminal, with or without a channel, T59);
* ``river`` — the named river under the cursor: its main stem and its own delta branches;
* ``tributary`` — that river and everything upstream of it, with its own subbasin (T57);
* ``pour_point`` — everything upstream of the clicked cell (T58), never downstream;
* ``reach`` — the clicked reach and the catchment above its end.
"""

from __future__ import annotations

import numpy as np

from .. import hexgrid

MODES = (
    ("system", "Вся речная система"),
    ("river", "Именованная река"),
    ("tributary", "Приток и его суббассейн"),
    ("pour_point", "Водосбор до выбранного створа"),
    ("reach", "Участок русла"),
)


def select(hg, reach: int, mode: str = "system", cell: int | None = None) -> dict:
    """Selection of ``mode`` for a click on ``reach`` (``cell``: the clicked cell for the
    pour-point mode; the nearest cell of the reach otherwise)."""
    rec = hg.reaches[reach]
    river = int(rec["river"])
    r = hg.rivers[river]
    if mode == "system":
        system = r["system"]
        rivers = hg.system_rivers(system) if system >= 0 else [river]
        basin = hg.system_cells(system) if system >= 0 else np.zeros(hg.receiver.size, bool)
        reaches = [k for i in rivers for k in hg.rivers[i]["trunk"]]
    elif mode == "river":
        rivers = [river]
        reaches = list(r["trunk"])
        basin = None
    elif mode == "tributary":
        rivers = hg.upstream_rivers(river)
        reaches = [k for i in rivers for k in hg.rivers[i]["trunk"]]
        basin = hg.subbasin_cells(river)
    elif mode == "pour_point":
        c = (
            int(cell)
            if cell is not None and hg.reach_of_cell[int(cell)] == reach
            else int(rec["last_cell"])
        )
        basin = hg.upstream_cells(c)
        reaches = [k for k, rr in enumerate(hg.reaches)
                   if basin[rr["first_cell"]] or k == reach]  # fmt: skip
        rivers = sorted({int(hg.reaches[k]["river"]) for k in reaches})
    elif mode == "reach":
        basin = hg.upstream_cells(int(rec["last_cell"]))
        reaches = [reach]
        rivers = [river]
    else:
        raise ValueError(f"unknown selection mode {mode!r}")
    branches = []
    for i in rivers:
        d = hg.rivers[i].get("delta")
        if d and mode in ("system", "river", "tributary"):
            branches.extend(d["branches"])
    return {
        "mode": mode,
        "reach": int(reach),
        "river": river,
        "system": int(r["system"]),
        "rivers": sorted(set(rivers)),
        "reaches": sorted(set(reaches)),
        "branches": branches,
        "basin": basin,
        "basin_area_km2": None if basin is None else float(basin.sum()) * _cell_area(hg),
        "partial": bool(r.get("partial")),
    }


def _cell_area(hg) -> float:
    s = hg.spacing_km
    return 1.5 * np.sqrt(3.0) * (s / np.sqrt(3.0)) ** 2


def basin_outline(mask: np.ndarray, layout) -> tuple[np.ndarray, np.ndarray]:
    """Hex sides between the basin and the rest (world km): ``(starts, ends)`` (k, 2).

    The outline follows the cells, at the model resolution (no sub-cell precision is
    implied); holes and separate pieces come out as separate rings of sides."""
    m = np.asarray(mask, dtype=bool).reshape(layout.height, layout.width)
    rows, cols = np.nonzero(m)
    if rows.size == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    cx, cy = layout.center(cols, rows)
    cx, cy = np.asarray(cx, float), np.asarray(cy, float)
    starts, ends = [], []
    half = 0.5 * layout.radius
    for d in range(6):
        nc, nr = hexgrid.offset_neighbor(cols, rows, d)
        inside = layout.inside(nc, nr)
        # sides on the window edge are left open: the divide beyond the map is unknown (T60)
        other = np.zeros(rows.size, dtype=bool)
        other[inside] = ~m[nr[inside], nc[inside]]
        if not other.any():
            continue
        nx, ny = layout.center(nc[other], nr[other])
        ax, ay = cx[other], cy[other]
        ux, uy = np.asarray(nx, float) - ax, np.asarray(ny, float) - ay
        ll = np.hypot(ux, uy)
        ux, uy = ux / ll, uy / ll
        mx, my = 0.5 * (ax + nx), 0.5 * (ay + ny)
        px, py = -uy * half, ux * half
        starts.append(np.column_stack([mx - px, my - py]))
        ends.append(np.column_stack([mx + px, my + py]))
    if not starts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.vstack(starts), np.vstack(ends)
