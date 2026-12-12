"""v4 stage ``hydrology``: flow routing, lakes, endorheic basins and the river network.

Routing runs on a **graph**: the six edge neighbours of every hex (D6, all at the hex
spacing) - no square-raster D8 is applied to hexes. The coarse world raster (8 neighbours)
is used only to estimate water that enters the window from outside.

Depressions: priority-flood (Barnes et al. 2014 style) builds a *routing* surface
``routing_m`` = water level a cell would drain at. The physical elevation is **never**
raised. Every cell gets one receiver; all receivers point to cells processed earlier, so
the graph is acyclic by construction. Cells outside depressions use steepest descent;
cells in depressions drain along the flood path to the spill point.

Each depression is then a candidate lake with a water balance:

    inflow + (P - E_open_water) * lake_area   ->  overflow to the spill, or
                                              ->  a closed (endorheic) lake that shrinks
                                                  until evaporation equals inflow.

Units: discharge m^3/s (annual mean), areas km^2, water mm/yr, lengths km.
"""

from __future__ import annotations

import heapq
from dataclasses import dataclass, field

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from ..rng import Stream
from .climate import SECONDS_PER_YEAR
from .raster import neighbor_index

OUTLET_SEA, OUTLET_EDGE, OUTLET_ENDORHEIC = 1, 2, 3
MOUTH_TYPES = ("none", "sea", "window_edge", "lake", "endorheic")
#: least water a lake surface loses, mm/yr. The temperature-based PET is 0 below 0 C, but a
#: lake still loses water: Arctic lakes evaporate 100-300 mm in the open-water season, and
#: the ice of perennially frozen lakes of polar deserts sublimates 300-500 mm/yr (McMurdo
#: Dry Valleys). Without this floor a basin with P = E = 0 "fills" with no water at all.
LAKE_SURFACE_LOSS_MIN_MM_YR = 100.0


@dataclass
class Graph:
    """Neighbour lists: ``nbr[i, k]`` is a neighbour of i or -1; ``dist`` in metres."""

    nbr: np.ndarray
    dist: np.ndarray
    border: np.ndarray  # bool: cells on the edge of the computational domain


def hex_graph(layout) -> Graph:
    n = layout.width * layout.height
    nbr = np.full((n, 6), -1, dtype=np.int64)
    for d in range(6):
        idx, valid = neighbor_index(layout, d)
        nbr[:, d] = np.where(valid.ravel(), idx.ravel(), -1)
    border = (nbr < 0).any(axis=1)
    return Graph(nbr, np.full((n, 6), layout.spacing_km * 1000.0), border)


def grid_graph(ny: int, nx: int, cell_m: float) -> Graph:
    rows, cols = np.mgrid[0:ny, 0:nx]
    rows, cols = rows.ravel(), cols.ravel()
    nbr = np.full((ny * nx, 8), -1, dtype=np.int64)
    dist = np.zeros((ny * nx, 8))
    k = 0
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            r, c = rows + dr, cols + dc
            ok = (r >= 0) & (r < ny) & (c >= 0) & (c < nx)
            nbr[:, k] = np.where(ok, r * nx + c, -1)
            dist[:, k] = cell_m * np.hypot(dr, dc)
            k += 1
    border = (rows == 0) | (rows == ny - 1) | (cols == 0) | (cols == nx - 1)
    return Graph(nbr, dist, border)


@dataclass
class Routing:
    receiver: np.ndarray  # int64, receiver of every cell (itself for outlets)
    rank: np.ndarray  # int64, processing order: every receiver has a lower rank
    order: np.ndarray  # cells sorted by rank (downstream first)
    routing_m: np.ndarray  # priority-flood water level, >= elevation
    outlet: np.ndarray  # bool


def route(z: np.ndarray, outlet: np.ndarray, graph: Graph, choice=None) -> Routing:
    """Priority-flood routing; outside depressions each cell drains to a lower neighbour.

    ``choice=None``: steepest descent (D6 on hexes, D8 on the grid). With ``choice`` (one
    uniform number in [0, 1) per cell) the receiver is drawn among the *lower* neighbours
    with probability proportional to the drop (Rho8, Fairfield & Leymarie 1991). On a
    smooth inclined plane steepest descent gives straight parallel lines one cell apart;
    the random choice turns them into converging, dendritic networks (Scheidegger's model)
    while a cell in a carved valley still has one clearly lower neighbour. Either way the
    receiver is strictly lower on the filled surface, so the graph stays acyclic.
    """
    z = np.asarray(z, dtype=np.float64)
    n = z.size
    nbr = graph.nbr
    receiver = np.arange(n, dtype=np.int64)
    filled = z.copy()
    rank = np.full(n, -1, dtype=np.int64)
    queued = outlet.copy()
    # outlets that touch the land are the seeds; other outlets just come first
    touching = outlet & ((nbr >= 0) & ~outlet[np.maximum(nbr, 0)]).any(axis=1)
    quiet = np.nonzero(outlet & ~touching)[0]
    rank[quiet] = np.arange(quiet.size)
    counter = quiet.size
    seeds = np.nonzero(touching)[0]
    seeds = seeds[np.lexsort((seeds, z[seeds]))]
    heap = [(float(z[s]), i, int(s)) for i, s in enumerate(seeds)]
    heapq.heapify(heap)
    seq = len(heap)
    zl = z.tolist()
    nb = nbr.tolist()
    fl = filled.tolist()
    q = queued.tolist()
    rk = rank.tolist()
    rc = receiver.tolist()
    pop, push = heapq.heappop, heapq.heappush
    while heap:
        level, _s, c = pop(heap)
        rk[c] = counter
        counter += 1
        for m in nb[c]:
            if m < 0 or q[m]:
                continue
            q[m] = True
            lv = zl[m] if zl[m] > level else level
            fl[m] = lv
            rc[m] = c
            push(heap, (lv, seq, m))
            seq += 1
    rank = np.asarray(rk, dtype=np.int64)
    receiver = np.asarray(rc, dtype=np.int64)
    filled = np.asarray(fl)
    # unreachable cells (isolated components without an outlet) become their own outlets
    lost = rank < 0
    if lost.any():
        idx = np.nonzero(lost)[0]
        rank[idx] = counter + np.arange(idx.size)
        receiver[idx] = idx
        outlet = outlet | lost
    # steepest descent wherever a neighbour drains at a strictly lower level
    valid = nbr >= 0
    nf = np.where(valid, filled[np.maximum(nbr, 0)], np.inf)
    drop = (filled[:, None] - nf) / graph.dist.clip(1e-9)
    drop = np.where(valid & (nf < filled[:, None]), drop, -np.inf)
    if choice is None:
        best = np.argmax(drop, axis=1)
    else:
        weight = np.where(np.isfinite(drop), np.maximum(drop, 0.0), 0.0)
        cum = np.cumsum(weight, axis=1)
        pick = np.asarray(choice, dtype=np.float64).ravel()[:, None] * cum[:, -1:]
        best = np.minimum((cum <= pick).sum(axis=1), nbr.shape[1] - 1)
        # guard the boundary case pick == total (never above a zero-weight slot)
        best = np.where(weight[np.arange(n), best] > 0.0, best, np.argmax(drop, axis=1))
    has = np.isfinite(drop[np.arange(n), best]) & ~outlet
    receiver[has] = nbr[np.nonzero(has)[0], best[has]]
    order = np.argsort(rank, kind="stable")
    return Routing(receiver, rank, order, filled, outlet)


def accumulate(routing: Routing, source: np.ndarray) -> np.ndarray:
    """Sum ``source`` down the receiver graph (upstream first)."""
    acc = np.asarray(source, dtype=np.float64).copy()
    rc = routing.receiver
    for c in routing.order[::-1].tolist():
        r = rc[c]
        if r != c:
            acc[r] += acc[c]
    return acc


def lake_fraction(level, floor, top, valley_fraction):
    """Share of a hex under water at ``level`` (m): the valley floors (``valley_fraction``
    of the hex, at ``floor``) flood first, then the slopes up to the interfluves. The
    slopes are spread evenly between ``floor`` and ``2 top - floor``, so their mean height
    is ``top`` (the TG2 ridge level). ``valley_fraction`` 1 = a flat hex: all or nothing."""
    floor = np.asarray(floor, dtype=np.float64)
    span = np.maximum(np.asarray(top, dtype=np.float64) - floor, 1.0)
    rise = np.asarray(level, dtype=np.float64) - floor
    slopes = np.clip(rise / (2.0 * span), 0.0, 1.0)
    f = np.asarray(valley_fraction, dtype=np.float64)
    return np.where(rise > 0.01, f + (1.0 - f) * slopes, 0.0)


def lake_volume_m3(level, floor, top, valley_fraction, cell_area_m2):
    """Water volume per hex at ``level`` for the hypsometry of :func:`lake_fraction`."""
    floor = np.asarray(floor, dtype=np.float64)
    span = np.maximum(np.asarray(top, dtype=np.float64) - floor, 1.0)
    d = np.maximum(np.asarray(level, dtype=np.float64) - floor, 0.0)
    ramp = np.where(d <= 2.0 * span, d * d / (4.0 * span), d - span)
    f = np.asarray(valley_fraction, dtype=np.float64)
    return (f * d + (1.0 - f) * ramp) * cell_area_m2


def _closed_level(inflow, net, floor, top, valley_fraction, spill, iters=48):
    """Level of a closed lake where evaporation from its area balances the inflow:
    ``inflow + sum(phi(L) * (P - E) * A) = 0`` (bisection; the area grows with L)."""

    def budget(level):
        return inflow + float((lake_fraction(level, floor, top, valley_fraction) * net).sum())

    lo = float(np.min(floor)) + 0.02
    if budget(lo) < 0.0:
        return lo - 0.02  # even the deepest pool evaporates: a dry pan
    a, b = lo, float(spill)
    for _ in range(iters):
        m = 0.5 * (a + b)
        if budget(m) >= 0.0:
            a = m
        else:
            b = m
    return a


@dataclass
class Lakes:
    lake_id: np.ndarray  # int32 per cell, -1 = none
    level_m: np.ndarray  # float32 per cell, NaN = none
    depth_m: np.ndarray
    endorheic_lake: np.ndarray  # bool per cell (closed-lake water surface)
    table: list = field(default_factory=list)


def hydrology(
    z,
    sea,
    graph: Graph,
    cell_area_m2: float,
    runoff_mm_yr,
    precip_mm_yr,
    open_water_evap_mm_yr,
    external_inflow_m3_s=None,
    min_lake_depth_m=2.0,
    channel_loss=0.0,
    choice=None,
    edge_outlet=None,
    valley_floor=None,
    ridge=None,
    valley_fraction=None,
    ledger=False,
):
    """Routing, discharge with lake balances, basins. Returns a dict of arrays + tables.

    ``ledger`` (GWC-C2): also return ``"ledger"``, the routing budget in m^3/yr: sources
    (runoff of the dry part of each hex plus external inflow) + lake out-minus-in - channel
    loss = water arriving at terminal cells (sea, window edge, sink). Off by default, so the
    legacy result is unchanged.

    ``choice``: per-cell uniform numbers for the stochastic receiver choice of
    :func:`route` (``None`` = steepest descent).

    ``channel_loss`` (dimensionless, 0 = off) adds transmission losses of channels where
    evaporation exceeds rain: ``loss = channel_loss * (E - P) * width * length`` with the
    hydraulic-geometry width (:data:`HYDRAULIC_WIDTH`, ``5 * sqrt(Q)`` m) - open-water
    evaporation plus infiltration into a dry bed. Small desert streams dry up; large rivers
    survive (Nile-like).

    ``edge_outlet`` (bool per cell): border cells that may drain out of the domain; ``None``
    makes every border cell an outlet (a closed raster). The pipeline passes the crossings of
    the world drainage, so a cut-out window does not leak water through every edge.

    ``valley_floor`` / ``ridge`` (m per cell, TG2 two-level hexes): water runs and ponds on
    the valley floors, which cover the share ``valley_fraction`` (per cell) of a hex; the
    rest of the hex rises to the interfluves. Routing and depressions then use the valley-
    floor surface (a pit of the hex mean over a drained valley floor is no lake: its water
    leaves through a gorge narrower than a hex), and a lake at level L covers the share
    :func:`lake_fraction` of each hex, which also enters its water balance. A hex is a lake
    hex (``lake_id``) where the water covers at least half of it; smaller covers are sub-hex
    lakes (``lake_fraction`` / ``lake_body_id``, table ``lake_bodies``). Without them every
    flooded hex is wholly water, as before.
    """
    n = z.size
    z = np.asarray(z, dtype=np.float64)
    sea = np.asarray(sea, dtype=bool)
    border = graph.border if edge_outlet is None else graph.border & np.asarray(edge_outlet)
    outlet = sea | (border & ~sea)
    subhex = valley_floor is not None
    if subhex:
        zw = np.where(sea, z, np.asarray(valley_floor, dtype=np.float64).ravel())
        z_top = np.maximum(np.where(sea, z, np.asarray(ridge, dtype=np.float64).ravel()), zw)
        f_v = np.broadcast_to(np.asarray(valley_fraction, dtype=np.float64), (n,)).ravel()
    else:
        zw, z_top, f_v = z, z, np.ones(n)
    routing = route(zw, outlet, graph, choice)
    rc = routing.receiver
    depth_flood = routing.routing_m - zw
    in_dep = (depth_flood > 0.01) & ~routing.outlet

    # depressions = connected cells under the flood level
    idx = np.nonzero(in_dep)[0]
    comp = np.full(n, -1, dtype=np.int64)
    comps: list[np.ndarray] = []
    if idx.size:
        nb = graph.nbr[idx]
        ok = nb >= 0
        both = ok & in_dep[np.maximum(nb, 0)]
        src = np.repeat(idx, 6 if nb.shape[1] == 6 else nb.shape[1])[both.ravel()]
        dst = nb[both]
        local = np.full(n, -1, dtype=np.int64)
        local[idx] = np.arange(idx.size)
        g = coo_matrix((np.ones(src.size), (local[src], local[dst])), shape=(idx.size, idx.size))
        n_comp, labels = connected_components(g, directed=False)
        # stable numbering: by the lowest rank in the component (downstream first)
        first = np.full(n_comp, np.iinfo(np.int64).max)
        np.minimum.at(first, labels, routing.rank[idx])
        renum = np.empty(n_comp, dtype=np.int64)
        renum[np.argsort(first, kind="stable")] = np.arange(n_comp)
        comp[idx] = renum[labels]
        order_c = np.argsort(comp[idx], kind="stable")
        bounds = np.searchsorted(comp[idx][order_c], np.arange(n_comp + 1))
        comps = [idx[order_c][bounds[i] : bounds[i + 1]] for i in range(n_comp)]
    is_lake_comp = np.zeros(len(comps), dtype=bool)
    for i, c in enumerate(comps):
        if depth_flood[c].max() >= min_lake_depth_m:
            is_lake_comp[i] = True
    lake_cells = np.zeros(n, dtype=bool)
    for i, c in enumerate(comps):
        if is_lake_comp[i]:
            lake_cells[c] = True

    lake_loss = np.maximum(np.asarray(open_water_evap_mm_yr), LAKE_SURFACE_LOSS_MIN_MM_YR)
    net = (np.asarray(precip_mm_yr) - lake_loss) / 1000.0 * cell_area_m2
    source = np.where(sea, 0.0, np.asarray(runoff_mm_yr) / 1000.0 * cell_area_m2)  # m^3/yr
    # share of each hex under the spill level of its depression (1 without sub-hex relief)
    phi_spill = np.where(lake_cells, lake_fraction(routing.routing_m, zw, z_top, f_v), 0.0)
    source = source * (1.0 - phi_spill)
    net_spill = net * phi_spill
    if external_inflow_m3_s is not None:
        source = source + np.asarray(external_inflow_m3_s) * SECONDS_PER_YEAR

    # exits of each lake component: cells whose receiver lies outside the component
    exits: dict[int, list[int]] = {}
    for i, c in enumerate(comps):
        if not is_lake_comp[i]:
            continue
        out = c[comp[rc[c]] != i]
        exits[i] = sorted(out.tolist(), key=lambda e: -routing.rank[e])  # upstream first
    remaining = {i: len(v) for i, v in exits.items()}
    inflow = {i: 0.0 for i in exits}
    outflow = {}
    acc = source.copy()
    comp_l = comp.tolist()
    rc_l = rc.tolist()
    deficit = np.maximum(np.asarray(open_water_evap_mm_yr) - np.asarray(precip_mm_yr), 0.0) / 1000.0
    length = float(graph.dist[0, 0])
    lossy = (channel_loss > 0) & ~sea & ~lake_cells & (deficit > 0)
    loss_coef = np.where(lossy, channel_loss * deficit * length * HYDRAULIC_WIDTH[0], 0.0).tolist()
    lost = np.zeros(n)
    passed = np.ones(n)
    for cc in routing.order[::-1].tolist():
        if loss_coef[cc] > 0.0 and acc[cc] > 0.0:
            loss = min(acc[cc], loss_coef[cc] * (acc[cc] / SECONDS_PER_YEAR) ** HYDRAULIC_WIDTH[1])
            passed[cc] = 1.0 - loss / acc[cc]
            lost[cc] = loss
            acc[cc] -= loss
        r = rc_l[cc]
        k = comp_l[cc]
        if k >= 0 and k in exits and comp_l[r] != k:
            inflow[k] += acc[cc]
            remaining[k] -= 1
            acc[cc] = 0.0
            if remaining[k] == 0:
                total_net = float(net_spill[comps[k]].sum())
                out = max(0.0, inflow[k] + total_net)
                outflow[k] = out
                if r != cc:
                    acc[r] += out
            continue
        if r != cc:
            acc[r] += acc[cc]
    # every exit of a lake drains through the main (last processed) one
    for cells in exits.values():
        if len(cells) > 1:
            main = cells[-1]
            for e in cells[:-1]:
                rc[e] = main if routing.rank[main] < routing.rank[e] else rc[e]

    budget = None
    if ledger:
        self_rc = np.asarray(rc_l) == np.arange(n)
        terminal = float(acc[self_rc].sum())
        for k, out in outflow.items():
            e = exits[k][-1]
            if rc_l[e] == e:
                terminal += out
        ext = (
            float(np.asarray(external_inflow_m3_s).sum()) * SECONDS_PER_YEAR
            if external_inflow_m3_s is not None
            else 0.0
        )
        src_total = float(source.sum()) - ext  # runoff of the window's own hexes
        lake_net = float(sum(outflow.get(k, 0.0) - inflow[k] for k in exits))
        lost_total = float(lost.sum())
        budget = {
            "source_m3_yr": src_total,
            "external_inflow_m3_yr": ext,
            "lake_out_minus_in_m3_yr": lake_net,
            "closed_lake_inflow_m3_yr": float(
                sum(inflow[k] for k in exits if outflow.get(k, 0.0) <= 0.0)
            ),
            "channel_loss_m3_yr": lost_total,
            "terminal_m3_yr": terminal,
            "residual_m3_yr": src_total + ext + lake_net - lost_total - terminal,
        }

    lake_id = np.full(n, -1, dtype=np.int32)
    level = np.full(n, np.nan, dtype=np.float32)
    depth = np.full(n, np.nan, dtype=np.float32)
    closed_water = np.zeros(n, dtype=bool)
    playa = np.zeros(n, dtype=bool)
    endorheic_terminal = np.zeros(n, dtype=bool)
    table = []
    dry_basins: list[dict] = []
    lid = 0
    frac = np.zeros(n, dtype=np.float32)  # share of each hex under lake water
    body_id = np.full(n, -1, dtype=np.int32)
    bodies: list[dict] = []
    aridity = np.asarray(precip_mm_yr, np.float64) / np.maximum(
        np.asarray(open_water_evap_mm_yr, np.float64), 1.0
    )
    for k, cells in enumerate(comps):
        if not is_lake_comp[k]:
            continue
        flood_level = float(routing.routing_m[cells].max())
        closed = outflow.get(k, 0.0) <= 0.0 and (inflow[k] + float(net_spill[cells].sum())) < 0.0
        water = cells
        lvl = flood_level
        if subhex:
            zc, ztc = zw[cells], z_top[cells]
            if closed:
                lvl = _closed_level(inflow[k], net[cells], zc, ztc, f_v[cells], flood_level)
                endorheic_terminal[cells] = True
            phi = lake_fraction(lvl, zc, ztc, f_v[cells])
            wet = phi > 0.0
            water = cells[phi >= 0.5]
            body = {
                "id": len(bodies),
                "lake_id": lid if water.size else -1,
                "hexes": int(wet.sum()),
                "lake_hexes": int(water.size),
                "area_km2": round(float(phi.sum()) * cell_area_m2 / 1e6, 3),
                "volume_km3": round(
                    float(lake_volume_m3(lvl, zc, ztc, f_v[cells], cell_area_m2).sum()) / 1e9, 5
                ),
                "level_m": round(lvl, 2),
                "max_depth_m": round(max(lvl - float(zc.min()), 0.0), 2),
                "spill_level_m": round(flood_level, 2),
                "depression_depth_m": round(flood_level - float(zc.min()), 2),
                "potential_volume_km3": round(
                    float(lake_volume_m3(flood_level, zc, ztc, f_v[cells], cell_area_m2).sum())
                    / 1e9,
                    5,
                ),
                "closed": bool(closed),
                "seasonal": False,
                "inflow_m3_s": round(inflow[k] / SECONDS_PER_YEAR, 4),
                "outflow_m3_s": round(outflow.get(k, 0.0) / SECONDS_PER_YEAR, 4),
                "deepest_cell": int(cells[np.argmin(zc)]),
            }
            if closed and not water.size:
                # a small closed lake of a dry climate dries out in the dry season (a pan)
                body["seasonal"] = bool(float(aridity[cells[np.argmin(zc)]]) < 0.5)
                if body["seasonal"] or not wet.any():
                    playa[cells[wet] if wet.any() else cells[np.argmin(zc)]] = True
            if wet.any():
                frac[cells[wet]] = phi[wet]
                body_id[cells[wet]] = body["id"]
                bodies.append(body)
            if water.size:
                lake_id[water] = lid
                level[water] = lvl
                depth[water] = np.maximum(lvl - zw[water], 0.0)
                if closed:
                    closed_water[water] = True
            if not water.size:
                if not wet.any():
                    dry_basins.append(
                        {
                            "basin_cells": int(cells.size),
                            "floor_m": round(lvl, 2),
                            "inflow_m3_s": round(inflow[k] / SECONDS_PER_YEAR, 4),
                            "cell": int(cells[np.argmin(zc)]),
                        }
                    )
                continue
            table.append(
                {
                    "id": lid,
                    "cells": int(water.size),
                    "area_km2": body["area_km2"],
                    "level_m": round(lvl, 2),
                    "max_depth_m": body["max_depth_m"],
                    "basin_cells": int(cells.size),
                    "closed": bool(closed),
                    "inflow_m3_s": round(inflow[k] / SECONDS_PER_YEAR, 4),
                    "outflow_m3_s": round(outflow.get(k, 0.0) / SECONDS_PER_YEAR, 4),
                    "spill_cell": int(rc[exits[k][-1]]) if exits.get(k) else -1,
                    "body_id": body["id"],
                }
            )
            lid += 1
            continue
        if closed:
            # the lake shrinks until evaporation balances the inflow
            order_z = cells[np.argsort(z[cells], kind="stable")]
            budget = inflow[k] + np.cumsum(net[order_z])
            fit = int(np.searchsorted(-budget, 0.0))  # first index where budget < 0
            fit = max(fit, 0)
            water = order_z[:fit]
            if fit:
                # the level lies between the last flooded hex and the next one, where the
                # surplus left after the flooded hexes is used up (the old level was the
                # floor of the last hex: its depth was exactly 0, TG2-13)
                z_last = float(z[order_z[fit - 1]])
                lvl = z_last
                if fit < order_z.size:
                    cost = -float(net[order_z[fit]])
                    share = float(budget[fit - 1]) / cost if cost > 0.0 else 0.0
                    lvl = z_last + min(max(share, 0.0), 1.0) * (float(z[order_z[fit]]) - z_last)
                # a hex the water does not cover (a flat floor at the level) is a dry or
                # seasonal pan, not a lake hex with depth 0
                wet = lvl - z[water] > 0.01
                playa[water[~wet]] = True
                water = water[wet]
            else:
                lvl = float(z[order_z[0]])
                playa[order_z[0]] = True
            endorheic_terminal[cells] = True
        if water.size:
            lake_id[water] = lid
            level[water] = lvl
            depth[water] = np.maximum(lvl - z[water], 0.0)
            if closed:
                closed_water[water] = True
            frac[water] = 1.0
            body_id[water] = len(bodies)
            bodies.append(
                {
                    "id": len(bodies),
                    "lake_id": lid,
                    "hexes": int(water.size),
                    "lake_hexes": int(water.size),
                    "area_km2": round(water.size * cell_area_m2 / 1e6, 3),
                    "volume_km3": round(float(depth[water].sum()) * cell_area_m2 / 1e9, 5),
                    "level_m": round(lvl, 2),
                    "max_depth_m": round(float(depth[water].max()), 2),
                    "closed": bool(closed),
                    "seasonal": False,
                    "inflow_m3_s": round(inflow[k] / SECONDS_PER_YEAR, 4),
                    "outflow_m3_s": round(outflow.get(k, 0.0) / SECONDS_PER_YEAR, 4),
                    "deepest_cell": int(water[np.argmin(z[water])]),
                }
            )
        area_km2 = water.size * cell_area_m2 / 1e6
        if not water.size:
            # the closed basin's inflow evaporates before a lake can form: a dry pan
            # (playa), not a lake; it keeps no lake id but stays a terminal basin
            dry_basins.append(
                {
                    "basin_cells": int(cells.size),
                    "floor_m": round(lvl, 2),
                    "inflow_m3_s": round(inflow[k] / SECONDS_PER_YEAR, 4),
                    "cell": int(cells[np.argmin(z[cells])]),
                }
            )
            continue
        table.append(
            {
                "id": lid,
                "cells": int(water.size),
                "area_km2": round(area_km2, 3),
                "level_m": round(lvl, 2),
                "max_depth_m": round(float(depth[water].max()) if water.size else 0.0, 2),
                "basin_cells": int(cells.size),
                "closed": bool(closed),
                "inflow_m3_s": round(inflow[k] / SECONDS_PER_YEAR, 4),
                "outflow_m3_s": round(outflow.get(k, 0.0) / SECONDS_PER_YEAR, 4),
                "spill_cell": int(rc[exits[k][-1]]) if exits.get(k) else -1,
                "body_id": len(bodies) - 1,
            }
        )
        lid += 1

    discharge = acc / SECONDS_PER_YEAR
    area_acc = accumulate(
        Routing(rc, routing.rank, routing.order, routing.routing_m, routing.outlet),
        np.where(sea, 0.0, cell_area_m2 / 1e6),
    )
    if bodies:
        catch = np.zeros(len(bodies))
        has = body_id >= 0
        np.maximum.at(catch, body_id[has], area_acc[has])
        for b, a in zip(bodies, catch, strict=True):
            b["catchment_area_km2"] = round(float(a), 1)
            b["balance"] = "seasonal" if b["seasonal"] else ("closed" if b["closed"] else "open")

    # basins: every land cell belongs to one terminal (sea, window edge or closed lake)
    basin_term = np.full(n, -1, dtype=np.int64)
    term_kind = {}
    for cc in routing.order.tolist():
        if routing.outlet[cc]:
            basin_term[cc] = cc
            term_kind[cc] = OUTLET_SEA if sea[cc] else OUTLET_EDGE
        elif endorheic_terminal[cc]:
            key = -(comp[cc] + 2)
            basin_term[cc] = key
            term_kind[key] = OUTLET_ENDORHEIC
        else:
            basin_term[cc] = basin_term[rc[cc]]
    land = ~sea
    keys, counts = np.unique(basin_term[land], return_counts=True)
    order_b = np.lexsort((keys, -counts))
    basin_id = np.full(n, -1, dtype=np.int32)
    remap = {int(keys[j]): b for b, j in enumerate(order_b)}
    bl = basin_term[land]
    basin_id[land] = np.array([remap[int(v)] for v in bl], dtype=np.int32) if bl.size else bl
    basins = [
        {
            "id": b,
            "cells": int(counts[j]),
            "area_km2": round(float(counts[j]) * cell_area_m2 / 1e6, 1),
            "terminal": ("sea", "window_edge", "endorheic")[term_kind[int(keys[j])] - 1],
        }
        for b, j in enumerate(order_b)
    ]
    endorheic = np.zeros(n, dtype=bool)
    for b in basins:
        if b["terminal"] == "endorheic":
            endorheic |= basin_id == b["id"]
    # share of a cell's water that reaches the sea or the window edge
    reach = np.zeros(n)
    for cc in routing.order.tolist():
        r = rc[cc]
        if routing.outlet[cc]:
            reach[cc] = 1.0
        elif endorheic_terminal[cc] or r == cc:
            reach[cc] = 0.0
        else:
            reach[cc] = passed[cc] * reach[r]
    return {
        "routing": routing,
        "receiver": rc,
        "discharge_m3_s": discharge,
        "area_km2": area_acc,
        "lake_id": lake_id,
        "lake_level_m": level,
        "lake_depth_m": depth,
        "closed_lake": closed_water,
        "playa_mask": playa,
        "basin_id": basin_id,
        "endorheic_mask": endorheic,
        "lakes": table,
        "lake_fraction": frac,
        "lake_body_id": body_id,
        "lake_bodies": bodies,
        "dry_basins": dry_basins,
        "basins": basins,
        "depression": comp,
        "flood_depth_m": depth_flood,
        "channel_loss_m3_s": lost / SECONDS_PER_YEAR,
        "outflow_share": reach,
        **({"ledger": budget} if budget is not None else {}),
    }


def _splitmix64(x):
    x = x + np.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> np.uint64(31))


def routing_choice(seed: str, n: int, mode: str, layout=None):
    """Per-cell numbers for :func:`route`: fixed by the seed, the same in every step.

    With ``layout`` the number of a hex is a hash of the seed and the hex's **world**
    position, so two windows of one world draw the same number for the same hex and route
    their common area the same way (manual 6.4: routes stable when the window moves).
    Without it (synthetic graphs) the numbers follow the cell index.
    """
    if mode == "steepest":
        return None
    if layout is None:
        return Stream(seed, "v4/routing").random(n)
    hx, hy = layout.centers()
    r = layout.radius
    # hex centres sit on a lattice of 1.5 r by spacing / 2: integer keys on half of it
    kx = np.rint(hx.ravel() / (0.75 * r)).astype(np.int64).astype(np.uint64)
    ky = np.rint(hy.ravel() / (0.25 * layout.spacing_km)).astype(np.int64).astype(np.uint64)
    base = np.uint64(int(Stream(seed, "v4/routing").integer(2**62)))
    with np.errstate(over="ignore"):
        h = _splitmix64(_splitmix64(kx ^ base) ^ (ky * np.uint64(0xD6E8FEB86659FD93)))
    return (h >> np.uint64(11)).astype(np.float64) / float(2**53)


#: Downstream hydraulic geometry (Leopold & Maddock 1953): width = a Q^b, depth = c Q^f,
#: velocity = Q / (width depth); b + f + m = 1. Typical mid-range values, a start for tuning,
#: not a law of every river: Q = 1000 m^3/s gives ~160 m, ~4.8 m, ~1.3 m/s.
HYDRAULIC_WIDTH = (5.0, 0.5)
HYDRAULIC_DEPTH = (0.3, 0.4)


def hydraulic_geometry(q_m3_s):
    """Bankfull-like channel ``(width_m, depth_m, velocity_m_s)`` of the mean discharge."""
    q = np.maximum(np.asarray(q_m3_s, dtype=np.float64), 0.0)
    width = HYDRAULIC_WIDTH[0] * q ** HYDRAULIC_WIDTH[1]
    depth = HYDRAULIC_DEPTH[0] * q ** HYDRAULIC_DEPTH[1]
    with np.errstate(divide="ignore", invalid="ignore"):
        velocity = np.where(q > 0, q / np.maximum(width * depth, 1e-12), 0.0)
    return width, depth, velocity


def river_network(
    hyd: dict,
    land,
    layout,
    threshold_m3_s: float,
    slope_m_per_km,
    min_area_km2: float = 0.0,
    min_system_area_km2: float = 0.0,
):
    """River cells, Strahler order and segments as world polylines.

    A cell is a river where discharge and upstream area reach the thresholds. Then whole
    systems are generalised away when the basin at their last river cell (mouth, lake or
    window edge) is smaller than ``min_system_area_km2``.
    """
    q = hyd["discharge_m3_s"]
    rc = hyd["receiver"]
    lake = hyd["lake_id"] >= 0
    area = hyd["area_km2"]
    river = land & ~lake & (q >= threshold_m3_s) & (area >= min_area_km2 - 1e-6)
    n = q.size
    rank = hyd["routing"].rank
    if min_system_area_km2 > 0.0:
        terminal = np.arange(n)
        cells = np.nonzero(river)[0]
        for c in cells[np.argsort(rank[cells], kind="stable")].tolist():  # downstream first
            r = int(rc[c])
            if r != c and river[r]:
                terminal[c] = terminal[r]
        river &= area[terminal] >= min_system_area_km2 - 1e-6
    donors: list[list[int]] = [[] for _ in range(n)]
    for c in np.nonzero(river)[0].tolist():
        r = int(rc[c])
        if r != c and river[r]:
            donors[r].append(c)
    strahler = np.zeros(n, dtype=np.uint8)
    for c in sorted(np.nonzero(river)[0].tolist(), key=lambda x: -rank[x]):  # upstream first
        ds = donors[c]
        if not ds:
            strahler[c] = 1
        else:
            orders = sorted((int(strahler[d]) for d in ds), reverse=True)
            strahler[c] = orders[0] + 1 if len(orders) > 1 and orders[1] == orders[0] else orders[0]
    hx, hy = layout.centers()
    hx, hy = hx.ravel(), hy.ravel()
    starts = [c for c in np.nonzero(river)[0].tolist() if len(donors[c]) != 1]
    starts.sort(key=lambda c: (rank[c], c))
    seg_of = np.full(n, -1, dtype=np.int64)
    segments = []
    lake_id = hyd["lake_id"]
    for s in starts:
        cells = [s]
        c = s
        while True:
            r = int(rc[c])
            if r == c or not river[r] or len(donors[r]) != 1:
                break
            cells.append(r)
            c = r
        end = int(rc[cells[-1]])
        sid = len(segments)
        seg_of[cells] = sid
        if end == cells[-1]:
            mouth = "window_edge"
        elif not land[end]:
            mouth = "sea"
        elif lake_id[end] >= 0:
            mouth = "endorheic" if hyd["closed_lake"][end] else "lake"
        elif river[end]:
            mouth = "none"  # flows on into the next segment
        else:
            mouth = "endorheic" if hyd["endorheic_mask"][end] else "lake"
        xs = [float(hx[k]) for k in cells]
        ys = [float(hy[k]) for k in cells]
        if end != cells[-1]:  # connect to the junction / mouth
            xs.append(float(0.5 * (hx[cells[-1]] + hx[end])) if mouth != "none" else float(hx[end]))
            ys.append(float(0.5 * (hy[cells[-1]] + hy[end])) if mouth != "none" else float(hy[end]))
        else:  # leaves the window: carry the line on to the nearest edge of the window
            b = layout.bounds
            x, y = xs[-1], ys[-1]
            side = int(np.argmin((x - b.xmin, b.xmax - x, y - b.ymin, b.ymax - y)))
            xs.append(float(b.xmin if side == 0 else b.xmax if side == 1 else x))
            ys.append(float(b.ymin if side == 2 else b.ymax if side == 3 else y))
        sl = np.asarray(slope_m_per_km)[cells]
        w_m, d_m, v_ms = hydraulic_geometry(q[cells[-1]])
        segments.append(
            {
                "id": sid,
                "cells": cells,
                "x_km": xs,
                "y_km": ys,
                "strahler": int(strahler[cells[-1]]),
                "length_km": round(len(cells) * layout.spacing_km, 2),
                "discharge_m3_s": round(float(q[cells[-1]]), 3),
                "width_m": round(float(w_m), 1),
                "depth_m": round(float(d_m), 2),
                "velocity_m_s": round(float(v_ms), 2),
                "drainage_area_km2": round(float(hyd["area_km2"][cells[-1]]), 1),
                "mean_slope_m_per_km": round(float(sl.mean()), 4),
                "mouth": mouth,
                "next_cell": end,
                "next_segment": -1,
                "basin_id": int(hyd["basin_id"][cells[-1]]),
            }
        )
    for seg in segments:
        if seg["mouth"] == "none":
            seg["next_segment"] = int(seg_of[seg["next_cell"]])
    mouths = np.zeros(n, dtype=bool)
    for seg in segments:
        if seg["mouth"] in ("sea", "lake", "endorheic", "window_edge"):
            mouths[seg["cells"][-1]] = True
    return river, strahler, segments, mouths


def river_systems(segments: list[dict]) -> list[dict]:
    """Rivers from mouth to the farthest source along the larger tributary (main stem)."""
    up: dict[int, list[int]] = {}
    for s in segments:
        if s["next_segment"] >= 0:
            up.setdefault(s["next_segment"], []).append(s["id"])
    systems = []
    for s in segments:
        if s["next_segment"] >= 0:
            continue
        stem, total, area = [s["id"]], s["length_km"], s["drainage_area_km2"]
        cur = s["id"]
        count = 1
        stack = list(up.get(cur, []))
        while stack:
            count += 1
            stack.extend(up.get(stack.pop(), []))
        while up.get(cur):
            nxt = max(up[cur], key=lambda i: (segments[i]["discharge_m3_s"], -i))
            stem.append(nxt)
            total += segments[nxt]["length_km"]
            cur = nxt
        systems.append(
            {
                "mouth_segment": s["id"],
                "mouth": s["mouth"],
                "discharge_m3_s": s["discharge_m3_s"],
                "drainage_area_km2": area,
                "main_stem_length_km": round(total, 1),
                "strahler": s["strahler"],
                "segments": count,
                "main_stem": stem,
            }
        )
    systems.sort(key=lambda r: (-r["discharge_m3_s"], r["mouth_segment"]))
    for i, r in enumerate(systems):
        r["id"] = i
    return systems
