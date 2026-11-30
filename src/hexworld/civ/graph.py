"""Directed, seasonal, multimodal mobility graph (TZ 6.0 §9, 6.0.1 §§22-23).

Not a road network: physical feasibility and relative effort of movement for a declared
capability profile. Layers and nodes:

* **land** — one node per dry-land hex; a hex crossed by a river is split into *bank
  sectors* (arcs between the river arms that leave the hex), so a walker can reach the
  river from either bank but crosses it only through an explicit **ford / ferry edge**
  of that arm (§23, R26: no land edge across a river by adjacency of centres);
* **river** — one node per channel cell (and delta-branch cell); directed downstream and
  upstream edges with the gates of :mod:`navigation` (R12-R14);
* **lake** — one node per lake cell, edges inside the same lake only (R23);
* **sea** — one node per ocean cell, depth / ice / offshore range / current (T63).

Transfers (bank access, lake shore, sea shore, river mouth) are explicit edges with a
handling cost; no teleport between layers (T61). Costs are non-negative and finite when
passable; a closed edge is absent (never an epsilon). Edge geometry is built once per
snapshot; costs per (profile, month, objective) are computed on demand.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from .. import hexgrid
from . import navigation as nv

LAND, FORD, RDOWN, RUP, LAKE, SEA, BANK, LSHORE, SSHORE = range(9)
KIND_RU = {
    LAND: "суша",
    FORD: "переправа через реку",
    RDOWN: "река вниз",
    RUP: "река вверх",
    LAKE: "озеро",
    SEA: "море",
    BANK: "пересадка у берега реки",
    LSHORE: "пересадка у озера",
    SSHORE: "пересадка у моря",
}
LAYER_RU = {0: "суша", 1: "река", 2: "озеро", 3: "море"}

#: land modes: base speed on flat km/h (foot uses Tobler), max path grade, effort per t·km [К]
LAND_MODES = {
    "foot": {"speed": None, "max_grade": None, "effort": 1.0},
    "pack": {"speed": 4.0, "max_grade": 0.30, "effort": 0.25},
    "cart": {"speed": 3.5, "max_grade": 0.08, "effort": 0.12},
}
OFFPATH = 0.6  # reference_profile offpath_walk_multiplier
FORD_DEPTH_M = {"foot": 0.9, "pack": 1.0, "cart": 0.6}  # scenario limits, not safety rules [К]
FORD_VEL_MS = {"foot": 1.2, "pack": 1.4, "cart": 1.0}
HANDLING_H = {BANK: 1.0, LSHORE: 1.0, SSHORE: 2.0, "mouth": 3.0, "ferry": 1.5}
EFFORT = {"river_down": 0.03, "river_up": 0.05, "lake": 0.04, "sea": 0.02, "transfer": 2.0}


def _dir_angles():
    out = []
    for dq, dr in hexgrid.AXIAL_DIRECTIONS:
        x, y = hexgrid.axial_to_plane(dq, dr, 1.0)
        out.append(math.atan2(float(y), float(x)))
    return np.asarray(out)


ANG = _dir_angles()
POS = np.argsort(np.argsort(ANG))  # angular position (0..5) of each direction
REV = np.array([3, 4, 5, 0, 1, 2])


def tobler_kmh(grade):
    """Tobler's hiking function on-path [Ф reference R08], km/h; grade = rise/run."""
    return 6.0 * np.exp(-3.5 * np.abs(np.asarray(grade, dtype=np.float64) + 0.05))


@dataclass
class Topology:
    n_nodes: int
    layer: np.ndarray  # int8 per node: 0 land, 1 river, 2 lake, 3 sea
    cell: np.ndarray  # hex of every node
    land_node: np.ndarray  # (n, 6) node of a land hex seen through direction d (-1 none)
    base_node: np.ndarray  # (n,) first land node of a hex (-1 none)
    river_node: np.ndarray  # (n,)
    lake_node: np.ndarray
    sea_node: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    kind: np.ndarray  # int8
    length_km: np.ndarray
    aux: np.ndarray  # river link index (river / ford / mouth edges), else -1
    links: object  # navigation.RiverLinks
    sectors: np.ndarray  # (n,) number of land nodes of a hex
    path_grade: np.ndarray  # (n,) sub-hex path grade proxy (q25 slope of dry units)
    offshore_km: np.ndarray  # (n,) distance of a sea hex to the nearest land, km


def _path_grade(ctx):
    """Sub-hex path grade: the 25 % quantile of the slope of the dry terrain units of the
    hex (area-weighted); without units the hex mean slope (proxy)."""
    n = ctx.n
    U = ctx.units
    out = np.full(n, np.nan)
    if U and "slope_deg" in U:
        h = np.asarray(U["unit_hex"], dtype=np.int64)
        w = np.asarray(U["unit_weight_hex"], dtype=np.float64)
        s = np.asarray(U["slope_deg"], dtype=np.float64)
        dry = np.asarray(U["unit_surface_type"]) == 0
        h, w, s = h[dry], w[dry], s[dry]
        order = np.lexsort((s, h))
        h, w, s = h[order], w[order], s[order]
        cw = np.cumsum(w)
        start = np.searchsorted(h, np.arange(n), side="left")
        end = np.searchsorted(h, np.arange(n), side="right")
        has = end > start
        base = np.where(start > 0, cw[np.maximum(start - 1, 0)], 0.0)
        base = np.where(start > 0, base, 0.0)
        tot = np.where(has, cw[np.maximum(end - 1, 0)] - base, 0.0)
        target = base + 0.25 * tot
        k = np.searchsorted(cw, target, side="left")
        k = np.clip(k, start, np.maximum(end - 1, start))
        out[has] = s[k[has]]
    if "slope_deg" in ctx.f:
        sd = np.asarray(ctx.f["slope_deg"], dtype=np.float64)
        out = np.where(np.isfinite(out), out, sd)
    return np.tan(np.radians(np.nan_to_num(out, nan=0.0)))


def build_topology(ctx) -> Topology:
    n = ctx.n
    f = ctx.f
    nbr = np.asarray(ctx.nbr)
    land = np.asarray(f["land_mask"]).ravel()
    lake = np.asarray(f["lake_id"]).ravel() >= 0
    ocean = np.asarray(f["ocean_mask"]).ravel()
    dry = land & ~lake
    links = nv.RiverLinks(ctx)
    # river arms per cell and direction
    arm = np.full((n, 6), -1, dtype=np.int64)  # link index of the arm leaving the hex at d
    dir_of = {}
    for d in range(6):
        dir_of[d] = nbr[:, d]
    for k, (a, b) in enumerate(zip(links.src.tolist(), links.dst.tolist(), strict=True)):
        for c, t in ((a, b), (b, a)):
            row = nbr[c]
            hit = np.nonzero(row == t)[0]
            if hit.size:
                arm[c, int(hit[0])] = k
    is_arm = arm >= 0
    nsec = np.where(dry, np.maximum(1, is_arm.sum(axis=1)), 0)
    nsec = np.where(dry & (is_arm.sum(axis=1) == 1), 1, nsec)
    base = np.full(n, -1, dtype=np.int64)
    base[dry] = 0
    counts = np.where(dry, nsec, 0)
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    base = np.where(dry, starts, -1)
    n_land = int(counts.sum())
    # node seen through each direction: for a non-arm direction the sector containing it;
    # for an arm direction the sector just counter-clockwise ("left"); "right" = previous
    land_node = np.full((n, 6), -1, dtype=np.int64)
    right_node = np.full((n, 6), -1, dtype=np.int64)
    simple = dry & (nsec == 1)
    land_node[simple] = base[simple][:, None]
    right_node[simple] = base[simple][:, None]
    multi = np.nonzero(dry & (nsec > 1))[0]
    order_dirs = np.argsort(POS)  # directions in counter-clockwise order
    for c in multi.tolist():
        arms_pos = sorted(int(POS[d]) for d in range(6) if is_arm[c, d])
        k = len(arms_pos)
        for d in range(6):
            p = int(POS[d])
            # sector j covers positions in (arms_pos[j], arms_pos[j+1]) cyclic
            j = max(i for i in range(k) if arms_pos[i] <= p) if p >= arms_pos[0] else k - 1
            if is_arm[c, d]:
                land_node[c, d] = base[c] + j  # left: just counter-clockwise of the arm
                right_node[c, d] = base[c] + (j - 1) % k
            else:
                land_node[c, d] = base[c] + j
                right_node[c, d] = base[c] + j
    del order_dirs
    # water nodes
    river_cells = np.unique(
        np.concatenate([links.src, links.dst[~ocean[links.dst] & ~lake[links.dst]]])
    )
    river_node = np.full(n, -1, dtype=np.int64)
    river_node[river_cells] = n_land + np.arange(river_cells.size)
    lake_cells = np.nonzero(lake)[0]
    lake_node = np.full(n, -1, dtype=np.int64)
    off = n_land + river_cells.size
    lake_node[lake_cells] = off + np.arange(lake_cells.size)
    off += lake_cells.size
    sea_cells = np.nonzero(ocean)[0]
    sea_node = np.full(n, -1, dtype=np.int64)
    sea_node[sea_cells] = off + np.arange(sea_cells.size)
    n_nodes = off + sea_cells.size
    layer = np.zeros(n_nodes, dtype=np.int8)
    cell = np.zeros(n_nodes, dtype=np.int64)
    land_cells = np.nonzero(dry)[0]
    cell[:n_land] = np.repeat(land_cells, counts[land_cells])
    layer[n_land : n_land + river_cells.size] = 1
    cell[n_land : n_land + river_cells.size] = river_cells
    layer[n_land + river_cells.size : off] = 2
    cell[n_land + river_cells.size : off] = lake_cells
    layer[off:] = 3
    cell[off:] = sea_cells
    S, D, K, Lk, A = [], [], [], [], []
    sp = ctx.spacing_km

    def add(s, d, k, length, aux=None):
        s = np.asarray(s, dtype=np.int64)
        d = np.asarray(d, dtype=np.int64)
        ok = (s >= 0) & (d >= 0) & (s != d)
        S.append(s[ok])
        D.append(d[ok])
        K.append(np.full(int(ok.sum()), k, dtype=np.int8))
        Lk.append(np.broadcast_to(np.asarray(length, dtype=np.float64), s.shape)[ok])
        A.append(
            np.broadcast_to(np.asarray(-1 if aux is None else aux, dtype=np.int64), s.shape)[ok]
        )

    for d in range(6):
        c = np.nonzero(dry)[0]
        t = nbr[c, d]
        ok = t >= 0
        c, t = c[ok], t[ok]
        both = dry[t]
        cc, tt = c[both], t[both]
        rd = REV[d]
        arm_here = is_arm[cc, d]
        # off-arm moves: sector containing d -> sector of the neighbour containing rev(d)
        add(land_node[cc[~arm_here], d], land_node[tt[~arm_here], rd], LAND, sp)
        # along an arm: left bank stays left, right stays right (orientation flips)
        ca, ta = cc[arm_here], tt[arm_here]
        add(land_node[ca, d], right_node[ta, rd], LAND, sp)
        add(right_node[ca, d], land_node[ta, rd], LAND, sp)
        # shores
        lk = lake[t]
        add(land_node[c[lk], d], lake_node[t[lk]], LSHORE, 0.5 * sp)
        add(lake_node[t[lk]], land_node[c[lk], d], LSHORE, 0.5 * sp)
        add(right_node[c[lk], d], lake_node[t[lk]], LSHORE, 0.5 * sp)
        oc = ocean[t]
        add(land_node[c[oc], d], sea_node[t[oc]], SSHORE, 0.5 * sp)
        add(sea_node[t[oc]], land_node[c[oc], d], SSHORE, 0.5 * sp)
        add(right_node[c[oc], d], sea_node[t[oc]], SSHORE, 0.5 * sp)
        add(sea_node[t[oc]], right_node[c[oc], d], SSHORE, 0.5 * sp)
        # fords across the arm leaving at d (both directions), within the hex
        fa = c[is_arm[c, d] & (nsec[c] > 1)]
        add(land_node[fa, d], right_node[fa, d], FORD, 0.0, arm[fa, d])
        add(right_node[fa, d], land_node[fa, d], FORD, 0.0, arm[fa, d])
        # lake and sea adjacency
        lc = lake_cells
        tl = nbr[lc, d]
        okl = (tl >= 0) & (tl >= 0)
        okl[okl] = lake[tl[okl]]
        okl[okl] &= (
            np.asarray(f["lake_id"]).ravel()[tl[okl]] == np.asarray(f["lake_id"]).ravel()[lc[okl]]
        )
        add(lake_node[lc[okl]], lake_node[tl[okl]], LAKE, sp)
        sc = sea_cells
        ts = nbr[sc, d]
        oks = ts >= 0
        oks[oks] = ocean[ts[oks]]
        add(sea_node[sc[oks]], sea_node[ts[oks]], SEA, sp, d)
    # bank access: every land sector of a channel cell <-> its river node
    rc_land = river_cells[dry[river_cells]]
    for j in range(6):
        has = nsec[rc_land] > j
        cc = rc_land[has]
        add(base[cc] + j, river_node[cc], BANK, 0.0)
        add(river_node[cc], base[cc] + j, BANK, 0.0)
    # river links (downstream along the link, upstream reverse)
    s_node = river_node[links.src]
    d_node = np.where(
        ocean[links.dst],
        sea_node[links.dst],
        np.where(lake[links.dst], lake_node[links.dst], river_node[links.dst]),
    )
    idx = np.arange(links.src.size)
    add(s_node, d_node, RDOWN, links.length_m / 1000.0, idx)
    add(d_node, s_node, RUP, links.length_m / 1000.0, idx)
    src = np.concatenate(S)
    dst = np.concatenate(D)
    kind = np.concatenate(K)
    length = np.concatenate(Lk)
    aux = np.concatenate(A)
    # distance of sea cells to land (km), for the offshore range of a vessel
    from scipy import ndimage

    grid_land = land.reshape(ctx.shape)
    dist = ndimage.distance_transform_edt(~grid_land) * sp
    return Topology(
        n_nodes=int(n_nodes),
        layer=layer,
        cell=cell,
        land_node=land_node,
        base_node=base,
        river_node=river_node,
        lake_node=lake_node,
        sea_node=sea_node,
        src=src,
        dst=dst,
        kind=kind,
        length_km=length,
        aux=aux,
        links=links,
        sectors=nsec,
        path_grade=_path_grade(ctx),
        offshore_km=dist.ravel(),
    )


@dataclass
class Profile:
    """Capability profile of movement (§9.1): permitted land modes, river vessel, sea
    vessel; objective ``time`` (h) or ``effort`` (effort units per tonne)."""

    land_modes: tuple = ("foot",)
    river_vessel: str | None = None
    sea_vessel: str | None = None
    objective: str = "time"
    strict: bool = True  # strict graph: conditional / unknown edges closed
    portage: bool = False

    def key(self):
        return (self.land_modes, self.river_vessel, self.sea_vessel, self.objective, self.strict)


def profile_for_era(
    era: dict, river_vessel=None, user_vessels=(), objective="time", strict=True
) -> Profile:
    perm = set(era.get("permissions", ()))
    modes = tuple(m for m in ("foot", "pack", "cart") if m == "foot" or m in perm)
    sea = None
    for v in nv.SEA_ORDER:
        if v in perm:
            sea = v
    if "powered_ship" in perm:
        sea = "powered_ship"
    if river_vessel is None:
        from .navigation import load_vessels

        prof = next(
            (p for p in load_vessels()["era_river_profiles"] if p["era_id"] == era["id"]), None
        )
        allowed = list(prof["allowed_vessel_ids"]) if prof else []
        allowed += [
            v for v in user_vessels if prof and v in prof["optional_user_enabled_vessel_ids"]
        ]
        river_vessel = allowed[-1] if allowed else None
    return Profile(
        land_modes=modes,
        river_vessel=river_vessel,
        sea_vessel=sea,
        objective=objective,
        strict=strict,
    )


def _transfer(ctx, effort: bool, handling_h: float) -> float:
    """Cost of a mode change at a shore / bank: handling plus walking half a hex between
    the hex's landing and its node (no free crossing of a hex through two transfers)."""
    half_walk = 0.5 * ctx.spacing_km / (6.0 * OFFPATH)
    return (
        EFFORT["transfer"] + 0.5 * ctx.spacing_km * LAND_MODES["foot"]["effort"]
        if effort
        else handling_h + half_walk
    )


def edge_costs(topo: Topology, ctx, prof: Profile, month: int) -> tuple[np.ndarray, np.ndarray]:
    """Cost of every edge for ``prof`` in ``month`` (inf = closed) and the status code
    (0 feasible, 1 conditional used only by the optimistic graph, 2 closed)."""
    f = ctx.f
    E = topo.src.size
    cost = np.full(E, np.inf)
    status = np.full(E, 2, dtype=np.int8)
    cs, cd = topo.cell[topo.src], topo.cell[topo.dst]
    T = ctx.monthly.get("temperature_monthly_c")
    tm = np.asarray(T[month], dtype=np.float64) if T is not None else np.full(ctx.n, 10.0)
    swe = ctx.monthly.get("snowpack_monthly_swe_mm")
    swe_m = np.asarray(swe[month], dtype=np.float64) if swe is not None else np.zeros(ctx.n)
    z = np.asarray(f["elevation_m"], dtype=np.float64)
    ice = np.asarray(f.get("permanent_ice_mask", np.zeros(ctx.n, bool)), dtype=bool)
    canopy = np.asarray(f.get("tree_canopy_fraction", np.zeros(ctx.n)), dtype=np.float64)
    sand = np.asarray(f.get("cover_sand", np.zeros(ctx.n)), dtype=np.float64)
    wet = np.asarray(f.get("waterlogging_months", np.zeros(ctx.n)), dtype=np.float64)
    effort = prof.objective == "effort"
    # -- land ------------------------------------------------------------------------------
    m = topo.kind == LAND
    a, b = cs[m], cd[m]
    d_km = topo.length_km[m]
    grade = (z[b] - z[a]) / (d_km * 1000.0)
    g_loc = 0.5 * (topo.path_grade[a] + topo.path_grade[b])
    rough = 0.5 * (tobler_kmh(g_loc) + tobler_kmh(-g_loc)) / tobler_kmh(0.0)
    terrain = np.ones(a.size)
    snow = 0.5 * (swe_m[a] + swe_m[b])
    terrain *= np.where(snow > 300, 0.25, np.where(snow > 50, 0.5, 1.0))
    terrain *= np.where(0.5 * (canopy[a] + canopy[b]) > 0.7, 0.7, 1.0)
    terrain *= np.where(0.5 * (sand[a] + sand[b]) > 0.5, 0.7, 1.0)
    terrain *= np.where(np.maximum(wet[a], wet[b]) >= 3, 0.7, 1.0)
    blocked = ice[a] | ice[b]
    best = np.full(a.size, np.inf)
    for mode in prof.land_modes:
        spec = LAND_MODES[mode]
        if spec["speed"] is None:
            v = tobler_kmh(grade) * OFFPATH * rough * terrain
        else:
            v = spec["speed"] * (tobler_kmh(grade) / tobler_kmh(0.0)) * rough * terrain
        ok = ~blocked & (v > 0.05)
        if spec["max_grade"] is not None:
            ok &= np.maximum(np.abs(grade), g_loc) <= spec["max_grade"]
        c = np.where(ok, (d_km * spec["effort"]) if effort else d_km / np.maximum(v, 1e-9), np.inf)
        best = np.minimum(best, c)
    cost[m] = best
    status[m] = np.where(np.isfinite(best), 0, 2)
    # -- river links ----------------------------------------------------------------------
    links = topo.links
    if prof.river_vessel is not None and links.src.size:
        scr = nv.screen_river(links, nv.vessel(prof.river_vessel))
        for kind, sk, tk, ek in (
            (RDOWN, "status_down", "time_down_h", "river_down"),
            (RUP, "status_up", "time_up_h", "river_up"),
        ):
            mm = topo.kind == kind
            li = topo.aux[mm]
            st = scr[sk][li, month]
            t = scr[tk][li, month]
            okk = (st == 0) if prof.strict else (st <= 1)
            okk &= np.isfinite(t)
            mouth = links.kind[li] == "river_to_sea"
            c = (topo.length_km[mm] * EFFORT[ek]) if effort else t
            c = c + np.where(mouth, EFFORT["transfer"] if effort else HANDLING_H["mouth"], 0.0)
            cost[mm] = np.where(okk, c, np.inf)
            status[mm] = np.where(okk, np.minimum(st, 1), 2)
        # bank access: needs a vessel; banks steeper than ~15° path grade are not landings
        mb = topo.kind == BANK
        land_cell = np.where(topo.layer[topo.src[mb]] == 0, cs[mb], cd[mb])
        okb = topo.path_grade[land_cell] < math.tan(math.radians(15.0))
        cost[mb] = np.where(okb, _transfer(ctx, effort, HANDLING_H[BANK]), np.inf)
        status[mb] = np.where(okb, 0, 2)
        # lakes: the river vessel, open water above the ice threshold, enough depth
        ves = nv.vessel(prof.river_vessel)
        need = float(ves["draft_loaded_m"]) + float(ves["clearance_m"])
        ml = topo.kind == LAKE
        depth = np.asarray(f.get("lake_depth_m", np.zeros(ctx.n)), dtype=np.float64)
        okl = (tm[cs[ml]] >= nv.ICE_T_C[0]) & (depth[cs[ml]] >= need) & (depth[cd[ml]] >= need)
        if ves.get("propulsion") == "drift":
            okl &= False
        v = float(ves["through_water_speed_mps"]) * 3.6
        cost[ml] = np.where(
            okl, topo.length_km[ml] * (EFFORT["lake"] if effort else 1.0 / max(v, 1e-9)), np.inf
        )
        status[ml] = np.where(okl, 0, 2)
        mls = topo.kind == LSHORE
        cost[mls] = _transfer(ctx, effort, HANDLING_H[LSHORE])
        status[mls] = 0
    # -- sea ----------------------------------------------------------------------------------
    if prof.sea_vessel is not None:
        sv = nv.SEA_VESSELS[prof.sea_vessel]
        ms = topo.kind == SEA
        a, b = cs[ms], cd[ms]
        depth = np.asarray(f.get("water_depth_m", np.full(ctx.n, 100.0)), dtype=np.float64)
        ok = (depth[a] >= sv["draft_m"]) & (depth[b] >= sv["draft_m"])
        if sv["max_offshore_km"] is not None:
            ok &= np.maximum(topo.offshore_km[a], topo.offshore_km[b]) <= sv["max_offshore_km"]
        si = ctx.monthly.get("sea_ice")
        if si is not None:
            conc = np.maximum(
                np.nan_to_num(np.asarray(si[month], dtype=np.float64)[a]),
                np.nan_to_num(np.asarray(si[month], dtype=np.float64)[b]),
            )
            ok &= conc <= (0.1 if prof.strict else 0.3)
        cu, cv = nv.sea_current_kmh(ctx, month)
        v = np.full(a.size, sv["speed_kmh"])
        if cu is not None:
            dx = ctx.x_km[b] - ctx.x_km[a]
            dy = ctx.y_km[b] - ctx.y_km[a]
            L = np.maximum(np.hypot(dx, dy), 1e-9)
            par = 0.5 * ((cu[a] + cu[b]) * dx + (cv[a] + cv[b]) * dy) / L
            v = v + par
        ok &= v > 0.5
        cost[ms] = np.where(
            ok,
            topo.length_km[ms] * (EFFORT["sea"] if effort else 1.0 / np.maximum(v, 1e-9)),
            np.inf,
        )
        status[ms] = np.where(ok, 0, 2)
        mss = topo.kind == SSHORE
        land_cell = np.where(topo.layer[topo.src[mss]] == 0, cs[mss], cd[mss])
        coast = np.asarray(f.get("coast_type", np.zeros(ctx.n)), dtype=np.int64)
        okc = coast[land_cell] != 1  # ice coast: no landing
        cost[mss] = np.where(okc, _transfer(ctx, effort, HANDLING_H[SSHORE]), np.inf)
        status[mss] = np.where(okc, 0, 2)
    # -- fords / ferries ------------------------------------------------------------------------
    mf = topo.kind == FORD
    if mf.any():
        c_f, s_f = ford_costs(topo, ctx, prof, month, mf)
        cost[mf] = c_f
        status[mf] = s_f
    return cost, status


def ford_costs(topo: Topology, ctx, prof: Profile, month: int, mf=None):
    """Costs and statuses of the river-crossing edges only (fords on foot / pack / cart by
    a depth and velocity interval of the arm; ferry with a permitted craft). Used by the
    graph and, alone, by the crossing summaries (no full graph per month)."""
    links = topo.links
    mf = (topo.kind == FORD) if mf is None else mf
    li = topo.aux[mf]
    effort = prof.objective == "effort"
    T = ctx.monthly.get("temperature_monthly_c")
    cs = topo.cell[topo.src[mf]]
    tm = np.asarray(T[month], dtype=np.float64)[cs] if T is not None else np.full(cs.size, 10.0)
    w, dpt = nv.central_depth(links)
    qm = links.q_monthly[li, month]
    wm, dm = w[li, month], dpt[li, month]
    with np.errstate(divide="ignore", invalid="ignore"):
        u = np.where(qm > 0, qm / np.maximum(wm * dm, 1e-9), 0.0)
    dry_bed = qm < nv.Q_DRY
    hi_d = 1.2 * dm  # ford depth interval: deepest crossing line within the proxy
    lo_d = 0.5 * dm
    best = np.full(li.size, np.inf)
    st_best = np.full(li.size, 2, dtype=np.int8)
    frozen_m = tm < nv.ICE_T_C[0]
    for mode in prof.land_modes:
        lim, vlim = FORD_DEPTH_M[mode], FORD_VEL_MS[mode]
        feas = dry_bed | ((hi_d <= lim) & (u <= vlim) & ~frozen_m)
        # under ice: a frost is no evidence of a load-bearing ice crossing (R27)
        cond = ~feas & (((lo_d <= lim) & (u <= vlim)) | frozen_m)
        okk = feas | (cond & (not prof.strict))
        c = np.where(okk, (EFFORT["transfer"] if effort else 0.5 + wm / 1000.0 / 2.0), np.inf)
        best = np.minimum(best, c)
        st_best = np.where(okk, np.minimum(st_best, np.where(feas, 0, 1)), st_best)
    if prof.river_vessel is not None or prof.sea_vessel is not None:
        # boat / ferry crossing with the permitted craft: open water, current limit
        frozen = tm < nv.ICE_T_C[1]
        okf = ~dry_bed & ~frozen & (u <= 2.0)
        c = np.where(okf, EFFORT["transfer"] if effort else HANDLING_H["ferry"], np.inf)
        st_best = np.where(okf & ~np.isfinite(best), 0, st_best)
        best = np.minimum(best, c)
    return best, np.where(np.isfinite(best), st_best, 2).astype(np.int8)


def to_csr(topo: Topology, cost: np.ndarray):
    """CSR matrix of the finite edges; parallel edges keep the minimum (never summed)."""
    ok = np.isfinite(cost)
    s, d, c = topo.src[ok], topo.dst[ok], cost[ok]
    c = np.maximum(c, 1e-6)  # strictly positive (zero would vanish in a sparse matrix)
    key = s * topo.n_nodes + d
    order = np.lexsort((c, key))
    key, s, d, c = key[order], s[order], d[order], c[order]
    first = np.ones(key.size, dtype=bool)
    first[1:] = key[1:] != key[:-1]
    return csr_matrix((c[first], (s[first], d[first])), shape=(topo.n_nodes, topo.n_nodes))


def shortest(g, sources, limit=None, min_only=False):
    kw = {"directed": True, "indices": np.asarray(sources, dtype=np.int64)}
    if limit is not None:
        kw["limit"] = float(limit)
    if min_only:
        kw["min_only"] = True
    return dijkstra(g, **kw)


def stable_pred(g, dist, tol=1e-9):
    """Deterministic shortest-path tree: among tight in-edges the smallest predecessor id
    (independent of library tie order). ``dist``: one row of distances."""
    coo = g.tocoo()
    s, d, w = coo.row, coo.col, coo.data
    ok = np.isfinite(dist[s]) & np.isfinite(dist[d])
    s, d, w = s[ok], d[ok], w[ok]
    tight = np.abs(dist[s] + w - dist[d]) <= tol * np.maximum(1.0, np.abs(dist[d]))
    s, d = s[tight], d[tight]
    pred = np.full(dist.size, -1, dtype=np.int64)
    if s.size:
        order = np.lexsort((s, d))
        s, d = s[order], d[order]
        first = np.ones(d.size, dtype=bool)
        first[1:] = d[1:] != d[:-1]
        pred[d[first]] = s[first]
    return pred


def path_nodes(pred, target):
    out = []
    v = int(target)
    seen = set()
    while v >= 0 and v not in seen:
        out.append(v)
        seen.add(v)
        v = int(pred[v])
    return out[::-1]


def node_of_hex(topo: Topology, h: int) -> int:
    """A representative land node of a hex (or its water node)."""
    if topo.base_node[h] >= 0:
        return int(topo.base_node[h])
    for arr in (topo.river_node, topo.lake_node, topo.sea_node):
        if arr[h] >= 0:
            return int(arr[h])
    return -1


def hex_nodes(topo: Topology) -> np.ndarray:
    """Representative node of every hex (land sector 0, else its water node, else -1)."""
    got = getattr(topo, "_hex_node", None)
    if got is not None:
        return got
    out = np.where(
        topo.base_node >= 0,
        topo.base_node,
        np.where(
            topo.river_node >= 0,
            topo.river_node,
            np.where(topo.lake_node >= 0, topo.lake_node, topo.sea_node),
        ),
    )
    topo._hex_node = out
    return out
