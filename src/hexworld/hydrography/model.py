"""River graph, named rivers, systems and catchments (TZ 6.1.2 §§3-7, 10, 12).

Entities (semantic names of the TZ, §6):

* **cells** — every hex of the window with one receiver (the D6 single-flow graph of the
  hydrology owner, ``flow_receiver``). Water of a cell goes to exactly one neighbour;
  lakes are crossed along the routing path inside them.
* **channel cells** — the owner's ``river_mask`` (physical thresholds: mean discharge
  and upstream area in m³/s and km², not hexes) plus the *downstream closure*: below the
  threshold (losses in a dry climate) a channel continues to its mouth, flagged
  ``below_threshold`` (§5), so the network never breaks into isolated pieces.
* **nodes** — source, lake outlet, confluence, mouth (sea / lake / sink / window edge).
* **reaches** — maximal chains of channel cells between nodes (CSR ``reach_ptr`` /
  ``reach_cells``); each channel edge belongs to exactly one reach (T28).
* **named rivers** — the main stem from a mouth up the dominant inflow at every
  confluence (largest mean discharge; fallback upstream path length, then a stable key,
  §7) and, recursively, every other inflow as a tributary river with its own mouth at
  the confluence. Names come from the ``hydronym`` namespace of the seed, keyed by the
  river, not by a list position.
* **systems** — all rivers and land draining to one terminal (a sea outlet, a closed
  lake / endorheic basin, or the window edge): the owner's basin partition.
* **catchments** — every land cell is assigned to the first channel below it (its local
  catchment); a river's subbasin is the union over itself and its upstream rivers.

All arrays are numpy; loops run over channel cells / reaches only. Units: discharge m³/s,
area km² (m² in the export), length m, heights m.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np

HYDROGRAPHY_VERSION = "hydrography-6.1.2-1"

#: size classes by mean discharge (CONFIG/river_profiles.json, provisional)
Q_BOUNDS = (0.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
Q_LABELS = ("малый ручей", "ручей", "малая река", "средняя река", "крупная река",
            "великая река", "гигантская река")  # fmt: skip
#: a river is always named above any of these (Q m³/s, area km², trunk length km)
MANDATORY_NAME = (1000.0, 100000.0, 1500.0)
#: a tributary / smaller river is named above any of these
SIGNIFICANT_NAME = (250.0, 25000.0, 500.0)
TOP_K_WORLD = 30
TOP_K_LANDMASS = 10
#: stroke of the map symbol (logical px) from the mean discharge (§9)
STROKE_Q_MIN, STROKE_Q_CAP, STROKE_W_MIN, STROKE_W_MAX, STROKE_GAMMA = 0.1, 1e5, 0.65, 7.5, 1.0
DAYS = np.array([31, 28.25, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)

REGIMES = ("perennial", "seasonal", "ephemeral", "losing", "glacial", "lake_regulated",
           "unknown")  # fmt: skip
REGIME_RU = {"perennial": "постоянная", "seasonal": "сезонная (пересыхающая)",
             "ephemeral": "эпизодическая", "losing": "теряющая воду (сухой климат)",
             "glacial": "ледниковое питание", "lake_regulated": "вытекает из озера",
             "unknown": "нет данных"}  # fmt: skip
FORMS_RU = {"straight_confined": "прямое в ущелье", "step_pool_mountain": "горное порожистое",
            "sinuous": "извилистое", "meandering_alluvial": "меандрирующее",
            "braided": "разветвлённое (блуждающее)", "intermittent_wadi": "сухое русло (вади)",
            "glacial_outwash": "зандровое (ледниковое)", "delta_distributary": "рукав дельты",
            "unknown": "нет данных"}  # fmt: skip
MOUTH_RU = {"simple_mouth": "простое устье", "delta": "дельта",
            "delta_candidate": "возможная дельта (мало данных)", "estuary": "эстуарий",
            "lake_mouth": "впадает в озеро", "inland_sink": "бессточная котловина",
             "boundary_inlet": "втекает из-за края карты",
            "terminal_lake": "бессточное озеро", "boundary_exit": "уходит за край карты",
            "confluence": "впадает в реку", "unknown": "нет данных"}  # fmt: skip


def stroke_px(q):
    """Map symbol width in logical px from the mean discharge (monotone, fixed legend)."""
    q = np.maximum(np.asarray(q, dtype=np.float64), 0.0)
    t = np.log10(1.0 + q / STROKE_Q_MIN) / math.log10(1.0 + STROKE_Q_CAP / STROKE_Q_MIN)
    t = np.clip(t, 0.0, 1.0) ** STROKE_GAMMA
    return STROKE_W_MIN + (STROKE_W_MAX - STROKE_W_MIN) * t


def size_class(q: float) -> int:
    return int(np.searchsorted(np.asarray(Q_BOUNDS), q, side="right"))


class GraphError(ValueError):
    """The receiver graph is not a forest draining to terminals (cycle, bad index)."""


# -- topology -------------------------------------------------------------------------------
def donor_csr(receiver: np.ndarray):
    """Reverse graph: ``ptr`` / ``idx`` so that donors of c are ``idx[ptr[c]:ptr[c+1]]``."""
    n = receiver.size
    cells = np.arange(n)
    real = receiver != cells
    src = cells[real]
    dst = receiver[real]
    order = np.argsort(dst, kind="stable")
    idx = src[order]
    counts = np.bincount(dst, minlength=n)
    ptr = np.zeros(n + 1, dtype=np.int64)
    np.cumsum(counts, out=ptr[1:])
    return ptr, idx


def _gather(ptr, idx, nodes):
    if nodes.size == 0:
        return nodes
    starts = ptr[nodes]
    counts = ptr[nodes + 1] - starts
    total = int(counts.sum())
    if total == 0:
        return np.zeros(0, dtype=np.int64)
    offs = np.repeat(starts - np.concatenate(([0], np.cumsum(counts)[:-1])), counts)
    return idx[offs + np.arange(total)]


def levels(receiver: np.ndarray, ptr=None, idx=None) -> list[np.ndarray]:
    """Cells by distance from their terminal: ``[terminals, their donors, ...]``.

    Raises :class:`GraphError` when a cell never reaches a terminal (a cycle, T27)."""
    receiver = np.asarray(receiver, dtype=np.int64)
    n = receiver.size
    if n and (receiver.min() < 0 or receiver.max() >= n):
        raise GraphError("receiver index out of range")
    if ptr is None:
        ptr, idx = donor_csr(receiver)
    frontier = np.nonzero(receiver == np.arange(n))[0]
    out = []
    seen = 0
    while frontier.size:
        out.append(frontier)
        seen += frontier.size
        frontier = _gather(ptr, idx, frontier)
        if seen > n:
            raise GraphError("receiver graph is not a forest")
    if seen != n:
        raise GraphError(f"{n - seen} cells never reach a terminal (cycle in the receivers)")
    return out


def accumulate_levels(lv: list[np.ndarray], receiver, values) -> np.ndarray:
    """Sum ``values`` (n,) or (n, k) down the receivers, upstream first."""
    acc = np.array(values, dtype=np.float64, copy=True)
    for cells in reversed(lv[1:]):
        np.add.at(acc, receiver[cells], acc[cells])
    return acc


# -- result ----------------------------------------------------------------------------------
@dataclass
class Hydrography:
    shape: tuple
    spacing_km: float
    receiver: np.ndarray
    channel: np.ndarray  # bool, after downstream closure
    below_threshold: np.ndarray  # bool, channel added by the closure
    reach_of_cell: np.ndarray  # int32, -1 = not a channel
    reach_ptr: np.ndarray
    reach_cells: np.ndarray
    reaches: list  # dicts
    rivers: list  # dicts (named and unnamed river identities)
    systems: list  # dicts
    system_of_cell: np.ndarray  # int32 (index into systems), -1 sea / none
    catchment_river: np.ndarray  # int32 river index of the local catchment, -1 none
    lakes: list
    donor_ptr: np.ndarray
    donor_idx: np.ndarray
    monthly: bool
    ledger: dict
    quality: dict
    overrides: dict = field(default_factory=dict)
    z: np.ndarray | None = None
    sea: np.ndarray | None = None
    lake: np.ndarray | None = None
    index: object = None
    q: np.ndarray | None = None  # owner discharge per cell, m³/s (read-only copy)
    version: str = HYDROGRAPHY_VERSION

    # -- queries --------------------------------------------------------------------------
    def river_of_reach(self, r: int) -> int:
        return int(self.reaches[r]["river"])

    def upstream_rivers(self, river: int) -> list[int]:
        """The river and every river upstream of it (tributaries of all orders and rivers
        entering a lake it flows out of)."""
        out, stack, seen = [], [int(river)], set()
        while stack:
            k = stack.pop()
            if k in seen:
                continue
            seen.add(k)
            out.append(k)
            stack.extend(self.rivers[k]["children"])
        return sorted(out)

    def system_rivers(self, system: int) -> list[int]:
        return [i for i, r in enumerate(self.rivers) if r["system"] == system]

    def system_cells(self, system: int) -> np.ndarray:
        return self.system_of_cell == system

    def subbasin_cells(self, river: int) -> np.ndarray:
        ups = np.zeros(len(self.rivers) + 1, dtype=bool)
        ups[self.upstream_rivers(river)] = True
        lab = self.catchment_river
        return (lab >= 0) & ups[np.maximum(lab, 0)]

    def upstream_cells(self, cell: int) -> np.ndarray:
        """Every cell draining through ``cell`` (the catchment of a pour point)."""
        mask = np.zeros(self.receiver.size, dtype=bool)
        frontier = np.array([int(cell)], dtype=np.int64)
        own = int(self.system_of_cell[int(cell)])
        while frontier.size:
            mask[frontier] = True
            frontier = _gather(self.donor_ptr, self.donor_idx, frontier)
            # closed (endorheic) basins drain nowhere: their routing path through the spill
            # carries no water, so they are not part of the catchment (same basin only)
            frontier = frontier[~mask[frontier] & (self.system_of_cell[frontier] == own)]
        return mask

    def reach_cells_of(self, r: int) -> np.ndarray:
        return self.reach_cells[self.reach_ptr[r] : self.reach_ptr[r + 1]]

    def channel_edges(self) -> set:
        """Every (cell, receiver) edge of the channel graph (decompression check, T28)."""
        out = set()
        for r, rec in enumerate(self.reaches):
            cells = self.reach_cells_of(r).tolist()
            for a, b in zip(cells[:-1], cells[1:], strict=True):
                out.add((a, b))
            if rec["next_reach"] >= 0:
                out.add((cells[-1], int(self.reach_cells_of(rec["next_reach"])[0])))
        return out

    def display_name(self, river: int, legacy: bool = False) -> str | None:
        """Name of a river: a manual rename, else the Toponymy 2.0 name (when active and
        ``legacy`` is false), else the name of the 6.1.2 river identity."""
        r = self.rivers[river]
        if r["key"] in self.overrides:
            return self.overrides[r["key"]]
        if not legacy:
            v2 = getattr(self, "v2_names", None)
            if v2 and river in v2:
                return v2[river]
        return r["name"]


# -- builder ---------------------------------------------------------------------------------
def _key(*parts) -> str:
    return hashlib.sha256("|".join(str(p) for p in parts).encode("ascii")).hexdigest()[:16]


def build_hydrography(inp: dict) -> Hydrography:
    """Build from the owner fields (see :func:`inputs_from_project`)."""
    rc = np.asarray(inp["receiver"], dtype=np.int64).ravel()
    n = rc.size
    shape = tuple(inp["shape"])
    q = np.asarray(inp["discharge"], dtype=np.float64).ravel()
    area = np.asarray(inp["area_km2"], dtype=np.float64).ravel()
    land = np.asarray(inp["land"], dtype=bool).ravel()
    lake_id = np.asarray(inp["lake_id"], dtype=np.int64).ravel()
    lake = lake_id >= 0
    closed_lake = np.asarray(inp.get("closed_lake", np.zeros(n, bool)), dtype=bool).ravel()
    basin = np.asarray(inp["basin_id"], dtype=np.int64).ravel()
    basin_kind = dict(inp.get("basin_kind", {}))
    mask = np.asarray(inp["river_mask"], dtype=bool).ravel()
    x = np.asarray(inp["x_km"], dtype=np.float64).ravel()
    y = np.asarray(inp["y_km"], dtype=np.float64).ravel()
    z = np.asarray(inp.get("z", np.zeros(n)), dtype=np.float64).ravel()
    spacing = float(inp["spacing_km"])
    step_m = spacing * 1000.0
    seed = str(inp.get("seed", "HexWorld"))

    ptr, idx = donor_csr(rc)
    lv = levels(rc, ptr, idx)
    level = np.empty(n, dtype=np.int64)
    for k, cells in enumerate(lv):
        level[cells] = k

    # -- channels and downstream closure (§5) --------------------------------------------
    channel = mask & land & ~lake
    below = np.zeros(n, dtype=bool)
    for cells in reversed(lv[1:]):
        c = cells[channel[cells]]
        if c.size == 0:
            continue
        r = rc[c]
        # never past the basin divide of the hydrology owner: where its water balance
        # ends a basin (a losing river dying in a closed basin) the channel ends too
        ok = (r != c) & land[r] & ~lake[r] & ~channel[r] & (basin[r] == basin[c])
        channel[r[ok]] = True
        below[r[ok]] = True
    is_terminal = rc == np.arange(n)

    # channel donors and reach starts
    same_basin = basin[rc] == basin
    has_ch_rec = channel & ~is_terminal & channel[rc] & same_basin
    ch_donors = np.bincount(rc[has_ch_rec], minlength=n)
    lake_donors = np.bincount(rc[lake & ~is_terminal], minlength=n)
    starts = np.nonzero(channel & (ch_donors != 1))[0]

    # -- reaches (§6.2) ---------------------------------------------------------------------
    reach_of = np.full(n, -1, dtype=np.int32)
    ptr_r = [0]
    cells_r: list[int] = []
    rc_l = rc.tolist()
    ch_l = channel.tolist()
    nd_l = ch_donors.tolist()
    sb_l = same_basin.tolist()
    for s in starts.tolist():
        c = s
        chain = [c]
        while True:
            r = rc_l[c]
            if r == c or not ch_l[r] or nd_l[r] != 1 or not sb_l[c]:
                break
            chain.append(r)
            c = r
        reach_of[chain] = len(ptr_r) - 1
        cells_r.extend(chain)
        ptr_r.append(len(cells_r))
    reach_ptr = np.asarray(ptr_r, dtype=np.int64)
    reach_cells = np.asarray(cells_r, dtype=np.int64)
    m = len(ptr_r) - 1
    last = reach_cells[reach_ptr[1:] - 1] if m else np.zeros(0, np.int64)
    nxt_cell = rc[last]
    nxt = np.where(
        (nxt_cell != last) & channel[nxt_cell] & same_basin[last], reach_of[nxt_cell], -1
    )
    ncell = np.diff(reach_ptr)

    # terminal kind of every reach that ends the channel graph
    border_l = np.asarray(inp.get("border", np.zeros(n, bool)), dtype=bool).ravel()

    def mouth_kind(c, r):
        if r == c:
            if basin_kind.get(int(basin[c])) == "window_edge" or border_l[c]:
                return "boundary_exit"
            return "inland_sink"
        if not land[r]:
            return "sea"
        if lake[r]:
            return "terminal_lake" if closed_lake[r] else "lake_mouth"
        return "inland_sink"

    ups: list[list[int]] = [[] for _ in range(m)]
    for r_i in range(m):
        if nxt[r_i] >= 0:
            ups[int(nxt[r_i])].append(r_i)
    # reaches upstream first (by the level of their downstream cell, deepest first)
    order_up = np.argsort(-level[last], kind="stable") if m else np.zeros(0, np.int64)
    strahler = np.zeros(m, dtype=np.int64)
    shreve = np.zeros(m, dtype=np.int64)
    length_m = np.zeros(m)
    up_len = np.zeros(m)
    for r_i in order_up.tolist():
        u = ups[r_i]
        if not u:
            strahler[r_i], shreve[r_i] = 1, 1
        else:
            o = sorted((int(strahler[k]) for k in u), reverse=True)
            strahler[r_i] = o[0] + 1 if len(o) > 1 and o[1] == o[0] else o[0]
            shreve[r_i] = int(sum(int(shreve[k]) for k in u))
        c_last = int(last[r_i])
        steps = float(ncell[r_i] - 1)
        if nxt[r_i] >= 0:
            steps += 1.0  # to the junction at the centre of the next reach's first cell
        elif rc[c_last] != c_last:
            steps += 0.5  # to the shore / lake edge crossing
        length_m[r_i] = steps * step_m
        up_len[r_i] = length_m[r_i] + (max(up_len[k] for k in u) if u else 0.0)

    slope = np.asarray(inp.get("slope_m_per_km", np.zeros(n)), dtype=np.float64).ravel()
    loss = np.asarray(inp.get("channel_loss", np.zeros(n)), dtype=np.float64).ravel()
    reaches = []
    for r_i in range(m):
        cells = reach_cells[reach_ptr[r_i] : reach_ptr[r_i + 1]]
        c0, c1 = int(cells[0]), int(cells[-1])
        reaches.append(
            {
                "id": r_i,
                "first_cell": c0,
                "last_cell": c1,
                "cells": int(cells.size),
                "next_reach": int(nxt[r_i]),
                "upstream": ups[r_i],
                "mouth_kind": "confluence" if nxt[r_i] >= 0 else mouth_kind(c1, int(rc[c1])),
                "head_kind": (
                    "lake_outlet"
                    if lake_donors[c0] > 0 and not ups[r_i]
                    else "confluence"
                    if len(ups[r_i]) > 1
                    else "source"
                ),  # fmt: skip
                "length_m": float(length_m[r_i]),
                "upstream_path_m": float(up_len[r_i]),
                "q_m3s": float(q[c1]),
                "q_up_m3s": float(q[c0]),
                "area_km2": float(area[c1]),
                "strahler": int(strahler[r_i]),
                "shreve": int(shreve[r_i]),
                "slope_m_per_km": float(slope[cells].mean()),
                "z_top_m": float(z[c0]),
                "z_bottom_m": float(z[c1]),
                "below_threshold": bool(below[cells].any()),
                "loss_m3s": float(loss[cells].sum()),
                "river": -1,
            }
        )

    # -- water entering the window across its edge (T13, contract C07) -------------------
    # the owner already added it to its discharge exactly once; the network only marks the
    # inlet ports and how much of a reach's water comes from outside (never adds it again)
    inflow = np.asarray(inp.get("external_inflow", np.zeros(n)), dtype=np.float64).ravel()
    inflow = np.where(land & np.isfinite(inflow), np.maximum(inflow, 0.0), 0.0)
    imported = accumulate_levels(lv, rc, inflow) if inflow.any() else np.zeros(n)
    for rec in reaches:
        cells = reach_cells[reach_ptr[rec["id"]] : reach_ptr[rec["id"] + 1]]
        rec["inlet_m3s"] = float(inflow[cells].sum())
        rec["imported_upstream_m3s"] = float(imported[rec["last_cell"]])
        if not rec["upstream"] and inflow[rec["first_cell"]] > 0 and rec["head_kind"] == "source":
            rec["head_kind"] = "boundary_inlet"

    # -- systems = the owner's basin partition (terminal per basin) ------------------------
    sys_ids = np.unique(basin[land & (basin >= 0)])
    sys_index = {int(b): i for i, b in enumerate(sys_ids.tolist())}
    system_of_cell = np.full(n, -1, dtype=np.int32)
    okb = land & (basin >= 0)
    if sys_ids.size:
        system_of_cell[okb] = np.searchsorted(sys_ids, basin[okb]).astype(np.int32)

    # -- named rivers: main stem by dominant discharge (§7) -----------------------------
    rivers: list[dict] = []

    def reach_key(r_i):
        c = reaches[r_i]["first_cell"]
        return (round(float(x[c]), 3), round(float(y[c]), 3))

    def dominant(cands):
        return max(cands, key=lambda k: (round(reaches[k]["q_m3s"], 9),
                                         round(reaches[k]["upstream_path_m"], 3),
                                         reach_key(k)))  # fmt: skip

    terminal_reaches = [r_i for r_i in range(m) if nxt[r_i] < 0]
    terminal_reaches.sort(key=lambda k: (-reaches[k]["q_m3s"], reach_key(k)))
    stack = [(t, -1) for t in reversed(terminal_reaches)]
    while stack:
        start, parent = stack.pop()
        rid = len(rivers)
        trunk = []
        cur = start
        while True:
            trunk.append(cur)
            reaches[cur]["river"] = rid
            u = reaches[cur]["upstream"]
            if not u:
                break
            dom = dominant(u)
            for o in sorted(u, key=lambda k: (-reaches[k]["q_m3s"], reach_key(k)), reverse=True):
                if o != dom:
                    stack.append((o, rid))
            cur = dom
        trunk.reverse()  # head -> mouth
        head = reaches[trunk[0]]["first_cell"]
        mouth_r = reaches[trunk[-1]]
        mouth_cell = mouth_r["last_cell"]
        mk = mouth_r["mouth_kind"]
        key = _key("river", HYDROGRAPHY_VERSION, round(float(x[mouth_cell]), 3),
                   round(float(y[mouth_cell]), 3), round(float(x[head]), 3),
                   round(float(y[head]), 3))  # fmt: skip
        rivers.append(
            {
                "id": rid,
                "key": key,
                "parent": parent,
                "children": [],
                "trunk": trunk,
                "head_cell": int(head),
                "mouth_cell": int(mouth_cell),
                "mouth_target_cell": int(rc[mouth_cell]),
                "mouth_kind": mk,
                "head_kind": reaches[trunk[0]]["head_kind"],
                "length_m": float(sum(reaches[k]["length_m"] for k in trunk)),
                "q_m3s": float(mouth_r["q_m3s"]),
                "area_km2": float(mouth_r["area_km2"]),
                "strahler": int(mouth_r["strahler"]),
                "system": int(system_of_cell[mouth_cell]),
                "z_head_m": float(z[head]),
                "z_mouth_m": float(z[mouth_cell]),
                "imported_m3s": float(mouth_r["imported_upstream_m3s"]),
            }
        )
    for r in rivers:
        if r["parent"] >= 0:
            rivers[r["parent"]]["children"].append(r["id"])

    # rivers entering an open lake belong upstream of the river below the lake: follow the
    # water from the mouth along the receivers (through chains of lakes) to the first channel
    for r in rivers:
        r["through_lake"] = None
        r["lake_id"] = None
        if r["mouth_kind"] != "lake_mouth":
            continue
        c = r["mouth_target_cell"]
        r["lake_id"] = int(lake_id[c])
        for _ in range(n):
            if channel[c] or closed_lake[c] or rc[c] == c:
                break
            c = int(rc[c])
        same = basin[c] == basin[r["mouth_cell"]]  # the lake's water reaches it (owner)
        if channel[c] and reach_of[c] >= 0 and same:
            o = int(reaches[int(reach_of[c])]["river"])
            if o != r["id"]:
                r["through_lake"] = o
                rivers[o]["children"].append(r["id"])
    for r in rivers:
        r["children"] = sorted(set(r["children"]))
        r["n_tributaries_direct"] = sum(1 for c in r["children"] if rivers[c]["parent"] == r["id"])
    # one system per drainage tree: a river takes the system of the river its water reaches
    # (its parent, or the river below its lake), even where the hydrology's basin label of
    # the lake differs (a lake that spills on is not a terminal)
    basin_system = [r["system"] for r in rivers]
    for r in rivers:
        k, steps = r["id"], 0
        while steps <= len(rivers):
            nxt = rivers[k]["parent"] if rivers[k]["parent"] >= 0 else rivers[k]["through_lake"]
            if nxt is None or nxt < 0:
                break
            k, steps = nxt, steps + 1
        r["system"] = rivers[k]["system"]

    # -- local catchments (§12): first channel cell below every cell ----------------------
    fc = np.full(n, -1, dtype=np.int64)
    for k, cells in enumerate(lv):
        if k == 0:
            fc[cells] = np.where(channel[cells], cells, -1)
            continue
        rr = rc[cells]
        inherit = fc[rr]
        cut = (basin[rr] != basin[cells]) | closed_lake[rr]  # never across a basin divide
        fc[cells] = np.where(channel[cells], cells, np.where(cut, -1, inherit))
    reach_river = np.array([rec["river"] for rec in reaches] + [-1], dtype=np.int64)
    catchment_river = np.where(fc >= 0, reach_river[reach_of[np.maximum(fc, 0)]], -1)
    catchment_river = np.where(land, catchment_river, -1).astype(np.int32)
    # a cell belongs to the system of the river it actually drains into: a closed basin of
    # the hydrology whose spill feeds a channel is part of that river's basin, so a
    # tributary's subbasin is always inside its system (never larger)
    river_system = np.array([r["system"] for r in rivers] + [-1], dtype=np.int32)
    drains = catchment_river >= 0
    # the rest of a hydrology basin whose rivers all drain on (its lake spills into another
    # system): lake surface and channel-less cells follow them
    moved: dict[int, set] = {}
    for r, old in zip(rivers, basin_system, strict=True):
        if old >= 0:
            moved.setdefault(old, set()).add(r["system"])
    remap = np.arange(max(len(sys_index), 1), dtype=np.int32)
    for old, new in moved.items():
        if len(new) == 1 and old not in new:
            remap[old] = next(iter(new))
    keep = np.where(system_of_cell >= 0, remap[np.maximum(system_of_cell, 0)], -1)
    system_of_cell = np.where(drains, river_system[catchment_river], keep).astype(np.int32)

    # totals of every river: total tributaries (unique identities upstream)
    for r in rivers:
        stack2, seen = list(r["children"]), set()
        while stack2:
            k = stack2.pop()
            if k in seen:
                continue
            seen.add(k)
            stack2.extend(rivers[k]["children"])
        r["n_tributaries_total"] = len(seen)

    # -- monthly discharge from the 4.5 seasonal runoff shape (§4) -----------------------
    monthly = inp.get("runoff_monthly_mm") is not None
    qm = None
    missing_cells = 0
    if monthly:
        rm = np.asarray(inp["runoff_monthly_mm"], dtype=np.float64).reshape(12, n).T  # (n, 12)
        # cells without a monthly balance (lakes, ice) come as NaN: they add no runoff
        # shape (one NaN upstream would otherwise flatten the whole river to the annual mean)
        missing_cells = int((land & ~np.isfinite(rm).all(axis=1)).sum())
        rm = np.where(land[:, None] & np.isfinite(rm), np.maximum(rm, 0.0), 0.0)
        rate = rm / DAYS[None, :]  # mm/day, a month-length-free rate
        acc = accumulate_levels(lv, rc, rate)
        mean = (acc * DAYS[None, :]).sum(axis=1) / DAYS.sum()
        ratio = np.where(mean[:, None] > 1e-12, acc / np.maximum(mean[:, None], 1e-12), 1.0)
        qm = q[:, None] * ratio  # duration-weighted mean of qm equals q exactly (T23)
    snow = np.asarray(inp.get("snowmelt_share", np.zeros(n)), dtype=np.float64).ravel()
    for rec in reaches:
        c1 = rec["last_cell"]
        if qm is not None:
            v = qm[c1]
            rec["q_monthly"] = [float(a) for a in v]
            qa = max(rec["q_m3s"], 1e-12)
            wet = int((v >= 0.1 * qa).sum())
            rec["wet_months"] = wet
            if rec["q_m3s"] < 1e-6:
                regime = "ephemeral"
            elif v.min() >= 0.1 * qa:
                regime = "perennial"
            elif wet >= 4:
                regime = "seasonal"
            else:
                regime = "ephemeral"
        else:
            rec["q_monthly"] = None
            rec["wet_months"] = None
            regime = "unknown"
        if regime in ("perennial", "seasonal") and rec["below_threshold"]:
            regime = "losing"
        if regime == "perennial" and snow[rec["first_cell"]] > 0.5:
            regime = "glacial"
        if rec["head_kind"] == "lake_outlet" and regime == "perennial":
            regime = "lake_regulated"
        rec["regime"] = regime
        rec["form"] = _channel_form(rec, inp, n)
        w, d = _hydraulic(rec["q_m3s"])
        rec["width_m"], rec["depth_m"] = w, d
        rec["stroke_px"] = float(stroke_px(rec["q_m3s"]))

    # -- systems table ------------------------------------------------------------------------
    systems = []
    for b, i in sys_index.items():
        systems.append({"id": i, "basin_id": b, "terminal": basin_kind.get(b, "unknown"),
                        "rivers": [], "area_km2": 0.0, "trunk_river": None,
                        "partial": basin_kind.get(b) == "window_edge"})  # fmt: skip
    cell_area = float(inp.get("cell_area_km2", 1.5 * math.sqrt(3) * (spacing / math.sqrt(3)) ** 2))
    if systems:
        counts = np.bincount(system_of_cell[system_of_cell >= 0], minlength=len(systems))
        for s in systems:
            s["area_km2"] = float(counts[s["id"]]) * cell_area
    border = np.asarray(inp.get("border", np.zeros(n, bool)), dtype=bool).ravel()
    touches = np.zeros(len(systems), dtype=bool)
    if systems:
        tb = np.unique(system_of_cell[border & (system_of_cell >= 0)])
        touches[tb] = True
    for r in rivers:
        if r["system"] >= 0:
            systems[r["system"]]["rivers"].append(r["id"])
    for s in systems:
        s["partial"] = bool(s["partial"] or touches[s["id"]])
        roots = [
            k for k in s["rivers"] if rivers[k]["parent"] < 0 and rivers[k]["through_lake"] is None
        ]
        if roots:
            s["trunk_river"] = max(roots, key=lambda k: (rivers[k]["q_m3s"], rivers[k]["length_m"]))
        outs = ("sea", "boundary_exit")
        s["outlet_q_m3s"] = float(
            sum(rivers[k]["q_m3s"] for k in roots if rivers[k]["mouth_kind"] in outs)
        )
        s["channel_length_m"] = float(sum(reaches[t]["length_m"] for k in s["rivers"]
                                          for t in rivers[k]["trunk"]))  # fmt: skip
    for r in rivers:
        r["partial"] = bool(systems[r["system"]]["partial"]) if r["system"] >= 0 else True
        # water from beyond the window: the basin continues outside, no world rank (T14)
        r["partial"] = r["partial"] or r["imported_m3s"] > 0.0
        r["size_class"] = size_class(r["q_m3s"])
        r["size_label"] = Q_LABELS[r["size_class"]]
        trunk_regimes = [reaches[k]["regime"] for k in r["trunk"]]
        r["regime"] = reaches[r["trunk"][-1]]["regime"] if trunk_regimes else "unknown"

    # -- mouths and deltas (§10) ---------------------------------------------------------------
    _classify_mouths(rivers, reaches, inp, n)

    # -- ranks and names (§7.1, §7.2) ------------------------------------------------------------
    _rank_and_name(rivers, inp, seed)

    # -- ledger and quality -----------------------------------------------------------------
    sea_q = sum(r["q_m3s"] for r in rivers if r["mouth_kind"] == "sea" and r["parent"] < 0)
    ledger = {
        "outlet_to_sea_m3s": float(sea_q),
        "discharge_source": "hydrology owner (v4 annual mean, lake balances, channel losses)",
        "monthly_source": "4.5 monthly runoff shape, annual mean from the owner"
        if monthly
        else "unknown (no 4.5 monthly water balance)",
        "monthly_missing_land_cells": missing_cells,
        # inflow across the window edge, counted once at its inlet cells (C07, T13)
        "imported_inflow_m3s": float(inflow.sum()),
        "inlet_cells": int((inflow > 0).sum()),
    }
    quality = {
        "channels": int(channel.sum()),
        "closure_cells": int(below.sum()),
        "reaches": m,
        "rivers": len(rivers),
        "named": sum(1 for r in rivers if r["name"]),
        "systems": len(systems),
        "geometry": "illustrative: crossings at shared hex edges, junctions at hex centres",
    }
    lakes = list(inp.get("lakes", []))
    return Hydrography(shape, spacing, rc, channel, below, reach_of, reach_ptr, reach_cells,
                       reaches, rivers, systems, system_of_cell, catchment_river, lakes, ptr,
                       idx, monthly, ledger, quality, dict(inp.get("overrides", {})),
                       z=z, sea=~land, lake=lake, q=q)  # fmt: skip


def _hydraulic(q):
    from ..stages.hydrology import hydraulic_geometry

    w, d, _v = hydraulic_geometry(q)
    return float(w), float(d)


def _channel_form(rec, inp, n) -> str:
    """Hydrographic channel type from slope, discharge, sediment and regime (§8.2); not
    from discharge alone, ``unknown`` without a slope."""
    s = rec["slope_m_per_km"]
    q = rec["q_m3s"]
    if not np.isfinite(s):
        return "unknown"
    if rec["regime"] == "ephemeral":
        return "intermittent_wadi"
    if rec["regime"] == "glacial" and s < 10.0:
        return "glacial_outwash"
    if s > 20.0 and q < 100.0:
        return "step_pool_mountain"
    if s > 5.0:
        return "straight_confined"
    sed = inp.get("sediment_flux")
    if sed is not None and 0.3 <= s <= 5.0:
        f = float(np.asarray(sed).ravel()[rec["last_cell"]])
        # high bedload relative to the water: a braided, shifting bed
        if q > 0 and f / (q * 3.15e7) > 2e-4 and rec["regime"] in ("seasonal", "glacial"):
            return "braided"
    if s < 0.5 and q >= 10.0:
        return "meandering_alluvial"
    return "sinuous"


def _classify_mouths(rivers, reaches, inp, n):
    """Mouth type from delivered sediment, receiving depth, waves and tides (§10); a delta
    is never drawn from discharge alone."""
    sed = inp.get("sediment_delivery")
    depth = inp.get("water_depth")
    wave = inp.get("wave_exposure")
    tide = inp.get("tidal_range")
    for r in rivers:
        mk = r["mouth_kind"]
        r["mouth_type"] = {"lake_mouth": "lake_mouth", "terminal_lake": "terminal_lake",
                           "inland_sink": "inland_sink", "boundary_exit": "boundary_exit",
                           "confluence": "confluence"}.get(mk, "unknown")  # fmt: skip
        r["mouth_inputs"] = {}
        if r["parent"] >= 0:
            r["mouth_type"] = "confluence"
            continue
        if mk != "sea":
            continue
        c, t = r["mouth_cell"], r["mouth_target_cell"]
        s = None if sed is None else float(np.asarray(sed).ravel()[c])
        dpt = None if depth is None else float(np.asarray(depth).ravel()[t])
        wv = None if wave is None else float(np.nan_to_num(np.asarray(wave).ravel()[c], nan=0.5))
        td = None if tide is None else float(np.nan_to_num(np.asarray(tide).ravel()[c], nan=1.0))
        r["mouth_inputs"] = {"sediment_m3_yr": s, "receiving_depth_m": dpt, "wave_exposure": wv,
                             "tidal_range_m": td}  # fmt: skip
        if s is None or dpt is None:
            r["mouth_type"] = "delta_candidate" if r["q_m3s"] >= 1000.0 else "simple_mouth"
            continue
        if td is not None and td >= 4.0 and r["q_m3s"] >= 50.0:
            r["mouth_type"] = "estuary"
        elif s >= 2.0e6 and dpt <= 250.0 and (wv is None or wv < 0.7) and r["q_m3s"] >= 100.0:
            r["mouth_type"] = "delta"
        elif dpt > 400.0 and s < 5.0e5 and r["q_m3s"] >= 100.0:
            r["mouth_type"] = "estuary"  # deep, starved receiving basin (fjord-like)
        else:
            r["mouth_type"] = "simple_mouth"


def _rank_and_name(rivers, inp, seed):
    from .names import hydronym

    complete = [r for r in rivers if not r["partial"]]
    for key, field_ in (
        ("q_m3s", "rank_q"),
        ("area_km2", "rank_area"),
        ("length_m", "rank_length"),
    ):
        for r in rivers:
            r[field_] = None
        for i, r in enumerate(sorted(complete, key=lambda a: (-a[key], a["key"]))):
            r[field_] = i + 1
    landmass = inp.get("landmass_id")
    named = set()
    for r in rivers:
        L = r["length_m"] / 1000.0
        if (r["q_m3s"] >= MANDATORY_NAME[0] or r["area_km2"] >= MANDATORY_NAME[1]
                or L >= MANDATORY_NAME[2]):  # fmt: skip
            r["mandatory_name"] = True
            named.add(r["id"])
        else:
            r["mandatory_name"] = False
            if (r["q_m3s"] >= SIGNIFICANT_NAME[0] or r["area_km2"] >= SIGNIFICANT_NAME[1]
                    or L >= SIGNIFICANT_NAME[2]):  # fmt: skip
                named.add(r["id"])
    by_q = sorted(rivers, key=lambda a: (-a["q_m3s"], a["key"]))
    for r in by_q[:TOP_K_WORLD]:
        if r["q_m3s"] >= 1.0:
            named.add(r["id"])
    if landmass is not None:
        lm = np.asarray(landmass).ravel()
        groups: dict[int, list] = {}
        for r in by_q:
            groups.setdefault(int(lm[r["mouth_cell"]]), []).append(r)
        for g in groups.values():
            for r in g[:TOP_K_LANDMASS]:
                if r["q_m3s"] >= 1.0:
                    named.add(r["id"])
    used: set = set()
    for r in by_q:  # larger rivers get the first choice of a name
        if r["id"] in named:
            r["name"] = hydronym(seed, r["key"], used)
            used.add(r["name"].lower())
        else:
            r["name"] = None


# -- project adapter ---------------------------------------------------------------------------
def inputs_from_project(project) -> dict:
    """Owner fields of the project (hydrology v4, coasts, 4.5 monthly runoff)."""
    h = project.hydro
    L = h.layers
    lay = project.layout
    hx, hy = lay.centers()
    n = lay.width * lay.height
    closed = np.zeros(n, dtype=bool)
    lake_id = np.asarray(L["lake_id"]).ravel()
    closed_ids = {int(lk["id"]) for lk in h.lakes if lk.get("closed")}
    if closed_ids:
        closed = np.isin(lake_id, sorted(closed_ids))
    border = np.zeros((lay.height, lay.width), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    inp = {
        "shape": (lay.height, lay.width),
        "spacing_km": lay.spacing_km,
        "cell_area_km2": lay.hex_area_km2,
        "receiver": L["flow_receiver"],
        "discharge": L["discharge_m3_s"],
        "area_km2": L["flow_accumulation_area_km2"],
        "land": L["land_mask"],
        "lake_id": lake_id,
        "closed_lake": closed,
        "basin_id": L["basin_id"],
        "basin_kind": {int(b["id"]): b["terminal"] for b in h.basins},
        "river_mask": L["river_mask"],
        "x_km": hx,
        "y_km": hy,
        "z": L["elevation_m"],
        "slope_m_per_km": L.get("slope_m_per_km"),
        "channel_loss": L.get("channel_loss_m3_s"),
        "border": border,
        "seed": project.config.seed,
        "sediment_delivery": L.get("sediment_delivery_m3_yr"),
        "sediment_flux": L.get("sediment_flux_m3_yr"),
        "water_depth": L.get("water_depth_m"),
        "wave_exposure": L.get("wave_exposure"),
        "tidal_range": L.get("tidal_range_m"),
        "snowmelt_share": L.get("snowmelt_share"),
        "external_inflow": L.get("external_inflow_m3_s"),
        "landmass_id": L.get("landmass_id"),
        "lakes": h.lakes,
        "overrides": dict(getattr(h, "river_name_overrides", {}) or {}),
    }
    env = getattr(project, "env", None)
    monthly = getattr(env, "monthly", None) or {}
    if "runoff_monthly_mm" in monthly:
        inp["runoff_monthly_mm"] = monthly["runoff_monthly_mm"]
    return {k: v for k, v in inp.items() if v is not None}


def get_hydrography(project) -> Hydrography | None:
    """The hydrography of a project, built once and cached on it (display state never
    changes it: zoom, tabs and selection only read it)."""
    if getattr(project, "hydro", None) is None:
        return None
    key = (id(project.hydro), id(getattr(project, "env", None)))
    cached = getattr(project, "_hydrography", None)
    if cached is not None and cached[0] == key:
        hg = cached[1]
        hg.overrides = dict(getattr(project.hydro, "river_name_overrides", {}) or {})
        hg.v2_names = _v2_river_names(project)
        return hg
    hg = build_hydrography(inputs_from_project(project))
    saved = getattr(project.hydro, "hydrography_saved_version", None)
    if saved is None:
        hg.quality["provenance"] = "built from the hydrology owner fields of this session"
    elif saved == "pre-6.1.2":
        hg.quality["provenance"] = (
            "legacy save (older than 6.1.2): network rebuilt from the saved receivers and "
            "discharge; saved data unchanged"
        )
    else:
        hg.quality["provenance"] = f"rebuilt from saved owner fields (saved with {saved})"
    from .geometry import build_geometry

    build_geometry(hg, project.layout)
    hg.v2_names = _v2_river_names(project)
    try:
        project._hydrography = (key, hg)
    except Exception:  # noqa: BLE001
        pass
    return hg


def _v2_river_names(project) -> dict:
    """``{river id: name}`` of the Toponymy 2.0 registry when it is active (else empty)."""
    try:
        from ..toponymy.v2.api import river_names
    except ImportError:  # pragma: no cover
        return {}
    return river_names(project)
