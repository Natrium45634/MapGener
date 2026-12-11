"""Toponymic provinces (TZ §6): where a naming profile is used more often.

A province is a style area of names, not a people, a state or a settlement area. Built on a
coarse grid (about 1600 cells at any map size, each linked to its source hexes), with a
multi-source Dijkstra from deterministic centres: land steps cost more across high relief,
coastal-sea steps cost more than land, the open ocean is not crossed. Each coarse cell keeps
its best and second-best profile (two labels only, never a field per profile)."""

from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np

from .rng import Rand

TARGET_CELLS = 1600
SEA_COST = 3.0
COAST_REACH = 2  # coarse steps of sea a province may cross between coasts
TRANSITION = 0.8  # cost ratio best/second above which a cell is a transition zone


@dataclass
class Provinces:
    block: int
    cw: int
    ch: int
    width: int
    height: int
    primary: np.ndarray  # coarse cell -> centre index (-1 none)
    secondary: np.ndarray
    ratio: np.ndarray  # best/second cost in [0, 1]; 0 when no second label
    centre_profile: list  # centre index -> profile id
    centre_cell: list
    land: np.ndarray  # coarse land flag
    simplified: bool = False
    unreached: int = 0

    def coarse_of(self, col: int, row: int) -> int:
        return (min(row // self.block, self.ch - 1)) * self.cw + min(col // self.block, self.cw - 1)

    def coarse_index(self) -> np.ndarray:
        """Coarse cell of every hex (row-major), built on request."""
        cols = np.minimum(np.arange(self.width) // self.block, self.cw - 1)
        rows = np.minimum(np.arange(self.height) // self.block, self.ch - 1)
        return (rows[:, None] * self.cw + cols[None, :]).ravel()

    def nearest_labelled(self, c: int) -> int:
        """Nearest coarse cell with a province (ring search; for objects in the open sea)."""
        if self.primary[c] >= 0:
            return c
        cy, cx = divmod(c, self.cw)
        for r in range(1, max(self.cw, self.ch)):
            best, bd = -1, 1e18
            for y in range(max(0, cy - r), min(self.ch, cy + r + 1)):
                for x in (cx - r, cx + r) if abs(y - cy) != r else range(cx - r, cx + r + 1):
                    if 0 <= x < self.cw:
                        k = y * self.cw + x
                        if self.primary[k] >= 0:
                            d = (x - cx) ** 2 + (y - cy) ** 2
                            if d < bd or (d == bd and k < best):
                                best, bd = k, d
            if best >= 0:
                return best
        return -1


def _coarse(land: np.ndarray, elev: np.ndarray | None, width: int, height: int):
    block = max(1, round(math.sqrt(width * height / TARGET_CELLS)))
    cw, ch = math.ceil(width / block), math.ceil(height / block)
    L = land.reshape(height, width).astype(np.float64)
    pad = np.zeros((ch * block, cw * block))
    pad[:height, :width] = L
    share = pad.reshape(ch, block, cw, block).mean(axis=(1, 3)).ravel()
    relief = np.zeros(cw * ch)
    if elev is not None:
        E = np.where(land, elev, 0.0).reshape(height, width)
        pe = np.zeros((ch * block, cw * block))
        pe[:height, :width] = E
        relief = pe.reshape(ch, block, cw, block).max(axis=(1, 3)).ravel()
    return block, cw, ch, share, relief


def _neighbours(c, cw, ch, wrap):
    y, x = divmod(c, cw)
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx == 0 and dy == 0:
                continue
            yy, xx = y + dy, x + dx
            if wrap:
                xx %= cw
            if 0 <= yy < ch and 0 <= xx < cw:
                yield yy * cw + xx, (1.4142 if dx and dy else 1.0)


def build(land: np.ndarray, elev, width: int, height: int, profiles: list, name_seed: str,
          mode: str = "regional_hybrid", regionality: float = 0.65, wrap: bool = False,
          landmass: np.ndarray | None = None, terrain: np.ndarray | None = None,
          affinity: dict | None = None) -> Provinces:  # fmt: skip
    """Provinces for the given profiles (``profiles``: list of (profile_id, family_id)).

    ``terrain`` (class index per hex) with ``affinity`` ({profile_id: {class: weight}})
    makes the profile of a centre lean to its terrain (mixed styles, TZ 2.1 §8): a soft
    weight, never a rule; without them the result is that of Toponymy 2.0."""
    block, cw, ch, share, relief = _coarse(land, elev, width, height)
    tclass = None
    if terrain is not None and affinity:
        tclass = _coarse_terrain(terrain, land, width, height, block, cw, ch)
    n = cw * ch
    is_land = share >= 0.2
    # coastal sea within COAST_REACH steps of land (BFS on the coarse grid)
    dist = np.full(n, 10**9, np.int64)
    q = [int(c) for c in np.flatnonzero(is_land)]
    for c in q:
        dist[c] = 0
    head = 0
    while head < len(q):
        c = q[head]
        head += 1
        if dist[c] >= COAST_REACH:
            continue
        for k, _ in _neighbours(c, cw, ch, wrap):
            if dist[k] > dist[c] + 1:
                dist[k] = dist[c] + 1
                q.append(k)
    node = dist <= COAST_REACH
    land_cells = np.flatnonzero(is_land)
    P = len(profiles)
    prim = np.full(n, -1, np.int64)
    sec = np.full(n, -1, np.int64)
    ratio = np.zeros(n)
    if len(land_cells) == 0 or P == 0:
        return Provinces(block, cw, ch, width, height, prim, sec, ratio, [], [], is_land,
                         simplified=True)  # fmt: skip
    rnd = Rand(name_seed, "provinces", "centres")
    # weighted farthest-point sampling of centres on land (coarse Euclidean, wrap-aware)
    ys, xs = np.divmod(land_cells, cw)
    first = int(land_cells[rnd.below(len(land_cells))])
    centres = [first]
    dmin = np.full(len(land_cells), np.inf)
    n_centres = min(len(land_cells), max(P, 1))
    jitter = np.array(
        [Rand(name_seed, "provinces", "w", int(c)).uniform(0.7, 1.0) for c in land_cells]
    )
    while True:
        cy, cx = divmod(centres[-1], cw)
        dx = np.abs(xs - cx)
        if wrap:
            dx = np.minimum(dx, cw - dx)
        d = np.hypot(dx, ys - cy)
        dmin = np.minimum(dmin, d)
        if len(centres) >= n_centres:
            break
        score = dmin * jitter
        i = int(np.argmax(score))
        if score[i] <= 0:
            break
        centres.append(int(land_cells[i]))
    # profiles of centres: kinship with the nearest earlier centre (same family)
    prof_ids = [p for p, _ in profiles]
    fam_of = dict(profiles)
    unused = list(prof_ids)
    lm = None
    if mode == "continental" and landmass is not None:
        lm = _coarse_landmass(landmass, width, height, block, cw, ch)
    fam_of_lm: dict = {}
    fams = list(dict.fromkeys(fam_of.values()))
    order = list(range(len(centres)))
    strong: set = set()
    if tclass is not None:
        from .styles import TERRAIN_CLASSES

        # terrain make-up of every province (its nearest-centre area does not depend on
        # the profiles), and the affinity of each profile to it
        near = _nearest_centre(centres, node, is_land, relief, cw, ch, wrap)
        K = len(TERRAIN_CLASSES)
        comp = np.zeros((len(centres), K))
        okc = is_land & (near >= 0)
        np.add.at(comp, (near[okc], np.asarray(tclass)[okc]), 1.0)
        comp /= np.maximum(comp.sum(axis=1, keepdims=True), 1.0)
        aff_m = np.array([[float((affinity.get(p) or {}).get(t, 1.0)) for t in TERRAIN_CLASSES]
                          for p in prof_ids])  # fmt: skip
        fit = comp @ aff_m.T  # centre x profile, 1 = neutral
        fit_of = {(i, p): float(fit[i, j]) for i in order for j, p in enumerate(prof_ids)}
        pull = fit.max(axis=1)
        strong = {i for i in order if pull[i] > 1.05}
        # the most marked provinces choose first, while their profiles are still unused
        order.sort(key=lambda i: (-round(float(pull[i]), 6), i))
    done: dict = {}
    for i in order:
        c = centres[i]
        r = Rand(name_seed, "provinces", "assign", i)
        want = None
        if lm is not None:
            key = int(lm[c])
            if key not in fam_of_lm:
                used = list(fam_of_lm.values())
                fam_of_lm[key] = min(fams, key=lambda f: (used.count(f), fams.index(f)))
            want = fam_of_lm[key]
        elif done and r.chance(0.6 * regionality) and i not in strong:
            cy, cx = divmod(c, cw)
            j = min(
                done,
                key=lambda k: ((centres[k] % cw - cx) ** 2 + (centres[k] // cw - cy) ** 2, k),
            )
            want = fam_of[done[j]]
        pool = [p for p in unused if want is None or fam_of[p] == want] or unused
        if not pool:
            pool = [p for p in prof_ids if want is None or fam_of[p] == want] or prof_ids
        if tclass is None:
            pick = pool[r.below(len(pool))]
        else:  # soft: the weight is the squared fit, every profile stays possible
            wts = [fit_of[(i, p)] ** 2 for p in pool]
            tot = sum(wts)
            if tot <= 0:
                pick = pool[r.below(len(pool))]
            else:
                x, acc, pick = r.uniform(0.0, tot), 0.0, pool[-1]
                for p, wt in zip(pool, wts, strict=True):
                    acc += wt
                    if x < acc:
                        pick = p
                        break
        if pick in unused:
            unused.remove(pick)
        done[i] = pick
    cprof = [done[i] for i in range(len(centres))]
    # multi-source Dijkstra with the two best labels of different profiles per cell
    settled = np.zeros(n, np.int64)
    lab1 = np.full(n, -1, np.int64)
    lab2 = np.full(n, -1, np.int64)
    cost1 = np.full(n, np.inf)
    cost2 = np.full(n, np.inf)
    heap = [(0.0, c, i) for i, c in enumerate(centres)]
    heapq.heapify(heap)
    seen = set()
    while heap:
        cst, c, lab = heapq.heappop(heap)
        if (c, lab) in seen or settled[c] >= 2:
            continue
        if settled[c] == 1 and cprof[lab1[c]] == cprof[lab]:
            continue
        seen.add((c, lab))
        if settled[c] == 0:
            lab1[c], cost1[c] = lab, cst
        else:
            lab2[c], cost2[c] = lab, cst
        settled[c] += 1
        for k, dd in _neighbours(c, cw, ch, wrap):
            if not node[k]:
                continue
            if is_land[c] and is_land[k]:
                hi = max(relief[c], relief[k])
                step = dd * (1.0 + 1.5 * min(max((hi - 1000.0) / 2000.0, 0.0), 1.5))
            else:
                step = dd * SEA_COST
            if (k, lab) not in seen:
                heapq.heappush(heap, (cst + step, k, lab))
    unreached = 0
    for c in land_cells:
        if lab1[c] < 0:  # beyond the coastal sea: nearest centre in the plane (simplified)
            unreached += 1
            cy, cx = divmod(int(c), cw)
            lab1[c] = min(
                range(len(centres)),
                key=lambda k: ((centres[k] % cw - cx) ** 2 + (centres[k] // cw - cy) ** 2, k),
            )
            cost1[c] = 0.0
    prim = lab1
    sec = lab2
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = np.where((lab2 >= 0) & (cost2 > 0), cost1 / cost2, 0.0)
    return Provinces(block, cw, ch, width, height, prim, sec, np.nan_to_num(ratio), cprof,
                     centres, is_land, simplified=False, unreached=unreached)  # fmt: skip


def _nearest_centre(centres, node, is_land, relief, cw, ch, wrap) -> np.ndarray:
    """Index of the cheapest centre of every coarse cell, with the path cost of
    :func:`build` (land relief, sea crossings); -1 where no centre reaches."""
    n = cw * ch
    best = np.full(n, np.inf)
    lab = np.full(n, -1, np.int64)
    heap = [(0.0, c, i) for i, c in enumerate(centres)]
    heapq.heapify(heap)
    while heap:
        cst, c, i = heapq.heappop(heap)
        if lab[c] >= 0:
            continue
        lab[c], best[c] = i, cst
        for k, dd in _neighbours(c, cw, ch, wrap):
            if not node[k] or lab[k] >= 0:
                continue
            if is_land[c] and is_land[k]:
                hi = max(relief[c], relief[k])
                step = dd * (1.0 + 1.5 * min(max((hi - 1000.0) / 2000.0, 0.0), 1.5))
            else:
                step = dd * SEA_COST
            if cst + step < best[k]:
                best[k] = cst + step
                heapq.heappush(heap, (cst + step, k, i))
    return lab


def _coarse_terrain(terrain, land, width, height, block, cw, ch) -> np.ndarray:
    """Most common land terrain class of every coarse cell (0 where there is no land)."""
    T = np.asarray(terrain, np.int64).reshape(height, width)
    L = np.asarray(land, bool).reshape(height, width)
    k = int(T.max()) + 1 if T.size else 1
    counts = np.zeros((ch * cw, max(k, 1)), np.int64)
    ys, xs = np.nonzero(L)
    cell = (ys // block) * cw + xs // block
    np.add.at(counts, (cell, T[ys, xs]), 1)
    out = counts.argmax(axis=1)
    out[counts.sum(axis=1) == 0] = 0
    return out


def _coarse_landmass(landmass, width, height, block, cw, ch):
    lm = np.asarray(landmass).reshape(height, width)
    out = np.full(cw * ch, -1, np.int64)
    for cy in range(ch):
        for cx in range(cw):
            blk = lm[cy * block : (cy + 1) * block, cx * block : (cx + 1) * block].ravel()
            blk = blk[blk >= 0]
            if blk.size:
                out[cy * cw + cx] = int(np.bincount(blk).argmax())
    return out


def choose_profile(prov: Provinces | None, cell: int, rnd: Rand, regionality: float,
                   all_profiles: list, fam_of: dict):  # fmt: skip
    """Profile of an object whose majority coarse cell is ``cell``: the primary profile in a
    province core; in a transition zone the secondary one with 10-35 %; with probability
    ``(1 - regionality) * 0.6`` a profile drawn without geography. Returns
    ``(profile_id, province_index, zone)``."""
    if prov is None or not prov.centre_profile or cell < 0:
        return rnd.pick(all_profiles), -1, "global"
    c = prov.nearest_labelled(cell)
    if c < 0:
        return rnd.pick(all_profiles), -1, "global"
    p1 = int(prov.primary[c])
    pid = prov.centre_profile[p1]
    if rnd.chance((1.0 - regionality) * 0.6):
        same = [p for p in all_profiles if fam_of[p] == fam_of[pid]]
        pool = same if rnd.chance(0.5) else all_profiles
        return rnd.pick(pool), p1, "free"
    r = float(prov.ratio[c])
    p2 = int(prov.secondary[c])
    if p2 >= 0 and r >= TRANSITION:
        p_sec = 0.10 + 0.25 * min(1.0, (r - TRANSITION) / (1.0 - TRANSITION))
        if rnd.chance(p_sec):
            return prov.centre_profile[p2], p1, "transition"
        return pid, p1, "transition"
    return pid, p1, "core"
