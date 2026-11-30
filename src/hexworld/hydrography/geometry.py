"""River geometry inside hexes, the hit-test index and delta branches (TZ 6.1.2 §§8, 10).

* **Crossings**: the water of a cell leaves through the side it shares with its receiver;
  the crossing point is the middle of that side, i.e. the midpoint of the two centres (a
  regular hex grid: the centre line meets the shared side in its middle). Both hexes use
  exactly the same coordinates, keyed by the pair of cell ids (T41).
* **Inside a hex** the line runs from its entry crossing to its exit crossing as a
  quadratic curve with the hex centre as control point: smooth, inside the hex (the
  convex hull of three points of the hex), anchors fixed (T45). A source starts at the
  hex centre, a confluence is one junction point at the centre of the confluence hex for
  every inflow and the outflow (T42); a mouth ends on the crossing with the sea / lake hex
  — the shore — never in the middle of the sea (T43). Lakes get no line (T44).
* All of this is **illustrative** geometry of the coarse graph (no sub-hex valley DEM
  exists); lengths of the model use the graph (``length_m``), the geometric length is
  reported separately.
"""

from __future__ import annotations

import heapq
import math

import numpy as np

from ..stages.raster import neighbor_index

_T = np.array([0.2, 0.4, 0.6, 0.8])


def _nbr_table(layout):
    cols = []
    for d in range(6):
        nb, ok = neighbor_index(layout, d)
        cols.append(np.where(ok.ravel(), nb.ravel(), -1))
    return np.stack(cols, axis=1).astype(np.int64)


def _bez(a, c, b):
    t = _T[:, None]
    return (1 - t) ** 2 * a + 2 * t * (1 - t) * c + t**2 * b


def _near(a, b) -> bool:
    return abs(a[0] - b[0]) <= 1e-8 + 1e-5 * abs(b[0]) and abs(a[1] - b[1]) <= 1e-8 + 1e-5 * abs(
        b[1]
    )


def reach_polyline(cells, start, end, cx, cy):
    """Points (x, y km) of a reach through ``cells`` from point ``start`` to ``end``."""
    pts = [np.asarray(start, dtype=np.float64)]
    k = len(cells)
    for i in range(k):
        c = cells[i]
        centre = np.array([cx[c], cy[c]])
        a = pts[-1]
        if i + 1 < k:
            n2 = cells[i + 1]
            b = 0.5 * (centre + np.array([cx[n2], cy[n2]]))
        else:
            b = np.asarray(end, dtype=np.float64)
            if _near(b, centre):
                pts.append(b)
                break
        if _near(a, centre):
            pts.append(b)  # from the centre (source / junction) straight to the side
        else:
            pts.extend(_bez(a, centre, b))
            pts.append(b)
    arr = np.asarray(pts)
    keep = np.r_[True, np.any(np.abs(np.diff(arr, axis=0)) > 1e-9, axis=1)]
    return arr[keep, 0], arr[keep, 1]


def build_geometry(hg, layout) -> None:
    """Fill ``xs`` / ``ys`` / ``length_geometry_m`` of every reach, delta branches of the
    delta mouths and the hit-test index of ``hg`` (in place)."""
    hx, hy = layout.centers()
    cx, cy = hx.ravel(), hy.ravel()
    rc = hg.receiver
    b = layout.bounds
    for r, rec in enumerate(hg.reaches):
        cells = hg.reach_cells_of(r).tolist()
        c0, c1 = cells[0], cells[-1]
        if rec["head_kind"] == "lake_outlet":
            don = hg.donor_idx[hg.donor_ptr[c0] : hg.donor_ptr[c0 + 1]]
            lk = [d for d in don.tolist() if not hg.channel[d]]
            d0 = lk[0] if lk else c0
            start = (0.5 * (cx[c0] + cx[d0]), 0.5 * (cy[c0] + cy[d0]))
        else:
            start = (cx[c0], cy[c0])
        t = int(rc[c1])
        if rec["next_reach"] >= 0:
            j = int(hg.reach_cells_of(rec["next_reach"])[0])
            mid = (0.5 * (cx[c1] + cx[j]), 0.5 * (cy[c1] + cy[j]))
            xs, ys = reach_polyline(cells, start, mid, cx, cy)
            xs, ys = np.append(xs, cx[j]), np.append(ys, cy[j])  # the junction
        elif t != c1:
            end = (0.5 * (cx[c1] + cx[t]), 0.5 * (cy[c1] + cy[t]))  # shore / lake edge
            xs, ys = reach_polyline(cells, start, end, cx, cy)
        else:  # leaves the window or ends in a sink: to the window edge or the centre
            x, y = cx[c1], cy[c1]
            if rec["mouth_kind"] == "boundary_exit":
                side = int(np.argmin((x - b.xmin, b.xmax - x, y - b.ymin, b.ymax - y)))
                end = (b.xmin if side == 0 else b.xmax if side == 1 else x,
                       b.ymin if side == 2 else b.ymax if side == 3 else y)  # fmt: skip
            else:
                end = (x, y)
            xs, ys = reach_polyline(cells, start, end, cx, cy)
            if rec["mouth_kind"] == "boundary_exit":
                xs, ys = np.append(xs, end[0]), np.append(ys, end[1])
        rec["xs"], rec["ys"] = xs.astype(np.float64), ys.astype(np.float64)
        rec["geometry_quality"] = "illustrative"
        _meanders(hg, layout, r, rec)
        rec["length_geometry_m"] = float(
            np.hypot(np.diff(rec["xs"]), np.diff(rec["ys"])).sum() * 1000.0
        )
    _deltas(hg, layout, cx, cy)
    from .lod import build_lod, validate_crossings

    validate_crossings(hg, layout)
    build_lod(hg, layout.spacing_km)
    hg.index = SegmentIndex(hg, layout.spacing_km)


# -- channel planform (T71, T72) ---------------------------------------------------------------
#: meander wavelength in channel widths (Leopold & Wolman: 10-14) and amplitude / wavelength [К]
MEANDER_WAVELENGTH_W = 11.0
MEANDER_AMPLITUDE = 0.3
#: meanders are drawn only when one wavelength spans at least this share of a hex [К]
MEANDER_MIN_WAVELENGTH_HEX = 0.6


def _meanders(hg, layout, r, rec):
    """Meanders of a low-gradient alluvial reach, only where they are resolvable.

    The wavelength is physical (``11 * width``, the owner's hydraulic width), never a free
    sine: on a coarse grid (wavelength below ~0.6 hex) the planform is not resolvable and
    the line stays the illustrative path, flagged ``planform: unresolved``. Confined
    canyons and mountain reaches always stay straight in their corridor (T72). The offset
    is zero at the anchors and never leaves the reach's own hexes (no divide crossing, T71).
    """
    form = rec.get("form")
    if form in ("straight_confined", "step_pool_mountain"):
        rec["planform"] = "confined"
        return
    if form != "meandering_alluvial":
        rec["planform"] = "not_meandering"
        return
    lam = MEANDER_WAVELENGTH_W * float(rec.get("width_m") or 0.0) / 1000.0  # km
    rec["meander_wavelength_km"] = lam
    if lam < MEANDER_MIN_WAVELENGTH_HEX * layout.spacing_km or len(rec["xs"]) < 2:
        rec["planform"] = "unresolved"
        return
    xs, ys = rec["xs"], rec["ys"]
    seg = np.hypot(np.diff(xs), np.diff(ys))
    s = np.r_[0.0, np.cumsum(seg)]
    total = float(s[-1])
    if total < lam:
        rec["planform"] = "unresolved"
        return
    step = lam / 10.0
    ss = np.linspace(0.0, total, max(int(total / step) + 1, 3))
    bx, by = np.interp(ss, s, xs), np.interp(ss, s, ys)
    tx, ty = np.gradient(bx), np.gradient(by)
    norm = np.maximum(np.hypot(tx, ty), 1e-12)
    nx, ny = -ty / norm, tx / norm
    phase = (int(rec["first_cell"]) % 997) / 997.0 * 2.0 * math.pi  # fixed per reach
    taper = np.clip(np.sin(np.pi * ss / total), 0.0, 1.0) ** 0.5  # anchors fixed
    amp = MEANDER_AMPLITUDE * lam * np.sin(2.0 * math.pi * ss / lam + phase) * taper
    allowed = set(hg.reach_cells_of(r).tolist())
    if rec["next_reach"] >= 0:
        allowed.add(int(hg.reach_cells_of(rec["next_reach"])[0]))
    t = int(hg.receiver[rec["last_cell"]])
    allowed.add(t)
    w = layout.width
    for _ in range(4):  # shrink the offset until every point stays in the reach's hexes
        px, py = bx + nx * amp, by + ny * amp
        col, row = layout.world_to_offset(px, py)
        col, row = np.asarray(col, dtype=np.int64), np.asarray(row, dtype=np.int64)
        okc = layout.inside(col, row)
        cell = np.where(okc, row * w + col, -1)
        bad = np.array([c not in allowed for c in cell.tolist()])
        if not bad.any():
            break
        amp = np.where(bad, amp * 0.5, amp)
    else:
        amp = np.where(bad, 0.0, amp)
        px, py = bx + nx * amp, by + ny * amp
    px[0], py[0], px[-1], py[-1] = xs[0], ys[0], xs[-1], ys[-1]
    rec["xs"], rec["ys"] = px, py
    rec["planform"] = "meandering"
    rec["geometry_quality"] = "illustrative_meanders"


# -- deltas ------------------------------------------------------------------------------------
DELTA_MAX_BRANCHES = 3
DELTA_TRAPPING = 0.5  # share of the delivered sediment stored in the delta [К]
SEDIMENT_DENSITY = 2650.0
POROSITY = 0.4


def _deltas(hg, layout, cx, cy):
    """Distributaries of the rivers whose mouth is a delta: an explicit split graph with
    discharge fractions summing to one (T66), built on the existing land (the shoreline is
    not changed, the branches are illustrative but carry water and sediment)."""
    nbr = None
    for r in hg.rivers:
        r["delta"] = None
        if r.get("mouth_type") != "delta":
            continue
        if nbr is None:
            nbr = _nbr_table(layout)
        last = r["trunk"][-1]
        cells = hg.reach_cells_of(last).tolist()
        k = int(np.clip(round(math.log10(max(r["q_m3s"], 10.0))), 2, 4))
        apex_i = max(0, len(cells) - 1 - k)
        apex = cells[apex_i]
        below = set(cells[apex_i:])
        mouth = cells[-1]
        sea_cell = int(hg.receiver[mouth])
        # coastal land cells near the apex (adjacent to the sea), not channels
        coast_targets = set()
        frontier, seen = {apex}, {apex}
        for _ in range(k + 2):
            nxt = set()
            for c in frontier:
                for m in nbr[c].tolist():
                    if m < 0 or m in seen:
                        continue
                    seen.add(m)
                    if hg.sea[m] or hg.lake[m]:
                        continue
                    nxt.add(m)
                    if not hg.channel[m] and any(q >= 0 and hg.sea[q] for q in nbr[m].tolist()):
                        coast_targets.add(m)
            frontier = nxt
        far = [c for c in coast_targets
               if _hexdist(layout, c, mouth) >= 2]  # fmt: skip
        far.sort(key=lambda c: (_hexdist(layout, c, apex), c))
        branches = []
        used_ends: list[int] = [mouth]
        for target in far:
            if len(branches) >= DELTA_MAX_BRANCHES:
                break
            if any(_hexdist(layout, target, e) < 2 for e in used_ends):
                continue
            path = _path(nbr, hg, apex, target, below, k + 3)
            if path is None:
                continue
            used_ends.append(target)
            # the sea cell the branch enters
            sea = next(q for q in nbr[target].tolist() if q >= 0 and hg.sea[q])
            branches.append({"cells": path, "sea_cell": int(sea)})
        q_apex = float(hg.reaches[last]["q_m3s"])
        if not branches:
            r["delta"] = {
                "apex_cell": int(apex),
                "branches": [],
                "main_fraction": 1.0,
                "q_apex_m3s": q_apex,
                "note": "single-channel delta: no free corridor",
            }
            continue

        # discharge fractions ~ conveyance proxy sqrt(S)/L of each path (main channel x2)
        def conv(cells_, sea_, z=hg.z):
            drop = max(float(z[cells_[0]] - z[cells_[-1]]), 0.1)
            length = len(cells_)
            return math.sqrt(drop / length) / math.sqrt(length)

        w_main = 2.0 * conv(cells[apex_i:], sea_cell)
        ws = [conv(br["cells"], br["sea_cell"]) for br in branches]
        total = w_main + sum(ws)
        main_f = w_main / total
        if main_f < 0.4:  # the main channel keeps at least 40 % of the water [К]
            scale = 0.6 / max(sum(ws) / total, 1e-12)
            ws = [w / total * scale for w in ws]
            main_f, total = 0.4, 1.0
        for br, w in zip(branches, ws, strict=True):
            br["fraction"] = w / total
            br["q_m3s"] = q_apex * br["fraction"]
            pts_cells = [apex] + br["cells"][1:] if br["cells"][0] == apex else [apex] + br["cells"]
            end = (0.5 * (cx[pts_cells[-1]] + cx[br["sea_cell"]]),
                   0.5 * (cy[pts_cells[-1]] + cy[br["sea_cell"]]))  # fmt: skip
            xs, ys = reach_polyline(pts_cells, (cx[apex], cy[apex]), end, cx, cy)
            br["xs"], br["ys"] = xs, ys
            br["form"] = "delta_distributary"
        sed = r.get("mouth_inputs", {}).get("sediment_m3_yr")
        budget = None
        if sed is not None:
            m_in = float(sed) * SEDIMENT_DENSITY * (1.0 - POROSITY)  # kg/yr (bulk -> solid)
            dep = DELTA_TRAPPING * m_in
            budget = {"incoming_kg_yr": m_in, "deposited_kg_yr": dep, "exported_kg_yr": m_in - dep,
                      "storage_change_kg_yr": 0.0,
                      "deposited_bulk_m3_yr": dep / (SEDIMENT_DENSITY * (1.0 - POROSITY)),
                      "trapping_fraction": DELTA_TRAPPING, "status": "proxy [К]"}  # fmt: skip
        # one shared catchment (T75): every branch carries a share of the apex basin, the
        # union is the apex basin itself, counted once (never the sum of the branches)
        a_apex = float(hg.reaches[last]["area_km2"])
        for br in branches:
            br["effective_area_km2"] = a_apex * br["fraction"]
        r["delta"] = {"apex_cell": int(apex), "branches": branches, "main_fraction": main_f,
                      "q_apex_m3s": q_apex, "sediment": budget,
                      "union_area_km2": a_apex,
                      "main_effective_area_km2": a_apex * main_f,
                      "geometry": "illustrative on existing land; shoreline unchanged"}  # fmt: skip


def _hexdist(layout, a, b):
    from .. import hexgrid

    w = layout.width
    return int(hexgrid.offset_distance(a % w, a // w, b % w, b // w))


def _path(nbr, hg, apex, target, forbid, max_len):
    """Cheapest land path apex -> target avoiding other channels, cost rises uphill."""
    z = hg.z
    dist = {apex: 0.0}
    prev = {}
    heap = [(0.0, apex, 0)]
    while heap:
        d, c, steps = heapq.heappop(heap)
        if c == target:
            out = [c]
            while c in prev:
                c = prev[c]
                out.append(c)
            return out[::-1]
        if d > dist.get(c, math.inf) or steps >= max_len:
            continue
        for m in nbr[c].tolist():
            if m < 0 or hg.sea[m] or hg.lake[m] or (m in forbid and m != apex):
                continue
            if hg.channel[m] and m != target:
                continue
            nd = d + 1.0 + max(0.0, float(z[m] - z[c])) / 5.0
            if nd < dist.get(m, math.inf):
                dist[m] = nd
                prev[m] = c
                heapq.heappush(heap, (nd, m, steps + 1))
    return None


# -- hit test ------------------------------------------------------------------------------------
class SegmentIndex:
    """Uniform spatial hash of every reach segment (and delta branch), world km."""

    def __init__(self, hg, spacing_km: float):
        self.cell = max(2.0 * spacing_km, 1e-6)
        segs = []
        for r, rec in enumerate(hg.reaches):
            xs, ys = rec.get("xs"), rec.get("ys")
            if xs is None or len(xs) < 2:
                continue
            for i in range(len(xs) - 1):
                segs.append((xs[i], ys[i], xs[i + 1], ys[i + 1], r))
        self.seg = np.asarray(segs, dtype=np.float64).reshape(-1, 5)
        self.grid: dict[tuple[int, int], list[int]] = {}
        for i, (x0, y0, x1, y1, _r) in enumerate(self.seg.tolist()):
            for gx in range(int(math.floor(min(x0, x1) / self.cell)),
                            int(math.floor(max(x0, x1) / self.cell)) + 1):  # fmt: skip
                for gy in range(int(math.floor(min(y0, y1) / self.cell)),
                                int(math.floor(max(y0, y1) / self.cell)) + 1):  # fmt: skip
                    self.grid.setdefault((gx, gy), []).append(i)

    def nearest(self, x: float, y: float, radius: float, stroke=None):
        """``(reach, distance)`` of the nearest reach within ``radius`` km (+ half its stroke
        when ``stroke(reach)`` in km is given; ``self.max_stroke`` bounds it for the grid
        query), ties by distance then reach id."""
        if self.seg.size == 0:
            return None
        reach_max = max_stroke if (max_stroke := getattr(self, "max_stroke", 0.0)) else 0.0
        radius_q = radius + reach_max
        gx0 = int(math.floor((x - radius_q) / self.cell))
        gx1 = int(math.floor((x + radius_q) / self.cell))
        gy0 = int(math.floor((y - radius_q) / self.cell))
        gy1 = int(math.floor((y + radius_q) / self.cell))
        cand = set()
        for gx in range(gx0, gx1 + 1):
            for gy in range(gy0, gy1 + 1):
                cand.update(self.grid.get((gx, gy), ()))
        if not cand:
            return None
        s = self.seg[sorted(cand)]
        ax, ay, bx, by = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        dx, dy = bx - ax, by - ay
        ll = np.maximum(dx * dx + dy * dy, 1e-18)
        t = np.clip(((x - ax) * dx + (y - ay) * dy) / ll, 0.0, 1.0)
        d = np.hypot(ax + t * dx - x, ay + t * dy - y)
        reach = s[:, 4].astype(int)
        limit = radius + (np.array([stroke(int(k)) for k in reach]) if stroke else 0.0)
        ok = d <= limit
        if not ok.any():
            return None
        i = np.lexsort((reach[ok], d[ok]))[0]
        return int(reach[ok][i]), float(d[ok][i])
