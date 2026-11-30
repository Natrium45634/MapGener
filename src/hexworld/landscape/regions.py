"""Natural regions L1-L5 by graph-constrained hierarchical agglomeration (TZ 6.1 §8).

* **Nodes** are (hex, realm) pairs: the land, inland-water and marine parts of a hex are
  separate nodes of separate graphs (no land link across water, T51). The hex parts are
  statistical (4.7 terrain units carry no position), so two parts of neighbouring hexes are
  linked through their shared hex edge: an explicitly *approximate* contact (``coarse``).
* **L1**: connected nodes of one realm with the same dominant class form a unit (a large
  uniform area is one unit, never cut for a target count).
* **L2..L5**: only *adjacent* regions merge, cheapest first (heap of pairs, stale entries
  discarded by version), under three gates of the level (profile): merge cost, dispersion
  of the merged region, and the pair's feature coverage. Each level starts from the level
  below, so every region has exactly one parent (T53) and areas are sums of children (T54).

Distances use fixed physical scales of the profile (never viewport min-max): numeric
features as normalized means from area-weighted sufficient statistics ``A, Σax, Σax²``,
categorical compositions by total variation. Ties break by quantized cost, then the lowest
member hex id of each side (stable under any traversal order, T55).
"""

from __future__ import annotations

import hashlib
import heapq
import math
import warnings

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import axes as ax

ALGORITHM = "regions-6.1-agglomerative-1"
#: neighbours of a merged region are re-pushed at once up to this degree; above it their
#: stale pairs are re-evaluated lazily when they surface (bounded heap growth, §16)
EAGER_DEGREE = 24
REALMS = ("land", "inland_water", "marine")
#: numeric features (name, group, lower, upper) on fixed physical scales of the profile
NUMERIC = {
    "land": (
        ("meso_relief_m", "morphology", 0.0, 1800.0),
        ("gentle", "morphology", 0.0, 1.0),
        ("t_mean_c", "bioclimate", -30.0, 35.0),
        ("p_mm", "bioclimate", 0.0, 3000.0),
        ("soil_depth_m", "water_soil_ice", 0.0, 2.0),
        ("wet_share", "water_soil_ice", 0.0, 1.0),
        ("ice_share", "water_soil_ice", 0.0, 1.0),
    ),
    "inland_water": (("t_mean_c", "bioclimate", -30.0, 35.0),),
    "marine": (("depth_m", "morphology", 0.0, 6000.0), ("sst_c", "bioclimate", -2.0, 32.0)),
}
#: categorical compositions per feature group: tokens of single axes, so two classes that
#: share terrain but differ in cover are closer than classes differing in everything (a
#: fixed distance hierarchy, §8.1). ``cls`` (the class label) is group "label" of weight 0:
#: it names regions and seeds L1, it is not a second count of the same axes.
CATEGORICAL = {
    "land": (
        ("cls", "label"),
        ("terrain", "morphology"),
        ("cover", "biotic_cover"),
        ("climate", "bioclimate"),
        ("bedrock", "geology_and_genesis"),
        ("hydro", "water_soil_ice"),
    ),
    "inland_water": (("cls", "label"), ("water_salt", "water_soil_ice")),
    "marine": (
        ("cls", "label"),
        ("bottom", "geology_and_genesis"),
        ("ocean_thermal", "bioclimate"),
        ("sea_ice", "water_soil_ice"),
    ),
}


def _node_features(project, atlas, realm):
    """Per-hex node area, numeric features (NaN = missing) and categorical histograms."""
    sup = atlas.supports
    n = sup["n_hex"]
    dom = sup["domain"]
    if realm == "land":
        sel = dom == ax.D["land"]
    elif realm == "inland_water":
        sel = dom == ax.D["inland_water"]
    else:
        sel = (dom == ax.D["marine_water"]) | (dom == ax.D["estuary_water"])
    h = sup["hex"][sel]
    a = sup["area_km2"][sel]
    area = np.bincount(h, weights=a, minlength=n)
    L, E = project.hydro.layers, project.env.layers
    num = {}
    if realm in ("land", "inland_water"):
        tm = np.asarray(project.env.monthly["temperature_monthly_c"]).reshape(12, n)
        num["t_mean_c"] = np.nanmean(tm, axis=0)
    if realm == "land":
        num["meso_relief_m"] = atlas.morph["meso_relief_m"].ravel().astype(np.float64)
        num["gentle"] = atlas.morph["gentle_fraction"].ravel().astype(np.float64)
        num["p_mm"] = np.asarray(L["precipitation_mm_yr"]).ravel().astype(np.float64)
        num["soil_depth_m"] = np.asarray(E["soil_depth_m"]).ravel().astype(np.float64)
        cat = atlas.catalog
        codes = sup["codes"]
        wet = np.isin(
            codes["hydro"],
            [
                cat.code("hydro", "saturated"),
                cat.code("hydro", "seasonal_flood"),
                cat.code("hydro", "tidal"),
            ],
        )
        ice = (codes["ice"] >= 2) & (codes["ice"] != cat.code("ice", "none"))
        with np.errstate(invalid="ignore", divide="ignore"):
            num["wet_share"] = np.bincount(h, weights=a * wet[sel], minlength=n) / area
            num["ice_share"] = np.bincount(h, weights=a * ice[sel], minlength=n) / area
    if realm == "marine":
        num["depth_m"] = np.maximum(-np.asarray(L["elevation_m"]).ravel().astype(np.float64), 0.0)
        Ea = getattr(project, "earth", None)
        if Ea is not None and "sst_monthly_c" in Ea.layers:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # land hexes have no SST
                num["sst_c"] = np.nanmean(
                    np.asarray(Ea.layers["sst_monthly_c"], np.float64).reshape(12, n), axis=0
                )
        else:
            num["sst_c"] = np.full(n, np.nan)
    cats = {}
    cls = sup["cls"][sel]
    cats["cls"] = (h, cls, a)
    for cname, _g in CATEGORICAL[realm]:
        if cname in ("cls", "bottom"):
            continue
        c = sup["codes"][cname][sel].astype(np.int64)
        known = c >= 2  # unknown / not applicable are no composition (coverage drops)
        cats[cname] = (h[known], c[known], a[known])
    if realm == "marine":
        sf = atlas.seafloor
        cats["bottom"] = (sf["hex"], sf["codes"]["bottom_form"].astype(np.int64), sf["area_km2"])
    return area, num, cats


class _Region:
    __slots__ = ("rid", "rep", "area", "s1", "s2", "ak", "hist", "members", "ver", "alive")

    def __init__(self, rid, rep, area, s1, s2, ak, hist, members):
        self.rid, self.rep, self.area = rid, rep, area
        self.s1, self.s2, self.ak, self.hist = s1, s2, ak, hist
        self.members = members
        self.ver = 0
        self.alive = True


def _tv(h1: dict, h2: dict) -> float | None:
    t1, t2 = sum(h1.values()), sum(h2.values())
    if t1 <= 0 or t2 <= 0:
        return None
    acc = 0.0
    for k, v in h1.items():
        acc += abs(v / t1 - h2.get(k, 0.0) / t2)
    for k, v in h2.items():
        if k not in h1:
            acc += v / t2
    return 0.5 * acc


def _distance(r1, r2, spec, weights):
    """Group-weighted feature distance, its coverage and the interval (T58). Groups of
    weight 0 (the class label) are not evaluated."""
    groups: dict[str, list] = {}
    for j, (_name, g, _lo, _hi) in enumerate(spec["numeric"]):
        if weights.get(g, 0.0) <= 0:
            continue
        lst = groups.setdefault(g, [])
        if r1.ak[j] > 0 and r2.ak[j] > 0:
            lst.append(abs(r1.s1[j] / r1.ak[j] - r2.s1[j] / r2.ak[j]))
    for j, (_name, g) in enumerate(spec["categorical"]):
        if weights.get(g, 0.0) <= 0:
            continue
        lst = groups.setdefault(g, [])
        d = _tv(r1.hist[j], r2.hist[j])
        if d is not None:
            lst.append(d)
    tot_w = sum(weights[g] for g in groups)
    known_w = sum(weights[g] for g, v in groups.items() if v)
    if tot_w <= 0 or known_w <= 0:
        return None, 0.0, (0.0, 1.0)
    num = sum(weights[g] * (sum(v) / len(v)) for g, v in groups.items() if v)
    lo = num / tot_w
    return num / known_w, known_w / tot_w, (lo, lo + (tot_w - known_w) / tot_w)


def _dispersion(r, spec, weights, other=None):
    """Area-weighted heterogeneity in [0, 1] of a region (or of its union with ``other``,
    computed from the summed statistics without building the union): scaled variance of
    the numeric features and the Gini impurity of the compositions, group-weighted."""
    vals: dict[str, list] = {}
    for j, (_n, g, _lo, _hi) in enumerate(spec["numeric"]):
        if weights.get(g, 0.0) <= 0:
            continue
        ak = r.ak[j] + (other.ak[j] if other is not None else 0.0)
        if ak > 0:
            s1 = r.s1[j] + (other.s1[j] if other is not None else 0.0)
            s2 = r.s2[j] + (other.s2[j] if other is not None else 0.0)
            m = s1 / ak
            vals.setdefault(g, []).append(min(4.0 * max(s2 / ak - m * m, 0.0), 1.0))
    for j, (_n, g) in enumerate(spec["categorical"]):
        if weights.get(g, 0.0) <= 0:
            continue
        h1 = r.hist[j]
        h2 = other.hist[j] if other is not None else {}
        t = sum(h1.values()) + sum(h2.values())
        if t > 0:
            sq = 0.0
            for k, v in h1.items():
                sq += ((v + h2.get(k, 0.0)) / t) ** 2
            for k, v in h2.items():
                if k not in h1:
                    sq += (v / t) ** 2
            vals.setdefault(g, []).append(1.0 - sq)
    tw = sum(weights[g] for g in vals)
    if tw <= 0:
        return 0.0
    return sum(weights[g] * (sum(v) / len(v)) for g, v in vals.items()) / tw


def _merge(r1, r2, new_id):
    hist = []
    for h1, h2 in zip(r1.hist, r2.hist, strict=True):
        h = dict(h1)
        for k, v in h2.items():
            h[k] = h.get(k, 0.0) + v
        hist.append(h)
    return _Region(
        new_id,
        min(r1.rep, r2.rep),
        r1.area + r2.area,
        r1.s1 + r2.s1,
        r1.s2 + r2.s2,
        r1.ak + r2.ak,
        hist,
        r1.members + r2.members,
    )


def _region_id(realm, level, members) -> str:
    h = hashlib.sha256(f"{ALGORITHM}|{realm}|L{level}|".encode())
    h.update(np.asarray(sorted(members), dtype=np.int64).tobytes())
    return h.hexdigest()[:16]


def _regionalize_realm(project, atlas, realm, out, prof, weights, mw, q, n, nbr, side_km):
    area, num, cats = _node_features(project, atlas, realm)
    node = area > 1e-9
    spec = {"numeric": NUMERIC[realm], "categorical": CATEGORICAL[realm]}
    nn = len(spec["numeric"])
    # normalized numeric features
    X = np.full((n, nn), np.nan)
    for j, (name, _g, lo, hi) in enumerate(spec["numeric"]):
        v = num.get(name)
        if v is not None:
            X[:, j] = np.clip((v - lo) / (hi - lo), 0.0, 1.0)
    okX = np.isfinite(X) & node[:, None]
    Xz = np.where(okX, X, 0.0)
    # per-hex categorical histograms
    hist_hex = []
    for cname, _g in spec["categorical"]:
        hh, cc, aa = cats[cname]
        d: dict[int, dict] = {}
        for hx_, c_, a_ in zip(hh.tolist(), cc.tolist(), aa.tolist(), strict=True):
            if a_ > 0:
                e = d.setdefault(hx_, {})
                e[c_] = e.get(c_, 0.0) + a_
        hist_hex.append(d)
    # dominant token of every categorical feature per hex (index 0: the class, for L1)
    dom_tok = []
    for d in hist_hex:
        arr = np.full(n, -(10**9), dtype=np.int64)
        for hx_, e in d.items():
            arr[hx_] = max(sorted(e), key=lambda c: (e[c], -c))
        dom_tok.append(arr)
    dom_cls = dom_tok[0]
    # hex edges of this realm (i < j)
    src, dst = [], []
    for dd in range(6):
        j = nbr[:, dd]
        okk = (j >= 0) & node
        okk[okk] &= node[j[okk]]
        i = np.nonzero(okk)[0]
        keep = i < j[i]
        src.append(i[keep])
        dst.append(j[i][keep])
    src = np.concatenate(src) if src else np.zeros(0, int)
    dst = np.concatenate(dst) if dst else np.zeros(0, int)
    out["contacts"][realm] = int(src.size)
    # edge contrast c_e = D_e of the two hex parts, the same group-weighted distance as
    # between regions (numeric mean differences, dominant-token mismatch per group)
    gsum: dict[str, list] = {}
    for j, (_nm, g_, _lo, _hi) in enumerate(spec["numeric"]):
        ok2 = okX[src, j] & okX[dst, j]
        gsum.setdefault(g_, []).append((np.where(ok2, np.abs(Xz[src, j] - Xz[dst, j]), 0.0), ok2))
    for j, (_nm, g_) in enumerate(spec["categorical"]):
        a_t, b_t = dom_tok[j][src], dom_tok[j][dst]
        ok2 = (a_t > -(10**9)) & (b_t > -(10**9))
        gsum.setdefault(g_, []).append(((a_t != b_t).astype(np.float64), ok2))
    num_e = np.zeros(src.size)
    known_e = np.zeros(src.size)
    for g_, items in gsum.items():
        wg = weights.get(g_, 0.0)
        if wg <= 0:
            continue
        s_ = sum(v * o for v, o in items)
        c_ = sum(o.astype(np.float64) for _v, o in items)
        has = c_ > 0
        num_e += np.where(has, wg * s_ / np.maximum(c_, 1), 0.0)
        known_e += np.where(has, wg, 0.0)
    ce = np.where(known_e > 0, num_e / np.maximum(known_e, 1e-12), 0.5)
    ce = np.minimum(1.0, ce)
    # L1: components of equal dominant class
    same = dom_cls[src] == dom_cls[dst]
    g = coo_matrix((np.ones(int(same.sum())), (src[same], dst[same])), shape=(n, n))
    _k, lab = connected_components(g, directed=False)
    lab = np.where(node, lab, -1)
    regions: dict[int, _Region] = {}
    uniq, inv = np.unique(lab[node], return_inverse=True)
    node_ids = np.nonzero(node)[0]
    members_of = [[] for _ in range(uniq.size)]
    for hidx, k in zip(node_ids.tolist(), inv.tolist(), strict=True):
        members_of[k].append(hidx)
    for k, mem in enumerate(members_of):
        m = np.asarray(mem, dtype=np.int64)
        a = area[m]
        s1 = (a[:, None] * Xz[m] * okX[m]).sum(axis=0)
        s2 = (a[:, None] * Xz[m] ** 2 * okX[m]).sum(axis=0)
        ak = (a[:, None] * okX[m]).sum(axis=0)
        hist = []
        for d in hist_hex:
            h = {}
            for hx_ in mem:
                for c_, v in d.get(hx_, {}).items():
                    h[c_] = h.get(c_, 0.0) + v
            hist.append(h)
        regions[k] = _Region(k, int(m.min()), float(a.sum()), s1, s2, ak, hist, mem)
    rlab = np.full(n, -1, dtype=np.int64)
    rlab[node_ids] = inv
    # region adjacency with shared boundary length and contrast sums
    adj: dict[int, dict[int, list]] = {k: {} for k in regions}
    ra, rb = rlab[src], rlab[dst]
    diff = ra != rb
    for x, y, c in zip(ra[diff].tolist(), rb[diff].tolist(), ce[diff].tolist(), strict=True):
        e = adj[x].setdefault(y, [0.0, 0.0])
        e[0] += side_km
        e[1] += side_km * c
        e2 = adj[y].setdefault(x, [0.0, 0.0])
        e2[0] += side_km
        e2[1] += side_km * c
    next_id = len(regions)
    hex_labels = {}
    rejected: dict[str, int] = {"cost": 0, "dispersion": 0, "coverage": 0}

    def emit(level):
        # labels index the level's record list, shared by all realms
        base = len(out["levels"][level]["records"])
        lab_h = np.full(n, -1, dtype=np.int64)
        recs = []
        for r in sorted((r for r in regions.values() if r.alive), key=lambda r: r.rep):
            rid = _region_id(realm, level, r.members)
            lab_h[np.asarray(r.members, dtype=np.int64)] = base + len(recs)
            top = sorted(r.hist[0].items(), key=lambda kv: (-kv[1], kv[0]))
            recs.append(
                {
                    "id": rid,
                    "realm": realm,
                    "level": level,
                    "area_km2": r.area,
                    "n_hex": len(r.members),
                    "rep_hex": r.rep,
                    "dominant_class": int(top[0][0]) if top else None,
                    "dominant_share": (top[0][1] / max(r.area, 1e-9)) if top else 0.0,
                    "dispersion": _dispersion(r, spec, weights),
                    "_key": r.rid,
                }
            )
        return lab_h, recs

    prev_lab = None
    prev_recs = None
    # pair terms depend only on the two regions (a merged region gets a new id), so they
    # are computed once and reused by every level; only the level's gates differ
    pair_cache: dict[tuple, tuple] = {}
    for lvdef in prof["levels"]:
        level = lvdef["level"]
        max_cost = float(lvdef["max_merge_cost"])
        max_disp = float(lvdef["max_group_dispersion"])
        heap = []

        def push(x, y, heap=heap, max_disp=max_disp):
            rx, ry = regions[x], regions[y]
            key = (x, y) if x < y else (y, x)
            got = pair_cache.get(key)
            if got is None:
                d, cov, _iv = _distance(rx, ry, spec, weights)
                if d is None or cov < prof["min_pair_coverage"]:
                    pair_cache[key] = got = (None, cov, 0.0, 0.0)
                else:
                    e = adj[x][y]
                    got = (
                        d,
                        cov,
                        e[1] / max(e[0], 1e-12),
                        _dispersion(rx, spec, weights, other=ry),
                    )
                    pair_cache[key] = got
            d, cov, bmean, cand_disp = got
            if d is None:
                return
            cost = (
                mw["centroid"] * d
                + mw["boundary"] * bmean
                + mw["dispersion"] * min(cand_disp / max(max_disp, 1e-12), 1.0)
            )
            cq = round(cost / q) * q
            lo, hi = sorted((rx.rep, ry.rep))
            heapq.heappush(heap, (cq, lo, hi, x, y, rx.ver, ry.ver, cand_disp))

        for x in sorted(adj):
            for y in sorted(adj[x]):
                if x < y:
                    push(x, y)
        alias: dict[int, int] = {}

        def find(r, alias=alias):
            root = r
            while root in alias:
                root = alias[root]
            while r in alias and alias[r] != root:  # path compression
                alias[r], r = root, alias[r]
            return root

        done: set = set()
        while heap:
            cq, _lo, _hi, x, y, vx, vy, cand_disp = heapq.heappop(heap)
            rx, ry = regions.get(x), regions.get(y)
            if rx is None or ry is None or not rx.alive or not ry.alive:
                # a stale pair of a region merged without re-pushing all its neighbours
                # (high degree, §16): re-evaluate the successors once, when it surfaces
                a2, b2 = find(x), find(y)
                key2 = (min(a2, b2), max(a2, b2))
                if a2 != b2 and key2 not in done and b2 in adj.get(a2, {}):
                    done.add(key2)
                    push(a2, b2)
                continue
            if rx.ver != vx or ry.ver != vy:
                continue
            if cq > max_cost:
                rejected["cost"] += 1
                continue
            if cand_disp > max_disp:
                rejected["dispersion"] += 1
                continue
            new = _merge(rx, ry, next_id)
            next_id += 1
            rx.alive = ry.alive = False
            regions[new.rid] = new
            nb = {}
            for src_r in (x, y):
                for z, e in adj[src_r].items():
                    if z in (x, y):
                        continue
                    acc = nb.setdefault(z, [0.0, 0.0])
                    acc[0] += e[0]
                    acc[1] += e[1]
                    adj[z].pop(src_r, None)
            adj.pop(x)
            adj.pop(y)
            adj[new.rid] = nb
            for z, e in nb.items():
                adj[z][new.rid] = list(e)
            alias[x] = alias[y] = new.rid
            if len(nb) <= EAGER_DEGREE:
                for z in sorted(nb):
                    push(new.rid, z)
                    done.add((min(new.rid, z), max(new.rid, z)))
            del regions[x], regions[y]
        lab_h, recs = emit(level)
        # parent links of the previous level (each child inside exactly one parent)
        if prev_lab is not None:
            base = len(out["levels"][level]["records"])
            for rec in prev_recs:
                p = int(lab_h[rec["rep_hex"]]) - base
                rec["parent"] = recs[p]["id"]
                recs[p].setdefault("children", []).append(rec["id"])
        hex_labels[level] = lab_h
        out["levels"][level]["records"].extend(recs)
        prev_lab, prev_recs = lab_h, recs
    for rec in prev_recs or []:
        rec["parent"] = None
    out["labels"][realm] = hex_labels
    out["rejected"][realm] = rejected


def regionalize(project, atlas) -> dict:
    """Region hierarchy of every realm: labels per hex and level, records, contacts."""
    from ..hydrography.geometry import _nbr_table

    prof = atlas.profile["regionalization"]
    weights = prof["feature_groups"]
    mw = prof["merge_weights"]
    q = float(prof["cost_quantization"])
    lay = project.layout
    n = lay.width * lay.height
    nbr = _nbr_table(lay)
    side_km = lay.spacing_km / math.sqrt(3.0)
    out = {
        "algorithm": ALGORITHM,
        "levels": {},
        "labels": {},
        "contacts": {},
        "rejected": {},
        "contact_basis": "coarse: shared hex edge of statistical parts",
    }
    for lv in prof["levels"]:
        out["levels"][lv["level"]] = {"name": lv["name"], "records": []}
    for realm in REALMS:
        _regionalize_realm(project, atlas, realm, out, prof, weights, mw, q, n, nbr, side_km)
    for lv in out["levels"].values():
        for rec in lv["records"]:
            rec.pop("_key", None)
            rec.setdefault("children", [])
    return out
