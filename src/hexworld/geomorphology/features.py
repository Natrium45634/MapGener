"""Terrain features and genetic hints (GM-06, GM-07; P1).

Objects of a not-exhaustive map that may cross region borders:

* **peaks** with topographic prominence from a merge tree of the superlevel sets
  (descending sweep of the land hexes, union-find; the older = higher peak survives, the
  lower one gets its key saddle at the merge). A flat top is one peak with its plateau
  area, not many equal peaks. The highest peak of a landmass is referenced to sea level;
  a component that touches the window rim is ``censored_by_boundary`` (its true key saddle
  may lie outside the window). Heights are hex means: "max hex height / peak estimate";
* **key saddles** of those peaks (a merge through a real hex edge, never across water);
  a saddle in high relief is only a ``potential_pass_corridor`` candidate, never a
  guaranteed route;
* **closed depressions**: Priority-Flood on a scratch copy of the heights (the project is
  never modified, no lake is invented) gives the spill level, depth, floor and outlet;
  the endorheic status comes from the final hydrology when it is available;
* **genetic hints** per G2 region: tags with ``interpretation_status`` (modeled /
  inferred / unknown) and the source fields, from the geology of the model. Morphology is
  not rewritten by geology and absence of evidence stays ``unknown``.
"""

from __future__ import annotations

import heapq

import numpy as np

#: prominence threshold of a listed peak, m (hex means; lower peaks are hex noise)
MIN_PROMINENCE_M = 300.0
#: minimal depth of a listed closed depression on the scratch fill, m
MIN_DEPRESSION_M = 10.0
ISOLATION_TOP = 400


def peaks_and_saddles(z, domain, g, min_prom=MIN_PROMINENCE_M):
    """Merge-tree peaks with prominence, parent peak, key saddle, plateau size."""
    zz = np.asarray(z, np.float64).ravel()
    dom = np.asarray(domain, bool).ravel() & np.isfinite(zz)
    cells = np.flatnonzero(dom)
    if cells.size == 0:
        return [], []
    order = cells[np.lexsort((cells, -zz[cells]))]  # descending height, ties by index
    nb = g.nb
    rim = (nb < 0).any(axis=1)
    parent = np.full(zz.size, -1, np.int64)
    peak = {}  # root -> peak hex
    rimf = {}  # root -> component touches the window rim
    flat = {}  # root -> cells at the peak height (plateau top)
    died = []  # (peak hex, saddle hex, surviving peak hex, censored)

    def find(i):
        r = i
        while parent[r] != r:
            r = parent[r]
        while parent[i] != r:
            parent[i], i = r, parent[i]
        return r

    for c in order.tolist():
        roots = set()
        for d in range(6):
            j = nb[c, d]
            if j >= 0 and parent[j] >= 0:
                roots.add(find(j))
        parent[c] = c
        if not roots:
            peak[c], rimf[c], flat[c] = c, bool(rim[c]), 1
            continue
        rs = sorted(roots, key=lambda r: (-zz[peak[r]], peak[r]))
        top = rs[0]
        parent[c] = top
        rimf[top] = rimf[top] or bool(rim[c])
        if zz[c] == zz[peak[top]]:
            flat[top] += 1
        for r in rs[1:]:
            if zz[peak[r]] == zz[peak[top]] == zz[c]:  # one flat top met itself
                flat[top] += flat[r]
            else:
                died.append((peak[r], c, peak[top], rimf[r] or rimf[top], flat[r]))
            parent[r] = top
            rimf[top] = rimf[top] or rimf[r]
            peak.pop(r)
            rimf.pop(r)
            flat.pop(r)
    peaks, saddles = [], []
    for p, s, par, cens, nflat in died:
        prom = zz[p] - zz[s]
        if prom >= min_prom:
            peaks.append(
                {
                    "hex": int(p),
                    "elevation_m": float(zz[p]),
                    "prominence_m": float(prom),
                    "key_saddle_hex": int(s),
                    "parent_peak_hex": int(par),
                    "reference": "key_saddle",
                    "censored_by_boundary": bool(cens),
                    "plateau_cells": int(nflat),
                }
            )
            saddles.append(
                {
                    "hex": int(s),
                    "elevation_m": float(zz[s]),
                    "peak_hex": int(p),
                    "parent_peak_hex": int(par),
                    "relative_climb_m": float(prom),
                }
            )
    for r, p in peak.items():  # the highest peak of every connected land body
        if zz[p] >= min_prom or len(peak) == 1:
            peaks.append(
                {
                    "hex": int(p),
                    "elevation_m": float(zz[p]),
                    "prominence_m": float(max(zz[p], 0.0)),
                    "key_saddle_hex": None,
                    "parent_peak_hex": None,
                    "reference": "sea_level",
                    "censored_by_boundary": bool(rimf[r]),
                    "plateau_cells": int(flat[r]),
                }
            )
    peaks.sort(key=lambda p: (-p["prominence_m"], p["hex"]))
    _isolation(peaks, zz, dom, g)
    return peaks, saddles


def _isolation(peaks, zz, dom, g):
    """Distance to the nearest land hex higher than the peak (km), top peaks only."""
    cells = np.flatnonzero(dom)
    hz = zz[cells]
    order = np.argsort(-hz, kind="stable")
    cs, hs = cells[order], hz[order]
    for pk in peaks[:ISOLATION_TOP]:
        k = int(np.searchsorted(-hs, -pk["elevation_m"], side="left"))
        if k == 0:
            pk["isolation_km"] = None  # the highest point of the window
            continue
        hi = cs[:k]
        d = np.hypot(g.x[hi] - g.x[pk["hex"]], g.y[hi] - g.y[pk["hex"]])
        pk["isolation_km"] = round(float(d.min()), 1)


def depressions(z, land, ocean, g, min_depth=MIN_DEPRESSION_M):
    """Closed depressions by Priority-Flood on a scratch copy (T48): spill level, depth,
    floor, outlet hex; the input array is never written."""
    zz = np.asarray(z, np.float64).ravel()
    lm = np.asarray(land, bool).ravel() & np.isfinite(zz)
    oc = np.asarray(ocean, bool).ravel()
    nb = g.nb
    fill = np.where(lm, zz, np.nan)  # scratch
    done = ~lm
    outlet = np.full(zz.size, -1, np.int64)
    heap = []
    edge = lm & ((nb < 0).any(axis=1) | (oc[np.maximum(nb, 0)] & (nb >= 0)).any(axis=1))
    for c in np.flatnonzero(edge).tolist():
        heap.append((zz[c], c, c))
        done[c] = True
        outlet[c] = c
    heapq.heapify(heap)
    while heap:
        h, c, o = heapq.heappop(heap)
        for d in range(6):
            j = nb[c, d]
            if j < 0 or done[j]:
                continue
            done[j] = True
            fill[j] = max(zz[j], h)
            outlet[j] = c if zz[j] < h else -1  # spill neighbour of a pit cell
            heapq.heappush(heap, (fill[j], j, o))
    depth = np.where(lm, fill - zz, 0.0)
    pit = depth > 1e-6
    from .graph import components

    lab = components(g, pit)
    out = []
    if lab.max() < 0:
        return out, depth
    n = int(lab.max()) + 1
    cnt = np.bincount(lab[pit], minlength=n)
    dmax = np.zeros(n)
    np.maximum.at(dmax, lab[pit], depth[pit])
    for k in range(n):
        if dmax[k] < min_depth:
            continue
        cc = np.flatnonzero(lab == k)
        floor = cc[np.argmin(zz[cc])]
        spill = float(fill[cc[0]])
        # spill point: the lowest non-pit neighbour at the spill level
        nbs = nb[cc].ravel()
        nbs = nbs[(nbs >= 0)]
        nbs = nbs[~pit[nbs] & lm[nbs]]
        sp = int(nbs[np.argmin(np.abs(zz[nbs] - spill))]) if nbs.size else None
        out.append(
            {
                "cells": int(cnt[k]),
                "area_km2": float(cnt[k] * g.hex_area_km2),
                "floor_hex": int(floor),
                "floor_m": float(zz[floor]),
                "spill_level_m": spill,
                "max_depth_m": float(dmax[k]),
                "spill_hex": sp,
                "hex_ids": cc,
            }
        )
    out.sort(key=lambda d: (-d["area_km2"], d["floor_hex"]))
    return out, depth


# -- genetic hints ----------------------------------------------------------------------------
_GEN_RU = {
    "young_orogen": "молодой (активный) ороген",
    "subduction_orogen": "ороген активной окраины",
    "ancient_orogen": "древний (денудированный) ороген",
    "volcanic": "вулканический",
    "rift": "рифтовый",
    "sedimentary_basin": "осадочный бассейн",
    "cratonic": "кратон / древняя платформа",
    "glacial": "ледниковая переработка",
    "endorheic": "бессточная область",
    "karst_potential": "карстовый потенциал",
}


def genetic_hints(project, res) -> dict:
    """Tags per G2 region id: list of {tag, ru, status, sources, share, confidence}."""
    if project is None:
        return {}
    L = project.layers

    def lay(name):
        try:
            v = project.layer(name)
        except Exception:  # noqa: BLE001 - a missing optional dependency is "unknown"
            v = L.get(name) if isinstance(L, dict) else None
        if v is None and getattr(project, "hydro", None) is not None:
            v = project.hydro.layers.get(name)
        return None if v is None else np.asarray(v)

    rid = res.region_id[2]
    land = rid > 0
    n = len(res.records)
    lab = rid[land]
    cnt = np.maximum(np.bincount(lab, minlength=n), 1)

    def share(mask):
        if mask is None:
            return None
        return (
            np.bincount(lab, weights=np.asarray(mask, bool)[land].astype(float), minlength=n) / cnt
        )

    def mean(v):
        if v is None:
            return None
        return np.bincount(lab, weights=np.nan_to_num(v.astype(float))[land], minlength=n) / cnt

    oage = lay("orogen_age_ma")
    volc = lay("volcanism")
    lava = None
    if getattr(project, "volcanism", None) is not None:
        lava = project.volcanism.layers.get("lava_fraction")
    rift = lay("rifting")
    sed = lay("sediment_thickness_m")
    crust_age = lay("crust_age_ma")
    glac = lay("glacial_potential")
    endo = lay("endorheic_mask")
    rock = lay("rock_type")
    sub = lay("subduction")
    cands = {}
    # each rule: (tag, per-region strength, sources, status)
    inh = lay("inherited_orogeny_age_ma")
    # orogen_age_ma: time since the last mountain building (0 = active, NaN = never)
    m_young = share(None if oage is None else np.isfinite(oage) & (oage <= 60))
    old = None
    if oage is not None:
        old = np.isfinite(oage) & (oage > 250)
        if inh is not None:
            old |= ~(np.isfinite(oage) & (oage <= 60)) & np.isfinite(inh) & (inh > 250)
    m_old = share(old)
    m_sub = mean(sub)
    volc_s = mean(volc)
    lava_s = mean(None if lava is None else np.asarray(lava))
    rift_s = mean(rift)
    sed_s = mean(sed)
    craton = share(None if crust_age is None else crust_age > 1500)
    glac_s = mean(glac)
    endo_s = share(endo)
    # karst: the model has no carbonate lithology (rock_type is a coarse inferred class), so
    # no karst hint is invented (T50); the tag stays available for a future source
    karst = None
    del rock
    for rec in res.records[1:]:
        if rec["level"] != 2:
            continue
        i = rec["id"]
        tags = []
        high = rec["kind"] in ("MOUNTAIN", "FOOTHILL", "UPLAND_HILLS", "TABLELAND", "VALLEY")
        if high and m_young is not None and m_young[i] > 0.3:
            t = "subduction_orogen" if m_sub is not None and m_sub[i] > 0.15 else "young_orogen"
            tags.append((t, m_young[i], ["orogen_age_ma", "subduction"], "modeled"))
        if high and m_old is not None and m_old[i] > 0.3:
            tags.append(
                (
                    "ancient_orogen",
                    m_old[i],
                    ["orogen_age_ma", "inherited_orogeny_age_ma"],
                    "modeled",
                )
            )
        if (volc_s is not None and volc_s[i] > 0.25) or (lava_s is not None and lava_s[i] > 0.1):
            v = max(
                volc_s[i] if volc_s is not None else 0.0, lava_s[i] if lava_s is not None else 0.0
            )
            tags.append(("volcanic", v, ["volcanism", "lava_fraction"], "modeled"))
        if rift_s is not None and rift_s[i] > 0.2:
            tags.append(("rift", rift_s[i], ["rifting"], "modeled"))
        if rec["kind"] in ("PLAIN", "BASIN_DEPRESSION", "COASTAL_COMPLEX") and sed_s is not None:
            if sed_s[i] > 1500:
                tags.append(
                    (
                        "sedimentary_basin",
                        min(sed_s[i] / 5000.0, 1.0),
                        ["sediment_thickness_m"],
                        "inferred",
                    )
                )
        if craton is not None and craton[i] > 0.5 and not high:
            tags.append(("cratonic", craton[i], ["crust_age_ma"], "inferred"))
        if glac_s is not None and glac_s[i] > 0.5:
            tags.append(("glacial", glac_s[i], ["glacial_potential"], "inferred"))
        if endo_s is not None and endo_s[i] > 0.5:
            tags.append(("endorheic", endo_s[i], ["endorheic_mask (hydrology)"], "modeled"))
        if karst is not None and karst[i] > 0.3:
            tags.append(("karst_potential", karst[i], ["rock_type"], "inferred"))
        cands[i] = [
            {
                "tag": t,
                "ru": _GEN_RU[t],
                "status": st,
                "sources": src,
                "strength": round(float(s), 3),
                "confidence": "high" if s > 0.7 else ("medium" if s > 0.4 else "low"),
            }
            for t, s, src, st in sorted(tags, key=lambda x: -x[1])
        ]
        if not cands[i]:
            cands[i] = [
                {
                    "tag": "unknown",
                    "ru": "генезис не установлен",
                    "status": "unknown",
                    "sources": [],
                    "strength": 0.0,
                    "confidence": "none",
                }
            ]
    return cands


def compute_features(project, res) -> dict:
    """All P1 features of one analysis (cached on the analysis)."""
    if getattr(res, "_features", None) is not None:
        return res._features
    g = res._graph
    land = res.region_id[2] > 0
    z = res._z
    pk, sd = peaks_and_saddles(z, land, g)
    lake = getattr(res, "_lake", None)
    ocean = ~(land | (lake if lake is not None else np.zeros(land.shape, bool)))
    body = land | (lake if lake is not None else False)
    dep, _depth = depressions(z, body, ocean, g)
    rid2 = res.region_id[2].ravel()
    fam_high = {"MOUNTAIN", "FOOTHILL", "VALLEY"}
    tpi = np.nan_to_num(np.asarray(res.metrics["tpi_macro"])).ravel()
    endo = None
    if project is not None and getattr(project, "hydro", None) is not None:
        e = project.hydro.layers.get("endorheic_mask")
        endo = None if e is None else np.asarray(e, bool).ravel()
    w = res.shape[1]

    def hx(i):
        return None if i is None else {"col": int(i) % w, "row": int(i) // w}

    for p in pk:
        r = int(rid2[p["hex"]])
        p["region_g2"] = res.records[r]["code"] if r else None
        p["label"] = "максимальная высота гекса / оценка вершины"
        p["at"] = hx(p["hex"])
    for s in sd:
        r = int(rid2[s["hex"]])
        s["region_g2"] = res.records[r]["code"] if r else None
        kind = res.records[r]["kind"] if r else None
        # a col between ridges: in relief, raised above its wide surroundings
        s["potential_pass_corridor"] = bool(
            kind in fam_high and s["relative_climb_m"] >= 500 and tpi[s["hex"]] > 0
        )
        s["note"] = "кандидат, не гарантированный путь; ширина не разрешается шагом сетки"
        s["at"] = hx(s["hex"])
    kept = []
    for d in dep:
        cc = d.pop("hex_ids")
        regs = np.unique(rid2[cc][rid2[cc] > 0])
        d["regions_g2"] = [res.records[int(r)]["code"] for r in regs]
        if lake is not None:
            d["lake_fraction"] = round(float(lake.ravel()[cc].mean()), 4)
        d["hydrology_status"] = (
            ("endorheic" if endo[cc].mean() > 0.5 else "exorheic")
            if endo is not None
            else "not_assessed"
        )
        d["floor_at"], d["spill_at"] = hx(d["floor_hex"]), hx(d["spill_hex"])
        kept.append(d)
    gen = genetic_hints(project, res)
    feats = {
        "method": {
            "peaks": "merge tree of superlevel sets (union-find, descending sweep), "
            f"prominence >= {MIN_PROMINENCE_M:.0f} m on hex means",
            "depressions": f"Priority-Flood on a scratch copy, depth >= {MIN_DEPRESSION_M:.0f} m",
            "genesis": "evidence tags from model geology; status modeled / inferred / unknown",
        },
        "peaks": pk,
        "saddles": sd,
        "depressions": kept,
        "genesis_g2": {res.records[i]["code"]: v for i, v in gen.items()},
    }
    res._features = feats
    return feats
