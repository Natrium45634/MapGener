"""Opportunity anchors and regions, strategic features and their criticality
(TZ 6.0 §§10-11, 6.0.1 §26; N17-N20, T65-T73).

* Anchors are evaluation points (local maxima of an opportunity score with a physical
  non-maximum-suppression radius, stratified by landmass), not settlements.
* OD weights ``w_ij = O_i O_j exp(-C_ij/τ)`` from the *baseline* costs only.
* Features are node sets of the graph found by geometric detectors (sea throats,
  isthmuses, passes, navigable river trunks, river mouths); a path that crosses any node
  of a feature counts once (union, N18).
* Usage ``B`` uses a deterministic single shortest path per OD (stable predecessor tie
  rule, documented approximation); disconnection ``D`` and detour ``R`` are exact
  re-computations with the feature removed, for the top features only (budget).
* Strategic significance is conditional on the declared OD reference; on a window with
  unknown outside routes no global rank is claimed.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse.csgraph import connected_components

from . import graph as G
from .profiles import load

TAU_H = 240.0
RIDGE_DZ = 30.0  # m [К]
PASS_MIN_Z = 500.0  # m [К]


def anchors(ctx, topo, score, k: int = 48, radius_km: float | None = None, extra_hexes=()) -> list:
    """Local maxima of ``score`` (land hexes) with NMS radius, stratified by landmass in
    proportion to land area, plus extra interface hexes; stable IDs."""
    radius_km = radius_km or max(3.0 * ctx.spacing_km, 100.0)
    s = np.nan_to_num(np.asarray(score, dtype=np.float64), nan=0.0)
    land = topo.base_node >= 0
    lm = np.asarray(ctx.f.get("landmass_id", np.zeros(ctx.n)), dtype=np.int64)
    masses, cnt = np.unique(lm[land], return_counts=True)
    quota = {
        int(m): max(1, int(round(k * c / max(cnt.sum(), 1))))
        for m, c in zip(masses, cnt, strict=True)
        if c >= 3
    }
    order = np.lexsort((np.arange(ctx.n), -s))
    chosen = []
    per = {}
    for h in order.tolist():
        if not land[h] or s[h] <= 0:
            continue
        m = int(lm[h])
        if m not in quota or per.get(m, 0) >= quota[m]:
            continue
        if any(
            np.hypot(ctx.x_km[h] - ctx.x_km[c], ctx.y_km[h] - ctx.y_km[c]) < radius_km
            for c in chosen
        ):
            continue
        chosen.append(h)
        per[m] = per.get(m, 0) + 1
        if len(chosen) >= k:
            break
    for h in extra_hexes:
        if land[h] and h not in chosen:
            chosen.append(int(h))
    return [
        {
            "id": f"A-{h:07d}",
            "hex": int(h),
            "node": int(topo.base_node[h]),
            "opportunity": float(s[h]),
        }
        for h in chosen
    ]


def detect_features(ctx, topo, links=None, nav_two_way=None) -> list:
    """Geometric candidates (node sets). Widths are not claimed below a hex: a throat of
    one hex is ``width unresolved (< spacing)``."""
    nbr = np.asarray(ctx.nbr)
    f = ctx.f
    ocean = np.asarray(f["ocean_mask"]).ravel()
    land = topo.base_node >= 0
    z = np.asarray(f["elevation_m"], dtype=np.float64)
    feats = []
    opp = {0: 3, 1: 4, 2: 5}

    def opposite_pairs(mask_self, mask_other):
        out = np.zeros(ctx.n, dtype=bool)
        for d, e in opp.items():
            a, b = nbr[:, d], nbr[:, e]
            ok = (a >= 0) & (b >= 0) & mask_self
            ok[ok] &= mask_other[a[ok]] & mask_other[b[ok]]
            out |= ok
        return out

    def groups(mask, kind, node_of, max_cells=40):
        from scipy.sparse import coo_matrix

        s, d = [], []
        for k in range(6):
            j = nbr[:, k]
            ok = (j >= 0) & mask
            ok[ok] &= mask[j[ok]]
            s.append(np.nonzero(ok)[0])
            d.append(j[ok])
        s, d = np.concatenate(s), np.concatenate(d)
        _c, lab = connected_components(
            coo_matrix((np.ones(s.size), (s, d)), shape=(ctx.n, ctx.n)), directed=False
        )
        for k in np.unique(lab[mask]).tolist():
            cells = np.nonzero(mask & (lab == k))[0]
            if cells.size > max_cells:
                continue
            nodes = [int(x) for c in cells.tolist() for x in node_of(c)]
            if nodes:
                feats.append(
                    {
                        "id": f"F-{kind[:4]}-{int(cells.min()):07d}",
                        "kind": kind,
                        "hexes": cells,
                        "nodes": np.unique(np.asarray(nodes, dtype=np.int64)),
                        "width": "unresolved (< 1 hex spacing)"
                        if cells.size <= 2
                        else f"≈{cells.size * ctx.spacing_km:.0f} km throat (width unresolved)",
                    }
                )

    strait = opposite_pairs(ocean, land | (np.asarray(f["lake_id"]).ravel() >= 0))
    groups(strait, "strait", lambda c: [topo.sea_node[c]] if topo.sea_node[c] >= 0 else [])
    isthmus = opposite_pairs(land, ocean)
    groups(
        isthmus,
        "isthmus",
        lambda c: range(int(topo.base_node[c]), int(topo.base_node[c]) + int(topo.sectors[c])),
    )
    # pass: the low points of ridge lines. A ridge hex is higher than
    # both neighbours of an opposite pair (a crest across that axis) by RIDGE_DZ; within
    # each connected ridge line the hexes in its lowest quarter of elevation are pass
    # candidates (hex-scale DEMs are too smooth for strict saddles)
    ridge = np.zeros(ctx.n, dtype=bool)
    for d, e in opp.items():
        a, b = nbr[:, d], nbr[:, e]
        okp = (a >= 0) & (b >= 0)
        cr = np.zeros(ctx.n, dtype=bool)
        cr[okp] = (z[a[okp]] < z[okp] - RIDGE_DZ) & (z[b[okp]] < z[okp] - RIDGE_DZ)
        ridge |= cr
    ridge &= land & (z > PASS_MIN_Z)
    saddle = np.zeros(ctx.n, dtype=bool)
    if ridge.any():
        from scipy.sparse import coo_matrix

        s_, d_ = [], []
        for k in range(6):
            j = nbr[:, k]
            ok = (j >= 0) & ridge
            ok[ok] &= ridge[j[ok]]
            s_.append(np.nonzero(ok)[0])
            d_.append(j[ok])
        s_, d_ = np.concatenate(s_), np.concatenate(d_)
        _c, lab = connected_components(
            coo_matrix((np.ones(s_.size), (s_, d_)), shape=(ctx.n, ctx.n)), directed=False
        )
        for k in np.unique(lab[ridge]).tolist():
            cells = np.nonzero(ridge & (lab == k))[0]
            if cells.size < 3:
                continue
            q = np.quantile(z[cells], 0.25)
            saddle[cells[z[cells] <= q]] = True
    groups(
        saddle,
        "pass",
        lambda c: range(int(topo.base_node[c]), int(topo.base_node[c]) + int(topo.sectors[c])),
        6,
    )
    if links is not None and nav_two_way is not None:
        # navigable trunk pieces: river nodes of navigable links grouped by reach
        for r in np.unique(links.reach[nav_two_way & (links.reach >= 0)]).tolist():
            m = nav_two_way & (links.reach == r)
            cells = np.unique(links.src[m])
            nodes = topo.river_node[cells]
            nodes = nodes[nodes >= 0]
            if nodes.size >= 2:
                feats.append(
                    {
                        "id": f"F-rivr-{int(cells.min()):07d}",
                        "kind": "river_reach",
                        "hexes": cells,
                        "nodes": np.unique(nodes),
                        "width": "channel proxy",
                        "reach": int(r),
                    }
                )
    return feats


def baseline(g, anchor_list):
    src = np.array([a["node"] for a in anchor_list], dtype=np.int64)
    d = G.shortest(g, src)
    return d[:, src]  # (k, k)


def criticality(
    g, topo, anchor_list, feats, top_k: int = 10, tau_h: float = TAU_H, c_ref_h: float | None = None
) -> dict:
    """Usage B for every feature (single stable path per OD), D/R for the top-k features
    by B (exact re-computation from the affected sources)."""
    ref = load("reference_profile")["criticality"]
    c_ref_h = c_ref_h or float(ref["detour_reference_h"])
    k = len(anchor_list)
    src = np.array([a["node"] for a in anchor_list], dtype=np.int64)
    opp = np.array([max(a["opportunity"], 1e-9) for a in anchor_list])
    dist = G.shortest(g, src)
    C = dist[:, src]
    W = np.outer(opp, opp) * np.exp(-np.where(np.isfinite(C), C, 0.0) / tau_h)
    np.fill_diagonal(W, 0.0)
    reach = np.isfinite(C)
    np.fill_diagonal(reach, False)
    W = np.where(reach, W, 0.0)
    wsum = W.sum()
    node_feat: dict = {}
    for fi, ft in enumerate(feats):
        for v in ft["nodes"].tolist():
            node_feat.setdefault(v, []).append(fi)
    use = np.zeros(len(feats))
    affected = [set() for _ in feats]
    for i in range(k):
        pred = G.stable_pred(g, dist[i])
        for j in range(k):
            if not reach[i, j] or W[i, j] <= 0:
                continue
            path = G.path_nodes(pred, src[j])
            hit = set()
            for v in path:
                for fi in node_feat.get(v, ()):
                    hit.add(fi)
            for fi in hit:  # union per path: a feature counts once
                use[fi] += W[i, j]
                affected[fi].add(i)
    if wsum <= 0:
        return {
            "features": [],
            "usage_all": np.zeros(len(feats)),
            "anchors": k,
            "pairs_reachable": int(reach.sum()),
            "pairs_total": k * (k - 1),
            "method": "no eligible OD pairs: N/A (not 0 or 100)",
            "weights": ref,
            "status": "no_eligible_pairs",
        }
    B = use / wsum
    order = np.argsort(-np.nan_to_num(B), kind="stable")[:top_k]
    res = []
    coo = g.tocoo()
    for fi in order.tolist():
        ft = feats[fi]
        if B[fi] <= 0:
            continue
        cut = np.isin(coo.row, ft["nodes"]) | np.isin(coo.col, ft["nodes"])
        from scipy.sparse import csr_matrix

        g2 = csr_matrix((coo.data[~cut], (coo.row[~cut], coo.col[~cut])), shape=g.shape)
        rows = sorted(affected[fi])
        D = R = 0.0
        det = []
        if rows:
            d2 = G.shortest(g2, src[rows])[:, src]
            for a_i, i in enumerate(rows):
                for j in range(k):
                    if W[i, j] <= 0:
                        continue
                    c0, c1 = C[i, j], d2[a_i, j]
                    if not np.isfinite(c1):
                        D += W[i, j]
                    else:
                        R += W[i, j] * min(1.0, (c1 - c0) / c_ref_h)
                        if c1 > c0 + 1e-9:
                            det.append(c1 - c0)
        D /= wsum
        R /= wsum
        crit = ref["B"] * B[fi] + ref["D"] * D + ref["R"] * R
        res.append(
            {
                "feature_id": ft["id"],
                "kind": ft["kind"],
                "hexes": ft["hexes"].tolist(),
                "B": float(B[fi]),
                "D": float(D),
                "R": float(R),
                "criticality": float(crit),
                "detour_h_median": float(np.median(det)) if det else 0.0,
                "affected_sources": len(rows),
                "width": ft["width"],
            }
        )
    res.sort(key=lambda r: (-r["criticality"], r["feature_id"]))
    return {
        "features": res,
        "usage_all": B,
        "anchors": k,
        "pairs_reachable": int(reach.sum()),
        "pairs_total": k * (k - 1),
        "method": "B: single stable shortest path per OD; D/R exact for top-k",
        "weights": ref,
    }


def opportunity_regions(ctx, topo, g, anchor_list, base, era, thresholds_h=(8.0, 48.0)) -> list:
    """Catchments of the anchors (isochrones on the graph) with raw metrics and
    non-exclusive categories from measurable predicates. Overlapping catchments are
    alternatives, never summed."""
    hn = G.hex_nodes(topo)
    out = []
    area = base["habitat"]["dry_share"] * ctx.hex_area_km2
    crops = base["crops"]
    fac = era["factors"]
    for a in anchor_list:
        d = G.shortest(g, [a["node"]], limit=max(thresholds_h))[0]
        rec = {
            "region_id": "R-" + a["id"][2:],
            "anchor": a["id"],
            "hex": a["hex"],
            "catchments": {},
        }
        for th in thresholds_h:
            ok = (hn >= 0) & (d[np.maximum(hn, 0)] <= th)
            rec["catchments"][f"{th:g}h"] = {
                "hexes": int(ok.sum()),
                "land_km2": float(area[ok].sum()),
                "crop_km2": float(
                    (crops["cultivable_km2"][ok] * (crops["best_rainfed_index"][ok] > 0.3)).sum()
                ),
                "wild_kcal_yr": float(
                    (
                        base["food"]["terrestrial_kcal"][ok] + base["food"]["freshwater_kcal"][ok]
                    ).sum()
                ),
                "material_index_max": float(fac["raw_material"][ok].max()) if ok.any() else 0.0,
            }
        c = rec["catchments"][f"{thresholds_h[-1]:g}h"]
        cats = []
        h = a["hex"]
        if fac["crop_area_index"][h] > 0.4 and base["water"]["q_monthly_cell"][:, h].max() > 10:
            cats.append("agrarian_river_basin")
        if fac["aquatic_food"][h] > 0.5:
            cats.append("lake_coastal_food_hub")
        if fac["forage"][h] > 0.4:
            cats.append("pastoral_corridor")
        if fac["sustainable_wood"][h] > 0.6:
            cats.append("forest_resource_belt")
        if fac["raw_material"][h] > 0.4 and fac["habitat"][h] < 0.3:
            cats.append("cold_or_remote_mineral_frontier")
        if fac["raw_material"][h] > 0.4 and fac["energy"][h] > 0.4:
            cats.append("metal_energy_cluster")
        if base["coastal"][h] and base["harbour_quality"][h] >= 1.0:
            cats.append("coastal_gateway_candidate")
        rec["categories"] = cats
        rec["scope"] = ctx.boundary
        rec["overlap_note"] = "catchments of different anchors overlap: alternatives, not additive"
        rec["land_km2_48h"] = c["land_km2"]
        out.append(rec)
    return out
