"""Hypothetical cradle of a sapient species: an *environmental screen*, never a claim
(TZ 6.0 §4, 6.0.1 §24 / S40).

The model scores conditional environmental prerequisites, not the probability of
evolution, intelligence or a date. It is independent of technology, minerals, navigation
and crops (T20, R39): only climate habitat, water, wild food and cover enter.

Modes (``origin_profiles.json``):

* ``environmental_screen`` (default) — candidate habitat complexes with reasons; no
  probability mass ("условная пригодность среды, не место возникновения");
* ``ancestor_constrained`` — needs ``lineage_status``: ``absent`` -> nothing (T15),
  ``unknown`` -> screen only (T16), ``assumed`` / ``specified`` -> eligible area limited
  to the given ancestor range; a conditional prior over *disjoint* candidates only when
  explicitly requested (N03, N04, T17-T19);
* ``paleo_network`` (P1) — needs dated snapshots; on present-only worlds it is blocked
  with the reason; synthetic snapshots exercise persistence, coverage, gaps and
  time-ordered reachability (N06, T22-T25);
* ``specified_origin`` — the user's hexes, with their actual constraints (T26);
* ``none``.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import numerics as N
from .profiles import load

ORIGIN_NOTE = "условная пригодность среды, не место возникновения разумного вида"


def _profile(pid: str) -> dict:
    d = load("origin_profiles")
    for p in d["profiles"]:
        if p["id"] == pid:
            return p
    raise KeyError(pid)


def screen_factors(ctx, hab, water, food) -> dict:
    """Per-hex factors of the environmental screen in [0, 1] (or NaN when unknown)."""
    n = ctx.n
    f = ctx.f
    area = hab["dry_share"] * ctx.hex_area_km2
    wild = food["terrestrial_kcal"] + food["freshwater_kcal"] + food["marine_shore_kcal"]
    with np.errstate(divide="ignore", invalid="ignore"):
        dens = np.where(area > 0, wild / np.maximum(area, 1e-9), 0.0)
    from .livelihood import WILD_REF

    f_food = N.norm(dens, *WILD_REF)
    f_water = np.clip(water["reliability_lower"], 0, 1)
    forage_water = np.minimum(f_food, f_water)
    canopy = np.asarray(f.get("tree_canopy_fraction", np.full(n, np.nan)), dtype=np.float64)
    mosaic = np.minimum(N.norm(canopy, 0.05, 0.25), N.norm(canopy, 0.6, 0.9, benefit=False))
    rock = np.clip(hab["steep_share"] / 0.3, 0, 1) * 0.5
    shelter = np.where(np.isfinite(canopy), np.maximum(mosaic, rock), np.nan)
    habitat = hab["s_annual"]
    ice = np.asarray(f.get("permanent_ice_mask", np.zeros(n, bool)), dtype=bool)
    eligible = (hab["dry_share"] > 0) & ~ice & (water["reliability_upper"] > 0) & (habitat > 0)
    return {
        "forage_water": forage_water * habitat,
        "shelter_mosaic": shelter,
        "eligible": eligible,
        "habitat": habitat,
        "food_density_kcal_km2": dens,
    }


def _components(ctx, mask):
    nbr = np.asarray(ctx.nbr)
    n = ctx.n
    s, d = [], []
    for k in range(6):
        j = nbr[:, k]
        ok = (j >= 0) & mask
        ok[ok] &= mask[j[ok]]
        s.append(np.nonzero(ok)[0])
        d.append(j[ok])
    s, d = np.concatenate(s), np.concatenate(d)
    _c, lab = connected_components(
        coo_matrix((np.ones(s.size), (s, d)), shape=(n, n)), directed=False
    )
    return np.where(mask, lab, -1)


def environmental_screen(
    ctx,
    hab,
    water,
    food,
    profile_id="earthlike_hominin",
    lineage_status=None,
    ancestor_mask=None,
    condition_on_origin=False,
) -> dict:
    prof = _profile(profile_id)
    od = load("origin_profiles")
    lineage_status = lineage_status or prof["lineage_status_default"]
    fac = screen_factors(ctx, hab, water, food)
    n = ctx.n
    area = hab["dry_share"] * ctx.hex_area_km2
    if lineage_status == "absent":
        return {
            "mode": "ancestor_constrained",
            "lineage_status": "absent",
            "candidates": [],
            "score": np.zeros(n),
            "reason": "ancestor lineage absent: zero support",
            "note": ORIGIN_NOTE,
        }
    eligible = fac["eligible"].copy()
    if ancestor_mask is not None and lineage_status in ("assumed", "specified", "known"):
        eligible &= np.asarray(ancestor_mask, dtype=bool)
    w = od["screen_reference_weights"]
    thr = 100.0 * float(prof["minimum_habitat_score"])
    # area support: area of the connected habitat complex (computed on a provisional score)
    base_f = {
        "forage_water": fac["forage_water"],
        "shelter_mosaic": np.nan_to_num(fac["shelter_mosaic"]),
    }
    prov = 100.0 * (0.5 * base_f["forage_water"] + 0.5 * base_f["shelter_mosaic"])
    comp = _components(ctx, eligible & (prov >= 0.5 * thr))
    comp_area = np.zeros(n)
    if (comp >= 0).any():
        sums = np.bincount(comp[comp >= 0], weights=area[comp >= 0])
        comp_area[comp >= 0] = sums[comp[comp >= 0]]
    f_area = N.norm(comp_area, 0.0, float(prof["reference_patch_area_km2"]))
    lam = float(load("reference_profile")["blend_lambda"])
    # vectorized combine (same formula as numerics.combine, all factors known here except
    # shelter where cover is unknown -> bounds)
    fw = np.clip(fac["forage_water"], 0, 1)
    sh = fac["shelter_mosaic"]
    sh_lo, sh_hi = np.nan_to_num(sh, nan=0.0), np.nan_to_num(sh, nan=1.0)

    def u(a, b, c):
        ar = w["area_support"] * a + w["forage_water"] * b + w["shelter_mosaic"] * c
        geo = np.where(
            (a > 0) & (b > 0) & (c > 0),
            np.power(np.maximum(a, 1e-12), w["area_support"])
            * np.power(np.maximum(b, 1e-12), w["forage_water"])
            * np.power(np.maximum(c, 1e-12), w["shelter_mosaic"]),
            0.0,
        )
        return 100.0 * ((1 - lam) * ar + lam * geo)

    lo = np.where(eligible, u(f_area, fw, sh_lo), 0.0)
    hi = np.where(eligible, u(f_area, fw, sh_hi), 0.0)
    base = np.where(np.isfinite(sh), lo, np.nan)
    cand_mask = eligible & (np.nan_to_num(base, nan=lo) >= thr)
    lab = _components(ctx, cand_mask)
    cands = []
    for k in np.unique(lab[lab >= 0]).tolist():
        m = lab == k
        a = float(area[m].sum())
        o = N.area_weighted(np.nan_to_num(base[m], nan=lo[m]), area[m]) or 0.0
        hexes = np.nonzero(m)[0]
        cx = float((ctx.x_km[hexes] * area[hexes]).sum() / max(a, 1e-9))
        cy = float((ctx.y_km[hexes] * area[hexes]).sum() / max(a, 1e-9))
        medoid = int(hexes[np.argmin(np.hypot(ctx.x_km[hexes] - cx, ctx.y_km[hexes] - cy))])
        lim = {
            "area_support": float(f_area[m].mean()),
            "forage_water": float(fw[m].mean()),
            "shelter_mosaic": float(np.nanmean(sh[m])) if np.isfinite(sh[m]).any() else None,
        }
        limiting = min((k2 for k2 in lim if lim[k2] is not None), key=lambda k2: lim[k2])
        cands.append(
            {
                "region_id": f"O-{int(hexes.min()):07d}",
                "hexes": hexes,
                "area_km2": a,
                "habitat_score": o,
                "score_interval": (float(lo[m].mean()), float(hi[m].mean())),
                "marker_hex": medoid,
                "marker_note": "картографический маркер, не точка рождения",
                "factors": lim,
                "limiting": limiting,
                "lineage_status": lineage_status,
                "time_coverage": "present snapshot only",
                "persistence": None,
            }
        )
    cands.sort(key=lambda c: (-c["habitat_score"] * c["area_km2"], c["region_id"]))
    prior = None
    mode = "environmental_screen" if lineage_status == "unknown" else "ancestor_constrained"
    if condition_on_origin and lineage_status in ("assumed", "specified", "known") and cands:
        p = N.conditional_prior(
            [c["area_km2"] for c in cands],
            [c["habitat_score"] / 100.0 for c in cands],
            float(prof["gamma"]),
        )
        if p is not None:
            for c, v in zip(cands, p.tolist(), strict=True):
                c["conditional_mass"] = v
            prior = "conditional on an origin somewhere in the eligible domain and the "
            prior += f"assumed lineage; not a probability of speciation (γ = {prof['gamma']})"
    missing = (
        []
        if getattr(ctx, "bio", None)
        else ["biosphere 5.5 (wild food): screen incomplete, no candidates"]
    )
    return {
        "missing_inputs": missing,
        "mode": mode,
        "profile": profile_id,
        "lineage_status": lineage_status,
        "score": base,
        "score_lower": lo,
        "score_upper": hi,
        "eligible": eligible,
        "candidates": cands,
        "prior": prior,
        "note": ORIGIN_NOTE,
        "history": "missing (present-only snapshot): persistence, climate variation and contact "
        "not computed; paleo_network blocked",
    }


def specified_origin(ctx, screen: dict, hexes) -> dict:
    """T26: the user's hexes are kept as given; their actual screen values and limits."""
    hexes = np.asarray(sorted(set(int(h) for h in hexes)), dtype=np.int64)
    s = screen["score"][hexes]
    return {
        "mode": "specified_origin",
        "hexes": hexes,
        "kept": True,
        "score_mean": float(np.nanmean(s)) if np.isfinite(s).any() else None,
        "ineligible_hexes": hexes[~screen["eligible"][hexes]].tolist(),
        "note": ORIGIN_NOTE,
    }


def paleo_persistence(snapshots, h_min: float, min_coverage: float) -> dict:
    """N06 / T22 / T25 on dated snapshots ``[(duration_yr, score array or None)]``: per-hex
    persistence over valid time, coverage, longest unfavourable gap; ranks only where the
    coverage reaches ``min_coverage`` (no smoothing across unknown episodes)."""
    if not snapshots:
        return {"status": "blocked", "reason": "no dated snapshots (history owner missing)"}
    n = next(len(s) for _d, s in snapshots if s is not None)
    pers = np.full(n, np.nan)
    cov = np.zeros(n)
    gap = np.zeros(n)
    durs = [float(d) for d, _s in snapshots]
    tot = sum(durs)
    good = np.zeros(n)
    valid = np.zeros(n)
    run = np.zeros(n)
    for d, s in snapshots:
        if s is None:
            run[:] = 0.0
            continue
        s = np.asarray(s, dtype=np.float64)
        known = np.isfinite(s)
        ok = known & (s >= h_min)
        bad = known & (s < h_min)
        good += d * ok
        valid += d * known
        run = np.where(bad, run + d, 0.0)
        gap = np.maximum(gap, run)
    with np.errstate(divide="ignore", invalid="ignore"):
        pers = np.where(valid > 0, good / valid, np.nan)
    cov = valid / tot if tot > 0 else cov
    return {
        "status": "ok",
        "persistence": pers,
        "coverage": cov,
        "long_gap_years": gap,
        "rankable": cov >= min_coverage,
    }


def time_ordered_reach(adjacency_by_snapshot, start) -> list:
    """T24: reachability through a sequence of snapshots; an edge open only in an earlier
    snapshot cannot be used after a later one (no backwards time). ``adjacency`` is a list
    of sets of undirected node pairs per snapshot; returns the reached set after each."""
    reached = set(start)
    out = []
    for edges in adjacency_by_snapshot:
        adj: dict = {}
        for a, b in edges:
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)
        frontier = list(reached)
        while frontier:
            v = frontier.pop()
            for w in adj.get(v, ()):
                if w not in reached:
                    reached.add(w)
                    frontier.append(w)
        out.append(set(reached))
    return out


def cluster_lineage(prev_labels, next_labels, area=None) -> list:
    """T23: region lineage across two snapshots by area overlap (one-to-many and
    many-to-one), never by nearest centroid."""
    a = np.ones(len(prev_labels)) if area is None else np.asarray(area, dtype=np.float64)
    p = np.asarray(prev_labels)
    q = np.asarray(next_labels)
    out = []
    for k in sorted(set(q[q >= 0].tolist())):
        m = q == k
        src = p[m]
        ids, cnt = np.unique(src[src >= 0], return_counts=True)
        ov = {int(i): float(a[m & (p == i)].sum()) for i in ids.tolist()}
        out.append(
            {
                "region": int(k),
                "predecessors": ov,
                "kind": "split_or_merge"
                if len(ov) != 1
                else ("same" if (p == ids[0]).sum() == m.sum() else "split_or_merge")
                if ids.size
                else "new",
            }
        )
    return out


def dispersal_times(ctx, topo, g_foot, candidates) -> np.ndarray | None:
    """Minimum travel time (h) from any candidate region over the early-foraging graph:
    reachability and corridors, not a chronology of settlement (§4.4)."""
    from . import graph as G

    if not candidates:
        return None
    hn = G.hex_nodes(topo)
    src = sorted({int(hn[h]) for c in candidates for h in c["hexes"].tolist() if hn[h] >= 0})
    if not src:
        return None
    d = G.shortest(g_foot, np.asarray(src), min_only=True)
    out = np.full(ctx.n, np.inf)
    ok = hn >= 0
    out[ok] = d[hn[ok]]
    return out
