"""River civilization geography (TZ 6.0.1 §§22-26): navigation summaries, interfaces,
crossings, portages and the multi-axis significance of rivers and basins.

Everything is keyed by the 6.1.2 IDs (reach / river / system), never by names. Lengths
are model lengths of the links (each physical link counted once, both directions
included, N36). Discharge is never summed along a river: a basin's water is its outlet
flow (N07). Indices are independent axes (§26): ``water_support``, ``food_valley``,
``navigation_local``, ``navigation_maritime_access``, ``resource_energy_access``,
``river_interface``, ``resilience`` and the separate negative axis
``transverse_barrier``; an optional era composite never re-enters the era score.
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from . import graph as G
from . import navigation as nv
from . import numerics as N
from .adapter import DAYS
from .profiles import load

ROLE_RU = {
    "agrarian_valley": "аграрная речная долина",
    "fish_lake_centre": "рыболовно-озёрный центр",
    "oasis_artery": "оазисная артерия",
    "inland_transport": "внутриконтинентальная транспортная система",
    "sea_outlet": "выход к морю",
    "seasonally_isolated": "сезонно изолированный бассейн",
    "shallow_braided": "мелководный разветвлённый пояс",
    "energy_cascade": "энергетический горный каскад",
    "mineral_corridor": "снабжаемый минеральный коридор",
    "water_barrier": "естественная водная преграда",
}
INDEX_RU = {
    "water_support": "вода",
    "food_valley": "пища долины",
    "navigation_local": "судоходство",
    "navigation_maritime_access": "выход к морю",
    "resource_energy_access": "сырьё и энергия",
    "river_interface": "береговые узлы",
    "resilience": "устойчивость",
    "transverse_barrier": "поперечная преграда (отрицательная ось)",
}


def navigation_by_link(links, vessel_id: str) -> dict:
    """Monthly screen of every link for a vessel with open-season summaries."""
    scr = nv.screen_river(links, nv.vessel(vessel_id))
    best = np.minimum(scr["status_down"], scr["status_up"])
    d = DAYS[None, :]
    scr["open_lower"] = (d * (best == 0)).sum(axis=1) / DAYS.sum()
    scr["open_upper"] = (d * (best != 2)).sum(axis=1) / DAYS.sum()
    # longest contiguous open run (days), wrapping December -> January
    op = np.concatenate([best == 0, best == 0], axis=1)
    run = np.zeros(best.shape[0])
    longest = np.zeros(best.shape[0])
    dd = np.concatenate([DAYS, DAYS])
    for m in range(24):
        run = np.where(op[:, m], run + dd[m], 0.0)
        longest = np.maximum(longest, run)
    scr["longest_open_days"] = np.minimum(longest, DAYS.sum())
    return scr


def longitudinal(links, scr, month: int, strict: bool = True) -> dict:
    """Navigable components of the river network in ``month`` (both directions open for
    a two-way component), unique navigable length, access from the mouths."""
    ok_d = scr["status_down"][:, month] == 0 if strict else scr["status_down"][:, month] <= 1
    ok_u = scr["status_up"][:, month] == 0 if strict else scr["status_up"][:, month] <= 1
    two_way = ok_d & ok_u
    nodes = np.unique(np.concatenate([links.src, links.dst]))
    idx = {int(c): i for i, c in enumerate(nodes.tolist())}
    a = np.array([idx[int(c)] for c in links.src[two_way].tolist()], dtype=np.int64)
    b = np.array([idx[int(c)] for c in links.dst[two_way].tolist()], dtype=np.int64)
    m = nodes.size
    ncomp, lab = connected_components(
        coo_matrix((np.ones(a.size), (a, b)), shape=(m, m)), directed=False
    )
    length = np.zeros(ncomp)
    if a.size:
        np.add.at(length, lab[a], links.length_m[two_way] / 1000.0)
    sea_comp = set()
    for k in np.nonzero(two_way & np.isin(links.kind, ("river_to_sea", "distributary_to_sea")))[
        0
    ].tolist():
        sea_comp.add(int(lab[idx[int(links.src[k])]]))
    comp_of_link = np.where(two_way, lab[[idx[int(c)] for c in links.src.tolist()]], -1)
    unique_km = float(links.length_m[two_way].sum() / 1000.0)
    return {
        "two_way": two_way,
        "down_only": ok_d & ~ok_u,
        "component_of_link": comp_of_link,
        "component_km": length,
        "components_with_sea": sorted(sea_comp),
        "unique_navigable_km": unique_km,
        "isolated_components": int(
            sum(1 for k in range(ncomp) if length[k] > 0 and k not in sea_comp)
        ),
    }


def interfaces(ctx, topo, links, scr, hab, month: int, radius_km: float | None = None) -> list:
    """River interface candidates (§23) with factors and a status; deduplicated within a
    physical radius; no urban objects."""
    hg = ctx.hg
    radius_km = radius_km or 2.0 * ctx.spacing_km
    st_best = np.minimum(scr["status_down"][:, month], scr["status_up"][:, month])
    nav_cell = np.zeros(ctx.n, dtype=bool)
    nav_cell[links.src[st_best == 0]] = True
    build = hab["buildable_share"] / np.maximum(hab["dry_share"], 1e-12)
    flood = np.nan_to_num(
        np.asarray(ctx.f.get("floodplain_potential", np.zeros(ctx.n)), dtype=np.float64)
    )
    grade = topo.path_grade
    out = []

    def cand(h, role, why):
        bank_ok = bool(grade[h] < np.tan(np.radians(15.0)))
        land_ok = bool(hab["dry_share"][h] > 0)
        b = float(build[h]) if land_ok else 0.0
        status = (
            "candidate" if (bank_ok and b > 0.05) else "weak_candidate" if land_ok else "no_bank"
        )
        out.append(
            {
                "hex": int(h),
                "role": role,
                "why": why,
                "bank_access": bank_ok,
                "buildable_share": b,
                "flood_exposure": float(flood[h]),
                "status": status,
            }
        )

    for r in hg.rivers:
        if r["parent"] < 0 and r.get("mouth_type") in ("delta", "estuary", "simple_mouth"):
            cand(r["mouth_cell"], "river_mouth", r.get("mouth_type"))
        if r["parent"] >= 0:
            cand(r["mouth_cell"], "confluence", f"впадение реки {r['id']}")
        if r.get("mouth_type") == "lake_mouth":
            cand(r["mouth_cell"], "lake_inlet", "впадает в озеро")
        if r.get("head_kind") == "lake_outlet":
            cand(r["head_cell"], "lake_outlet", "вытекает из озера")
    # head of navigation: a navigable link whose upstream neighbour link is not navigable
    up_of = {}
    for k, b in enumerate(links.dst.tolist()):
        up_of.setdefault(b, []).append(k)
    for k in np.nonzero(st_best == 0)[0].tolist():
        ups = up_of.get(int(links.src[k]), [])
        if ups and all(st_best[u] != 0 for u in ups):
            cand(int(links.src[k]), "head_of_navigation", "верхний предел судоходства судна")
    # deduplicate by role within the radius (keep the best bank), greedy on a KD-tree
    from scipy.spatial import cKDTree

    keep = []
    for role in sorted({c["role"] for c in out}):
        cs_ = sorted(
            (c for c in out if c["role"] == role), key=lambda c: (-c["buildable_share"], c["hex"])
        )
        hx = np.array([c["hex"] for c in cs_], dtype=np.int64)
        pts = np.column_stack([ctx.x_km[hx], ctx.y_km[hx]])
        tree = cKDTree(pts)
        taken = np.zeros(len(cs_), dtype=bool)
        for i, c in enumerate(cs_):
            if taken[i]:
                continue
            keep.append(c)
            taken[tree.query_ball_point(pts[i], radius_km)] = True
    for c in keep:
        c["id"] = f"RI-{c['role'][:4]}-{c['hex']:07d}"
    return keep


def portage_candidates(ctx, topo, links, scr, month: int, max_hex_steps: int = 2) -> list:
    """Short land crossings between navigable links of *different* systems within two hex
    steps; a candidate, never a natural water link (§22). Vectorized over the 2-ring."""
    st_best = np.minimum(scr["status_down"][:, month], scr["status_up"][:, month])
    nav = np.nonzero(st_best == 0)[0]
    if nav.size == 0:
        return []
    sys_of = np.asarray(ctx.hg.system_of_cell).ravel()
    cells = np.unique(links.src[nav])
    navmask = np.zeros(ctx.n, dtype=bool)
    navmask[cells] = True
    nbr = np.asarray(ctx.nbr)
    z = np.asarray(ctx.f["elevation_m"], dtype=np.float64)
    ring1 = nbr[cells]  # (m, 6)
    r1 = np.where(ring1 >= 0, ring1, cells[:, None])
    ring2 = nbr[r1.ravel()].reshape(cells.size, 36)
    cand = np.concatenate([ring1, ring2], axis=1)
    steps = np.concatenate([np.ones((cells.size, 6)), 2 * np.ones((cells.size, 36))], axis=1)
    a = np.repeat(cells, cand.shape[1])
    b = cand.ravel()
    st = steps.ravel()
    ok = (b >= 0) & (b != a)
    ok[ok] &= navmask[b[ok]]
    ok[ok] &= (sys_of[a[ok]] >= 0) & (sys_of[b[ok]] >= 0) & (sys_of[a[ok]] != sys_of[b[ok]])
    a, b, st = a[ok], b[ok], st[ok]
    lo, hi = np.minimum(a, b), np.maximum(a, b)
    key = lo * ctx.n + hi
    order = np.lexsort((st, key))
    key, lo, hi, st = key[order], lo[order], hi[order], st[order]
    first = np.ones(key.size, dtype=bool)
    first[1:] = key[1:] != key[:-1]
    out = [
        {
            "id": f"PT-{int(x):07d}-{int(y):07d}",
            "from_hex": int(x),
            "to_hex": int(y),
            "land_km": float(k) * ctx.spacing_km,
            "lift_m": abs(float(z[y] - z[x])),
            "systems": (int(sys_of[x]), int(sys_of[y])),
            "status": "scenario_portage (not a water link)",
        }
        for x, y, k in zip(lo[first].tolist(), hi[first].tolist(), st[first].tolist(), strict=True)
    ]
    out.sort(key=lambda p: (p["land_km"], p["lift_m"], p["id"]))
    return out


def crossings(ctx, topo, links) -> dict:
    """Per link: months in which the arm is fordable on foot (statuses of the ford edges
    only) -> the transverse-barrier share of a river."""
    fords = topo.kind == G.FORD
    li = topo.aux[fords]
    out = np.zeros((links.src.size, 12), dtype=bool)
    prof = G.Profile(land_modes=("foot",))
    for m in range(12):
        _c, st = G.ford_costs(topo, ctx, prof, m, fords)
        ok = st == 0
        np.logical_or.at(out[:, m], li[ok], True)
    return {"fordable_months": out.sum(axis=1), "fordable_by_month": out}


def significance(
    ctx, topo, links, base: dict, scr, lon: dict, era_id: str, ifaces=None, cross=None
) -> list:
    """Passports of the river systems with raw metrics, independent indices (fixed
    references, intervals when unknown) and measurable roles (§26). Vectorized with
    per-system bincounts (no loop over the map)."""
    hg = ctx.hg
    sys_of = np.asarray(hg.system_of_cell).ravel()
    nsys = len(hg.systems)
    area = ctx.hex_area_km2
    hab = base["habitat"]
    water = base["water"]
    crops = base["crops"]
    food = base["food"]
    irr = base["irrigation"]
    flood = np.nan_to_num(
        np.asarray(ctx.f.get("floodplain_potential", np.zeros(ctx.n)), dtype=np.float64)
    )
    weights = next(
        p for p in load("river_navigation_profiles")["era_river_profiles"] if p["era_id"] == era_id
    )["river_composite_weights"]
    hydro = base["hydro"]["turbine"]
    ok = sys_of >= 0
    sid = sys_of[ok]

    def per_sys(v):
        return np.bincount(sid, weights=np.asarray(v, dtype=np.float64)[ok], minlength=nsys)

    dry = hab["dry_share"]
    land_km2 = per_sys(dry * area)
    valley = per_sys(np.clip(flood, 0, 1) * dry * area)
    crop = per_sys(crops["cultivable_km2"] * (crops["best_rainfed_index"] > 0.3))
    wild_v = np.nan_to_num(food["terrestrial_kcal"] + food["freshwater_kcal"])
    wild = per_sys(wild_v)
    wsum = per_sys(np.maximum(dry, 1e-9))
    rel = per_sys(water["reliability_lower"] * np.maximum(dry, 1e-9)) / np.maximum(wsum, 1e-12)
    irr_max = np.zeros(nsys)
    np.maximum.at(irr_max, sid, np.asarray(irr["irrigable_ha"], dtype=np.float64)[ok])
    sys_link = sys_of[links.src]
    lk = sys_link >= 0
    ls = sys_link[lk]
    L = links.length_m[lk]

    def per_link(v):
        return np.bincount(ls, weights=np.asarray(v, dtype=np.float64), minlength=nsys)

    net_km = per_link(L) / 1000.0
    nav_km = per_link(L * lon["two_way"][lk]) / 1000.0
    open_frac = per_link(L * scr["open_lower"][lk]) / np.maximum(per_link(L), 1e-9)
    hyd_w = per_link(hydro["firm_w"][lk])
    in_sea = np.isin(lon["component_of_link"], lon["components_with_sea"]) & (
        lon["component_of_link"] >= 0
    )
    sea = per_link(in_sea[lk].astype(float)) > 0
    has_links = per_link(np.ones(ls.size)) > 0
    if ifaces is not None:
        good = np.zeros(nsys)
        for c in ifaces:
            if c["status"] == "candidate" and sys_of[c["hex"]] >= 0:
                good[sys_of[c["hex"]]] += 1
    if cross is not None:
        unford = per_link(L * (cross["fordable_months"][lk] == 0))
        barrier = 100.0 * unford / np.maximum(per_link(L), 1e-9)
    out = []
    for s_ in hg.systems:
        i = s_["id"]
        if land_km2[i] <= 0 and not has_links[i]:
            continue
        q_out = float(s_.get("outlet_q_m3s") or 0.0)
        idx = {
            "water_support": 100.0 * float(rel[i]) * float(N.norm_log(q_out, 1.0, 1e4)),
            "food_valley": 100.0 * float(N.norm_log(valley[i] + crop[i], 1e3, 1e6)),
            "navigation_local": 100.0 * float(N.norm(nav_km[i], 0.0, 2000.0)) * float(open_frac[i]),
            "navigation_maritime_access": 100.0
            * (1.0 if sea[i] else 0.0)
            * float(N.norm(nav_km[i], 0.0, 500.0)),
            "resource_energy_access": 100.0 * float(N.norm_log(hyd_w[i], 1e5, 1e10)),
            "river_interface": None
            if ifaces is None
            else 100.0 * float(N.norm(good[i], 0.0, 50.0)),
            "resilience": 100.0 * float(rel[i]),
        }
        tb = None if (cross is None or not has_links[i]) else float(barrier[i])
        out.append(
            {
                "system_id": i,
                "terminal": s_["terminal"],
                "partial": bool(s_.get("partial")),
                "trunk_river": s_.get("trunk_river"),
                "area_land_km2": float(land_km2[i]),
                "outlet_q_m3s": q_out,
                "network_km": float(net_km[i]),
                "navigable_km": float(nav_km[i]),
                "sea_access": bool(sea[i]),
                "open_fraction": float(open_frac[i]),
                "valley_km2": float(valley[i]),
                "crop_suitable_km2": float(crop[i]),
                "irrigable_ha_local_max": float(irr_max[i]),
                "wild_kcal_yr": float(wild[i]),
                "hydro_firm_w": float(hyd_w[i]),
                "water_reliability": float(rel[i]),
                "indices": idx,
                "transverse_barrier": tb,
                "scope": "regional_incomplete" if s_.get("partial") else "basin_complete",
            }
        )
    for rec in out:
        known = {k: v / 100.0 for k, v in rec["indices"].items() if v is not None}
        f = {k: (known.get(k)) for k in weights}
        rec["composite"] = N.combine(weights, f, 0.0)
        rec["roles"] = _roles(rec)
    return out


def _roles(rec) -> list:
    r = []
    idx = rec["indices"]
    if idx["food_valley"] >= 50:
        r.append("agrarian_valley")
    if idx["navigation_local"] >= 40 and rec["navigable_km"] >= 500:
        r.append("inland_transport")
    if rec["sea_access"] and idx["navigation_maritime_access"] >= 30:
        r.append("sea_outlet")
    if rec["open_fraction"] < 0.6 and rec["navigable_km"] > 0:
        r.append("seasonally_isolated")
    if idx["resource_energy_access"] >= 60:
        r.append("energy_cascade")
    if rec.get("transverse_barrier") is not None and rec["transverse_barrier"] >= 50:
        r.append("water_barrier")
    if rec["terminal"] in ("closed_lake", "inland_sink", "lake") and idx["water_support"] >= 30:
        r.append("oasis_artery")
    return r


def days_open(states) -> float:
    return float(sum(d for d, s in zip(DAYS.tolist(), states, strict=True) if s))
