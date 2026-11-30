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
    rows = [nv.season_summary(best[i]) for i in range(best.shape[0])]
    scr["open_lower"] = np.array([r["open_lower"] for r in rows])
    scr["open_upper"] = np.array([r["open_upper"] for r in rows])
    scr["longest_open_days"] = np.array([r["longest_open_days"] for r in rows])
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
    flood = np.asarray(ctx.f.get("floodplain_potential", np.zeros(ctx.n)), dtype=np.float64)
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
    # deduplicate by role within the radius (keep the best bank)
    keep = []
    for c in sorted(out, key=lambda c: (c["role"], -c["buildable_share"], c["hex"])):
        if any(
            k["role"] == c["role"]
            and np.hypot(
                ctx.x_km[k["hex"]] - ctx.x_km[c["hex"]], ctx.y_km[k["hex"]] - ctx.y_km[c["hex"]]
            )
            < radius_km
            for k in keep
        ):
            continue
        keep.append(c)
    for c in keep:
        c["id"] = f"RI-{c['role'][:4]}-{c['hex']:07d}"
    return keep


def portage_candidates(ctx, topo, links, scr, month: int, max_hex_steps: int = 2) -> list:
    """Short land crossings between navigable links of *different* systems (or around a
    blocked link of the same river); a candidate, never a natural water link (§22)."""
    st_best = np.minimum(scr["status_down"][:, month], scr["status_up"][:, month])
    nav = np.nonzero(st_best == 0)[0]
    if nav.size == 0:
        return []
    sys_of = np.asarray(ctx.hg.system_of_cell).ravel()
    cells = np.unique(links.src[nav])
    navset = set(cells.tolist())
    nbr = np.asarray(ctx.nbr)
    z = np.asarray(ctx.f["elevation_m"], dtype=np.float64)
    out = []
    seen = set()
    for c in cells.tolist():
        frontier = {c}
        dist = {c: 0}
        for step in range(1, max_hex_steps + 1):
            nxt = set()
            for v in frontier:
                for w in nbr[v].tolist():
                    if w >= 0 and w not in dist:
                        dist[w] = step
                        nxt.add(w)
            frontier = nxt
        for w, dsteps in dist.items():
            if (
                w in navset
                and w != c
                and sys_of[w] != sys_of[c]
                and sys_of[w] >= 0
                and sys_of[c] >= 0
            ):
                key = (min(c, w), max(c, w))
                if key in seen:
                    continue
                seen.add(key)
                lift = abs(float(z[w] - z[c]))
                out.append(
                    {
                        "id": f"PT-{key[0]:07d}-{key[1]:07d}",
                        "from_hex": key[0],
                        "to_hex": key[1],
                        "land_km": dsteps * ctx.spacing_km,
                        "lift_m": lift,
                        "systems": (int(sys_of[key[0]]), int(sys_of[key[1]])),
                        "status": "scenario_portage (not a water link)",
                    }
                )
    out.sort(key=lambda p: (p["land_km"], p["lift_m"], p["id"]))
    return out


def crossings(ctx, topo, links, month_table: dict) -> dict:
    """Per link: months in which the arm is fordable on foot (from the graph statuses of
    the ford edges) -> the transverse-barrier share of a river."""
    fords = topo.kind == G.FORD
    li = topo.aux[fords]
    out = np.zeros((links.src.size, 12), dtype=bool)
    for m, st in month_table.items():
        ok = st[fords] == 0
        np.logical_or.at(out[:, m], li[ok], True)
    return {"fordable_months": out.sum(axis=1), "fordable_by_month": out}


def significance(
    ctx, topo, links, base: dict, scr, lon: dict, era_id: str, ifaces=None, cross=None
) -> list:
    """Passports of the river systems with raw metrics, independent indices (fixed
    references, intervals when unknown) and measurable roles (§26)."""
    hg = ctx.hg
    sys_of = np.asarray(hg.system_of_cell).ravel()
    area = ctx.hex_area_km2
    hab = base["habitat"]
    water = base["water"]
    crops = base["crops"]
    food = base["food"]
    irr = base["irrigation"]
    flood = np.asarray(ctx.f.get("floodplain_potential", np.zeros(ctx.n)), dtype=np.float64)
    weights = next(
        p for p in load("river_navigation_profiles")["era_river_profiles"] if p["era_id"] == era_id
    )["river_composite_weights"]
    hydro = base["hydro"]["turbine"]
    sys_link = sys_of[links.src]
    out = []
    for s in hg.systems:
        sid = s["id"]
        m = sys_of == sid
        if not m.any():
            continue
        lm = sys_link == sid
        land_km2 = float((hab["dry_share"][m] * area).sum())
        q_out = float(s.get("outlet_q_m3s") or 0.0)
        nav_km = float(links.length_m[lm & lon["two_way"]].sum() / 1000.0)
        net_km = float(links.length_m[lm].sum() / 1000.0)
        sea = bool(np.isin(lon["component_of_link"][lm], lon["components_with_sea"]).any())
        open_frac = (
            float(np.average(scr["open_lower"][lm], weights=links.length_m[lm]))
            if lm.any()
            else 0.0
        )
        valley = float((np.clip(flood[m], 0, 1) * hab["dry_share"][m] * area).sum())
        crop = float((crops["cultivable_km2"][m] * (crops["best_rainfed_index"][m] > 0.3)).sum())
        irr_ha = float(irr["irrigable_ha"][m].max()) if m.any() else 0.0
        wild = float((food["terrestrial_kcal"][m] + food["freshwater_kcal"][m]).sum())
        hyd_w = float(hydro["firm_w"][lm].sum())
        rel = float(
            np.average(water["reliability_lower"][m], weights=np.maximum(hab["dry_share"][m], 1e-9))
        )
        if ifaces is not None:
            good = sum(1 for c in ifaces if c["status"] == "candidate" and sys_of[c["hex"]] == sid)
            f_if = float(N.norm(good, 0.0, 10.0))
        else:
            f_if = None
        if cross is not None and lm.any():
            unford = links.length_m[lm] * (cross["fordable_months"][lm] == 0)
            barrier = 100.0 * float(unford.sum() / links.length_m[lm].sum())
        else:
            barrier = None
        idx = {
            "water_support": 100.0 * rel * float(N.norm_log(q_out, 1.0, 1e4)),
            "food_valley": 100.0 * float(N.norm(valley + crop, 0.0, 2e5)),
            "navigation_local": 100.0 * float(N.norm(nav_km, 0.0, 2000.0)) * open_frac,
            "navigation_maritime_access": 100.0
            * (1.0 if sea else 0.0)
            * float(N.norm(nav_km, 0.0, 500.0)),
            "resource_energy_access": 100.0 * float(N.norm_log(hyd_w, 1e5, 1e10)),
            "river_interface": None if f_if is None else 100.0 * f_if,
            "resilience": 100.0 * rel,
        }
        out.append(
            {
                "system_id": sid,
                "terminal": s["terminal"],
                "partial": bool(s.get("partial")),
                "trunk_river": s.get("trunk_river"),
                "area_land_km2": land_km2,
                "outlet_q_m3s": q_out,
                "network_km": net_km,
                "navigable_km": nav_km,
                "sea_access": sea,
                "open_fraction": open_frac,
                "valley_km2": valley,
                "crop_suitable_km2": crop,
                "irrigable_ha_local_max": irr_ha,
                "wild_kcal_yr": wild,
                "hydro_firm_w": hyd_w,
                "water_reliability": rel,
                "indices": idx,
                "transverse_barrier": barrier,
                "scope": "regional_incomplete" if s.get("partial") else "basin_complete",
            }
        )
    # composite with an unknown river_interface axis -> interval (N40)
    for rec in out:
        known = {k: v / 100.0 for k, v in rec["indices"].items() if v is not None}
        f = {k: (known.get(k)) for k in weights}
        res = N.combine(weights, f, 0.0)
        rec["composite"] = res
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
