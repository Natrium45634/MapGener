"""Source-to-sink placers (§9, R05): parent ore -> weathering / erosion -> transport along the
directed drainage graph -> hydraulic trapping -> placer horizon (or dispersal, coast, export).

Only mass that left a parent body (the ledger's ``mobile:*`` accounts) can travel; without a
source there is no placer (S10, T42). Every step is a ledger transfer: what is trapped in a
reach becomes a placer lot (above a minimum) or a dispersed sub-economic store, what reaches
the sea is a coastal placer (where waves sort it) or exported; nothing is created and the
5.2 gap (deposited mass booked nowhere) is closed.
"""

from __future__ import annotations

import math

import numpy as np

from .bodies import make_body
from .plan import PLACER_COMMODITIES, stable_id, stable_u

#: density g/cm³ and survivability of the travelling grains [К]: trap efficiency grows with
#: the density contrast to quartz (2.65), abrasion loss per 100 km for soft minerals
GRAIN = {"Au": (19.3, 0.0), "Pt": (21.0, 0.0), "Pd": (12.0, 0.0), "Sn": (6.9, 0.02),
         "W": (7.3, 0.05), "diamond": (3.52, 0.0), "corundum": (4.0, 0.01),
         "garnet": (4.0, 0.08), "Ti": (4.7, 0.02), "Zr": (4.6, 0.01), "Ce": (5.1, 0.03),
         "La": (5.1, 0.03), "Nd": (5.1, 0.03)}  # fmt: skip
#: weathering-profile models: their metals are not carried by resistant heavy grains
NO_HEAVY_MINERAL_SOURCES = {"REE_CLAY", "NI_LATERITE", "BAUXITE", "KAOLIN", "VERMICULITE"}
#: minimum contained mass (t) of a placer lot [К]; less stays a dispersed store. 1.27: the
#: smallest placers of the commodity in the grade-tonnage compilations (5 t of Ti or Ce in a
#: river reach is not a deposit; with the Earth-calibrated sources the 5 t floor made one
#: placer lot per hex downstream of every source, 18 800 on world #21; gold placers of
#: 0.05-0.5 t were 10 000 of them)
MIN_LOT_T = {"Au": 0.5, "Pt": 0.3, "Pd": 0.3, "diamond": 2e-4, "corundum": 0.5,
             "Sn": 300.0, "W": 500.0, "Ti": 1.0e4, "Zr": 1.0e3, "Ce": 200.0, "La": 100.0,
             "Nd": 100.0, "garnet": 1.0e3}  # fmt: skip

#: Heavy minerals of ordinary crust (MIN-33): ilmenite / rutile (Ti), zircon (Zr) and
#: monazite (Ce, La, Nd) are accessory minerals of most granites, gneisses and basalts. The
#: erosion of any land releases them, and rivers and waves concentrate them into the coastal
#: heavy-mineral sands that hold most of the world's Ti, Zr and a share of its REE (Richards
#: Bay, Western Australia, Kerala). Element mass per tonne of eroded rock in liberated
#: sand-sized resistant grains [К]: ilmenite ~0.15 %, zircon ~0.012 %, monazite ~0.005 %.
BACKGROUND_HM = {"Ti": 5e-4, "Zr": 6e-5, "Ce": 1.5e-5, "La": 7e-6, "Nd": 6e-6}
#: only the surface layer of the last erosion cycle feeds today's beaches, m [К]
BACKGROUND_REWORKED_M = 30.0
#: highest element grade of a heavy-mineral sand lot (≈ 5–10 % heavy minerals) [К]
BACKGROUND_MAX_GRADE = {"Ti": 0.02, "Zr": 0.004, "Ce": 6e-4, "La": 3e-4, "Nd": 2.5e-4}
#: share of the river mouths whose beaches become heavy-mineral sand deposits, and the cap
#: of their number per world [К]: wave sorting builds deposits on a few coasts of large
#: supply, not at every mouth
BACKGROUND_SHARE = 0.01
BACKGROUND_MAX_DEPOSITS = 30
#: smallest coastal lot of the crustal background, t of element [К]
BACKGROUND_MIN_LOT_T = {"Ti": 2e5, "Zr": 2e4, "Ce": 2e3, "La": 1e3, "Nd": 1e3}


def trap_efficiency(density: float, slope_m_km: float, lake: bool) -> float:
    """η in [0, 1): denser grains settle more, a flattening reach traps more (deceleration),
    a lake traps everything that reaches it."""
    if lake:
        return 1.0
    contrast = max(density - 2.65, 0.0) / (19.3 - 2.65)
    decel = 1.0 / (1.0 + slope_m_km / 2.0)
    return min(0.6, 0.02 + 0.35 * contrast * decel + 0.05 * decel)


def route_placers(plan, ctx, receiver: np.ndarray, slope_m_km: np.ndarray, river: np.ndarray,
                  lake: np.ndarray, coast: np.ndarray, layout,
                  ice_m: np.ndarray | None = None) -> dict:  # fmt: skip
    """Route every mobile account of a placer commodity; adds placer systems / lots to the plan
    and returns a per-commodity balance report."""
    led = plan.ledger
    n = ctx.n
    order = np.argsort(-ctx.surface_m, kind="stable")  # receivers are lower: upstream first
    report = {}
    sys_model = {s["system_id"]: s["model_id"] for s in plan.systems}
    for rec in plan.eroded:
        sys_model[rec["system_id"]] = rec.get("model_id")
    lot_sys = {lot["lot_id"]: lot["system_id"] for lot in plan.lots}

    def model_of(owner: str):
        key = owner[len("mobile:") :]
        return sys_model.get(lot_sys.get(key, key))

    # MIN-25: elements held in clays or weathering products (ion-adsorbed REE, Ni in
    # garnierite, Al in gibbsite) have no heavy-mineral carrier: they leave in solution or
    # as fine suspended sediment, dispersed; they are reported, never turned into placers
    dispersed: dict = {}
    for (o, b), v in led.balances.items():
        if not o.startswith("mobile:") or v <= 0:
            continue
        if b not in PLACER_COMMODITIES or model_of(o) in NO_HEAVY_MINERAL_SOURCES:
            dispersed[b] = dispersed.get(b, 0.0) + float(v)
    plan.report["dispersed_mobile_t"] = dict(sorted(dispersed.items()))
    mobiles = sorted(
        (o, b) for (o, b), v in led.balances.items()
        if o.startswith("mobile:") and b in PLACER_COMMODITIES and v > 0
        and model_of(o) not in NO_HEAVY_MINERAL_SOURCES
    )  # fmt: skip
    if not mobiles:
        _route_background(plan, ctx, receiver, slope_m_km, river, lake, coast, layout, order, ice_m)
        plan.report["placers"] = report
        return report
    sys_hex = {s["system_id"]: s["hex"] for s in plan.systems}
    for rec in plan.eroded:
        sys_hex[rec["system_id"]] = rec["hex"]
    for com in sorted({b for _o, b in mobiles}):
        dens, abr = GRAIN.get(com, (4.0, 0.02))
        src = np.zeros(n)
        parents: dict = {}
        transit = f"transit:{com}"
        for owner, b in mobiles:
            if b != com:
                continue
            key = owner.split(":", 1)[1]
            sid = lot_sys.get(key, key)
            h = sys_hex.get(sid)
            if h is None:
                continue
            m = led.balance(owner, com)
            led.transfer(f"route/{owner}/{com}", owner, transit, com, m)
            src[h] += m
            parents.setdefault(int(h), set()).add(sid)
        flux = src.copy()
        dep = np.zeros(n)
        coastal = np.zeros(n)
        lost = 0.0
        exported = 0.0
        mix = {int(h): set(v) for h, v in parents.items()}
        for i in order:
            f = flux[i]
            if f <= 0:
                continue
            if ctx.ocean[i]:
                continue  # handled where the river enters the sea
            eta = trap_efficiency(dens, float(slope_m_km[i]), bool(lake[i]))
            if not river[i] and not lake[i]:
                eta *= 0.3  # slopes and colluvium: little sorting
            d = eta * f
            dep[i] += d
            rest = f - d
            ab = rest * min(abr * ctx.spacing_km / 100.0, 1.0)
            lost += ab
            rest -= ab
            r = int(receiver[i])
            if r < 0 or r >= n or ctx.ocean[r]:
                # river mouth: wave sorting keeps part on the coast, the rest goes offshore
                if coast[i] or (0 <= r < n and ctx.ocean[r]):
                    c = 0.4 * rest
                    coastal[i] += c
                    exported += rest - c
                else:
                    exported += rest  # leaves the map across its edge
                continue
            flux[r] += rest
            if i in mix:
                mix.setdefault(r, set()).update(mix[i])
        _book(plan, ctx, com, dep, coastal, mix, layout, "PLACER_RIVER", "alluvial")
        _book(plan, ctx, com, coastal, None, mix, layout, "PLACER_COAST", "coastal")
        if lost > 0:
            led.remove(f"abrasion/{com}", transit, com, min(lost, led.balance(transit, com)))
        left = led.balance(transit, com)
        if left > 0:
            led.remove(f"export/{com}", transit, com, left, "exported")
        report[com] = {"released_t": float(src.sum()), "deposited_t": float(dep.sum()),
                       "coastal_t": float(coastal.sum()), "abraded_t": float(lost),
                       "exported_t": float(left)}  # fmt: skip
    _route_background(plan, ctx, receiver, slope_m_km, river, lake, coast, layout, order, ice_m)
    plan.report["placers"] = report
    plan.report["ledger"] = led.validate()
    return report


def _route_background(
    plan, ctx, receiver, slope_m_km, river, lake, coast, layout, order, ice_m=None
):
    """Heavy minerals of the ordinary eroded crust (``BACKGROUND_HM``) to the coast: what
    the rivers trap stays dispersed in the alluvium (sub-economic), what reaches a river
    mouth is wave-sorted into beach sand. Only the beaches of the largest supply become
    heavy-mineral sand deposits (``BACKGROUND_SHARE`` of the mouths, at most
    ``BACKGROUND_MAX_DEPOSITS``; one deposit holds a lot of every element), with the grade
    capped at ``BACKGROUND_MAX_GRADE``; the rest stays dispersed in the coastal sands.
    Every tonne is a ledger account opened as «generated»."""
    led = plan.ledger
    n = ctx.n
    land = ~np.asarray(ctx.ocean, bool)
    reworked = np.where(land, np.minimum(ctx.erosion_total_m, BACKGROUND_REWORKED_M), 0.0)
    rock_t = reworked * layout.hex_area_km2 * 1e6 * 2.65  # t of eroded rock per hex
    routed = {}
    for com, content in BACKGROUND_HM.items():
        src = rock_t * content
        total = float(src.sum())
        if total <= 0:
            continue
        dens, abr = GRAIN.get(com, (4.0, 0.02))
        flux = src.copy()
        coastal = np.zeros(n)
        trapped = lost = 0.0
        for i in order:
            f = flux[i]
            if f <= 0 or ctx.ocean[i]:
                continue
            eta = trap_efficiency(dens, float(slope_m_km[i]), bool(lake[i]))
            if not river[i] and not lake[i]:
                eta *= 0.3
            trapped += eta * f
            rest = f - eta * f
            ab = rest * min(abr * ctx.spacing_km / 100.0, 1.0)
            lost += ab
            rest -= ab
            r = int(receiver[i])
            if r < 0 or r >= n or ctx.ocean[r]:
                if coast[i] or (0 <= r < n and ctx.ocean[r]):
                    coastal[i] += 0.4 * rest
                continue
            flux[r] += rest
        routed[com] = (total, coastal, trapped, lost)
    if not routed:
        return
    # the deposits: the beaches of the largest supply of the most abundant element; a beach
    # under an ice sheet is not an active beach (TG2-MIN-12)
    lead = routed.get("Ti", next(iter(routed.values())))[1]
    open_beach = lead > 0
    if ice_m is not None:
        open_beach &= np.asarray(ice_m, float).ravel() <= 1.0
    mouths = np.flatnonzero(open_beach)
    k = int(min(BACKGROUND_MAX_DEPOSITS, max(1, round(BACKGROUND_SHARE * mouths.size))))
    chosen = mouths[np.argsort(-lead[mouths], kind="stable")[:k]] if mouths.size else mouths
    sel = np.zeros(n, bool)
    sel[chosen] = True
    rep = plan.report.setdefault("placers_background", {})
    for com, (total, coastal, trapped, lost) in routed.items():
        transit = f"transit_bg:{com}"
        led.open(f"bg-open/{com}", transit, com, total, "generated")
        if trapped > 0:
            led.transfer(f"bg-alluvium/{com}", transit, "dispersed:PLACER_RIVER", com,
                         min(trapped, led.balance(transit, com)))  # fmt: skip
        if lost > 0:
            led.remove(f"bg-abrasion/{com}", transit, com, min(lost, led.balance(transit, com)))
        beach = float(coastal[~sel].sum())
        if beach > 0:
            led.transfer(f"bg-beach/{com}", transit, "dispersed:PLACER_COAST", com,
                         min(beach, led.balance(transit, com)))  # fmt: skip
        rep[com] = {"released_t": total, "alluvium_dispersed_t": float(trapped),
                    "coastal_t": float(coastal.sum()), "beach_dispersed_t": beach,
                    "abraded_t": float(lost)}  # fmt: skip
    booked = _book_heavy_sands(plan, ctx, chosen, routed, layout)
    for com, (_total, _coastal, _trapped, _lost) in routed.items():
        transit = f"transit_bg:{com}"
        left = led.balance(transit, com)
        if left > 0:
            led.remove(f"bg-export/{com}", transit, com, left, "exported")
        rep[com].update({"lots": booked["lots"], "booked_t": booked["booked"].get(com, 0.0),
                         "deposit_dispersed_t": booked["dispersed"].get(com, 0.0),
                         "exported_t": float(left)})  # fmt: skip
    plan.report["placers_background_sampling"] = {
        "candidate_beaches": int(mouths.size),
        "ice_covered_excluded": int(((lead > 0) & ~open_beach).sum()),
        "deposits": int(chosen.size),
        "share": BACKGROUND_SHARE, "cap": BACKGROUND_MAX_DEPOSITS,
        "cap_reached": bool(chosen.size == BACKGROUND_MAX_DEPOSITS
                            and BACKGROUND_SHARE * mouths.size > BACKGROUND_MAX_DEPOSITS),
        "semantics": "the deposits are physical sand bodies; the rest of the beach heavy "
                     "minerals stays dispersed in the coastal sands (dispersed:PLACER_COAST)",
    }  # fmt: skip


#: geometry of a heavy-mineral beach sand body [К]: strand length (fraction of the hex
#: spacing), width across the beach and barrier (m), thickness (m); and the degree of wave
#: sorting, which sets the grade relative to ``BACKGROUND_MAX_GRADE``
HEAVY_SAND_LENGTH = (0.15, 0.9)
HEAVY_SAND_WIDTH_M = (150.0, 900.0)
HEAVY_SAND_THICK_M = (1.0, 8.0)
HEAVY_SAND_SORTING = (0.25, 1.0)
SAND_DENSITY_KG_M3 = 1900.0


def _book_heavy_sands(plan, ctx, chosen, routed, layout) -> dict:
    """One heavy-mineral sand body per selected beach (TG2-MIN-05): one sand mass with a
    grade of every element (ilmenite, zircon, monazite travel together), its own strand
    length, width, thickness and degree of sorting. The grade of each element is its supply
    over the sand mass, capped by the sorting-scaled maximum; the excess stays dispersed."""
    led = plan.ledger
    lots = 0
    booked: dict = {}
    dispersed: dict = {}
    for i in (int(h) for h in chosen):
        sid = stable_id("D", ctx.seed, "PLACER_COAST", "heavy_sand", i)
        lot_id = f"{sid}-B0-L0"

        def u(tag):
            return stable_u(ctx.seed, sid, tag)  # noqa: B023

        length = ctx.spacing_km * 1000.0 * (HEAVY_SAND_LENGTH[0]
                                             + u("len") * (HEAVY_SAND_LENGTH[1]
                                                           - HEAVY_SAND_LENGTH[0]))  # fmt: skip
        width = HEAVY_SAND_WIDTH_M[0] + u("wid") * (HEAVY_SAND_WIDTH_M[1] - HEAVY_SAND_WIDTH_M[0])
        thick = HEAVY_SAND_THICK_M[0] * (HEAVY_SAND_THICK_M[1] / HEAVY_SAND_THICK_M[0]) ** u("th")
        sorting = HEAVY_SAND_SORTING[0] + u("sort") * (HEAVY_SAND_SORTING[1]
                                                        - HEAVY_SAND_SORTING[0])  # fmt: skip
        x, y = float(ctx.x_km[i] * 1000.0), float(ctx.y_km[i] * 1000.0)
        body = make_body("placer", f"{sid}-B0", sid, (x, y, float(ctx.surface_m[i])),
                         strike_deg=360.0 * u("strike"), dip_deg=0.0,
                         params={"length_m": length, "down_dip_m": width,
                                 "true_thickness_m": thick})  # fmt: skip
        vol = body.analytic_volume()
        rock_t = vol * SAND_DENSITY_KG_M3 / 1000.0
        grades, typed, contained = {}, {}, {}
        for com, (_t, coastal, _tr, _l) in routed.items():
            transit = f"transit_bg:{com}"
            supply = min(float(coastal[i]), led.balance(transit, com))
            m = min(supply, BACKGROUND_MAX_GRADE[com] * sorting * rock_t)
            if m < BACKGROUND_MIN_LOT_T[com] * (rock_t / 2.28e7):
                m = 0.0  # too lean in this element: all of it stays dispersed
            if supply - m > 0:
                d = supply - m
                led.transfer(f"disperse/crust_background/{sid}/{com}", transit,
                             "dispersed:PLACER_COAST", com, d)  # fmt: skip
                dispersed[com] = dispersed.get(com, 0.0) + d
            if m <= 0:
                continue
            led.transfer(f"trap/{lot_id}/{com}", transit, lot_id, com, m)
            booked[com] = booked.get(com, 0.0) + m
            contained[com] = m
            grades[com] = m / rock_t
            typed[com] = {"value": m * 1e6 / vol, "unit": "g_per_m3"}
        if not contained:
            continue
        lots += 1
        plan.bodies[body.body_id] = body
        principal = sorted(contained, key=lambda c: -contained[c])
        plan.lots.append({"lot_id": lot_id, "system_id": sid, "body_id": body.body_id,
                          "model_id": "PLACER_COAST", "volume_m3": vol,
                          "dry_bulk_density_kg_m3": SAND_DENSITY_KG_M3, "rock_t": rock_t,
                          "grades": grades, "typed_grades": typed, "contained": contained,
                          "net_pay_thickness_m": thick, "source_mix": ["crust_background"],
                          "sediment_body_id": body.body_id, "gem": {}, "eroded_m3": 0.0,
                          "unit_basis": "dry_sediment", "balance_owner_id": lot_id,
                          "quality": {"placer_kind": "coastal", "wave_sorting": sorting},
                          "calibration_status": "provisional"})  # fmt: skip
        plan.systems.append({"system_id": sid, "province_id": "drainage:crust_background",
                             "model_id": "PLACER_COAST",
                             "title": "россыпь тяжёлых минералов (пляж)",
                             "event_id": "erosion_v4", "age_ma": 0.01,
                             "provenance": "routed_from_eroded_crust",
                             "formation_depth_m": 0.0, "depth_top_m": 0.0, "exposed": True,
                             "hex": i, "x_m": x, "y_m": y, "morphology": "placer",
                             "strike_deg": float(body.strike_deg), "dip_deg": 0.0,
                             "strike_source": "shoreline", "host": "beach sand",
                             "principal": principal, "body_ids": [body.body_id],
                             "volume_m3": vol, "rock_t": rock_t,
                             "source_mix": ["crust_background"],
                             "calibration_status": "provisional",
                             "discovery_state": "undiscovered",
                             "surface_occurrence": True})  # fmt: skip
    return {"lots": lots, "booked": booked, "dispersed": dispersed}


def _book(
    plan,
    ctx,
    com,
    dep,
    also,
    mix,
    layout,
    model_id,
    kind,
    min_t=None,
    max_grade=None,
    source=None,
    transit=None,
) -> int:
    """Deposits above the minimum become placer lots (with source mix), the rest a dispersed
    store; both are ledger transfers out of the transit account. ``max_grade`` caps the
    element grade of a lot (the excess is dispersed); ``source`` names a source without
    parent bodies (the crustal background). Returns the number of lots."""
    led = plan.ledger
    transit = f"transit:{com}" if transit is None else transit
    min_t = MIN_LOT_T.get(com, 5.0) if min_t is None else min_t
    dispersed = 0.0
    made = 0
    for i in np.nonzero(dep > 0)[0]:
        m = float(dep[i])
        if m < min_t:
            dispersed += m
            continue
        sid = stable_id("D", ctx.seed, model_id, com, int(i), *([source] if source else []))
        lot_id = f"{sid}-B0-L0"
        x, y = float(ctx.x_km[i] * 1000.0), float(ctx.y_km[i] * 1000.0)
        length = 0.8 * ctx.spacing_km * 1000.0
        width = 300.0 if kind == "alluvial" else 400.0
        pay = 1.5
        body = make_body("placer", f"{sid}-B0", sid, (x, y, float(ctx.surface_m[i])),
                         strike_deg=0.0, dip_deg=0.0,
                         params={"length_m": length, "down_dip_m": width,
                                 "true_thickness_m": pay})  # fmt: skip
        vol = body.analytic_volume()
        rho = 1900.0
        rock_t = vol * rho / 1000.0
        if max_grade is not None and m > max_grade * rock_t:
            dispersed += m - max_grade * rock_t
            m = max_grade * rock_t
        m = min(m, led.balance(transit, com))
        made += 1
        smix = sorted(mix.get(int(i), [])) if source is None else [source]
        led.transfer(f"trap/{lot_id}/{com}", transit, lot_id, com, m)
        plan.bodies[body.body_id] = body
        grade_g_m3 = m * 1e6 / vol
        plan.lots.append({"lot_id": lot_id, "system_id": sid, "body_id": body.body_id,
                          "model_id": model_id, "volume_m3": vol, "dry_bulk_density_kg_m3": rho,
                          "rock_t": rock_t, "grades": {com: m / rock_t},
                          "typed_grades": {com: {"value": grade_g_m3, "unit": "g_per_m3"}},
                          "contained": {com: m}, "net_pay_thickness_m": pay,
                          "source_mix": smix, "gem": {},
                          "eroded_m3": 0.0, "unit_basis": "dry_sediment",
                          "balance_owner_id": lot_id, "quality": {"placer_kind": kind},
                          "calibration_status": "provisional"})  # fmt: skip
        plan.systems.append({"system_id": sid, "province_id": f"drainage:{com}",
                             "model_id": model_id, "title": f"россыпь ({kind})",
                             "event_id": "erosion_v4", "age_ma": 0.01,
                             "provenance": "routed_from_eroded_bodies" if source is None
                             else "routed_from_eroded_crust",
                             "formation_depth_m": 0.0, "depth_top_m": 0.0, "exposed": True,
                             "hex": int(i), "x_m": x, "y_m": y, "morphology": "placer",
                             "strike_deg": 0.0, "dip_deg": 0.0, "strike_source": "drainage",
                             "host": "alluvium" if kind == "alluvial" else "beach sand",
                             "principal": [com], "body_ids": [body.body_id], "volume_m3": vol,
                             "rock_t": rock_t, "source_mix": smix,
                             "calibration_status": "provisional",
                             "discovery_state": "undiscovered",
                             "surface_occurrence": True})  # fmt: skip
    if dispersed > 0:
        d = min(dispersed, led.balance(transit, com))
        tag = "" if source is None else f"{source}/"
        led.transfer(f"disperse/{tag}{model_id}/{com}", transit, f"dispersed:{model_id}", com, d)
    return made


def placer_sanity(plan) -> dict:
    """Every placer lot names its parents; with no parent body there is no placer."""
    placer = ("PLACER_RIVER", "PLACER_COAST")
    bad = [lot["lot_id"] for lot in plan.lots
           if lot["model_id"] in placer and not lot.get("source_mix")]  # fmt: skip
    return {"without_source": bad, "ok": not bad}


def paleochannel(seed: str, origin_m, azimuth_deg: float, length_m: float, width_m: float,
                 pay_m: float, burial_m: float, surface_m: float):  # fmt: skip
    """A buried placer of an archived channel (T44): its course comes from the old event, not
    from the present D6 drainage."""
    sid = stable_id("D", seed, "PALEOPLACER", *[round(v) for v in origin_m], round(azimuth_deg))
    return make_body("paleoplacer", f"{sid}-B0", sid,
                     (origin_m[0], origin_m[1], surface_m - burial_m),
                     strike_deg=azimuth_deg, dip_deg=0.0,
                     params={"length_m": length_m, "down_dip_m": width_m,
                             "true_thickness_m": pay_m})  # fmt: skip


def grade_g_per_m3(contained_t: float, volume_m3: float) -> float:
    return contained_t * 1e6 / volume_m3 if volume_m3 > 0 else math.nan
