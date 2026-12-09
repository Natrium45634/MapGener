"""The world plan of TZ 5.5.1 (§§3–8, 10): provinces -> counts -> systems -> bodies -> lots.

USGS three-part logic: permissive tracts from the hard gates, a Poisson count per stable
province (one draw, the key is the province's physical centroid, not its hex count), and
type-specific grade–tonnage priors (provisional). Sizes are mass-conditioned (the geometry
is solved from the sampled mass and shape ratios), orientation follows the structural grain
of the relief where it exists, present depth = formation depth − exhumation; a part lifted
above the surface is cut off and its mass goes to the ledger as eroded (the placers draw on
it). Every lot has a balance owner and comes from an explicit province source reservoir.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field

import numpy as np
from scipy import ndimage

from . import ALGORITHM_VERSION
from .bodies import PRIMITIVE, make_body, solve_grade_field
from .catalog import load
from .gates import PALEO_TRACT_RULES, RULES, evaluate
from .ledger import ResourceLedger
from .morphology import geometry_for_mass
from .priors import FLUID_MODELS, PRIORS
from .units import GRADE_UNITS, gem_rough_ct, to_internal

#: byproducts carried by a host mineral: byproduct -> (host commodity, mass ratio to host)
#: [К]; only where the host is present in the lot (T10)
BYPRODUCTS = {
    "Ga": ("Al", 5e-5 / 0.24),  # in gibbsite / boehmite of bauxite
    "Re": ("Mo", 3e-4),  # in molybdenite
    "In": ("Zn", 2e-4),  # in sphalerite
    "Ge": ("Zn", 1e-4),
    "Se": ("Cu", 5e-4),
    "Te": ("Cu", 1e-4),
    "Hf": ("Zr", 0.02),  # in zircon
}
#: resistant, dense commodities released to placers when a body erodes
PLACER_COMMODITIES = ("Au", "Pt", "Pd", "Sn", "diamond", "corundum", "Ti", "Zr", "garnet",
                      "W", "Ce", "La", "Nd")  # fmt: skip
#: anchor probability per eligible volcanic system [К]; PORPHYRY 0.12 -> 0.32 in 1.27 (Earth
#: calibration: about half of the known porphyries are at live arcs, see gates.LAM_CALIBRATED)
OBJECT_P = {"PORPHYRY": 0.32, "EPITHERMAL": 0.12, "VOLCANIC_GLASS": 0.1, "GEOTHERMAL": 0.25,
            "SMS": 0.15}  # fmt: skip


def stable_u(*key) -> float:
    """A uniform in [0, 1) from a canonical length-prefixed key (BLAKE2b), no global RNG."""
    h = hashlib.blake2b(digest_size=8)
    for k in key:
        b = str(k).encode("utf-8")
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
    return int.from_bytes(h.digest(), "little") / 2**64


def stable_normal(*key) -> float:
    u1 = max(stable_u(*key, "n1"), 1e-300)
    u2 = stable_u(*key, "n2")
    return math.sqrt(-2.0 * math.log(u1)) * math.cos(2 * math.pi * u2)


def stable_id(prefix: str, *key) -> str:
    h = hashlib.blake2b(digest_size=6)
    h.update("|".join(str(k) for k in key).encode("utf-8"))
    return f"{prefix}-{h.hexdigest()}"


def poisson(lam: float, u: float) -> int:
    """Inverse-CDF Poisson from one uniform (normal approximation for large λ)."""
    if lam <= 0:
        return 0
    if lam > 60:
        z = math.sqrt(2) * _erfinv(2 * u - 1)
        return max(0, int(round(lam + math.sqrt(lam) * z)))
    k, p = 0, math.exp(-lam)
    c = p
    while u > c and k < 1000:
        k += 1
        p *= lam / k
        c += p
    return k


def _erfinv(y: float) -> float:
    a = 0.147
    ln = math.log(max(1 - y * y, 1e-300))
    t = 2 / (math.pi * a) + ln / 2
    return math.copysign(math.sqrt(math.sqrt(t * t - ln / a) - t), y)


@dataclass
class MineralPlan:
    seed: str
    algorithm_version: str = ALGORITHM_VERSION
    provinces: list = field(default_factory=list)
    systems: list = field(default_factory=list)
    bodies: dict = field(default_factory=dict)  # body_id -> Body
    lots: list = field(default_factory=list)
    estimates: list = field(default_factory=list)
    ledger: ResourceLedger = field(default_factory=ResourceLedger)
    rejected: list = field(default_factory=list)  # candidates refused, with the reason
    #: bodies / lots of rejected systems, out of the active inventory (MIN-14), with IDs
    rejected_inventory: list = field(default_factory=list)
    eroded: list = field(default_factory=list)  # wholly eroded systems (mass -> mobile)
    unresolved: dict = field(default_factory=dict)  # model -> unresolved hex count
    report: dict = field(default_factory=dict)

    def system(self, system_id: str):
        return next((s for s in self.systems if s["system_id"] == system_id), None)

    def lots_of(self, system_id: str) -> list:
        return [lot for lot in self.lots if lot["system_id"] == system_id]


# -- structural grain ---------------------------------------------------------------------------
def structural_strike(ctx) -> tuple[np.ndarray, np.ndarray]:
    """Strike (deg from north, clockwise) along the contours of the smoothed relief and a
    flag where the grain is too weak to tell (then the strike is unconstrained)."""
    z = np.where(ctx.ocean, ctx.surface_m, ctx.surface_m).reshape(ctx.shape)
    zs = ndimage.gaussian_filter(z.astype(np.float64), 2.0)
    gy, gx = np.gradient(zs, ctx.spacing_km)  # rows = y (south), cols = x (east)
    mag = np.hypot(gx, gy).ravel()
    # contour direction is perpendicular to the gradient; azimuth from north (-y), clockwise
    cx, cy = -gy.ravel(), gx.ravel()
    strike = (np.degrees(np.arctan2(cx, -cy)) + 360.0) % 180.0
    weak = mag < np.percentile(mag, 25)
    return strike, weak


# -- plan ----------------------------------------------------------------------------------------
class PlanContext:
    """Everything the planner reads, flat arrays (n,)."""

    def __init__(self, ctx, features, layout, history_ma: float, rules=None):
        self.ctx = ctx
        self.rules = RULES if rules is None else rules
        self.F = features
        self.layout = layout
        self.history_ma = history_ma
        self.strike, self.weak = structural_strike(ctx)
        self.area_km2 = ctx.hex_area_km2

    def surface_at(self, i: int) -> float:
        return float(self.ctx.surface_m[i])


def _components(mask: np.ndarray, shape) -> tuple[np.ndarray, int]:
    lab, k = ndimage.label(mask.reshape(shape), structure=np.ones((3, 3), bool))
    return lab.ravel(), k


def build_plan(pc: PlanContext, models=None, lambda_scale: float = 1.0) -> MineralPlan:
    ctx, F = pc.ctx, pc.F
    cat = load()
    plan = MineralPlan(seed=ctx.seed)
    mids = sorted(models or pc.rules)
    for mid in mids:
        if (mid in FLUID_MODELS and mid != "AQUIFER") or mid in (
            "PLACER_RIVER",
            "PLACER_COAST",
            "CU_OXID",
        ):
            continue  # fluids (fluids.py), placers (placers.py) and secondary Cu (below)
        _plan_model(plan, pc, cat, mid, lambda_scale)
    # secondary copper minerals over exhumed primary Cu bodies (T47 / CU_OXID)
    cu = np.zeros(ctx.n, bool)
    for s in plan.systems:
        if "Cu" in s["principal"] and s["depth_top_m"] < 300.0 and ctx.land[s["hex"]]:
            cu[s["hex"]] = True
    F["copper_body"] = np.where(np.isfinite(F["weathering_any"]), cu.astype(float), np.nan)
    if "CU_OXID" in mids:
        _plan_model(plan, pc, cat, "CU_OXID", lambda_scale)
    _post_process(plan, pc)
    plan.report["counts"] = _counts(plan)
    plan.report["ledger"] = plan.ledger.validate()
    return plan


#: growth rates of the sea-floor accretions [К] (BOEM sanity ranges: nodules 2–10, crusts
#: 1–4 mm/Ma) and their thickness caps
MARINE_GROWTH = {"MARINE_NODULE": (5.0, 0.12), "MARINE_CRUST": (2.5, 0.25)}
NODULE_DRY_RHO = 1350.0  # kg/m³ of a dry nodule [К]
#: accretions of the sea floor: formed and kept under water, never eroded subaerially
SEAFLOOR_MODELS = ("MARINE_NODULE", "MARINE_CRUST", "MARINE_PHOS", "SMS")
#: weathering profiles formed at the surface: active while the climate still forms them
WEATHERING_PROFILES = ("NI_LATERITE", "BAUXITE", "REE_CLAY", "KAOLIN", "VERMICULITE")


def _post_process(plan, pc) -> None:
    """Secondary steps on the planned lots: sea-floor accretions sized by growth × age,
    supergene enrichment of shallow Cu bodies, sand qualities of sand / gravel units."""
    from .secondary551 import sand_quality, supergene_enrich
    from .units import crust_thickness_m, nodule_mass_t

    ctx, F = pc.ctx, pc.F
    lots_by = {}
    for lot in plan.lots:
        lots_by.setdefault(lot["system_id"], []).append(lot)
    for s in plan.systems:
        lots = lots_by.get(s["system_id"], [])
        mid = s["model_id"]
        if mid in MARINE_GROWTH and lots:
            rate, cap = MARINE_GROWTH[mid]
            age = float(np.nan_to_num(ctx.ocean_crust_age_ma[s["hex"]], nan=20.0))
            thick = min(crust_thickness_m(rate, age), cap)
            body = plan.bodies[s["body_ids"][0]]
            lot = lots[0]
            if mid == "MARINE_NODULE":
                side = (20.0 + 60.0 * stable_u(ctx.seed, s["system_id"], "patch")) * 1000.0
                coverage = 0.2 + 0.4 * stable_u(ctx.seed, s["system_id"], "cov")
                # discrete nodules, not a solid layer (MIN-04): a monolayer of spheres of
                # mean diameter d holds ρ·π·d/6 kg per m² of fully covered floor; dry nodule
                # density 1350 kg/m³ [К]; d = half the grown size, 2–6 cm
                d_mean = min(max(0.5 * thick, 0.02), 0.06)
                areal = NODULE_DRY_RHO * math.pi * d_mean / 6.0  # kg/m² of covered floor
                area = side * side
                new_t = nodule_mass_t(area, coverage, areal)
                geom = {"length_m": side, "down_dip_m": side, "true_thickness_m": d_mean,
                        "coverage": coverage, "dry_abundance_kg_m2": coverage * areal,
                        "basis": "dry mass of a nodule monolayer (A × abundance)"}  # fmt: skip
            else:
                side = (2.0 + 8.0 * stable_u(ctx.seed, s["system_id"], "patch")) * 1000.0
                slope = math.radians(15.0)
                area = side * side / math.cos(slope)  # true area of the flank, not the map
                new_t = area * thick * 1900.0 / 1000.0
                geom = {"length_m": side, "down_dip_m": side / math.cos(slope),
                        "true_thickness_m": thick}  # fmt: skip
            scale = new_t / lot["rock_t"] if lot["rock_t"] > 0 else 0.0
            body.params.update(geom)
            body.geometry_revision += 1
            _rescale_lot(plan, lot, scale)
            lot["growth"] = {"rate_mm_per_ma": rate, "age_ma": age, "thickness_m": thick,
                             "area_m2": area, "basis": "growth x substrate age"}  # fmt: skip
            s["rock_t"] = lot["rock_t"]
            s["volume_m3"] = lot["volume_m3"]
        if (
            "Cu" in s.get("principal", [])
            and lots
            and s["depth_top_m"] < 400.0
            and ctx.land[s["hex"]]
            and np.nan_to_num(F["weathering_any"][s["hex"]]) == 1
        ):
            body = plan.bodies[s["body_ids"][0]]
            pts, _w = body.quadrature(4)
            height = float(pts[:, 2].max() - pts[:, 2].min()) if len(pts) else 0.0
            arid = np.nan_to_num(F["arid"][s["hex"]]) == 1
            wt = (120.0 if arid else 40.0) * (0.5 + stable_u(ctx.seed, s["system_id"], "wt"))
            lf = 0.5 + 0.3 * stable_u(ctx.seed, s["system_id"], "lf")
            supergene_enrich(plan, lots[0], wt, lf, s["depth_top_m"], height)
        if mid == "SAND_GRAVEL" and lots:
            energy = "beach" if np.nan_to_num(F["coast"][s["hex"]]) == 1 else "river"
            if np.nan_to_num(F["arid"][s["hex"]]) == 1 and energy == "river":
                energy = "dune"
            km = 50.0 + 450.0 * stable_u(ctx.seed, s["system_id"], "transport")
            lots[0]["quality"].update(sand_quality(s["host"], km, energy, s["system_id"]))


def _rescale_lot(plan, lot, scale: float) -> None:
    """Resize a lot after its geometry changed (MIN-03). Sourced commodities move to or
    from their province source (never from nowhere; a short source caps the growth and
    the grade follows the real mass). Byproducts are re-derived from their host with the
    stored ratio, so trace elements never keep a stale pre-resize mass; every
    representation (grades, typed grades, estimates, rock and volume) is rewritten."""
    sid = lot["system_id"]
    prov = next((s["province_id"] for s in plan.systems if s["system_id"] == sid), None)
    old_rock = lot["rock_t"]
    lot["rock_t"] = old_rock * scale
    lot["volume_m3"] *= scale
    typed = lot.get("typed_grades", {})
    src = f"source:{prov}"
    for com, m in list(lot["contained"].items()):
        if typed.get(com, {}).get("primary_host"):
            continue  # byproducts below
        new = m * scale
        sourced = (src, com) in plan.ledger.balances
        if new < m:
            plan.ledger.transfer(
                f"resize/{lot['lot_id']}/{com}",
                lot["lot_id"],
                src if sourced else f"generated:{lot['lot_id']}",
                com,
                m - new,
            )
        elif new > m:
            if sourced:
                add = min(new - m, plan.ledger.balance(src, com))
                if add > 0:
                    plan.ledger.transfer(f"resize/{lot['lot_id']}/{com}", src, lot["lot_id"],
                                         com, add)  # fmt: skip
                new = m + add
            else:
                plan.ledger.open(f"resize/{lot['lot_id']}/{com}", lot["lot_id"], com, new - m,
                                 "generated")  # fmt: skip
        lot["contained"][com] = new
    for com, t in list(typed.items()):
        host = t.get("primary_host")
        if not host or host not in lot["contained"]:
            continue
        m = lot["contained"].get(com, 0.0)
        new = lot["contained"][host] * float(t.get("trace_ratio", 0.0))
        if new > m:
            plan.ledger.open(f"resize/{lot['lot_id']}/{com}", lot["lot_id"], com, new - m,
                             "generated")  # fmt: skip
        elif new < m:
            plan.ledger.transfer(f"resize/{lot['lot_id']}/{com}", lot["lot_id"],
                                 f"generated:{lot['lot_id']}", com, m - new)  # fmt: skip
        lot["contained"][com] = new
    if lot["rock_t"] > 0:
        for com, m in lot["contained"].items():
            if com in lot.get("grades", {}):
                g = m / lot["rock_t"]
                if com in typed and typed[com].get("value") is not None and lot["grades"][com]:
                    typed[com]["value"] *= g / lot["grades"][com]
                lot["grades"][com] = g
    for e in plan.estimates:
        if e["lot_id"] == lot["lot_id"]:
            e["quantity"] = lot["contained"].get(e["commodity_id"], e["quantity"])


def rename_commodity(plan, lot, old: str, new: str) -> None:
    """Relabel one commodity of a lot in every representation at once (TG2-MIN-01: a coal
    seam re-ranked to lignite kept ``bituminous_coal`` in its typed grades). The mass, the
    grade value and the unit are unchanged; the ledger account keeps the basis it was formed
    under, recorded in ``ledger_basis``."""
    if old == new:
        return
    for key in ("grades", "typed_grades", "contained", "eroded_contained"):
        d = lot.get(key)
        if isinstance(d, dict) and old in d:
            lot[key] = {(new if k == old else k): v for k, v in d.items()}
    gf = lot.get("grade_field")
    if isinstance(gf, dict) and isinstance(gf.get("commodity"), str) and gf["commodity"] == old:
        gf["commodity"] = new
    basis = lot.setdefault("ledger_basis", {})
    basis[new] = basis.pop(old, old)
    for e in plan.estimates:
        if e["lot_id"] == lot["lot_id"] and e["commodity_id"] == old:
            e["commodity_id"] = new


#: commodity families whose members are sampled one by one (MIN-34: REE_CLAY with Y, La, Nd
#: had an empty principal because only the family name "REE" was listed)
FAMILIES = {
    "REE": (
        "La",
        "Ce",
        "Pr",
        "Nd",
        "Sm",
        "Eu",
        "Gd",
        "Tb",
        "Dy",
        "Ho",
        "Er",
        "Tm",
        "Yb",
        "Lu",
        "Y",
        "Sc",
    ),
    "PGE": ("Pt", "Pd", "Rh", "Ru", "Ir", "Os"),
}


def principal_present(template_principal, lots) -> list:
    """Principal commodities of a system that its lots actually contain; a family name
    (REE, PGE) stands for its sampled members. A barren body (kimberlite without diamonds)
    legitimately has none."""
    have = {c for lot in lots for c, m in lot["contained"].items() if m > 0}
    out = []
    for c in template_principal:
        if c in have:
            out.append(c)
        else:
            out.extend(m for m in FAMILIES.get(c, ()) if m in have and m not in out)
    return out


def _counts(plan) -> dict:
    out: dict = {}
    for s in plan.systems:
        out[s["model_id"]] = out.get(s["model_id"], 0) + 1
    return dict(sorted(out.items()))


def _plan_model(plan, pc, cat, mid, lambda_scale):
    F = pc.F
    rule = pc.rules[mid]
    eligible, unresolved, S = evaluate(rule, F)
    plan.unresolved[mid] = int(unresolved.sum())
    if unresolved.any():  # which inputs are missing there (MIN-11)
        plan.report.setdefault("unresolved_inputs", {})[mid] = [
            g for g in rule.gates if np.isnan(np.asarray(F[g], float)[unresolved]).any()
        ]
    if not eligible.any():
        return
    if rule.anchor == "object":
        _plan_objects(plan, pc, cat, mid, S)
        paleo = PALEO_TRACT_RULES.get(mid)
        if paleo is not None:
            # 1.27: the same type in exhumed older arcs (no volcano left nearby): most known
            # porphyries and epithermal deposits lie in Mesozoic-Cenozoic arcs whose
            # volcanoes are extinct [Л: Sillitoe 2010; Kesler & Wilkinson 2008]
            e2, _u2, s2 = evaluate(paleo, F)
            active = np.nan_to_num(np.asarray(F["magmatic_activity"], float)) > 0
            e2 = e2 & ~active
            if e2.any():
                _plan_tract(plan, pc, cat, mid, paleo, e2, np.where(e2, s2, 0.0), lambda_scale,
                            tag="paleo")  # fmt: skip
        return
    _plan_tract(plan, pc, cat, mid, rule, eligible, S, lambda_scale)


def _plan_tract(plan, pc, cat, mid, rule, eligible, S, lambda_scale, tag=None):
    ctx = pc.ctx
    lab, k = _components(eligible, ctx.shape)
    if k == 0:
        return
    area = pc.area_km2
    sums = np.bincount(lab, weights=S * area, minlength=k + 1)
    cx = np.bincount(lab, weights=ctx.x_km * S, minlength=k + 1)
    cy = np.bincount(lab, weights=ctx.y_km * S, minlength=k + 1)
    ws = np.bincount(lab, weights=S, minlength=k + 1)
    order = np.argsort(lab, kind="stable")
    starts = np.searchsorted(lab[order], np.arange(k + 2))
    regional = rule.anchor == "regional"
    if regional:
        # MIN-26: the physical inventory covers every region (area × usable share ×
        # thickness); representative slabs are drawn for the regions of at least 3 hexes,
        # largest first, at most REGIONAL_REPRESENTATIVES of them (a display cap, the
        # inventory is not capped)
        _regional_inventory(plan, pc, mid, lab, k, sums)
        sizes = np.bincount(lab, minlength=k + 1)
        ranked = [p for p in sorted(range(1, k + 1), key=lambda p: -sums[p]) if sizes[p] >= 3]
        ranked = ranked[:REGIONAL_REPRESENTATIVES]
    else:
        ranked = range(1, k + 1)
    used: set = set()
    for p in ranked:
        if sums[p] <= 0:
            continue
        pcx, pcy = cx[p] / ws[p], cy[p] / ws[p]
        key = (round(pcx / 100.0), round(pcy / 100.0))
        if tag is not None:
            key = (tag, *key)
        pid = stable_id("P", ctx.seed, mid, *key)
        k_dup = 2
        while pid in used:  # two provinces of one type in one 100 km cell: -2, -3 ...
            pid = stable_id("P", ctx.seed, mid, *key, k_dup)
            k_dup += 1
        used.add(pid)
        lam = rule.lam_ref * lambda_scale * sums[p]
        count = 1 if regional else poisson(lam, stable_u(ctx.seed, mid, pid, "count"))
        idx = order[starts[p] : starts[p + 1]]
        prov = {"province_id": pid, "model_id": mid, "x_km": round(float(pcx), 2),
                "y_km": round(float(pcy), 2), "area_km2": float(idx.size * area),
                "suitability_integral_km2": float(sums[p]), "lambda": lam, "count": count,
                "age_mode": rule.age, "calibration_status": "provisional"}  # fmt: skip
        plan.provinces.append(prov)
        if count == 0:
            continue
        _open_source(plan, mid, pid, max(lam, 1.0))
        cw = np.cumsum(S[idx])
        for slot in range(count):
            u = stable_u(ctx.seed, mid, pid, "anchor", slot)
            j = int(np.searchsorted(cw, u * cw[-1], side="right"))
            i = int(idx[min(j, idx.size - 1)])
            if regional:
                _make_regional(plan, pc, cat, mid, pid, i, idx)
            else:
                _make_system(plan, pc, cat, mid, pid, i, slot, age_mode=rule.age)


def _plan_objects(plan, pc, cat, mid, S):
    ctx = pc.ctx
    for vs in ctx.volcano_systems:
        i = vs.get("hex_flat", vs.get("hex"))
        if i is None or not 0 <= int(i) < ctx.n or S[int(i)] <= 0:
            continue
        i = int(i)
        key = vs.get("volcano_id", str(i))
        if stable_u(ctx.seed, mid, key, "object") >= OBJECT_P.get(mid, 0.2) * S[i]:
            continue
        pid = stable_id("P", ctx.seed, mid, key)
        plan.provinces.append({"province_id": pid, "model_id": mid, "anchor": key,
                               "x_km": float(ctx.x_km[i]), "y_km": float(ctx.y_km[i]),
                               "count": 1, "calibration_status": "provisional"})  # fmt: skip
        _open_source(plan, mid, pid, 1.0)
        age = float(vs.get("formed_ma", 1.0) or 1.0)
        _make_system(plan, pc, cat, mid, pid, i, 0, event_id=key, age_ma=age)


def _open_source(plan, mid, pid, lam):
    """Province source reservoir per principal commodity: a finite accessible inventory;
    every lot is a transfer out of it (no mass from nowhere, a source is not spent twice)."""
    pr = PRIORS[mid]
    for com, (val, unit, _sd) in pr.g.items():
        if GRADE_UNITS[unit][0] != "mass":
            continue
        budget = lam * 8.0 * pr.t * to_internal(val, unit) * math.exp(2.0 * pr.sd)
        plan.ledger.open(f"src/{pid}/{com}", f"source:{pid}", com, budget, "initial")


#: deposits of land-plant matter cannot be older than the land flora that makes them
#: (TG2-MIN-11; Earth-like biology: coal swamps from the Late Devonian, ~380 Ma) [К]. On an
#: older crust such a deposit lies in a younger cover basin: its age is the age of the
#: organic deposition, the crust keeps its own ``host_age_ma``.
BIOGENIC_MAX_AGE_MA = {"COAL": 380.0, "PEAT": 380.0}


def _depth_and_age(pc, mid, i, slot, pid, age_ma=None, age_mode=None):
    ctx = pc.ctx
    pr = PRIORS[mid]
    mode = age_mode or RULES[mid].age
    u = stable_u(ctx.seed, mid, pid, slot, "depth")
    form_depth = pr.depth[0] + u * (pr.depth[1] - pr.depth[0])
    if age_ma is None:
        ua = stable_u(ctx.seed, mid, pid, slot, "age")
        if mode == "inherited":
            age_ma = float(max(np.nan_to_num(ctx.crust_age_ma[i]), pc.history_ma)) * (
                0.5 + 0.5 * ua
            )
            provenance = "inherited_province"
        elif mode == "any" and ctx.crust_age_ma[i] > pc.history_ma:
            age_ma = float(ctx.crust_age_ma[i]) * (0.3 + 0.7 * ua)
            provenance = "inherited_province"
        else:
            age_ma = pc.history_ma * ua
            provenance = "simulated_history"
        cap = BIOGENIC_MAX_AGE_MA.get(mid)
        if cap is not None and age_ma > cap:
            age_ma = cap * (0.3 + 0.7 * ua)
    else:
        provenance = "simulated_history"
    # exhumation since formation: the simulated erosion (a lower bound for old bodies);
    # only the erosion *after* the formation event removes rock above a body (MIN-24)
    exhum = float(ctx.erosion_total_m[i]) * min(1.0, age_ma / max(pc.history_ma, 1e-9))
    if provenance == "inherited_province":
        exhum = float(ctx.erosion_total_m[i]) + form_depth * inherited_exhumed_share(
            ua_safe(ctx, mid, pid, slot), age_ma
        )
    if mid in SEAFLOOR_MODELS and ctx.ocean[i]:
        exhum = 0.0  # still on the sea floor: no subaerial denudation (MIN-29)
    elif mid in WEATHERING_PROFILES:
        exhum = _profile_exhumation(pc, mid, i, slot, pid, age_ma)
    return form_depth, form_depth - exhum, age_ma, provenance


def _profile_exhumation(pc, mid, i, slot, pid, age_ma) -> float:
    """A weathering profile keeps forming while its climate lasts: the weathering front
    descends as the surface is lowered. Only the erosion since the profile stopped forming
    strips it (MIN-24). Where the present climate still forms it, it is active (0 m);
    otherwise it stopped at an unknown time after formation (a share of its age, inherited
    climate as an approximation [А])."""
    ctx, F = pc.ctx, pc.F
    gate = "weathering_long" if mid in ("NI_LATERITE", "BAUXITE", "REE_CLAY") else "weathering_any"
    if np.nan_to_num(F.get(gate, np.zeros(ctx.n))[i]) == 1.0:
        return 0.0
    stopped_ma = age_ma * stable_u(ctx.seed, mid, pid, slot, "stopped")
    rate = float(ctx.erosion_total_m[i]) / max(pc.history_ma, 1e-9)  # m per Ma
    return rate * stopped_ma


def inherited_exhumed_share(u: float, age_ma: float) -> float:
    """Share of the formation depth removed above an inherited body (MIN-33). Old crust
    has been denuded for hundreds of Myr (cratons ~2-10 m/Myr), so the older the body,
    the nearer the surface it now tends to be: e = 1 - (1 - u)^(1 + 2 age/Gyr). Until
    5.5.1c it was 0.6 u, which kept every old body below 40 % of its formation depth:
    no magmatic Ni, chromite or old coal could crop out."""
    k = 1.0 + 2.0 * max(age_ma, 0.0) / 1000.0
    return 1.0 - (1.0 - min(max(u, 0.0), 1.0)) ** k


def ua_safe(ctx, mid, pid, slot) -> float:
    return stable_u(ctx.seed, mid, pid, slot, "exhum")


def _make_system(plan, pc, cat, mid, pid, i, slot, event_id=None, age_ma=None, age_mode=None):
    ctx = pc.ctx
    pr = PRIORS[mid]
    tmpl = cat.models[mid]
    morph = pr.morph if pr.morph in tmpl.morphologies else tmpl.morphologies[0]
    sid = stable_id("D", ctx.seed, mid, pid, slot)
    z_raw = stable_normal(ctx.seed, sid, "tonnage")
    zt = max(-3.0, min(3.0, z_raw))  # truncation is logged in the system record
    rock_t = pr.t * math.exp(pr.sd * zt)
    trunc = abs(z_raw) > 3.0
    form_depth, depth_top, age_ma, prov = _depth_and_age(pc, mid, i, slot, pid, age_ma, age_mode)
    # position inside the hex (metres), orientation from the structural grain
    r = 0.4 * ctx.spacing_km * 1000.0 * math.sqrt(stable_u(ctx.seed, sid, "r"))
    th = 2 * math.pi * stable_u(ctx.seed, sid, "th")
    x = float(ctx.x_km[i] * 1000.0 + r * math.cos(th))
    y = float(ctx.y_km[i] * 1000.0 + r * math.sin(th))
    if pc.weak[i]:
        strike, strike_src = 180.0 * stable_u(ctx.seed, sid, "strike"), "unconstrained"
    else:
        strike = float(pc.strike[i]) + 10.0 * stable_normal(ctx.seed, sid, "strike")
        strike_src = "structural_grain"
    dip = _dip_for(morph, stable_u(ctx.seed, sid, "dip"))
    surface = pc.surface_at(i)
    geom = geometry_for_mass(morph, rock_t, pr.rho)
    body = _place_body(morph, f"{sid}-B0", sid, x, y, surface - depth_top, strike, dip, geom,
                       ctx, i)  # fmt: skip
    body.formation_age_ma = age_ma
    eroded_m3 = 0.0
    if depth_top < 0:
        eroded_m3 = body.erode_above(lambda xx, yy: np.full(np.shape(xx), surface), n=10)
    plan.bodies[body.body_id] = body
    lots = _make_lots(plan, pc, cat, mid, pid, sid, body, rock_t, pr, eroded_m3, i)
    if not lots:
        plan.bodies.pop(body.body_id)
        return
    vol = sum(lot["volume_m3"] for lot in lots)
    principal = principal_present(tmpl.principal, lots)
    plan.systems.append({
        "system_id": sid, "province_id": pid, "model_id": mid, "title": tmpl.label_ru,
        "event_id": event_id or pid, "age_ma": round(age_ma, 3), "provenance": prov,
        "host_age_ma": round(float(np.nan_to_num(ctx.crust_age_ma[i])), 3),
        "age_basis": ("organic deposition" if mid in BIOGENIC_MAX_AGE_MA
                      else "mineralising event"),
        "formation_depth_m": round(form_depth, 1), "depth_top_m": round(max(depth_top, 0.0), 1),
        "exposed": bool(depth_top <= 0), "hex": int(i), "x_m": x, "y_m": y,
        "morphology": morph, "strike_deg": round(strike % 360.0, 2), "dip_deg": round(dip, 2),
        "strike_source": strike_src, "host": _host_of(ctx, i), "principal": principal,
        "host_role": "country rock intruded by the ore-forming magma" if mid in INTRUSIVE
        else "host rock",
        "body_ids": [body.body_id], "volume_m3": vol,
        "rock_t": sum(lot["rock_t"] for lot in lots),
        "calibration_status": "provisional", "sampler": {"z": round(zt, 4), "truncated": trunc},
        "discovery_state": "undiscovered", "surface_occurrence": bool(depth_top <= 0),
    })  # fmt: skip


def _dip_for(morph: str, u: float) -> float:
    if morph in ("vein", "vein_network", "breccia"):
        return 45.0 + 45.0 * u
    if morph in ("tabular", "stratabound", "seam", "reservoir", "paleoplacer"):
        return 15.0 * u
    if morph in ("laterite", "placer", "quarry_unit", "nodules", "crust"):
        return 0.0
    return 60.0 * u


def _place_body(morph, bid, sid, x, y, z_top, strike, dip, geom, ctx, i):
    kind = PRIMITIVE[morph]
    if kind == "pipe":
        return make_body(morph, bid, sid, (x, y, z_top), params=geom)
    if kind == "ellipsoid":
        c = geom["semi_axes_m"][2]
        return make_body(morph, bid, sid, (x, y, z_top - c), strike_deg=strike, dip_deg=dip,
                         params=geom)  # fmt: skip
    if kind == "network":
        # two or three crossing veins sharing the mass of the network
        net = make_body(morph, bid, sid, (x, y, z_top))
        k = 2 + int(stable_u(ctx.seed, sid, "n_veins") * 2)
        veins = []
        for j in range(k):
            gj = dict(geom)
            gj["length_m"] = geom["length_m"] / math.sqrt(k)
            vj = make_body("vein", f"{bid}-v{j}", sid, (x, y, z_top),
                           strike_deg=strike + 50.0 * j, dip_deg=dip, params=gj)  # fmt: skip
            veins.append(vj)
        net.veins = veins
        return net
    # plates: the origin is the upper edge centre
    taper = "ends" if morph in ("vein", "lens") else "none"
    return make_body(morph, bid, sid, (x, y, z_top), strike_deg=strike, dip_deg=dip,
                     params={**geom, "taper": taper})  # fmt: skip


def _host_of(ctx, i) -> str:
    from ..resources.deposits import LITHOLOGY

    return LITHOLOGY[int(ctx.lith[i])]


def _make_lots(plan, pc, cat, mid, pid, sid, body, rock_t_sampled, pr, eroded_m3, i):
    ctx = pc.ctx
    vol_info = body.volume(tol=0.01, n0=8, n_max=32)
    vol = vol_info["volume_m3"]
    if vol <= 0:
        # wholly eroded: the formed mass went to the mobile store (placers draw on it); the
        # system is recorded as eroded, its mass is not lost from the ledger
        rock_f = rock_t_sampled
        moved = {}
        for com, (val, unit, _sd) in pr.g.items():
            if GRADE_UNITS[unit][0] != "mass" or (f"source:{pid}", com) not in plan.ledger.balances:
                continue
            m = min(rock_f * to_internal(val, unit), plan.ledger.balance(f"source:{pid}", com))
            plan.ledger.transfer(f"erode/{sid}/{com}", f"source:{pid}", f"mobile:{sid}", com, m)
            moved[com] = m
        plan.eroded.append({"system_id": sid, "model_id": mid, "hex": int(i),
                            "eroded_contained": moved, "state": "fully_eroded"})  # fmt: skip
        return []
    rock_t = vol * pr.rho / 1000.0
    lot_id = f"{body.body_id}-L0"
    grades, contained, typed = {}, {}, {}
    gem_info = {}
    bearing = True
    if pr.gem.get("bearing_share") is not None:
        bearing = stable_u(ctx.seed, sid, "bearing") < pr.gem["bearing_share"]
    principal = cat.models[mid].principal
    field_params = None
    for k, (com, (val, unit, sd)) in enumerate(pr.g.items()):
        if com == pr.gem.get("carrier") and not bearing:
            continue  # a barren pipe: a valid kimberlite without diamonds (T48)
        z = stable_normal(ctx.seed, sid, "grade", com)
        if k and sd > 0:  # correlated with the first commodity of the system
            z = 0.6 * stable_normal(ctx.seed, sid, "grade", next(iter(pr.g))) + 0.8 * z
        g = to_internal(val, unit) * math.exp(sd * max(-3.0, min(3.0, z)) - 0.5 * sd * sd)
        g = min(g, 0.95)
        if k == 0 and sd > 0 and com in principal:
            field_params = solve_grade_field(body, g, min(sd, 1.2), pr.rho, n=8,
                                             corr_m=pr.corr)  # fmt: skip
            g = field_params["achieved"]
        grades[com] = g
        contained[com] = rock_t * g  # t
        typed[com] = {"value": g / GRADE_UNITS[unit][1], "unit": unit}
    closure = close_phases(grades, cat, mid)
    if closure is not None:
        f = closure["factor"]
        for com in closure["phases"]:
            grades[com] *= f
            contained[com] = rock_t * grades[com]
            typed[com]["value"] *= f
        if field_params is not None:
            field_params = dict(field_params, achieved=field_params["achieved"] * f,
                                closure_factor=f)  # fmt: skip
    for byp, (host, ratio) in BYPRODUCTS.items():
        if host in contained and byp not in contained and byp in cat.commodities:
            contained[byp] = contained[host] * ratio
            grades[byp] = contained[byp] / rock_t
            typed[byp] = {"value": grades[byp] / 1e-6, "unit": "ppm", "primary_host": host,
                          "trace_ratio": ratio, "recovery": "not modelled"}  # fmt: skip
    if any(not math.isfinite(v) for v in contained.values()) or not math.isfinite(rock_t):
        plan.rejected.append({"system_id": sid, "reason": "non-finite geometry or grade"})
        return []
    if not contained and mid not in ("KIMBERLITE",):
        plan.rejected.append({"system_id": sid, "reason": "no component"})
        return []
    # gems: carrier mass, gem rough carats, size bins; varieties are subsets (T09, T51)
    carrier = pr.gem.get("carrier")
    if carrier and carrier in contained:
        kg = contained[carrier] * 1000.0
        q = 0.3 + 0.7 * stable_u(ctx.seed, sid, "gem_quality")
        frac = pr.gem.get("gem_fraction", 0.0) * q
        bins = {"<0.5 ct": 0.62, "0.5–2 ct": 0.28, "2–10 ct": 0.09, ">10 ct": 0.01}
        gem_kg = kg * frac
        variety = None
        for var, gate in pr.gem.get("varieties", {}).items():
            if gate is None or np.nan_to_num(pc.F[gate][i]) == 1.0:
                variety = var
                break
        gem_info = {"carrier": carrier, "carrier_kg": kg, "gem_fraction": frac,
                    "gem_rough_ct": gem_rough_ct(kg, frac), "variety": variety,
                    "size_bins_kg": {b: gem_kg * f for b, f in bins.items()},
                    "categories": {"industrial": kg * (1 - frac) * 0.7,
                                   "ornamental": kg * (1 - frac) * 0.3, "gem": gem_kg},
                    "placer_transport": pr.gem.get("placer", True)}  # fmt: skip
    # ledger: each component comes out of the province source (budget-limited)
    scale = 1.0
    for com in list(contained):
        src = (f"source:{pid}", com)
        if src in plan.ledger.balances:
            have = plan.ledger.balance(*src)
            if contained[com] > have:
                scale = min(scale, have / contained[com]) if contained[com] > 0 else scale
    if scale < 1.0:
        plan.rejected.append({"system_id": sid, "reason": "province source exhausted",
                              "scaled_to": scale, "kept": "partial"})  # fmt: skip
        field_params, closure = apply_budget_scale(
            contained, grades, typed, rock_t, scale, field_params, closure
        )
    # the body as formed = the preserved lot + the part cut by erosion (same grade)
    frac_e = eroded_m3 / (vol + eroded_m3) if eroded_m3 > 0 else 0.0
    eroded = {com: m * frac_e / (1.0 - frac_e) for com, m in contained.items()}
    for com, m in contained.items():
        src = f"source:{pid}"
        formed = m + eroded[com]
        if (src, com) in plan.ledger.balances:
            have = plan.ledger.balance(src, com)
            if formed > have:  # the eroded share also comes out of the same budget
                formed = have
                eroded[com] = max(formed - m, 0.0)
            plan.ledger.transfer(f"form/{lot_id}/{com}", src, lot_id, com, formed)
        else:  # byproducts ride on their host: generated from the host's explicit source
            plan.ledger.open(f"form/{lot_id}/{com}", lot_id, com, formed, "generated")
        if eroded[com] > 0:  # parent loses exactly what goes to the mobile store (T41)
            plan.ledger.transfer(f"erode/{lot_id}/{com}", lot_id, f"mobile:{lot_id}", com,
                                 eroded[com])  # fmt: skip
    lot = {"lot_id": lot_id, "system_id": sid, "body_id": body.body_id, "model_id": mid,
           "volume_m3": vol, "volume_rel_change": vol_info["rel_change"],
           "dry_bulk_density_kg_m3": pr.rho, "rock_t": rock_t, "rock_t_sampled": rock_t_sampled,
           "grades": grades, "typed_grades": typed, "contained": contained,
           "grade_field": field_params, "gem": gem_info, "eroded_m3": eroded_m3,
           "eroded_contained": eroded, "bearing": bearing, "unit_basis": "dry_rock",
           "phase_closure": closure,
           "balance_owner_id": lot_id,
           "quality": dict(pr.quality), "calibration_status": "provisional"}  # fmt: skip
    plan.lots.append(lot)
    for com, m in contained.items():
        plan.estimates.append({"lot_id": lot_id, "commodity_id": com, "basis": "in_situ",
                               "cutoff": None, "quantity": m, "unit": "t",
                               "label": "mineralized material (no cutoff; not a reserve)",
                               "confidence": "provisional",
                               "not_additive_group": cat.commodities[com].basis
                               if com in cat.commodities else com})  # fmt: skip
    return [lot]


#: rock that is not one of the listed phases: never less than this share of the dry mass [К]
MIN_RESIDUAL_ROCK = 0.03

#: MIN-35: an element grade is not the mass of its phase. The ore mineral carries S, O, Fe…:
#: sphalerite ZnS is 67.1 % Zn, so 78 % Zn in a rock is impossible. Closure works on the
#: mass of the host phase = grade / element share of the mineral (stoichiometry). Elements
#: not listed are native metals or count as their own phase (share 1).
HOST_PHASE = {
    "Cu": ("chalcopyrite CuFeS2", 0.346),
    "Zn": ("sphalerite ZnS", 0.671),
    "Pb": ("galena PbS", 0.866),
    "Ni": ("pentlandite (Fe,Ni)9S8", 0.34),
    "Co": ("cobaltite CoAsS", 0.355),
    "Mo": ("molybdenite MoS2", 0.599),
    "Fe": ("hematite Fe2O3", 0.699),
    "Mn": ("pyrolusite MnO2", 0.632),
    "Cr": ("chromite FeCr2O4", 0.465),
    "Ti": ("ilmenite FeTiO3", 0.316),
    "V": ("V-magnetite (V2O5 basis)", 0.56),
    "Al": ("gibbsite Al(OH)3", 0.346),
    "Sn": ("cassiterite SnO2", 0.788),
    "W": ("wolframite (Fe,Mn)WO4", 0.605),
    "Sb": ("stibnite Sb2S3", 0.717),
    "Hg": ("cinnabar HgS", 0.862),
    "As": ("arsenopyrite FeAsS", 0.46),
    "U": ("uraninite UO2", 0.882),
    "Th": ("thorite ThSiO4", 0.716),
    "Zr": ("zircon ZrSiO4", 0.497),
    "Nb": ("pyrochlore", 0.55),
    "Ta": ("tantalite", 0.6),
    "Li": ("spodumene LiAlSi2O6", 0.037),
    "Be": ("beryl", 0.05),
    "Cs": ("pollucite", 0.3),
    "REE": ("monazite / bastnäsite", 0.6),
}
#: per-model hosts where the default mineral is wrong (Ni and Co of laterites sit in
#: goethite and garnierite, not in sulfides; REE of ionic clays are adsorbed: share 1)
HOST_PHASE_BY_MODEL = {
    "NI_LATERITE": {"Ni": ("garnierite / Ni-goethite", 0.25), "Co": ("asbolane", 0.2)},
    "REE_CLAY": {"REE": ("adsorbed on kaolinite", 1.0)},
}
#: lattice traces (BYPRODUCTS): they are inside their host phase and add no phase mass
TRACE_ELEMENTS = frozenset(BYPRODUCTS)


def apply_budget_scale(contained, grades, typed, rock_t, scale, field_params=None, closure=None):
    """MIN-30: a lot cut to ``scale`` of its mass by an exhausted province source keeps its
    body volume and rock, so the short source lowers the grade. Every representation follows
    the kept mass in place: contained, grades (= contained / rock), typed grades, the grade
    field (``achieved``); traces stay tied to their host. Returns the new field parameters
    and phase closure record (both marked with ``budget_scale``)."""
    scale = min(max(float(scale), 0.0), 1.0)
    for com in contained:
        contained[com] *= scale
        grades[com] = contained[com] / rock_t if rock_t > 0 else 0.0
        if typed.get(com, {}).get("value") is not None:
            typed[com]["value"] *= scale
    if field_params is not None:
        field_params = dict(
            field_params, achieved=field_params["achieved"] * scale, budget_scale=scale
        )
    if closure is not None:
        closure = dict(closure, budget_scale=scale)
    return field_params, closure


def phase_load(grades: dict, cat, model_id: str | None = None) -> dict:
    """Mass fraction of each physical phase of one dry rock: element grade / element share
    of its host mineral; alternative views of one inventory (shared ``basis``) count once;
    lattice traces count inside their host. Returns {basis: (commodity, phase fraction)}."""
    over = HOST_PHASE_BY_MODEL.get(model_id or "", {})
    by_basis: dict = {}
    for com, g in grades.items():
        if com in TRACE_ELEMENTS:
            continue
        c = cat.commodities.get(com)
        basis = c.basis if c is not None else com
        share = (over.get(com) or HOST_PHASE.get(com) or (None, 1.0))[1]
        ph = g / share
        if ph > by_basis.get(basis, (None, -1.0))[1]:
            by_basis[basis] = (com, ph)
    return by_basis


def close_phases(grades: dict, cat, model_id: str | None = None) -> dict | None:
    """Compositional closure (MIN-01): the mass fractions of mutually exclusive phases of
    one dry rock cannot exceed 1 − residual. Alternative views of one physical inventory
    (gem varieties of feldspar, …) share a ``basis`` and are counted once (the largest).
    Independently sampled grades are scaled *together* (ratios kept), so a sample over
    the budget is closed like a logistic-normal draw with a residual rock; no grade is
    clipped on its own. Since MIN-35 the fractions are the masses of the host minerals
    (``phase_load``): the elements are scaled by the same factor, their traces later
    derive from the closed host. Returns the closure record or ``None``."""
    by_basis = phase_load(grades, cat, model_id)
    total = sum(g for _c, g in by_basis.values())
    limit = 1.0 - MIN_RESIDUAL_ROCK
    if total <= limit:
        return None
    f = limit / total
    phases = [c for c in grades]  # every view of a scaled basis scales with it
    return {
        "sum_before": total,
        "factor": f,
        "residual_rock_fraction": MIN_RESIDUAL_ROCK,
        "phases": phases,
        "method": "joint scaling of the host-mineral fractions (ratios kept)",
        "host_phases": {c: (HOST_PHASE_BY_MODEL.get(model_id or "", {}).get(c)
                            or HOST_PHASE.get(c) or (c, 1.0))[0] for c, _g in by_basis.values()},
    }  # fmt: skip


REGIONAL_REPRESENTATIVES = 60
#: magmatic models: the host lithology is the intruded country rock, not the ore source
#: (MIN-27: an alkaline complex in coal measures is an intrusion into them)
INTRUSIVE = {
    "ALKALINE",
    "CARBONATITE",
    "NYF_PEG",
    "LCT_PEG",
    "GREISEN",
    "PORPHYRY",
    "SKARN",
    "KIMBERLITE",
    "NI_SULFIDE",
    "CHROM_LAYER",
    "CHROM_POD",
    "PGE_REEF",
    "FE_TI_V",
    "MICA_FELDSPAR",
}
#: regional units: (usable share range of the eligible area, thickness range m) [К];
#: peat: peatland share of the waterlogged land and the deposit thickness
REGIONAL_SHAPE = {
    "PEAT": ((0.10, 0.40), (0.5, 4.0)),
    "SAND_GRAVEL": ((0.02, 0.10), (3.0, 15.0)),
    "CLAY": ((0.05, 0.25), (5.0, 25.0)),
    "AQUIFER": ((0.2, 0.6), (20.0, 100.0)),
}
REGIONAL_DEFAULT = ((0.05, 0.30), (20.0, 100.0))  # quarry rock: usable share, workable depth


def _regional_inventory(plan, pc, mid, lab, k, sums) -> None:
    """Physical inventory of a regional model over all its regions (MIN-26): eligible
    area × usable share × thickness × dry density × grade, per region and in total; stored
    beside the representative lots (not additive with them)."""
    ctx = pc.ctx
    pr = PRIORS[mid]
    (u0, u1), (t0, t1) = REGIONAL_SHAPE.get(mid, REGIONAL_DEFAULT)
    grade = 1.0
    if pr.g:
        val, unit, _sd = next(iter(pr.g.values()))
        grade = to_internal(val, unit) if GRADE_UNITS[unit][0] == "mass" else 1.0
    sizes = np.bincount(lab, minlength=k + 1)
    _u, first_idx = np.unique(lab, return_index=True)
    first = np.zeros(k + 1, dtype=np.int64)
    first[_u] = first_idx
    tot = {"regions": int(k), "eligible_km2": 0.0, "usable_km2": 0.0, "volume_m3": 0.0,
           "mass_t": 0.0}  # fmt: skip
    for p in range(1, k + 1):
        if sizes[p] == 0:
            continue
        area_km2 = float(sizes[p] * pc.area_km2)
        key = ("region", mid, int(p), int(first[p]))
        usable = u0 + (u1 - u0) * stable_u(ctx.seed, *key, "usable")
        thick = t0 + (t1 - t0) * stable_u(ctx.seed, *key, "thick")
        vol = area_km2 * 1e6 * usable * thick
        tot["eligible_km2"] += area_km2
        tot["usable_km2"] += area_km2 * usable
        tot["volume_m3"] += vol
        tot["mass_t"] += 0.0 if mid == "AQUIFER" else vol * pr.rho / 1000.0 * grade
    tot.update({"dry_bulk_density_kg_m3": pr.rho, "grade": grade,
                "basis": "eligible area × usable share × thickness (provisional [К])",
                "note": "physical regional inventory; the representative lots are samples of "
                        "it, not additive", "calibration_status": "provisional"})  # fmt: skip
    plan.report.setdefault("regional_inventory", {})[mid] = tot


def _make_regional(plan, pc, cat, mid, pid, i, idx):
    """A quarry / sand / clay / peat unit of a real lithology region: a usable slab whose
    footprint follows the region size (capped), quality by lithology; alternative uses of one
    rock are views, never additive (T40, T52)."""
    ctx = pc.ctx
    pr = PRIORS[mid]
    sid = stable_id("D", ctx.seed, mid, pid)
    region_km2 = idx.size * pc.area_km2
    side = min(math.sqrt(region_km2) * 1000.0, 20000.0)
    thick = {"PEAT": 3.0, "SAND_GRAVEL": 8.0, "CLAY": 15.0}.get(mid, 60.0)
    usable = 0.05 + 0.25 * stable_u(ctx.seed, sid, "usable")
    surface = pc.surface_at(i)
    x, y = float(ctx.x_km[i] * 1000.0), float(ctx.y_km[i] * 1000.0)
    body = make_body("quarry_unit" if mid.startswith("QUARRY") else pr.morph or "tabular",
                     f"{sid}-B0", sid, (x, y, surface), strike_deg=float(pc.strike[i]),
                     dip_deg=0.0, params={"length_m": side, "down_dip_m": side * 0.7,
                                          "true_thickness_m": thick,
                                          "usable_fraction": usable})  # fmt: skip
    plan.bodies[body.body_id] = body
    vol = body.analytic_volume()
    rock_t = vol * pr.rho / 1000.0
    lot_id = f"{body.body_id}-L0"
    lith = _host_of(ctx, i)
    com = next(iter(pr.g), "freshwater" if mid == "AQUIFER" else mid.lower())
    if mid != "AQUIFER":  # water is accounted in m³ by fluids.aquifer_units, not as rock
        plan.ledger.open(f"form/{lot_id}/{com}", lot_id, com, rock_t, "initial")
    plan.lots.append({"lot_id": lot_id, "system_id": sid, "body_id": body.body_id,
                      "model_id": mid, "volume_m3": vol, "dry_bulk_density_kg_m3": pr.rho,
                      "rock_t": rock_t, "grades": {com: 1.0}, "typed_grades": {},
                      "contained": {} if mid == "AQUIFER" else {com: rock_t},
                      "usable_fraction": usable,
                      "usable_volume_m3": vol * usable, "uses": _uses(mid, lith),
                      "uses_note": "alternative uses of one rock volume, not additive",
                      "gem": {}, "eroded_m3": 0.0, "unit_basis": "lithology_lot",
                      "balance_owner_id": lot_id, "quality": {"lithology": lith},
                      "calibration_status": "provisional"})  # fmt: skip
    plan.systems.append({"system_id": sid, "province_id": pid, "model_id": mid,
                         "title": cat.models[mid].label_ru, "event_id": pid, "age_ma": None,
                         "provenance": "lithology_region", "formation_depth_m": 0.0,
                         "depth_top_m": 0.0, "exposed": True, "hex": int(i), "x_m": x,
                         "y_m": y, "morphology": body.morphology, "strike_deg": body.strike_deg,
                         "dip_deg": 0.0, "strike_source": "region", "host": lith,
                         "principal": [com], "body_ids": [body.body_id], "volume_m3": vol,
                         "rock_t": rock_t, "region_km2": region_km2,
                         "calibration_status": "provisional", "discovery_state": "known",
                         "surface_occurrence": True})  # fmt: skip


def _uses(mid: str, lith: str) -> list:
    if mid == "QUARRY_IGNEOUS":
        return ["dimension stone (block)", "crushed stone (aggregate)"]
    if mid == "QUARRY_SED":
        return (["cement raw material", "lime", "crushed stone"]
                if "carbonate" in lith else ["building stone", "crushed stone"])  # fmt: skip
    if mid == "QUARRY_META":
        return ["dimension stone", "crushed stone"]
    if mid == "SAND_GRAVEL":
        return ["construction sand", "gravel aggregate"]
    if mid == "CLAY":
        return ["brick clay", "ceramic clay"]
    return ["fuel" if mid == "PEAT" else "industrial"]
