"""Stage ``v551``: the 5.5.1 mineral plan of a generated world, its persistence and hashes.

Runs after ``v52`` (it reuses the 5.2 geological context through the adapter, provenance
``inferred``). Read-only views never reseed; a regenerated world with the same inputs gives
the same plan (stable keys, no global RNG).
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict, dataclass, field, fields

import numpy as np

from . import ALGORITHM_VERSION, SCHEMA_VERSION
from .bodies import Body, Ellipsoid, Pipe, Plate, VeinNetwork
from .ledger import ResourceLedger
from .plan import MineralPlan, PlanContext, build_plan

_CLASSES = {"Plate": Plate, "Ellipsoid": Ellipsoid, "Pipe": Pipe, "VeinNetwork": VeinNetwork}


@dataclass
class MineralData:
    plan: MineralPlan
    layers: dict  # small 2D summaries (non-additive footprint count, top commodity)
    summary: dict
    stage_keys: dict
    provenance: dict
    timings: dict = field(default_factory=dict)
    warnings: list = field(default_factory=list)

    def content_hashes(self) -> dict:
        parts = []
        for lot in sorted(self.plan.lots, key=lambda x: x["lot_id"]):
            c = sorted((k, round(float(v), 6)) for k, v in lot.get("contained", {}).items())
            parts.append(f"{lot['lot_id']}:{c}")
        ids = "|".join(parts)
        return {"minerals/lots": hashlib.sha256(ids.encode()).hexdigest(),
                "minerals/systems": hashlib.sha256("|".join(sorted(
                    s["system_id"] for s in self.plan.systems)).encode()).hexdigest()}  # fmt: skip


def stage_keys(config, project) -> dict:
    up = project.resources.stage_keys.get("v52_resources", "") if project.resources else ""
    params = asdict(config.minerals)
    if params.get("host_model") == "legacy":
        params.pop("host_model")  # keys of projects saved before the setting stay the same
    doc = {"v": ALGORITHM_VERSION, "up": up, "p": params}
    h = hashlib.sha256(json.dumps(doc, sort_keys=True).encode())
    return {"v551_minerals": h.hexdigest()[:24]}


def run_minerals(config, project, report=lambda f: None) -> MineralData:
    from ..resources.deposits import context_from_project
    from . import fluids, placers
    from .features import features_from_project

    t0 = time.perf_counter()
    ctx = context_from_project(project)
    F = features_from_project(project, ctx)
    from .gates import rules_for

    host = getattr(config.minerals, "host_model", "legacy")
    pc = PlanContext(ctx, F, project.layout, float(project.hist.duration_ma), rules_for(host))
    report(0.2)
    plan = build_plan(pc, lambda_scale=config.minerals.lambda_scale)
    # deeper than the modelled window: out of the active inventory with its bodies and lots
    # (MIN-14), kept as a diagnostic record with the same IDs
    keep, dropped = [], {}
    for s in plan.systems:
        if s["depth_top_m"] > config.minerals.max_depth_m:
            plan.rejected.append({"system_id": s["system_id"], "reason": "below max_depth_m",
                                  "depth_top_m": s["depth_top_m"]})  # fmt: skip
            dropped[s["system_id"]] = s
        else:
            keep.append(s)
    plan.systems = keep
    drop_inventory(plan, dropped, "below max_depth_m")
    t1 = time.perf_counter()
    report(0.55)
    H = project.hydro.layers
    n = ctx.n
    receiver = np.asarray(H.get("flow_receiver", -np.ones(n)), dtype=np.int64).ravel()
    from ..views import mask_rim

    land2 = np.asarray(H["land_mask"], bool)
    placers.route_placers(
        plan, ctx, receiver,
        np.nan_to_num(np.asarray(H["slope_m_per_km"], float).ravel()),
        np.asarray(H["river_mask"], bool).ravel(),
        (np.asarray(H["lake_id"], int) >= 0).ravel(),
        mask_rim(land2, project.layout).ravel(), project.layout, ice_m=_ice_thickness(project),
    )  # fmt: skip
    fluids.apply_coal_ranks(plan, ctx)
    t2 = time.perf_counter()
    report(0.75)
    if config.minerals.include_p1:
        fluids.petroleum_systems(plan, pc, config.minerals.lambda_scale)
        rech = None
        if project.env is not None and "groundwater_recharge_annual_mm" in project.env.layers:
            rech = np.asarray(project.env.layers["groundwater_recharge_annual_mm"], float).ravel()
        fluids.aquifer_units(plan, pc, rech)
        fluids.brines(plan, pc)
        fluids.geothermal(plan, pc)
        fluids.hydrates(plan, pc)
        fluids.unconventional(plan, pc)
    set_environment(plan, ctx, project)
    plan.report["ledger"] = plan.ledger.validate()
    plan.report["consistency"] = audit_plan(plan)
    t3 = time.perf_counter()
    report(0.95)
    layers = _layers(plan, ctx)
    summary = summarize(plan)
    data = MineralData(
        plan=plan, layers=layers, summary=summary, stage_keys=stage_keys(config, project),
        provenance={"algorithm_version": ALGORITHM_VERSION, "schema_version": SCHEMA_VERSION,
                    "geology": "5.2 GeoContext adapter (lithology inferred)",
                    "calibration_status": "provisional",
                    "host_model": host,
                    "proxies": (["evaporite_basin: present climate as palaeoclimate"]
                                if host == "mc02a" else []),
                    "unknown_inputs": list(ctx.unknown_fields)},
        timings={"plan": round(t1 - t0, 3), "placers": round(t2 - t1, 3),
                 "fluids": round(t3 - t2, 3), "total": round(time.perf_counter() - t0, 3)},
    )  # fmt: skip
    if not plan.report["ledger"]["ok"]:
        data.warnings.append("5.5.1: the resource ledger does not close (see the report)")
    for mid, nh in sorted(plan.unresolved.items()):
        if nh:
            why = plan.report.get("unresolved_inputs", {}).get(mid, [])
            data.warnings.append(f"5.5.1: {mid} — {nh} hexes unresolved (missing input: "
                                 f"{', '.join(why) or '?'}); not treated as absent")  # fmt: skip
    bad = {k: v for k, v in plan.report["consistency"].items() if isinstance(v, int) and v}
    if bad:
        data.warnings.append(f"5.5.1: consistency check failed: {bad}")
    return data


def drop_inventory(plan, dropped: dict, reason: str) -> None:
    """Remove the bodies, lots and estimates of rejected systems from the active plan; their
    mass moves to a ``rejected:`` account so the ledger still closes, and a diagnostic
    record keeps the IDs (no silent deletion)."""
    if not dropped:
        return
    keep_lots = []
    for lot in plan.lots:
        sid = lot["system_id"]
        if sid not in dropped:
            keep_lots.append(lot)
            continue
        for com, m in lot.get("contained", {}).items():
            b = lot.get("ledger_basis", {}).get(com, com)  # a re-ranked coal keeps its basis
            if m > 0 and plan.ledger.balance(lot["lot_id"], b) > 0:
                plan.ledger.transfer(f"reject/{lot['lot_id']}/{b}", lot["lot_id"],
                                     f"rejected:{sid}", b,
                                     min(m, plan.ledger.balance(lot["lot_id"], b)))  # fmt: skip
        plan.rejected_inventory.append({
            "system_id": sid, "lot_id": lot["lot_id"], "body_id": lot.get("body_id"),
            "model_id": lot.get("model_id"), "reason": reason,
            "depth_top_m": dropped[sid].get("depth_top_m"),
            "contained": dict(lot.get("contained", {}))})  # fmt: skip
    plan.lots = keep_lots
    for bid in [b for b, body in plan.bodies.items() if body.system_id in dropped]:
        plan.bodies.pop(bid)
    lot_ids = {r["lot_id"] for r in plan.rejected_inventory}
    plan.estimates = [e for e in plan.estimates if e["lot_id"] not in lot_ids]


#: water column reachable with shelf technology (m) [К]
SHALLOW_WATER_M = 200.0


def _ice_support(project):
    """The ice of the one published cryosphere revision (body fraction and thickness on the
    body, CRYO-FIX-02 N03); a legacy world falls back to its old cell fields."""
    from ..cryo.stage import canonical
    from ..cryo.support import IceSupport

    C, s = canonical(project)
    if C is not None:
        return IceSupport.from_layers(C, s)
    for owner, key in (("earth", "land_ice_thickness_m"), ("biomes", "ice_thickness_m")):
        o = getattr(project, owner, None)
        if o is not None and key in getattr(o, "layers", {}):
            return IceSupport.from_layers({key: o.layers[key]})
    return None


def _ice_thickness(project) -> np.ndarray | None:
    """Thickness (m) of the ice body on its support per hex (0 without a body)."""
    sup = _ice_support(project)
    return None if sup is None else sup.h_geom_on


#: placers are made by today's rivers and beaches; one under an ice sheet was formed in the
#: ice-free erosion epoch and is now overridden by the ice (TG2-MIN-12)
PLACER_MODELS = ("PLACER_RIVER", "PLACER_COAST")


def set_environment(plan, ctx, project) -> None:
    """Where every system lies (MIN-05/12): land, under ice, shelf or deep sea floor, with
    the water column and the ice cover separate from the depth below the solid surface."""
    sup = _ice_support(project)
    lake = None
    hyd = getattr(project, "hydro", None)
    if hyd is not None and "lake_id" in getattr(hyd, "layers", {}):
        lake = np.asarray(hyd.layers["lake_id"]).ravel() >= 0
    for s in plan.systems:
        h = int(s["hex"])
        water = float(ctx.water_depth_m[h]) if ctx.ocean[h] else 0.0
        # a system is a point of unknown sub-hex position: under the body with the
        # probability of its share f of the hex (N03) - "unknown" when 0 < f < 1
        p_ice, ice_state = (0.0, "ice_free")
        if sup is not None and not ctx.ocean[h]:
            p_ice, ice_state = sup.point_cover(h, 1.0)
        ice_m = float(sup.h_geom_on[h]) if p_ice > 0 else 0.0
        if ctx.ocean[h]:
            # MIN-31: the environment is the *access* class of the water column (shallow
            # sea floor <= 200 m is reached with shelf technology wherever it lies); the
            # landform (shelf, slope / basin) and the water body are separate fields and
            # are not rewritten by the depth
            env = "shelf_seabed" if water <= SHALLOW_WATER_M else "deep_seabed"
        elif ice_state == "ice_covered":
            env = "subglacial"
        elif ice_state == "unknown":
            env = "land_or_subglacial_unknown"
        else:
            env = "land"
        s["environment"] = env
        if ctx.ocean[h]:
            s["geomorphology"] = "shelf" if ctx.shelf[h] else "slope_or_basin"
            s["water_body"] = "lake" if lake is not None and lake[h] else "sea"
            s["water_access"] = ("shallow" if water <= SHALLOW_WATER_M else
                                 "mid" if water <= 500.0 else "deep")  # fmt: skip
        s["water_column_m"] = round(water, 1)
        s["ice_cover_m"] = round(ice_m, 1)  # body thickness where the body may cover it
        s["ice_cover_probability"] = round(p_ice, 4)
        if env == "subglacial" and s.get("model_id") in PLACER_MODELS:
            # laid down by the rivers / beaches of the ice-free erosion epoch, now buried by
            # the ice sheet: a relict placer, not an active one (TG2-MIN-12)
            s["placer_state"] = "relict_under_ice"
            s["accessible_at_surface"] = False
        s["depth_below_solid_m"] = s.get("depth_top_m", 0.0)


def audit_plan(plan) -> dict:
    """Independent physical checks above the ledger (MIN-01/03/14): phase fractions, grade ×
    rock = contained, lot / system volume agreement, orphan lots and bodies."""
    from .catalog import load
    from .plan import MIN_RESIDUAL_ROCK, phase_load

    cat = load()
    sys_ids = {s["system_id"] for s in plan.systems}
    sys_vol = {s["system_id"]: s.get("volume_m3") for s in plan.systems}
    lots_by: dict = {}
    over = mismatch = 0
    over_ids: list = []
    mismatch_ids: list = []
    for lot in plan.lots:
        lots_by.setdefault(lot["system_id"], []).append(lot)
        rock = lot.get("rock_t") or 0.0
        if lot.get("unit_basis") == "dry_rock" and rock > 0:
            load_ = phase_load(lot.get("grades", {}), cat, lot.get("model_id"))
            if sum(v for _c, v in load_.values()) > 1.0 - MIN_RESIDUAL_ROCK + 1e-9:
                over += 1
                over_ids.append(lot["lot_id"])
            for com, g in lot.get("grades", {}).items():
                m = lot.get("contained", {}).get(com)
                if m is not None and abs(m - g * rock) > 1e-6 * max(m, g * rock, 1.0):
                    mismatch += 1
                    mismatch_ids.append(lot["lot_id"])
                    break
    vol_mismatch = 0
    for sid, lots in lots_by.items():
        v = sys_vol.get(sid)
        lv = sum(float(x.get("volume_m3") or 0.0) for x in lots)
        if v is not None and lv > 0 and abs(v - lv) > 1e-6 * max(v, lv):
            vol_mismatch += 1
    orphan_lots = sum(1 for lot in plan.lots if lot["system_id"] not in sys_ids)
    orphan_bodies = sum(1 for b in plan.bodies.values() if b.system_id not in sys_ids)
    return {"phase_overflow": over, "grade_mass_mismatch": mismatch,
            "phase_overflow_lots": over_ids[:50], "grade_mass_mismatch_lots": mismatch_ids[:50],
            "volume_mismatch": vol_mismatch, "orphan_lots": orphan_lots,
            "orphan_bodies": orphan_bodies,
            "basis": "independent checks above the ledger"}  # fmt: skip


def _layers(plan, ctx) -> dict:
    """Footprint count per hex (non-additive display) and the main commodity of each hex."""
    count = np.zeros(ctx.n, dtype=np.int32)
    for s in plan.systems:
        count[s["hex"]] += 1
    return {"system_count": count.reshape(ctx.shape)}


def summarize(plan) -> dict:
    by_model: dict = {}
    for s in plan.systems:
        by_model[s["model_id"]] = by_model.get(s["model_id"], 0) + 1
    from .gates import RULES

    # MIN-32: the representative slabs of a regional inventory (PEAT, CLAY, ...) are not
    # deposits and are never added to them; a commodity is also split by the model that
    # holds it (the peat of an immature COAL system is not the regional peat)
    sys_model = {s["system_id"]: s["model_id"] for s in plan.systems}
    totals: dict = {}
    representative: dict = {}
    by_com_model: dict = {}
    for lot in plan.lots:
        mid = sys_model.get(lot["system_id"], lot.get("model_id"))
        regional = mid in RULES and RULES[mid].anchor == "regional"
        for com, m in lot.get("contained", {}).items():
            tgt = representative if regional else totals
            tgt[com] = tgt.get(com, 0.0) + float(m)
            d = by_com_model.setdefault(com, {})
            d[mid] = d.get(mid, 0.0) + float(m)
    return {"systems": len(plan.systems), "lots": len(plan.lots), "by_model": by_model,
            "contained_t_by_commodity": dict(sorted(totals.items())),
            "representative_t_by_commodity": dict(sorted(representative.items())),
            "contained_t_by_commodity_and_model": {
                k: dict(sorted(v.items())) for k, v in sorted(by_com_model.items())
            },
            "regional_inventory": plan.report.get("regional_inventory", {}),
            "provinces": len(plan.provinces), "rejected": len(plan.rejected),
            "eroded_systems": len(plan.eroded), "ledger_ok": plan.report["ledger"]["ok"],
            "unresolved_hexes": {k: v for k, v in plan.unresolved.items() if v},
            "calibration_status": "provisional"}  # fmt: skip


# -- persistence ---------------------------------------------------------------------------------
def body_to_dict(b: Body) -> dict:
    d = {f.name: getattr(b, f.name) for f in fields(b) if f.name != "veins"}
    d["class"] = type(b).__name__
    if isinstance(b, VeinNetwork):
        d["veins"] = [body_to_dict(v) for v in b.veins]
    return _jsonable(d)


def body_from_dict(d: dict) -> Body:
    d = dict(d)
    cls = _CLASSES[d.pop("class")]
    veins = d.pop("veins", None)
    d["origin_m"] = tuple(d["origin_m"])
    b = cls(**d)
    if veins is not None:
        b.veins = [body_from_dict(v) for v in veins]
    return b


def _jsonable(x):
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def to_json(data: MineralData) -> dict:
    p = data.plan
    return _jsonable({
        "schema_version": SCHEMA_VERSION, "algorithm_version": ALGORITHM_VERSION,
        "seed": p.seed, "provinces": p.provinces, "systems": p.systems,
        "bodies": [body_to_dict(b) for _k, b in sorted(p.bodies.items())],
        "lots": p.lots, "estimates": p.estimates, "rejected": p.rejected, "eroded": p.eroded,
        "rejected_inventory": p.rejected_inventory,
        "unresolved": p.unresolved, "report": p.report,
        "ledger": {"balances": [[o, b, v] for (o, b), v in sorted(p.ledger.balances.items())],
                   "totals": {b: dict(t) for b, t in sorted(p.ledger.totals.items())},
                   "ops": sorted(p.ledger.ops)},
        "summary": data.summary, "stage_keys": data.stage_keys, "provenance": data.provenance,
        "timings": data.timings, "warnings": data.warnings,
    })  # fmt: skip


def from_json(doc: dict, layers: dict) -> MineralData:
    led = ResourceLedger()
    for o, b, v in doc["ledger"]["balances"]:
        led.balances[(o, b)] = float(v)
    for b, t in doc["ledger"]["totals"].items():
        led._tot(b).update({k: float(v) for k, v in t.items()})
    for op in doc["ledger"]["ops"]:
        led.ops[op] = {"restored": True}
    plan = MineralPlan(seed=doc["seed"], algorithm_version=doc["algorithm_version"],
                       provinces=doc["provinces"], systems=doc["systems"],
                       bodies={d["body_id"]: body_from_dict(d) for d in doc["bodies"]},
                       lots=doc["lots"], estimates=doc["estimates"], ledger=led,
                       rejected=doc["rejected"], eroded=doc["eroded"],
                       rejected_inventory=doc.get("rejected_inventory", []),
                       unresolved=doc["unresolved"], report=doc["report"])  # fmt: skip
    return MineralData(plan=plan, layers=layers, summary=doc["summary"],
                       stage_keys=doc["stage_keys"], provenance=doc["provenance"],
                       timings=doc.get("timings", {}),
                       warnings=doc.get("warnings", []))  # fmt: skip
