"""Raw materials of 5.5.1 by functional role and technology (TZ 6.0 §8.1-8.3, C16, C34).

No second deposit generator: every quantity comes from a physical lot of
``minerals.plan`` (never modified). For a technology profile:

* ``physical stock`` = the lot's contained mass of a commodity (``t``, per lot basis);
* ``eligible geometry`` = the share of the body's vertical extent above the method's
  depth ceiling (surface collection only for exposed bodies) — not a Boolean on the
  centre depth (§8.1);
* ``technical stock`` = contained × eligible × recovery (N12);
* the *access index* combines the technical stock with the travel effort to it on the
  graph of the profile (remoteness changes access, never the stock, T55).

Aliases and shared lots are never added twice (N15): a lot is one physical volume.
Roles follow ``resource_roles.json``; unknown commodity IDs fall back to
``general_raw_material``. Recipes use bottleneck ``min`` over required roles (T54).
"""

from __future__ import annotations

import ast
import math

import numpy as np

from . import numerics as N
from .profiles import load

#: recovery of a mineable volume by technology level [К] (not ore-dressing data)
RECOVERY = {
    "hunter_gatherer": 0.3,
    "early_neolithic": 0.4,
    "bronze_age": 0.5,
    "classical_iron": 0.5,
    "medieval_agrarian": 0.55,
    "early_modern_oceanic": 0.6,
    "early_industrial": 0.7,
    "late_industrial": 0.8,
    "modern_technical": 0.85,
    "electrified_low_carbon": 0.85,
}
SURFACE_LAYER_M = 2.0  # surface collection reaches the top 2 m of an exposed body [К]
ACCESS_TAU_H = 48.0
STOCK_REF = {"x0": 1.0, "x_ref": 1e6}  # t, log reference for the access index [К]


def _d(v):
    if isinstance(v, dict):
        return v
    if isinstance(v, str):
        try:
            return ast.literal_eval(v)
        except (ValueError, SyntaxError):
            return {}
    return {}


def role_table() -> dict:
    roles = load("resource_roles")["roles"]
    by_comm: dict = {}
    for r in roles:
        for c in r["commodity_ids"]:
            by_comm.setdefault(c, []).append(r["id"])
    return {
        "roles": {r["id"]: r for r in roles},
        "by_commodity": by_comm,
        "recipes": load("resource_roles")["recipe_examples"],
    }


def roles_of(commodity: str, table=None) -> list:
    t = table or role_table()
    return t["by_commodity"].get(commodity, ["general_raw_material"])


def eligible_fraction(system: dict, body, ceiling_m: float, surface_only: bool) -> float:
    """Share of a body's vertical extent above ``ceiling_m`` (a 2 m layer of exposed
    bodies for surface collection)."""
    top = float(system.get("depth_top_m") or 0.0)
    exposed = bool(system.get("exposed") or system.get("surface_occurrence"))
    params = _d(getattr(body, "params", {}) if body is not None else {})
    dip = math.radians(float(system.get("dip_deg") or 0.0))
    thick = float(params.get("true_thickness_m", 10.0) or 10.0)
    dd = float(params.get("down_dip_m", 0.0) or 0.0)
    vert = max(thick * math.cos(dip) + dd * math.sin(dip), 1.0)
    if surface_only:
        return min(1.0, SURFACE_LAYER_M / vert) if exposed and top <= 0.5 else 0.0
    if ceiling_m <= 0:
        return 0.0
    return float(np.clip((ceiling_m - top) / vert, 0.0, 1.0))


def lot_table(ctx, era: dict) -> list:
    """Per (lot, commodity): physical and technical stock for ``era`` with the hex and
    the depth reasons. Fluids / heat / dissolved lots keep their own basis and need the
    era's fluid or geothermal permission."""
    perm = set(era.get("permissions", ()))
    ceiling = float(era.get("illustrative_solid_depth_ceiling_m", 0))
    surface_only = ceiling <= 0
    rec = RECOVERY.get(era["id"], 0.5)
    systems = {s["system_id"]: s for s in ctx.systems}
    bodies = ctx.bodies
    out = []
    table = role_table()
    for lot in ctx.lots:
        sysd = systems.get(lot.get("system_id"), {})
        hexid = int(sysd.get("hex", -1))
        if hexid < 0:
            continue
        basis = lot.get("unit_basis")
        contained = _d(lot.get("contained"))
        if basis in ("heat", "aquifer_water"):
            continue
        if basis in ("dissolved", "fluid_phase_mass"):
            ok = "fluid_drilling" in perm or "offshore_candidate" in perm
            frac = 1.0 if ok else 0.0
            why = "fluid / brine: drilling permission" + ("" if ok else " absent")
        else:
            body = bodies.get(lot.get("body_id"))
            frac = eligible_fraction(sysd, body, ceiling, surface_only)
            why = (
                f"depth top {float(sysd.get('depth_top_m') or 0):.0f} m vs ceiling {ceiling:.0f} m"
            )
        for c, q in contained.items():
            q = float(q)
            if not q > 0:
                continue
            ts = N.technical_stock(q, 1.0, frac, rec)
            out.append(
                {
                    "lot_id": lot["lot_id"],
                    "commodity_id": c,
                    "hex": hexid,
                    "physical_t": q,
                    "eligible_fraction": frac,
                    "recovery": rec,
                    "technical_t": ts["technical"],
                    "basis": basis,
                    "roles": roles_of(c, table),
                    "reason": why,
                    "model_id": lot.get("model_id"),
                }
            )
    return out


def role_access(ctx, topo, g, era: dict, lots: list, roles=None) -> dict:
    """For each role: per-hex travel cost to the nearest lot with technical stock > 0
    (multi-source Dijkstra on the profile graph) and the access index
    ``norm_log(stock of that lot) × exp(-C/τ)``."""
    from . import graph as G

    roles = roles or sorted({r for x in lots for r in x["roles"]})
    out = {}
    if ctx.contracts.get("C16", {}).get("status") == "missing":  # 5.5.1 not computed
        for role in roles:
            out[role] = {
                "cost_h": None,
                "index": np.full(ctx.n, np.nan),
                "sources": 0,
                "status": "missing",
            }
        return out
    for role in roles:
        src = {}
        for x in lots:
            if role in x["roles"] and x["technical_t"] > 0:
                nd = G.node_of_hex(topo, x["hex"])
                if nd >= 0:
                    src[nd] = src.get(nd, 0.0) + x["technical_t"]  # distinct lots in one hex
        if not src:
            out[role] = {
                "cost_h": None,
                "index": np.zeros(ctx.n),
                "sources": 0,
                "status": "known_absent",
            }
            continue
        nodes = np.array(sorted(src), dtype=np.int64)
        stock = np.array([src[k] for k in nodes.tolist()])
        dist, _pred, srcs = G.dijkstra(
            g, directed=True, indices=nodes, min_only=True, return_predecessors=True
        )
        idx = np.searchsorted(nodes, np.where(srcs >= 0, srcs, nodes[0]))
        st_node = np.where(srcs >= 0, stock[np.clip(idx, 0, stock.size - 1)], 0.0)
        nodes_h = G.hex_nodes(topo)
        okn = nodes_h >= 0
        c = np.full(ctx.n, np.inf)
        s = np.zeros(ctx.n)
        c[okn] = dist[nodes_h[okn]]
        s[okn] = st_node[nodes_h[okn]]
        idx_val = np.where(
            np.isfinite(c),
            N.norm_log(s, STOCK_REF["x0"], STOCK_REF["x_ref"])
            * np.exp(-np.where(np.isfinite(c), c, 0.0) / ACCESS_TAU_H),
            0.0,
        )
        out[role] = {"cost_h": c, "index": idx_val, "sources": int(nodes.size), "status": "ok"}
    return out


def recipe_scores(access: dict, extra: dict | None = None) -> dict:
    """``role_score = min over required roles`` per recipe (bottleneck, T54); missing
    inputs are listed. ``extra`` supplies non-mineral roles (energy, water, access...)."""
    extra = extra or {}
    out = {}
    for rcp in role_table()["recipes"]:
        parts = {}
        missing = []
        for r in rcp["requires"]:
            if r in access:
                parts[r] = access[r]["index"]
            elif r in extra:
                parts[r] = extra[r]
            else:
                missing.append(r)
        if missing:
            out[rcp["id"]] = {"index": None, "missing_inputs": missing}
            continue
        stack = np.stack([np.asarray(v, dtype=np.float64) for v in parts.values()])
        out[rcp["id"]] = {
            "index": stack.min(axis=0),
            "limiting": np.asarray(list(parts))[stack.argmin(axis=0)],
            "missing_inputs": [],
        }
    return out


def concentration(lots: list, region_of_hex: np.ndarray, commodity: str) -> dict:
    """N20: shares of the unique technical stock of a commodity across disjoint regions
    and the HHI (geographic concentration, not a market)."""
    per: dict = {}
    seen = set()
    for x in lots:
        if x["commodity_id"] != commodity or x["technical_t"] <= 0:
            continue
        key = x["lot_id"]
        if key in seen:
            continue
        seen.add(key)
        r = int(region_of_hex[x["hex"]])
        per[r] = per.get(r, 0.0) + x["technical_t"]
    tot = sum(per.values())
    if tot <= 0:
        return {"shares": {}, "hhi": None, "status": "no_resource"}
    shares = {k: v / tot for k, v in per.items()}
    return {"shares": shares, "hhi": N.hhi(list(shares.values())), "status": "ok"}
