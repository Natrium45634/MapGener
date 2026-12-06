"""Fuels, fluids, water and heat (§§11–12, P1).

* Petroleum system: source rock (TOC, thickness) -> reduced thermal maturity
  ``I = Σ k_ref exp[-Ea/R (1/T - 1/T_ref)] dt`` (K, s; a parameterised proxy, **not**
  Easy%Ro) -> generation bounded by the organic inventory -> traps that need a seal and must
  exist before the charge -> pore capacity, spill to the next trap, standard volumes by B.
* Coal rank from the maximum burial temperature (fresh peat is never anthracite).
* Aquifers: stored water, drainable water (Sy <= phi) and renewable recharge kept apart.
* Brines: dissolved mass = V × C, a separate basis from solid evaporite salt.
* Geothermal: heat in place (J) and the recharge heat flow (W), never mixed.
* Gas hydrates: cold sea floor with sediment; stability zone from water depth and geotherm,
  area, porosity, saturation; hydrate mass and methane mass apart (MIN-37).
"""

from __future__ import annotations

import math

import numpy as np

from .bodies import make_body
from .gates import RULES, evaluate
from .plan import poisson, rename_commodity, stable_id, stable_normal, stable_u
from .units import (
    STD_P_PA,
    STD_T_K,
    check_saturations,
    dissolved_mass_kg,
    drainable_water_m3,
    gas_density_kg_m3,
    heat_in_place_j,
    petroleum_pvt,
    pore_volume_m3,
    standard_volume_m3,
)

R_GAS = 8.314  # J/mol/K
SEC_PER_MA = 3.15576e13
#: reduced maturity kinetics [К]: k_ref (1/s) at T_ref (K), activation energy (J/mol)
KINETICS = {"k_ref": 1e-14, "T_ref": 373.15, "Ea": 210e3}
GEOTHERMAL_GRADIENT_C_KM = 30.0
SURFACE_T_C = 15.0
#: coal rank by maximum temperature (°C) -> (commodity, calorific MJ/kg, moisture, ash) [К]
COAL_RANKS = ((40.0, "peat", 8.0, 0.80, 0.05), (70.0, "lignite", 15.0, 0.35, 0.12),
              (100.0, "lignite", 20.0, 0.20, 0.12), (150.0, "bituminous_coal", 29.0, 0.06, 0.10),
              (1e9, "anthracite", 31.0, 0.03, 0.08))  # fmt: skip


def maturity_index(burial_m: float, duration_ma: float, steps: int = 200) -> float:
    """I for linear burial to ``burial_m`` over ``duration_ma`` (temperature from the
    geothermal gradient), trapezoid in time. Transformation ratio ``TR = 1 - exp(-I)``."""
    if duration_ma <= 0 or burial_m <= 0:
        return 0.0
    k_ref, t_ref, ea = KINETICS["k_ref"], KINETICS["T_ref"], KINETICS["Ea"]
    t = np.linspace(0.0, duration_ma, steps)
    depth = burial_m * t / duration_ma
    temp_k = SURFACE_T_C + GEOTHERMAL_GRADIENT_C_KM * depth / 1000.0 + 273.15
    rate = k_ref * np.exp(-ea / R_GAS * (1.0 / temp_k - 1.0 / t_ref))
    return float(np.trapezoid(rate, t * SEC_PER_MA))


def coal_rank(max_temp_c: float) -> dict:
    for lim, com, mj, moist, ash in COAL_RANKS:
        if max_temp_c < lim:
            return {"commodity": com, "calorific_MJ_kg": mj, "moisture": moist, "ash": ash,
                    "max_temperature_c": max_temp_c}  # fmt: skip
    raise AssertionError


def apply_coal_ranks(plan, ctx) -> None:
    """Re-label COAL lots by rank from the burial temperature (quality, same mass)."""
    for lot in plan.lots:
        if lot["model_id"] != "COAL":
            continue
        s = plan.system(lot["system_id"])
        # rank records the *maximum* burial (formation depth), not today's depth: an
        # exhumed bituminous seam stays bituminous near the surface (MIN-33)
        burial = max(
            float(s.get("formation_depth_m", s["depth_top_m"])),
            float(ctx.basin_fill_m[s["hex"]]) + s["depth_top_m"],
        )
        t_max = SURFACE_T_C + GEOTHERMAL_GRADIENT_C_KM * burial / 1000.0
        q = coal_rank(t_max)
        old = next(iter(lot["contained"]))
        # every representation follows the rank (grades, typed grades, eroded, estimates);
        # the ledger basis keeps the generic coal mass, the rank is a quality view
        rename_commodity(plan, lot, old, q["commodity"])
        lot["quality"].update(q)
        s["principal"] = [q["commodity"]]


# -- petroleum ---------------------------------------------------------------------------------
#: display / size cap of the trap count of one basin (1.27) [К]
MAX_TRAPS_PER_BASIN = 60
TRAP_AREA_MEDIAN_KM2 = 40.0
TRAP_AREA_LOG_SD = 1.3


def petroleum_systems(plan, pc, lambda_scale: float = 1.0) -> list:
    """Conventional accumulations: source -> maturity -> migration -> trap (seal, timing,
    capacity, spill). Returns the accumulations (also stored as reservoir lots)."""
    ctx, F = pc.ctx, pc.F
    rule = RULES["PETROLEUM"]
    elig, _unres, S = evaluate(rule, F)
    out = []
    if not elig.any():
        plan.report["petroleum"] = {"basins": 0, "reason": "no basin with source, seal, reservoir"}
        return out
    from scipy import ndimage

    lab, k = ndimage.label(elig.reshape(ctx.shape), structure=np.ones((3, 3), bool))
    lab = lab.ravel()
    # the source rock of a trap province is the reduced facies of its whole sedimentary
    # basin (the kitchen), not of the trap hexes: a trap hex has the reservoir lithology,
    # so 1.26 read a source share of 0 everywhere and used the floor of 0.1
    sed = np.nan_to_num(F["sedimentary_basin"]) > 0.5
    blab, _bk = ndimage.label((sed | elig).reshape(ctx.shape), structure=np.ones((3, 3), bool))
    blab = blab.ravel()
    red = np.nan_to_num(F["reduced_facies"])
    led = plan.ledger
    for p in range(1, k + 1):
        idx = np.nonzero(lab == p)[0]
        area_km2 = idx.size * pc.area_km2
        cx, cy = float(ctx.x_km[idx].mean()), float(ctx.y_km[idx].mean())
        pid = stable_id("P", ctx.seed, "PETROLEUM", round(cx / 100), round(cy / 100), p)
        # burial: the basin fill on land, the marine sediment wedge offshore
        burial = float(
            np.median(np.maximum(ctx.basin_fill_m[idx], ctx.marine_sed_m[idx] * ctx.ocean[idx]))
        )
        kitchen = np.isin(blab, np.unique(blab[idx]))
        src_frac = float(red[kitchen].mean())
        toc = 0.02 + 0.03 * stable_u(ctx.seed, pid, "toc")  # mass fraction [К]
        # net source thickness summed over the source intervals of the basin: most
        # producing basins have 2-4 (Klemme & Ulmishek 1991); 1.26 had one interval of
        # 50-200 m and the worlds held a tenth of the Earth oil (CAL-02 calibration) [К]
        src_thick = 150.0 + 450.0 * stable_u(ctx.seed, pid, "src_thick")
        organic_t = area_km2 * 1e6 * max(src_frac, 0.1) * src_thick * 2400.0 / 1000.0 * toc
        dur = min(pc.history_ma, 40.0) + 60.0 * stable_u(ctx.seed, pid, "basin_age")
        tr = 1.0 - math.exp(-maturity_index(burial, dur))
        hi_yield = 0.3  # kg hydrocarbons per kg organic carbon [К]
        generated_t = organic_t * hi_yield * tr
        led.open(f"gen/{pid}", f"generated:{pid}", "hydrocarbons", generated_t, "initial")
        n_traps = max(1, poisson(rule.lam_ref * lambda_scale * float(S[idx].sum()) * pc.area_km2,
                                 stable_u(ctx.seed, pid, "traps")))  # fmt: skip
        # 1.27: the largest structures of a basin hold most of its oil; the map keeps the
        # MAX_TRAPS_PER_BASIN best-placed ones (the rest of the charge leaks, as before)
        n_traps = min(n_traps, MAX_TRAPS_PER_BASIN)
        charge_ma = dur * (0.3 + 0.4 * stable_u(ctx.seed, pid, "charge"))  # before present
        remaining = generated_t * 0.1  # migration efficiency to traps [К]
        led.transfer(f"migrate/{pid}", f"generated:{pid}", f"migrating:{pid}", "hydrocarbons",
                     remaining)  # fmt: skip
        order = idx[np.argsort(-S[idx], kind="stable")][:n_traps]
        for slot, i in enumerate(order):
            sid = stable_id("D", ctx.seed, "PETROLEUM", pid, slot)
            trap_age = dur * stable_u(ctx.seed, sid, "trap_age")
            # trap area: lognormal like the field sizes of real basins (median 40 km², the
            # tail to ~4000 km² holds the supergiants: Ghawar ~8000, Burgan ~800 km²); 1.26
            # drew 20-200 km² uniformly and a world had no supergiant field [К]
            z_a = min(max(stable_normal(ctx.seed, sid, "area"), -2.5), 3.5)
            area_m2 = TRAP_AREA_MEDIAN_KM2 * math.exp(TRAP_AREA_LOG_SD * z_a) * 1e6
            gross = area_m2 * (20.0 + 130.0 * stable_u(ctx.seed, sid, "gross"))
            ntg = 0.4 + 0.4 * stable_u(ctx.seed, sid, "ntg")
            phi = 0.08 + 0.20 * stable_u(ctx.seed, sid, "phi")
            sw = 0.25 + 0.2 * stable_u(ctx.seed, sid, "sw")
            vp = pore_volume_m3(gross, ntg, phi)
            # mature -> gassier; the floor stands for the gas-prone (type III, coaly) part
            # of the source: the Earth gas/oil mass ratio of the reserves is ~0.75 [К]
            gas_share = min(0.9, max(0.2, tr - 0.15))
            so, sg = (1 - sw) * (1 - gas_share), (1 - sw) * gas_share
            check_saturations(sw, so, sg)
            depth = max(burial * 0.7, 500.0)
            pvt = petroleum_pvt(depth, tr)
            # reservoir densities of each phase (t/m³): the capacity and the phase masses
            # below use the same PVT state (TG2-MIN-02)
            rho_o, rho_g = pvt["rho_oil_res_kg_m3"] / 1000.0, pvt["rho_gas_res_kg_m3"] / 1000.0
            cap_t = vp * (so * rho_o + sg * rho_g)
            rec = {"system_id": sid, "trap_age_ma": trap_age, "charge_ma": charge_ma}
            if trap_age < charge_ma:  # formed after the charge passed: empty (T57)
                plan.rejected.append({**rec, "reason": "trap younger than the charge"})
                continue
            have = led.balance(f"migrating:{pid}", "hydrocarbons")
            fill_t = min(have, cap_t)
            if fill_t <= 0:
                continue
            led.transfer(f"fill/{sid}", f"migrating:{pid}", f"{sid}-B0-L0", "hydrocarbons", fill_t)
            frac = fill_t / cap_t
            v_oil_res, v_gas_res = vp * so * frac, vp * sg * frac
            bo, bg = pvt["B_o"], pvt["B_g"]
            oil_std = standard_volume_m3(v_oil_res, bo)
            free_gas_std = standard_volume_m3(v_gas_res, bg)
            sol_gas_std = oil_std * pvt["R_s_m3_m3"]
            oil_t = oil_std * pvt["rho_oil_std_kg_m3"] / 1000.0
            gas_t = (free_gas_std + sol_gas_std) * pvt["rho_gas_std_kg_m3"] / 1000.0
            # stock-tank oil + all gas = the reservoir mass moved into the trap (roundoff)
            assert abs(oil_t + gas_t - fill_t) <= 1e-6 * max(fill_t, 1.0)
            x, y = float(ctx.x_km[i] * 1000), float(ctx.y_km[i] * 1000)
            side = math.sqrt(area_m2)
            body = make_body("reservoir", f"{sid}-B0", sid, (x, y, ctx.surface_m[i] - depth),
                             params={"length_m": side, "down_dip_m": side,
                                     "true_thickness_m": gross / area_m2,
                                     "net_to_gross": ntg, "porosity": phi})  # fmt: skip
            plan.bodies[body.body_id] = body
            lot = {"lot_id": f"{sid}-B0-L0", "system_id": sid, "body_id": body.body_id,
                   "model_id": "PETROLEUM", "volume_m3": gross, "pore_volume_m3": vp,
                   "net_to_gross": ntg, "porosity": phi, "saturations": [sw, so, sg],
                   "oil_reservoir_m3": v_oil_res, "gas_reservoir_m3": v_gas_res,
                   "oil_standard_m3": oil_std,
                   "gas_standard_m3": free_gas_std + sol_gas_std,
                   "free_gas_standard_m3": free_gas_std,
                   "solution_gas_standard_m3": sol_gas_std,
                   "B_o": bo, "B_g": bg, "standard_conditions": "15 °C, 101.325 kPa",
                   "pvt": pvt, "mass_basis": "stock-tank oil; free + solution gas",
                   "contained": {"oil": oil_t, "natural_gas": gas_t},
                   "grades": {}, "typed_grades": {}, "rock_t": 0.0,
                   "fill_fraction": frac, "capacity_t": cap_t, "gem": {}, "eroded_m3": 0.0,
                   "unit_basis": "fluid_phase_mass", "balance_owner_id": f"{sid}-B0-L0",
                   "quality": {"maturity_TR": tr, "API_proxy": pvt["API"]},
                   "calibration_status": "provisional"}  # fmt: skip
            plan.lots.append(lot)
            plan.systems.append({"system_id": sid, "province_id": pid, "model_id": "PETROLEUM",
                                 "title": "нефть и газ (ловушка)", "event_id": pid,
                                 "age_ma": round(charge_ma, 2), "provenance": "basin_history",
                                 "formation_depth_m": depth, "depth_top_m": depth,
                                 "exposed": False, "hex": int(i), "x_m": x, "y_m": y,
                                 "morphology": "reservoir", "strike_deg": 0.0, "dip_deg": 0.0,
                                 "strike_source": "trap", "host": "porous reservoir",
                                 "principal": ["oil", "natural_gas"],
                                 "body_ids": [body.body_id], "volume_m3": gross, "rock_t": 0.0,
                                 "calibration_status": "provisional",
                                 "discovery_state": "undiscovered",
                                 "surface_occurrence": False})  # fmt: skip
            out.append(lot)
        left = led.balance(f"migrating:{pid}", "hydrocarbons")
        if left > 0:  # spilled past the last trap or leaked through the seal
            led.remove(f"leak/{pid}", f"migrating:{pid}", "hydrocarbons", left, "lost")
    plan.report["petroleum"] = {"accumulations": len(out)}
    return out


# -- water, brines, heat, hydrates ---------------------------------------------------------------
def aquifer_units(plan, pc, recharge_mm: np.ndarray | None) -> list:
    """Regional aquifers in porous hosts: stored water, drainable water for a 10 m drawdown
    and renewable recharge (m³/yr) kept as separate quantities (T60)."""
    ctx = pc.ctx
    out = []
    for lot in [lt for lt in plan.lots if lt["model_id"] == "AQUIFER"]:
        out.append(lot)
    for s in [s for s in plan.systems if s["model_id"] == "AQUIFER"]:
        lot = next(lt for lt in plan.lots if lt["system_id"] == s["system_id"])
        body = plan.bodies[s["body_ids"][0]]
        area = body.L * body.W
        b = 30.0 + 120.0 * stable_u(ctx.seed, s["system_id"], "b")
        phi = 0.1 + 0.2 * stable_u(ctx.seed, s["system_id"], "phi")
        sy = phi * (0.4 + 0.4 * stable_u(ctx.seed, s["system_id"], "sy"))
        rech = float(np.nan_to_num(recharge_mm[s["hex"]])) if recharge_mm is not None else 0.0
        stored = area * b * phi
        lot.update({"saturated_thickness_m": b, "porosity": phi, "specific_yield": sy,
                    "water_stored_m3": stored,
                    "water_drainable_10m_m3": drainable_water_m3(area, sy, 10.0, phi),
                    "recharge_m3_per_year": area * rech / 1000.0,
                    "fossil_share": max(0.0, 1.0 - area * rech / 1000.0 * 1e4 / stored)
                    if stored > 0 else None, "unit_basis": "aquifer_water"})  # fmt: skip
    return out


def _system(plan, ctx, sid, model_id, title, i, principal, depth_m, host):
    plan.systems.append({"system_id": sid, "province_id": sid, "model_id": model_id,
                         "title": title, "event_id": sid, "age_ma": None,
                         "provenance": "inferred", "formation_depth_m": depth_m,
                         "depth_top_m": depth_m, "exposed": depth_m <= 0, "hex": int(i),
                         "x_m": float(ctx.x_km[i] * 1000), "y_m": float(ctx.y_km[i] * 1000),
                         "morphology": "reservoir", "strike_deg": 0.0, "dip_deg": 0.0,
                         "strike_source": "n/a", "host": host, "principal": principal,
                         "body_ids": [], "volume_m3": None, "rock_t": 0.0,
                         "calibration_status": "provisional", "discovery_state": "undiscovered",
                         "surface_occurrence": depth_m <= 0})  # fmt: skip


def weighted_pick(seed, tag: str, idx: np.ndarray, weight: np.ndarray, n: int) -> np.ndarray:
    """``n`` hexes of ``idx`` drawn without replacement with probability ~ ``weight``
    (key u^(1/w), seeded per hex): independent of the scan order of the grid, so the
    first eligible hex is not picked systematically (MIN-37)."""
    if n <= 0 or not idx.size:
        return idx[:0]
    w = np.maximum(np.asarray(weight, float), 1e-6)
    keys = np.array([stable_u(seed, tag, "pick", int(i)) for i in idx]) ** (1.0 / w)
    return idx[np.argsort(-keys)[: min(n, idx.size)]]


def brines(plan, pc) -> list:
    ctx, F = pc.ctx, pc.F
    elig, _u, S = evaluate(RULES["BRINE"], F)
    out = []
    idx = np.nonzero(elig)[0]
    for i in weighted_pick(ctx.seed, "BRINE", idx, np.asarray(S, float)[idx], 6):
        sid = stable_id("D", ctx.seed, "BRINE", int(i))
        area = (50.0 + 450.0 * stable_u(ctx.seed, sid, "a")) * 1e6
        thick = 20.0 + 80.0 * stable_u(ctx.seed, sid, "t")
        phi = 0.15 + 0.2 * stable_u(ctx.seed, sid, "p")
        vol = area * thick * phi
        conc = {
            "Li": 150 + 600 * stable_u(ctx.seed, sid, "li"),
            "K": 5000.0,
            "Mg": 8000.0,
            "B": 400.0,
        }  # mg/L [К]
        contained = {f"{k}_brine" if k != "B" else "B_brine": dissolved_mass_kg(vol, c) / 1000.0
                     for k, c in conc.items()}  # fmt: skip
        contained = {k if k != "Mg_brine" else "Mg_brine": v for k, v in contained.items()}
        for com, m in contained.items():
            plan.ledger.open(f"brine/{sid}/{com}", f"{sid}-L0", com, m, "initial")
        _system(plan, ctx, sid, "BRINE", "рассол (бессточный бассейн)", i, ["Li_brine"], 0.0,
                "closed basin sediments")  # fmt: skip
        lot = {"lot_id": f"{sid}-L0", "system_id": sid, "model_id": "BRINE",
               "brine_volume_m3": vol, "concentration_mg_L": conc, "contained": contained,
               "unit_basis": "dissolved", "note": "dissolved stock; not added to solid salt",
               "solute_recharge_kg_per_year": {k: v * 1000.0 * 1e-5 for k, v in contained.items()},
               "recharge_note": "inflow of solutes per year, a flow — never added to the stock",
               "calibration_status": "provisional"}  # fmt: skip
        plan.lots.append(lot)
        out.append(lot)
    return out


def geothermal(plan, pc) -> list:
    ctx, F = pc.ctx, pc.F
    elig, _u, S = evaluate(RULES["GEOTHERMAL"], F)
    out = []
    for vs in ctx.volcano_systems[:200]:
        i = vs.get("hex_flat", vs.get("hex"))
        if i is None or not 0 <= int(i) < ctx.n or not elig[int(i)]:
            continue
        sid = stable_id("D", ctx.seed, "GEOTHERMAL", vs.get("volcano_id", i))
        if stable_u(ctx.seed, sid, "p") > 0.3:
            continue
        vol = (2.0 + 8.0 * stable_u(ctx.seed, sid, "v")) * 1e9  # m³
        t_res = 150.0 + 150.0 * stable_u(ctx.seed, sid, "T")
        q = heat_in_place_j(vol, 0.1, 2650.0, 850.0, 1000.0, 4180.0, t_res - SURFACE_T_C)
        flow_w = 0.15 * (vol ** (2.0 / 3.0)) * 50.0  # heat recharge, W [К]
        _system(plan, ctx, sid, "GEOTHERMAL", "геотермальная система", int(i),
                ["geothermal_heat"], 1000.0, "volcanic heat source")  # fmt: skip
        lot = {"lot_id": f"{sid}-L0", "system_id": sid, "model_id": "GEOTHERMAL",
               "reservoir_volume_m3": vol, "temperature_c": t_res,
               "heat_in_place_J": q, "recharge_W": flow_w, "unit_basis": "heat",
               "note": "J stock and W flow are different quantities",
               "contained": {}, "calibration_status": "provisional"}  # fmt: skip
        plan.lots.append(lot)
        out.append(lot)
    return out


#: methane hydrate CH4·5.75H2O: methane mass share and hydrate density (t/m³)
HYDRATE_CH4_SHARE = 16.04 / (16.04 + 5.75 * 18.015)
HYDRATE_RHO_T_M3 = 0.91
HYDRATE_MAX = 40


def hydrate_stability_m(water_depth_m: float, gradient_c_km: float = 30.0) -> float:
    """Thickness of the gas-hydrate stability zone below the sea floor (m). A fit of the
    methane-seawater phase boundary with a 2-4 °C bottom water: ~80 m at 500 m of water,
    ~270 m at 1 km, ~450 m at 2 km, ~630 m at 4 km for 30 °C/km; a steeper geotherm thins
    it in proportion. 0 above ~360 m of water."""
    if water_depth_m <= 360.0:
        return 0.0
    return 260.0 * math.log(water_depth_m / 360.0) * 30.0 / max(gradient_c_km, 5.0)


def hydrates(plan, pc) -> list:
    """Gas-hydrate accumulations of the sediment-covered cold sea floor (MIN-37). The count
    is a Poisson draw on the suitability-weighted area; the hexes are a seeded, weighted
    sample (not the first eligible hex of a stride). Each accumulation has its own area,
    stability-zone thickness (water depth, geotherm), porosity and saturation; the hydrate
    mass and the methane it holds are reported apart."""
    ctx, F = pc.ctx, pc.F
    rule = RULES["HYDRATE"]
    elig, _u, S = evaluate(rule, F)
    out = []
    idx = np.nonzero(elig)[0]
    if not idx.size:
        return out
    w = np.maximum(np.asarray(S, float)[idx], 1e-6)
    lam = rule.lam_ref * float(w.sum()) * pc.area_km2
    # the physical count is the Poisson draw; at most HYDRATE_MAX of them are made as
    # objects, each standing for ``sampling_weight`` accumulations (TG2-MIN-07: the cap is
    # a representation limit, stated, not a silent ceiling on the inventory)
    n_phys = poisson(lam, stable_u(ctx.seed, "HYDRATE", "count"))
    n = min(HYDRATE_MAX, n_phys)
    weight = n_phys / n if n else 1.0
    for i in weighted_pick(ctx.seed, "HYDRATE", idx, w, n):
        sid = stable_id("D", ctx.seed, "HYDRATE", int(i))
        depth = float(ctx.water_depth_m[i])
        grad = 25.0 + 25.0 * stable_u(ctx.seed, sid, "geotherm")  # °C/km [К]
        hsz = hydrate_stability_m(depth, grad)
        if hsz <= 0:
            continue
        # accumulation area: lognormal, median 800 km², 130-5000 km² [К] (not the hex size)
        ua = stable_u(ctx.seed, sid, "area")
        area_km2 = 800.0 * math.exp(1.8 * (2.0 * ua - 1.0))
        phi = 0.40 + 0.20 * stable_u(ctx.seed, sid, "phi")
        sat = 0.01 * math.exp(math.log(3.0) + 1.0 * (2.0 * stable_u(ctx.seed, sid, "sat") - 1.0))
        # hydrate starts below the sulphate-methane transition, not at the sea floor [К]
        smt = 5.0 + 45.0 * stable_u(ctx.seed, sid, "smt")
        thick = max(hsz - smt, 0.0)
        if thick <= 0:
            continue
        hydrate_t = area_km2 * 1e6 * thick * phi * sat * HYDRATE_RHO_T_M3
        gas_t = hydrate_t * HYDRATE_CH4_SHARE
        plan.ledger.open(f"hyd/{sid}", f"{sid}-L0", "gas_hydrate", gas_t, "initial")
        _system(plan, ctx, sid, "HYDRATE", "газовые гидраты", i, ["gas_hydrate"], smt,
                "sea-floor sediment")  # fmt: skip
        lot = {"lot_id": f"{sid}-L0", "system_id": sid, "model_id": "HYDRATE",
               "stability_zone_m": hsz, "hydrate_top_below_floor_m": smt,
               "hydrate_interval_m": thick, "water_depth_m": depth, "geotherm_c_km": grad,
               "representation": "representative" if weight > 1.0 else "actual",
               "sampling_weight": weight,
               "area_km2": area_km2, "porosity": phi, "hydrate_saturation": sat,
               "hydrate_mass_t": hydrate_t, "methane_mass_t": gas_t,
               "methane_standard_m3": gas_t / GAS_DENSITY_T_M3,
               "contained": {"gas_hydrate": gas_t},
               "contained_basis": "methane held in the hydrate (not the hydrate mass)",
               "unit_basis": "fluid_phase_mass", "calibration_status": "provisional"}  # fmt: skip
        plan.lots.append(lot)
        out.append(lot)
    rep_gas = sum(lot["methane_mass_t"] for lot in out)
    plan.report["hydrates"] = {
        "eligible_hexes": int(idx.size), "lambda": lam, "physical_count": int(n_phys),
        "count": len(out), "cap": HYDRATE_MAX, "sampling_weight": weight,
        "regional_methane_estimate_t": rep_gas * weight,
        "semantics": "objects are a weighted sample of the accumulations; the regional "
                     "estimate is not added to the objects",
    }  # fmt: skip
    return out


# -- unconventional accumulations (P1) -------------------------------------------------------------
ROCK_DENSITY_T_M3 = 2.5
OIL_DENSITY_T_M3 = 0.85  # stock-tank oil
#: methane at the standard conditions of every standard volume (15 °C, 101.325 kPa)
GAS_DENSITY_T_M3 = gas_density_kg_m3(STD_P_PA, STD_T_K, 0.01604) / 1000.0
#: hydrogen index of an oil-prone (type II) kerogen, kg hydrocarbon per kg TOC [К]
HYDROGEN_INDEX = 0.45
UNCONVENTIONAL_MAX = 40


def unconventional_in_place(
    sub: str, rock_t: float, tr: float, u_toc: float, u_phi: float, u_gc: float
) -> dict:
    """Hydrocarbons in place of a source-rock reservoir (MIN-02), the smaller of two
    independent limits:

    * source: generated = rock × TOC × HI × transformation ratio; a shale keeps only a part
      (retention) — the rest migrated to conventional traps and is not counted again;
    * storage: oil fills pore space = rock volume × porosity × oil saturation × ρ_oil;
      shale gas: rock × gas content (standard m³ per t, adsorbed + free) × ρ_gas.

    Every intermediate is returned with its unit; nothing is clamped at the end."""
    toc = 0.02 + 0.06 * u_toc  # mass fraction 2–8 %
    generated_t = rock_t * toc * HYDROGEN_INDEX * tr
    pore_m3 = rock_t / ROCK_DENSITY_T_M3 * (0.03 + 0.07 * u_phi)  # porosity 3–10 %
    if sub == "tight_oil":
        retention = 0.25
        saturation = 0.6
        source_t = generated_t * retention * (1.0 - 0.6 * tr)  # gas share grows with tr
        storage_t = pore_m3 * saturation * OIL_DENSITY_T_M3
        mass_t = min(source_t, storage_t)
        return {"mass_t": mass_t, "standard_m3": mass_t / OIL_DENSITY_T_M3, "toc": toc,
                "hydrogen_index_kg_kg": HYDROGEN_INDEX, "generated_t": generated_t,
                "retention": retention, "porosity": pore_m3 * ROCK_DENSITY_T_M3 / rock_t,
                "oil_saturation": saturation, "source_limit_t": source_t,
                "storage_limit_t": storage_t,
                "limited_by": "source" if source_t <= storage_t else "storage",
                "mass_fraction_of_rock": mass_t / rock_t}  # fmt: skip
    gc = 1.0 + 3.0 * u_gc  # standard m³ per t
    storage_t = rock_t * gc * GAS_DENSITY_T_M3
    source_t = generated_t * 0.5 * tr  # gas share of the generated mass at high maturity
    mass_t = min(source_t, storage_t)
    return {"mass_t": mass_t, "standard_m3": mass_t / GAS_DENSITY_T_M3, "toc": toc,
            "hydrogen_index_kg_kg": HYDROGEN_INDEX, "generated_t": generated_t,
            "gas_content_m3_per_t": gc, "source_limit_t": source_t, "storage_limit_t": storage_t,
            "limited_by": "source" if source_t <= storage_t else "storage",
            "mass_fraction_of_rock": mass_t / rock_t}  # fmt: skip


def unconventional(plan, pc) -> list:
    """Shale gas / tight oil in mature organic-rich basins (no trap needed, the source is the
    reservoir) and coal-bed methane in bituminous / anthracite seams. Immature sources give
    nothing. Gas in place = rock mass × gas content (standard m³/t) [К]."""
    from scipy import ndimage

    ctx, F = pc.ctx, pc.F
    elig, _u, _S = evaluate(RULES["UNCONVENTIONAL"], F)
    out = []
    lab, k = ndimage.label(elig.reshape(ctx.shape), structure=np.ones((3, 3), bool))
    lab = lab.ravel()
    sizes = np.bincount(lab, minlength=k + 1)
    # the largest basins first (not the first ones met in raster order); every basin of at
    # least 3 hexes, at most UNCONVENTIONAL_MAX accumulations
    order = [p for p in sorted(range(1, k + 1), key=lambda p: (-sizes[p], p)) if sizes[p] >= 3]
    for p in order[:UNCONVENTIONAL_MAX]:
        idx = np.nonzero(lab == p)[0]
        # burial: the basin fill on land, the marine sediment wedge offshore
        burial = float(
            np.median(np.maximum(ctx.basin_fill_m[idx], ctx.marine_sed_m[idx] * ctx.ocean[idx]))
        )
        sid = stable_id("D", ctx.seed, "UNCONVENTIONAL", int(idx[0]))
        dur = min(pc.history_ma, 40.0) + 60.0 * stable_u(ctx.seed, sid, "age")
        tr = 1.0 - math.exp(-maturity_index(burial, dur))
        if tr < 0.3:
            plan.rejected.append({"system_id": sid, "reason": "immature source rock",
                                  "transformation_ratio": tr})  # fmt: skip
            continue
        sub = "tight_oil" if tr < 0.7 else "shale_gas"
        area = min(idx.size * pc.area_km2, 5e4) * 1e6
        net = 20.0 + 60.0 * stable_u(ctx.seed, sid, "net")
        rock_t = area * net * ROCK_DENSITY_T_M3
        hc = unconventional_in_place(sub, rock_t, tr, stable_u(ctx.seed, sid, "toc"),
                                     stable_u(ctx.seed, sid, "phi"),
                                     stable_u(ctx.seed, sid, "gc"))  # fmt: skip
        mass_t = hc["mass_t"]
        std_m3 = hc["standard_m3"]
        plan.ledger.open(f"unconv/{sid}", f"{sid}-L0", sub, mass_t, "initial")
        i = int(idx[len(idx) // 2])
        _system(plan, ctx, sid, "UNCONVENTIONAL", "нетрадиционные нефть и газ", i, [sub],
                burial * 0.8, "organic-rich shale")  # fmt: skip
        lot = {"lot_id": f"{sid}-L0", "system_id": sid, "model_id": "UNCONVENTIONAL",
               "subtype": sub, "transformation_ratio": tr, "rock_t": rock_t,
               "standard_m3": std_m3, **{k: v for k, v in hc.items()
                                          if k not in ("mass_t", "standard_m3")},
               "contained": {sub: mass_t}, "unit_basis": "fluid_phase_mass",
               "note": "source rock is the reservoir; no trap",
               "calibration_status": "provisional"}  # fmt: skip
        plan.lots.append(lot)
        out.append(lot)
    for lot in list(plan.lots):  # coal-bed methane in mature seams
        if lot["model_id"] != "COAL" or lot.get("quality", {}).get("commodity") not in (
            "bituminous_coal",
            "anthracite",
        ):
            continue
        coal_t = sum(lot["contained"].values())
        gas_m3 = coal_t * 8.0
        sid = f"{lot['system_id']}-CBM"
        plan.ledger.open(
            f"cbm/{sid}", f"{sid}-L0", "coalbed_methane", gas_m3 * GAS_DENSITY_T_M3, "initial"
        )
        plan.lots.append({"lot_id": f"{sid}-L0", "system_id": lot["system_id"],
                          "model_id": "UNCONVENTIONAL", "subtype": "coalbed_methane",
                          "standard_m3": gas_m3,
                          "contained": {"coalbed_methane": gas_m3 * GAS_DENSITY_T_M3},
                          "unit_basis": "fluid_phase_mass", "calibration_status": "provisional",
                          "note": "adsorbed gas of the seam (own basis)"})  # fmt: skip
    plan.report["unconventional"] = {"accumulations": len(out)}
    return out
