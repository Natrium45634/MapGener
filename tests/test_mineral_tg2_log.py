"""Regressions of the TG2 issue log v1.1 (worlds #19 fjhANrvH and #20 s1wuGpb4): the coal rank
keeps every representation in sync (TG2-MIN-01) and the petroleum PVT has one consistent
mass / volume basis (TG2-MIN-02)."""

from __future__ import annotations

import pytest
from tests.test_v551_plan import _basin_ctx, _features

from hexworld.minerals import fluids
from hexworld.minerals.plan import MineralPlan, PlanContext, rename_commodity
from hexworld.minerals.units import (
    STD_P_PA,
    STD_T_K,
    api_to_density_kg_m3,
    gas_density_kg_m3,
    petroleum_pvt,
)


# -- TG2-MIN-01 ------------------------------------------------------------------------------------
def test_rank_change_renames_every_representation():
    plan = MineralPlan(seed="coal")
    lot = {"lot_id": "D-x-B0-L0", "rock_t": 623657755.6860558,
           "grades": {"bituminous_coal": 0.8889141959411081},
           "typed_grades": {"bituminous_coal": {"value": 88.89141959411081, "unit": "percent"}},
           "contained": {"bituminous_coal": 554378232.4381063},
           "eroded_contained": {"bituminous_coal": 0.0}}  # fmt: skip
    plan.estimates.append({"lot_id": "D-x-B0-L0", "commodity_id": "bituminous_coal",
                           "quantity": 554378232.4381063})  # fmt: skip
    rename_commodity(plan, lot, "bituminous_coal", "lignite")
    for key in ("grades", "typed_grades", "contained", "eroded_contained"):
        assert set(lot[key]) == {"lignite"}, key
    assert lot["typed_grades"]["lignite"] == {"value": 88.89141959411081, "unit": "percent"}
    assert lot["contained"]["lignite"] == 554378232.4381063
    assert plan.estimates[0]["commodity_id"] == "lignite"
    assert lot["ledger_basis"] == {"lignite": "bituminous_coal"}
    rename_commodity(plan, lot, "lignite", "peat")  # a second change keeps the first basis
    assert lot["ledger_basis"] == {"peat": "bituminous_coal"}


def test_world_coal_lots_have_one_set_of_keys(hist_project):
    from hexworld.minerals.stage import run_minerals

    m = run_minerals(hist_project.config, hist_project)
    coal = [lot for lot in m.plan.lots if lot["model_id"] == "COAL"]
    systems = {s["system_id"]: s for s in m.plan.systems}
    for lot in coal:
        keys = set(lot["grades"])
        assert set(lot["typed_grades"]) == keys == set(lot["contained"])
        assert set(lot.get("eroded_contained", {})) <= keys
        (com,) = keys
        assert lot["quality"]["commodity"] == com
        assert systems[lot["system_id"]]["principal"] == [com]
        est = {e["commodity_id"] for e in m.plan.estimates if e["lot_id"] == lot["lot_id"]}
        assert est <= keys
    assert m.plan.report["ledger"]["ok"]


# -- TG2-MIN-02 ------------------------------------------------------------------------------------
def test_gas_and_oil_densities_follow_the_pvt_basis():
    # methane at 15 °C, 101.325 kPa: ~0.679 kg/m³
    assert gas_density_kg_m3(STD_P_PA, STD_T_K, 0.01604) == pytest.approx(0.679, abs=0.002)
    assert api_to_density_kg_m3(10.0) == pytest.approx(999.0, rel=1e-3)
    for depth in (500.0, 2000.0, 5000.0):
        for tr in (0.0, 0.5, 1.0):
            p = petroleum_pvt(depth, tr)
            assert 0.65 < p["rho_gas_std_kg_m3"] < 1.0
            assert p["B_g"] == pytest.approx(p["rho_gas_std_kg_m3"] / p["rho_gas_res_kg_m3"])
            assert 0.0 < p["B_g"] < 0.05 and 1.0 < p["B_o"] < 2.0
            assert 800.0 < p["rho_oil_std_kg_m3"] < 950.0
            # live oil is lighter than the stock-tank oil it leaves
            assert p["rho_oil_res_kg_m3"] < p["rho_oil_std_kg_m3"]


def test_trap_masses_and_standard_volumes_agree():
    ctx, lay = _basin_ctx()
    common = dict(sedimentary_basin=1, deep_burial=1, porous_host=1, reduced_facies=1)
    pc = PlanContext(ctx, _features(ctx.n, **common, seal_rock=1), lay, 40.0)
    plan = MineralPlan(seed="basin")
    acc = fluids.petroleum_systems(plan, pc, lambda_scale=50.0)
    assert acc
    for lot in acc:
        pvt = lot["pvt"]
        gas_rho = lot["contained"]["natural_gas"] * 1000.0 / lot["gas_standard_m3"]
        oil_rho = lot["contained"]["oil"] * 1000.0 / lot["oil_standard_m3"]
        assert gas_rho == pytest.approx(pvt["rho_gas_std_kg_m3"])  # was 3.07 kg/m³
        assert oil_rho == pytest.approx(pvt["rho_oil_std_kg_m3"])  # was 414-921 kg/m³
        assert lot["free_gas_standard_m3"] == pytest.approx(lot["gas_reservoir_m3"] / lot["B_g"])
        assert lot["solution_gas_standard_m3"] == pytest.approx(
            lot["oil_standard_m3"] * pvt["R_s_m3_m3"]
        )
        # reservoir mass of both phases == the mass booked into the trap
        res_t = (lot["oil_reservoir_m3"] * pvt["rho_oil_res_kg_m3"]
                 + lot["gas_reservoir_m3"] * pvt["rho_gas_res_kg_m3"]) / 1000.0  # fmt: skip
        assert sum(lot["contained"].values()) == pytest.approx(res_t)
        assert sum(lot["contained"].values()) <= lot["capacity_t"] * (1 + 1e-9)
    assert plan.ledger.validate()["ok"]
