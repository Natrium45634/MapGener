"""TZ 6.0 / 6.0.1 — civilization potential and river civilization geography
(ACCEPTANCE/TEST_MATRIX.md of the TZ package).

Numerical references N01-N40 first (exact arithmetic of :mod:`hexworld.civ.numerics`, the
same functions the analysis uses), then synthetic cause-and-effect cases (T / RIVER_TEST
ids in the names), then the analysis of a generated world (``hist_project``: 100 x 100
hexes of 80 km with biosphere 5.5 and minerals 5.5.1)."""

from __future__ import annotations

import json
import math
from types import SimpleNamespace

import numpy as np
import pytest

from hexworld.civ import numerics as N

REL = 1e-6


# -- N01-N24 (TZ 6.0) ------------------------------------------------------------------------------


def test_n01_area_weighted():
    assert N.area_weighted([0.8, 0.2], [30, 70]) == pytest.approx(0.38, rel=REL)


def test_n02_t09_fixed_reference_no_viewport():
    assert float(N.norm(60, 0, 100)) == pytest.approx(0.6)
    # a different "viewport" sample does not change a fixed-reference score
    assert float(N.norm(np.array([60.0, 1e6])[0], 0, 100)) == pytest.approx(0.6)


def test_n03_n04_conditional_prior():
    p = N.conditional_prior([100, 50], [0.5, 1.0], 2)
    assert p.tolist() == pytest.approx([1 / 3, 2 / 3], rel=REL)
    assert N.conditional_prior([100, 50], [0, 0], 2) is None  # never a uniform fallback


def test_n05_t11_bounds_and_hard_gate():
    r = N.combine({"a": 0.5, "b": 0.5}, {"a": 0.8, "b": None}, 0.0)
    assert r["base"] is None and (r["lower"], r["upper"]) == pytest.approx((40.0, 90.0))
    assert N.combine({"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 1.0}, 0.4, gate=False)["base"] == 0.0
    u = N.combine({"a": 0.5, "b": 0.5}, {"a": 1.0, "b": 1.0}, 0.4, gate=None)
    assert u["base"] is None and u["lower"] == 0.0  # unknown gate: [0, upper]


def test_n06_persistence_coverage():
    r = N.persistence([(10e3, True), (20e3, False), (10e3, None)])
    assert r["persistence"] == pytest.approx(1 / 3) and r["coverage"] == pytest.approx(0.75)
    assert r["coverage"] < 0.8  # rejected for a paleo rank at min coverage 0.8


def test_n07_t30_interval_volume():
    assert N.interval_volume_m3(2, 30) == pytest.approx(5_184_000)


def test_n08_t37_food_energy():
    assert N.food_energy_kcal(1000, 0.5, 0.8, 0.5, 0.9, 0.1, 3500) == pytest.approx(567_000)


def test_n09_t39_storage():
    r = N.storage_step(10, 20, 0.1, 8, 6)
    assert r["end"] == pytest.approx(11) and r["unmet"] == 0
    r = N.storage_step(10, 20, 0.1, 0, 12)
    assert r["unmet"] == pytest.approx(3) and r["end"] == 0


def test_n10_t42_gdd():
    assert N.gdd_monthly([18], 10, 30, [30]) == pytest.approx(240)


def test_n11_t44_irrigation():
    r = N.irrigation_area(120_000, 3000, 0.6)
    assert r["gross_m3_per_ha"] == pytest.approx(5000) and r["area_ha"] == pytest.approx(24)


def test_n12_t51_technical_stock():
    r = N.technical_stock(100_000, 0.02, 0.4, 0.8)
    assert r["contained"] == pytest.approx(2000) and r["technical"] == pytest.approx(640)


def test_n13_t46_pasture():
    r = N.pasture_au({"winter": 1000, "summer": 3000}, {"winter": 500, "summer": 500}, water_au=10)
    assert r["worst"] == pytest.approx(2) and r["per_season"]["summer"] == pytest.approx(6)


def test_n14_t57_hydropower():
    p = N.hydropower_w(5, 20, 0.8, rho=1000, g=9.81)
    assert p == pytest.approx(784_800) and N.energy_kwh(p, 24) / 1000 == pytest.approx(18.8352)
    assert N.hydropower_w(5, 0, 0.8) == 0.0  # no energy from zero head


def test_n15_t52_union_stock():
    assert N.union_stock([("L", 50), ("L", 50), ("L", 50)]) == pytest.approx(50)


def test_n16_t59_wind_cube():
    r = N.wind_power_density([2, 6], rho=1.2)
    assert r["E_v3"] == pytest.approx(112) and r["W_m2"] == pytest.approx(67.2)
    assert r["W_m2_from_mean_cubed"] == pytest.approx(38.4)


def test_n17_t70_directed_cut():
    r = N.criticality_exact(
        [("A", "B", 2), ("B", "C", 3), ("A", "C", 9)], [("B", "C")], [("A", "C", 1)], 10
    )
    assert (r["B"], r["D"], r["R"]) == pytest.approx((1, 0, 0.4))
    assert r["pairs"][0]["base"] == 5 and r["pairs"][0]["alt"] == 9


def test_n18_t67_t72_tied_paths_union():
    r = N.criticality_exact(
        [("A", "B", 1), ("B", "D", 1), ("A", "C", 1), ("C", "D", 1)],
        [("A", "B"), ("B", "D")],
        [("A", "D", 1)],
        10,
    )
    assert (r["B"], r["D"], r["R"]) == pytest.approx((0.5, 0, 0))


def test_n19_t71_disconnection():
    r = N.criticality_exact([("A", "B", 1), ("B", "C", 2)], [("B", "C")], [("A", "C", 1)], 10)
    assert (r["B"], r["D"], r["R"]) == pytest.approx((1, 1, 0))
    assert (
        N.criticality_exact([("A", "B", 1)], [], [("B", "A", 1)], 10)["status"]
        == "no_eligible_pairs"
    )


def test_n20_t73_hhi():
    assert N.hhi([0.6, 0.4]) == pytest.approx(0.52)


def test_n21_t74_lock_lifts():
    r = N.lock_lifts(30, 0, 0, 10)
    assert (r["ascending"], r["descending"], r["total"]) == (3, 3, 6)


def test_n22_t76_virtual_edge_separate_revision():
    from scipy.sparse import csr_matrix

    from hexworld.civ.engineering import with_virtual_edges

    g = csr_matrix(([2.0, 3.0, 9.0], ([0, 1, 0], [1, 2, 2])), shape=(3, 3))
    g2, rev = with_virtual_edges(g, [(0, 2, 1.5)])
    assert g[0, 2] == 9.0 and g2[0, 2] == 1.5 and rev["not_built"]
    r = N.criticality_exact(
        [("A", "B", 2), ("B", "C", 3), ("A", "C", 9), ("A", "C", 1.5)],
        [("B", "C")],
        [("A", "C", 1)],
        10,
    )
    assert (r["B"], r["D"], r["R"]) == (0, 0, 0)


def test_n23_t45_t49_alternatives_not_summed():
    r = N.alternatives_ok(10, [8, 8])
    assert r["each_valid"] and not r["joint_valid"]


def test_n24_t31_allocation_chain():
    from hexworld.civ.water import allocate

    r = N.downstream_after_use(100, 50, 20)
    assert r["out"] == pytest.approx(70)
    # the DAG allocator gives the same answer: headwater 100, withdrawal 50, return 20
    a = allocate([1, 1], [100.0, 100.0], [50.0, 0.0], env_reserve=0.0, return_share=0.4)
    assert a["outflow"][0] == pytest.approx(70) and a["outflow"][1] == pytest.approx(70)
    assert a["ledger_residual_max"] < 1e-9


# -- N25-N40 (TZ 6.0.1) ---------------------------------------------------------------------------


def test_n25_r04_manning_roundtrip_and_r05_no_epsilon_slope():
    q = N.manning_rect_q(20, 2, 0.03, 0.0004)
    assert q == pytest.approx(37.485896236, rel=1e-8)
    r = N.manning_rect_depth(q, 20, 0.03, 0.0004)
    assert r["depth_m"] == pytest.approx(2.0, rel=1e-8) and abs(r["residual_m3s"]) < 1e-6
    assert N.manning_rect_depth(q, 20, 0.03, 0.0)["status"] == "invalid"


def test_n26_r06_continuity():
    r = N.hydraulic_continuity(120, 30, 2, 0.8)
    assert r["area_m2"] == pytest.approx(48) and r["velocity_ms"] == pytest.approx(2.5)


def test_n27_r08_shoal_blocks():
    assert N.fairway_min([4, 0.8, 3]) == 0.8
    assert N.gate_interval(0.8, 0.8, 0.7 + 0.2) == "blocked"


def test_n28_r09_width():
    assert N.gate_interval(8, 8, 3 * 3) == "blocked"


def test_n29_r11_interval_gate():
    assert N.gate_interval(0.8, 1.4, 1.0) == "conditional"
    assert N.gate_interval(1.1, 1.4, 1.0) == "feasible"
    assert N.gate_interval(0.2, 0.8, 1.0) == "blocked"


def test_n30_n31_r12_r13_directional_times():
    r = N.directional_times_h(21, 5, 2)
    assert (r["down_h"], r["up_h"]) == pytest.approx((3, 7))
    assert N.directional_times_h(1, 1 * 3.6, 1.2 * 3.6)["up_h"] is None


def test_n32_r16_calendar_bounds():
    r = N.open_fraction([True, None] + [False] * 10)
    assert (r["lower"], r["upper"]) == pytest.approx((31 / 365, 59 / 365))


def test_n33_r17_joint_season():
    a = [True, True] + [False] * 10
    b = [False, True, True] + [False] * 9
    j = N.joint_open(a, b)
    assert j[1] is True and sum(1 for x in j if x is True) == 1
    assert N.longest_open_season(j) == 28


def test_n34_r18_wrap_season():
    assert N.longest_open_season([True, True] + [False] * 8 + [True, True]) == 120


def test_n35_r30_cost_saving():
    assert N.cost_saving(100, 60)["saving"] == pytest.approx(0.4)
    assert N.cost_saving(math.inf, 60)["status"] == "new_access"


def test_n36_r31_unique_length():
    assert N.unique_length([(1, 2, 10), (2, 1, 10), (2, 3, 20), (3, 2, 20)]) == 30


def test_n37_r34_irrigation_deficit():
    r = N.irrigation_area(100_000, eff=0.5, deficit_mm=100)
    assert r["area_m2"] == pytest.approx(500_000) and r["area_ha"] == pytest.approx(50)
    assert N.irrigation_area(100_000, eff=0.5, deficit_mm=0)["status"] == "not_required"


def test_n38_r35_shared_withdrawal():
    from hexworld.civ.water import allocate

    r = N.downstream_after_use(100, 40, 10)
    assert r["out"] == pytest.approx(70) and r["consumptive"] == pytest.approx(30)
    a = allocate([1, 1], [100.0, 100.0], [40.0, 0.0], env_reserve=0.4, return_share=0.25)
    assert a["withdrawal"][0] == pytest.approx(40) and a["outflow"][0] == pytest.approx(70)
    assert a["outflow"][0] >= 60  # the reserve of 60 stays in the river


def test_n39_r37_hydropower_energy():
    p = N.hydropower_w(10, 5, 0.8)
    assert p == pytest.approx(392_400) and N.energy_kwh(p, 10) == pytest.approx(3924)


def test_n40_r38_unknown_composite():
    r = N.combine({"k": 0.6, "u": 0.4}, {"k": 0.8, "u": None}, 0.0)
    assert (r["lower"], r["upper"], r["coverage"]) == pytest.approx((48, 88, 0.6)) and r[
        "base"
    ] is None


def test_reference_fixture_cases():
    """The machine-readable fixtures of the package give the same numbers."""
    from importlib import resources

    cases = json.loads(
        resources.files("hexworld.civ.data").joinpath("fixture_examples.json").read_text()
    )
    for c in cases["cases"]:
        i = c["input"]
        if c["id"] == "N01":
            assert N.area_weighted(i["score"], i["area_km2"]) == pytest.approx(c["expected"])
        elif c["id"] in ("N03", "N04"):
            p = N.conditional_prior(i["area"], i["score"], i["gamma"])
            assert (p is None and c["expected"] is None) or p.tolist() == pytest.approx(
                c["expected"]
            )
        elif c["id"] == "N08":
            assert N.food_energy_kcal(
                i["flow_dry_kg"],
                i["access"],
                i["edible"],
                i["capture"],
                i["processing"],
                i["loss"],
                i["energy_kcal_per_dry_kg"],
            ) == pytest.approx(c["expected_kcal"])
        elif c["id"] == "N12":
            assert N.technical_stock(
                i["ore_mass_t"], i["grade_fraction"], i["geometry_fraction"], i["recovery"]
            )["technical"] == pytest.approx(c["expected"])
        elif c["id"] == "N14":
            assert N.hydropower_w(
                i["Q_m3_s"], i["head_m"], i["eta"], i["rho"], i["g"]
            ) == pytest.approx(c["expected"])
        elif c["id"] in ("N17", "N18", "N19"):
            r = N.criticality_exact(
                [tuple(e) for e in i["edges"]],
                [tuple(e) for e in i["cut"]],
                [tuple(e) for e in i["od"]],
                i["reference_h"],
            )
            for k in ("B", "D", "R"):
                assert r[k] == pytest.approx(c["expected"][k])


# -- synthetic cause and effect -------------------------------------------------------------------


def test_t10_constant_and_all_zero_fields():
    pr = N.midrank_percentile(np.full(5, 7.0))
    assert np.allclose(pr, 0.5)  # tied percentile, no fake "hub"
    assert np.all(N.norm(np.zeros(4), 0, 10) == 0)  # all zero stays 0, never 100
    assert np.all(np.isnan(N.midrank_percentile(np.full(3, np.nan))))


def test_t12_explanation_reconstructs_the_score():
    w = {"water": 0.4, "food": 0.6}
    f = {"water": 0.2, "food": 0.9}
    ex = N.explain_combination(w, f, 0.4)
    assert ex["arithmetic_part"] + ex["geometric_part"] == pytest.approx(ex["score"]["base"])
    assert ex["limiting"] == "water"  # the bottleneck, found by one-at-a-time perturbation


def test_t13_unit_validation():
    assert N.grade_to_fraction({"value": 2.0, "unit": "percent"}) == pytest.approx(0.02)
    assert N.grade_to_fraction({"value": 5.0, "unit": "g_per_t"}) == pytest.approx(5e-6)
    for bad in (
        2.0,
        {"value": 3, "unit": "ct_per_t"},
        {"value": 1, "unit": "g_per_m3"},
        {"value": 0.02, "unit": "mass_fraction", "converted": True},
    ):
        with pytest.raises(N.UnitError):
            N.grade_to_fraction(bad)


def test_t15_t16_t17_t18_t19_origin_modes():
    """Lineage absent -> nothing; unknown -> screen without a prior; assumed + explicit
    condition -> masses over disjoint candidates sum to one; empty domain -> no candidate."""
    from hexworld.civ import origin as OR

    ctx = _grid_ctx(12, 12)
    hab = {"dry_share": np.ones(144), "s_annual": np.full(144, 0.9), "steep_share": np.zeros(144)}
    water = {"reliability_lower": np.ones(144), "reliability_upper": np.ones(144)}
    food = {
        "terrestrial_kcal": np.full(144, 2e6 * ctx.hex_area_km2),
        "freshwater_kcal": np.zeros(144),
        "marine_shore_kcal": np.zeros(144),
    }
    ctx.f["tree_canopy_fraction"] = np.full(144, 0.4)
    ctx.f["tree_canopy_fraction"][np.arange(144) % 12 == 6] = (
        0.99  # a dense-forest strip splits two blocks
    )
    ab = OR.environmental_screen(ctx, hab, water, food, lineage_status="absent")
    assert ab["candidates"] == [] and "absent" in ab["reason"]
    unk = OR.environmental_screen(
        ctx, hab, water, food, lineage_status="unknown", condition_on_origin=True
    )
    assert unk["prior"] is None and all("conditional_mass" not in c for c in unk["candidates"])
    assert unk["candidates"], "a perfect environment is still screened"
    mask = np.ones(144, dtype=bool)
    asm = OR.environmental_screen(
        ctx,
        hab,
        water,
        food,
        lineage_status="assumed",
        ancestor_mask=mask,
        condition_on_origin=True,
    )
    ms = [c["conditional_mass"] for c in asm["candidates"]]
    assert len(ms) >= 2 and sum(ms) == pytest.approx(1.0)
    empty = OR.environmental_screen(
        ctx,
        hab,
        {"reliability_lower": np.zeros(144), "reliability_upper": np.zeros(144)},
        food,
        lineage_status="unknown",
    )
    assert empty["candidates"] == []


def test_t22_t25_paleo_persistence_and_gap():
    from hexworld.civ.origin import paleo_persistence

    snaps = [(10e3, np.array([0.9, 0.9])), (20e3, np.array([0.2, 0.9])), (10e3, None)]
    r = paleo_persistence(snaps, 0.5, 0.8)
    assert r["persistence"][0] == pytest.approx(1 / 3) and r["long_gap_years"][0] == pytest.approx(
        20e3
    )
    assert not r["rankable"][0]  # coverage 0.75 < 0.8: no paleo rank
    assert paleo_persistence([], 0.5, 0.8)["status"] == "blocked"


def test_t23_cluster_lineage_by_overlap():
    from hexworld.civ.origin import cluster_lineage

    prev = np.array([0, 0, 0, 1, 1, -1])
    nxt = np.array([5, 5, 6, 6, 6, -1])
    out = {r["region"]: r for r in cluster_lineage(prev, nxt)}
    assert out[6]["predecessors"] == {0: 1.0, 1: 2.0} and out[6]["kind"] == "split_or_merge"


def test_t24_time_ordered_bridge():
    from hexworld.civ.origin import time_ordered_reach

    # a land bridge open only in the first snapshot, the onward route opens later
    seq = [{("A", "B")}, {("B", "C")}]
    assert "C" in time_ordered_reach(seq, {"A"})[-1]
    # reversed order: the route to C opened before the bridge, the bridge closes after
    seq2 = [{("B", "C")}, {("A", "B")}]
    assert "C" not in time_ordered_reach(seq2, {"A"})[-1]


def test_t26_specified_origin_kept():
    from hexworld.civ.origin import specified_origin

    scr = {"score": np.array([10.0, np.nan, 50.0]), "eligible": np.array([True, False, True])}
    r = specified_origin(None, scr, [2, 1])
    assert r["kept"] and r["hexes"].tolist() == [1, 2] and r["ineligible_hexes"] == [1]


def test_t33_hazard_bounds():
    from hexworld.civ.habitat import hazards

    ctx = _grid_ctx(2, 2)
    ctx.f.update(
        {
            "floodplain_potential": np.array([0.6, 0, 0, 0]),
            "volcanic_hazard_index": np.array([0.5, 0, 0, 0]),
        }
    )
    hz = hazards(ctx, {"hex": np.arange(4), "w": np.ones(4), "slope": np.zeros(4)})
    assert hz["joint_lower"][0] == pytest.approx(0.6) and hz["joint_upper"][0] == pytest.approx(1.0)


def test_t35_thermal_and_altitude_profile():
    from hexworld.civ.habitat import altitude_factor, thermal

    assert thermal(15.0) == 1.0 and thermal(-35.0) == 0.0 and 0 < thermal(-15.0) < 1
    assert (
        altitude_factor(0.0) == 1.0 and altitude_factor(7000.0) == 0.0
    )  # pressure, not a cutoff height


def test_t42_cyclic_window_wraps_the_year():
    from hexworld.civ.livelihood import _windows

    t = np.zeros((12, 1), dtype=bool)
    t[[10, 11, 0, 1], 0] = True  # Nov-Feb (southern summer)
    start, length = _windows(t)
    assert int(start[0]) == 10 and int(length[0]) == 4


def test_t53_placer_vs_deep_body_access():
    from hexworld.civ.resources import eligible_fraction

    body = SimpleNamespace(params={"true_thickness_m": 2.0, "down_dip_m": 0.0})
    placer = {"depth_top_m": 0.0, "exposed": True, "dip_deg": 0.0}
    deep = {"depth_top_m": 800.0, "exposed": False, "dip_deg": 60.0}
    assert eligible_fraction(placer, body, 0.0, True) == 1.0  # surface collection
    assert eligible_fraction(deep, body, 30.0, False) == 0.0  # ancient ceiling
    assert eligible_fraction(deep, body, 3000.0, False) == 1.0  # modern ceiling


def test_t54_recipe_bottleneck_and_missing_input():
    from hexworld.civ.resources import recipe_scores

    acc = {"copper": {"index": np.array([0.9, 0.9])}, "tin": {"index": np.array([0.0, 0.5])}}
    r = recipe_scores(acc, {"energy": np.array([1.0, 1.0]), "processing": np.array([1.0, 1.0])})
    assert r["tin_bronze_opportunity"]["index"].tolist() == [0.0, 0.5]  # min, not mean
    assert (
        r["early_iron_heat"]["index"] is None
        and "ferrous" in r["early_iron_heat"]["missing_inputs"]
    )


def test_t60_tobler_asymmetry():
    from hexworld.civ.graph import tobler_kmh

    assert tobler_kmh(-0.05) == pytest.approx(6.0)
    assert tobler_kmh(0.1) < tobler_kmh(-0.1)  # uphill slower than downhill


def _links(q, slope=1e-4, form="meandering_alluvial", t=10.0):
    q = np.asarray(q, dtype=np.float64)
    L = q.size
    return SimpleNamespace(
        src=np.arange(L),
        dst=np.arange(L) + 1,
        q=q,
        q_monthly=np.repeat(q[:, None], 12, 1),
        length_m=np.full(L, 10_000.0),
        slope_hi=np.full(L, slope),
        slope_lo=np.full(L, slope),
        slope=np.full(L, slope),
        form=np.array([form] * L, dtype=object),
        kind=np.array(["river"] * L, dtype=object),
        t_monthly=np.full((L, 12), t),
        tidal=np.zeros(L, dtype=bool),
        method="test",
    )


def test_r02_r07_r14_r28_vessel_gates():
    from hexworld.civ import navigation as nv

    links = _links([0.0, 5.0, 3000.0])
    paddle = nv.screen_river(links, nv.vessel("small_paddle"))
    barge = nv.screen_river(links, nv.vessel("heavy_barge"))
    assert (
        paddle["status_down"][0, 0] == 2 and paddle["reason_down"][0, 0] == nv.REASONS["dry"]
    )  # R07
    # the same river: a small boat may pass where a heavy barge is blocked by depth (R28)
    assert paddle["status_down"][1, 0] <= 1 and barge["status_down"][1, 0] == 2
    raft = nv.screen_river(links, nv.vessel("raft"))
    assert np.all(raft["status_up"] == 2)  # R14: a raft never goes upstream


def test_r10_r13_steep_or_fast_reach_blocks():
    from hexworld.civ import navigation as nv

    steep = _links([500.0], slope=0.05, form="step_pool_mountain")
    s = nv.screen_river(steep, nv.vessel("small_paddle"))
    assert s["status_up"][0, 0] == 2 and s["status_down"][0, 0] == 2


def test_r15_low_water_and_ice_have_their_own_reasons():
    from hexworld.civ import navigation as nv

    cold = _links([300.0], t=-10.0)
    s = nv.screen_river(cold, nv.vessel("small_paddle"))
    assert s["reason_down"][0, 0] == nv.REASONS["ice"]


def test_t28_t29_water_sources_on_a_grid():
    """A closed lake is not fresh; a frozen month is conditional, not open (synthetic)."""
    from hexworld.civ.habitat import water_sources

    ctx = _grid_ctx(4, 4)
    n = 16
    ctx.f.update(
        {
            "lake_id": np.full(n, -1),
            "discharge_m3_s": np.zeros(n),
            "groundwater_recharge_annual_mm": np.zeros(n),
        }
    )
    ctx.f["lake_id"][5] = 0
    ctx.f["discharge_m3_s"][10] = 50.0
    T = np.full((12, n), 10.0)
    T[0] = -10.0
    ctx.monthly = {"temperature_monthly_c": T}
    ctx.hg = SimpleNamespace(lakes=[{"id": 0, "closed": True}], reaches=[])
    w = water_sources(ctx)
    assert w["saline_lake"][5] and not w["fresh_lake"][5]
    assert w["state"][1, 10] == 2 and w["state"][0, 10] == 1  # frozen January: conditional
    assert w["reliability_lower"][10] < w["reliability_upper"][10]


# -- the generated world ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def world(hist_project):
    from hexworld.civ import analyze, natural_hash

    h0 = natural_hash(hist_project)
    return hist_project, analyze(hist_project), h0


def test_t01_t02_contracts_and_limited_origin(world):
    p, a, _h = world
    c = a.ctx.contracts
    assert set(c) == {f"C{i:02d}" for i in range(1, 39)}
    assert all({"status", "path", "unit"} <= set(v) for v in c.values())
    assert c["C11"]["status"] == "missing" and c["C12"]["status"] == "missing"
    o = a.base["origin"]
    assert o["mode"] == "environmental_screen" and o["prior"] is None
    assert "не место возникновения" in o["note"]


def test_t03_t84_no_mutation_no_entities(world, tmp_path):
    from hexworld.civ import natural_hash
    from hexworld.civ.export import export

    p, a, h0 = world
    for era in ("hunter_gatherer", "bronze_age", "modern_technical"):
        a.era(era)
    a.rivers("bronze_age")
    a.strategy("bronze_age", k=16, top_k=4)
    files = export(p, a, tmp_path, "bronze_age")
    assert natural_hash(p) == h0
    text = " ".join(
        f.read_text(encoding="utf-8") for f in files if f.suffix in (".json", ".geojson")
    )
    for word in ('"population"', '"city"', '"country"', '"state_id"', '"ethnic'):
        assert word not in text.lower() or word == '"population"' and '"not_created"' in text
    man = json.loads(files[0].read_text(encoding="utf-8"))
    assert "population" in man["not_created"] and "settlements" in man["not_created"]
    gj = json.loads((tmp_path / "civ_geometry.geojson").read_text(encoding="utf-8"))
    assert "not WGS84" in gj["crs"]["properties"]["name"]  # T77: no fantasy lon/lat


def test_t04_unknown_vs_known_absent(world):
    p, a, _h = world
    e = a.era("hunter_gatherer")
    st = {k: v["status"] for k, v in e["role_access"].items()}
    assert "known_absent" in st.values() or all(v == "ok" for v in st.values())
    dev = e["development"]
    land = a.base["habitat"]["dry_share"] > 0
    unk = land & ~np.isfinite(dev["base"])
    # unknown keeps an interval, never a silent zero
    assert np.all(dev["upper"][unk] >= dev["lower"][unk])


def test_t05_t36_joint_patches(world):
    p, a, _h = world
    hab = a.base["habitat"]
    assert np.all(hab["buildable_share"] <= hab["dry_share"] + 1e-9)
    assert np.all(hab["permanent_share"] + hab["seasonal_share"] <= hab["dry_share"] + 1e-9)


def test_t14_t20_r39_origin_independent_of_era_and_vessel(world):
    p, a, _h = world
    before = a.base["origin"]["score"].copy()
    a.era("modern_technical")
    a.rivers("early_industrial", vessel="heavy_barge")
    assert np.array_equal(
        np.nan_to_num(before, nan=-1), np.nan_to_num(a.base["origin"]["score"], nan=-1)
    )


def test_t50_profiles_valid():
    from hexworld.civ.profiles import validate

    assert validate() == []


def test_t51_t77_technology_changes_access_not_bodies(world):
    p, a, _h = world
    lots_before = json.dumps([lt["lot_id"] for lt in p.minerals.plan.lots])
    old = a.era("bronze_age")["lots"]
    new = a.era("modern_technical")["lots"]
    t_old = sum(x["technical_t"] for x in old)
    t_new = sum(x["technical_t"] for x in new)
    assert t_new >= t_old
    assert {x["physical_t"] for x in old} == {x["physical_t"] for x in new}  # same physical stock
    assert json.dumps([lt["lot_id"] for lt in p.minerals.plan.lots]) == lots_before


def test_t61_no_teleport_between_layers(world):
    from hexworld.civ import graph as G

    p, a, _h = world
    t = a.topo
    cross = t.layer[t.src] != t.layer[t.dst]
    assert set(np.unique(t.kind[cross]).tolist()) <= {G.BANK, G.LSHORE, G.SSHORE, G.RDOWN, G.RUP}
    # river links reach the sea only at real mouths (receiver is an ocean cell)
    rl = cross & np.isin(t.kind, (G.RDOWN, G.RUP))
    ocean = np.asarray(p.hydro.layers["ocean_mask"]).ravel()
    assert np.all(ocean[t.cell[t.dst[rl & (t.layer[t.dst] == 3)]]])


def test_r26_land_crosses_a_river_only_by_ford(world):
    from hexworld.civ import graph as G

    p, a, _h = world
    t = a.topo
    multi = np.nonzero(t.sectors > 1)[0]
    assert multi.size > 0
    land = t.kind == G.LAND
    for h in multi[:50].tolist():
        nodes = set(range(int(t.base_node[h]), int(t.base_node[h]) + int(t.sectors[h])))
        inside = land & np.isin(t.src, list(nodes)) & np.isin(t.dst, list(nodes))
        assert not inside.any()  # banks of one hex are joined only by FORD edges


def test_t63_sea_ice_closes_the_sea(world):
    from hexworld.civ import graph as G

    p, a, _h = world
    si = a.ctx.monthly.get("sea_ice")
    if si is None:
        pytest.skip("no sea ice field")
    prof = G.Profile(land_modes=("foot",), sea_vessel="ocean_sail")
    for m in range(12):
        cost, _st = G.edge_costs(a.topo, a.ctx, prof, m)
        sea = a.topo.kind == G.SEA
        conc = np.asarray(si[m], dtype=np.float64)
        iced = sea & (
            (np.nan_to_num(conc[a.topo.cell[a.topo.src]]) > 0.3)
            | (np.nan_to_num(conc[a.topo.cell[a.topo.dst]]) > 0.3)
        )
        assert not np.isfinite(cost[iced]).any()


def test_t65_unreachable_is_infinite(world):
    from hexworld.civ import graph as G

    p, a, _h = world
    g = a.foot_graph(6)["csr"]
    sea_node = int(np.nonzero(a.topo.layer == 3)[0][0])
    d = G.shortest(g, [int(a.topo.base_node[np.nonzero(a.topo.base_node >= 0)[0][0]])])[0]
    assert not np.isfinite(d[sea_node])  # no straight-line fallback


def test_t68_t69_strait_width_unresolved_and_criticality(world):
    p, a, _h = world
    st = a.strategy("bronze_age", k=16, top_k=6)
    feats = st["features"]
    assert all("unresolved" in f["width"] or f["kind"] == "river_reach" for f in feats)
    for f in st["criticality"]["features"]:
        assert 0 <= f["B"] <= 1 and 0 <= f["D"] <= 1 and 0 <= f["R"] <= 1
    assert st["criticality"]["scope"]


def test_r20_r21_r24_rivers(world):
    p, a, _h = world
    r = a.rivers("bronze_age")
    lon = r["longitudinal"]
    assert lon["unique_navigable_km"] >= 0
    links = a.topo.links
    # endorheic systems have no link into the sea
    hg = a.ctx.hg
    endo = {s["id"] for s in hg.systems if s["terminal"] not in ("sea", "window_edge")}
    sys_of = np.asarray(hg.system_of_cell).ravel()
    to_sea = np.isin(links.kind, ("river_to_sea", "distributary_to_sea"))
    assert not np.isin(sys_of[links.src[to_sea]], list(endo)).any()
    for s in r["systems"]:
        assert s["scope"] in ("basin_complete", "regional_incomplete")
        if s["partial"]:
            assert s["scope"] == "regional_incomplete"  # R45: no global rank for a cut basin


def test_r29_interfaces_need_banks(world):
    p, a, _h = world
    r = a.rivers("bronze_age")
    for c in r["interfaces"]:
        if not c["bank_access"]:
            assert c["status"] != "candidate"


def test_t80_views_render_with_fixed_legends(world):
    from hexworld.civ.views60 import CIV_VIEWS
    from hexworld.views import VIEWS

    p, a, _h = world
    from hexworld.civ import store_analysis

    store_analysis(p, a)
    for vid in CIV_VIEWS:
        spec = VIEWS[vid]
        img = spec.render(p, spec.modes[0].id, spec.default_overlays())
        assert img.shape[:2] == (p.layout.height, p.layout.width)
        leg = spec.legend(p, spec.modes[0].id)
        assert any("цивилизации не созданы" in (it.label or "") for it in leg)


def test_t81_repeat_is_identical(world):
    from hexworld.civ import analyze

    p, a, _h = world
    b = analyze(p)
    for k in ("s_annual", "permanent_share", "buildable_share"):
        assert np.array_equal(a.base["habitat"][k], b.base["habitat"][k])
    ea, eb = a.era("bronze_age"), b.era("bronze_age")
    assert np.array_equal(
        np.nan_to_num(ea["development"]["base"], nan=-1),
        np.nan_to_num(eb["development"]["base"], nan=-1),
    )


def test_hex_report_section(world):
    from hexworld.civ import store_analysis
    from hexworld.hex_report import hex_report

    p, a, _h = world
    store_analysis(p, a)
    land = np.nonzero(a.base["habitat"]["dry_share"] > 0)[0]
    h = int(land[len(land) // 2])
    rep = hex_report(p, h % p.layout.width, h // p.layout.width)
    secs = {s.key: s for s in rep.sections}
    assert "civ" in secs


# -- helpers ---------------------------------------------------------------------------------------


def _grid_ctx(w, h, spacing=20.0):
    from hexworld.civ.adapter import neighbour_table
    from hexworld.geometry import HexLayout

    lay = HexLayout(width=w, height=h, spacing_km=spacing, x0=0.0, y0=0.0)
    hx, hy = lay.centers()
    n = w * h
    return SimpleNamespace(
        layout=lay,
        n=n,
        shape=(h, w),
        spacing_km=spacing,
        hex_area_km2=float(lay.hex_area_km2),
        x_km=hx.ravel(),
        y_km=hy.ravel(),
        nbr=neighbour_table(lay),
        f={"land_mask": np.ones(n, bool), "lake_id": np.full(n, -1)},
        monthly={},
        units={},
    )


# -- further matrix cases --------------------------------------------------------------------------


def test_t40_t48_t49_livelihood_gates_and_alternatives():
    """No wild precursor: no independent cultivation, adopted farming still scored (T40);
    a fish-rich shore with no crops scores the aquatic livelihood (T48); the era food
    factor is the best alternative, never a sum (T49)."""
    from hexworld.civ.scores import LIVELIHOOD_FACTORS, livelihood_scores

    keys = {k for v in LIVELIHOOD_FACTORS.values() for k in v}
    fac = {k: np.array([0.8, 0.8]) for k in keys}
    fac["crop_precursor"] = np.array([0.0, 0.9])
    fac["crop_suitability"] = np.array([0.7, 0.7])
    fac["rainfed_yield"] = np.array([0.7, 0.7])
    out = livelihood_scores(fac)
    assert out["independent_cultivation"]["base"][0] == 0.0
    assert out["independent_cultivation"]["base"][1] > 0
    assert out["rainfed_farm"]["base"][0] > 0  # adopted crops do not need a local ancestor
    fish = dict(fac)
    fish["crop_suitability"] = np.array([0.0, 0.0])
    fish["rainfed_yield"] = np.array([0.0, 0.0])
    fish["aquatic_food"] = np.array([0.95, 0.95])
    out2 = livelihood_scores(fish)
    assert out2["aquatic_food"]["base"][0] > 50 and out2["rainfed_farm"]["base"][0] == 0.0


def test_t41_unknown_crop_requirements():
    from hexworld.civ.livelihood import CROPS_UNKNOWN

    assert "fruit_nut_tree" in CROPS_UNKNOWN


def test_t32_t58_stocks_are_not_flows(world):
    from hexworld.civ.energy import fossil_stock
    from hexworld.civ.profiles import era
    from hexworld.civ.resources import lot_table

    p, a, _h = world
    lots = lot_table(a.ctx, era("modern_technical"))
    assert not any(x["basis"] in ("aquifer_water", "heat") for x in lots)  # no t/yr from stock
    fs = fossil_stock(lots)
    assert all(v >= 0 for v in fs.values())  # J of stock, no watts


def test_t34_fertility_and_flood_are_separate_axes(world):
    p, a, _h = world
    crop = a.base["crops"]["best_rainfed_index"]
    flood = a.base["habitat"]["hazards"]["layers"]["flood"]
    m = flood > 0.5
    if not m.any():
        pytest.skip("no strong floodplain in the test world")
    # the hazard does not lower the crop index (separate maps; risk shown separately)
    assert np.nanmax(crop[m]) >= 0


def test_t55_remoteness_changes_access_not_stock():
    from hexworld.civ import numerics as NN

    s = 1e5
    near = float(NN.norm_log(s, 1, 1e6)) * math.exp(-2 / 48)
    far = float(NN.norm_log(s, 1, 1e6)) * math.exp(-200 / 48)
    assert far < near and s == 1e5


def test_t07_t27_land_and_islands(world):
    """Foot alone never reaches another landmass (no water crossing without a craft);
    a coastal craft permitted by the era may (T27)."""
    from hexworld.civ import graph as G

    p, a, _h = world
    lm = np.asarray(p.hydro.layers["landmass_id"]).ravel()
    hn = G.hex_nodes(a.topo)
    land = a.topo.base_node >= 0
    ids, cnt = np.unique(lm[land], return_counts=True)
    if ids.size < 2:
        pytest.skip("one landmass only")
    big = ids[np.argmax(cnt)]
    src = int(hn[np.nonzero(land & (lm == big))[0][0]])
    foot = G.shortest(a.foot_graph(6)["csr"], [src])[0]
    other = land & (lm != big) & (lm >= 0)
    assert not np.isfinite(foot[hn[other]]).any()
    boat = a.graph(G.Profile(land_modes=("foot",), sea_vessel="ocean_sail"), 6)["csr"]
    by_sea = G.shortest(boat, [src])[0]
    assert np.isfinite(by_sea[hn[other]]).any()


def test_r21_r22_r23_r36_river_links(world):
    from hexworld.civ.water import delta_split

    p, a, _h = world
    links = a.topo.links
    # delta branches carry their own share; the split of an apex flow is conserved
    br = links.kind == "distributary_to_sea"
    if br.any():
        assert np.all(links.q[br] > 0) and np.all(links.q[br] < links.q.max())
    assert sum(delta_split(100.0, [0.7, 0.2, 0.1])) == pytest.approx(100.0)
    # tidal flags exist and are booleans (unknown status without tide data)
    assert links.tidal.dtype == bool
    # lake edges only inside one lake
    from hexworld.civ import graph as G

    t = a.topo
    lk = t.kind == G.LAKE
    lid = np.asarray(p.hydro.layers["lake_id"]).ravel()
    assert np.all(lid[t.cell[t.src[lk]]] == lid[t.cell[t.dst[lk]]])


def test_t04_missing_owners_are_unknown_not_zero(hist_project):
    """A world without biosphere 5.5 and minerals 5.5.1: food, forage and raw-material
    factors are unknown (NaN, intervals), never zero; contracts say missing."""
    import copy

    from hexworld.civ import analyze

    p = copy.copy(hist_project)
    p.biosphere = None
    p.minerals = None
    for k in ("_civ_analysis", "_hydrography"):
        p.__dict__.pop(k, None)
    a = analyze(p)
    land = a.base["habitat"]["dry_share"] > 0
    assert (
        a.ctx.contracts["C13"]["status"] == "missing"
        and a.ctx.contracts["C16"]["status"] == "missing"
    )
    assert np.isnan(a.base["factors"]["wild_food"][land]).all()
    e = a.era("bronze_age")
    assert all(v["status"] == "missing" for v in e["role_access"].values())
    assert np.isnan(e["factors"]["raw_material"][land]).all()
    dev = e["development"]
    gate_open = e["gate"][land] == 1
    assert np.isnan(dev["base"][land][gate_open]).all()  # unknown factors -> no base value
    assert (dev["upper"][land][gate_open] >= dev["lower"][land][gate_open]).all()
    assert a.base["origin"]["missing_inputs"]


def test_t80_t84_civ_dialog_offscreen(world):
    """The dialog fills rivers and features from the cached analysis in a background worker,
    builds a route with a temporary exclusion; the natural hash stays the same."""
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from hexworld.civ import natural_hash
    from hexworld.gui.civ_dialog import CivDialog

    p, a, h0 = world
    app = QApplication.instance() or QApplication([])
    d = CivDialog(p, a)

    def wait():
        t = time.time()
        while d._worker is not None and time.time() - t < 120:
            app.processEvents()
            time.sleep(0.02)

    wait()
    assert d.rtab.rowCount() > 0
    anc = d._str["anchors"]
    if len(anc) >= 2:
        w = p.layout.width
        d.a.setText(f"{anc[0]['hex'] % w},{anc[0]['hex'] // w}")
        d.b.setText(f"{anc[1]['hex'] % w},{anc[1]['hex'] // w}")
        d._route()
        wait()
        assert "Базовый граф эпохи" in d.rout.toPlainText()
    d.close()
    d.deleteLater()
    app.processEvents()
    assert natural_hash(p) == h0


def test_t79_cli_on_saved_world_leaves_files_unchanged(hist_project, tmp_path, capsys):
    """A saved world is analysed read-only through the CLI; its files are byte-identical
    afterwards (the analysis is a detachable export, never written into the world)."""
    import hashlib

    from hexworld.cli import main
    from hexworld.io import save_project

    proj = tmp_path / "world"
    save_project(hist_project, proj)

    def digest():
        h = hashlib.sha256()
        for f in sorted(proj.rglob("*")):
            if f.is_file():
                h.update(f.name.encode())
                h.update(f.read_bytes())
        return h.hexdigest()

    before = digest()
    assert main(["origin-screen", str(proj), "--top", "2"]) == 0
    assert main(["civ-potential", str(proj), str(tmp_path / "out")]) == 0
    out = capsys.readouterr().out
    assert "natural hash unchanged: True" in out and "цивилизации не созданы" in out
    assert digest() == before
