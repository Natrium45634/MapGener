"""Regressions of the user's mineral issue log v1.6 (MIN-01/02/03/04/05/11/14/20/21/24/26/
28/29): synthetic fixtures of each branch plus the independent checks on a generated world."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hexworld.minerals.catalog import load
from hexworld.minerals.fluids import GAS_DENSITY_T_M3, unconventional_in_place
from hexworld.minerals.plan import (
    MIN_RESIDUAL_ROCK,
    NODULE_DRY_RHO,
    MineralPlan,
    _rescale_lot,
    close_phases,
)
from hexworld.minerals.stage import audit_plan, drop_inventory


def test_t01_min01_phase_fractions_are_closed():
    cat = load()
    g = {"feldspar": 0.91, "mica": 0.12, "quartz": 0.42}  # 145 % of one dry rock (MIN-01)
    c = close_phases(g, cat)
    assert c is not None
    closed = {k: v * c["factor"] for k, v in g.items()}
    assert sum(closed.values()) == pytest.approx(1.0 - MIN_RESIDUAL_ROCK)
    assert closed["feldspar"] / closed["quartz"] == pytest.approx(0.91 / 0.42)  # ratios kept
    assert close_phases({"barite": 0.5, "fluorite": 0.2}, cat) is None  # nothing to close


def test_t54_evaporite_phases_closed():
    c = close_phases({"salt": 0.95, "potash": 0.2, "gypsum": 0.1}, load())
    assert c is not None and c["sum_before"] == pytest.approx(1.25)


@pytest.mark.parametrize("u", [0.0, 0.5, 1.0])
def test_t03_t04_min02_hydrocarbons_limited_by_source_and_pores(u):
    rock = 5.0e12
    oil = unconventional_in_place("tight_oil", rock, 0.586, u, u, u)
    assert oil["mass_t"] == pytest.approx(min(oil["source_limit_t"], oil["storage_limit_t"]))
    assert oil["mass_fraction_of_rock"] < 0.02  # was 83.6 % (MIN-02)
    assert oil["generated_t"] == pytest.approx(rock * oil["toc"] * 0.45 * 0.586)
    assert "gas_content_m3_per_t" not in oil
    gas = unconventional_in_place("shale_gas", rock, 0.8, u, u, u)
    assert gas["mass_fraction_of_rock"] < 0.005
    assert gas["standard_m3"] == pytest.approx(gas["mass_t"] / GAS_DENSITY_T_M3)


def test_t06_min04_nodule_dry_abundance_is_a_monolayer():
    for d in (0.02, 0.06):
        for cov in (0.2, 0.6):
            kg_m2 = cov * NODULE_DRY_RHO * math.pi * d / 6.0
            assert 2.0 < kg_m2 < 30.0  # dry kg/m², not a solid 12 cm slab (48–144 before)


def _plan_with_lot(scale_src=1e9):
    plan = MineralPlan(seed="t")
    plan.systems.append(
        {
            "system_id": "S1",
            "province_id": "P1",
            "model_id": "X",
            "volume_m3": 100.0,
            "rock_t": 300.0,
        }
    )
    plan.ledger.open("src", "source:P1", "Cu", scale_src, "initial")
    plan.ledger.transfer("form/Cu", "source:P1", "L1", "Cu", 3.0)
    plan.ledger.open("form/Se", "L1", "Se", 3.0 * 1e-4, "generated")
    plan.lots.append(
        {
            "lot_id": "L1",
            "system_id": "S1",
            "body_id": None,
            "rock_t": 300.0,
            "model_id": "X",
            "volume_m3": 100.0,
            "grades": {"Cu": 0.01, "Se": 1e-6},
            "typed_grades": {
                "Cu": {"value": 1.0, "unit": "percent"},
                "Se": {"value": 1.0, "unit": "ppm", "primary_host": "Cu", "trace_ratio": 1e-4},
            },
            "contained": {"Cu": 3.0, "Se": 3.0e-4},
            "unit_basis": "dry_rock",
        }
    )
    return plan


def test_t07_t26_min03_trace_follows_the_resize():
    plan = _plan_with_lot()
    _rescale_lot(plan, plan.lots[0], 157.0)
    lot = plan.lots[0]
    assert lot["contained"]["Cu"] == pytest.approx(3.0 * 157.0)
    assert lot["contained"]["Se"] == pytest.approx(lot["contained"]["Cu"] * 1e-4)
    for com, g in lot["grades"].items():
        assert lot["contained"][com] == pytest.approx(g * lot["rock_t"])
    assert plan.ledger.validate()["ok"]


def test_min03_short_source_caps_the_grade_not_the_view():
    plan = _plan_with_lot(scale_src=3.0 + 10.0)  # only 10 t more Cu available
    _rescale_lot(plan, plan.lots[0], 157.0)
    lot = plan.lots[0]
    assert lot["contained"]["Cu"] == pytest.approx(13.0)
    assert lot["grades"]["Cu"] * lot["rock_t"] == pytest.approx(13.0)
    assert lot["contained"]["Se"] == pytest.approx(13.0 * 1e-4)


def test_t19_min14_rejected_system_leaves_no_orphans():
    plan = _plan_with_lot()
    s = plan.systems.pop()
    drop_inventory(plan, {"S1": s}, "below max_depth_m")
    assert plan.lots == [] and plan.estimates == []
    assert plan.rejected_inventory and plan.rejected_inventory[0]["lot_id"] == "L1"
    assert plan.ledger.validate()["ok"]  # the mass moved to rejected:S1, not deleted
    assert plan.ledger.balance("rejected:S1", "Cu") == pytest.approx(3.0)


def test_t52_min28_vertical_vein_footprint_has_area():
    from hexworld.minerals.bodies import make_body
    from hexworld.minerals.export import _footprint

    b = make_body(
        "vein",
        "B",
        "S",
        (1000.0, 2000.0, -50.0),
        strike_deg=30.0,
        dip_deg=89.99,
        params={"length_m": 126.4, "down_dip_m": 87.6, "true_thickness_m": 0.876},
    )
    ring = np.array(_footprint(b))
    assert len(ring) >= 4 and (ring[0] == ring[-1]).all()
    x, y = ring[:, 0] * 1000.0, ring[:, 1] * 1000.0
    area = 0.5 * abs(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1]))
    assert area >= 0.9 * 126.4 * 0.876  # length × true thickness, not a zero-width line


def test_min11_lake_aridity_comes_from_the_shore():
    from hexworld.minerals.features import fill_from_neighbours

    v = np.full((5, 5), 0.2)
    v[2, 2] = np.nan
    out = fill_from_neighbours(v.ravel(), (5, 5), np.ones(25, bool))
    assert out[12] == pytest.approx(0.2)
    out = fill_from_neighbours(v.ravel(), (5, 5), np.zeros(25, bool))
    assert np.isnan(out[12])  # outside the allowed area: still unknown


def test_on_a_world_independent_checks_pass(hist_project):
    from hexworld.minerals.stage import run_minerals

    m = run_minerals(hist_project.config, hist_project)
    c = audit_plan(m.plan)
    assert {k: v for k, v in c.items() if isinstance(v, int)} == {
        "phase_overflow": 0,
        "grade_mass_mismatch": 0,
        "volume_mismatch": 0,
        "orphan_lots": 0,
        "orphan_bodies": 0,
    }
    for s in m.plan.systems:
        assert s["environment"] in ("land", "subglacial", "shelf_seabed", "deep_seabed")
    from hexworld.minerals.secondary551 import discovery_view

    for d in discovery_view(m.plan, m.plan.seed):
        if d["environment"].endswith("seabed"):
            assert d["found_by"] not in ("outcrop", "float / stream sediment")
    # MIN-26: the regional inventory covers the whole eligible area, not 12 fixed slabs
    inv = m.plan.report.get("regional_inventory", {})
    assert inv, "no regional inventory"
    for _mid, rec in inv.items():
        assert rec["eligible_km2"] > 0 and rec["regions"] >= 1
    for mid in inv:
        lots = [lot for lot in m.plan.lots if lot["model_id"] == mid]
        assert len(lots) <= 60


def test_min24_active_weathering_profile_is_not_stripped(hist_project):
    from types import SimpleNamespace

    from hexworld.minerals.plan import _profile_exhumation

    n = 4
    ctx = SimpleNamespace(seed="s", n=n, erosion_total_m=np.full(n, 3000.0))
    F = {"weathering_long": np.array([1.0, 0.0, 1.0, 0.0]), "weathering_any": np.ones(n)}
    pc = SimpleNamespace(ctx=ctx, F=F, history_ma=30.0)
    assert _profile_exhumation(pc, "NI_LATERITE", 0, 0, "P", 5.0) == 0.0
    e = _profile_exhumation(pc, "NI_LATERITE", 1, 0, "P", 5.0)
    assert 0.0 <= e <= 3000.0 / 30.0 * 5.0  # only erosion since it stopped, ≤ age × rate


def test_t55_min25_clay_hosted_ree_is_dispersed_not_a_placer(hist_project):
    from hexworld.minerals.placers import NO_HEAVY_MINERAL_SOURCES
    from hexworld.minerals.stage import run_minerals

    m = run_minerals(hist_project.config, hist_project)
    assert "dispersed_mobile_t" in m.plan.report
    model = {s["system_id"]: s["model_id"] for s in m.plan.systems}
    model.update({r["system_id"]: r.get("model_id") for r in m.plan.eroded})
    for lot in m.plan.lots:
        for src in lot.get("source_mix", {}) or {}:
            sid = str(src).split("-B")[0].replace("mobile:", "")
            assert model.get(sid) not in NO_HEAVY_MINERAL_SOURCES
