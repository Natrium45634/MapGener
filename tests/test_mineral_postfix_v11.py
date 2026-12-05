"""Regressions of the user's mineral log PostFix v1.1 (MIN-30/31/32/33/34/35/37): synthetic
fixtures of each fix plus the independent checks on a generated world."""

from __future__ import annotations

import numpy as np
import pytest

from hexworld.minerals.catalog import load
from hexworld.minerals.fluids import hydrate_stability_m, weighted_pick
from hexworld.minerals.plan import (
    MIN_RESIDUAL_ROCK,
    apply_budget_scale,
    close_phases,
    inherited_exhumed_share,
    phase_load,
    principal_present,
)


# -- MIN-30: every representation follows the budget scale -----------------------------------
@pytest.mark.parametrize("scale", [0.0, 0.21124467101390865, 0.37652984, 0.4739299189934331, 1.0])
@pytest.mark.parametrize(
    "model",
    [
        # EPITHERMAL of the log: Au / Ag in g/t
        {"Au": (1671.048738, "g_per_t"), "Ag": (78691.890223, "g_per_t")},
        # SMS of the log: Cu / Zn percent, traces In / Ge
        {
            "Cu": (692115.498855, "percent"),
            "Zn": (1822648.709646, "percent"),
            "In": (40.0, "g_per_t"),
        },  # fmt: skip
        # a placer-like single commodity
        {"Ti": (2.0e5, "percent")},
    ],
)
def test_min30_budget_scale_keeps_grade_and_mass_together(scale, model):
    rock_t = 53484736.253381975
    contained = {c: m for c, (m, _u) in model.items()}
    grades = {c: m / rock_t for c, m in contained.items()}
    typed = {
        c: {"value": (m / rock_t * (1e6 if u == "g_per_t" else 100.0)), "unit": u}
        for c, (m, u) in model.items()
    }
    field = {"achieved": 1.0, "kind": "lognormal"}
    closure = {"factor": 0.9}
    before = dict(contained)
    field, closure = apply_budget_scale(contained, grades, typed, rock_t, scale, field, closure)
    for c in contained:
        assert contained[c] == pytest.approx(before[c] * scale)
        assert grades[c] * rock_t == pytest.approx(contained[c], abs=1e-9)
        k = 1e6 if typed[c]["unit"] == "g_per_t" else 100.0
        assert typed[c]["value"] == pytest.approx(grades[c] * k, abs=1e-12)
    assert field["achieved"] == pytest.approx(scale) and field["budget_scale"] == scale
    assert closure["budget_scale"] == scale


def test_min30_world_lots_agree_after_scaling(hist_project):
    from hexworld.minerals.stage import audit_plan, run_minerals

    m = run_minerals(hist_project.config, hist_project)
    c = audit_plan(m.plan)
    assert c["grade_mass_mismatch"] == 0 and c["phase_overflow"] == 0
    # the report names the offending lots (empty here)
    assert c["grade_mass_mismatch_lots"] == [] and c["phase_overflow_lots"] == []


# -- MIN-35: closure on the host minerals, traces inside their host ---------------------------
def test_min35_sms_closes_on_sulphide_minerals_not_elements():
    cat = load()
    # 40 % Zn as an element is 60 % sphalerite; with 25 % Cu (72 % chalcopyrite) the
    # sulphides exceed the rock: the closure acts on the minerals
    g = {"Zn": 0.40, "Cu": 0.25, "In": 50e-6, "Ge": 30e-6}
    load_ = phase_load(g, cat, "SMS")
    assert "In" not in {c for c, _ in load_.values()}  # a trace is not a phase
    c = close_phases(g, cat, "SMS")
    assert c is not None and c["sum_before"] > 1.0
    closed = {k: v * c["factor"] for k, v in g.items()}
    total = sum(ph for _c, ph in phase_load(closed, cat, "SMS").values())
    assert total == pytest.approx(1.0 - MIN_RESIDUAL_ROCK)
    assert c["host_phases"]["Zn"] == "sphalerite" or "sphal" in c["host_phases"]["Zn"]


def test_min35_element_below_one_can_still_overflow_as_mineral():
    cat = load()
    # 70 % Zn is a valid element grade but 104 % sphalerite
    assert close_phases({"Zn": 0.70}, cat) is not None


# -- MIN-33: inherited bodies can be exhumed to the surface ------------------------------------
def test_min33_old_inherited_bodies_reach_the_surface():
    # a 2 Ga body is mostly exhumed for most draws; a young one keeps most of its cover
    old = [inherited_exhumed_share(u, 2000.0) for u in np.linspace(0.05, 0.95, 19)]
    young = [inherited_exhumed_share(u, 50.0) for u in np.linspace(0.05, 0.95, 19)]
    assert max(old) > 0.999 and np.median(old) > 0.95
    assert np.median(young) < np.median(old)
    assert all(0.0 <= s <= 1.0 for s in old + young)


def test_min33_nickel_and_heavy_minerals_on_a_world(hist_project):
    from hexworld.minerals.stage import run_minerals

    m = run_minerals(hist_project.config, hist_project)
    pl = m.plan
    bg = pl.report.get("placers_background", {})
    assert set(bg) >= {"Ti", "Zr"}
    for rec in bg.values():
        # every tonne released is booked somewhere (ledger closes, nothing created)
        booked = rec["alluvium_dispersed_t"] + rec["abraded_t"] + rec["coastal_t"]
        assert booked <= rec["released_t"] * (1 + 1e-9)
    assert pl.report["ledger"]["ok"]
    coast = [s for s in pl.systems if s.get("provenance") == "routed_from_eroded_crust"]
    for s in coast:
        assert s["model_id"] == "PLACER_COAST" and s["source_mix"] == ["crust_background"]
    lots = {lot["system_id"]: lot for lot in pl.lots}
    from hexworld.minerals.placers import BACKGROUND_MAX_GRADE

    for s in coast:
        for com, g in lots[s["system_id"]]["grades"].items():
            assert g <= BACKGROUND_MAX_GRADE[com] * (1 + 1e-9)


# -- MIN-34: principal of a family -------------------------------------------------------------
def test_min34_ree_family_names_its_sampled_members():
    lots = [{"contained": {"Y": 2207.7, "La": 1263.4, "Nd": 1079.9}}]
    assert principal_present(["REE"], lots) == ["Y", "La", "Nd"] or set(
        principal_present(["REE"], lots)
    ) == {"Y", "La", "Nd"}
    assert principal_present(["diamond"], [{"contained": {}}]) == []


# -- MIN-37: hydrates ----------------------------------------------------------------------------
def test_min37_hydrate_stability_and_sampling():
    assert hydrate_stability_m(300.0) == 0.0
    a, b, c = (hydrate_stability_m(d) for d in (1000.0, 2000.0, 4000.0))
    assert 200 < a < b < c < 800
    assert hydrate_stability_m(2000.0, 60.0) == pytest.approx(b / 2)
    idx = np.arange(1000)
    w = np.ones(1000)
    pick = weighted_pick("s", "hyd", idx, w, 20)
    assert len(set(pick.tolist())) == 20 and 0 not in pick[:1]
    # a permutation of the candidates picks the same hexes (no first-in-order bias)
    perm = np.random.default_rng(3).permutation(1000)
    assert set(weighted_pick("s", "hyd", idx[perm], w[perm], 20).tolist()) == set(pick.tolist())


def test_min37_hydrates_on_a_world_are_distinct(hist_project):
    from hexworld.minerals.stage import run_minerals

    m = run_minerals(hist_project.config, hist_project)
    hyd = [lot for lot in m.plan.lots if "gas_hydrate" in lot.get("contained", {})]
    masses = [round(lot["contained"]["gas_hydrate"]) for lot in hyd]
    assert len(set(masses)) == len(masses)
    for lot in hyd:
        assert lot["methane_mass_t"] < lot["hydrate_mass_t"]


# -- MIN-31 / MIN-32: water access labels, regional peat never added to deposits ---------------
def test_min31_min32_labels_and_summary(hist_project):
    from hexworld.minerals.stage import SHALLOW_WATER_M, run_minerals

    m = run_minerals(hist_project.config, hist_project)
    for s in m.plan.systems:
        if s["environment"] == "deep_seabed":
            assert s["water_column_m"] > SHALLOW_WATER_M
        if s["environment"] == "shelf_seabed":
            assert s["water_column_m"] <= SHALLOW_WATER_M
    sm = m.summary
    assert "representative_t_by_commodity" in sm
    by = sm["contained_t_by_commodity_and_model"]
    for com, models in by.items():
        dep = sm["contained_t_by_commodity"].get(com, 0.0)
        rep = sm["representative_t_by_commodity"].get(com, 0.0)
        assert sum(models.values()) == pytest.approx(dep + rep)
