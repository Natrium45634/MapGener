"""Cryo 4.0 H3: classifier and per-system seed (docs/cryo4/BENCHMARK_PLAN.md section 11).

Seed-only checks, no time integration.
"""

import pathlib

import numpy as np

from hexworld.cryo import seed_plus as SP
from hexworld.cryo import seed_select as SS
from test_cryo4_seed_plus import elev_balance, gauss, o1_operator, o2_operator, window

THR = SS.Thresholds(feature="rho", ice_max=0.2, bed_min=0.5)  # test values, not calibrated


def no_d0():
    raise AssertionError("D0 must not be built for NO_ICE")


def test_no_ice_builds_nothing():
    geom, x, y = window(40, 40, 4)
    bed = gauss(x, y, 0, 0, 2000, 10e3)
    op = o2_operator(geom, bed, elev_balance(0.005, 5000))  # ELA above every summit
    r = SS.seed_h3(geom, bed, elev_balance(0.005, 5000), op, no_d0, THR)
    assert r.status == SS.NO_ICE
    assert not r.h.any()
    assert "a2_s" not in r.timing and "d0_s" not in r.timing
    for name in SP.UNKNOWN_FIELDS:
        assert np.all(np.isnan(r.unknown[name]))


def test_no_ice_never_removes_existing_ice():
    geom, x, y = window(40, 40, 4)
    bed = gauss(x, y, 0, 0, 2000, 10e3)
    bal = elev_balance(0.005, 5000)
    op = o2_operator(geom, bed, bal)
    h_init = np.where(np.hypot(x, y) < 8e3, 300.0, 0.0)  # relic ice, now in ablation
    assert not SS.no_new_ice(op, geom.n, h_init)
    r = SS.seed_h3(geom, bed, bal, op, lambda: np.zeros(geom.n), THR, h_init=h_init)
    assert r.status != SS.NO_ICE
    assert np.array_equal(r.h[h_init > 0], h_init[h_init > 0])


def test_sheet_on_flat_bed_is_ice_dominated_and_skips_a2():
    geom, x, y = window(64, 64, 4)
    bed = np.full(geom.n, 500.0)
    r_ = np.hypot(x, y)
    bal = lambda s: np.minimum(0.005 * (np.asarray(s) - (400.0 + 0.02 * r_)), 1.0)  # noqa: E731
    op = o2_operator(geom, bed, bal)
    dome = np.where(r_ < 30e3, 1500.0 * np.sqrt(np.maximum(1 - (r_ / 30e3) ** 2, 0)), 0.0)
    r = SS.seed_h3(geom, bed, bal, op, lambda: dome, THR)
    assert [s["class"] for s in r.systems] == [SS.ICE]
    assert "a2_s" not in r.timing
    assert np.allclose(r.h, dome)


def test_massif_is_bed_dominated_and_takes_a2():
    geom, x, y = window(64, 64, 4)
    bed = gauss(x, y, 0, 0, 2500, 25e3)
    bal = elev_balance(0.005, 1600)
    op = o2_operator(geom, bed, bal)
    r_ = np.hypot(x, y)
    dome = np.where(r_ < 12e3, 200.0 * (1 - r_ / 12e3), 0.0)  # thin cap on a big massif
    r = SS.seed_h3(geom, bed, bal, op, lambda: dome, THR)
    assert [s["class"] for s in r.systems] == [SS.BED]
    assert r.systems[0]["seed"] == "A2"
    assert "flag" not in r.systems[0]  # the leak at the bed-level reach was regrown (log 024)
    assert r.timing["regrows"] >= 1
    assert r.systems[0]["J_a2"] <= r.systems[0]["J_d0"]
    assert "a2_s" in r.timing and "check_s" in r.timing


def test_merging_glaciers_are_one_system_and_far_ones_two():
    geom, x, y = window(80, 40, 4)
    bal = elev_balance(0.005, 1600)
    near = gauss(x, y, -14e3, 0, 2600, 8e3) + gauss(x, y, 14e3, 0, 2600, 8e3)
    far = gauss(x, y, -55e3, 0, 2600, 8e3) + gauss(x, y, 55e3, 0, 2600, 8e3)
    for bed, k in ((near, 1), (far, 2)):
        op = o2_operator(geom, bed, bal)
        b_bed = np.asarray(bal(bed), float)
        lab = SS.find_systems(geom, bed, b_bed, op, np.zeros(geom.n))
        assert int(lab.max()) + 1 == k


def test_region_leak_marks_reach_underestimated():
    geom, x, y = window(64, 64, 4)
    bed = gauss(x, y, 0, 0, 2500, 25e3)
    bal = elev_balance(0.005, 1600)
    op = o2_operator(geom, bed, bal)
    small = np.hypot(x, y) < 10e3  # far smaller than where the ice flows
    r = SP.balance_flux_seed_v2(geom, bed, bal, op, region=small)
    assert r.budget["region_leak_m3"] > 0
    assert not r.h[~small].any()


def test_o1_flat_dome_never_sent_to_a2_with_calibrated_style_thresholds():
    geom, x, y = window(64, 64, 4)
    bed = np.zeros(geom.n)
    r_ = np.hypot(x, y)
    fixed = np.where(r_ < 40e3, 0.3, -20.0)
    op = o1_operator(bed, fixed)
    dome = np.where(r_ < 40e3, 1000.0, 0.0)
    r = SS.seed_h3(geom, bed, lambda s: fixed.copy(), op, lambda: dome, THR)
    assert all(s["class"] == SS.ICE and s["seed"] == "D0" for s in r.systems)


def test_deterministic():
    geom, x, y = window(64, 64, 4)
    bed = gauss(x, y, 0, 0, 2500, 25e3)
    bal = elev_balance(0.005, 1600)
    op = o2_operator(geom, bed, bal)
    r_ = np.hypot(x, y)
    dome = np.where(r_ < 12e3, 200.0 * (1 - r_ / 12e3), 0.0)
    a = SS.seed_h3(geom, bed, bal, op, lambda: dome, THR)
    b = SS.seed_h3(geom, bed, bal, op, lambda: dome, THR)
    assert np.array_equal(a.h, b.h)


def _research_users(name):
    """Pipeline files naming a research module. Since A3 (decision 035) only the
    experimental AUTO path (``cryo/auto_init.py``) may use it, and the stage imports that
    module lazily, inside the ``auto_experimental`` branch only."""
    src = pathlib.Path(__file__).resolve().parents[1] / "src" / "hexworld"
    allowed = {"seed_plus.py", "seed_select.py", "auto_init.py"}
    users = [p for p in src.rglob("*.py")
             if p.name not in allowed and name in p.read_text(encoding="utf-8")]  # fmt: skip
    stage = (src / "cryo" / "stage.py").read_text(encoding="utf-8")
    top = [ln for ln in stage.splitlines() if "auto_init" in ln and not ln.startswith(" ")]
    return users, top


def test_not_imported_by_the_pipeline():
    users, top = _research_users("seed_select")
    assert users == []
    assert top == []  # no top-level import of the AUTO path in the stage
