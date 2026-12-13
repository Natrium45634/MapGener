"""Accuracy by Purpose 1.0: tests AP01-AP26 of the regulation (TZ section 16).

Cheap unit and synthetic tests only; no planetary world is run.
docs/engineering/ACCURACY_BY_PURPOSE.md, docs/engineering/ACCURACY_MATRIX.md.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from hexworld.accuracy import policy as AP

ROOT = Path(__file__).resolve().parents[1]
POL = AP.load_policy("cryo_accuracy_v1")


def _custom(*metrics):
    return AP.policy_from_dict(dict(id="t", version="0", metrics=list(metrics)))


def _ok_measurements(**over):
    """A case where every cryo metric is measured and passes STANDARD."""
    m = dict(
        mass_conservation=dict(value=1e-15),
        global_ice_mass=dict(value=100.5, ref=100.0, unit="kg"),
        global_body_area=dict(value=100.0, ref=100.0, unit="m2"),
        system_ice_mass=[dict(value=50.0, ref=50.0, system=0)],
        thickness_rms=dict(value=0.01),
        contour_iou=dict(value=0.99),
        global_glacier_runoff=dict(value=10.0, ref=10.0),
        basin_glacier_runoff=[dict(value=5.0, ref=5.0, system="b1")],
        sea_level_equivalent=dict(value=1.0, ref=1.0),
        system_disappearance=dict(value=False),
        unknown_as_zero=dict(value=False),
    )
    m.update(over)
    return m


def test_policy_registry_valid_and_matrix_doc_in_sync():
    assert POL.id == "cryo_accuracy_v1"
    doc = (ROOT / "docs/engineering/ACCURACY_MATRIX.md").read_text(encoding="utf-8")
    assert AP.matrix_markdown(POL) in doc


def test_ap01_mass_error_1_58_percent():
    m = POL.metric("global_ice_mass")
    for prof, verdict in (
        ("STANDARD", AP.PASS),
        ("HIGH_FIDELITY", AP.PASS),
        ("REFERENCE", AP.FAIL),
    ):
        assert AP.assess_metric(m, prof, 101.58, 100.0).verdict == verdict
    # not an automatic pass of the whole task: unmeasured required metrics -> INCONCLUSIVE
    a = AP.assess(POL, "STANDARD", {"global_ice_mass": dict(value=101.58, ref=100.0)})
    assert a.verdict == AP.INCONCLUSIVE


def test_ap02_small_mass_error_but_water_leak_fails_everywhere():
    for prof in AP.PROFILES:
        a = AP.assess(
            POL,
            prof,
            _ok_measurements(
                global_ice_mass=dict(value=100.1, ref=100.0), mass_conservation=dict(value=1e-6)
            ),
        )
        assert a.verdict == AP.FAIL and a.hard_failures


def test_ap03_good_global_bad_basin_runoff():
    a = AP.assess(
        POL,
        "STANDARD",
        _ok_measurements(
            basin_glacier_runoff=[
                dict(value=5.0, ref=5.0, system="a"),
                dict(value=3.0, ref=5.0, system="b"),
            ]
        ),
    )
    assert a.verdict == AP.FAIL
    bad = [r for r in a.by_metric("basin_glacier_runoff") if r.verdict == AP.FAIL]
    assert [r.system for r in bad] == ["b"]


def test_ap04_critical_lake_outlet_change_blocks():
    pol = _custom(
        dict(
            id="lake_outlet_changed",
            quantity="critical lake outlet",
            unit="1",
            formula_id="topology",
            scope="lake",
            role="FUNCTIONAL",
            kind="flag_false",
            tolerances={p: 0 for p in AP.PROFILES},
            reference_requirement="none",
        ),
        dict(
            id="lake_volume",
            quantity="lake volume",
            unit="m3",
            formula_id="rel_error",
            scope="lake",
            role="ACCEPTANCE",
            kind="max_rel",
            tolerances={p: 0.05 for p in AP.PROFILES},
        ),
    )
    a = AP.assess(
        pol,
        "PREVIEW",
        {"lake_outlet_changed": dict(value=True), "lake_volume": dict(value=100.001, ref=100.0)},
    )
    assert a.verdict == AP.FAIL and a.functional_failures


def test_ap05_near_zero_reference_absolute_check():
    m = POL.metric("global_ice_mass")
    r = AP.assess_metric(m, "STANDARD", 1e-3, 0.0)
    assert r.verdict == AP.NOT_EVALUATED  # no absolute tolerance registered: no division
    pol = _custom(
        dict(
            id="x",
            quantity="q",
            unit="kg",
            formula_id="rel_error",
            scope="global",
            role="ACCEPTANCE",
            kind="max_rel",
            tolerances={"STANDARD": 0.05},
            near_zero={"policy": "absolute", "abs_tol": 1e6},
        )
    )
    assert AP.assess_metric(pol.metric("x"), "STANDARD", 5e5, 0.0).verdict == AP.PASS
    assert AP.assess_metric(pol.metric("x"), "STANDARD", 5e6, 1e3).verdict == AP.FAIL


def test_ap06_empty_empty_vs_lost_small_glacier():
    m = POL.metric("system_ice_mass")
    empty = AP.assess_metric(m, "STANDARD", 0.0, 0.0)
    lost = AP.assess_metric(m, "STANDARD", 0.0, 1e9)
    assert empty.verdict == AP.PASS and empty.reason == "empty/empty"
    assert lost.verdict == AP.FAIL
    a = AP.assess(POL, "STANDARD", _ok_measurements(system_disappearance=dict(value=True)))
    assert a.verdict == AP.FAIL and a.functional_failures


def test_ap07_unknown_snow_firn_not_zero():
    m = POL.metric("global_glacier_runoff")
    r = AP.assess_metric(m, "STANDARD", float("nan"), 10.0)
    assert r.verdict == AP.NOT_EVALUATED
    a = AP.assess(POL, "STANDARD", _ok_measurements(unknown_as_zero=dict(value=True)))
    assert a.verdict == AP.FAIL and a.hard_failures
    from hexworld.cryo import seed_plus as SP

    assert all(k for k in SP.UNKNOWN_FIELDS)  # the seed marks these fields UNKNOWN (NaN)


def test_ap08_reference_statuses_distinct_not_pass():
    m = POL.metric("global_ice_mass")
    reasons = set()
    for st in ("UNRESOLVED_REFERENCE", "REFERENCE_MISSING"):
        r = AP.assess_metric(m, "STANDARD", 100.0, 100.0, ref_status=st)
        assert r.verdict == AP.NOT_EVALUATED
        reasons.add(r.reason)
    assert len(reasons) == 2
    prov = AP.assess_metric(m, "STANDARD", 100.0, 100.0, ref_status="REFERENCE_PROVISIONAL")
    assert prov.verdict == AP.PASS and "provisional" in prov.reason


def test_ap09_not_reached_is_counted_in_time_gate():
    assert AP.perf_regression(1.0, 0.5, status_new="NOT_REACHED")["verdict"] == AP.FAIL


def test_ap10_budget_stop_not_pass():
    d = AP.readiness_decision("INITIALIZED_STANDARD", model_time=900.0, work_units_left=False)
    assert d["physical_status"] == "BUDGET_STOP" and not d["publish_as_valid"]
    assert d["save_checkpoint"] and d["verdict"] != AP.PASS


def test_ap11_transient_cannot_stop_early():
    d = AP.readiness_decision(
        "TRANSIENT",
        model_time=1000.0,
        horizon=5000.0,
        required_checks_ok=True,
        estimator_validated=True,
    )
    assert d["decision"] == "CONTINUE"
    d = AP.readiness_decision("TRANSIENT", model_time=5000.0, horizon=5000.0)
    assert d["physical_status"] == "HORIZON_REACHED"


def test_ap12_cache_key_invalidation():
    base = dict(
        physical_task="INITIALIZED_STANDARD",
        input_version="v45:abc",
        geometry_version="g1",
        operator_version="O2",
        profile="STANDARD",
        boundary_conditions="closed",
    )
    k0 = AP.cache_key(**base)
    for key, val in (
        ("profile", "HIGH_FIDELITY"),
        ("boundary_conditions", "sea"),
        ("operator_version", "O2b"),
        ("physical_task", "TRANSIENT"),
    ):
        assert AP.cache_key(**(base | {key: val})) != k0
    assert AP.cache_key(**base, overrides={"roi": [1, 2]}) != k0


def _h5():
    p = ROOT / "tools" / "cryo4" / "h5_local.py"
    spec = importlib.util.spec_from_file_location("h5_local_t", p)
    m = importlib.util.module_from_spec(spec)
    sys.modules["h5_local_t"] = m
    spec.loader.exec_module(m)
    return m


def _two_islands():
    from hexworld.cryo import geometry as G
    from hexworld.cryo import model as M
    from hexworld.geometry import HexLayout
    from hexworld.pipeline_v50 import _hex_neighbours

    w, h = 36, 12
    lay = HexLayout(w, h, 40.0, 0.0, 0.0)
    g = G.build(lay)
    n = g.n
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    land = ((cols >= 2) & (cols < 11)) | ((cols >= 25) & (cols < 34))
    z = np.zeros(n)
    for cx in (6.5, 29.5):
        z += 1500.0 * np.exp(-((cols - cx) ** 2 + (rows - h / 2) ** 2) / 8.0)
    z = np.where(land, 200.0 + z, -1000.0)
    tann = -18.0 - 0.0065 * (z - 200.0)
    t_m = tann[None, :] - 15.0 * np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False))[:, None]
    f = M.Forcing(
        t_m=t_m,
        p_m=np.full((12, n), 30.0),
        sub_m=np.where(t_m < 0, 0.6, 0.0),
        lat_deg=np.full(n, 70.0),
        sigma_m=np.full(n, 150.0),
        z_m=np.where(land, z, 0.0),
        land=land,
        ocean=~land,
        lake=np.zeros(n, bool),
        water_surface_m=np.zeros(n),
    )
    return g, f, _hex_neighbours(lay), M.CryoParams(flow=True)


def test_ap13_h5_exact_subgraph_bitwise():
    from hexworld.cryo import model as M

    H = _h5()
    g, f, nbr, p = _two_islands()
    cr = M.Cryosphere(g, f, p, nbr=nbr)
    st0 = cr.initial_state()
    init = st0.copy()
    stG, snG, log, _w = H.run_global(cr, st0, years=600.0, window=200.0)
    ever = init.ice_kg > 0
    for ice, _f in snG.values():
        ever |= ice > 0
    assert ever.any() and log
    dom = H.rings(g, ever, 3)
    assert not dom.all()  # a real subgraph
    g2, f2, nb2, idx = H.subset(g, f, nbr, dom)
    cr2 = M.Cryosphere(g2, f2, p, nbr=nb2)
    stL, snL, failed, _ab, _w2 = H.replay(cr2, H.restrict(init, idx), log, window=200.0)
    assert not failed
    for t, (ice, firn) in snL.items():
        assert np.array_equal(ice, snG[t][0][idx])
        assert np.array_equal(firn, snG[t][1][:, idx])


def test_ap14_h5_small_domain_with_edge_ice_expands_not_accepted():
    from hexworld.cryo import model as M

    H = _h5()
    g, f, nbr, p = _two_islands()
    cr = M.Cryosphere(g, f, p, nbr=nbr)
    st0 = cr.initial_state()
    init = st0.copy()
    _stG, _snG, log, _w = H.run_global(cr, st0, years=600.0, window=200.0)
    dom = init.ice_kg > 0  # domain = seed only: the ice must reach its edge
    g2, f2, nb2, idx = H.subset(g, f, nbr, dom)
    edge = (dom & H.rings(g, ~dom, 1))[idx]
    cr2 = M.Cryosphere(g2, f2, p, nbr=nb2)
    _st, _sn, _failed, aborted, _w2 = H.replay(
        cr2, H.restrict(init, idx), log, lambda s: bool((s.ice_kg[edge] > 0).any()), window=200.0
    )
    assert aborted is not None  # the run stops for expansion instead of being accepted


def test_ap15_low_p95_extreme_cell_recorded():
    from hexworld.cryo import seed_plus as SP

    class _G:
        n = 50
        area_m2 = np.full(50, 1e6)
        i = np.arange(49)
        j = np.arange(1, 50)
        face_m = np.full(49, 1e3)
        length_m = np.full(49, 1e3)

    h = np.full(50, 100.0)
    tend = np.full(50, 1e-3)
    tend[17] = 50.0
    src = np.full(50, 0.5)
    op = SP.OperatorView(lambda x: np.ones_like(x), lambda x: np.zeros_like(x), lambda x: src)
    r = SP.readiness_metrics(_G(), h, tend, src, op)
    assert r["p95_rel"] < 0.01 and r["max_cell"] == 17 and r["max_rel"] > 50


def test_ap16_global_balance_hides_one_system():
    lab = np.array([0, 0, 1, 1])
    m0 = np.array([10.0, 10.0, 10.0, 10.0])
    m1 = np.array([5.0, 5.0, 15.0, 15.0])
    d = AP.regional_drift(lab, m0, m1, rel_tol=0.05)
    assert d["global_rel"] == 0.0 and d["flagged"] == [0, 1]


def test_ap17_w1_75_branch_old_verdict_kept_new_metric_separate():
    gates = json.loads((ROOT / "docs/cryo4/h3/h3_gates.json").read_text())
    assert gates["gates"]["g3_pass"] is False and gates["gates"]["g4_pass"] is False
    assert "W1 75 (NOT_REACHED)" in gates["gates"]["g3_failures"]
    m = POL.metric("global_ice_mass")
    assert AP.assess_metric(m, "STANDARD", 1.0158, 1.0).verdict == AP.PASS
    assert AP.assess_metric(m, "REFERENCE", 1.0158, 1.0).verdict == AP.FAIL
    assert POL.metric("branch_difference").role == "DIAGNOSTIC"


def test_ap18_standard_reached_stops():
    d = AP.readiness_decision(
        "INITIALIZED_STANDARD", model_time=1500.0, required_checks_ok=True, estimator_validated=True
    )
    assert d["decision"] == "STOP_ACCEPTED_FOR_PURPOSE" and d["physical_status"] == "QUASI_STEADY"
    e = AP.readiness_decision(
        "EQUILIBRIUM", model_time=1500.0, required_checks_ok=True, estimator_validated=True
    )
    assert e["decision"] == "CONTINUE"  # QUASI_STEADY is not EQUILIBRIUM_VERIFIED


def test_ap19_profile_change_on_wallclock_forbidden():
    with pytest.raises(AP.PolicyError):
        AP.readiness_decision(
            "INITIALIZED_STANDARD", model_time=10.0, wallclock_exceeded=True, profile_change=True
        )
    d = AP.readiness_decision("INITIALIZED_STANDARD", model_time=10.0, wallclock_exceeded=True)
    assert d["physical_status"] == "BUDGET_STOP"


def test_ap20_short_regression_new_rule_old_gate_unchanged():
    assert AP.perf_regression(1.0, 1.19)["verdict"] == AP.PASS  # max(0.1, 0.2 s)
    assert AP.perf_regression(5.0, 5.6)["verdict"] == AP.FAIL
    a2 = json.loads((ROOT / "docs/cryo4/a2/a2_gates.json").read_text())["gates"]
    assert a2["g2_pass"] is False  # the old 10 % gate stays as recorded


def test_ap21_empty_task_absolute_10ms():
    assert AP.perf_regression(0.002, 0.011)["verdict"] == AP.PASS
    assert AP.perf_regression(0.002, 0.013)["verdict"] == AP.FAIL


def test_ap22_critical_divide_not_hidden_by_global_iou():
    pol = _custom(
        dict(
            id="divide_changed",
            quantity="critical watershed",
            unit="1",
            formula_id="topology",
            scope="basin",
            role="FUNCTIONAL",
            kind="flag_false",
            tolerances={p: 0 for p in AP.PROFILES},
            reference_requirement="none",
        ),
        dict(
            id="iou",
            quantity="iou",
            unit="1",
            formula_id="iou_area",
            scope="global",
            role="ACCEPTANCE",
            kind="min_value",
            tolerances={p: 0.9 for p in AP.PROFILES},
        ),
    )
    a = AP.assess(pol, "STANDARD", {"divide_changed": dict(value=True), "iou": dict(value=0.999)})
    assert a.verdict == AP.FAIL


def test_ap23_systems_matched_by_overlap_with_merge():
    a = np.array([0, 0, 1, 1, 2, 2, -1])
    b = np.array([5, 5, 3, 3, 3, -1, -1])  # renumbered; systems 1 and 2 merged into 3
    r = AP.match_systems(a, b, np.ones(7))
    assert dict((x, y) for x, y, _w in r["pairs"]) == {0: 5, 1: 3, 2: 3}
    assert sorted(r["merged"][3]) == [1, 2]


def test_ap24_units_and_missing_required_metric():
    with pytest.raises(AP.PolicyError):
        AP.assess_metric(POL.metric("global_ice_mass"), "STANDARD", 1.0, 1.0, unit="m3")
    meas = _ok_measurements()
    del meas["contour_iou"]
    a = AP.assess(POL, "STANDARD", meas)
    assert a.verdict == AP.INCONCLUSIVE
    with pytest.raises(AP.PolicyError):
        AP.policy_from_dict(
            dict(
                id="x",
                version="1",
                metrics=[
                    dict(
                        id="m",
                        quantity="q",
                        unit="kg",
                        formula_id="f",
                        scope="g",
                        role="ACCEPTANCE",
                        kind="max_rel",
                        tolerances={"STANDARD": 0.01, "REFERENCE": 0.05},
                    )
                ],
            )
        )


def test_ap25_saved_gate_verdicts_unchanged():
    h3 = json.loads((ROOT / "docs/cryo4/h3/h3_gates.json").read_text())["gates"]
    a2 = json.loads((ROOT / "docs/cryo4/a2/a2_gates.json").read_text())["gates"]
    assert (h3["all_pass"], h3["g3_pass"], h3["g4_pass"]) == (False, False, False)
    assert (a2["all_pass"], a2["g2_pass"]) == (False, False)
    for p in ("docs/cryo4/REPORT_H3.md", "docs/cryo4/REPORT_A2.md", "docs/cryo4/REPORT_H31.md"):
        assert (ROOT / p).exists()


def test_ap26_decision_deterministic_regardless_of_load():
    kw = dict(model_time=2000.0, required_checks_ok=True, estimator_validated=True)
    a = AP.readiness_decision("INITIALIZED_STANDARD", **kw)
    b = AP.readiness_decision("INITIALIZED_STANDARD", **kw)
    assert a == b
    c = AP.readiness_decision("INITIALIZED_STANDARD", model_time=2000.0, wallclock_exceeded=True)
    assert c["physical_status"] == "BUDGET_STOP"  # the watchdog is reported separately


def test_standard_case_passes_when_all_measured():
    assert AP.assess(POL, "STANDARD", _ok_measurements()).verdict == AP.PASS
    # the sea-level equivalent is required only in REFERENCE (TZ section 6)
    r = AP.assess(POL, "STANDARD", _ok_measurements()).by_metric("sea_level_equivalent")[0]
    assert r.verdict == AP.NOT_APPLICABLE
    assert AP.assess(POL, "REFERENCE", _ok_measurements()).verdict == AP.PASS
