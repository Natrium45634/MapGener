"""CSE C1: the CryosphereState v1 contract, its LEGACY adapter, ledger and checks
(docs/cryo_state/STATE_CONTRACT.md). The generator is not changed by C1."""

from __future__ import annotations

import copy
import dataclasses
import json
from pathlib import Path

import numpy as np
import pytest

from hexworld.cryo import handoff as HO
from hexworld.cryo_state import adapter, derive, validate
from hexworld.cryo_state import contract as C
from hexworld.cryo_state.ledger import Ledger, from_handoff

REGISTRY = Path(__file__).resolve().parents[1] / "docs" / "cryo_state" / "consumer_registry.json"


def test_contract_covers_the_c0_registry_with_its_need_classes():
    reg = json.loads(REGISTRY.read_text())["fields"]
    assert len(reg) == 50
    counts = {}
    for r in reg:
        spec = C.BY_SOURCE.get(r["name"])
        assert spec is not None, f"C0 field {r['name']} has no contract field"
        assert spec.need == r["class_state"], (r["name"], spec.need, r["class_state"])
        counts[spec.need] = counts.get(spec.need, 0) + 1
    assert counts == {"REQUIRED": 18, "DERIVED": 13, "OPTIONAL": 10, "EVOLUTION_ONLY": 4,
                      "INTERNAL_NEEDED": 1, "DEFERRED": 4}  # fmt: skip
    # every derived field has exactly one function and declared inputs
    assert set(derive.INPUTS) == {f.name for f in C.FIELDS if f.kind == C.DERIVED}
    for f in C.FIELDS:
        assert f.kind in C.KINDS and f.basis in (C.CELL, C.BODY, C.LAND, C.NONE)
        assert f.need is None or f.need in C.NEEDS


def test_velocity_and_erosion_are_labelled_not_exact():
    v = C.BY_NAME["ice_velocity_m_yr"].semantics
    assert "depth-mean" in v and "NOT a surface velocity" in v
    assert "SYNTHETIC_PROXY" in C.BY_NAME["glacial_erosion_mm_yr"].semantics
    assert "UNKNOWN" in C.BY_NAME["paleo_glaciation_evidence"].note


@pytest.fixture(scope="module")
def state_and_project(hist_project):
    HO.ensure(hist_project)
    return adapter.from_project(hist_project), hist_project


def test_legacy_adapter_passes_hard_and_functional(state_and_project):
    st, project = state_and_project
    res = validate.check(st, project)
    bad = [r for r in res if r["role"] != "DIAGNOSTIC" and r["status"] != "PASS"]
    assert not bad, bad
    assert validate.verdict(res) == "PASS"
    assert st.provenance["backend"] == "LEGACY"
    assert st.provenance["state_regime"] == "DYNAMIC_SPINUP"
    assert st.get("ice_mass_kg").dtype == np.float64


def _synthetic_state():
    """Five land cells: no ice, a partly covered cell with and without firn, a full cell."""
    n = 5
    A = np.full(n, 1.0e9)
    f = np.array([0.0, 0.25, 0.25, 1.0, 0.6])
    h_cov = np.array([0.0, 80.0, 80.0, 400.0, 150.0])
    vals = {
        "cell_area_m2": A,
        "ice_fraction": f,
        "ice_mass_kg": 917.0 * A * f * h_cov,
        "firn_on_ice_kg": np.array([0.0, 0.0, 2.0e11, 5.0e12, 1.0e11]),
        "firn_off_ice_kg": np.array([3.0e9, 0.0, 0.0, 0.0, 0.0]),
        "firn_density_kg_m3": np.array([450.0, np.nan, 600.0, 700.0, 550.0]),
        "ice_bed_elevation_m": np.array([0.0, 900.0, 900.0, 1200.0, 300.0]),
    }
    st = C.CryosphereStateV1((1, n), {"backend": "SYNTHETIC"}, land=np.ones(n, bool),
                             bed_m=np.zeros(n))  # fmt: skip
    for k, v in vals.items():
        st.values[k] = v
        st.status[k] = C.VALID
    return st, h_cov


def test_three_thicknesses_are_distinct():
    st, h_cov = _synthetic_state()
    f = st.get("ice_fraction")
    hc = st.get("ice_thickness_covered_m")
    he = st.get("ice_thickness_cell_equiv_m")
    hg = st.get("body_thickness_geometric_m")
    body = f > 0
    assert np.allclose(hc, h_cov, rtol=1e-12, atol=0)  # physical thickness on the cover
    assert np.allclose(he, f * h_cov, rtol=1e-12, atol=0)  # over the full cell
    assert (he[1:3] < hc[1:3]).all() and he[3] == hc[3]
    # the geometric column adds the firn at its own density, never as SWE metres
    firn_m = st.get("firn_on_ice_kg") / (st.get("firn_density_kg_m3") * 1e9 * f.clip(1e-30))
    assert np.allclose(hg[body], hc[body] + np.nan_to_num(firn_m[body]), rtol=1e-12)
    assert hg[1] == hc[1] and hg[2] > hc[2]
    # the ice-equivalent column is the firn mass as ice, not its geometric height
    hie = st.get("ice_equiv_thickness_on_body_m")
    assert hie[2] < hg[2]
    # no body: thickness 0 by contract and NOT_APPLICABLE; the surface has no value there
    assert hc[0] == 0.0 and np.isnan(st.get("ice_surface_elevation_m")[0])
    assert np.allclose(st.get("ice_surface_elevation_m")[1:], st.get("ice_bed_elevation_m")[1:]
                       + hg[1:])  # fmt: skip
    assert derive.na_mask(st, "ice_thickness_covered_m").tolist() == [True] + [False] * 4


def test_adapter_marks_body_fields_not_applicable_off_the_body(state_and_project):
    st, _p = state_and_project
    body = st.get("ice_fraction") * st.get("cell_area_m2") > 0
    m = st.na_mask.get("ice_thickness_covered_m")
    assert m is not None and (m == ~body).all()


def test_missing_sources_are_never_zero(hist_project):
    st = adapter.from_project(hist_project)
    for name in ("runoff_release_monthly_kg", "surface_albedo_monthly", "sea_level_equivalent_m"):
        assert st.field_status(name) == C.NOT_GENERATED
        with pytest.raises(C.FieldNotAvailable):
            st.get(name)
    # a project without a unified revision: everything NOT_GENERATED, derived too
    empty = adapter.from_project(dataclasses.replace(hist_project, earth=None, biomes=None))
    assert empty.field_status("ice_mass_kg") == C.NOT_GENERATED
    assert empty.field_status("ice_thickness_covered_m") == C.NOT_GENERATED
    with pytest.raises(C.FieldNotAvailable):
        empty.get("ice_thickness_covered_m")
    assert validate.verdict(validate.check(empty)) == "INDETERMINATE"


def test_unrequested_handoff_makes_the_ledger_indeterminate(hist_project):
    _L, s = __import__("hexworld.cryo.stage", fromlist=["x"]).canonical(hist_project)
    lazy = dict(s, flux_handoff=dict(HO.pending_record("r", []), revision=s["revision"]))
    led = from_handoff(lazy)
    assert set(led.status.values()) == {C.NOT_GENERATED}
    cl = led.closure()
    assert cl["status"] == "INDETERMINATE" and cl["residual_kg"] is None
    stale = dict(s, flux_handoff=dict(s["flux_handoff"], status="STALE"))
    assert set(from_handoff(stale).status.values()) == {C.STALE}


def test_ledger_closure_arithmetic():
    ok = Ledger(1.0, {"P": 10.0, "I": 0.0, "R": 4.0, "E": 1.0, "D": 2.0},
                {k: C.VALID for k in "PIRED"}, numerical_kg=0.5, storage_change_kg=3.5)  # fmt: skip
    assert ok.closure()["status"] == "PASS"
    bad = dataclasses.replace(ok, storage_change_kg=3.6)
    assert bad.closure()["status"] == "FAIL"
    unk = dataclasses.replace(ok, status=dict(ok.status, R=C.UNKNOWN))
    assert unk.closure()["status"] == "INDETERMINATE"


def _mutated(st, **edits):
    m = copy.copy(st)
    m.values = dict(st.values)
    m.status = dict(st.status)
    m._derived = {}
    for k, v in edits.items():
        m.values[k] = v
    return m


def _status(res, name):
    return next(r["status"] for r in res if r["check"] == name)


def test_checks_catch_broken_invariants(state_and_project):
    st, _p = state_and_project
    m = st.get("ice_mass_kg").copy()
    m[0] = -1.0
    assert _status(validate.check(_mutated(st, ice_mass_kg=m)), "H4_masses_nonnegative_finite") \
        == "FAIL"  # fmt: skip
    f = st.get("ice_fraction").copy()
    mass = st.get("ice_mass_kg").copy()
    i = int(np.argmin(f))  # a cell without a body: give it a body without ice
    f[i] = 0.3
    mass[i] = 0.0
    r = validate.check(_mutated(st, ice_fraction=f, ice_mass_kg=mass))
    assert _status(r, "H5_support") == "FAIL"
    bad = st.get("firn_off_ice_kg").copy()
    land_cell = int(np.flatnonzero(st.land)[0])
    bad[land_cell] = np.nan
    assert _status(validate.check(_mutated(st, firn_off_ice_kg=bad)), "H2_no_nan_outside_na_mask") \
        == "FAIL"  # fmt: skip
    held = _mutated(st)
    held.status["paleo_glaciation_evidence"] = C.UNKNOWN  # data left behind an UNKNOWN status
    assert _status(validate.check(held), "H1_status_semantics") == "FAIL"
    with pytest.raises(C.FieldNotAvailable):
        held.get("paleo_glaciation_evidence")
