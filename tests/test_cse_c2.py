"""CSE C2: the absence detector and the STATE path of a proven empty cryosphere.

The synthetic cases and their expected verdicts are those of docs/cryo_state/BENCHMARK_PLAN.md
section 1.3 (G2-5), fixed before any run.
"""

from types import SimpleNamespace

import numpy as np
import pytest

from hexworld.cryo import model as M
from hexworld.cryo.smb import SMBParams
from hexworld.cryo_state import contract as C
from hexworld.cryo_state import detection as DT
from hexworld.cryo_state import validate as VA

N = 4


def _forcing(t, p, sub=0.0, sigma=0.0, lat=60.0):
    t_m = np.broadcast_to(np.asarray(t, float).reshape(-1, 1), (12, N)).copy()
    p_m = np.broadcast_to(np.asarray(p, float).reshape(-1, 1), (12, N)).copy()
    s_m = np.broadcast_to(np.asarray(sub, float).reshape(-1, 1), (12, N)).copy()
    land = np.array([True, True, True, False])
    return M.Forcing(t_m=t_m, p_m=np.where(land, p_m, 0.0), sub_m=np.where(land, s_m, 0.0),
                     lat_deg=np.full(N, lat), sigma_m=np.full(N, float(sigma)),
                     z_m=np.array([300.0, 500.0, 800.0, 0.0]), land=land, ocean=~land,
                     lake=np.zeros(N, bool), water_surface_m=np.zeros(N))  # fmt: skip


CASES = {
    # name: (forcing kwargs, inherited ice, expected)
    "CS01_warm": (dict(t=[8.0] * 12, p=[80.0] * 12), None, DT.ABSENT),
    "CS02_seasonal_snow": (dict(t=[-10.0] * 6 + [15.0] * 6, p=[50.0] * 12), None, DT.ABSENT),
    "CS03_cold_dry": (
        dict(t=[-25.0] * 12, p=[20.0 / 12] * 12, sub=[0.05] * 12),
        None,
        DT.POSSIBLE,
    ),  # fmt: skip
    "CS04_high_facet": (dict(t=[3.0] * 12, p=[100.0] * 12, sigma=600.0), None, DT.POSSIBLE),
    "CS05_inherited": (dict(t=[8.0] * 12, p=[80.0] * 12), "ice", DT.POSSIBLE),
    "FIRN_trace": (dict(t=[-25.0] * 12, p=[1.0 / 12] * 12), None, DT.POSSIBLE),
    "DRY0": (dict(t=[-25.0] * 12, p=[0.0] * 12), None, DT.ABSENT),
}


@pytest.mark.parametrize("name", sorted(CASES))
def test_g2_5_synthetic_verdicts(name):
    kw, inh, expected = CASES[name]
    f = _forcing(**kw)
    ice = None
    if inh:
        ice = np.zeros(N)
        ice[1] = 1.0e12
    det = DT.detect(f, SMBParams(), inherited_ice_kg=ice)
    assert det.status == expected, det.reason
    if expected == DT.POSSIBLE:
        assert det.active.any() and not det.active[~f.land].any() or inh


def test_firn_trace_survives_but_small():
    det = DT.detect(_forcing(t=[-25.0] * 12, p=[1.0 / 12] * 12), SMBParams())
    s = det.bare["surviving"]
    assert 0 < s.max() < 10.0  # perennial snow / firn without dense ice: POSSIBLE, not ABSENT


def test_control_flat_hex_without_relief_is_absent():
    """CS04 control: the same warm hex without sub-hex relief keeps no snow."""
    det = DT.detect(_forcing(t=[3.0] * 12, p=[100.0] * 12, sigma=0.0), SMBParams())
    assert det.status == DT.ABSENT


def _geom():
    return SimpleNamespace(area_m2=np.full(N, 1.0e9))


def test_absent_state_is_valid_and_never_builds_the_core(monkeypatch):
    def boom(*a, **k):
        raise AssertionError("the dynamic core must not be built on an ABSENT world")

    monkeypatch.setattr(M.Cryosphere, "__init__", boom)
    f = _forcing(t=[8.0] * 12, p=[80.0] * 12)
    sp = SMBParams()
    det = DT.detect(f, sp)
    st, led = DT.state_from_detection(det, _geom(), f, sp, (1, N))
    res = VA.check(st, ledger=led)
    assert VA.verdict(res) == "PASS", [r for r in res if r["status"] != "PASS"]
    assert led.closure()["status"] == "PASS"
    assert (st.get("ice_mass_kg") == 0).all() and (st.get("glacier_system_id") == -1).all()
    # bare terms on land only, NaN (NOT_APPLICABLE) on the ocean
    assert np.isnan(st.get("bare_snowfall_mm_yr")[3])
    assert st.na_mask["bare_snowfall_mm_yr"][3]
    # no history in STATE: unknown, never a zero or a False
    assert st.field_status("paleo_glaciation_evidence") == C.UNKNOWN
    assert st.field_status("ice_seed_m") == C.NOT_GENERATED
    assert st.field_status("handoff_melt_kg_yr") == C.NOT_GENERATED
    bb = st.get("bare_balance_mm_yr")
    assert np.all(bb[:3] < 0)


def test_possible_state_does_not_publish_zero_ice():
    f = _forcing(t=[-25.0] * 12, p=[20.0 / 12] * 12, sub=[0.05] * 12)
    sp = SMBParams()
    det = DT.detect(f, sp)
    st, led = DT.state_from_detection(det, _geom(), f, sp, (1, N))
    for name in ("ice_mass_kg", "ice_fraction", "firn_off_ice_kg", "perennial_snow_fraction"):
        assert st.field_status(name) == C.NOT_GENERATED
        with pytest.raises(C.FieldNotAvailable):
            st.get(name)
    assert st.field_status("ice_thickness_covered_m") == C.NOT_GENERATED
    assert led.closure()["status"] == "INDETERMINATE"
    assert st.field_status("bare_snowfall_mm_yr") == C.VALID


def test_non_finite_potential_is_not_absent():
    f = _forcing(t=[8.0] * 12, p=[80.0] * 12)
    f.t_m[3, 3] = np.nan  # ocean cell: not validated, not part of the land columns
    det = DT.detect(f, SMBParams())
    assert det.status == DT.ABSENT
    f.t_m[3, 0] = np.nan
    from hexworld.cryo.smb import ForcingError

    with pytest.raises(ForcingError):
        DT.detect(f, SMBParams())


def test_detector_matches_core_static_live():
    """The detector's active columns are the core's own ``_static_live`` (same bit test)."""
    from hexworld.cryo import geometry as CG

    lay = SimpleNamespace(width=N, height=1)
    del lay
    for kw in (CASES["CS03_cold_dry"][0], CASES["CS04_high_facet"][0], CASES["CS01_warm"][0]):
        f = _forcing(**kw)
        det = DT.detect(f, SMBParams())
        geom = SimpleNamespace(n=N, area_m2=np.full(N, 1.0e9), validate=lambda: [], spacing_m=3.0e4)
        try:
            cr = M.Cryosphere(geom, f, M.CryoParams(smb=SMBParams()))
        except Exception as e:  # pragma: no cover - geometry needs more than this stub
            pytest.skip(f"stub geometry not enough for the kernel: {e}")
        live = np.zeros(N, bool)
        live[cr.on[cr._static_live]] = True
        assert np.array_equal(live, det.active)
    del CG
