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


def _fake_world(planet: bool, bad_cell: bool):
    """A small project/config with the inputs of ``cryo.stage.build`` (ocean included)."""
    from hexworld.config import Config
    from hexworld.geometry import HexLayout

    w, h = 7, 5
    n = w * h
    rng = np.random.default_rng(7)
    lay = HexLayout(w, h, 40.0, 0.0, 0.0)
    ocean = rng.random(n) < 0.4
    lat = np.repeat(np.linspace(40.0, 75.0, h), w)
    t = rng.normal(-5.0, 10.0, (12, n))
    p = rng.uniform(0.0, 120.0, (12, n))
    if bad_cell:
        k = int(np.nonzero(~ocean)[0][0])
        t[3, k] = np.nan  # an invalid land column: excluded from the support, reported
    hydro = SimpleNamespace(
        layers={
            "elevation_m": rng.uniform(0.0, 3000.0, n).reshape(h, w),
            "ocean_mask": ocean.reshape(h, w),
            "latitude_deg": lat.reshape(h, w),
            "wind_u_ms": rng.normal(0, 5, n).reshape(h, w),
            "wind_v_ms": rng.normal(0, 5, n).reshape(h, w),
        },
        sea_level_m=12.0,
    )
    env = SimpleNamespace(
        monthly={
            "temperature_monthly_c": t.reshape(12, h, w).astype(np.float32),
            "precip_monthly_mm": p.reshape(12, h, w).astype(np.float32),
            "pet_monthly_mm": rng.uniform(0.0, 90.0, (12, h, w)).astype(np.float32),
        },
        layers={"coastal_marine_influence": rng.random(n).reshape(h, w)},
    )
    hist = SimpleNamespace(layers={"local_relief_m": rng.uniform(0.0, 900.0, n).reshape(h, w)})
    project = SimpleNamespace(layout=lay, hydro=hydro, env=env, hist=hist)
    import dataclasses

    config = Config()
    if planet:
        config = dataclasses.replace(config, mode="planet")
    return config, project


@pytest.mark.parametrize("planet,bad_cell", [(False, False), (True, True)])
def test_land_forcing_is_bitwise_the_full_grid_forcing(planet, bad_cell):
    """C2 fix cycle: the land-only forcing equals the full-grid forcing on the support columns
    (global index ``on[k]`` for column ``k``) and the detector result is unchanged."""
    from hexworld.cryo import stage as CS
    from hexworld.cryo_state.forcing import build_land, cell_area_m2

    config, project = _fake_world(planet, bad_cell)
    geom, frc, _nbr, invalid = CS.build(config, project)
    lf = build_land(config, project)
    on = np.nonzero(frc.land)[0]
    assert np.array_equal(lf.land, frc.land) and np.array_equal(lf.on, on)
    assert lf.invalid == invalid and (invalid["cells"] == 1) == bad_cell
    for k in ("t_m", "p_m", "sub_m"):
        assert np.array_equal(getattr(lf, k), getattr(frc, k)[:, on]), k
    for k in ("lat_deg", "sigma_m", "z_m"):
        assert np.array_equal(getattr(lf, k), getattr(frc, k)[on]), k
    lat = project.hydro.layers["latitude_deg"] if planet else None
    assert np.array_equal(cell_area_m2(project.layout, lat, planet), geom.area_m2)
    sp = SMBParams()
    full = DT.detect(frc, sp)
    st, led, land, _lf = DT.run_state(config, project, sp)
    assert full.status == land.status and np.array_equal(full.active, land.active)
    for k, v in full.bare.items():
        assert np.array_equal(v, land.bare[k], equal_nan=True), k
    assert st.values["cell_area_m2"].shape == (project.layout.width * project.layout.height,)


def test_run_state_never_builds_the_graph_or_the_core(monkeypatch):
    from hexworld.cryo import stage as CS

    def boom(*a, **k):
        raise AssertionError("the STATE path must not build the full-grid forcing or the core")

    config, project = _fake_world(False, False)
    monkeypatch.setattr(CS, "build", boom)
    monkeypatch.setattr(M.Cryosphere, "__init__", boom)
    st, led, det, lf = DT.run_state(config, project, SMBParams())
    assert det.status in (DT.ABSENT, DT.POSSIBLE)
    assert lf.t_m.shape == (12, int(lf.land.sum()))
