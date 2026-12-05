"""TG2 (TerraSpan 2.0) prototype: the TZ TG2 test matrix items the prototype covers.

The numbers in the test names follow the TZ table (T01..T26). Items that need parts of
TG2 that do not exist yet (T02 sphere, T04 remap, T10 folds, T16 tiles, T20/T21 replay,
T25 UI, T26 export) are listed as N/A in docs/TG2_AUDIT.md, not faked here.
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

import numpy as np
import pytest

from hexworld.stages.hydrology import route
from hexworld.tg2 import erosion as E
from hexworld.tg2 import fixtures as F
from hexworld.tg2 import ocean, sealevel

SRC = pathlib.Path(__file__).resolve().parents[1] / "src" / "hexworld"


def _run(fx, duration_yr, steps, **kw):
    st = E.SurfaceState.from_mean(fx.z, fx.area_m2)
    p = E.with_params(E.Params(), duration_yr=duration_yr, steps=steps, **kw)
    led = E.evolve(
        st,
        fx.graph,
        fx.outlet,
        fx.runoff_mm_yr,
        fx.uplift_m_yr,
        p,
        fx.shape,
        fx.spacing_m,
        fx.resistance,
        fx.sea,
    )
    return st, led


def test_t01_hex_graph_reciprocal_and_equal_spacing():
    fx = F.flat(50.0)
    nbr, dist = fx.graph.nbr, fx.graph.dist
    for i in range(nbr.shape[0]):
        for k in range(6):
            j = nbr[i, k]
            if j >= 0:
                assert i in nbr[j]
    valid = nbr >= 0
    assert np.allclose(dist[valid], fx.spacing_m, rtol=1e-6)
    assert fx.graph.border.any() and not fx.graph.border.all()


def test_t03_same_input_same_result():
    a, la = _run(F.orogen(75.0, True), 2e6, 4)
    b, lb = _run(F.orogen(75.0, True), 2e6, 4)
    assert np.array_equal(a.z_ridge, b.z_ridge) and np.array_equal(a.z_valley, b.z_valley)
    assert la.residual_kg() == lb.residual_kg()


def test_t05_plateau_canyon_fixed_fraction_geometry():
    # A = 1000 km^2, f = 0.08, valley incision 1000 m: mean -80 m, V = 80 km^3
    st = E.SurfaceState.from_mean(np.array([1500.0]), 1000e6, valley_fraction=0.08)
    before = st.z_mean.copy()
    vol = st.incise_valley(1000.0)
    assert st.z_mean[0] - before[0] == pytest.approx(-80.0)
    assert vol == pytest.approx(80e9)


def test_t06_implicit_incision_never_crosses_receiver():
    # a 1-D chain draining to cell 0; huge a_dt (stiff) and a threshold
    z = np.array([0.0, 100.0, 300.0, 600.0])
    rc = np.array([0, 0, 1, 2])
    order = np.array([0, 1, 2, 3])
    skip = np.array([True, False, False, False])
    for a in (1e-3, 1.0, 1e6):
        zn = E.implicit_incision(z, rc, order, np.full(4, a), 0.0, skip)
        assert np.all(zn[1:] >= zn[rc[1:]] - 1e-9)
        assert np.all(zn <= z + 1e-12)
    # a threshold larger than the stream-power cut leaves the cell untouched
    zn = E.implicit_incision(z, rc, order, np.full(4, 1e-3), 10.0, skip)
    assert np.array_equal(zn, z)
    # n = 1 reference: z1 = (z1* + a z0) / (1 + a)
    zn = E.implicit_incision(z, rc, order, np.full(4, 0.5), 0.0, skip)
    assert zn[1] == pytest.approx((100.0 + 0.5 * 0.0) / 1.5)


def test_t07_flat_without_runoff_is_untouched():
    fx = F.flat(50.0, runoff=0.0)
    st, led = _run(fx, 5e6, 10)
    assert np.allclose(st.z_mean, fx.z, atol=1e-9)
    assert led.eroded_bedrock_kg == 0.0


def test_t08_active_orogen_keeps_high_relief():
    fx = F.orogen(50.0, True)
    belt = fx.z > 2000
    st, _ = _run(fx, 15e6, 60)
    # 1 mm/yr of rock uplift: the belt stays a mountain range (no prescribed floor) ...
    assert st.z_mean[belt].mean() > 1200.0
    # (up to 1.23 the max was 5.1 km on the window edge, which was uplifted but never cut;
    # the interior peaked at 2.87 km then as now)
    assert st.z_mean.max() > 2500.0
    assert st.z_mean[fx.graph.border].max() <= st.z_mean[~fx.graph.border].max()
    # ... and is bounded by erosion, not clipped
    assert st.z_mean.max() < 8000.0


def test_t09_ancient_orogen_decays_slower_in_resistant_rock():
    fx = F.orogen(50.0, False)
    belt = fx.z > 2000
    hard, _ = _run(fx, 20e6, 40)
    soft_fx = F.orogen(50.0, False)
    soft_fx.resistance[:] = 0.4
    soft, _ = _run(soft_fx, 20e6, 40)
    assert hard.z_mean[belt].mean() < fx.z[belt].mean()  # erosion can remove mountains
    assert soft.z_mean[belt].mean() < hard.z_mean[belt].mean()


def test_t09_rivers_end_at_sea_surface_not_sea_floor():
    fx = F.orogen(50.0, False)
    fx.z[fx.sea] = -3000.0  # deep sea next to the coast
    st, _ = _run(fx, 20e6, 40, flexure_km=0.0)
    land = ~fx.sea
    assert st.z_valley[land].min() >= -1e-6
    # with isostasy a coastal valley may sink a little under its own deposits, never towards
    # the sea floor
    st, _ = _run(fx, 20e6, 40)
    assert st.z_valley[land].min() > -10.0


def test_t11_basin_fill_mass_matches_geometry():
    # the closed rift graben is a lake: the shoulders fill it
    fx = F.rift(50.0)
    st, led = _run(fx, 10e6, 20)
    assert led.deposited_kg > 0
    p = E.Params()
    solid = p.rho_grain * (1.0 - p.porosity)
    stored = st.stored_sediment_m3() * solid
    assert stored == pytest.approx(led.deposited_kg - led.eroded_sediment_kg, rel=1e-9)


def test_t12_gdh1_age_depth():
    ages = np.linspace(0.0, 200.0, 401)
    d = ocean.gdh1_depth(ages)
    assert d[0] == pytest.approx(2600.0)
    assert np.all(np.isfinite(d))
    young, old = ages <= 20, ages > 20
    assert np.all(np.diff(d[young]) > 0) and np.all(np.diff(d[old]) > 0)
    assert d[-1] < 5651.0  # plate model saturates
    assert abs(ocean.JUMP_20MA_M) < 20.0
    # the legacy half-space law is ~600 m deeper at 100 Ma
    assert ocean.legacy_depth(100.0) - ocean.gdh1_depth(100.0) == pytest.approx(602.0, abs=5.0)


def test_t13_sea_level_modes():
    fx = F.rift(50.0)
    fx.z = fx.z + np.random.default_rng(1).normal(0.0, 5.0, fx.z.size)  # no tied heights
    z = fx.z.copy()
    zs = sealevel.level_for_land_fraction(z, fx.area_m2, 0.6)
    assert np.mean(z > zs) == pytest.approx(0.6, abs=2.0 / z.size)
    assert np.array_equal(z, fx.z)  # heights are not rescaled
    seeds = fx.graph.border
    levels = np.linspace(z.min(), z.max(), 12)
    vols = [sealevel.ocean_volume(z, fx.area_m2, lv, seeds, fx.graph) for lv in levels]
    assert np.all(np.diff(vols) >= 0)
    lvl, oc, iso = sealevel.level_for_volume(z, fx.area_m2, vols[4], seeds, fx.graph)
    assert sealevel.ocean_volume(z, fx.area_m2, lvl, seeds, fx.graph) == pytest.approx(
        vols[4], rel=1e-4
    )
    assert not (oc & iso).any()
    # the closed rift floor below the level, cut off from the edge, is not ocean
    basin = F.sedimentary_basin(50.0)
    _, oc2, iso2 = sealevel.level_for_volume(
        basin.z, basin.area_m2, 1e12, basin.graph.border, basin.graph
    )
    assert iso2.any() and not (oc2 & iso2).any()


def test_t14_closed_drainage_has_no_cycles():
    fx = F.sedimentary_basin(50.0)
    rt = route(fx.z, fx.outlet, fx.graph)
    n = fx.z.size
    for c in range(n):
        k, seen = c, 0
        while rt.receiver[k] != k:
            k = rt.receiver[k]
            seen += 1
            assert seen <= n
    assert np.array_equal(rt.routing_m >= fx.z - 1e-9, np.ones(n, bool))


@pytest.mark.parametrize("maker", [F.orogen, F.plateau_canyon, F.rift, F.sedimentary_basin])
def test_t15_sediment_mass_closes(maker):
    st, led = _run(maker(50.0), 5e6, 10)
    assert led.relative_residual() < 1e-12
    if maker is not F.sedimentary_basin:  # filled to the spill level: a lake, nothing cut
        assert led.eroded_bedrock_kg + led.eroded_sediment_kg > 0


def test_t17_rotation_does_not_change_the_belt():
    a = F.orogen(50.0, True, angle_deg=0.0)
    b = F.orogen(50.0, True, angle_deg=60.0)
    sa, _ = _run(a, 10e6, 40)
    sb, _ = _run(b, 10e6, 40)
    ma, mb = sa.z_mean[a.z > 2000].mean(), sb.z_mean[b.z > 2000].mean()
    assert abs(ma - mb) / ma < 0.15


def _belt_mean(sp):
    fx = F.orogen(sp, True)
    st, _ = _run(fx, 15e6, 60)
    return st.z_mean[fx.z > 2000].mean()


def test_t18_resolution_25_50_km():
    a, b = _belt_mean(25.0), _belt_mean(50.0)
    assert abs(a - b) / a < 0.10


@pytest.mark.xfail(
    strict=True, reason="TG2 M1 open item: 75 km belt mean is ~14% higher (goal <= 10%)"
)
def test_t18_resolution_25_75_km():
    a, b = _belt_mean(25.0), _belt_mean(75.0)
    assert abs(a - b) / a < 0.10


def test_t19_time_step_convergence():
    fx = F.orogen(50.0, True)
    belt = fx.z > 2000
    a, _ = _run(fx, 10e6, 40)
    b, _ = _run(fx, 10e6, 80)
    # declared tolerance 10 % (measured 8.7 % at dt = 250 / 125 kyr, docs/TG2_AUDIT.md)
    assert abs(a.z_mean[belt].mean() - b.z_mean[belt].mean()) / b.z_mean[belt].mean() < 0.10


def _table_lowering(sp, steps):
    """A 700 m table with 2 m noise (a mosaic of shallow lakes) behind a coast; mean
    lowering 600-900 km inland after 30 Myr."""
    from hexworld.geometry import HexLayout
    from hexworld.stages.hydrology import hex_graph

    lay = HexLayout(int(1200 / (1.5 * sp / np.sqrt(3))), int(400 / sp), sp, 0, 0)
    g = hex_graph(lay)
    n = lay.width * lay.height
    x = np.tile(np.arange(lay.width), lay.height) * 1.5 * lay.radius
    z = np.where(x < 200, -2000.0, 700.0 + np.random.default_rng(1).normal(0, 2.0, n))
    sea = z <= 0
    p = E.with_params(E.Params(), duration_yr=30e6, steps=steps)
    st = E.SurfaceState.from_mean(z, lay.hex_area_km2 * 1e6, p.valley_fraction)
    shape = (lay.height, lay.width)
    E.evolve(st, g, sea, np.full(n, 300.0), np.zeros(n), p, shape, sp * 1e3, None, sea)
    far = (x > 800) & (x < 1100)
    return 700.0 - st.z_mean[far].mean()


def test_t27_knickpoint_runs_through_lakes():
    # with lake hexes skipped by the incision the front stopped at every spill: 30 Myr cut
    # 231 m at 50 km / 24 steps, -1 m at 6 steps and -3 m at 25 km (docs/TG2_AUDIT.md §11)
    a24, a6 = _table_lowering(50.0, 24), _table_lowering(50.0, 6)
    b24 = _table_lowering(25.0, 24)
    assert a24 > 150.0 and b24 > 150.0
    assert abs(a24 - b24) / a24 < 0.25
    assert a6 > 0.4 * a24


def test_t22_legacy_pipeline_does_not_import_tg2():
    # the only reference outside the package is the lazy import of the v4 pipeline, inside
    # the branch taken when a world chooses erosion.engine = "tg2"
    hits = {}
    for p in SRC.rglob("*.py"):
        if "tg2" in p.parts:
            continue
        lines = [
            ln for ln in p.read_text().splitlines() if "from .tg2" in ln or "hexworld.tg2" in ln
        ]
        if lines:
            hits[p.name] = lines
    assert hits == {
        "pipeline_v4.py": ["            from .tg2.adapter import evolve_tg2 as run_evolution"]
    }
    code = (
        "import sys, hexworld, hexworld.pipeline, hexworld.pipeline_v4, hexworld.api,"
        " hexworld.stages.landscape;"
        "print(any(m.startswith('hexworld.tg2') for m in sys.modules))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"


def test_uplift_limit_is_input_side_only():
    fx = F.orogen(75.0, True, uplift_mm_yr=5.0)
    st, _ = _run(fx, 10e6, 40, uplift_limit_m=4000.0, flexure_km=0.0)
    assert st.z_mean.max() <= 4000.0 + 1e-6


def test_pipeline_engine_choice(hist_project, hist_config):
    """erosion.engine = "tg2" runs the TG2 engine inside the v4 pipeline: a valid hydrology,
    a closed budget, the land share kept; TG2 is the default since 1.23, the legacy engine
    keeps its keys unchanged, and settings saved without the field read as legacy."""
    import dataclasses as dc

    from hexworld import Config
    from hexworld.api import generate_v4
    from hexworld.pipeline_v4 import v4_stage_keys

    assert hist_config.erosion.engine == "tg2"
    old = hist_config.to_dict()
    del old["erosion"]["engine"]
    assert Config.from_dict(old).erosion.engine == "legacy"
    cfg = dc.replace(
        hist_config,
        erosion=dc.replace(hist_config.erosion, engine="tg2", tg2_platform_history_ma=10.0),
    )
    leg = dc.replace(hist_config, erosion=dc.replace(hist_config.erosion, engine="legacy"))
    v = generate_v4(hist_project, cfg)
    h = v.hydro
    assert h.validation["ok"], h.validation["errors"]
    b = h.budget
    assert abs(b["closure_error_m3"]) <= 1e-6 * b["fluvial_eroded_m3"]
    assert b["tg2_platform_eroded_m3"] > 0
    z = h.layers["post_erosion_elevation_m"]
    assert np.isfinite(z).all()
    legacy = generate_v4(hist_project, leg)
    land_l = (legacy.hydro.layers["post_erosion_elevation_m"] > legacy.hydro.sea_level_m).mean()
    assert abs((z > h.sea_level_m).mean() - land_l) < 0.05
    assert [s["phase"] for s in h.steps].count("active") == cfg.erosion.steps
    # the stage key of a legacy world does not mention the new fields
    k_def = v4_stage_keys(leg, {"v3_raster": "x"}, 0.0)["v4_evolution"]
    k_old = v4_stage_keys(
        dc.replace(leg, erosion=dc.replace(leg.erosion, tg2_platform_history_ma=5)),
        {"v3_raster": "x"},
        0.0,
    )["v4_evolution"]
    assert k_def == k_old


def test_t28_last_step_has_no_rebound():
    # the response of a step comes after its incision; on the last step nothing cuts it
    # and the differential rebound dammed graded big rivers (ADR-TG2-006)
    fx = F.orogen(50.0, True)
    st0 = E.SurfaceState.from_mean(fx.z, fx.area_m2)
    st1 = E.SurfaceState.from_mean(fx.z, fx.area_m2)
    p = E.with_params(E.Params(), duration_yr=2e6, steps=4)
    args = (fx.graph, fx.outlet, fx.runoff_mm_yr, fx.uplift_m_yr, p, fx.shape, fx.spacing_m)
    led0 = E.evolve(st0, *args, fx.resistance, fx.sea)
    led1 = E.evolve(st1, *args, fx.resistance, fx.sea, last_rebound=False)
    assert led1.isostatic_volume_m3 < led0.isostatic_volume_m3
    assert led1.isostatic_volume_m3 > 0.5 * led0.isostatic_volume_m3


def test_t29_lithosphere_stiffness_from_crust_age():
    from hexworld.tg2 import engine as EN

    p = EN.EngineParams()
    s = EN.lithosphere_stiffness(np.array([0.0, 300.0, 900.0, 1500.0, 3000.0, np.nan]), 6, p)
    assert np.allclose(s, [0.0, 0.0, 0.5, 1.0, 1.0, 0.0])
    assert np.allclose(EN.lithosphere_stiffness(None, 3, p), 0.5)


def test_t30_drained_depressions_filled_only_over_draining_valleys():
    from hexworld.geometry import HexLayout
    from hexworld.stages.hydrology import hex_graph
    from hexworld.tg2.adapter import drained_depressions_filled

    lay = HexLayout(12, 10, 50.0, 0, 0)
    g = hex_graph(lay)
    x = np.tile(np.arange(lay.width), lay.height).astype(float)
    sea = x == 0
    zv = np.where(sea, -100.0, 10.0 * x)  # valley floors drain to the west coast
    zr = zv + 200.0
    zm = 0.5 * (zv + zr)
    k = 5 * lay.width + 6
    zm[k] -= 60.0  # a pit of the mean only: wide valleys in one hex
    z1, fill = drained_depressions_filled(zm, zv, zr, sea, g)
    # filled to the spill: the mean of the lower (western) neighbour, 50 m above the pit
    assert fill[k] == pytest.approx(50.0) and z1[k] == pytest.approx(zm[k] + 50.0)
    assert (fill > 0).sum() == 1
    zv2 = zv.copy()
    zv2[k] -= 200.0  # a real closed valley floor (a TG2 lake): kept
    _, fill2 = drained_depressions_filled(zm, zv2, zr, sea, g)
    assert fill2[k] == 0.0
