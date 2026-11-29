"""TZ 6.1.1: continental relief repair — numeric references, synthetic scenarios and the
legacy / inherited_v1 integration."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from hexworld.config import Config
from hexworld.geometry import HexLayout
from hexworld.geomorph import relief_diag as rd
from hexworld.heritage import build_heritage, compact_profile, residual_relief
from hexworld.heritage.model import blend_background, weighted_target


# -- numeric references N01-N24 -------------------------------------------------------------
def test_n01_n02_n17_units_and_signed_integral():
    mm_per_yr = 1.0
    assert mm_per_yr * 1e-3 * 1e6 == pytest.approx(1000.0)  # m/Ma
    assert 0.02 * 1000.0 * 20.0 == pytest.approx(400.0)
    assert 10.0 * 20.0 + (-5.0) * 10.0 == pytest.approx(150.0)


def test_n03_residual_relief():
    assert residual_relief(1000.0, 100.0, 100.0, 100.0) == pytest.approx(100 + 900 / math.e)
    assert residual_relief(1000.0, 100.0, 100.0, 100.0) == pytest.approx(431.0915, abs=1e-4)
    with pytest.raises(ValueError):
        residual_relief(1000.0, 100.0, 1.0, 0.0)
    # R_res is never above R0
    assert residual_relief(100.0, 500.0, 0.0, 50.0) == pytest.approx(100.0)


def test_n04_compact_profile():
    assert compact_profile([0.0, 0.5, 1.0, 1.1]).tolist() == pytest.approx([1, 0.5625, 0, 0])


def test_n05_n21_blend_not_sum():
    assert weighted_target([1000.0, 1600.0], [1.0, 2.0]) == pytest.approx(1400.0)
    assert blend_background(100.0, 500.0, 0.25) == pytest.approx(200.0)
    with pytest.raises(ValueError):
        weighted_target([1.0], [0.0])


def test_n06_n07_n13_n22_arithmetic():
    assert -400.0 + 550.0 == 150.0  # ground = bedrock + sediment
    assert 150.0 - 200.0 == -50.0  # relative to the sea; no mask inferred from it
    assert (1 * 100 + 3 * 300) / 4 == 250.0
    assert 0.2 * 500 + 0.8 * 100 == pytest.approx(180.0)


def test_n10_t47_plane_slope_on_hexes():
    lay = HexLayout(60, 40, 25.0, 0.0, 0.0)
    x, y = lay.centers()
    z = 0.1 * x * 1000.0 + 0.2 * y * 1000.0
    s = rd.plane_slope_deg(z.ravel(), np.ones(z.size, bool), lay)
    assert np.nanmin(s) == pytest.approx(12.6044, abs=1e-3)
    assert np.nanmax(s) == pytest.approx(12.6044, abs=1e-3)


def test_n12_n24_weighted_quantiles():
    v = [10, 20, 30, 40, 50]
    assert rd.weighted_quantile(v, [1] * 5, 0.05) == 10
    assert rd.weighted_quantile(v, [1] * 5, 0.95) == 50
    assert rd.weighted_quantile([100, 300], [1, 3], 0.25) == 100
    assert rd.weighted_quantile([100, 300], [1, 3], 0.26) == 300


def test_n14_n16_reduction_and_diameter():
    assert rd.relative_reduction(1000.0, 400.0) == pytest.approx(0.6)
    assert rd.relative_reduction(0.0, 0.0) is None
    assert rd.equivalent_diameter_km(100.0 * math.pi) == pytest.approx(20.0)


def test_n15_flat_top_geometry():
    lay = HexLayout(4, 4, math.sqrt(3) * 10.0, 0.0, 0.0)  # side s = 10 km
    assert lay.radius == pytest.approx(10.0)
    assert lay.hex_area_km2 == pytest.approx(259.807621, abs=1e-5)
    assert lay.spacing_km == pytest.approx(17.320508, abs=1e-6)


def test_n19_t46_unresolvable_radius_is_nan_not_zero():
    assert not rd.resolvable(50.0, 75.0, 20)
    assert rd.resolvable(150.0, 75.0, 7)
    assert not rd.resolvable(150.0, 75.0, 6)
    lay = HexLayout(30, 20, 75.0, 0.0, 0.0)
    w = rd.window_relief(np.zeros(600), np.ones(600, bool), lay, 50.0)
    assert not w["resolvable"] and np.isnan(w["R"]).all()


def test_n23_t02_constant_field_detected_as_flat():
    lay = HexLayout(60, 40, 25.0, 0.0, 0.0)
    z = np.full(lay.width * lay.height, 250.0)
    land = np.ones(z.size, bool)
    arrs, s = rd.flat_diagnostics(z, land, lay)
    r = arrs["R150_m"]
    assert np.nanmax(r) == 0.0 and np.isfinite(r).any()
    assert arrs["near_constant"][np.isfinite(r)].all()
    assert s["flat_fraction_land"] > 0.5  # windows at the edge may lack samples
    assert s["unexplained_flat_km2"] > 0.0  # never noise-filled


def test_window_matches_brute_force_on_both_column_parities():
    lay = HexLayout(80, 60, 25.0, 0.0, 0.0)
    rng = np.random.default_rng(3)
    z = rng.normal(size=lay.width * lay.height) * 100
    w = rd.window_relief(z, np.ones(z.size, bool), lay, 150.0)
    x, y = (a.ravel() for a in lay.centers())
    for i in (30 * 80 + 40, 30 * 80 + 41):
        m = np.hypot(x - x[i], y - y[i]) <= 150.0 + 1e-9
        v = np.sort(z[m])
        k = v.size
        assert w["count"][i] == k
        ref = v[math.ceil(0.95 * k) - 1] - v[math.ceil(0.05 * k) - 1]
        assert w["R"][i] == pytest.approx(ref, rel=1e-5)


def test_t48_six_connectivity_does_not_cross_the_sea():
    lay = HexLayout(20, 10, 25.0, 0.0, 0.0)
    m = np.zeros((10, 20), bool)
    m[:, 2:6] = True
    m[:, 8:12] = True  # two land strips separated by sea columns 6-7
    lab, sizes = rd.components(m.ravel(), lay)
    assert sizes.size == 2 and sorted(sizes.tolist()) == [40, 40]
    assert (lab[~m.ravel()] == -1).all()


def test_n08_t36_implicit_incision_n1():
    from hexworld.stages.landscape import implicit_incision

    z = implicit_incision([100.0, 500.0], [0, 0], [0, 1], [0.0, 1.0], 0.0, [True, False])
    assert z[1] == pytest.approx(300.0) and z[0] == 100.0


def test_n18_t37_t39_differential_diffusion_conserves_and_differs():
    from hexworld.stages.hydrology import hex_graph
    from hexworld.stages.landscape import _laplacian_var, differential_diffusivity

    lay = HexLayout(30, 20, 25.0, 0.0, 0.0)
    g = hex_graph(lay)
    rng = np.random.default_rng(1)
    z = rng.normal(size=lay.width * lay.height) * 100.0
    coef = differential_diffusivity(rng.uniform(0.2, 0.95, z.size), np.zeros(z.size))
    assert coef.min() >= 0.2 and coef.max() <= 1.0
    dz = _laplacian_var(z, g, coef)
    assert abs(dz.sum()) < 1e-9 * np.abs(dz).sum()  # closed domain: volume kept
    # same bump, two rocks: the resistant one is lowered less (causal, not random)
    bump = np.zeros(z.size)
    bump[10 * 30 + 15] = 100.0
    soft = _laplacian_var(bump, g, np.full(z.size, 1.0))
    hard = _laplacian_var(bump, g, np.full(z.size, 0.3))
    assert -hard[10 * 30 + 15] < -soft[10 * 30 + 15]


# -- synthetic heritage ----------------------------------------------------------------------
def _synthetic(seed="ReliefT12", **kw):
    ny, nx, cell = 120, 160, 50.0
    grid = {"x0_km": 0.0, "y0_km": 0.0, "cell_km": cell, "nx": nx, "ny": ny}
    yy, xx = np.mgrid[0:ny, 0:nx]
    cont = np.zeros((ny, nx))
    cont[10:110, 10:150] = 1.0  # one plate-interior continent 7000 x 5000 km, no boundaries
    craton = np.clip((xx - 10) / 140.0, 0, 1)  # cratonic east, terranes west
    land0 = cont > 0.5
    model = build_heritage(seed, grid, cont, craton, [], land0=land0, **kw)
    x = (xx * cell).ravel().astype(float)
    y = (yy * cell).ravel().astype(float)
    dist_edge = np.minimum.reduce([xx - 10, 149 - xx, yy - 10, 109 - yy]).ravel() * cell
    c = np.where(cont.ravel() > 0.5, dist_edge, -100.0)
    return model, x, y, c, cont.ravel() > 0.5


def test_t09_t12_interior_belts_far_from_any_boundary():
    model, x, y, c, land = _synthetic()
    kinds = {p.kind for p in model.provinces}
    assert len(model.provinces) >= 3 and len(kinds) >= 2  # distinct geology
    ev = model.evaluate(x, y, c, 50.0)
    interior = land & (c > 600.0)
    assert (ev["province_id"][land] >= 0).mean() > 0.95
    belt = ev["belt_m"][interior]
    assert (belt > 150.0).sum() > 30  # regional old relief with no active boundary at all
    visible = [s for s in model.structures if s.kind == "suture_belt" and s.visible]
    assert visible and all(s.provenance == "generated_prehistory" for s in visible)
    assert (ev["relief_m"][~land] == 0).all()  # nothing on oceanic crust


def test_t13_t14_s17_detail_off_keeps_regional_structure():
    model, x, y, c, land = _synthetic(detail=0.0)
    ev = model.evaluate(x, y, c, 50.0)
    assert np.abs(ev["texture_m"]).max() == 0.0
    lay_like = ev["relief_m"][land & (c > 600)]
    assert np.percentile(lay_like, 95) - np.percentile(lay_like, 5) > 200.0


def test_t15_buried_belt_keeps_basement_without_surface_relief():
    found = False
    for k in range(12):
        model, *_ = _synthetic(seed=f"ReliefT15s{k}")
        for s in model.structures:
            if s.kind == "suture_belt" and not s.visible:
                assert s.relief_m == 0.0 and "buried" in s.reason
                found = True
    assert found


def test_t16_young_world_has_no_older_events():
    model, *_ = _synthetic(world_age_ma=300.0)
    for p in model.provinces:
        assert p.basement_age_ma <= 300.0 and p.assembly_age_ma <= p.basement_age_ma
    for s in model.structures:
        assert s.age_ma <= 300.0 + 1e-6


def test_t17_t19_reactivation_is_a_separate_dated_event():
    for k in range(10):
        model, *_ = _synthetic(seed=f"ReliefT19s{k}", reactivation=3.0)
        if model.events:
            break
    assert model.events
    for e in model.events:
        s = model.structures[e.structure_id]
        assert e.start_age_ma >= e.end_age_ma >= 0.0
        assert e.start_age_ma < s.age_ma  # uplift younger than the belt
        assert e.displacement_m == pytest.approx(
            min(e.rate_m_per_ma * (e.start_age_ma - e.end_age_ma), 1400.0), rel=1e-2
        )


def test_t18_no_reactivation_without_an_event():
    model, *_ = _synthetic(reactivation=0.0)
    assert model.events == []


def test_t22_t23_determinism_and_namespaces():
    a, x, y, c, _ = _synthetic()
    b, *_ = _synthetic()
    assert a.describe() == b.describe()
    ea, eb = a.evaluate(x, y, c, 50.0), b.evaluate(x, y, c, 50.0)
    for k in ea:
        assert np.array_equal(ea[k], eb[k], equal_nan=True)
    # reactivation strength changes events only, never the provinces
    r, *_ = _synthetic(reactivation=2.0)
    assert [p.anchor_km for p in r.provinces] == [p.anchor_km for p in a.provinces]
    assert [p.kind for p in r.provinces] == [p.kind for p in a.provinces]


def test_t32_one_belt_per_seam():
    model, *_ = _synthetic()
    seams = [tuple(sorted(s.provinces)) for s in model.structures if s.kind == "suture_belt"]
    assert len(seams) == len(set(seams))


def test_s15_small_island_gets_no_province_catalogue():
    grid = {"x0_km": 0.0, "y0_km": 0.0, "cell_km": 50.0, "nx": 40, "ny": 40}
    cont = np.zeros((40, 40))
    cont[18:22, 18:22] = 1.0  # 40 000 km2
    model = build_heritage("ReliefS15", grid, cont, np.zeros_like(cont), [])
    assert model.provinces == [] and model.rejected


def test_coast_plain_kept_and_resolution_independent_features():
    model, x, y, c, land = _synthetic()
    coast_band = land & (c < 100.0)
    ev = model.evaluate(x, y, c, 50.0)
    assert np.abs(ev["relief_m"][coast_band]).max() == 0.0
    # same material point, two hex sizes: the structure is the same, only anti-aliasing
    ev25 = model.evaluate(x, y, c, 25.0)
    inner = land & (c > 800)
    assert np.corrcoef(ev["relief_m"][inner], ev25["relief_m"][inner])[0, 1] > 0.9


# -- configuration and legacy ----------------------------------------------------------------
def test_config_legacy_for_old_settings_and_new_default():
    assert Config().history.relief_model == "inherited_v1"
    d = Config().to_dict()
    d["history"].pop("relief_model")
    assert Config.from_dict(d).history.relief_model == "legacy"
    d2 = Config().to_dict()
    assert Config.from_dict(d2).history.relief_model == "inherited_v1"


def test_world_code_round_trip_keeps_relief_model():
    from hexworld import world_tools as wt

    for model in ("legacy", "inherited_v1"):
        cfg = replace(Config(seed="Code611"), history=replace(Config().history, relief_model=model))
        back, _t = wt.parse_world_code(wt.world_code(cfg))
        assert back.history.relief_model == model


@pytest.mark.slow
def test_t08_t13_t55_legacy_and_inherited_share_plates_and_history():
    from hexworld import generate

    cfg = Config(seed="Relief611i", width=70, height=50, hex_spacing_km=60.0)
    leg = generate(replace(cfg, history=replace(cfg.history, relief_model="legacy")), through="v3")
    new = generate(cfg, reuse=leg, through="v3")
    assert "geo_history" in new.stats["reused_stages"]
    for k in ("plate_id",):
        assert np.array_equal(leg.layers[k], new.layers[k])
    assert np.array_equal(leg.geo.layers["macro_elevation_m"], new.geo.layers["macro_elevation_m"])
    assert np.abs(leg.hist.layers["heritage_relief_m"]).max() == 0.0
    her = new.hist.layers["heritage_relief_m"]
    diff = new.hist.layers["elevation_m"].astype(float) - leg.hist.layers["elevation_m"].astype(
        float
    )
    land = leg.hist.layers["continental_fraction"] > 0.5
    assert np.abs(her[land]).max() > 50.0
    # the heritage is the whole difference away from the mountain patch / specks rules
    close = np.abs(diff - her) < 1.0
    assert close.mean() > 0.9
    # T30 / S04: a thick fill of the window keeps its plain (old relief buried)
    sed = new.hist.layers["sediment_thickness_m"]
    thick = land & (sed > 600.0)
    if thick.any():
        assert np.abs(her[thick]).max() <= 0.02 * np.abs(her[land]).max() + 1.0
    # the model is described in the history summary (provinces, structures, events)
    h = new.hist.summary["heritage"]
    assert h["status"].startswith("generated_prior") and h["provinces"]
    assert new.hist.summary["relief_model"] == "inherited_v1"
    assert leg.hist.summary["heritage"] is None
    # the new layers pass the history validation (NaN = "none" for the age layers)
    assert new.hist.validation["ok"], new.hist.validation["errors"]


# -- structure shapes (T24, T26, T27) and display (T64) ---------------------------------------
def test_t24_fold_belt_has_parallel_ridges_and_valleys():
    from hexworld.heritage.model import compact_profile, ridge_modulation

    g = np.linspace(-150.0, 150.0, 601)
    fine = compact_profile(g / 150.0) * ridge_modulation(g, 60.0, 0.4, 10.0)
    peaks = np.nonzero((fine[1:-1] > fine[:-2]) & (fine[1:-1] > fine[2:]))[0]
    lows = np.nonzero((fine[1:-1] < fine[:-2]) & (fine[1:-1] < fine[2:]))[0]
    assert len(peaks) >= 3 and len(lows) >= 2  # crest on the axis + side ridges, valleys
    assert abs(g[1 + peaks[np.argmax(fine[1 + peaks])]]) < 1.0  # main crest on the axis
    # unresolved on a coarse grid: one smooth swell, no stripes (anti-aliasing)
    coarse = compact_profile(g / 150.0) * ridge_modulation(g, 60.0, 0.4, 50.0)
    assert np.allclose(coarse, compact_profile(g / 150.0))


def test_t26_tilted_block_is_asymmetric_with_a_scarp_and_half_graben():
    from hexworld.heritage.model import fault_block_profile

    x = np.linspace(-120.0, 120.0, 2401)
    z = fault_block_profile(x, 50.0, 8.0, 800.0, 5.0)
    i_top = int(np.argmax(z))
    assert z[i_top] > 500.0
    back = np.abs(np.gradient(z[: i_top + 1], x[: i_top + 1])).max()
    front = np.abs(np.gradient(z[i_top:], x[i_top:])).max()
    assert front > 2.5 * back  # steep scarp, gentle back slope
    assert z.min() < -50.0 and x[int(np.argmin(z))] > x[i_top]  # half-graben in front


def test_t27_platform_arch_is_broad_and_gentle():
    model, x, y, c, land = _synthetic(seed="ReliefT27", density=2.0)
    arches = [s for s in model.structures if s.kind == "platform_arch"]
    assert arches
    s = max(arches, key=lambda a: a.displacement_m)
    assert s.half_length_km >= 250.0 and s.half_width_km >= 100.0
    # mean slope of a dome of height H over its half width: H / half width << mountains
    assert s.displacement_m / (s.half_width_km * 1000.0) < 0.01


def test_t64_display_never_changes_physical_arrays(hist_project):
    from hexworld import views

    before = (hist_project.content_hashes(), hist_project.hist.content_hashes())
    v = views.VIEWS["heritage"]
    if v.availability(hist_project)[0]:
        for m in v.modes:
            v.render(hist_project, m.id, v.default_overlays())
    after = (hist_project.content_hashes(), hist_project.hist.content_hashes())
    assert before == after
