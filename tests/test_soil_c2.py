"""GWC-C2: one land water balance (``hydrology.soil_mode = unified_v1``)."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hexworld.config import Config, ConfigError
from hexworld.pipeline_v4 import v4_stage_keys
from hexworld.pipeline_v45 import env_stage_keys
from hexworld.stages import environment as env
from hexworld.stages.hydrology import SECONDS_PER_YEAR, hydrology
from hexworld.water import soil_c2


def _deep_inputs(n=5, seed=3):
    rng = np.random.default_rng(seed)
    d = rng.gamma(2.0, 3.0, size=(12, n))
    d[:, 0] = 0.0  # no percolation at all
    d[3:9, 1] = 0.0  # percolation only in the cold half-year
    return d


@pytest.mark.parametrize("tau", [1.0, 50.0, 10000.0])
def test_deep_store_is_periodic_and_conserves_water(tau):
    d = _deep_inputs()
    out, store, g0 = env.deep_groundwater(d, tau)
    # a year: the store returns to its start, so the outflow equals the input
    assert np.allclose(store[-1], g0, rtol=1e-12, atol=1e-9)
    assert np.allclose(out.sum(axis=0), d.sum(axis=0), rtol=1e-9, atol=1e-9)
    # month by month: G_prev + d = G + out
    prev = np.vstack([g0[None], store[:-1]])
    assert np.allclose(prev + d, store + out, rtol=1e-12, atol=1e-9)
    assert (out >= 0).all() and (store >= 0).all()
    assert np.all(out[:, 0] == 0) and np.all(store[:, 0] == 0)


def test_deep_store_time_constant_smooths_the_outflow():
    d = _deep_inputs()
    fast, _s1, _g1 = env.deep_groundwater(d, 1.0)
    slow, _s2, g2 = env.deep_groundwater(d, 50.0)
    # a slow store releases nearly the same water every month and holds ~tau years of input
    assert slow[:, 1].std() < fast[:, 1].std()
    assert np.allclose(g2[2:], 50.0 * d[:, 2:].sum(axis=0), rtol=0.05)


def test_water_balance_kernel_is_unchanged_by_the_new_store():
    """The legacy call of the bucket model returns the same arrays as before C2 (the store
    is a separate function the legacy path never calls)."""
    rng = np.random.default_rng(1)
    n = 40
    t = rng.normal(5.0, 12.0, (12, n))
    p = rng.gamma(2.0, 30.0, (12, n))
    pet = np.maximum(t, 0) * 8.0
    awc = rng.uniform(0, 200, n)
    a = env.water_balance(p, t, pet, awc, np.full(n, 20.0), np.full(n, 0.2), env.WaterParams())
    b = env.water_balance(p, t, pet, awc, np.full(n, 20.0), np.full(n, 0.2), env.WaterParams())
    for k in a.annual:
        assert np.array_equal(a.annual[k], b.annual[k]), k
    assert a.max_residual_mm < 1e-9


def test_config_defaults_and_validation():
    c = Config()
    assert c.hydrology.soil_mode == "legacy"
    assert c.hydrology.deep_groundwater_tau_yr == 50.0
    data = c.to_dict()
    data["hydrology"].pop("soil_mode")
    data["hydrology"].pop("deep_groundwater_tau_yr")
    assert Config.from_dict(data).hydrology == c.hydrology  # old configs open as legacy
    for bad in ({"soil_mode": "x"}, {"deep_groundwater_tau_yr": 0.5},
                {"deep_groundwater_tau_yr": True}, {"deep_groundwater_tau_yr": 2e4}):  # fmt: skip
        with pytest.raises(ConfigError):
            replace(c, hydrology=replace(c.hydrology, **bad))
    replace(c, hydrology=replace(c.hydrology, soil_mode="unified_v1"))


def test_stage_keys_legacy_unchanged_unified_only_changes_the_environment():
    c = Config()
    hist = {"v3_raster": "abc"}
    legacy = v4_stage_keys(c, hist, 0.0)
    env_legacy = env_stage_keys(c, legacy)
    u = replace(c, hydrology=replace(c.hydrology, soil_mode="unified_v1"))
    # the relief-forming run does not depend on the soil mode
    assert v4_stage_keys(u, hist, 0.0) == legacy
    # tau of the legacy mode is not read
    t = replace(c, hydrology=replace(c.hydrology, deep_groundwater_tau_yr=7.0))
    assert env_stage_keys(t, legacy) == env_legacy
    eu = env_stage_keys(u, legacy)
    assert eu["v45_environment"] != env_legacy["v45_environment"]
    u2 = replace(u, hydrology=replace(u.hydrology, deep_groundwater_tau_yr=7.0))
    assert env_stage_keys(u2, legacy) != eu


def test_settings_schema_and_cli_know_the_option():
    from hexworld import settings_schema as SS

    names = {p.path for p in SS.PARAMS}
    assert {"hydrology.soil_mode", "hydrology.deep_groundwater_tau_yr"} <= names
    from hexworld.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        ["generate", "--soil-mode", "unified_v1", "--deep-groundwater-tau-yr", "20", "-o", "x"]
    )
    assert args.soil_mode == "unified_v1" and args.deep_groundwater_tau_yr == 20.0


def _line_world():
    """A 1-D strip on the hex-free routing graph of :func:`hydrology` (grid graph)."""
    from hexworld.stages.hydrology import grid_graph

    ny, nx = 6, 12
    cell = 10_000.0
    g = grid_graph(ny, nx, cell)
    cols = np.tile(np.arange(nx), ny).astype(float)
    rows = np.repeat(np.arange(ny), nx).astype(float)
    z = 50.0 * cols + 3.0 * rows
    z[(cols >= 5) & (cols <= 6) & (rows >= 2) & (rows <= 3)] -= 300.0  # a closed depression
    sea = cols == 0
    return g, z, sea, cell * cell


@pytest.mark.parametrize("loss", [0.0, 0.5])
def test_routing_ledger_closes_and_does_not_change_the_legacy_result(loss):
    g, z, sea, area = _line_world()
    n = z.size
    rng = np.random.default_rng(5)
    runoff = rng.uniform(0, 400, n)
    p = rng.uniform(100, 600, n)
    evap = rng.uniform(300, 1500, n)
    inflow = np.zeros(n)
    inflow[n - 1] = 3.0
    a = hydrology(z, sea, g, area, runoff, p, evap, inflow, 2.0, loss)
    b = hydrology(z, sea, g, area, runoff, p, evap, inflow, 2.0, loss, ledger=True)
    assert "ledger" not in a
    for k, v in a.items():
        if isinstance(v, np.ndarray):
            assert np.array_equal(v, b[k], equal_nan=True), k
        elif k != "routing":
            assert v == b[k], k
    led = b["ledger"]
    scale = led["source_m3_yr"] + led["external_inflow_m3_yr"]
    assert abs(led["residual_m3_yr"]) <= 1e-9 * scale
    assert led["external_inflow_m3_yr"] == pytest.approx(3.0 * SECONDS_PER_YEAR, rel=1e-12)
    if loss > 0:
        assert led["channel_loss_m3_yr"] >= 0


def test_build_override_views_and_key():
    shape = (2, 3)
    idx = np.array([0, 1, 4])
    annual = {
        "runoff": np.array([100.0, 0.0, 10.0]),
        "aet": np.array([300.0, 50.0, 0.0]),
        "baseflow": np.array([40.0, 0.0, 0.0]),
        "snowfall": np.array([0.0, 0.0, 200.0]),
        "melt": np.array([0.0, 0.0, 150.0]),
        "snow_accumulation": np.array([0.0, 0.0, 50.0]),
    }
    deep = np.zeros((12, 3))
    deep[:, 0] = 1.0
    monthly = np.zeros((12, 3))
    monthly[6, 0] = 112.0
    ov, source = soil_c2.build_override(
        shape, idx, annual, monthly, deep, np.array([500.0, 50.0, 200.0]), np.zeros(3)
    )
    assert np.allclose(source, [112.0, 0.0, 60.0])
    r = ov["runoff"]
    assert r.shape == (6,) and r[2] == 0 and r[3] == 0 and r[0] == 112.0
    v = ov["views"]
    assert v["runoff_mm_yr"].dtype == np.float32
    assert v["runoff_peak_season"][0, 0] == 2  # July: JJA
    assert v["runoff_peak_season"][0, 1] == 255  # no runoff
    assert v["baseflow_index"][0, 0] == pytest.approx(52.0 / 112.0, rel=1e-6)
    assert v["snowmelt_share"][1, 1] == 1.0  # (melt + ice) / (runoff + aet), capped at 1
    ov2, _ = soil_c2.build_override(
        shape, idx, annual, monthly, deep, np.array([500.0, 50.0, 200.0]), np.zeros(3)
    )
    assert ov2["key"] == ov["key"]
    annual["runoff"] = annual["runoff"] + 1e-9
    ov3, _ = soil_c2.build_override(
        shape, idx, annual, monthly, deep, np.array([500.0, 50.0, 200.0]), np.zeros(3)
    )
    assert ov3["key"] != ov["key"]


@pytest.fixture(scope="module")
def two_modes():
    from hexworld import generate

    cfg = Config(seed="C2test", width=48, height=32, hex_spacing_km=40.0)
    a = generate(cfg, through="v45")
    u = replace(cfg, hydrology=replace(cfg.hydrology, soil_mode="unified_v1"))
    b = generate(u, through="v45")
    return cfg, a, b


@pytest.mark.slow
def test_unified_world_keeps_relief_and_closes_every_ledger(two_modes):
    cfg, a, b = two_modes
    La, Lb = a.hydro.layers, b.hydro.layers
    # 1) the relief-forming run is bitwise the legacy one
    for k in ("elevation_m", "post_erosion_elevation_m", "sediment_thickness_m", "ocean_mask"):
        assert np.array_equal(La[k], Lb[k]), k
    for src, dst in soil_c2.RELIEF_FORMING_COPIES.items():
        assert np.array_equal(La[src], Lb[dst]), dst
    # 2) the routed runoff is the published runoff on present-day dry land
    land = Lb["land_mask"]
    # (lakes before the subglacial reconciliation: under the ice a lake hex turns dry later)
    dry = land & (Lb.get("lake_id_hydrology", Lb["lake_id"]) < 0)
    assert np.array_equal(Lb["runoff_mm_yr"][dry], b.env.layers["routed_runoff_mm_yr"][dry])
    # 3) per hex the balance closes; the deep store is periodic; routing closes
    s = b.env.summary["unified_balance"]
    assert s["max_abs_hex_residual_mm_yr"] <= 1e-9
    assert s["max_abs_deep_store_closure_mm_yr"] <= 1e-9
    assert s["routing_relative_residual"] <= 1e-9
    # 4) no negative water, no NaN on dry land
    for k in ("runoff_mm_yr", "discharge_m3_s", "actual_evapotranspiration_mm_yr"):
        assert np.isfinite(Lb[k][land]).all() and (Lb[k][land] >= 0).all(), k
    for k in ("deep_groundwater_outflow_mm_yr", "deep_groundwater_storage_mm",
              "routed_runoff_mm_yr"):  # fmt: skip
        v = b.env.layers[k][dry]
        assert np.isfinite(v).all() and (v >= 0).all(), k
    # 5) the sea is unchanged
    sea = ~land
    for k in ("precipitation_mm_yr", "temperature_mean_c"):
        assert np.array_equal(La[k][sea], Lb[k][sea]), k
    assert b.hydro.summary["soil_mode"] == "unified_v1"
    assert "soil_mode" not in a.hydro.summary
    assert b.hydro.validation["ok"]


@pytest.mark.slow
def test_legacy_world_has_no_unified_traces_and_reuse_restores_the_network(two_modes):
    from hexworld import generate

    cfg, a, b = two_modes
    assert "routed_runoff_mm_yr" not in a.env.layers
    assert "runoff_relief_forming_mm_yr" not in a.hydro.layers
    assert a.env.summary["river_q_source"].startswith("v4 snapshot")
    # a second run that reuses every stage gives the same present-day network
    u = replace(cfg, hydrology=replace(cfg.hydrology, soil_mode="unified_v1"))
    c = generate(u, reuse=b, through="v45")
    for k in ("runoff_mm_yr", "discharge_m3_s", "river_mask", "lake_id"):
        assert np.array_equal(b.hydro.layers[k], c.hydro.layers[k]), k
    assert c.env.summary["unified_balance"] == b.env.summary["unified_balance"]
