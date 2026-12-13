"""Fast ice spin-up (``earth.ice_spinup = "fast"``, the default) and its later completion
(``world_tools.complete_ice``): the quick world stops the ice early, the completion reuses
every stage before the ice and gives exactly the world of the full setting."""

from __future__ import annotations

from dataclasses import asdict, replace

import numpy as np
import pytest

import hexworld.cryo.stage as CS
from hexworld import Config, generate
from hexworld.config import (
    FAST_ICE_SPINUP_YEARS,
    ConfigError,
    ContinentParams,
    HistoryParams,
    earth_key_params,
)
from hexworld.io import load_project, save_project
from hexworld.pipeline_v4 import v4_stage_keys
from hexworld.world_tools import (
    complete_ice,
    full_ice_config,
    ice_completion_pending,
    parse_world_code,
    world_code,
)

#: stages a completion must take as they are (everything before the ice)
BEFORE_ICE = ("geo_history", "v3_raster", "v4_climate", "v4_evolution", "v4_network",
              "v45_environment", "v47_topoclimate")  # fmt: skip


def _polar() -> Config:
    c = Config(
        seed="Pol3",
        width=60,
        height=48,
        hex_spacing_km=80.0,
        continents=ContinentParams(skeleton_cells=224),
        history=HistoryParams(duration_ma=16.0, time_step_ma=2.0, checkpoint_stride=2),
    )
    return replace(c, climate=replace(c.climate, latitude_layout="custom",
                                      latitude_center_deg=80.0))  # fmt: skip


def _arrays(obj, path="p", out=None, seen=None, depth=0):
    """Every numpy array reachable from a project (path -> bytes digest)."""
    import hashlib

    out = {} if out is None else out
    seen = set() if seen is None else seen
    if id(obj) in seen or depth > 8:
        return out
    seen.add(id(obj))
    if isinstance(obj, np.ndarray):
        if obj.dtype != object:
            out[path] = hashlib.sha1(np.ascontiguousarray(obj).tobytes()).hexdigest() + str(
                obj.shape
            )
        return out
    if isinstance(obj, dict):
        for k, v in obj.items():
            _arrays(v, f"{path}[{k!r}]", out, seen, depth + 1)
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj[:5000]):
            _arrays(v, f"{path}[{i}]", out, seen, depth + 1)
    elif hasattr(obj, "__dict__") and not isinstance(obj, type):
        for k, v in vars(obj).items():
            if k not in ("stats", "timings", "cache"):
                _arrays(v, f"{path}.{k}", out, seen, depth + 1)
    return out


@pytest.fixture(scope="module")
def short_cap():
    """A 1000-year fast cap so that a small polar world stops before its equilibrium."""
    old = CS.FAST_ICE_SPINUP_YEARS
    CS.FAST_ICE_SPINUP_YEARS = 1000.0
    yield
    CS.FAST_ICE_SPINUP_YEARS = old


@pytest.fixture(scope="module")
def fast_world(short_cap):
    return generate(_polar())


@pytest.fixture(scope="module")
def full_world(short_cap):
    return generate(full_ice_config(_polar()))


def test_default_is_fast_and_validated():
    assert Config().earth.ice_spinup == "fast"
    assert FAST_ICE_SPINUP_YEARS == 5000.0
    c = Config()
    with pytest.raises(ConfigError):
        replace(c, earth=replace(c.earth, ice_spinup="slow"))


def test_fast_caps_the_spinup_full_keeps_it():
    c = Config()
    p_fast = CS.params(c, "earth_v53")
    p_full = CS.params(full_ice_config(c), "earth_v53")
    assert p_fast.max_years == min(c.earth.ice_max_spinup_years, FAST_ICE_SPINUP_YEARS)
    assert p_full.max_years == c.earth.ice_max_spinup_years
    assert p_full.min_years == c.earth.ice_min_spinup_years
    # the biome-owned cryosphere (Earth ice off) obeys the same setting
    assert CS.params(c, "biomes_v50").max_years == p_fast.max_years


def test_old_settings_and_codes_keep_the_full_spinup():
    d = Config().to_dict()
    del d["earth"]["ice_spinup"]
    assert Config.from_dict(d).earth.ice_spinup == "full"
    c = Config()
    assert parse_world_code(world_code(c))[0].earth.ice_spinup == "fast"
    full = full_ice_config(c)
    assert parse_world_code(world_code(full))[0].earth.ice_spinup == "full"


def test_stage_keys_of_old_projects_do_not_change():
    c = full_ice_config(Config())
    legacy = asdict(c.earth)
    # settings added after the old projects were saved: their default values stay out of
    # the keys (the Cryo 2.0 step controller and the Cryo 4.0 seed selector)
    for k in ("ice_spinup", "ice_dt_controller", "ice_init_selector"):
        legacy.pop(k)
    assert earth_key_params(c.earth) == legacy
    assert earth_key_params(c.earth, keep_spinup=True) == legacy
    fast = Config()
    assert earth_key_params(fast.earth, keep_spinup=True)["ice_spinup"] == "fast"
    # the climate does not read the ice mode: a completion reuses it
    hist = {"v3_raster": "x"}
    assert v4_stage_keys(fast, hist, 0.0) == v4_stage_keys(full_ice_config(fast), hist, 0.0)


def test_fast_world_stops_early_and_says_so(fast_world):
    s = fast_world.earth.summary["ice"]
    assert s["spinup_mode"] == "fast"
    assert s["status"] == "MAX_YEARS_NOT_CONVERGED"
    assert s["years"] <= 1000.0 + 1e-6
    assert s["ice_mass_kg"] > 0
    assert ice_completion_pending(fast_world)
    assert not s["flux_handoff"]["ready_for_water_coupling"]


def test_completion_reuses_the_stages_before_the_ice_and_equals_the_full_world(
    fast_world, full_world
):
    before = _arrays(fast_world)
    done = complete_ice(fast_world)
    reused = set(done.stats.get("reused_stages", []))
    assert set(BEFORE_ICE) <= reused
    assert "v53_earth" not in reused
    assert not ice_completion_pending(done)
    assert done.config == full_world.config
    assert done.earth.summary["ice"]["status"] == full_world.earth.summary["ice"]["status"]
    a, b = _arrays(done), _arrays(full_world)
    assert set(a) == set(b)
    assert [k for k in a if a[k] != b[k]] == []
    # the quick world is left as it was
    assert _arrays(fast_world) == before


def test_completion_after_save_and_load(fast_world, full_world, tmp_path):
    save_project(fast_world, tmp_path / "w")
    loaded = load_project(tmp_path / "w")
    assert loaded.config.earth.ice_spinup == "fast"
    assert ice_completion_pending(loaded)
    done = complete_ice(loaded)
    assert set(BEFORE_ICE) & set(done.stats.get("reused_stages", []))
    for name in ("dominant_biome",):
        assert np.array_equal(done.biomes.layers[name], full_world.biomes.layers[name])
    np.testing.assert_array_equal(
        done.earth.layers["cryo_ice_mass_kg"], full_world.earth.layers["cryo_ice_mass_kg"]
    )
    np.testing.assert_array_equal(
        done.resources.layers["soil_fertility_potential"],
        full_world.resources.layers["soil_fertility_potential"],
    )


def test_heights_do_not_depend_on_the_ice_mode(fast_world, full_world):
    np.testing.assert_array_equal(
        fast_world.hydro.layers["elevation_m"], full_world.hydro.layers["elevation_m"]
    )


def test_cancelled_completion_leaves_the_quick_world(fast_world):
    from hexworld.pipeline import GenerationCancelled

    lakes = {k: v.copy() for k, v in fast_world.hydro.layers.items() if k.startswith("lake_")}

    def cancel(stage, _fraction):
        if str(stage).startswith("v50"):
            raise GenerationCancelled()

    with pytest.raises(GenerationCancelled):
        complete_ice(fast_world, progress=cancel)
    for k, v in lakes.items():
        np.testing.assert_array_equal(fast_world.hydro.layers[k], v)
    assert ice_completion_pending(fast_world)
