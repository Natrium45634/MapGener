"""HY-01 (audit of five worlds): spill levels and budget verdicts of inland water bodies."""

from __future__ import annotations

import importlib.util
from pathlib import Path

import numpy as np

_P = Path(__file__).resolve().parents[1] / "tools" / "audit5" / "inland_water_budget.py"
_spec = importlib.util.spec_from_file_location("inland_water_budget", _P)
hy = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(hy)


def _world(h=30, w=40):
    rows, cols = np.indices((h, w))
    z = 200.0 + 0.0 * rows
    ocean = cols < 3
    z[ocean] = -500.0
    # a bowl in the middle, rim at 200 m, floor at 50 m, a 120 m saddle towards the ocean
    r2 = (rows - 15) ** 2 + (cols - 22) ** 2
    z[r2 < 36] = 50.0 + 4.0 * r2[r2 < 36]
    z[15, 3:23] = np.minimum(z[15, 3:23], 120.0)
    return z, ocean


def _layers(z, ocean, level, p, e, runoff):
    lake = (z < level) & ~ocean
    return {
        "elevation_m": z,
        "ocean_mask": ocean,
        "inland_water_mask": lake,
        "water_depth_m": np.where(lake, level - z, 0.0),
        "basin_id": np.where(ocean, -1, 1),
        "runoff_mm_yr": np.full(z.shape, runoff),
        "precipitation_mm_yr": np.full(z.shape, p),
        "potential_evapotranspiration_mm_yr": np.full(z.shape, e),
    }


def test_spill_level_and_overflowing_lake():
    z, ocean = _world()
    res = hy.analyse(_layers(z, ocean, 120.0, 900.0, 600.0, 300.0), *z.shape, 0.0, 500.0, 3)
    b = res["bodies"][0]
    assert abs(b["spill_level_m"] - 120.0) < 1e-6
    assert b["surface_m"]["range"] == 0.0
    assert b["verdict"] == "open_overflowing"
    assert b["hypsometry"][-1]["area_km2"] >= b["area_km2"]


def test_closed_lake_budget_verdicts():
    z, ocean = _world()
    dry = hy.analyse(_layers(z, ocean, 80.0, 100.0, 2500.0, 0.01), *z.shape, 0.0, 500.0, 3)
    assert dry["bodies"][0]["verdict"] == "closed_overfilled"
    wet = hy.analyse(_layers(z, ocean, 80.0, 100.0, 2500.0, 400.0), *z.shape, 0.0, 500.0, 3)
    assert wet["bodies"][0]["verdict"] == "closed_underfilled"


def test_edge_outlet_is_reported():
    z, ocean = _world()
    z[15, 22:40] = np.minimum(z[15, 22:40], 100.0)  # lower saddle to the east edge
    res = hy.analyse(_layers(z, ocean, 100.0, 900.0, 600.0, 300.0), *z.shape, 0.0, 500.0, 3)
    b = res["bodies"][0]
    assert b["outlet_is_window_edge"] and abs(b["spill_level_m"] - 100.0) < 1e-6
    assert b["spill_level_ocean_only_m"] > b["spill_level_m"]
    assert b["verdict"] == "edge_controlled"
