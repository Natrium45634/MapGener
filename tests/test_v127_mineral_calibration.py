"""1.27 minerals: CAL-02 calibration tables, VMS host gate, paleo-arc tract rules."""

from __future__ import annotations

import pytest

from hexworld.minerals.calibration import (
    EARTH_CAL02,
    EARTH_DEPOSITS,
    EARTH_LAND_KM2,
    calibration_table,
    deposit_count_table,
)
from hexworld.minerals.catalog import load
from hexworld.minerals.gates import PALEO_TRACT_RULES, RULES, check_rules


def test_cal02_covers_the_tz_table():
    for key in ("Fe", "Cu", "Mn", "Mo", "Pb", "Zn", "Ni", "Co", "Li", "Ti", "W", "Sn", "Nb",
                "Au", "Ag", "PGE", "Re", "U", "hard_coal", "lignite", "bauxite", "chromite",
                "REO", "phosphate_rock", "K2O", "oil", "gas"):  # fmt: skip
        assert key in EARTH_CAL02


def test_calibration_table_scales_by_land_area():
    # a world with twice the Earth land and exactly twice the Earth copper: ratio 1
    rows = calibration_table({"Cu": 2 * 988e6}, 2 * EARTH_LAND_KM2)
    cu = next(r for r in rows if r["commodity"] == "Cu")
    assert cu["ratio"] == pytest.approx(1.0)
    assert cu["verdict"] == "in range"
    sn = next(r for r in rows if r["commodity"] == "Sn")
    assert sn["ratio"] == 0.0 and sn["verdict"] == "below"


def test_ore_and_gas_conversions():
    rows = {r["commodity"]: r for r in calibration_table(
        {"Al": 0.24 * 29e9, "natural_gas": 209e12 * 0.75 / 1000.0}, EARTH_LAND_KM2)}  # fmt: skip
    assert rows["bauxite"]["ratio"] == pytest.approx(1.0)
    assert rows["gas"]["ratio"] == pytest.approx(1.0)


def test_deposit_counts_known_models():
    models = load().models
    for mid in EARTH_DEPOSITS:
        assert mid in models
    rows = deposit_count_table({"PORPHYRY": 422}, EARTH_LAND_KM2)
    assert next(r for r in rows if r["model"] == "PORPHYRY")["ratio"] == pytest.approx(1.0)


def test_rules_valid_and_vms_gate_is_a_single_host():
    assert check_rules() == []
    assert RULES["VMS"].gates == ("submarine_volcanic_seq",)
    assert set(PALEO_TRACT_RULES) == {"PORPHYRY", "EPITHERMAL"}
    for r in PALEO_TRACT_RULES.values():
        assert r.anchor == "tract"
