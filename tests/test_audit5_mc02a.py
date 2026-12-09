"""MC-01/MC-02 (audit of five worlds): graphite and evaporite host gates (host model mc02a)."""

from __future__ import annotations

import numpy as np

from hexworld.config import Config
from hexworld.minerals.features import any_of
from hexworld.minerals.gates import RULES, rules_for


def test_any_of_gate_semantics():
    nan = np.nan
    a = np.array([1.0, 0.0, nan, 0.0, nan, 1.0])
    b = np.array([1.0, 1.0, 1.0, 0.0, 0.0, nan])
    c = np.array([0.0, 0.0, 0.0, nan, nan, 0.0])
    out = any_of((a, b), (c,))
    # term1: 1, 0, nan, 0, 0, nan ; term2: 0, 0, 0, nan, nan, 0
    assert np.array_equal(out[:2], [1.0, 0.0])
    assert np.isnan(out[2]) and np.isnan(out[3]) and np.isnan(out[4]) and np.isnan(out[5])


def test_host_models_change_only_graphite_and_evaporite():
    legacy, new = rules_for("legacy"), rules_for("mc02a")
    assert legacy is RULES
    changed = {k for k in RULES if new[k] != RULES[k]}
    assert changed == {"GRAPHITE", "EVAPORITE"}
    for k in changed:  # intensities are not retuned
        assert new[k].lam_ref == RULES[k].lam_ref
    assert new["GRAPHITE"].gates == ("graphite_host",)
    assert new["EVAPORITE"].gates == ("evaporite_basin",)


def test_old_settings_keep_legacy_host_model_and_keys():
    d = Config(seed="x").to_dict()
    assert d["minerals"]["host_model"] == "mc02a"
    d["minerals"].pop("host_model")
    old = Config.from_dict(d)
    assert old.minerals.host_model == "legacy"
