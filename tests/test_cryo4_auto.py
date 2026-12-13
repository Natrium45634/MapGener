"""Cryosphere 4.0 A3: experimental AUTO initialisation (``earth.ice_init_selector``).

Gates of BENCHMARK_PLAN section 15.2 that a unit test can check: H1 (seed), H2 (ledger),
F1 (legacy keys and results untouched), F3 (UNKNOWN seed fields), statuses never CONVERGED.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from hexworld.config import Config, earth_key_params
from hexworld.cryo import auto_init as AI
from hexworld.cryo import geometry as G
from hexworld.cryo import model as M
from hexworld.cryo import seed_plus as SP
from hexworld.cryo.smb import RHO_ICE
from hexworld.geometry import HexLayout
from hexworld.pipeline_v50 import _hex_neighbours


def _world(w=16, h=12, t_ann=-14.0, p_mm=60.0, peak=2200.0, **kw):
    """A mountain island: accumulation at the top, ablation on the lower slopes."""
    lay = HexLayout(w, h, 40.0, 0.0, 0.0)
    g = G.build(lay)
    n = g.n
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    land = (cols >= 2) & (cols < w - 2) & (rows >= 1) & (rows < h - 1)
    r2 = (cols - w / 2) ** 2 + (rows - h / 2) ** 2
    z = np.where(land, 200.0 + peak * np.exp(-r2 / (0.06 * w * w)), -1000.0)
    tann = t_ann + 12.0 - 0.0065 * z
    amp = 12.0 * np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False))[:, None]
    t_m = tann[None, :] - amp
    pet = np.where(t_m > 0, 40.0, 5.0)
    f = M.Forcing(
        t_m=t_m, p_m=np.full((12, n), p_mm), sub_m=np.where(t_m < 0, 0.12 * pet, 0.0),
        lat_deg=np.full(n, 65.0), sigma_m=np.full(n, 150.0), z_m=np.where(land, z, 0.0),
        land=land, ocean=~land, lake=np.zeros(n, bool), water_surface_m=np.zeros(n),
    )  # fmt: skip
    p = dict(max_years=3000.0, min_years=1000.0, window_years=500.0)
    p.update(kw)
    return M.Cryosphere(g, f, M.CryoParams(**p), nbr=_hex_neighbours(lay))


@pytest.fixture(scope="module")
def seeded():
    cr = _world()
    st, meta = AI.seed(cr)
    return cr, st, meta


def test_h1_seed_is_finite_nonnegative_on_land_and_mass_closes(seeded):
    cr, st, meta = seeded
    h = AI.thickness(cr, st)
    assert np.all(np.isfinite(h)) and np.all(h >= 0.0)
    assert np.all(h[~cr.land] == 0.0)
    total = float(st.ice_kg.sum())
    assert abs(total - meta["seed_kg"]) <= 1e-12 * max(total, 1.0)
    assert abs(total - float((RHO_ICE * cr.A * h).sum())) <= 1e-12 * max(total, 1.0)


def test_f3_seed_marks_history_fields_unknown(seeded):
    _cr, st, meta = seeded
    assert st.init_mode == "auto_experimental"
    assert set(meta["unknown_at_seed"]) == set(SP.UNKNOWN_FIELDS)
    assert meta["selector"] == "auto_experimental"
    counted = sum(meta["seeds"].values())
    assert counted == len(meta["systems"])
    for s in meta["systems"]:
        if s.get("seed") == "A2":
            assert s.get("class") in ("BED_DOMINATED", "MIXED")


def test_h2_refinement_closes_the_ledger_and_is_never_converged(seeded):
    cr, st, _meta = seeded
    st = st.copy()
    res = AI.refine(cr, st)
    assert res.status in (AI.STATUS_QUASI, AI.STATUS_BUDGET, AI.STATUS_FAIL)
    assert res.status != "CONVERGED"
    assert res.ledger["relative_residual"] < 1e-9
    assert cr.p.step_years == _world().p.step_years  # polish phase restores the params
    assert all(np.isfinite(r["mass_rel"]) for r in res.history)


def test_is_window_flags_a_changing_state():
    cr = _world()
    op = AI.KernelOperator(cr)
    adj = SP.adjacency(cr.g)[:2]
    h = np.where(cr.land, 100.0, 0.0)
    ok_same, m_same = AI.is_window(cr, op, h, h, 500.0, adj)
    assert ok_same and m_same["mass_rel"] == 0.0
    ok_grow, m_grow = AI.is_window(cr, op, h, 1.2 * h, 500.0, adj)
    assert not ok_grow and m_grow["mass_rel"] > AI.IS["mass"]
    ok_empty, _ = AI.is_window(cr, op, 0 * h, 0 * h, 500.0, adj)
    assert ok_empty


def test_f1_legacy_keys_unchanged_and_selector_validated():
    e = Config().earth
    assert e.ice_init_selector == "legacy"
    assert "ice_init_selector" not in earth_key_params(e, True)
    assert "ice_init_selector" not in earth_key_params(e)
    e2 = replace(e, ice_init_selector="auto_experimental")
    assert earth_key_params(e2, True)["ice_init_selector"] == "auto_experimental"
    assert "ice_init_selector" not in earth_key_params(e2)
    with pytest.raises(ValueError):
        Config(earth=replace(e, ice_init_selector="nope"))


def test_f1_legacy_spinup_does_not_touch_the_auto_path(monkeypatch):
    """The default spin-up never calls the AUTO module."""
    from hexworld.cryo import stage as CS

    def boom(*a, **k):
        raise AssertionError("AUTO path used by legacy")

    monkeypatch.setattr(AI, "run", boom)
    assert CS.params(Config(), "earth_v53").max_years > 0


@pytest.mark.slow
def test_f2_auto_stage_has_the_legacy_layers_and_biomes_build(hist_config):
    """F2: the AUTO stage hands the same layers (names, shapes, dtypes) to its consumers, and
    a world generated with it builds its biomes from the one cryosphere revision."""
    from hexworld.cryo import stage as CS
    from hexworld.pipeline import generate

    earth = replace(hist_config.earth, ice_init_selector="auto_experimental")
    auto_cfg = replace(hist_config, earth=earth)
    proj = generate(auto_cfg)
    L_leg, s_leg, _cr, _res = CS.run(hist_config, proj, "earth_v53")
    L_auto = proj.earth.layers
    assert set(L_leg) <= set(L_auto)
    for k, ref in L_leg.items():
        v = np.asarray(L_auto[k])
        assert v.shape == np.shape(ref) and v.dtype == np.asarray(ref).dtype, k
        if np.issubdtype(v.dtype, np.floating):
            assert np.all(np.isfinite(v[np.isfinite(ref)])), k
    ice = proj.earth.summary["ice"]
    assert ice["init_selector"] == "auto_experimental"
    assert ice["status"] != "CONVERGED"
    assert ice["auto_init"]["unknown_at_seed"]
    assert proj.biomes.summary["cryo_revision_used"] == ice["revision"]
    assert (proj.biomes.layers["ice_form"] == proj.earth.layers["cryo_ice_form"]).all()
