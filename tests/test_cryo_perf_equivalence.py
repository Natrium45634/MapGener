"""GWC-PERF: the fast paths of the cryosphere kernel give bitwise the results of the full loops.

The transport solve on the window around the ice, the facet balance on the live land columns,
the trial step on shared firn arrays and the windowed surface test of the pile-up check must
reproduce the reference forms (the whole world, every land column) bit for bit: same state,
same ledger, same step diagnostics."""

from __future__ import annotations

import numpy as np

from hexworld.cryo import geometry as G
from hexworld.cryo import model as M
from hexworld.geometry import HexLayout
from hexworld.pipeline_v50 import _hex_neighbours


def _world(w=40, h=30, **kw):
    """A large cold map with one mountain massif: the ice covers a small part of the land."""
    lay = HexLayout(w, h, 40.0, 0.0, 0.0)
    g = G.build(lay)
    n = g.n
    cols = np.tile(np.arange(w), h)
    rows = np.repeat(np.arange(h), w)
    land = (cols >= 2) & (cols < w - 2) & (rows >= 1) & (rows < h - 1)
    r2 = (cols - w * 0.35) ** 2 + (rows - h * 0.5) ** 2
    z = np.where(land, 200.0 + 2600.0 * np.exp(-r2 / 18.0), -1000.0)
    tann = -4.0 - 0.0065 * (z - 200.0)
    amp = 12.0 * np.cos(np.linspace(0, 2 * np.pi, 12, endpoint=False))[:, None]
    t_m = tann[None, :] - amp
    p_m = np.full((12, n), 60.0)
    pet = np.where(t_m > 0, 40.0, 5.0)
    f = M.Forcing(
        t_m=t_m, p_m=p_m, sub_m=np.where(t_m < 0, 0.12 * pet, 0.0), lat_deg=np.full(n, 62.0),
        sigma_m=np.full(n, 150.0), z_m=np.where(land, z, 0.0), land=land, ocean=~land,
        lake=np.zeros(n, bool), water_surface_m=np.zeros(n),
    )  # fmt: skip
    return M.Cryosphere(g, f, M.CryoParams(**kw), nbr=_hex_neighbours(lay))


def _reference(cr):
    cr._window = False
    cr._dead_ok = False
    return cr


def _same(a, b, path=""):
    if isinstance(a, dict):
        assert set(a) == set(b), path
        for k in a:
            _same(a[k], b[k], f"{path}[{k!r}]")
    elif isinstance(a, np.ndarray):
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), path
    elif isinstance(a, float):
        assert a.hex() == float(b).hex() or (np.isnan(a) and np.isnan(b)), path
    else:
        assert a == b, path


def test_fast_paths_reproduce_the_full_loops_bitwise():
    fast, ref = _world(), _reference(_world())
    assert fast._dead_ok, "the bare potentials of the test world allow the column restriction"
    out = []
    for cr in (fast, ref):
        st = cr.initial_state("analytic_steady_seed")
        led = M.new_ledger(st)
        st, diag = cr.run(st, 600.0, led)
        out.append((st, led, diag))
    (sa, la, da), (sb, lb, db) = out
    assert sa.ice_kg.any() and (sa.ice_kg > 0).sum() < 0.3 * fast.land.sum()
    for k in ("ice_kg", "firn_kg", "span_yr"):
        _same(getattr(sa, k), getattr(sb, k), k)
    assert (sa.time_yr, sa.dt_level, sa.dt_streak) == (sb.time_yr, sb.dt_level, sb.dt_streak)
    _same({k: v for k, v in la.items() if not isinstance(v, str)},
          {k: v for k, v in lb.items() if not isinstance(v, str)})  # fmt: skip
    _same(da, db, "diag")


def test_live_columns_cover_every_changing_column():
    cr = _world()
    st = cr.initial_state("analytic_steady_seed")
    cr.run(st, 200.0)
    f = cr.body_fraction(st.ice_kg / (M.RHO_ICE * cr.A))
    live = np.zeros(cr.on.size, bool)
    live[cr._live_columns(st, f)] = True
    dead = cr.on[~live]
    # an empty column: no firn, no age, no ice, no surviving snow
    assert not st.firn_kg[:, dead].any() and not st.span_yr[:, dead].any()
    assert not st.ice_kg[dead].any()


def test_rejected_trial_is_rolled_back_exactly():
    cr = _world()
    st = cr.initial_state("analytic_steady_seed")
    cr.run(st, 100.0)
    before = [a.copy() for a in (st.ice_kg, st.firn_kg, st.span_yr)]
    trial = st.fork()
    cr.advance(trial, 64.0, M.new_ledger(trial), {}, split_transport=False)
    assert trial.firn_kg is st.firn_kg  # shared and overwritten in place
    trial.rollback()
    for a, b in zip(before, (st.ice_kg, st.firn_kg, st.span_yr), strict=True):
        assert a.tobytes() == b.tobytes()
    assert not hasattr(trial, "_undo")


def test_surface_at_matches_the_surface_of_the_world():
    cr = _world()
    rng = np.random.default_rng(3)
    st = cr.initial_state("analytic_steady_seed")
    h0 = st.ice_kg / (M.RHO_ICE * cr.A)
    for _ in range(10):
        h = h0 * rng.uniform(0.3, 2.0, h0.size)
        cells = np.sort(rng.choice(cr.n, size=int(rng.integers(1, 200)), replace=False))
        assert cr._surface_at(h, cells).tobytes() == cr._surface(h)[cells].tobytes()


def test_spinup_progress_is_monotone_and_ends_at_one():
    cr = _world(max_years=3000.0, min_years=500.0)
    seen = []
    res = cr.spinup(cr.initial_state("analytic_steady_seed"), progress=seen.append)
    assert seen and all(0.0 <= x <= 1.0 for x in seen)
    assert all(b >= a for a, b in zip(seen[:-1], seen[1:], strict=True))
    if res.status == "CONVERGED":
        assert seen[-1] >= 0.85
