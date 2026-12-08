"""GWC-B: units, geometry basis, transfer ledger, revisions (W01-W12 of GWC 1.1)."""

from __future__ import annotations

import numpy as np
import pytest

from hexworld.geometry import HexLayout
from hexworld.water import (
    RHO_ICE,
    LedgerError,
    ReplayedTransaction,
    Revisions,
    StaleRevision,
    Transfer,
    WaterLedger,
    WaterUnitError,
    WorldWaterState,
    build,
    kg_to_mm_we,
    mass_from_thickness,
    mm_we_to_kg,
    nominal_cell_area_m2,
    split_area,
    thickness_m,
    transaction_id,
)
from hexworld.water.timebase import Interval

SYN_TOL = 1e-10  # §3: synthetic relative residual


# ----------------------------------------------------------------- W01-W05 units, geometry
def test_w01_one_mm_we_is_one_kg_per_m2():
    assert mm_we_to_kg(1.0, 1.0) == 1.0
    a = np.array([2.5e6, 4.0e8])
    assert np.allclose(mm_we_to_kg(1.0, a), a)
    # land / body / cell basis: the same depth on another basis is another mass
    cell = 1.0e9
    land = split_area(cell, land=0.6)["land"]
    assert mm_we_to_kg(10.0, land) == pytest.approx(10.0 * 0.6e9)
    assert kg_to_mm_we(mm_we_to_kg(37.0, land), land) == pytest.approx(37.0)


def test_w02_flat_top_area_uses_centre_distance():
    lay = HexLayout(8, 6, 40.0, 0.0, 0.0)
    a = nominal_cell_area_m2(40.0)
    assert a == pytest.approx(np.sqrt(3) / 2 * 40_000.0**2, rel=1e-14)
    # not the side-length formula with d taken as the side (3 sqrt(3)/2 d^2 is 3x larger)
    assert a != pytest.approx(3 * np.sqrt(3) / 2 * 40_000.0**2)
    assert lay.hex_area_km2 * 1e6 == pytest.approx(a, rel=1e-14)
    g = build(lay)
    assert g.validate() == []
    assert np.all(g.cell_area_m2 == a)
    assert g.total_area_m2 == pytest.approx(48 * a, rel=1e-14)
    # face = side = d / sqrt(3), centre distance = d
    assert np.allclose(g.edge_length_m, 40_000.0)
    assert np.allclose(g.edge_face_m, 40_000.0 / np.sqrt(3))
    # interior cells have no window-edge faces, corner/edge cells do
    assert g.boundary_faces.reshape(6, 8)[2:4, 2:6].max() == 0
    assert g.boundary_faces.sum() > 0


def test_w03_mixed_cell_exclusive_areas():
    a = 1.0e9
    parts = split_area(a, ice=0.10, land=0.60, water=0.30)
    total = sum(parts.values())
    assert total == pytest.approx(a, rel=1e-15)
    assert parts["rest"] == pytest.approx(0.0, abs=1e-6)
    with pytest.raises(WaterUnitError):
        split_area(a, ice=0.5, land=0.6)  # 110 %: an area counted twice


def test_w04_mass_thickness_roundtrip_on_small_patch():
    cell = 1.6e9
    patch = cell * 0.003
    m = 4.2e11
    h = thickness_m(m, RHO_ICE, patch)
    assert mass_from_thickness(h, RHO_ICE, patch) == pytest.approx(m, rel=1e-15)
    with pytest.raises(WaterUnitError):
        thickness_m(1.0, RHO_ICE, 0.0)  # mass on zero area
    assert thickness_m(0.0, RHO_ICE, 0.0) == 0.0


@pytest.mark.parametrize("bad", [np.nan, np.inf])
def test_w05_nan_inputs_are_errors(bad):
    with pytest.raises(WaterUnitError):
        mm_we_to_kg(bad, 1.0)
    with pytest.raises(WaterUnitError):
        mm_we_to_kg(1.0, bad)
    led = WaterLedger("isolated_test")
    led.add_reservoir("a", "test", 1, 10.0)
    led.add_reservoir("b", "test", 1, 0.0)
    with pytest.raises(WaterUnitError):
        led.transfer("t", "a", "b", bad, "i0", "p")
    assert led.total_kg("a") == 10.0 and led.revision == 0


# ----------------------------------------------------------------- W06-W10 ledger
def _bath(mode="isolated_test", overdraw="error"):
    led = WaterLedger(mode, overdraw=overdraw)
    led.add_reservoir("soil", "soil", 4, [10.0, 20.0, 30.0, 40.0])
    led.add_reservoir("river", "hydro", 4, 0.0)
    return led


def test_w06_replayed_transaction_is_not_applied():
    led = _bath()
    tx = transaction_id("runoff", "rev1", "interval0")
    led.transfer(tx, "soil", "river", [1.0, 2.0, 3.0, 4.0], "interval0", "runoff")
    before = {k: v.copy() for k, v in led.stock.items()}
    with pytest.raises(ReplayedTransaction):
        led.transfer(tx, "soil", "river", [1.0, 2.0, 3.0, 4.0], "interval0", "runoff")
    for k in before:
        assert np.array_equal(before[k], led.stock[k])
    assert led.committed == [tx]
    assert led.residuals()["relative_residual"] <= SYN_TOL


def test_w07_overdraw_error_or_limit_never_negative():
    led = _bath()
    with pytest.raises(LedgerError):
        led.transfer("t1", "soil", "river", [11.0, 0, 0, 0], "i", "runoff")
    assert led.total_kg() == 100.0 and led.revision == 0  # nothing applied
    led = _bath(overdraw="limit")
    out = led.transfer("t1", "soil", "river", [11.0, 0, 0, 0], "i", "runoff")
    assert led.stock["soil"][0] == 0.0 and led.stock["river"][0] == 10.0
    assert out["shortfall"][0]["shortfall_kg"] == pytest.approx(1.0)
    assert np.all(led.stock["soil"] >= 0)
    assert led.residuals()["relative_residual"] <= SYN_TOL


def test_w07_atomic_transaction_all_or_nothing():
    led = _bath()
    good = Transfer("soil", "river", [1.0, 1.0, 1.0, 1.0], "i", "runoff")
    bad = Transfer("soil", "river", [0.0, 0.0, 0.0, 100.0], "i", "runoff")
    with pytest.raises(LedgerError):
        led.commit("t", [good, bad])
    assert np.array_equal(led.stock["soil"], [10.0, 20.0, 30.0, 40.0])
    assert led.journal == [] and led.committed == []
    # the same id can be committed once the transaction is valid
    led.commit("t", [good])
    assert led.total_kg("river") == 4.0


def test_w08_closed_world_thousand_internal_transfers():
    rng = np.random.default_rng(7)
    n = 50
    led = WaterLedger("closed_world")
    names = ["ocean", "atm", "soil", "river", "lake", "ice"]
    for k, name in enumerate(names):
        led.add_reservoir(name, name, n, rng.uniform(1e9, 1e12, n) * (10.0 if k == 0 else 1.0))
    total0 = led.total_kg()
    for t in range(1000):
        a, b = rng.choice(len(names), 2, replace=False)
        src, dst = names[a], names[b]
        cells = rng.integers(0, n, 20)
        dcells = rng.integers(0, n, 20)
        kg = rng.uniform(0, 1, 20) * led.stock[src][cells] / 25.0
        led.commit(f"tx{t}", [Transfer(src, dst, kg, f"i{t}", "mix", cells, dcells)])
    r = led.residuals()
    assert r["relative_residual"] <= SYN_TOL
    assert r["max_reservoir_residual_per_turnover"] <= SYN_TOL
    assert r["sum_abs_local_residual_kg"] == 0.0
    assert abs(led.total_kg() - total0) / total0 <= SYN_TOL
    assert all(np.all(v >= 0) for v in led.stock.values())
    # every transfer has a mirrored debit and credit
    deb = sum(e["kg"] for e in led.journal if e["entry"] == "debit")
    cred = sum(e["kg"] for e in led.journal if e["entry"] == "credit")
    assert deb == -cred
    # external reservoirs are refused in a closed world
    led.add_reservoir("edge", "boundary", external="boundary")
    with pytest.raises(LedgerError):
        led.transfer("x", "river", "edge", 1.0, "i", "outflow", src_cells=[0])


def test_w09_open_region_storage_change_equals_boundary_flux():
    led = WaterLedger("open_region")
    led.add_reservoir("river", "hydro", 3, [5.0, 5.0, 5.0])
    led.add_reservoir("vapour", "atmosphere", 1, 100.0)
    led.add_reservoir("edge_in", "boundary", external="boundary")
    led.add_reservoir("edge_out", "boundary", external="boundary")
    m0 = led.total_kg()
    led.transfer("a", "edge_in", "vapour", 40.0, "i", "advection_in")
    led.transfer("b", "vapour", "river", [10.0, 5.0, 2.5], "i", "precip", dst_cells=[0, 1, 2])
    led.transfer("c", "river", "edge_out", 7.0, "i", "outflow", src_cells=[2])
    r = led.residuals()
    assert led.total_kg() - m0 == pytest.approx(40.0 - 7.0, rel=1e-15)
    assert r["external_in_kg"] == 40.0 and r["external_out_kg"] == 7.0
    assert r["relative_residual"] <= SYN_TOL
    # forcing reservoirs belong to prescribed_forcing only
    led.add_reservoir("forcing", "climate", external="forcing")
    with pytest.raises(LedgerError):
        led.transfer("d", "forcing", "vapour", 1.0, "i", "prescribed_p")


def test_w10_giant_ocean_does_not_hide_a_small_river_loss():
    led = WaterLedger("closed_world")
    led.add_reservoir("ocean", "ocean", 1, 1.335e21)
    led.add_reservoir("river", "hydro", 10, 0.0)
    led.transfer("p", "ocean", "river", np.full(10, 1e12), "i", "runoff_in", src_cells=[0] * 10)
    led.transfer("q", "river", "ocean", np.full(10, 0.9e12), "i", "discharge",
                 dst_cells=[0] * 10)  # fmt: skip
    # the owner of the river silently loses 1e10 kg in one cell
    actual = led.stock["river"].copy()
    actual[3] -= 1e10
    r = led.residuals(observed={"river": actual})
    assert r["relative_residual"] < 1e-10  # hidden by the ocean stock ...
    # ... but seen against the turnover (1e10 / 1.9e13), far above the 1e-8 production limit
    # (the global sum also carries the ocean's own round-off: a few ulp of 1.3e21 kg, ~1e6 kg)
    assert r["residual_per_throughput"] == pytest.approx(1e10 / 1.9e13, rel=1e-3)
    assert r["reservoirs"]["river"]["residual_per_turnover"] == pytest.approx(1e10 / 1.9e13)
    assert r["reservoirs"]["river"]["max_abs_local_residual_kg"] == pytest.approx(1e10)


def test_correction_is_booked_not_hidden():
    led = _bath()
    with pytest.raises(LedgerError):
        led.correction("soil", 1.0, "")
    led.correction("soil", -0.5, "numerical dust", cells=[0])
    r = led.residuals()
    assert r["corrections_kg"] == -0.5
    assert r["relative_residual"] <= SYN_TOL
    assert led.corrections[0]["reason"] == "numerical dust"


# ----------------------------------------------------------------- W11-W12 revisions
def test_w11_stale_revision_is_refused():
    led = _bath()
    ws = WorldWaterState(led, Revisions(terrain="t1", cryo="c1", climate="k1"))
    snap = ws.snapshot()
    snap.require(terrain="t1", cryo="c1", water=0)
    with pytest.raises(ValueError):
        snap.stock("soil")[0] = 1.0  # immutable
    led.transfer("t", "soil", "river", [1.0, 0, 0, 0], "i", "runoff")
    with pytest.raises(StaleRevision):
        snap.require(water=led.revision)  # an older water revision
    ws.set_inputs(cryo="c2")
    new = ws.snapshot()
    with pytest.raises(StaleRevision):
        new.require(cryo="c1")
    assert new.snapshot_id != snap.snapshot_id
    new.require(cryo="c2", water=led.revision)


def test_w12_failed_outer_iteration_rolls_back_and_replays_once():
    led = _bath()
    ws = WorldWaterState(led)
    tx = transaction_id("precip", "epoch0", "iter")

    def failing(ledger):
        ledger.transfer(tx, "soil", "river", [1.0, 1.0, 1.0, 1.0], "i", "runoff")
        raise RuntimeError("outer iteration did not converge")

    with pytest.raises(RuntimeError):
        ws.iterate(failing)
    assert np.array_equal(led.stock["soil"], [10.0, 20.0, 30.0, 40.0])
    assert led.total_kg("river") == 0.0 and led.committed == [] and led.journal == []

    def ok(ledger):
        ledger.transfer(tx, "soil", "river", [1.0, 1.0, 1.0, 1.0], "i", "runoff")

    ws.iterate(ok)
    assert led.total_kg("river") == 4.0  # applied once, not twice
    with pytest.raises(ReplayedTransaction):
        ws.iterate(ok)
    assert led.total_kg("river") == 4.0
    snap = ws.publish()
    assert snap.budget["relative_residual"] <= SYN_TOL
    with pytest.raises(LedgerError):
        ws.publish()  # one canonical publication per epoch


def test_prescribed_forcing_quality_and_residual():
    led = WaterLedger("prescribed_forcing")
    led.add_reservoir("soil", "soil", 2, 0.0)
    led.add_reservoir("forcing", "climate", external="forcing")
    led.transfer("p", "forcing", "soil", [3.0, 4.0], "i", "prescribed_precipitation")
    ws = WorldWaterState(led)
    snap = ws.snapshot()
    assert snap.quality == "prescribed"
    assert snap.budget["external_by_reservoir_kg"]["forcing"] == -7.0
    assert WorldWaterState(_bath(), legacy=True).snapshot().quality == "legacy"


def test_interval_basis():
    iv = Interval.years_from("y0", "present", 0.0, 1.0, "annual_total")
    assert iv.years == pytest.approx(1.0)
    assert iv.kg_from_rate(2.0) == pytest.approx(2.0 * 365.25 * 86400)
    assert not Interval.years_from("h", "spinup", 0, 24000, "spinup_cumulative").is_current_flux()
    with pytest.raises(WaterUnitError):
        Interval("bad", "e", 5.0, 5.0)
