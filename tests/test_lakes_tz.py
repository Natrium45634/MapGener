"""TZ "Mountain lakes" (HexWorld 1.28), section 11: synthetic scenarios L01-L15 for the
valley-floor lakes of the hydrology, the glacial basins and the per-hex inventory."""

import numpy as np
import pytest

from hexworld.lakes import inventory as LI
from hexworld.lakes.glacial import glacial_scour_m
from hexworld.stages.hydrology import grid_graph, hydrology, lake_fraction, lake_volume_m3
from hexworld.tg2.adapter import sediment_filled_depressions

NY, NX, CELL = 15, 15, 25_000.0
AREA = CELL * CELL


def _ramp():
    """A slope falling to the sea in the first column (100 m per cell)."""
    c = np.tile(np.arange(NX, dtype=float), (NY, 1))
    z = 50.0 + 100.0 * c
    sea = np.zeros((NY, NX), bool)
    sea[:, 0] = True
    z[sea] = -100.0
    return z, sea


def _run(z, sea, zv=None, zr=None, f=0.2, p=800.0, e=600.0, runoff=300.0, edge=None):
    n = z.size
    z = np.where(sea, -100.0, z)  # the sea floor
    g = grid_graph(NY, NX, CELL)
    kw = {}
    if zv is not None:
        kw = {"valley_floor": zv.ravel(), "ridge": zr.ravel(), "valley_fraction": np.full(n, f)}
    # the map edge drains only where asked (the sea column is the outlet)
    edge_outlet = np.zeros(n, bool) if edge is None else edge.ravel()
    return hydrology(z.ravel(), sea.ravel(), g, AREA, np.full(n, runoff), np.full(n, p),
                     np.full(n, e), None, 2.0, 0.0, None, edge_outlet, **kw)  # fmt: skip


def _bowl(depth=60.0, radius=3, centre=(7, 9)):
    """The ramp with a closed basin on the valley floors (relief 200 m inside the hexes)."""
    z, sea = _ramp()
    zv = z - 100.0
    zv[sea] = z[sea]
    r, c = np.mgrid[0:NY, 0:NX]
    d = np.hypot(r - centre[0], c - centre[1])
    rim = zv[centre] + depth
    inside = d <= radius
    zv = np.where(inside, np.minimum(zv, rim) - depth * (1.0 - d / (radius + 1.0)), zv)
    # the rim: every inner cell is below the lowest outer neighbour by construction
    zv = np.where((d > radius) & (d <= radius + 1.5), np.maximum(zv, rim), zv)
    zr = zv + 200.0
    zm = 0.2 * zv + 0.8 * zr
    return zm, sea, zv, zr


def test_l01_ridge_without_basins_has_no_lakes():
    z, sea = _ramp()
    h = _run(z, sea, z - 50.0, z + 50.0)
    assert not h["lake_bodies"] and (h["lake_id"] < 0).all()


def test_l02_pit_of_the_mean_over_a_drained_valley_is_no_lake():
    z, sea = _ramp()
    zv = z - 100.0
    zv[sea] = z[sea]
    zr = zv + 200.0
    zm = 0.2 * zv + 0.8 * zr
    zm[7, 7] -= 300.0  # a deep pit of the hex mean: wide valleys, low interfluves
    zr[7, 7] = zm[7, 7] + 10.0  # the valley floor itself still drains
    legacy = _run(zm, sea)
    assert legacy["lake_id"][7 * NX + 7] >= 0  # the old surface made a lake here
    h = _run(zm, sea, zv, zr)
    assert not h["lake_bodies"]
    assert (h["lake_fraction"] == 0).all()


def test_l03_glacial_basin_with_supply_holds_a_lake():
    zm, sea, zv, zr = _bowl()
    h = _run(zm, sea, zv, zr, p=900.0, e=500.0)
    assert len(h["lake_bodies"]) == 1
    b = h["lake_bodies"][0]
    assert not b["closed"] and b["balance"] == "open"
    assert b["level_m"] == pytest.approx(b["spill_level_m"], abs=0.01)
    assert b["area_km2"] > 0 and b["catchment_area_km2"] >= b["area_km2"] * 0.9


def test_l04_dry_basin_is_dry_or_seasonal():
    zm, sea, zv, zr = _bowl()
    h = _run(zm, sea, zv, zr, p=100.0, e=2500.0, runoff=1.0)
    lakes = h["lake_bodies"]
    assert all(b["closed"] for b in lakes)
    assert all(b["seasonal"] or b["lake_hexes"] == 0 for b in lakes)
    assert (h["lake_id"] < 0).all()
    assert h["playa_mask"].any() or h["dry_basins"]


def test_polar_desert_basin_without_water_stays_dry():
    """P = E = 0 (the temperature PET of a polar desert) and no inflow: no water, no lake.
    The lake surface still loses water (sublimation of the lake ice), so the basin is a
    dry pan, not a lake filled to its spill level."""
    zm, sea, zv, zr = _bowl(depth=400.0, radius=4)
    h = _run(zm, sea, zv, zr, p=0.0, e=0.0, runoff=0.0)
    assert (h["lake_id"] < 0).all()
    assert all(b["closed"] and b["lake_hexes"] == 0 for b in h["lake_bodies"])
    # a small inflow keeps a lake whose evaporating area matches it, far below the spill
    h = _run(zm, sea, zv, zr, p=0.0, e=0.0, runoff=5.0)
    big = _run(zm, sea, zv, zr, p=1200.0, e=500.0)
    if h["lake_bodies"]:
        b = h["lake_bodies"][0]
        assert b["closed"] and b["area_km2"] < big["lake_bodies"][0]["area_km2"]


def test_l05_tectonic_basin_can_hold_a_large_lake():
    zm, sea, zv, zr = _bowl(depth=400.0, radius=4)
    h = _run(zm, sea, zv, zr, p=1200.0, e=500.0)
    b = h["lake_bodies"][0]
    assert b["lake_hexes"] >= 9 and b["area_km2"] > 5000.0


def test_l06_moraine_dam_ponds_a_lake_with_supply():
    z, sea = _ramp()
    zv = z - 100.0
    zv[sea] = z[sea]
    zv[:, 5] += 260.0  # a dam across the valley floors (moraine)
    zr = np.maximum(zv + 50.0, z + 100.0)
    zm = 0.2 * zv + 0.8 * zr
    wet = _run(zm, sea, zv, zr, p=900.0, e=500.0)
    dry = _run(zm, sea, zv, zr, p=50.0, e=2500.0, runoff=0.5)
    assert wet["lake_bodies"] and max(b["area_km2"] for b in wet["lake_bodies"]) > 0
    a_wet = sum(b["area_km2"] for b in wet["lake_bodies"])
    a_dry = sum(b["area_km2"] for b in dry["lake_bodies"] if not b["seasonal"])
    assert a_dry < a_wet


def test_l07_spill_incision_lowers_the_lake():
    zm, sea, zv, zr = _bowl(depth=80.0)
    before = _run(zm, sea, zv, zr, p=900.0, e=500.0)["lake_bodies"][0]
    # cut the outlet: the lowest rim cell towards the sea drops by 60 m
    rim = (7, 5)
    zv2 = zv.copy()
    zv2[rim] -= 60.0
    zv2[7, 4] = min(zv2[7, 4], zv2[rim] - 1.0)
    after = _run(zm, sea, zv2, zr, p=900.0, e=500.0)["lake_bodies"]
    level_after = after[0]["level_m"] if after else -np.inf
    assert level_after < before["level_m"]


def test_l08_sedimentation_fills_a_pond_with_supply():
    zm, sea, zv, zr = _bowl(depth=20.0, radius=2)
    g = grid_graph(NY, NX, CELL)
    flux_small = np.full(zv.size, 1.0)
    flux_big = np.full(zv.size, 5.0e5)
    f = np.full(zv.size, 0.2)
    kept, _ = sediment_filled_depressions(zv.ravel(), sea.ravel(), g, flux_small, 1e5, AREA,
                                          1e-4, ridge=zr.ravel(), valley_fraction=f)  # fmt: skip
    filled, fill = sediment_filled_depressions(
        zv.ravel(), sea.ravel(), g, flux_big, 1e5, AREA, 1e-4, ridge=zr.ravel(), valley_fraction=f
    )
    v_kept = sum(b["volume_km3"] for b in _run(zm, sea, kept.reshape(zv.shape), zr)["lake_bodies"])
    v_fill = sum(
        b["volume_km3"] for b in _run(zm, sea, filled.reshape(zv.shape), zr)["lake_bodies"]
    )
    assert fill.max() > 0 and v_fill < v_kept


def test_l09_multi_hex_lake_has_one_id():
    zm, sea, zv, zr = _bowl(depth=400.0, radius=4)
    h = _run(zm, sea, zv, zr, p=1200.0, e=500.0)
    ids = np.unique(h["lake_id"][h["lake_id"] >= 0])
    bodies = np.unique(h["lake_body_id"][h["lake_body_id"] >= 0])
    assert ids.size == 1 and bodies.size == 1
    assert len({lk["id"] for lk in h["lakes"]}) == len(h["lakes"])


def test_l10_several_lakes_in_a_hex_add_up():
    n = 4
    layers = {
        "lake_fraction": np.array([0.0, 0.3, 0.0, 0.0]),
        "lake_body_id": np.array([-1, 0, -1, -1]),
    }
    bodies = [{"area_km2": 162.0, "origin": "glacial_scour", "seasonal": False}]
    drivers = {
        "land": np.ones(n, bool),
        "aridity": np.full(n, 1.2),
        "glacial": np.array([1.0, 1.0, 0.0, 0.0]),
        "permafrost": np.zeros(n),
        "relief_m": np.zeros(n),
        "endorheic": np.zeros(n, bool),
    }
    inv, summary = LI.build_inventory(layers, bodies, 541.27, drivers, "Ab12")
    assert inv["lake_count"][0] > 1  # a scoured hex holds many small lakes
    assert inv["lake_count"][1] >= 1
    total = inv["lake_fraction_total"]
    assert np.all(total >= layers["lake_fraction"] - 1e-6) and np.all(total <= 1.0)
    assert inv["lake_area_total_km2"] == pytest.approx(total * 541.27, rel=1e-5)
    assert inv["lake_fraction_total"][0] > inv["lake_fraction_total"][2]
    assert inv["has_permanent_lake"][0] and inv["dominant_lake_type"][1] == LI.CODE["glacial_scour"]


def test_l11_resolution_keeps_the_physical_lake_area():
    areas = []
    for k in (2, 4):
        ny = nx = 12 * k
        cell = 50_000.0 / k
        r, c = np.mgrid[0:ny, 0:nx]
        x, y = (c + 0.5) * cell, (r + 0.5) * cell
        d = np.hypot(x - 300_000.0, y - 300_000.0) / 1000.0  # km from the centre
        zv = 500.0 + 0.5 * d - 300.0 * np.exp(-((d / 120.0) ** 2))
        sea = np.zeros((ny, nx), bool)
        sea[:, 0] = True
        zv[sea] = -10.0
        zr = zv + 1.0
        g = grid_graph(ny, nx, cell)
        n = zv.size
        h = hydrology(zv.ravel(), sea.ravel(), g, cell * cell, np.full(n, 300.0), np.full(n, 900.0),
                      np.full(n, 500.0), None, 2.0, 0.0, None, None, valley_floor=zv.ravel(),
                      ridge=zr.ravel(), valley_fraction=np.full(n, 0.5))  # fmt: skip
        areas.append(sum(b["area_km2"] for b in h["lake_bodies"]))
    assert areas[0] > 0 and areas[1] == pytest.approx(areas[0], rel=0.3)


def test_l12_same_seed_same_lakes():
    zm, sea, zv, zr = _bowl()
    a, b = _run(zm, sea, zv, zr), _run(zm, sea, zv, zr)
    assert np.array_equal(a["lake_fraction"], b["lake_fraction"])
    assert a["lake_bodies"] == b["lake_bodies"]


def test_l13_region_edge_drains_outside():
    z, sea = _ramp()
    sea[:] = False
    zv = 500.0 - 0.0 * z
    zv[7, 7:] = 400.0  # a valley running out through the east edge
    zv[7, NX - 1] = 300.0
    zr = zv + 200.0
    zm = 0.2 * zv + 0.8 * zr
    edge = np.zeros((NY, NX), bool)
    edge[7, NX - 1] = True
    open_ = _run(zm, sea, zv, zr, edge=edge)
    assert not open_["lake_bodies"] or all(b["area_km2"] < 50.0 for b in open_["lake_bodies"])
    outlet = open_["basin_id"]
    assert (outlet >= 0).all()


def test_l14_high_desert_has_no_mass_of_lakes():
    rng = np.random.default_rng(1)
    z, sea = _ramp()
    zv = 3500.0 + rng.uniform(0.0, 40.0, z.shape)  # a plateau full of noise pits
    zv[sea] = z[sea]
    zr = zv + 150.0
    zm = 0.2 * zv + 0.8 * zr
    h = _run(zm, sea, zv, zr, p=120.0, e=1800.0, runoff=2.0)
    permanent = [b for b in h["lake_bodies"] if not b["seasonal"] and b["lake_hexes"] > 0]
    assert len(permanent) == 0
    land = ~sea.ravel()
    assert h["lake_fraction"][land].mean() < 0.02


def test_l15_ancient_glaciation_leaves_relict_basins():
    from hexworld.geometry import HexLayout

    lay = HexLayout(width=40, height=30, spacing_km=25.0, x0=0.0, y0=0.0)
    n = lay.width * lay.height
    zv = np.full(n, 200.0)
    zr = zv + 50.0
    sea = np.zeros(n, bool)
    lgm = np.zeros((lay.height, lay.width), bool)
    lgm[:, 15:] = True
    scour, duration, info = glacial_scour_m(lay, lgm.ravel(), zv, zr, sea, "Ab12")
    s = scour.reshape(lgm.shape)
    assert (s[~lgm] == 0).all() and s[lgm].max() > 5.0
    assert info["scoured_hexes"] > 0
    assert duration.reshape(lgm.shape)[:, -1].mean() > duration.reshape(lgm.shape)[:, 16].mean()


def test_lake_fraction_and_volume_are_consistent():
    floor, top, f = np.array([0.0]), np.array([100.0]), 0.2
    assert lake_fraction(0.0, floor, top, f)[0] == 0.0
    assert lake_fraction(1.0, floor, top, f)[0] == pytest.approx(0.2 + 0.8 * 0.005)
    assert lake_fraction(500.0, floor, top, f)[0] == pytest.approx(1.0)
    # the volume grows with the level and its derivative is the area
    v1 = lake_volume_m3(50.0, floor, top, f, 1.0)[0]
    v2 = lake_volume_m3(50.01, floor, top, f, 1.0)[0]
    assert (v2 - v1) / 0.01 == pytest.approx(lake_fraction(50.005, floor, top, f)[0], rel=1e-3)


def test_small_lakes_need_flat_ground_and_thermokarst_a_lowland():
    """Same climate and glacial history: steep terrain holds fewer small lakes than a flat
    plain, and mountain permafrost (rock, coarse debris) makes no thermokarst lakes."""
    one = np.ones(3)
    slope = np.array([0.5, 3.0, 30.0])  # m/km: lowland plain, rolling, mountain
    glacial = LI.small_lake_fraction(one, one, 0 * one, 0 * one, one > 0, slope)
    assert glacial[0] > glacial[1] > glacial[2] > 0.0  # cirque lakes stay in the mountains
    assert glacial[2] / glacial[0] == pytest.approx(LI.FLAT_FLOOR / (1 - 0.5 / 4.3), rel=1e-6)
    perma = LI.small_lake_fraction(one, 0 * one, one, 0 * one, one > 0, slope)
    base = LI.small_lake_fraction(one, 0 * one, 0 * one, 0 * one, one > 0, slope)
    assert perma[0] > 10 * base[0]  # thermokarst plain
    assert perma[2] == pytest.approx(base[2])  # no thermokarst on a steep slope
    # without the slope (old projects) the old flatness is kept
    old = LI.small_lake_fraction(one, one, 0 * one, 0 * one, one > 0)
    assert old[0] == old[2] == pytest.approx(LI.F0 * (1 + LI.K_GLACIAL))


def test_subglacial_reconciliation_is_idempotent():
    class H:
        pass

    h = H()
    h.layers = {
        "lake_id": np.array([[0, 0, 1, -1]], np.int32),
        "lake_level_m": np.array([[5.0, 5.0, 3.0, np.nan]], np.float32),
        "lake_depth_m": np.array([[2.0, 2.0, 1.0, np.nan]], np.float32),
        "lake_fraction": np.array([[0.8, 0.6, 0.7, 0.0]], np.float32),
        "lake_body_id": np.array([[0, 0, 1, -1]], np.int32),
    }
    h.lakes = [{"id": 0}, {"id": 1}]
    h.lake_bodies = [{"area_km2": 700.0}, {"area_km2": 380.0}]
    ice = np.array([[200.0, 150.0, 0.0, 0.0]])
    info = LI.reconcile_subglacial(h, ice)
    assert info["subglacial_bodies"] == 1
    assert h.layers["lake_id"].tolist() == [[-1, -1, 1, -1]]
    assert [lk["id"] for lk in h.lakes] == [1]
    again = LI.reconcile_subglacial(h, ice)
    assert again == info and h.layers["lake_id"].tolist() == [[-1, -1, 1, -1]]
    LI.reconcile_subglacial(h, np.zeros((1, 4)))  # the ice melted: the lake is back
    assert h.layers["lake_id"].tolist() == [[0, 0, 1, -1]]


def test_diagnostics_view_and_hex_text():
    """Sec. 10: the "Диагностика озёр" view draws every mode, and the hex panel names the
    origin, size, balance, catchment and spill of a lake, and the reason a basin is empty."""
    from types import SimpleNamespace

    from hexworld import views
    from hexworld.geometry import HexLayout
    from hexworld.lakes.describe import lake_lines

    ny, nx = 6, 8
    body = np.full((ny, nx), -1, np.int32)
    body[2:4, 2:4] = 0
    rej = np.zeros((ny, nx), np.uint8)
    rej[5, 6] = LI.REJECT["sediment_filled"]
    layers = {
        "ocean_mask": np.zeros((ny, nx), bool),
        "land_mask": np.ones((ny, nx), bool),
        "lake_body_id": body,
        "lake_origin": np.where(body >= 0, LI.CODE["moraine"], 0).astype(np.uint8),
        "dominant_lake_type": np.where(body >= 0, LI.CODE["moraine"], 0).astype(np.uint8),
        "lake_rejection_reason": rej,
        "lake_fraction_total": np.where(body >= 0, 0.8, 0.0).astype(np.float32),
        "has_seasonal_lake": np.zeros((ny, nx), bool),
        "lake_count": np.where(body >= 0, 1, 0).astype(np.uint16),
    }
    b = {"id": 0, "origin": "moraine", "area_km2": 1800.0, "max_depth_m": 40.0,
         "volume_km3": 30.0, "balance": "open", "catchment_area_km2": 9000.0,
         "spill_level_m": 310.0, "depression_depth_m": 45.0}  # fmt: skip
    hydro = SimpleNamespace(layers=layers, lake_bodies=[b], lake_inventory={})
    project = SimpleNamespace(
        hydro=hydro, layout=HexLayout(width=nx, height=ny, spacing_km=25.0, x0=0.0, y0=0.0)
    )
    v = views.VIEWS["lake_diag"]
    for m in v.modes:
        rgb = v.render(project, m.id, v.default_overlays())
        assert rgb.shape == (ny, nx, 3)
        assert v.legend(project, m.id)
    bal = v.render(project, "balance", frozenset())
    assert tuple(bal[2, 2]) == views._LAKE_BALANCE_RGB["open"]
    info = {
        k: (int(a[2, 2]) if a.dtype != np.float32 else float(a[2, 2])) for k, a in layers.items()
    }
    text = " ".join(lake_lines(project, info))
    for word in ("моренная", "1800 км²", "проточное", "9000 км²", "310 м"):
        assert word in text
    info = {
        k: (int(a[5, 6]) if a.dtype != np.float32 else float(a[5, 6])) for k, a in layers.items()
    }
    info["lake_body_id"] = -1
    assert "засыпана наносами" in " ".join(lake_lines(project, info))
