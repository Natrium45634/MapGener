"""Analytical geomorphology 1.0: a few synthetic fixtures and one small world.

Kept short on purpose (the zoning of real worlds is checked by hand, see
docs/geomorphology/IMPLEMENTATION_REPORT_GEOMORPHOLOGY.md)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hexworld.geometry import HexLayout
from hexworld.geomorphology.analysis import analyse_arrays
from hexworld.geomorphology.classify import FAM
from hexworld.geomorphology.graph import build_graph, components
from hexworld.geomorphology.metrics import neighbour_steps

W, H, S = 60, 46, 25.0


def _run(zf, land=None, w=W, h=H, s=S, **extra):
    lay = HexLayout(w, h, s, 0.0, 0.0)
    x, y = lay.centers()
    x, y = x - x.mean(), y - y.mean()
    z = np.asarray(zf(x, y), np.float64)
    land = np.ones(z.shape, bool) if land is None else land(x, y, z)
    res = analyse_arrays({"layout": lay, "z": z, "land": land, "seed": "fixture1", **extra})
    return res, lay, x, y, z, land


def _centre_kind(res, level=2):
    h, w = res.shape
    return res.region_at(w // 2, h // 2, level)["kind"]


def test_flat_continent_is_one_plain():  # T01
    res, *_ = _run(lambda x, y: np.full(x.shape, 150.0))
    assert res.validation["ok"]
    g2 = [r for r in res.records[1:] if r["level"] == 2]
    assert len(g2) == 1 and g2[0]["kind"] == "PLAIN"
    assert not any(r["kind"] == "MOUNTAIN" for r in res.records[1:])


def test_high_plateau_and_high_basin_not_by_height():  # T02, T05
    r = lambda x, y: np.hypot(x, y)  # noqa: E731
    res, *_ = _run(lambda x, y: np.where(r(x, y) < 300, 2800.0, 200.0))
    assert _centre_kind(res) == "TABLELAND"
    basin = lambda x, y: np.where(  # noqa: E731
        r(x, y) < 200,
        1700.0,
        np.where(
            r(x, y) < 380,
            1700 + 1500 * np.clip((r(x, y) - 200) / 80, 0, 1),
            3200 - 2000 * np.clip((r(x, y) - 380) / 150, 0, 1),
        ),
    )
    res, *_ = _run(basin, w=80, h=64)
    assert _centre_kind(res) == "BASIN_DEPRESSION"
    h, w = res.shape
    assert res.metrics["tpi_macro"][h // 2, w // 2] < -150  # negative TPI at 1700 m


def test_below_datum_lake_hole_and_single_island():  # T06, T07, T09
    def land(x, y, z):
        m = np.hypot(x, y) < 500
        m[5, 5] = True  # a one-hex island far in the sea
        m[4:7, 4:7] &= ~((np.abs(np.arange(3) - 1)[:, None] + np.abs(np.arange(3) - 1)) > 0)
        return m

    lay = HexLayout(W, H, S, 0.0, 0.0)
    x, y = lay.centers()
    lake = np.zeros((H, W), bool)
    lake[H // 2, W // 2 + 3 : W // 2 + 6] = True  # a lake hole inside the land
    res, _lay, x, y, z, landm = _run(lambda x, y: -200 + 0.0004 * (x**2 + y**2), land, lake=lake)
    assert res.validation["ok"]
    dom = landm & ~lake
    for lv in (1, 2, 3):
        assert (res.region_id[lv][dom] > 0).all()
        assert (res.region_id[lv][~dom] == 0).all()  # sea and lake hexes stay outside
    assert res.region_at(5, 5, 2) is not None  # the island has its own region
    island = res.region_at(5, 5, 2)
    assert island["cell_count"] == 1 and island["id"] != res.region_at(W // 2, H // 2, 2)["id"]
    centre = res.region_at(W // 2, H // 2, 2)
    assert centre["elevation_m"]["mean"] < 0  # dry land below the datum is still land


def test_missing_elevation_is_unresolved_not_dropped():  # T14
    def zf(x, y):
        z = 300 + 0.3 * x
        z[10:16, 10:16] = np.nan
        return z

    res, *_ = _run(zf)
    assert res.validation["ok"]
    assert (res.region_id[2][10:16, 10:16] > 0).all()
    assert (res.family[10:16, 10:16] == FAM["UNRESOLVED"]).all()
    assert ((res.quality[10:16, 10:16] & 8) > 0).all()


def test_all_ocean_has_no_regions():  # T13
    res, *_ = _run(lambda x, y: np.full(x.shape, -3000.0), lambda x, y, z: np.zeros(z.shape, bool))
    assert res.validation["ok"] and len(res.records) == 1
    assert "coverage_note" in res.validation


def test_vertex_contact_does_not_join():  # T17
    lay = HexLayout(8, 8, S, 0.0, 0.0)
    g = build_graph(lay)
    mask = np.zeros((8, 8), bool)
    mask[2, 2] = True
    # in a hex tiling two cells never touch at a vertex only; the nearest same-row cell
    # two columns away is separated by the cells between them and must stay apart
    mask[2, 4] = True
    assert int(components(g, mask.ravel()).max()) + 1 == 2
    mask[2, 3] = True
    assert int(components(g, mask.ravel()).max()) + 1 == 1


def test_neighbour_step_units():  # T23, T24
    lay = HexLayout(10, 10, 25.0, 0.0, 0.0)
    g = build_graph(lay)
    z = np.zeros((10, 10))
    z[:, 5:] = 1000.0
    edge, _rug, _n = neighbour_steps(z, np.ones(z.shape, bool), g)
    assert float(edge.max()) == pytest.approx(0.04, rel=1e-6)  # 40 m/km
    assert math.degrees(math.atan(float(edge.max()))) == pytest.approx(2.29, abs=0.01)
    # the ocean floor at -5000 m is masked: a low coast is no cliff
    land = np.zeros((10, 10), bool)
    land[:, :5] = True
    z2 = np.where(land, 50.0, -5000.0)
    edge2, _r, _n = neighbour_steps(z2, land, g)
    assert float(np.nanmax(edge2)) == 0.0 and np.isnan(edge2[~land]).all()


def test_hierarchy_areas_means_and_determinism():  # T16, T20, T29, T39
    zf = lambda x, y: 700 + 600 * np.sin(x / 90.0) * np.cos(y / 120.0) + 0.6 * x  # noqa: E731
    disc = lambda x, y, z: np.hypot(x, y) < 560  # noqa: E731
    res, lay, *_ = _run(zf, disc)
    assert res.validation["ok"]
    area = lay.hex_area_km2
    for r in res.records[1:]:
        assert r["area_land_km2"] == pytest.approx(r["cell_count"] * area)
        if r["children"]:
            kids = [res.records[c] for c in r["children"]]
            assert sum(k["area_land_km2"] for k in kids) == pytest.approx(r["area_land_km2"])
            n = sum(k["elevation_m"]["valid_cells"] for k in kids)
            mean = sum(k["elevation_m"]["mean"] * k["elevation_m"]["valid_cells"] for k in kids)
            assert mean / n == pytest.approx(r["elevation_m"]["mean"], rel=1e-9)
    # exact outline: XOR sides only, every side one hex side long
    for one in np.unique(res.region_id[2][res.region_id[2] > 0]):
        st, en = res.outline(int(one))
        assert len(st) > 0
        assert np.allclose(np.hypot(*(en - st).T), lay.spacing_km / math.sqrt(3))
    again, *_ = _run(zf, disc)
    assert all(np.array_equal(res.region_id[lv], again.region_id[lv]) for lv in (1, 2, 3))
    assert [r["name"] for r in res.records[1:]] == [r["name"] for r in again.records[1:]]


def test_t39_weighted_aggregation_fixture():  # T39 numbers of the TZ
    area = 1200 * 541.266
    assert area == pytest.approx(649_519.2)
    w = np.array([100e3, 200e3, 300e3])
    assert float((w * [400, 1200, 2000]).sum() / w.sum()) == pytest.approx(1466.67, abs=0.01)


def test_small_world_read_only_panel_export(small_project, tmp_path):  # T38, GM-11
    from hexworld.geomorphology import ensure_analysis, hover_line, panel_rows
    from hexworld.geomorphology.analysis import project_hash

    before = project_hash(small_project)
    res = ensure_analysis(small_project)
    assert project_hash(small_project) == before
    assert res.validation["ok"] and res.validation["read_only"]["ok"]
    land = np.argwhere(res.region_id[2] > 0)
    r, c = (int(v) for v in land[len(land) // 2])
    rows = dict((k, v) for k, v, *_ in panel_rows(small_project, c, r, None))
    assert "Регион (G2)" in rows and "Область (G1)" in rows
    assert hover_line(small_project, c, r)
    from hexworld.geomorphology.export import export_geomorphology

    files = export_geomorphology(small_project, tmp_path, res)
    lines = files["regions"].read_text(encoding="utf-8").splitlines()
    assert len(lines) == len(res.records) - 1
    assert "geomorph_regions.jsonl" in files["manifest"].read_text(encoding="utf-8")


def test_peaks_saddle_plateau_and_scratch_depression():  # T43, T44, T45, T48
    from hexworld.geomorphology.features import compute_features

    def zf(x, y):
        z = 200 + 2800 * np.exp(-((x + 250) ** 2 + y**2) / 120**2)
        z = z + 2400 * np.exp(-((x - 60) ** 2 + y**2) / 120**2)
        z = np.maximum(z, 1300 * np.exp(-((x + 135) ** 2 + 0.2 * y**2) / 150**2) + 200)
        z[np.hypot(x - 300, y - 200) < 70] = 2000.0  # a flat top
        pit = np.hypot(x - 300, y + 250)
        return np.where(pit < 120, z - 400 * (1 - pit / 120), z)

    res, _lay, _x, _y, z, _land = _run(zf, lambda x, y, z: np.hypot(x, 1.2 * y) < 640)
    z0 = z.copy()
    f = compute_features(None, res)
    assert np.array_equal(z, z0)  # scratch fill only
    top = f["peaks"][0]
    assert top["reference"] == "sea_level" and top["censored_by_boundary"]  # open window
    second = next(p for p in f["peaks"] if 2400 < p["elevation_m"] < 2800)
    assert second["parent_peak_hex"] == top["hex"]
    sad = next(s for s in f["saddles"] if s["peak_hex"] == second["hex"])
    assert second["prominence_m"] == pytest.approx(second["elevation_m"] - sad["elevation_m"])
    flat = [p for p in f["peaks"] if p["elevation_m"] == 2000.0]
    assert len(flat) == 1 and flat[0]["plateau_cells"] > 10  # one representative
    dep = f["depressions"][0]
    assert dep["max_depth_m"] > 300 and dep["spill_level_m"] >= dep["floor_m"]
