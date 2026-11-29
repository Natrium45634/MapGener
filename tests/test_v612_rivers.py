"""TZ 6.1.2: river graph, identities, geometry, selection — synthetic and integration."""

from __future__ import annotations

import math

import numpy as np
import pytest

from hexworld.hydrography.model import (
    DAYS,
    GraphError,
    _classify_mouths,
    build_hydrography,
    levels,
    stroke_px,
)
from hexworld.hydrography.names import hydronym
from hexworld.hydrography.selection import basin_outline, select


# -- hand-made graphs -----------------------------------------------------------------------
def _graph(receiver, q, *, river=None, land=None, lake=None, closed=None, basin=None,
           kinds=None, monthly=None, seed="Rivers1"):  # fmt: skip
    rc = np.asarray(receiver)
    n = rc.size
    q = np.asarray(q, dtype=float)
    land = np.ones(n, bool) if land is None else np.asarray(land)
    inp = {
        "shape": (1, n),
        "spacing_km": 10.0,
        "receiver": rc,
        "discharge": q,
        "area_km2": q * 10.0,
        "land": land,
        "lake_id": np.full(n, -1) if lake is None else np.asarray(lake),
        "closed_lake": np.zeros(n, bool) if closed is None else np.asarray(closed),
        "basin_id": np.zeros(n, int) if basin is None else np.asarray(basin),
        "basin_kind": {0: "sea", 1: "sea"} if kinds is None else kinds,
        "river_mask": (q > 0) & land if river is None else np.asarray(river),
        "x_km": np.arange(n, dtype=float) * 10.0,
        "y_km": np.zeros(n),
        "z": np.arange(n, dtype=float)[::-1],
        "seed": seed,
    }
    if monthly is not None:
        inp["runoff_monthly_mm"] = monthly
    return build_hydrography(inp)


def _y_graph(qa=15.0, qb=7.0):
    # 0 sea; 1 trunk mouth; 2 confluence; 3,4 branch A (source 4); 5,6 branch B (source 6)
    rc = [0, 0, 1, 2, 3, 2, 5]
    q = [0, qa + qb + 3, qa + qb + 3, qa, qa - 1, qb, qb - 1]
    land = [False, True, True, True, True, True, True]
    return _graph(rc, q, land=land)


def test_t27_cycle_is_rejected():
    with pytest.raises(GraphError):
        levels(np.array([1, 2, 1, 3]))


def test_t29_t30_strahler_shreve_and_n04_confluence():
    hg = _y_graph()
    mouth = [r for r in hg.reaches if r["next_reach"] < 0][0]
    assert mouth["strahler"] == 2 and mouth["shreve"] == 2  # 1 + 1
    assert mouth["q_m3s"] == pytest.approx(15 + 7 + 3)  # N04
    # 2 + 1 stays 2 (Strahler), Shreve sums
    rc = [0, 0, 1, 2, 3, 2, 5, 3, 7]
    q = [0, 30, 29, 20, 18, 8, 7, 9, 8]
    land = [False] + [True] * 8
    hg2 = _graph(rc, q, land=land)
    m2 = [r for r in hg2.reaches if r["next_reach"] < 0][0]
    assert m2["strahler"] == 2 and m2["shreve"] == 3


def test_t31_t32_t33_mainstem_by_discharge_and_tributary_identity():
    hg = _y_graph(15.0, 7.0)
    trunk = [r for r in hg.rivers if r["parent"] < 0][0]
    trib = [r for r in hg.rivers if r["parent"] >= 0][0]
    # the trunk continues up branch A (larger Q), the same identity below the confluence
    cells_trunk = {c for k in trunk["trunk"] for c in hg.reach_cells_of(k).tolist()}
    assert {1, 2, 3, 4} <= cells_trunk and 5 not in cells_trunk
    assert trib["parent"] == trunk["id"] and trib["mouth_kind"] == "confluence"
    assert trib["system"] == trunk["system"]
    # swap the discharges: the main stem follows the larger one, not the array order
    hg2 = _y_graph(7.0, 15.0)
    t2 = [r for r in hg2.rivers if r["parent"] < 0][0]
    assert 6 in {c for k in t2["trunk"] for c in hg2.reach_cells_of(k).tolist()}


def test_t28_compression_decompresses_to_the_channel_edges():
    hg = _y_graph()
    edges = {(c, int(hg.receiver[c])) for c in np.nonzero(hg.channel)[0].tolist()
             if hg.channel[hg.receiver[c]] and hg.receiver[c] != c}  # fmt: skip
    assert hg.channel_edges() == edges
    cells = hg.reach_cells.tolist()
    assert len(cells) == len(set(cells)) == int(hg.channel.sum())  # each cell in one reach


def test_t26_downstream_closure_reaches_a_terminal():
    # Q drops below the extraction threshold on cell 2 (losses): the channel goes on
    rc = [0, 0, 1, 2, 3]
    q = [0, 30, 5, 30, 28]
    mask = np.array([False, True, False, True, True])
    hg = _graph(rc, q, river=mask, land=[False, True, True, True, True])
    assert hg.channel[1] and hg.channel[2] and hg.below_threshold[2]
    assert len([r for r in hg.reaches if r["next_reach"] < 0]) == 1  # one connected river


def test_t34_two_mouths_two_systems():
    rc = [0, 0, 1, 3, 3, 4]
    q = [0, 20, 19, 0, 10, 9]
    land = [False, True, True, False, True, True]
    hg = _graph(rc, q, land=land, basin=[-1, 0, 0, -1, 1, 1])
    roots = [r for r in hg.rivers if r["parent"] < 0]
    assert len(roots) == 2 and roots[0]["system"] != roots[1]["system"]


def test_t35_two_rivers_into_one_lake_no_fake_trunk():
    # 0 sea <- 1 <- 2 (lake outlet cell) <- 3 (lake) <- 4 (river A) / <- 5 (river B)
    rc = [0, 0, 1, 2, 3, 3, 4, 5]
    q = [0, 40, 39, 38, 20, 17, 19, 16]
    lake = [-1, -1, -1, 0, -1, -1, -1, -1]
    land = [False] + [True] * 7
    hg = _graph(rc, q, land=land, lake=lake)
    into = [r for r in hg.rivers if r["mouth_kind"] == "lake_mouth"]
    out = [r for r in hg.rivers if r["head_kind"] == "lake_outlet"]
    assert len(into) == 2 and len(out) == 1
    assert all(r["through_lake"] == out[0]["id"] for r in into)
    assert all(r["parent"] < 0 for r in into)  # not tributaries of each other
    assert not hg.channel[3]  # no river line over the lake
    sub = hg.upstream_rivers(out[0]["id"])
    assert {r["id"] for r in into} <= set(sub)


def test_t23_monthly_mean_is_duration_weighted_and_equals_annual():
    rc = [0, 0, 1, 2]
    q = [0, 30, 20, 10]
    land = [False, True, True, True]
    m = np.zeros((12, 1, 4))
    m[:, 0, 1:] = np.linspace(1, 120, 12)[:, None]
    hg = _graph(rc, q, land=land, monthly=m)
    rec = [r for r in hg.reaches if r["next_reach"] < 0][0]
    qm = np.asarray(rec["q_monthly"])
    assert (qm * DAYS).sum() / DAYS.sum() == pytest.approx(rec["q_m3s"], rel=1e-10)
    assert qm.min() < rec["q_m3s"] < qm.max()


def test_monthly_shape_survives_missing_cells():
    # a lake / ice cell without a monthly balance (NaN) must not flatten the river below it
    rc = [0, 0, 1, 2]
    land = [False, True, True, True]
    m = np.zeros((12, 1, 4))
    m[:, 0, 1:] = np.linspace(1, 120, 12)[:, None]
    m[:, 0, 3] = np.nan
    hg = _graph(rc, [0, 30, 20, 10], land=land, monthly=m)
    rec = [r for r in hg.reaches if r["next_reach"] < 0][0]
    qm = np.asarray(rec["q_monthly"])
    assert np.isfinite(qm).all() and qm.max() > 2 * qm.min()
    assert hg.ledger["monthly_missing_land_cells"] == 1


def test_t37_t38_names_mandatory_and_unique():
    used: set = set()
    names = [hydronym("Seed", f"k{i}", used) for i in range(3)]
    for nm in names:
        used.add(nm.lower())
    assert hydronym("Seed", "k0", set()) == names[0]  # keyed, stable
    many: set = set()
    for i in range(400):
        nm = hydronym("Seed", f"x{i}", many)
        assert nm.lower() not in many
        many.add(nm.lower())
    rc = [0, 0, 1]
    hg = _graph(rc, [0, 2000.0, 1999.0], land=[False, True, True])
    big = hg.rivers[0]
    assert big["mandatory_name"] and big["name"]


def test_n17_n18_n19_t47_stroke():
    assert float(stroke_px(0.0)) == pytest.approx(0.65)
    assert float(stroke_px(1e5)) == pytest.approx(7.5)
    qs = [0, 0.1, 1, 10, 100, 1000, 10000, 1e5]
    w = stroke_px(qs)
    assert np.all(np.diff(w) > 0)


def test_mouth_classifier_needs_sediment_and_depth():
    def one(sed, depth, wave=0.3, tide=1.0, q=5000.0):
        rivers = [{"parent": -1, "mouth_kind": "sea", "mouth_cell": 0, "mouth_target_cell": 1,
                   "q_m3s": q}]  # fmt: skip
        inp = {"sediment_delivery": None if sed is None else np.array([sed, 0.0]),
               "water_depth": None if depth is None else np.array([0.0, depth]),
               "wave_exposure": np.array([wave, wave]),
               "tidal_range": np.array([tide, tide])}  # fmt: skip
        _classify_mouths(rivers, [], inp, 2)
        return rivers[0]["mouth_type"]

    assert one(5e6, 60.0) == "delta"
    assert one(2e5, 900.0) == "estuary"  # T67: deep, starved fjord: no forced fan
    assert one(None, None) == "delta_candidate"  # T68: not a confirmed delta
    assert one(5e6, 60.0, tide=6.0) == "estuary"


# -- synthetic DEM on hexes ----------------------------------------------------------------------
@pytest.fixture(scope="module")
def synth():
    from hexworld.geometry import HexLayout
    from hexworld.hydrography.geometry import build_geometry
    from hexworld.stages.hydrology import hex_graph, hydrology

    lay = HexLayout(40, 26, 20.0, 0.0, 0.0)
    hx, hy = lay.centers()
    x, y = hx.ravel(), hy.ravel()
    # a tilted plain falling to the west coast, a valley and a closed depression
    z = 0.4 * x + 60.0 * np.abs(np.sin(y / 120.0)) + 5.0
    sea = x < 60.0
    z = np.where(sea, -50.0, z)
    dep = np.hypot(x - 600.0, y - 250.0) < 45.0
    z = np.where(dep, z - 80.0, z)
    g = hex_graph(lay)
    area = lay.hex_area_km2 * 1e6
    n = z.size
    hyd = hydrology(z, sea, g, area, np.full(n, 400.0), np.full(n, 800.0), np.full(n, 600.0))
    q = hyd["discharge_m3_s"]
    land = ~sea
    river = land & (hyd["lake_id"] < 0) & (q >= 2.0)
    border = np.zeros((lay.height, lay.width), bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    inp = {"shape": (lay.height, lay.width), "spacing_km": lay.spacing_km,
           "cell_area_km2": lay.hex_area_km2, "receiver": hyd["receiver"], "discharge": q,
           "area_km2": hyd["area_km2"], "land": land, "lake_id": hyd["lake_id"],
           "closed_lake": hyd["closed_lake"], "basin_id": hyd["basin_id"],
           "basin_kind": {b["id"]: b["terminal"] for b in hyd["basins"]}, "river_mask": river,
           "x_km": x, "y_km": y, "z": z, "border": border, "seed": "Synth1",
           "lakes": hyd["lakes"]}  # fmt: skip
    hg = build_hydrography(inp)
    build_geometry(hg, lay)
    return lay, hg, x, y, sea, hyd


def test_t07_t26_every_channel_drains_to_a_terminal(synth):
    lay, hg, x, y, sea, hyd = synth
    assert hg.channel.any()
    for c in np.nonzero(hg.channel)[0].tolist():
        steps = 0
        while hg.receiver[c] != c and hg.channel[hg.receiver[c]]:
            c = int(hg.receiver[c])
            steps += 1
            assert steps < hg.receiver.size
    for r in hg.reaches:
        assert r["next_reach"] >= 0 or r["mouth_kind"] in (
            "sea", "lake_mouth", "terminal_lake", "inland_sink", "boundary_exit")  # fmt: skip


def test_t41_t42_shared_crossings_and_junctions(synth):
    lay, hg, x, y, sea, hyd = synth
    for r in hg.reaches:
        cells = hg.reach_cells_of(r["id"]).tolist()
        pts = {(round(a, 9), round(b, 9)) for a, b in zip(r["xs"], r["ys"], strict=True)}
        for a, b in zip(cells[:-1], cells[1:], strict=True):
            mid = (round(0.5 * (x[a] + x[b]), 9), round(0.5 * (y[a] + y[b]), 9))
            assert mid in pts  # the same crossing point on the shared side
        if r["next_reach"] >= 0:
            j = int(hg.reach_cells_of(r["next_reach"])[0])
            assert (r["xs"][-1], r["ys"][-1]) == pytest.approx((x[j], y[j]))  # one junction
            nxt = hg.reaches[r["next_reach"]]
            assert (nxt["xs"][0], nxt["ys"][0]) == pytest.approx((x[j], y[j]))


def test_t43_mouth_ends_on_the_shore_t44_no_line_over_lakes(synth):
    lay, hg, x, y, sea, hyd = synth
    for r in hg.reaches:
        c1 = r["last_cell"]
        t = int(hg.receiver[c1])
        if r["mouth_kind"] == "sea":
            assert (r["xs"][-1], r["ys"][-1]) == pytest.approx((0.5 * (x[c1] + x[t]),
                                                                0.5 * (y[c1] + y[t])))  # fmt: skip
    lake_cells = np.nonzero(hg.lake)[0]
    for r in hg.reaches:
        for a, b in zip(r["xs"], r["ys"], strict=True):
            col, row = lay.world_to_offset(a, b)
            c = int(row) * lay.width + int(col)
            if 0 <= c < hg.receiver.size and c in set(lake_cells.tolist()):
                # only the shared side with the lake may touch it (the inlet crossing)
                assert (
                    np.min(np.hypot(x[lake_cells] - a, y[lake_cells] - b)) >= 0.49 * lay.spacing_km
                )


def test_t55_t57_t58_t59_selection_modes(synth):
    lay, hg, x, y, sea, hyd = synth
    trunk = max(hg.rivers, key=lambda r: r["area_km2"])
    tribs = [hg.rivers[i] for i in trunk["children"] if hg.rivers[i]["parent"] == trunk["id"]]
    assert tribs
    t = tribs[0]
    click = t["trunk"][0]
    sys_sel = select(hg, click, "system")
    assert trunk["id"] in sys_sel["rivers"] and t["id"] in sys_sel["rivers"]
    assert set(trunk["trunk"]) <= set(sys_sel["reaches"])
    basin = sys_sel["basin"]
    assert (basin & ~hg.channel).any()  # land cells without a channel are in the basin
    area = lay.hex_area_km2 * basin.sum()
    assert sys_sel["basin_area_km2"] == pytest.approx(area, rel=1e-9)
    tsel = select(hg, click, "tributary")
    assert trunk["id"] not in tsel["rivers"] and t["id"] in tsel["rivers"]
    assert (tsel["basin"] & ~basin).sum() == 0 and tsel["basin"].sum() < basin.sum()
    # pour point: upstream only — the trunk mouth is not in the catchment of a tributary cell
    c = int(hg.reach_cells_of(click)[-1])
    psel = select(hg, click, "pour_point", c)
    assert psel["basin"][c] and not psel["basin"][trunk["mouth_cell"]]
    up = psel["basin"]
    for cc in np.nonzero(up)[0].tolist():  # every selected cell drains through c
        k = cc
        while k != c:
            assert hg.receiver[k] != k
            k = int(hg.receiver[k])
    st, en = basin_outline(basin, lay)
    assert st.shape == en.shape and st.shape[0] > 0


def test_t53_t79_rebuild_is_identical(synth):
    from hexworld.hydrography.model import build_hydrography as b2

    lay, hg, x, y, sea, hyd = synth
    names = [(r["key"], r["name"], r["trunk"]) for r in hg.rivers]
    inp = {"shape": (lay.height, lay.width), "spacing_km": lay.spacing_km,
           "receiver": hyd["receiver"], "discharge": hyd["discharge_m3_s"],
           "area_km2": hyd["area_km2"], "land": ~sea, "lake_id": hyd["lake_id"],
           "closed_lake": hyd["closed_lake"], "basin_id": hyd["basin_id"],
           "basin_kind": {b["id"]: b["terminal"] for b in hyd["basins"]},
           "river_mask": hg.channel & ~hg.below_threshold, "x_km": x, "y_km": y,
           "seed": "Synth1"}  # fmt: skip
    again = b2(inp)
    assert [(r["key"], r["name"], r["trunk"]) for r in again.rivers] == names


def test_hex_area_and_spacing_conventions_n01_n02():
    from hexworld.geometry import HexLayout

    lay = HexLayout(4, 4, math.sqrt(3) * 2.0, 0.0, 0.0)  # radius 2
    assert lay.hex_area_km2 == pytest.approx(6 * math.sqrt(3))
    assert lay.spacing_km == pytest.approx(3.4641016151377544)


# -- integration -------------------------------------------------------------------------------
def test_t50_t66_t69_t39_on_a_world(hist_project, tmp_path):
    from hexworld import views
    from hexworld.hydrography import get_hydrography
    from hexworld.io import load_project, save_project

    p = hist_project
    before = p.hydro.content_hashes()
    hg = get_hydrography(p)
    assert hg.rivers and hg.quality["named"] > 0
    # no full-hex blue river fill on the other tabs any more (T50)
    for vid in ("ecology", "biomes"):
        if vid in views.VIEWS and views.VIEWS[vid].availability(p)[0]:
            spec = views.VIEWS[vid]
            on = views.view_rgb(p, vid, spec.default_mode(), spec.default_overlays() | {"rivers"})
            off = views.view_rgb(p, vid, spec.default_mode(), spec.default_overlays() - {"rivers"})
            assert np.array_equal(on, off)
            vec = views.view_vectors(
                p, vid, spec.default_mode(), spec.default_overlays() | {"rivers"}
            )
            assert any(str(v.label).startswith("rivers") for v in vec)
    # deltas: discharge split closes, sediment budget closes (T66, T69, T70)
    for r in hg.rivers:
        d = r.get("delta")
        if not d:
            continue
        total = d["main_fraction"] + sum(b["fraction"] for b in d["branches"])
        assert total == pytest.approx(1.0, abs=1e-12)
        assert sum(b["q_m3s"] for b in d["branches"]) + d["main_fraction"] * d["q_apex_m3s"] == \
            pytest.approx(d["q_apex_m3s"], rel=1e-12)  # fmt: skip
        s = d.get("sediment")
        if s:
            assert s["incoming_kg_yr"] == pytest.approx(
                s["deposited_kg_yr"] + s["exported_kg_yr"] + s["storage_change_kg_yr"]
            )
    # rename persists across save / load, physics unchanged (T39)
    named = next(r for r in hg.rivers if r["name"])
    p.hydro.river_name_overrides = {named["key"]: "Testriver"}
    save_project(p, tmp_path / "w")
    q = load_project(tmp_path / "w")
    assert q.hydro.river_name_overrides == {named["key"]: "Testriver"}
    hq = get_hydrography(q)
    k = next(r["id"] for r in hq.rivers if r["key"] == named["key"])
    assert hq.display_name(k) == "Testriver"
    assert p.hydro.content_hashes() == before
    p.hydro.river_name_overrides = {}


# -- GUI: a click on a river line (offscreen Qt) ------------------------------------------------
@pytest.fixture
def qapp():
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        pytest.skip(f"Qt unavailable: {exc}")
    return QApplication.instance() or QApplication([])


def test_t54_t55_click_hits_the_line_and_the_panel_shows_it(qapp, hist_project):
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage

    from hexworld import views
    from hexworld.gui.map_view import MapView
    from hexworld.gui.river_panel import CatalogDialog, ProfileDialog, RiverPanel
    from hexworld.hydrography import get_hydrography

    hg = get_hydrography(hist_project)
    mv = MapView()
    mv.resize(800, 500)
    mv.set_project(hist_project)
    spec = views.VIEWS["hydrology"]
    mv.set_view("hydrology", spec.default_mode(), spec.default_overlays())
    trunk = max(hg.rivers, key=lambda r: r["q_m3s"])
    k = trunk["trunk"][len(trunk["trunk"]) // 2]
    xs, ys = hg.reaches[k]["xs"], hg.reaches[k]["ys"]
    mx, my = float(xs[len(xs) // 2]), float(ys[len(ys) // 2])
    mv.center_on(mx, my, hg.spacing_km / 30.0)
    sx, sy = mv.to_screen(mx, my)
    hit = mv.river_at(QPointF(sx, sy))
    assert hit is not None and hit[0] == k
    sel = select(hg, k, "system")
    from hexworld.hydrography.selection import basin_outline

    lines = [(hg.reaches[i]["xs"], hg.reaches[i]["ys"], 3.0) for i in sel["reaches"]]
    outline = basin_outline(sel["basin"], hist_project.layout)
    mv.set_river_selection({"lines": lines, "basin": sel["basin"], "outline": outline})
    img = QImage(800, 500, QImage.Format.Format_RGB32)
    mv.render(img)
    panel = RiverPanel()
    panel.show_selection(hist_project, hg, sel)
    html = panel.text.toHtml()
    assert "Речная система" in html and "Река" in html
    CatalogDialog(hg)
    ProfileDialog(hg, trunk["id"])
    from hexworld.gui.river_panel import ProfileWidget

    prof = ProfileWidget(hg, trunk["id"])  # T76: distance ordered, bed and water distinct
    assert np.all(np.diff(prof.dist) > 0) and prof.dist.size == prof.q.size
    assert np.all(prof.water > prof.z)


def test_t60_no_fake_divide_on_the_window_edge():
    from hexworld.geometry import HexLayout

    lay = HexLayout(8, 6, 10.0, 0.0, 0.0)
    whole = np.ones(lay.width * lay.height, bool)
    st, en = basin_outline(whole, lay)
    assert st.shape[0] == 0  # the whole window: nothing known beyond it, no outline
    one = np.zeros_like(whole)
    one[3 * lay.width + 3] = True
    assert basin_outline(one, lay)[0].shape[0] == 6  # an inner cell: all six sides


def test_t49_t73_line_styles_by_regime():
    from hexworld.views import _river_style

    assert _river_style("perennial") == "solid" and _river_style("glacial") == "solid"
    assert _river_style("seasonal") == _river_style("ephemeral") == "dash"
    assert _river_style("unknown") == "dot"  # no false perennial line without monthly data


def test_t61_click_on_a_confluence_is_predictable(synth):
    lay, hg, x, y, sea, hyd = synth
    joins = [r for r in hg.reaches if r["next_reach"] >= 0]
    assert joins
    for r in joins[:20]:
        jx, jy = r["xs"][-1], r["ys"][-1]
        got = hg.index.nearest(jx, jy, 0.2 * lay.spacing_km)
        assert got is not None and got[1] == pytest.approx(0.0, abs=1e-9)
        # every reach meeting there is at distance 0: the smallest id wins, every time
        at = [k for k in range(len(hg.reaches))
              if np.min(np.hypot(np.asarray(hg.reaches[k]["xs"]) - jx,
                                 np.asarray(hg.reaches[k]["ys"]) - jy)) < 1e-9]  # fmt: skip
        assert got[0] == min(at)
        assert hg.index.nearest(jx, jy, 0.2 * lay.spacing_km) == got


def test_t74_subbasins_of_sibling_tributaries_are_disjoint(synth):
    lay, hg, x, y, sea, hyd = synth
    for r in hg.rivers:
        kids = [hg.rivers[i] for i in r["children"] if hg.rivers[i]["parent"] == r["id"]]
        masks = [hg.subbasin_cells(k["id"]) for k in kids]
        for i in range(len(masks)):
            for j in range(i + 1, len(masks)):
                assert not (masks[i] & masks[j]).any()
            assert not (masks[i] & ~hg.subbasin_cells(r["id"])).any()  # nested in the parent


def test_t59_t74_every_subbasin_lies_inside_its_system(synth, hist_project):
    from hexworld.hydrography import get_hydrography

    for hg in (synth[1], get_hydrography(hist_project)):
        for r in hg.rivers:
            bad = hg.subbasin_cells(r["id"]) & ~hg.system_cells(r["system"])
            up = hg.upstream_rivers(r["id"])
            other = [k for k in up if hg.rivers[k]["system"] != r["system"]]
            assert not bad.any() and not other, (r["id"], int(bad.sum()), other[:5])
