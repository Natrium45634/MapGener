"""Items of TZ 6.1.2 closed after the first release: T13/T15, T24, T46, T51, T54, T70-T72,
T75, T78, T84 (see docs/v6_1_2_implementation_report.md §5)."""

from __future__ import annotations

import numpy as np
import pytest

from hexworld.hydrography.model import build_hydrography


def _synth(spacing=20.0, inflow_at=None, inflow=0.0, w=40, h=26):
    from hexworld.geometry import HexLayout
    from hexworld.hydrography.geometry import build_geometry
    from hexworld.stages.hydrology import hex_graph, hydrology

    lay = HexLayout(w, h, spacing, 0.0, 0.0)
    hx, hy = lay.centers()
    x, y = hx.ravel(), hy.ravel()
    s = spacing / 20.0
    z = 0.4 * x / s + 60.0 * np.abs(np.sin(y / (120.0 * s))) + 5.0
    sea = x < 3.0 * spacing
    z = np.where(sea, -50.0, z)
    g = hex_graph(lay)
    area = lay.hex_area_km2 * 1e6
    n = z.size
    ext = None
    if inflow_at is not None:
        ext = np.zeros(n)
        ext[inflow_at] = inflow
    hyd = hydrology(z, sea, g, area, np.full(n, 400.0), np.full(n, 800.0), np.full(n, 600.0),
                    external_inflow_m3_s=ext)  # fmt: skip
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
           "lakes": hyd["lakes"], "slope_m_per_km": np.full(n, 0.2)}  # fmt: skip
    if ext is not None:
        inp["external_inflow"] = ext
    hg = build_hydrography(inp)
    build_geometry(hg, lay)
    return lay, hg, q


# -- T13: inflow from beyond the window edge counted once -------------------------------------
def test_t13_external_inflow_is_counted_once_at_its_inlet():
    lay0, hg0, q0 = _synth()
    inlet = 13 * lay0.width + (lay0.width - 1)  # east edge, middle row
    lay, hg, q = _synth(inflow_at=inlet, inflow=500.0)
    assert hg.ledger["imported_inflow_m3s"] == pytest.approx(500.0)
    assert hg.ledger["inlet_cells"] == 1
    r = hg.reaches[int(hg.reach_of_cell[inlet])]
    assert r["head_kind"] == "boundary_inlet" and r["inlet_m3s"] == pytest.approx(500.0)
    river = hg.rivers[r["river"]]
    mouth = hg.rivers[river["id"]]
    while mouth["parent"] >= 0:
        mouth = hg.rivers[mouth["parent"]]
    # the owner added the inflow once; the network takes its discharge as it is
    assert mouth["q_m3s"] == pytest.approx(float(q[mouth["mouth_cell"]]))
    assert mouth["imported_m3s"] == pytest.approx(500.0)
    assert mouth["q_m3s"] == pytest.approx(float(q0[mouth["mouth_cell"]]) + 500.0, rel=1e-6)
    assert mouth["partial"] and mouth["rank_q"] is None


# -- T15: a nested crop inherits ids, ports and Q ---------------------------------------------
def test_t15_crop_keeps_parent_ids_ports_and_discharge():
    from hexworld.hydrography.crop import crop_hydrography

    lay, hg, q = _synth()
    cr = crop_hydrography(hg, lay.width, 12, 4, 16, 14)
    assert cr["pieces"] and cr["ports"]
    for p in cr["pieces"]:
        assert hg.reaches[p["parent_reach"]]["river"] == p["river"]
        assert p["q_m3s"] == pytest.approx(float(q[p["cells"][-1]]))
    keys = {r["id"]: r["key"] for r in hg.rivers}
    for r in cr["rivers"]:
        assert r["key"] == keys[r["id"]]
        assert r["mouth_type"] == hg.rivers[r["id"]]["mouth_type"]  # no new mouth
    for port in cr["ports"]:
        assert port["kind"] in ("crop_inlet", "crop_exit")
        if port["kind"] == "crop_exit":
            assert port["q_out_m3s"] == pytest.approx(float(q[port["cell"]]))
    # the crop edge is never a terminal: every exit port belongs to a river whose real mouth
    # lies outside the crop
    for port in cr["ports"]:
        if port["kind"] == "crop_exit":
            mouth = hg.rivers[port["river"]]["mouth_cell"]
            c, rr = mouth % lay.width, mouth // lay.width
            inside = 12 <= c < 28 and 4 <= rr < 18
            assert not inside or hg.reaches[port["parent_reach"]]["next_reach"] >= 0


# -- T24: MFD shares for hillslopes, not rivers ---------------------------------------------
def test_t24_mfd_fractions_are_normalised_and_not_drawn():
    from hexworld.hydrography.geometry import _nbr_table
    from hexworld.hydrography.mfd import mfd_fractions

    lay, hg, q = _synth()
    hx, hy = lay.centers()
    w = mfd_fractions(hg.z, _nbr_table(lay), hg.receiver, hx, hy)
    n = hg.receiver.size
    real = hg.receiver != np.arange(n)
    assert np.all(w >= 0)
    assert np.allclose(w[real].sum(axis=1), 1.0)
    assert np.allclose(w[~real].sum(axis=1), 0.0)
    nbr = _nbr_table(lay)
    j = np.where(nbr >= 0, nbr, 0)
    assert np.all((w == 0) | (hg.z[j] < hg.z[:, None]) | (j == hg.receiver[:, None]))
    assert (np.count_nonzero(w, axis=1) > 1).any()  # it really spreads on slopes
    # the map draws reaches only: one line per reach, none from the MFD weights
    lines = sum(1 for r in hg.reaches if r.get("xs") is not None)
    assert lines == len(hg.reaches)


# -- T46: no crossing without a node -----------------------------------------------------------
def test_t46_crossing_without_node_is_rejected_and_falls_back():
    from hexworld.hydrography.lod import find_crossings

    seg = np.array(
        [
            [0.0, 0.0, 2.0, 2.0, 0],
            [0.0, 2.0, 2.0, 0.0, 1],  # X: a crossing
            [5.0, 5.0, 6.0, 5.0, 2],
            [6.0, 5.0, 7.0, 6.0, 3],
        ]
    )  # shared vertex: fine
    assert find_crossings(seg, 1.0) == [(0, 1)]
    lay, hg, q = _synth()
    rep = hg.quality["geometry_validation"]
    assert rep["crossings"] == 0 or rep["raw_fallback_reaches"] > 0
    from hexworld.hydrography.lod import _segments

    assert find_crossings(_segments(hg), 0.5 * lay.spacing_km) == []


# -- T51: levels of detail with fixed anchors --------------------------------------------------
def test_t51_lod_keeps_anchors_error_bound_and_every_river():
    from hexworld.hydrography.lod import max_deviation, simplify

    t = np.linspace(0, 10, 200)
    xs, ys = t, np.sin(t)
    for tol in (0.01, 0.1, 0.5):
        k = simplify(xs, ys, tol)
        assert k[0] == 0 and k[-1] == t.size - 1
        assert max_deviation(xs, ys, k) <= tol + 1e-12
    lay, hg, q = _synth()
    for rec in hg.reaches:
        lod = rec["lod"]
        assert len(lod) == 3
        prev = len(rec["xs"])
        for _tol, lx, ly in lod:
            assert (lx[0], ly[0]) == (rec["xs"][0], rec["ys"][0])
            assert (lx[-1], ly[-1]) == (rec["xs"][-1], rec["ys"][-1])
            assert len(lx) <= prev
            prev = len(lx)


# -- T70: split and rejoin ------------------------------------------------------------------------
def test_t70_split_rejoin_does_not_duplicate_water_or_heads():
    from hexworld.hydrography.dag import dag_flow

    # two heads join, split around an island and rejoin
    edges = [("h1", "c"), ("h2", "c"), ("c", "a"), ("c", "b"), ("a", "d"), ("b", "d"),
             ("d", "m")]  # fmt: skip
    local = {"h1": 3.0, "h2": 7.0, "c": 0.0, "a": 0.0, "b": 0.0, "d": 0.0, "m": 0.0}
    qn, qe, shreve, strahler, minor = dag_flow(edges, local, {"c": {"a": 0.7, "b": 0.3}})
    assert qe[("c", "a")] + qe[("c", "b")] == pytest.approx(10.0)
    assert qn["d"] == pytest.approx(10.0) and qn["m"] == pytest.approx(10.0)  # not 20
    assert shreve["d"] == 2 and shreve["m"] == 2  # each head once
    assert strahler["c"] == 2 and strahler["d"] == 2  # the island does not raise the order
    assert minor == [("b", "d"), ("c", "b")]
    with pytest.raises(ValueError):
        dag_flow(edges, local, {"c": {"a": 0.7, "b": 0.4}})


# -- T71 / T72: meanders only where resolvable, canyons straight --------------------------------
def test_t71_t72_meanders_stay_in_their_hexes_canyons_stay_straight():
    from hexworld.hydrography import geometry as geo

    # 1 km hexes: a 300 m wide alluvial river has an 3.3 km meander wavelength (resolvable)
    lay, hg, q = _synth(spacing=1.0, w=60, h=30)
    rec = max(hg.reaches, key=lambda r: r["cells"])
    r = rec["id"]
    base_x, base_y = rec["xs"].copy(), rec["ys"].copy()
    rec.update(form="meandering_alluvial", width_m=300.0)
    geo._meanders(hg, lay, r, rec)
    assert rec["planform"] == "meandering"
    col, row = lay.world_to_offset(rec["xs"], rec["ys"])
    cells = set((np.asarray(row) * lay.width + np.asarray(col)).tolist())
    allowed = set(hg.reach_cells_of(r).tolist()) | {int(hg.receiver[rec["last_cell"]])}
    if rec["next_reach"] >= 0:
        allowed.add(int(hg.reach_cells_of(rec["next_reach"])[0]))
    assert cells <= allowed  # never across a divide
    assert (rec["xs"][0], rec["ys"][0]) == (base_x[0], base_y[0])
    assert (rec["xs"][-1], rec["ys"][-1]) == (base_x[-1], base_y[-1])
    # a canyon reach keeps its corridor line (no sine wave)
    rec2 = hg.reaches[(r + 1) % len(hg.reaches)]
    bx = rec2["xs"].copy()
    rec2.update(form="straight_confined", width_m=300.0)
    geo._meanders(hg, lay, rec2["id"], rec2)
    assert rec2["planform"] == "confined" and np.array_equal(rec2["xs"], bx)
    # on a 20 km grid the same river is unresolved and stays the illustrative path
    lay3, hg3, _q = _synth()
    rec3 = max(hg3.reaches, key=lambda r: r["cells"])
    x3 = rec3["xs"].copy()
    rec3.update(form="meandering_alluvial", width_m=300.0)
    geo._meanders(hg3, lay3, rec3["id"], rec3)
    assert rec3["planform"] == "unresolved" and np.array_equal(rec3["xs"], x3)


# -- T75 / T78 / T84 on a generated world ---------------------------------------------------------
def test_t75_t78_t84_on_a_world(hist_project, tmp_path):
    from hexworld.hydrography import get_hydrography
    from hexworld.hydrography.contracts import check_contracts

    hg = get_hydrography(hist_project)
    for r in hg.rivers:
        d = r.get("delta")
        if d and d["branches"]:
            tot = d["main_effective_area_km2"] + sum(b["effective_area_km2"] for b in d["branches"])
            assert tot == pytest.approx(d["union_area_km2"])
            assert d["union_area_km2"] == pytest.approx(hg.reaches[r["trunk"][-1]]["area_km2"])
    rep = check_contracts(hist_project, hg)
    assert [c["id"] for c in rep] == sorted((c["id"] for c in rep), key=lambda s: int(s[1:]))
    assert len(rep) == 26
    fails = [c for c in rep if c["status"] == "fail"]
    assert not fails, fails
    assert hg.quality["provenance"].startswith("built")
    # a legacy save (no network version) is viewable and rebuilt explicitly from saved fields
    from hexworld import io as hio
    from hexworld.views import _vectors_hydrology

    out = tmp_path / "w"
    hio.save_project(hist_project, out)
    doc_path = next(out.rglob("hydrology.json"))
    import json

    doc = json.loads(doc_path.read_text(encoding="utf-8"))
    assert doc["hydrography_version"]
    doc.pop("hydrography_version")
    doc_path.write_text(json.dumps(doc), encoding="utf-8")
    # as written by an older version: its manifest carries the hash of that file
    man = json.loads((out / "manifest.json").read_text(encoding="utf-8"))
    name = doc_path.relative_to(out).as_posix()
    man["file_hashes"][name] = hio._file_hash(doc_path)
    (out / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    p2 = hio.load_project(out)
    hg2 = get_hydrography(p2)
    assert hg2.quality["provenance"].startswith("legacy save")
    assert np.array_equal(p2.hydro.layers["river_mask"], hist_project.hydro.layers["river_mask"])
    legacy = _vectors_hydrology(p2, "rivers", {"legacy_rivers"})
    assert legacy and legacy[0].label == "legacy_rivers"
    assert [r["key"] for r in hg2.rivers] == [r["key"] for r in hg.rivers]


# -- T54: logical width and hit test at DPR 1 and 2 ---------------------------------------------
def test_t54_hit_test_and_drawing_agree_at_dpr_2(hist_project):
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtCore import QPointF
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    from hexworld import views
    from hexworld.gui.map_view import MapView
    from hexworld.hydrography import get_hydrography

    _app = QApplication.instance() or QApplication([])
    hg = get_hydrography(hist_project)
    mv = MapView()
    mv.resize(600, 400)
    mv.set_project(hist_project)
    spec = views.VIEWS["hydrology"]
    mv.set_view("hydrology", spec.default_mode(), {"rivers", "small_rivers"})
    trunk = max(hg.rivers, key=lambda r: r["q_m3s"])
    k = trunk["trunk"][len(trunk["trunk"]) // 2]
    xs, ys = hg.reaches[k]["xs"], hg.reaches[k]["ys"]
    mx, my = float(xs[len(xs) // 2]), float(ys[len(ys) // 2])
    mv.center_on(mx, my, hg.spacing_km / 30.0)
    sx, sy = mv.to_screen(mx, my)
    hit = mv.river_at(QPointF(sx, sy))
    assert hit is not None and hit[0] == k
    found = []
    for dpr in (1, 2):
        img = QImage(600 * dpr, 400 * dpr, QImage.Format.Format_RGB32)
        img.setDevicePixelRatio(dpr)
        img.fill(0)
        mv.render(img)
        # the line is drawn where the (logical) hit test finds it, at both ratios
        hits = 0
        for dx in range(-3, 4):
            for dy in range(-3, 4):
                c = img.pixelColor(int((sx + dx) * dpr), int((sy + dy) * dpr))
                if c.blue() > c.red() + 40 and c.blue() > 120:
                    hits += 1
        found.append(hits)
    assert found[0] > 0 and found[1] > 0
    mv.deleteLater()
