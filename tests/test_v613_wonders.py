"""TZ 6.1.3: wonders of nature, records, rarity and toponymy (W- and N-series) against the
production functions: geometry on synthetic fixtures, the catalogue of a generated world,
the naming service and the name registry."""

from __future__ import annotations

import hashlib
import json
import unicodedata

import numpy as np
import pytest

from hexworld.toponymy import NameService, norm, quality
from hexworld.toponymy import registry as treg
from hexworld.toponymy.service import near
from hexworld.wonders import geom
from hexworld.wonders.catalog import (
    DISPLAY_RANK,
    MIN_PERCENTILE_N,
    build,
    rank_features,
    title,
    type_status,
    visible,
)

# -- geometry on synthetic fixtures ------------------------------------------------------------


def _strip(values):
    """A 1-row-high profile repeated on 3 rows; only the middle row is valid land."""
    w = len(values)
    z = np.tile(np.asarray(values, float), (3, 1)).ravel()
    valid = np.zeros((3, w), bool)
    valid[1] = True
    return z, valid.ravel(), geom.neighbours(w, 3), w


def test_n01_prominence_of_the_lower_peak_is_measured_at_its_key_col():
    z, valid, nb, w = _strip([100, 1000, 500, 800, 100])
    peaks, prom, col = geom.prominence(z, valid, nb)
    by = {int(p) % w: (pr, c) for p, pr, c in zip(peaks, prom, col, strict=True)}
    assert by[3][0] == pytest.approx(300.0)
    assert int(by[3][1]) % w == 2  # the key col is the saddle hex
    assert not np.isfinite(by[1][0])  # the highest peak is unbounded (datum chosen by caller)


def test_w02_a_flat_plateau_is_one_summit():
    z, valid, nb, w = _strip([100, 900, 900, 900, 100])
    peaks, _prom, _col = geom.prominence(z, valid, nb)
    assert len(peaks) == 1


def test_w03_prominence_does_not_depend_on_hex_order_of_equal_cols():
    a = geom.prominence(*_strip([0, 700, 200, 200, 600, 0])[:3])
    b = geom.prominence(*_strip([0, 600, 200, 200, 700, 0])[:3])
    assert sorted(np.nan_to_num(a[1]).tolist()) == sorted(np.nan_to_num(b[1]).tolist())


def test_w04_competition_rank_ties_and_direction():
    r = geom.competition_rank([10.0, 20.0, 20.0, 5.0, np.nan])
    assert r[:4].tolist() == [3.0, 1.0, 1.0, 4.0]
    assert np.isnan(r[4])
    asc = geom.competition_rank([10.0, 20.0, 5.0], descending=False)
    assert asc.tolist() == [2.0, 3.0, 1.0]


def test_n04_midrank_percentile():
    p = geom.midrank_percentile([1.0, 2.0, 2.0, 3.0])
    assert p.tolist() == pytest.approx([0.125, 0.5, 0.5, 0.875])


def _f(i, v, status="actual"):
    return {"id": f"t:{i}", "type": "t", "status": status, "metrics": {"m": v}}


def test_w29_w30_ties_share_rank_and_small_n_has_no_percentile():
    fs = [_f(0, 5.0), _f(1, 5.0), _f(2, 1.0), _f(3, 9.0, "potential")]
    rank_features(fs, "window")
    assert [f["ranks"]["m"]["rank"] for f in fs[:3]] == [1, 1, 3]
    assert all(f["ranks"]["m"]["percentile"] is None for f in fs[:3])
    assert fs[3]["ranks"] == {}  # potential features are never ranked
    big = [_f(i, float(i)) for i in range(MIN_PERCENTILE_N)]
    rank_features(big, "world")
    top = max(big, key=lambda f: f["metrics"]["m"])
    assert top["ranks"]["m"]["percentile"] == pytest.approx(1 - 0.5 / MIN_PERCENTILE_N)
    assert top["ranks"]["m"]["scope"] == "world"


def test_components_are_edge_connected_and_stable():
    nb = geom.neighbours(6, 4)
    m = np.zeros((4, 6), bool)
    m[0, 0] = m[0, 1] = True
    m[3, 5] = True
    lab = geom.components(m.ravel(), nb)
    assert lab[0] == lab[1] == 0 and lab[3 * 6 + 5] == 1
    assert [g.tolist() for g in geom.groups(lab)] == [[0, 1], [23]]


# -- the catalogue of a generated world ----------------------------------------------------------


def _digest(project) -> str:
    h = hashlib.sha256()
    for owner in ("hydro", "terrain"):
        layers = getattr(getattr(project, owner, None), "layers", None) or {}
        for k in sorted(layers):
            h.update(k.encode())
            h.update(np.ascontiguousarray(np.asarray(layers[k])).tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def cat(hist_project):
    d0 = _digest(hist_project)
    c = build(hist_project)
    assert _digest(hist_project) == d0  # W01: the catalogue is read-only
    return c


@pytest.fixture()
def fresh_registry(hist_project):
    old = getattr(hist_project, "toponymy", None)
    hist_project.toponymy = None
    hist_project._toponymy_undo = []
    treg._invalidate(hist_project)
    yield hist_project
    hist_project.toponymy = old
    hist_project._toponymy_undo = []
    treg._invalidate(hist_project)


def test_w01_catalogue_has_features_types_and_honest_statuses(cat):
    assert cat["features"]
    assert cat["scope"] == "window"  # a regional map never claims world records
    assert "EPSG" in cat["crs"]["note"]
    statuses = {v["status"] for v in cat["types"].values()}
    assert statuses <= {"detected", "none_found", "unknown", "blocked", "potential"}
    for v in cat["types"].values():
        if v["mode"] == "local":
            assert v["status"] == "blocked" and "calibration_required" in v["reason"]
    ids = [f["id"] for f in cat["features"]]
    assert len(ids) == len(set(ids))


def test_w06_every_record_metric_has_a_unit_and_a_scope(cat):
    for f in cat["features"]:
        for k, r in f["ranks"].items():
            assert k in f["units"], (f["id"], k)
            assert r["scope"] == cat["scope"]
            assert 1 <= r["rank"] <= r["of"]


def test_display_rule_marks_only_top_ranks_or_high_percentiles(cat):
    for f in cat["features"]:
        ok = [
            r
            for r in f["ranks"].values()
            if r["ties"] <= DISPLAY_RANK
            and (r["rank"] <= DISPLAY_RANK or (r["percentile"] or 0) >= 0.99)
        ]
        assert f["display"] == (f["status"] == "actual" and bool(ok)), f["id"]


def test_shared_record_is_not_outstanding():
    from hexworld.wonders.catalog import outstanding

    fs = [_f(i, 5.0) for i in range(10)] + [_f(10, 1.0)]
    rank_features(fs, "window")
    assert fs[0]["ranks"]["m"]["rank"] == 1 and fs[0]["ranks"]["m"]["ties"] == 10
    assert not outstanding(fs[0]["ranks"]["m"])
    solo = [_f(0, 9.0), _f(1, 5.0), _f(2, 5.0)]
    rank_features(solo, "window")
    assert outstanding(solo[0]["ranks"]["m"]) and outstanding(solo[1]["ranks"]["m"])


def test_w05_crop_summit_touching_the_edge_has_no_prominence(cat, hist_project):
    edge = [f for f in cat["features"] if "prominence_unknown_crop" in f["tags"]]
    for f in edge:
        assert f["metrics"]["prominence_m"] is None
        assert "prominence_m" not in f["ranks"]


def test_w26_rarity_has_explicit_denominator(cat):
    for t, r in cat["rarity"].items():
        assert r["denominator"] in ("land", "ocean"), t
        assert r["eligible_km2"] > 0
        if r["area_share"] is not None:
            assert 0 < r["area_share"] <= 1.0


def test_w31_potential_hidden_by_default_and_search_finds_hidden(cat):
    shown = visible(cat)
    assert all(f["status"] != "potential" for f in shown)
    named = next(f for f in cat["features"] if f.get("name") and not f["display"])
    assert named in visible(cat, only_display=True, query=named["name"])
    assert named not in visible(cat, only_display=True)


def test_w35_catalogue_and_names_are_deterministic(cat, hist_project):
    del hist_project._wonder_catalog
    again = build(hist_project)
    a = [(f["id"], f.get("name"), f["display"]) for f in cat["features"]]
    b = [(f["id"], f.get("name"), f["display"]) for f in again["features"]]
    assert a == b


def test_n05_generated_names_are_unique_and_titled(cat):
    q = cat["names"]["generated"]
    assert q["exact_duplicates"] == 0
    assert q["near_duplicate_share"] <= 0.02
    assert q["fallback_share"] <= 0.01
    for f in cat["features"]:
        assert title(f)


def test_legacy_names_kept_for_lakes_mountains_and_rivers(cat, hist_project):
    from hexworld.names import place_labels, ru
    from hexworld.wonders.catalog import LEGACY_LABEL

    legacy = {(lab.kind, lab.ref): lab.name for lab in place_labels(hist_project)}
    kept = 0
    for f in cat["features"]:
        kind = LEGACY_LABEL.get(f["type"])
        if kind and f["sources"]:
            ref = int(str(f["sources"][0]).rsplit(":", 1)[1])
            if (kind, ref) in legacy:
                assert f["name"] == ru(legacy[(kind, ref)]) and f["name_source"] == "legacy"
                kept += 1
        if f["type"] == "river_system" and f.get("name"):
            assert f["name_source"] in ("6.1.2", "manual")
    assert kept > 0


def test_type_status_without_detector_is_unknown_with_reason():
    st = type_status({}, None)
    assert all(v["status"] in ("unknown", "blocked") for v in st.values())
    assert all(v["reason"] for v in st.values())


# -- naming service -------------------------------------------------------------------------------


def _reqs(n=60, zone="land:0"):
    return [
        {
            "object_id": f"w:{i:03d}",
            "cls": "wonder",
            "zone": zone,
            "x_km": 37.0 * i,
            "y_km": 11.0 * (i % 7),
        }
        for i in range(n)
    ]


def test_w35_service_is_deterministic_and_seed_dependent():
    a = NameService("S1").allocate(_reqs())
    b = NameService("S1").allocate(_reqs())
    c = NameService("S2").allocate(_reqs())
    assert {k: v["name"] for k, v in a.items()} == {k: v["name"] for k, v in b.items()}
    assert {k: v["name"] for k, v in a.items()} != {k: v["name"] for k, v in c.items()}


def test_w36_name_seed_changes_only_names():
    a = NameService("S1", "").allocate(_reqs())
    b = NameService("S1", "other").allocate(_reqs())
    assert a.keys() == b.keys()
    assert sum(a[k]["name"] != b[k]["name"] for k in a) > len(a) // 2


def test_w37_names_do_not_depend_on_request_order():
    r = _reqs()
    a = NameService("S1").allocate(r)
    b = NameService("S1").allocate(list(reversed(r)))
    assert {k: v["name"] for k, v in a.items()} == {k: v["name"] for k, v in b.items()}


def test_w38_registry_names_are_reserved_and_kept():
    svc = NameService("S1")
    first = svc.allocate(_reqs(10))
    locked = {"w:000": dict(first["w:000"], manual=True)}
    second = NameService("S1").allocate(_reqs(10), locked)
    assert "w:000" not in second
    taken = norm(first["w:000"]["name"])
    assert all(norm(e["name"]) != taken for e in second.values())


def test_w39_normalisation_nfc_casefold_yo():
    decomposed = unicodedata.normalize("NFD", "Ёлкино")
    assert norm(decomposed) == norm("елкино") == norm("ЕЛКИНО")
    assert norm("Сан-Ремо") == norm("сан ремо")


def test_w40_near_duplicates():
    assert near(norm("Аларан"), norm("Аларон"))
    assert not near(norm("Аларан"), norm("Мелиор"))
    assert not near(norm("Ала"), norm("Але"))  # short names compared exactly


def test_w41_bounded_fallback_disambiguates():
    svc = NameService("S1")
    svc.max_retries = 1
    reqs = _reqs(400)
    out = svc.allocate(reqs)
    keys = [norm(e["name"]) for e in out.values()]
    assert len(keys) == len(set(keys))
    for e in out.values():
        assert e["attempts"] <= 1
        if e["fallback"]:
            assert "-" in e["name"]


def test_n06_quality_metrics_on_a_batch():
    out = NameService("Q").allocate(_reqs(300))
    q = quality(out.values())
    assert q["exact_duplicates"] == 0
    assert q["names"] == 300
    assert sum(q["profiles"].values()) == 300


def test_names_are_not_doubled_words():
    """Regression: the bounded fallback once produced «Флокфлок» (a doubled syllable)."""
    out = NameService("Z").allocate(_reqs(500))
    for e in out.values():
        n = norm(e["name"])
        assert len(n) >= 2
        h = len(n) // 2
        assert not (len(n) % 2 == 0 and len(n) >= 6 and n[:h] == n[h:]), n


def test_declared_child_takes_parent_root():
    r = _reqs(2)
    r[1]["root"] = "Мирана"
    r[1]["related_to"] = "w:000"
    out = NameService("S").allocate(r)
    assert out["w:001"]["name"] == "Мирана"
    assert out["w:001"]["related_to"] == "w:000"


# -- registry: rename, locks, undo, persistence ------------------------------------------------


def test_w44_w49_rename_locks_keeps_others_and_undo(fresh_registry, tmp_path):
    p = fresh_registry
    c0 = build(p)
    target = next(f for f in c0["features"] if f.get("name") and f["name_source"] == "generated")
    others = {f["id"]: f.get("name") for f in c0["features"] if f["id"] != target["id"]}
    old = target["name"]
    conflicts = treg.rename(p, target["id"], "Новоимя")
    assert conflicts == []
    c1 = build(p)
    t1 = next(f for f in c1["features"] if f["id"] == target["id"])
    assert t1["name"] == "Новоимя" and t1["name_source"] == "manual" and old in t1["aliases"]
    assert {f["id"]: f.get("name") for f in c1["features"] if f["id"] != target["id"]} == others
    # a conflicting manual name is allowed and reported
    other_id = next(i for i, n in others.items() if n)
    assert treg.rename(p, other_id, "Новоимя") == [target["id"]]
    assert treg.undo(p)
    assert treg.undo(p)
    c2 = build(p)
    t2 = next(f for f in c2["features"] if f["id"] == target["id"])
    assert t2["name"] == old


def test_regeneration_preview_keeps_manual_names(fresh_registry):
    from hexworld.wonders.catalog import name_requests
    from hexworld.wonders.detect import World

    p = fresh_registry
    c = build(p)
    world = World(p)
    assert name_requests(c["features"], world) == []  # all named after the first build
    reqs = name_requests(c["features"], world, regenerate=True)
    pick = reqs[0]["object_id"]
    treg.rename(p, pick, "Закреплённое")
    prev = treg.preview(p, reqs, "new-seed")
    assert prev and all(oid != pick for oid, _o, _n in prev)
    assert sum(o != n for _i, o, n in prev) > len(prev) // 2
    n = treg.apply(p, reqs, "new-seed")
    assert n == len(prev)
    assert treg.get(p)["entries"][pick]["name"] == "Закреплённое"
    assert treg.get(p)["name_seed"] == "new-seed"
    assert treg.undo(p)
    assert treg.get(p)["name_seed"] == ""


def test_registry_save_load_roundtrip(fresh_registry, tmp_path):
    p = fresh_registry
    assert treg.save(p, tmp_path) is None  # nothing to save, no file
    treg.rename(p, "summit:x", "Пик Тест")
    path = treg.save(p, tmp_path)
    assert path is not None and path.exists()
    p.toponymy = None
    treg.load(p, tmp_path)
    assert treg.get(p)["entries"]["summit:x"]["name"] == "Пик Тест"


def test_legacy_label_override(fresh_registry):
    from hexworld.names import place_labels

    p = fresh_registry
    labs = [lab for lab in place_labels(p) if lab.kind != "river"]
    if not labs:
        pytest.skip("no legacy labels in this world")
    lab = labs[0]
    treg.rename(p, f"label:{lab.kind}:{lab.ref}", "Переименовано")
    again = [x for x in place_labels(p) if x.kind == lab.kind and x.ref == lab.ref]
    assert again and again[0].name == "Переименовано"


def test_w48_export_files(cat, hist_project, tmp_path):
    from hexworld.wonders.export import export

    paths = export(hist_project, tmp_path)
    names = sorted(p.name for p in paths)
    assert names == ["toponymy_registry.json", "wonders.csv", "wonders.geojson", "wonders.json"]
    gj = json.loads((tmp_path / "wonders.geojson").read_text(encoding="utf-8"))
    assert len(gj["features"]) == len(cat["features"])
    assert "not EPSG:4326" in gj["crs_note"]
    for f in gj["features"][:50]:
        assert f["geometry"]["type"] in ("Point", "MultiPoint", "MultiPolygon")
    doc = json.loads((tmp_path / "wonders.json").read_text(encoding="utf-8"))
    assert set(doc["types"]) == set(cat["types"])


# -- map tab and dialog ---------------------------------------------------------------------------


def test_w50_map_tab_renders_without_recomputing(cat, hist_project):
    from hexworld.views import VIEWS

    spec = VIEWS["wonders"]
    ok, why = spec.availability(hist_project)
    assert ok, why
    first = build(hist_project)
    rgb = spec.render(hist_project, "all", spec.default_overlays())
    assert rgb.shape[:2] == (hist_project.layout.height, hist_project.layout.width)
    assert build(hist_project) is first  # cached, not rebuilt
    layers = spec.vectors(hist_project, "all", frozenset({"potential"}))
    assert layers and all(layer.kind == "points" for layer in layers)
    assert spec.legend(hist_project, "all")
    for m in spec.modes:
        spec.render(hist_project, m.id, frozenset())


def test_w51_dialog_lists_searches_and_shows_card(cat, hist_project):
    pytest.importorskip("PySide6")
    import os

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from hexworld.gui.wonders_dialog import WondersDialog, card_html

    _app = QApplication.instance() or QApplication([])
    dlg = WondersDialog(hist_project)
    assert dlg.table.rowCount() == len(visible(cat, only_display=True))
    got = []
    dlg.featureChosen.connect(got.append)
    dlg.table.selectRow(0)
    assert "Тип:" in dlg.card.toHtml()
    dlg._show()
    assert got and got[0] == dlg._rows[0]["id"]
    dlg.search.setText("zzzz-нет-такого")
    assert dlg.table.rowCount() == 0
    for f in cat["features"][:30]:
        assert f["id"] in card_html(f, cat)
    dlg.close()
