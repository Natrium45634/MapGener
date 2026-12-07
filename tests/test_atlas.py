"""Natural atlas 1.0: the §5.1 numbers of the TZ and one small world (registry, partition,
read-only, search, top-K, passport, export, minerals refresh, map tab)."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from hexworld.atlas import metrics as M


def test_section_5_1_numbers():  # A24-A30, A34, A36, A37, A39, A64
    # A25: weighted areas
    a = np.full(1200, 541.266)
    assert M.area_of(a) == pytest.approx(649_519.2)
    f = np.ones(1200)
    f[:100] = 0.4
    assert M.area_of(a, f) == pytest.approx(617_043.24)
    # A26: parent mean from (mean, area); an unknown child is coverage, not zero
    assert M.parent_mean([5, 10, 20], [100e3, 200e3, 300e3])[0] == pytest.approx(14.1667, abs=1e-4)
    mean, cov = M.parent_mean([5, None, 20], [100e3, 200e3, 300e3])
    assert mean == pytest.approx(16.25) and cov == pytest.approx(2 / 3)
    assert M.parent_mean([None], [100.0]) == (None, 0.0)
    # A27: weighted CDF quantile, not the mean of child medians
    assert M.weighted_quantile([1, 2, 3, 100], [1, 1, 1, 7], 0.5) == 100
    # A28 / A29: volumes and a local gain, never a sum of cross-sections
    assert M.depth_volume_km3(800, 50_000) == pytest.approx(40.0)
    assert M.discharge_volume_km3_yr(500) == pytest.approx(15.768)
    assert M.local_inflow(400, 500) == 100
    # A30: contained mass and the mass-ratio grade
    cont, grade = M.contained_mass([(1000, 0.02), (9000, 0.005)])
    assert cont == pytest.approx(65.0) and grade == pytest.approx(0.0065)
    # A34: SOC stock
    assert M.stock_mt(10, 100) == pytest.approx(1.0)
    # A24: overlap bounds, never .4 x .6 as exact
    lo, hi = M.overlap_bounds([0.4], [0.6])
    assert (lo[0], hi[0]) == (0.0, 0.4)
    # A36 / A37 / A64
    d, r = M.circular_mean_deg([359, 1])
    assert min(d, 360 - d) < 1e-6 and r == pytest.approx(math.cos(math.radians(1)))
    assert M.poisson_probability(0.02, 50) == pytest.approx(0.6321, abs=1e-4)
    h, eff = M.shannon([0.25] * 4)
    assert h == pytest.approx(math.log(4)) and eff == pytest.approx(4.0)
    # A39: NaN -> invalid status, null in strict JSON
    from hexworld.atlas.export import dumps

    v = M.value(float("nan"), "m")
    assert v["status"] == "invalid"
    assert json.loads(dumps({"x": v, "y": np.float32("inf")}))["y"] is None
    assert M.value(None, "m")["status"] == "unknown"


@pytest.fixture(scope="module")
def atlas(small_project):
    from hexworld.atlas import ensure_atlas
    from hexworld.atlas.build import primary_hashes

    before = primary_hashes(small_project)
    a = ensure_atlas(small_project)
    assert primary_hashes(small_project) == before  # A57
    return a


def test_registry_partition_and_validation(atlas, small_project):  # A10, A14, A16-A17, A57
    from hexworld.atlas import build_atlas
    from hexworld.atlas.summary import domains
    from hexworld.atlas.validate import validate

    a = atlas
    assert a.manifest["read_only_ok"] and not a.manifest["duplicate_ids"]
    assert a.manifest["crs"]["id"] == "local-planar-km"  # A22: never a fake EPSG:4326
    assert "epsg" not in a.manifest["crs"]
    ids = [f.fid for f in a.features]
    assert len(ids) == len(set(ids))
    # every scheme is a partition (one label per hex), land schemes inside the land domain
    for s, lab in a.schemes.items():
        assert lab.shape == (a.shape[0] * a.shape[1],), s
    dm = domains(a)
    assert abs(dm["closure_km2"]["value"]) < 1e-3 * dm["window_total_km2"]["value"]
    issues = validate(a, small_project)
    assert not [i for i in issues if i["severity"] == "HARD_ERROR"], issues
    # A14: same inputs -> the same ids and relation order
    b = build_atlas(small_project, wonders=True)
    assert [f.fid for f in b.features] == ids
    assert [(r["a"], r["rel"], r["b"]) for r in b.relations] == [
        (r["a"], r["rel"], r["b"]) for r in a.relations
    ]
    # A16: an injected parent cycle is a hard error
    g = [f for f in a.features if f.parent is not None]
    if g:
        f = g[0]
        old = a.features[f.parent].parent
        a.features[f.parent].parent = f.idx
        a.__dict__.pop("_issues", None)
        try:
            bad = validate(a, small_project)
            assert any(i["id"].startswith("ATL-CYCLE") and i["severity"] == "HARD_ERROR"
                       for i in bad)  # fmt: skip
        finally:
            a.features[f.parent].parent = old
            a.__dict__.pop("_issues", None)


def test_search_topk_passport_compare(atlas, small_project):  # A40, A41, A48, A50, A66
    from hexworld.atlas.passport import get_passport, passport_text
    from hexworld.atlas.search import compare, search
    from hexworld.atlas.summary import top_k, world_summary

    a = atlas
    named = next(f for f in a.features if f.named and f.kind == "river")
    word = named.name.split()[-1]
    for q in (word, word.upper(), word[:4], named.fid):
        hits = search(a, q)["results"]
        assert named.fid in [h["feature_id"] for h in hits[:10]], q
    latin = next((al for al in named.aliases if al and al.isascii()), None)
    if latin:
        assert named.fid in [h["feature_id"] for h in search(a, latin.lower())["results"][:10]]
    # A41: a missing value is excluded unless asked for
    flt = [("length_km", ">=", 0.0)]
    n_known = search(a, "", kinds=["river", "lake"], filters=flt, page_size=10_000)["total"]
    n_all = search(a, "", kinds=["river", "lake"], filters=flt, include_unknown=True,
                   page_size=10_000)["total"]  # fmt: skip
    assert n_known < n_all
    # A50: top-K bookkeeping
    rivers = [f for f in a.features if f.kind == "river"]
    t = top_k(rivers, lambda f: (f.metrics.get("length_km") or {}).get("value"), k=3)
    assert t["listed"] + t["omitted"] == t["total"] and t["listed"] >= min(3, t["total"])
    s = world_summary(a, project=small_project)
    assert s["features"]["river"]["total"] == len(rivers)
    # passports of every kind, plain text without NaN
    for kind in sorted({f.kind for f in a.features}):
        f = next(x for x in a.features if x.kind == kind)
        txt = passport_text(get_passport(a, f.fid, project=small_project))
        assert f.name in txt and "nan" not in txt.lower().replace("nanos", "")
    # A48: comparison rows keep one unit per row
    polys = [f for f in a.features if f.kind in ("gm_g2",)][:2]
    if len(polys) == 2:
        c = compare(a, [p.fid for p in polys])
        assert all(len(r["values"]) == 2 for r in c["rows"])


def test_export_and_minerals_refresh(atlas, small_project, tmp_path):  # A39, A51, A54, A68
    from hexworld.atlas import get_atlas
    from hexworld.atlas.export import export

    res = export(atlas, tmp_path / "brief", profile="brief", project=small_project)
    js = json.loads((tmp_path / "brief" / "atlas_summary.json").read_text(encoding="utf-8"))
    assert js["schema_version"] == "natural-atlas/1.0"
    man = json.loads((tmp_path / "brief" / "atlas_manifest.json").read_text(encoding="utf-8"))
    assert set(res["files"]) >= {"atlas_summary.json", "atlas_summary.md"}
    assert all(len(v["sha256"]) == 64 for v in man["files"])
    res = export(atlas, tmp_path / "an", profile="analysis", project=small_project,
                 discovery_view="survey")  # fmt: skip
    ids = {f.fid for f in atlas.features}
    for line in (tmp_path / "an" / "atlas_features.jsonl").read_text(encoding="utf-8").splitlines():
        rec = json.loads(line)  # strict JSON, every parent resolved (A51)
        assert rec.get("parent") in (None, *ids)
        if rec["kind"] == "mineral_system":  # A68: the survey view hides undiscovered ones
            assert rec.get("discovery_state") in ("known", "discovered", None)
    # A54: a new mineral revision refreshes only the resources (same core objects)
    core = [f.fid for f in atlas.features if f.family != "minerals"]
    import copy

    mn = small_project.minerals
    old = mn.plan
    try:
        mn.plan = copy.copy(old)  # a new revision object of the same plan
        b = get_atlas(small_project)
        assert b is atlas and b.manifest.get("minerals_refreshed")
        assert [f.fid for f in b.features if f.family != "minerals"] == core
    finally:
        mn.plan = old
        get_atlas(small_project)


def test_map_tab_and_panel(atlas, small_project):  # A42 (lookup), ATL-08 base panel
    from hexworld import views
    from hexworld.atlas import panel_rows

    img = views.render_view_image(small_project, "natural_atlas", "g2", None, px_per_hex=2.0)
    assert img.ndim == 3 and img.shape[2] == 3
    lab = atlas.schemes["landmass"]
    c = int(np.flatnonzero(lab >= 0)[0])
    col, row = c % atlas.shape[1], c // atlas.shape[1]
    rows = dict(panel_rows(small_project, col, row))
    assert atlas.features[lab[c]].fid in rows["Природный атлас"]
    st, en = atlas.outline(int(lab[c]))
    assert len(st) == len(en) > 0
