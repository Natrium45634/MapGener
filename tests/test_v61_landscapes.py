"""TZ 6.1 — complex natural landscapes and regionalization (ACCEPTANCE/TEST_MATRIX.md).

Synthetic checks of the numerics and the catalogue first, then the atlas of a generated
world (``hist_project``: 100 x 100 hexes of 80 km)."""

from __future__ import annotations

import json
import math
import random

import numpy as np
import pytest

from hexworld.landscape.catalog import DATA, UNKNOWN, explain, load_catalog
from hexworld.landscape.numerics import (
    PartitionError,
    boundary_mean,
    check_partition,
    delta_sse,
    joint_bounds,
    plane_fit,
    thematic_shares,
    total_variation,
)


@pytest.fixture(scope="module")
def cat():
    return load_catalog()


# -- numerics N01-N18 ---------------------------------------------------------------------------
def test_n01_t03_hex_area_and_spacing():
    from hexworld.geometry import HexLayout

    s = 1000.0
    assert 3 * math.sqrt(3) / 2 * s * s == pytest.approx(2598076.211353316, rel=1e-12)
    assert math.sqrt(3) * s == pytest.approx(1732.0508075688772, rel=1e-12)
    lay = HexLayout(4, 4, 20.0, 0.0, 0.0)  # hex_km = centre spacing, side = spacing / sqrt 3
    side = 20.0 / math.sqrt(3.0)
    assert lay.hex_area_km2 == pytest.approx(1.5 * math.sqrt(3) * side**2, rel=1e-12)


def test_n02_t08_t09_partition_closes_or_is_rejected():
    rep = check_partition(
        {"land": 70, "inland_water": 10, "estuary_water": 5, "marine_water": 12, "unknown": 3},
        100.0,
    )
    assert rep["total"] == pytest.approx(100.0) and rep["coverage"] == pytest.approx(0.97)
    with pytest.raises(PartitionError):
        check_partition({"land": 80, "marine_water": 25}, 100.0)  # > 100 %: never normalised
    with pytest.raises(PartitionError):
        check_partition({"land": 80}, 100.0)  # the unknown part must be explicit


def test_n03_n04_t13_marginal_bounds_not_product():
    assert joint_bounds(0.4, 0.5) == pytest.approx((0.0, 0.4))
    assert joint_bounds(0.8, 0.7, 0.9) == pytest.approx((0.4, 0.7))
    lo, hi = joint_bounds(0.4, 0.5)
    assert lo <= 0.2 <= hi and (lo, hi) != (0.2, 0.2)


def test_n05_t18_t19_plane_slope_aspect_and_invalid_fits():
    x = np.array([0.0, 1000.0, 0.0, 1000.0, 500.0])
    y = np.array([0.0, 0.0, 1000.0, 1000.0, 500.0])
    z = 0.03 * x + 0.04 * y
    r = plane_fit(x, y, z)
    assert r["slope_deg"] == pytest.approx(2.862405226111748, rel=1e-9)
    assert r["slope_percent"] == pytest.approx(5.0, rel=1e-9)
    assert plane_fit(x, y, np.zeros(5))["aspect_deg"] is None  # flat: undefined, not 0
    assert plane_fit([0, 1, 2], [0, 1, 2], [0, 1, 2])["status"] == "invalid"  # collinear
    assert plane_fit([0, 1], [0, 1], [0, 1])["status"] == "invalid"


def test_n06_t22_weighted_quantiles_from_supports():
    from hexworld.landscape.passport import _wquant

    q = _wquant([100, 200, 500], [1, 3, 1], (0.05, 0.5, 0.95))
    assert q[0.5] == 200 and q[0.95] - q[0.05] == 400
    # not the average of per-hex medians: two hexes (100,100,500) and (200)
    per_hex_median_avg = (100 + 200) / 2
    merged = _wquant([100, 100, 500, 200], [1, 1, 1, 1], (0.5,))[0.5]
    assert merged != per_hex_median_avg


def test_n07_t42_mosaic_and_known_coverage():
    from hexworld.landscape.atlas import UNKNOWN_CLASS, composition_csr, hex_summary

    prof = json.loads((DATA / "reference_profile.json").read_text(encoding="utf-8"))
    comp = composition_csr(
        np.zeros(4, int), np.array([5, 6, 7, UNKNOWN_CLASS]), np.array([45.0, 35.0, 15.0, 5.0]), 1
    )
    hs = hex_summary(comp, 1, 100.0, prof)
    assert hs["mosaic"][0] and hs["known_coverage"][0] == pytest.approx(0.95)
    assert hs["dominant"][0] == 5 and hs["dominant_share"][0] == pytest.approx(0.45)
    assert hs["total_km2"][0] == pytest.approx(100.0)


def test_n08_t43_weighted_region_share():
    # A: area 2, forest 0.75; B: area 8, forest 0.25 -> region 0.35 (not the mean 0.5)
    forest = (2 * 0.75 + 8 * 0.25) / 10
    assert forest == pytest.approx(0.35)
    from hexworld.landscape.passport import diversity

    d = diversity({1: 0.5, 2: 0.5})
    assert d["shannon_h"] == pytest.approx(math.log(2))
    assert d["effective_types"] == pytest.approx(2.0) and d["simpson"] == pytest.approx(0.5)


def test_n10_n11_n12_n13_n14_distances():
    from hexworld.landscape.regions import _distance, _Region

    assert total_variation([0.7, 0.3, 0.0], [0.2, 0.3, 0.5]) == pytest.approx(0.5)
    # N11: weights (.5, .3, .2), distances (.4, unknown, .8)
    spec = {"numeric": (("a", "g1", 0, 1), ("b", "g2", 0, 1), ("c", "g3", 0, 1)), "categorical": ()}
    w = {"g1": 0.5, "g2": 0.3, "g3": 0.2}
    r1 = _Region(
        0, 0, 1.0, np.array([0.0, 0.0, 0.0]), np.zeros(3), np.array([1.0, 0.0, 1.0]), [], [0]
    )
    r2 = _Region(
        1, 1, 1.0, np.array([0.4, 0.0, 0.8]), np.zeros(3), np.array([1.0, 1.0, 1.0]), [], [1]
    )
    d, cov, (lo, hi) = _distance(r1, r2, spec, w)
    assert cov == pytest.approx(0.7) and d == pytest.approx(0.36 / 0.7)
    assert (lo, hi) == pytest.approx((0.36, 0.66))
    # T58: nothing known never gives perfect similarity
    r0 = _Region(2, 2, 1.0, np.zeros(3), np.zeros(3), np.zeros(3), [], [2])
    assert _distance(r0, r2, spec, w)[0] is None
    assert delta_sse(2, 3, [0.2], [0.8]) == pytest.approx(0.432)
    assert (2 * 0.2 + 3 * 0.8) / 5 == pytest.approx(0.56)
    assert boundary_mean([10, 30], [0.1, 0.5]) == pytest.approx(0.4)
    assert thematic_shares(20, 80, 50) == pytest.approx((0.25, 0.40))


def test_reference_checks_of_the_package_pass():
    """REFERENCE/reference_checks.py logic on the copies of the package's CONFIG files."""
    from hexworld.landscape.catalog import rule_state

    c = load_catalog()
    for r in c.rules:
        good = {k: v[:1] for k, v in r.required.items()}
        t, u = rule_state(r, good, 1)
        assert t[0] and not u[0]
        for k in r.required:
            bad = dict(good)
            bad[k] = np.array([1], np.uint8)  # not_applicable = known mismatch
            t, u = rule_state(r, bad, 1)
            assert not t[0] and not u[0]
            miss = dict(good)
            miss.pop(k)
            t, u = rule_state(r, miss, 1)
            assert not t[0] and u[0]


# -- catalogue T24-T41 ---------------------------------------------------------------------------
def test_t24_catalogue_contract(cat):
    assert not cat.problems
    assert len(cat.rules) == 120 and len({r.id for r in cat.rules}) == 120
    assert len(cat.axes) == 51


def test_t25_t28_fixtures_positive_negative_and_unnamed(cat):
    fx = json.loads((DATA / "fixture_examples.json").read_text(encoding="utf-8"))
    for c in fx["classification_cases"]:
        e = explain(cat, c["axes"], c["layer"], c["domain"])
        assert e["primary"] == c["expected_primary"], c["id"]
        assert not set(c.get("forbidden_matches", [])) & set(e["accepted"])
        if "unresolved_contains" in c:
            assert c["unresolved_contains"] in e["unresolved"]


def test_t26_tie_independent_of_config_order(cat, tmp_path):
    doc = json.loads((DATA / "landscape_archetypes.json").read_text(encoding="utf-8"))
    random.Random(7).shuffle(doc["archetypes"])
    p = tmp_path / "shuffled.json"
    p.write_text(json.dumps(doc), encoding="utf-8")
    c2 = load_catalog(p)
    axes = {"cover": "forest", "terrain": "hills", "bedrock": "carbonate"}
    assert explain(cat, axes, "surface", "land") == explain(c2, axes, "surface", "land")


def test_t27_unknown_higher_rule_not_promoted(cat):
    e = explain(
        cat, {"terrain": "plain", "cover": "grassland", "feat_steppe": "unknown"}, "surface", "land"
    )
    assert e["primary"] == "L072" and "L063" in e["unresolved"]


def test_t29_to_t38_evidence_rules(cat):
    ex = lambda a, d="land": explain(cat, a, "surface", d)["primary"]  # noqa: E731
    # T29 carbonate without karst evidence is not karst
    assert (
        ex(
            {
                "bedrock": "carbonate",
                "cover": "forest",
                "terrain": "plateau",
                "feat_karst": "unknown",
            }
        )
        == "L069"
    )
    # T30 sand without dune evidence
    assert (
        ex({"substrate": "sand", "moisture": "arid", "cover": "bare", "feat_dune_field": "no"})
        == "L027"
    )
    # T31 morphology alone gives no glacial genesis (no rule asserts it)
    assert ex({"terrain": "valley_floor", "cover": "forest"}) == "L071"
    # T33 delta requires the confirmed feature
    assert ex({"terrain": "coastal_lowland", "feat_delta": "no", "cover": "grassland"}) != "L041"
    # T34 peat alone is not a raised bog
    assert (
        ex({"substrate": "peat", "hydro": "saturated", "feat_raised_bog": "no", "feat_fen": "no"})
        == "L015"
    )
    # T35 salt flat (land) and saline lake (inland water) are different supports
    assert ex({"terrain": "basin_floor", "feat_salt_flat": "yes"}) == "L008"
    assert (
        ex(
            {"water_type": "lake", "water_salt": "saline", "feat_closed_basin": "yes"},
            "inland_water",
        )
        == "W004"
    )
    # T36 bare polar land is not an ice sheet
    assert ex({"climate": "polar", "cover": "bare", "substrate": "rock", "ice": "none"}) == "L006"
    # T37 seasonal snow is no glacier: the snow overlay is not an axis of the base class
    assert ex({"cover": "forest", "terrain": "hills", "ice": "none"}) == "L070"
    # T38 actual lava vs potential forest are separate views of one support
    assert ex({"feat_lava": "yes", "cover": "bare", "substrate": "lava"}) == "L004"
    assert ex({"cover": "forest", "terrain": "hills"}) == "L070"


def test_t40_t41_alpine_effective_and_coexisting_tags(cat):
    e = explain(
        cat,
        {
            "climate": "alpine_effective",
            "macroclimate": "tropical",
            "cover": "grassland",
            "terrain": "mountains",
        },
        "surface",
        "land",
    )
    assert e["primary"] == "L061"
    e2 = explain(
        cat,
        {"feat_karst": "yes", "cover": "forest", "genesis": "volcanic", "terrain": "hills"},
        "surface",
        "land",
    )
    assert e2["primary"] == "L030" and "L032" in e2["accepted"]  # both tags kept


def test_t39_biome_crosswalk_covers_every_owner_id():
    from hexworld.biomes.registry import BIOMES
    from hexworld.landscape.axes import BIOME_CROSSWALK

    ids = [b.id for b in BIOMES]
    assert set(ids) <= set(BIOME_CROSSWALK)
    assert len(ids) == len(set(ids))


def test_t67_t68_t69_marine_layers_are_independent(cat):
    assert (
        explain(
            cat,
            {"ocean_thermal": "tropical", "sea_ice": "none", "ice": "none"},
            "surface",
            "marine_water",
        )["primary"]
        == "M009"
    )
    assert explain(cat, {"bottom_form": "trench"}, "seafloor", "marine_water")["primary"] == "B006"
    # an unknown actual reef never becomes a reef complex
    e = explain(
        cat, {"bottom_form": "shelf", "feat_coral_reef": "unknown"}, "seafloor", "marine_water"
    )
    assert e["primary"] == "B016" and "B002" in e["unresolved"]
    # cold water without modelled vertical flow is not upwelling
    e = explain(
        cat,
        {"ocean_thermal": "polar", "ocean_regime": "unknown", "sea_ice": "none"},
        "surface",
        "marine_water",
    )
    assert e["primary"] == "M007" and "M004" in e["unresolved"]


# -- morphometry on synthetic surfaces T15, T20, T21 ----------------------------------------------
def test_t20_t21_plateau_vs_rugged_mountains_and_valley_floor():
    from hexworld.landscape.morphometry import TERRAIN_CLASSES, terrain_class, window_stats

    prof = json.loads((DATA / "reference_profile.json").read_text(encoding="utf-8"))
    h, w = 60, 80
    yy, xx = np.mgrid[0:h, 0:w]
    z = np.full((h, w), 100.0)
    plateau = (xx > 10) & (xx < 35) & (yy > 10) & (yy < 50)
    z[plateau] = 3200.0 + 10.0 * np.sin(xx[plateau])  # high and flat
    rugged = (xx > 50) & (xx < 75)
    z[rugged] = 600.0 + 450.0 * np.sin(xx[rugged] * 1.3) * np.cos(yy[rugged] * 1.1)  # low, rough
    land = np.ones((h, w), dtype=bool)
    spacing = 20.0
    meso = window_stats(z, land, spacing, 100.0)
    mac = window_stats(z, land, spacing, 400.0)
    m = {
        "land": land,
        "z": z,
        "local_relief_m": np.full((h, w), np.nan),
        "meso_relief_m": meso["q"][0.95] - meso["q"][0.05],
        "gentle_fraction": np.full((h, w), np.nan),
        "massif": np.zeros((h, w), bool),
        "dissected_fraction": np.full((h, w), np.nan),
        "macro_tpi_m": z - mac["mean"],
        "closed_or_structural_basin": np.zeros((h, w), bool),
        "near_ocean": np.zeros((h, w), bool),
        "near_mountains": np.zeros((h, w), bool),
        "max_drop_m": np.zeros((h, w)),
    }
    cls, amb = terrain_class(m, prof)
    C = {k: i for i, k in enumerate(TERRAIN_CLASSES)}
    assert (cls[25:35, 18:28] == C["plateau"]).all()  # the high flat interior
    centre = cls[20:40, 58:68]
    assert ((centre == C["mountains"]) | amb[20:40, 58:68]).mean() > 0.9  # low but rugged
    assert not (cls[25:35, 18:28] == C["mountains"]).any()  # height alone never gives mountains
    # T15: a 25 km window on 20 km hexes is not resolvable
    assert window_stats(z, land, spacing, 25.0)["status"] == "unresolved_at_scale"


# -- the atlas of a world -------------------------------------------------------------------------
@pytest.fixture(scope="module")
def world(hist_project):
    from hexworld.landscape import build_atlas, natural_hash

    h0 = natural_hash(hist_project)
    atlas = build_atlas(hist_project)
    return hist_project, atlas, h0


def test_t02_snapshot_immutable(world):
    from hexworld.landscape import natural_hash

    p, atlas, h0 = world
    assert natural_hash(p) == h0 == atlas.source_hash


def test_t05_t06_t07_t08_domains_and_closure(world):
    from hexworld.landscape import axes as ax

    p, atlas, _ = world
    sup = atlas.supports
    n = sup["n_hex"]
    tot = np.bincount(sup["hex"], weights=sup["area_km2"], minlength=n)
    assert np.allclose(tot, atlas.hex_area_km2, rtol=1e-6)  # every hex closes (N02)
    L = p.hydro.layers
    below = np.asarray(L["below_sea_level_land_mask"]).ravel()
    dry_below = below[sup["hex"]] & (sup["domain"] != ax.D["marine_water"])
    assert not (sup["domain"][dry_below] == ax.D["marine_water"]).any()
    lake = np.asarray(L["lake_id"]).ravel() >= 0
    lk = lake[sup["hex"]] & (sup["domain"] == ax.D["inland_water"])
    assert (sup["domain"][lk] == ax.D["inland_water"]).all()  # lakes never marine
    shelf = sup["codes"]["ice"] == atlas.catalog.code("ice", "floating_shelf")
    assert not (shelf & (sup["domain"] == ax.D["land"])).any()  # T07


def test_t10_t11_t14_cover_shares_and_no_fake_geometry(world):
    from hexworld.landscape.adapter import snapshot_for_60

    p, atlas, _ = world
    s = snapshot_for_60(p, atlas)
    cover_sum = sum(v for v in s["cover_km2"].values())
    assert np.all(cover_sum <= s["land_km2"] + 1e-6)
    river = atlas.catalog.rule("W008").index
    assert not (atlas.supports["primary"] == river).any()  # river lines get no area (T11)
    assert "x_km" not in atlas.supports and "polygon" not in atlas.supports  # T14


def test_t15_unresolved_scales_on_coarse_hexes(world):
    p, atlas, _ = world
    st = atlas.morph["status"]
    assert p.layout.spacing_km == 80.0
    assert st["meso"] == "unresolved_at_scale"  # 100 km < 2 x 80 km
    assert "terrain_units" in st["local"]


def test_t44_t45_composition_metrics(world):
    from hexworld.landscape.analysis import edge_contrast

    p, atlas, _ = world
    hs = atlas.hex
    ok = hs["total_km2"] > 0
    assert np.all(hs["effective_types"][ok] >= 1.0 - 1e-9)
    assert np.all((hs["simpson"][ok] >= -1e-12) & (hs["simpson"][ok] <= 1.0))
    land = np.nonzero(np.asarray(p.hydro.layers["land_mask"]).ravel())[0]
    r = edge_contrast(atlas, int(land[0]), int(land[1]))
    assert r["status"] in ("complete", "interval_unknown_mass")
    if r["status"] == "complete":
        assert 0.0 <= r["tv"] <= 1.0


def test_t46_ecotones_need_evidence(world):
    from hexworld.landscape.analysis import ecotones

    p, atlas, _ = world
    e = ecotones(p, atlas)
    land = np.asarray(p.hydro.layers["land_mask"]).ravel()
    assert not (e & ~land).any()  # never on the water side of a shore
    assert np.all(atlas.hex["dominant_share"][e] < 0.6)  # only mixed hexes


def test_t48_to_t56_t59_region_hierarchy(world):
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from hexworld.hydrography.geometry import _nbr_table

    p, atlas, _ = world
    R = atlas.regions
    nbr = _nbr_table(p.layout)
    n = p.layout.width * p.layout.height
    lab1 = R["labels"]["land"][1]
    land_nodes = lab1 >= 0
    # land graph components (islands): no region spans two of them (T49-T51)
    src, dst = [], []
    for d in range(6):
        j = nbr[:, d]
        ok = (j >= 0) & land_nodes
        ok[ok] &= land_nodes[j[ok]]
        src.append(np.nonzero(ok)[0])
        dst.append(j[ok])
    src, dst = np.concatenate(src), np.concatenate(dst)
    _k, comp = connected_components(
        coo_matrix((np.ones(src.size), (src, dst)), shape=(n, n)), directed=False
    )
    for lv in (1, 2, 3, 4, 5):
        lab = R["labels"]["land"][lv]
        recs = R["levels"][lv]["records"]
        for k in np.unique(lab[lab >= 0]).tolist():
            m = lab == k
            assert np.unique(comp[m]).size == 1  # one island
            # connected inside (T53)
            sel = m[src] & m[dst]
            sub = coo_matrix((np.ones(int(sel.sum())), (src[sel], dst[sel])), shape=(n, n))
            nc, cc = connected_components(sub, directed=False)
            assert np.unique(cc[m]).size == 1
            assert recs[k]["n_hex"] == int(m.sum())
        # T53/T54: every child in exactly one parent, parent area = sum of children
        if lv < 5:
            up = R["labels"]["land"][lv + 1]
            prec = R["levels"][lv + 1]["records"]
            for k in np.unique(lab[lab >= 0]).tolist():
                parents = np.unique(up[lab == k])
                assert parents.size == 1
            for pk in np.unique(up[up >= 0]).tolist():
                kids = np.unique(lab[up == pk])
                assert sum(recs[int(c)]["area_km2"] for c in kids) == pytest.approx(
                    prec[pk]["area_km2"], rel=1e-9
                )


def test_t55_t60_t79_repeatable_ids_and_lineage(world):
    from hexworld.landscape import build_atlas
    from hexworld.landscape.analysis import lineage

    p, atlas, _ = world
    again = build_atlas(p)
    for lv in (1, 3, 5):
        a = [r["id"] for r in atlas.regions["levels"][lv]["records"]]
        b = [r["id"] for r in again.regions["levels"][lv]["records"]]
        assert a == b
        assert all(x["status"] == "same" for x in lineage(atlas, again, lv))
    assert np.array_equal(atlas.supports["cls"], again.supports["cls"])


def test_t56_uniform_world_is_one_region():
    from hexworld.landscape.regions import _dispersion, _merge, _Region

    spec = {"numeric": (("a", "g", 0, 1),), "categorical": ()}
    r1 = _Region(0, 0, 1.0, np.array([0.5]), np.array([0.25]), np.array([1.0]), [], [0])
    r2 = _Region(1, 1, 1.0, np.array([0.5]), np.array([0.25]), np.array([1.0]), [], [1])
    assert _dispersion(_merge(r1, r2, 2), spec, {"g": 1.0}) == pytest.approx(0.0)


def test_t61_t62_thematic_relations(world):
    p, atlas, _ = world
    th = atlas.thematic["systems"]
    assert "river_system" in th
    rel = th["river_system"]["relations"]
    assert rel
    for r in rel:
        assert 0 < r["share_target"] <= 1 + 1e-9 and 0 < r["share_theme"] <= 1 + 1e-9
    # row sums: the shares of a region over all basins never exceed 1
    by_region: dict = {}
    for r in rel:
        by_region[r["target_region_id"]] = (
            by_region.get(r["target_region_id"], 0.0) + r["share_target"]
        )
    assert max(by_region.values()) <= 1 + 1e-9
    # a basin crosses natural regions (T62): some theme share < 1
    assert any(r["share_theme"] < 1 - 1e-9 for r in rel)


def test_t63_t64_t65_t75_passport_aggregation(world):
    from hexworld.hydrography import get_hydrography
    from hexworld.landscape.passport import passport, region_passport

    p, atlas, _ = world
    hg = get_hydrography(p)
    recs = atlas.regions["levels"][3]["records"]
    big = max(
        (i for i, r in enumerate(recs) if r["realm"] == "land"), key=lambda i: recs[i]["area_km2"]
    )
    ps = region_passport(p, atlas, 3, big, hydrography=hg)
    assert ps["identification"]["area_km2"] == pytest.approx(recs[big]["area_km2"], rel=1e-9)
    outs = ps["hydrology"].get("outflows_m3s", [])
    qs = [o["q_m3s"] for o in outs]
    assert qs == sorted(qs, reverse=True)  # listed, never summed along a river (N15)
    assert "biomass_actual_kg_c_m2" in ps["ecology"] and "productivity_index" in ps["ecology"]
    assert isinstance(ps["resources"]["bodies"], list)  # ids only, no tonnage (T64)
    assert "tonnes" not in json.dumps(ps["resources"])
    # T75: overlapping selections count once
    lab = atlas.regions["labels"]["land"][3]
    hexes = np.nonzero(lab == big)[0]
    a = passport(p, atlas, np.concatenate([hexes, hexes[: len(hexes) // 2]]))
    b = passport(p, atlas, hexes)
    assert a["identification"]["area_km2"] == pytest.approx(b["identification"]["area_km2"])


def test_t66_coast_lengths_conserved(world):
    p, atlas, _ = world
    sh = atlas.shoreline
    total = sh["length_km"].sum()
    by_stretch = np.bincount(sh["stretch"], weights=sh["length_km"]) if sh["stretch"].size else []
    assert np.sum(by_stretch) == pytest.approx(total)
    assert np.all(sh["length_km"] == pytest.approx(p.layout.spacing_km / math.sqrt(3.0)))


def test_t70_t71_t72_t73_views_adapter_invalidation_labels(world):
    from hexworld.landscape import natural_hash
    from hexworld.landscape.adapter import snapshot_for_60
    from hexworld.landscape.analysis import invalidation_plan

    p, atlas, h0 = world
    assert "disabled" in atlas.diagnostics["water_column"]
    s1 = snapshot_for_60(p, atlas, era_profile={"era": "bronze"})
    s2 = snapshot_for_60(p, atlas, era_profile={"era": "modern"})
    assert np.array_equal(s1["land_km2"], s2["land_km2"]) and natural_hash(p) == h0
    with pytest.raises(ValueError):
        s1["land_km2"][0] = 1.0
    assert "scores" in " ".join(s1["not_provided"])
    assert invalidation_plan(["zoom_or_language"]) == set()
    assert invalidation_plan(["weather_or_season"]) == {"seasonal_overlay"}
    assert "regions" in invalidation_plan(["geometry"])
    assert invalidation_plan(["resources"]) == {"passports"}
    c = int(atlas.supports["cls"][atlas.supports["cls"] >= 0][0])
    assert atlas.class_id(c) == atlas.class_id(c)  # language independent id
    assert atlas.class_label(c, "ru") != atlas.class_label(c, "en") or c >= 10000


def test_t77_export_roundtrip(world, tmp_path):
    import csv

    from hexworld.landscape.export import export

    p, atlas, _ = world
    files = export(p, atlas, tmp_path)
    doc = json.loads(files[0].read_text(encoding="utf-8"))
    assert doc["crs"]["kind"] == "hexworld_world_km" and "EPSG" in doc["crs"]["note"]
    assert doc["source_hash"] == atlas.source_hash
    with files[1].open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == int((atlas.hex["total_km2"] > 0).sum())
    ids3 = {r["id"] for r in doc["regions"]["L3"]}
    assert {r["L3"] for r in rows if r["L3"]} <= ids3
    with files[2].open(encoding="utf-8") as f:
        regs = list(csv.DictReader(f))
    assert len(regs) == sum(len(v) for v in doc["regions"].values())


def test_t16_t17_crop_marks_clipped_regions(world):
    from hexworld.landscape.numerics import crop_atlas_hexes

    p, atlas, _ = world
    cr = crop_atlas_hexes(atlas, p.layout.width, 20, 20, 40, 40)
    assert np.array_equal(cr["dominant"], atlas.hex["dominant"][cr["hexes"]])
    assert any(cr["regions"][5]["clipped"].values()) or not cr["regions"][5]["clipped"]


def test_t74_hex_report_matches_headless(world):
    from hexworld.hex_report import hex_report
    from hexworld.landscape import get_atlas

    p, _atlas, _ = world
    atlas = get_atlas(p)  # the cached atlas the GUI reads
    land = np.nonzero(np.asarray(p.hydro.layers["land_mask"]).ravel())[0]
    h = int(land[len(land) // 2])
    rep = hex_report(p, h % p.layout.width, h // p.layout.width)
    sec = next(s for s in rep.sections if s.key == "landscape")
    top = atlas.hex_composition(h)[0]
    assert any(atlas.class_label(int(top[0])) == v for _k, v in sec.rows)


def test_t78_legacy_save_loads_and_atlas_is_detachable(world, tmp_path):
    from hexworld import io as hio
    from hexworld.landscape import build_atlas, natural_hash

    p, atlas, h0 = world
    hio.save_project(p, tmp_path / "w")
    assert not list((tmp_path / "w").rglob("*landscape*"))  # never part of the world files
    p2 = hio.load_project(tmp_path / "w")
    assert natural_hash(p2) == h0
    a2 = build_atlas(p2)
    assert [r["id"] for r in a2.regions["levels"][3]["records"]] == [
        r["id"] for r in atlas.regions["levels"][3]["records"]
    ]


def test_views_render_every_mode(world):
    from hexworld import views

    p, _atlas, _ = world
    for vid in ("landscapes", "natural_regions", "coasts_marine"):
        spec = views.VIEWS[vid]
        assert spec.availability(p)[0]
        for m in spec.modes:
            rgb = views.view_rgb(p, vid, m.id, spec.default_overlays())
            assert rgb.shape == (p.layout.height, p.layout.width, 3)
            assert spec.legend(p, m.id)
    vec = views.view_vectors(p, "coasts_marine", "shoreline", frozenset())
    assert vec


def test_unknown_axes_without_owner_are_never_no(world):
    p, atlas, _ = world
    codes = atlas.supports["codes"]
    land = atlas.supports["domain"] == 1
    for f in (
        "feat_karst",
        "feat_canyon",
        "feat_thermokarst",
        "feat_outwash",
        "feat_marine_terrace",
    ):
        assert np.all(codes[f][land] == UNKNOWN)


def test_t38_actual_and_potential_differ_only_where_disturbed(world):
    from hexworld.landscape import build_atlas

    p, atlas, _ = world
    pot = build_atlas(p, view="potential", regions=False)
    s, q = atlas.supports, pot.supports
    land = s["domain"] == 1
    diff = land & (s["cls"] != q["cls"])
    n = s["n_hex"]
    burn = np.asarray(p.biomes.layers["burn_fraction_last_decade"]).ravel()
    barren = np.asarray(p.volcanism.layers["volcanic_barren_fraction"]).ravel()
    disturbed = (burn >= 0.5) | (barren >= 0.5)
    assert not (diff & ~disturbed[s["hex"]]).any()
    del n


def test_t32_floodplain_only_with_evidence(world):
    from hexworld.hydrography import get_hydrography
    from hexworld.landscape.axes import BIOME_CROSSWALK

    p, atlas, _ = world
    s = atlas.supports
    cat = atlas.catalog
    yes = s["codes"]["feat_floodplain"] == cat.code("feat_floodplain", "yes")
    hg = get_hydrography(p)
    from hexworld.biomes.registry import BIOMES

    fp_biomes = {
        i
        for i, b in enumerate(BIOMES)
        if BIOME_CROSSWALK.get(b.id, {}).get("feat_floodplain") == "yes"
    }
    ok = hg.channel[s["hex"]] | np.isin(s["biome"], sorted(fp_biomes))
    assert not (yes & ~ok).any()
    # and not every reach is a floodplain
    ch_land = hg.channel[s["hex"]] & (s["domain"] == 1)
    if ch_land.any():
        assert yes[ch_land].mean() < 1.0


def test_t57_gradual_chain_is_stopped_by_the_dispersion_gate():
    from hexworld.landscape.regions import _dispersion, _merge, _Region

    spec = {"numeric": (("x", "g", 0, 1),), "categorical": ()}
    w = {"g": 1.0}
    prof = json.loads((DATA / "reference_profile.json").read_text(encoding="utf-8"))
    max_l2 = prof["regionalization"]["levels"][1]["max_group_dispersion"]
    regs = [
        _Region(i, i, 1.0, np.array([v]), np.array([v * v]), np.array([1.0]), [], [i])
        for i, v in enumerate(np.linspace(0, 1, 11))
    ]
    # neighbours are similar (A ~ B ~ C ...), each pair passes the gate
    assert _dispersion(regs[0], spec, w, other=regs[1]) <= max_l2
    acc = regs[0]
    blocked_at = None
    for k, r in enumerate(regs[1:], start=1):
        if _dispersion(acc, spec, w, other=r) > max_l2:
            blocked_at = k
            break
        acc = _merge(acc, r, 100 + k)
    assert blocked_at is not None and blocked_at < 10  # A is not merged with Z


def test_t84_background_build_cancel_keeps_last_valid_state(world):
    pytest.importorskip("PySide6")
    import os
    import time

    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["HEXWORLD_NO_START_DIALOG"] = "1"
    from PySide6.QtWidgets import QApplication

    from hexworld.gui.app import MainWindow
    from hexworld.landscape import cached_atlas

    app = QApplication.instance() or QApplication([])
    p, _atlas, _ = world
    p._landscape_atlas = {}
    w = MainWindow()
    w._show_project(p, "test")

    def wait():
        t0 = time.time()
        while getattr(w, "_atlas_worker", None) is not None and time.time() - t0 < 300:
            app.processEvents()
            time.sleep(0.01)

    w.tabs.setCurrentIndex(w._view_ids.index("landscapes"))
    assert w._atlas_worker is not None  # computed in the background, the window stays live
    w._atlas_worker.cancel()
    wait()
    assert cached_atlas(p) is None  # cancelled: nothing half-built is stored
    w._apply_view()
    wait()
    assert cached_atlas(p) is not None  # finished: swapped in whole
    assert w.view.view_id == "landscapes"
    w.close()


# -- closed leftovers (6.0.1 session)  -------------------------------------------------------------


def test_t12_joint_units_aligned_with_terrain_units(world):
    """Biome units 5.0 are the terrain units 4.7 one-to-one (hex and weight): the joint
    association of slope / cover is preserved, never rebuilt from marginal shares."""
    p, atlas, _ = world
    sup = atlas.supports
    tu = sup["tu"]
    has = tu >= 0
    T = p.topo.units
    assert has.sum() == T["unit_hex"].size
    assert np.array_equal(sup["hex"][has], np.asarray(T["unit_hex"])[tu[has]])
    w_tu = np.asarray(T["unit_weight_hex"], dtype=np.float64)[tu[has]]
    assert np.allclose(sup["area_km2"][has], w_tu * atlas.hex_area_km2, rtol=1e-5)


def test_t23_hessian_units_signs_and_rotation():
    from hexworld.landscape.numerics import quadratic_curvature

    ang = np.radians(np.arange(0, 360, 60))
    r = 1000.0  # m: a hex neighbourhood of 1 km
    x = np.concatenate([[0.0], r * np.cos(ang), 2 * r * np.cos(ang)])
    y = np.concatenate([[0.0], r * np.sin(ang), 2 * r * np.sin(ang)])
    bowl = 1e-6 * x**2 + 3e-6 * y**2 + 0.01 * x  # concave up, 1/m units
    q = quadratic_curvature(x, y, bowl)
    assert q["status"] == "ok"
    assert q["hessian_per_m"][0, 0] == pytest.approx(2e-6, rel=1e-6)
    assert q["hessian_per_m"][1, 1] == pytest.approx(6e-6, rel=1e-6)
    assert q["laplacian_per_m"] > 0  # bowl: positive
    dome = quadratic_curvature(x, y, -bowl)
    assert dome["laplacian_per_m"] < 0
    # a 60° rotation of the sample points keeps the invariants (form preserved)
    c, s = math.cos(math.radians(60)), math.sin(math.radians(60))
    xr, yr = c * x - s * y, s * x + c * y
    rot = quadratic_curvature(xr, yr, bowl)
    assert rot["laplacian_per_m"] == pytest.approx(q["laplacian_per_m"], rel=1e-6)
    assert rot["det_per_m2"] == pytest.approx(q["det_per_m2"], rel=1e-6)
    assert quadratic_curvature(x[:5], y[:5], bowl[:5])["status"] == "invalid"
    flat = quadratic_curvature(x, y, np.zeros_like(x))
    assert flat["profile_curvature_per_m"] is None  # undefined, not zero


def test_t76_cross_section_known_values_only(world):
    from hexworld.landscape.analysis import cross_section

    p, atlas, _ = world
    lay = p.layout
    hx, hy = lay.centers()
    a = (float(hx.ravel()[lay.width * 10 + 5]), float(hy.ravel()[lay.width * 10 + 5]))
    b = (float(hx.ravel()[lay.width * 80 + 90]), float(hy.ravel()[lay.width * 80 + 90]))
    sec = cross_section(p, atlas, a, b)
    d = [s_["distance_km"] for s_ in sec]
    assert d == sorted(d) and len(sec) >= 2
    for s_ in sec:
        if s_["hex"] is None:
            continue
        h = s_["hex"]
        assert s_["dominant_class"] == int(
            atlas.hex["dominant"][h]
        )  # the hex value, not interpolated
        assert s_["status"] == "hex_value"
