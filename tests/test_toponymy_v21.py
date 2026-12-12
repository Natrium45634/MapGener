"""Toponymy Engine 2.1: bilingual uniqueness, typed terms, morphology, budgets, evidence,
style packs, registry snapshots and atomicity (TZ 2.1 §13, T21-01..T21-20).

The world tests run on the shared small world of the suite; the rest use synthetic inputs."""

from __future__ import annotations

import copy
from collections import Counter

import pytest

from hexworld.toponymy.v2 import api, families, render, styles
from hexworld.toponymy.v2.data import terms
from hexworld.toponymy.v2.engine import (
    DENSITY,
    ENGINE_VERSION_21,
    ConfigError,
    Engine,
    NamingExhausted,
    normalise_config,
)
from hexworld.toponymy.v2.evidence import Percentiles, check
from hexworld.toponymy.v2.quality import loose

V21 = {"naming_engine": "v2.1"}
ALL_STYLES = ["realistic", "fantasy_classic", "elven", "dwarven", "orcish", "fantasy_mixed",
              "ancient_mythic", "dark_fantasy"]  # fmt: skip


@pytest.fixture()
def world(hist_project):
    old = getattr(hist_project, "toponymy", None)
    hist_project.toponymy = None
    api._invalidate(hist_project)
    yield hist_project
    hist_project.toponymy = old
    api._invalidate(hist_project)


def _own(recs):
    """Records that are names of their own (representations are aliases of another)."""
    return {f: r for f, r in recs.items() if r.get("source") != "representation"}


def _gen(world, **cfg):
    return api.generate(world, dict(V21, **cfg), preview=True)


# -- T21-01 / T21-02: uniqueness in both languages -----------------------------------------
def test_t21_01_no_ru_en_label_collisions_of_different_objects(world):
    recs = _gen(world)["registry"]["records"]
    own = _own(recs)
    for fld in (lambda r: r["display_names"]["ru"], lambda r: r["display_names"]["en"],
                lambda r: r["label_ru"]):  # fmt: skip
        keys = Counter(loose(fld(r)) for r in own.values())
        dup = [k for k, n in keys.items() if n > 1]
        assert not dup, dup
    for r in recs.values():  # a representation is explicit and points at a real record
        if r.get("source") == "representation":
            tgt = recs[r["representation_of"]]
            assert r["display_names"] == tgt["display_names"]
            assert r["feature_type"] == tgt["feature_type"] == "region"


def test_t21_01_en_index_rejects_a_ru_distinct_en_equal_name():
    eng = _tiny_engine()
    eng.en_keys[loose("Relir Mountains")] = "x"
    from hexworld.toponymy.v2.generator import Candidate

    c = Candidate(model="bare_root", words=[("r", "e", "l", "i", "r")])
    c.proper_ru, c.proper_en = "Релир", "Relir"
    ctx = eng.contexts[0]
    assert eng._hard21(c, ctx, {"ru": "горы Релир", "en": "Relir Mountains",
                                "label_ru": "горы Релир"}) == "exact_full_en"  # fmt: skip


def test_t21_02_normalisation_of_case_yo_and_dashes():
    assert loose("Ёрн-Тал") == loose("ерн тал") == loose("ЕРНТАЛ")
    assert loose("Relir  Mountains") == loose("relir-mountains")


# -- T21-03: typed dictionary and morphology ------------------------------------------------
def test_t21_03_every_region_term_has_a_specific_head():
    t = terms()
    for k, e in t["region_terms"].items():
        assert e["en"] and e["en"] != "Region", k
    assert t["region_terms"]["ледниковый щит"]["en"] == "Ice Sheet"
    assert t["region_terms"]["горная система"]["en"] != t["region_terms"]["горы"]["en"]


def test_t21_03_world_names_have_type_terms_and_no_tautology(world):
    recs = _own(_gen(world)["registry"]["records"])
    T = terms()
    for r in recs.values():
        en = r["display_names"]["en"]
        assert not en.endswith(" Region"), en
        if r["feature_type"] == "region":
            assert "District" not in en or r.get("term_unknown"), en
        term = T["types"].get(r["feature_type"]) or {}
        bad = set(term.get("tautology", ())) | set(term.get("conflict", ()))
        if r["origin_model"] == "translated_descriptor":
            assert not bad & set(r["semantic_ids"]), (r["display_names"], r["semantic_ids"])


def test_t21_03_labels_carry_the_term_once(world):
    """«пуст. пуст. Виярара»: a label that already starts with the short term keeps one."""
    for st in ("realistic", "orcish"):
        recs = _own(_gen(world, style_id=st)["registry"]["records"])
        for r in recs.values():
            w = str(r.get("label_ru") or "").lower().split()
            assert not (len(w) > 1 and w[0] == w[1]), r["label_ru"]
            assert not (len(w) > 2 and w[0].endswith(".") and w[0] == w[2]), r["label_ru"]


def test_t21_03_directional_morphology_forms():
    from hexworld.toponymy.v2.generator import Job

    eng = _tiny_engine()
    ctx = dict(eng.contexts[0], feature_type="region", term="возвышенность", term_gender="f",
               term_en="Upland", term_compound=False)  # fmt: skip
    prof = next(iter(eng.profiles.values()))
    job = Job(ctx, prof, eng.lexicons[prof.id], eng.gen_of(ctx), eng, None)
    rec = {"proper_ru": "Релир", "proper_en": "Relir", "words": [list("relir")], "sep": ""}
    c = job._directional_region(("a", rec), "west", None, {"predicate": "relation:bearing"})
    assert c.phrase_ru == "Западно-Релирская возвышенность"
    assert c.phrase_en == "West Relir Upland"
    ctx2 = dict(ctx, term="возвышенная равнина", term_compound=True)
    job2 = Job(ctx2, prof, eng.lexicons[prof.id], eng.gen_of(ctx2), eng, None)
    c2 = job2._directional_region(("a", dict(rec, proper_ru="Шово", proper_en="Shovo")),
                                  "south", None, {})  # fmt: skip
    assert c2.phrase_ru.startswith("Южная возвышенная равнина ")
    assert render.adjective_ru("Вералет", "n") == "Вералетское"


# -- T21-04 / T21-05: derived budgets and tributaries ---------------------------------------
def test_t21_04_derived_budget_on_the_transitive_root(world):
    res = _gen(world)
    eng = res["engine"]
    per_prov, per_world, _share = DENSITY["balanced"]
    recs = _own(res["registry"]["records"])
    by_root = Counter()
    by_root_prov = Counter()
    for r in recs.values():
        if r.get("relation_class") == "optional":
            root = r["derived_root_feature_id"] or r["derived_from_feature_id"]
            by_root[root] += 1
            by_root_prov[(root, eng.cell_prov(eng.ctx_by_id[r["feature_id"]]))] += 1
        if r["feature_type"] == "basin" and r.get("derived_from_feature_id"):
            assert r["relation_type"] == "basin_of" and r["relation_class"] == "group"
    assert all(n <= per_world for n in by_root.values()), by_root
    assert all(n <= per_prov for n in by_root_prov.values()), by_root_prov


def test_t21_05_small_tributaries_capped(world):
    recs = _own(_gen(world)["registry"]["records"])
    tr = [r for r in recs.values() if r["feature_type"] == "tributary"]
    small = [r for r in tr if r["origin_model"] == "directional_pair" and "small" in
             r["semantic_ids"]]  # fmt: skip
    assert len(small) <= int(0.10 * len(tr))


def test_t21_06_no_two_letter_large_names(world):
    recs = _own(_gen(world)["registry"]["records"])
    for r in recs.values():
        if r["feature_type"] in ("continent", "ocean", "sea", "mountain_system", "river") and \
                r["words"] and not r["derived_from_feature_id"]:  # fmt: skip
            assert sum(len(w) for w in r["words"]) > 2 or len(loose(r["proper_ru"])) > 2


# -- T21-07: evidence ----------------------------------------------------------------------
def _ctx(ft, **m):
    return {"feature_id": "f", "feature_type": ft, "metrics": m, "_v21": True}


def test_t21_07_tephra_and_volcanic_fixtures():
    pct = Percentiles([])
    assert check("tephra", _ctx("island", tephra_frac=None), pct) is None  # unknown, not 0
    assert check("tephra", _ctx("island", tephra_frac=0.049), pct) is None
    ev = check("tephra", _ctx("island", tephra_frac=0.051), pct)
    assert ev and ev["field"] == "tephra_frac"
    assert check("tephra", _ctx("ocean", tephra_frac=0.9), pct) is None  # water: symbolic only
    assert check("volcanic", _ctx("sea", volcanoes=5), pct) is None
    assert check("volcanic", _ctx("island", volcanoes=1), pct)
    v2ctx = {"feature_id": "f", "feature_type": "sea", "metrics": {"volcanoes": 5}}
    assert check("volcanic", v2ctx, pct)  # Toponymy 2.0 records stay readable as they were


def test_t21_07_no_verified_meaning_without_evidence(world):
    recs = _own(_gen(world)["registry"]["records"])
    for r in recs.values():
        if r["origin_status"] == "verified_feature":
            assert r["evidence_records"], r["display_names"]
            for e in r["evidence_records"]:
                assert e["result"] and e["source_field"] and e["rule_version"] == "evidence/2"
        assert not ({"ash"} & set(r["semantic_ids"]) and r["feature_type"] in
                    ("ocean", "sea", "lake"))  # fmt: skip


# -- T21-08 / T21-09 / T21-10: style packs and modes ----------------------------------------
def test_t21_08_eight_packs_registered_and_valid():
    ids = [s["style_id"] for s in styles.list_styles()]
    assert ids == ALL_STYLES
    for sid in ids:
        md = styles.metadata(sid)
        assert md["origin"].startswith("Original procedural data")
        if md["kind"] == "pure":
            assert len(md["families"]) >= 3
    mix = styles.metadata("fantasy_mixed")["components"]
    assert mix == {"fantasy_classic": 0.40, "elven": 0.25, "dwarven": 0.20, "orcish": 0.15}


@pytest.mark.parametrize("style", ALL_STYLES)
def test_t21_08_every_pack_names_the_world(world, style):
    res = _gen(world, style_id=style)
    recs = res["registry"]["records"]
    assert recs and not res["engine"].unresolved
    allowed = set(styles.get(style).get("components") or {style})
    for r in _own(recs).values():
        assert r["style_id"] in allowed
        assert r["engine_version"] == ENGINE_VERSION_21
        assert r["display_names"]["ru"] and r["display_names"]["en"]


def test_t21_09_packs_sound_different(world):
    """Letter bigram profiles of independent proper names differ more between packs than
    the same pack under another name seed (a smoke check; the full study is §9.4)."""

    def grams(style, seed):
        recs = _own(_gen(world, style_id=style, name_seed=seed)["registry"]["records"])
        c = Counter()
        for r in recs.values():
            if r["words"] and not r["derived_from_feature_id"]:
                w = loose(r["proper_ru"])
                c.update(w[i : i + 2] for i in range(len(w) - 1))
        return c

    def dist(a, b):
        ka = set(a) | set(b)
        ta, tb = sum(a.values()) or 1, sum(b.values()) or 1
        return sum(abs(a[k] / ta - b[k] / tb) for k in ka) / 2

    e1, e2, d1 = grams("elven", "s1"), grams("elven", "s2"), grams("dwarven", "s1")
    assert dist(e1, d1) > dist(e1, e2)


def test_t21_09_mixed_families_follow_weights():
    w = {"fantasy_classic": 0.40, "elven": 0.25, "dwarven": 0.20, "orcish": 0.15}
    q = families.apportion(8, w)
    assert sum(q.values()) == 8 and all(v >= 1 for v in q.values())
    assert q["fantasy_classic"] == max(q.values())
    assert families.apportion(2, w) == {"fantasy_classic": 1, "elven": 1, "dwarven": 0,
                                        "orcish": 0}  # fmt: skip


@pytest.mark.parametrize("mode", ["regional_hybrid", "global_mixed", "continental",
                                  "single_family"])  # fmt: skip
def test_t21_10_spatial_modes(world, mode):
    res = _gen(world, naming_mode=mode, style_id="fantasy_mixed" if mode != "single_family"
               else "elven")  # fmt: skip
    assert not res["engine"].unresolved
    fams = {p["family_id"] for p in res["registry"]["profiles"]}
    if mode == "single_family":
        assert len(fams) == 1


# -- T21-12 / T21-14 / T21-15: registry, determinism, old worlds ----------------------------
def test_t21_14_determinism_and_seed_roles(world):
    a = _gen(world, name_seed="n1")["registry"]
    b = _gen(world, name_seed="n1")["registry"]
    assert a["records"] == b["records"]
    c = _gen(world, name_seed="n2")["registry"]  # same language geography, other names
    assert a["provinces"] == c["provinces"]
    assert [p["archetype"] for p in a["profiles"]] == [p["archetype"] for p in c["profiles"]]
    d = _gen(world, name_seed="n1", language_seed="L2")["registry"]
    assert d["language_seed"] == "L2" and a["language_seed"] != "L2"
    assert [p["archetype"] for p in a["profiles"]] != [p["archetype"] for p in d["profiles"]] or a[
        "provinces"
    ] != d["provinces"]


def test_t21_15_v2_snapshot_kept_and_switchable(world):
    v2 = api.generate(world)["registry"]
    snap = copy.deepcopy(v2["records"])
    api.generate(world, dict(V21, style_id="dwarven"))
    tp = world.toponymy
    assert tp["v2"]["records"] == snap and not tp["v2"]["active"]
    assert tp["v2_1"]["active"] and tp["active_engine"] == "v2.1"
    assert api.registry(world) is tp["v2_1"]
    api.set_active(world, True, engine="v2")
    assert api.registry(world)["records"] == snap
    assert not world.toponymy["v2_1"]["active"]


def test_t21_12_locks_and_user_names_survive_a_style_change(world):
    reg = api.generate(world)["registry"]
    fid = sorted(reg["records"])[0]
    api.rename(world, fid, "Моя Земля")
    r21 = api.generate(world, dict(V21, style_id="orcish"))["registry"]
    assert r21["records"][fid]["display_names"]["ru"] == "Моя Земля"
    other = sorted(f for f in r21["records"] if f != fid and r21["records"][f].get("source")
                   != "representation")[0]  # fmt: skip
    api.lock(world, other)
    locked = api.registry(world)["records"][other]["display_names"]
    api.generate(world, dict(V21, style_id="elven"), scope="all_unlocked")
    assert api.registry(world)["records"][other]["display_names"] == locked


# -- T21-16 / T21-20: exhaustion is an explicit refusal, nothing committed -------------------
def test_t21_16_t21_20_exhaustion_refuses_without_commit(world, monkeypatch):
    api.generate(world, V21)
    before = copy.deepcopy(world.toponymy)
    monkeypatch.setattr(Engine, "hard_reason", lambda self, c, ctx, p: "near")
    with pytest.raises(NamingExhausted) as e:
        api.generate(world, dict(V21, style_id="elven"), scope="all_unlocked")
    assert e.value.unresolved
    assert world.toponymy == before


# -- T21-19: invalid configurations ---------------------------------------------------------
@pytest.mark.parametrize("cfg", [
    {"naming_engine": "v2", "style_id": "elven"},
    {"naming_engine": "v2.1", "style_id": "klingon"},
    {"naming_engine": "v2.1", "style_id": "_base"},
    {"naming_engine": "v2.1", "style_id": "elven", "style_pack_version": "9.9.9"},
    {"naming_engine": "v2.1", "style_id": "elven", "mixture_weights": {"elven": 1}},
    {"naming_engine": "v2.1", "style_id": "fantasy_mixed", "mixture_weights": {"elven": -1}},
    {"naming_engine": "v2.1", "style_id": "fantasy_mixed", "mixture_weights": {"x": 1}},
    {"naming_engine": "v2.1", "style_id": "fantasy_mixed",
     "mixture_weights": {"fantasy_classic": 0, "elven": 0, "dwarven": 0, "orcish": 0}},
    {"naming_engine": "v2.1", "style_id": "fantasy_mixed", "naming_mode": "single_family"},
    {"naming_engine": "v2.1", "style_intensity": 2},
    {"naming_engine": "v2.1", "relation_density": "dense"},
    {"naming_engine": "v3"},
])  # fmt: skip
def test_t21_19_invalid_configs_are_rejected(cfg):
    with pytest.raises(ConfigError):
        normalise_config(cfg)


def test_t21_19_valid_mixed_single_family_and_alias():
    c = normalise_config({"naming_engine": "v2.1", "style_id": "fantasy_mixed",
                          "distribution": "single_family",
                          "mixture_weights": {"fantasy_classic": 0, "elven": 1, "dwarven": 0,
                                              "orcish": 0}})  # fmt: skip
    assert c["naming_mode"] == "single_family"


def test_t21_19_broken_pack_inheritance_is_diagnosed():
    raw = {"a": {"style_id": "a", "extends": "b"}, "b": {"style_id": "b", "extends": "a"}}
    with pytest.raises(styles.StyleError):
        styles._resolve("a", raw)
    with pytest.raises(styles.StyleError):
        styles.get("no_such_style")


def test_v2_configs_hash_as_before():
    from hexworld.toponymy.v2.engine import config_hash

    a = normalise_config({"naming_engine": "v2"})
    assert config_hash(a) == config_hash({k: v for k, v in a.items()})
    b = normalise_config(V21)
    assert config_hash(b) != config_hash(dict(b, style_id="elven"))


# -- helpers --------------------------------------------------------------------------------
def _tiny_engine():
    ctxs = [{"feature_id": f"t{i}", "feature_type": "lake", "stable_priority": (6, -i, f"t{i}"),
             "metrics": {"area_km2": 10.0 + i}} for i in range(3)]  # fmt: skip
    return Engine(ctxs, "seed", dict(V21))


# -- stage 3: settings, world code, API, CLI (TZ 2.1 §10) ------------------------------------
def test_t21_11_settings_schema_has_the_names_tab():
    from hexworld import settings_schema as ss

    paths = {p.path for p in ss.PARAMS if p.group == "names"}
    assert {"naming.engine", "naming.style", "naming.distribution", "naming.name_seed",
            "naming.language_seed", "naming.style_intensity"} <= paths  # fmt: skip
    assert {v for v, _t in ss.NAMING_STYLE_TITLES} == set(styles.list_ids())
    # every naming parameter is "technical": a random world never changes its names engine
    assert all(p.technical for p in ss.PARAMS if p.group == "names" and p.kind != "text")
    cfg = ss.config_from_values({"naming.engine": "v2.1", "naming.style": "dwarven"})
    assert cfg.naming.engine_config()["style_id"] == "dwarven"


def test_t21_11_world_code_default_unchanged_and_roundtrip():
    import dataclasses

    from hexworld import world_tools as wt
    from hexworld.config import Config, NamingParams

    base = Config()
    named = dataclasses.replace(
        base, naming=NamingParams(engine="v2.1", style="orcish", name_seed="abc")
    )
    assert wt.world_code(base) != wt.world_code(named)
    back, _through = wt.parse_world_code(wt.world_code(named))
    assert back.naming == named.naming
    # names never invalidate the physical stages
    plan = wt.regeneration_plan(base, named)
    assert plan["first"] is None and plan["computed"] == []


def test_t21_11_invalid_naming_settings_rejected():
    from hexworld.config import Config, ConfigError, NamingParams

    with pytest.raises(ConfigError):
        Config(naming=NamingParams(engine="v2.1", style="no_such_style"))
    with pytest.raises(ConfigError):
        Config(naming=NamingParams(engine="v9"))
    assert NamingParams().engine_config() is None  # legacy: nothing to run


def test_t21_13_api_styles_preview_validate():
    ids = [m["style_id"] for m in api.list_styles()]
    assert len(ids) == 8 and "realistic" in ids
    assert api.get_style_metadata("elven")["name_en"]
    assert api.validate_config({"naming_engine": "v2.1", "style_id": "elven"}) == []
    assert api.validate_config({"naming_engine": "v2.1", "style_id": "x"})
    a = api.preview_style({"style_id": "orcish"}, demo_seed="d1")
    b = api.preview_style({"style_id": "orcish"}, demo_seed="d1")
    c = api.preview_style({"style_id": "elven"}, demo_seed="d1")
    assert a == b and a != c and len(a) >= 10
    # every example carries its geographic term (user rule: «Воды» alone says nothing)
    for x in a:
        assert any(t in x["ru"].lower() for t in ("океан", "море", "материк", "горы",
                   "возвышенность", "река", "озеро", "остров", "пустыня", "ледник",
                   "архипелаг", "хребет")), x  # fmt: skip


def test_t21_13_naming_context_and_result():
    res = api.name_contexts(
        [api.NamingContext("x1", "lake", {"area_km2": 30.0}),
         api.NamingContext("x2", "region", term="плато")], "s1")  # fmt: skip
    assert [r.feature_id for r in res] == ["x1", "x2"]
    r = res[1]
    assert r.display["ru"].startswith("плато ") and r.display["en"].endswith("Plateau")
    assert r.metadata["engine"] == "v2.1" and r.metadata["style_id"] == "realistic"
    assert r.metadata["stable_id"] == "x2" and r.lineage["depth"] == 0
    assert api.NamingContext("x", "lake").culture_id is None  # Chronist fields: nullable


def test_t21_03_leading_terms_in_lower_case():
    from hexworld.toponymy.v2.engine import _lower_term

    assert _lower_term("Возвышенность Шажи") == "возвышенность Шажи"
    assert _lower_term("Хребет Чамы") == "хребет Чамы"
    assert _lower_term("Миветирский океан") == "Миветирский океан"
    assert _lower_term("Келарская возвышенность") == "Келарская возвышенность"


def test_t21_13_apply_world_naming_and_region(world):
    import dataclasses

    from hexworld.config import NamingParams

    cfg0 = world.config
    try:
        world.config = dataclasses.replace(cfg0, naming=NamingParams(engine="legacy"))
        assert api.apply_world_naming(world) is None
        assert api.registry(world, "v2.1") is None
        world.config = dataclasses.replace(
            cfg0, naming=NamingParams(engine="v2.1", style="dwarven")
        )
        res = api.apply_world_naming(world)
        assert res["engine"] == "v2.1" and res["objects"] > 0
        reg = api.registry(world)
        assert api.engine_of(reg) == "v2.1" and reg["style_id"] == "dwarven"
        # a region regeneration touches only the objects anchored inside the box
        w, h = world.config.width, world.config.height
        out = api.regenerate_region(world, bbox=(0, 0, w // 2, h // 2),
                                    cfg={"naming_engine": "v2.1", "name_seed": "other"},
                                    preview=True)  # fmt: skip
        inside = {x["feature_id"] for x in api.collect(world, None)
                  if x.get("anchor_hex") and x["anchor_hex"][0] <= w // 2
                  and x["anchor_hex"][1] <= h // 2}  # fmt: skip
        assert {fid for fid, _b, _a in out["diff"]} <= inside
    finally:
        world.config = cfg0


def test_t21_13_cli_list_styles(capsys):
    from hexworld.cli import main

    assert main(["names2", "--list-styles"]) == 0
    out = capsys.readouterr().out
    assert "realistic" in out and "dark_fantasy" in out


def test_t21_10_mixed_terrain_affinity_is_soft_and_switchable():
    """Mixed style: a province whose area is mostly mountains leans to the dwarven pack
    (TZ 2.1 §8), but only as a weight; pure packs and 2.0 never read the terrain."""
    import numpy as np

    from hexworld.toponymy.v2.provinces import build

    W, H = 60, 40
    land = np.ones(W * H, bool)
    elev = np.full(W * H, 200.0)
    terrain = np.zeros(W * H, np.int8)
    terrain.reshape(H, W)[:, : W // 2] = 1  # west half: mountain
    profiles = [("dw", "fam_dw"), ("el", "fam_el"), ("or", "fam_or"), ("cl", "fam_cl")]
    aff = {"dw": {"mountain": 3.0}, "el": {"forest": 2.5}, "or": {"steppe": 2.5}, "cl": {}}
    west = 0
    runs = 40
    for i in range(runs):
        p = build(land, elev, W, H, profiles, f"s{i}", terrain=terrain, affinity=aff)
        coarse = p.coarse_index().reshape(H, W)
        lab = p.primary[coarse]
        dw = p.centre_profile.index("dw")
        cells = lab == dw
        if cells.any():
            west += cells[:, : W // 2].sum() / cells.sum() > 0.5
    assert west / runs > 0.6  # without affinity about one half
    # without terrain the result is the 2.0 one, bit for bit
    a = build(land, elev, W, H, profiles, "s0")
    b = build(land, elev, W, H, profiles, "s0", terrain=None, affinity=aff)
    assert a.centre_profile == b.centre_profile and (a.primary == b.primary).all()


# -- T21-18: one active 2.1 name in every consumer ----------------------------------------
def test_t21_18_consumers_show_the_active_2_1_name(world, tmp_path):
    """Map labels, river names, save/load and export all carry the active 2.1 record."""
    import json

    from hexworld import names
    from hexworld.hydrography import get_hydrography
    from hexworld.toponymy import registry as treg
    from hexworld.toponymy.v2.export import export

    reg = api.generate(world, dict(V21, style_id="elven"))["registry"]
    recs = reg["records"]
    # map labels: the short map form of the record (label_ru, e.g. «о. Ифед»)
    labels = {(x.kind, x.ref): x.title_ru for x in names.place_labels(world)}
    shown = [(r["label"], r.get("label_ru") or r["display_names"]["ru"])
             for r in recs.values() if r.get("label")]  # fmt: skip
    assert shown
    for (kind, ref), ru in shown:
        if (kind, ref) in labels:
            assert labels[(kind, ref)] == ru
    # rivers
    hg = get_hydrography(world)
    for rid, name in api.river_names(world).items():
        assert hg.display_name(rid) == name
    # save / load keeps the 2.1 slot active
    treg.save(world, tmp_path)

    class P:
        pass

    q = P()
    treg.load(q, tmp_path)
    assert q.toponymy["active_engine"] == "v2.1"
    assert {f: r["display_names"]["ru"] for f, r in q.toponymy["v2_1"]["records"].items()} == {
        f: r["display_names"]["ru"] for f, r in recs.items()
    }
    # export: same names and the type is kept
    export(world, tmp_path / "exp")
    lines = (tmp_path / "exp" / "names.jsonl").read_text(encoding="utf-8").splitlines()
    back = {json.loads(s)["feature_id"]: json.loads(s) for s in lines}
    for f, r in recs.items():
        assert back[f]["display_names"]["ru"] == r["display_names"]["ru"]
        assert back[f]["feature_type"] == r["feature_type"]
