"""Toponymy Engine 2.0: determinism, registry, display integration, quality gates (TZ §15).

Test ids in the names follow the TZ table (A01-G08); the subset here runs on the shared
small world of the suite and on synthetic inputs."""

from __future__ import annotations

import hashlib
import json
import random

import numpy as np
import pytest

from hexworld import names
from hexworld.toponymy import registry as treg
from hexworld.toponymy.v2 import api, families, phonology, quality, render
from hexworld.toponymy.v2.adapter import collect
from hexworld.toponymy.v2.diagnostics import metrics, rows_from_v2, verdict
from hexworld.toponymy.v2.engine import ConfigError, Engine, normalise_config
from hexworld.toponymy.v2.export import export
from hexworld.toponymy.v2.rng import Rand


def _physics(p) -> str:
    h = hashlib.sha256()
    for owner in (p.hydro, getattr(p, "terrain", None), getattr(p, "hist", None)):
        if owner is None:
            continue
        for k in sorted(owner.layers):
            a = np.asarray(owner.layers[k])
            if a.dtype.kind in "fiub":
                h.update(k.encode())
                h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@pytest.fixture()
def world(hist_project):
    old = getattr(hist_project, "toponymy", None)
    hist_project.toponymy = None
    api._invalidate(hist_project)
    yield hist_project
    hist_project.toponymy = old
    api._invalidate(hist_project)


def _display(reg) -> dict:
    return {fid: r["display_names"]["ru"] for fid, r in reg["records"].items()}


def test_a03_v2_changes_no_physics_and_no_ids(world):
    before = _physics(world)
    legacy = [(lab.kind, lab.ref) for lab in names.place_labels(world)]
    res = api.generate(world)
    assert res["registry"]["records"]
    assert _physics(world) == before
    assert [(lab.kind, lab.ref) for lab in names.place_labels(world)] == legacy


def test_a01_a02_legacy_display_unchanged_when_v2_is_off(world):
    legacy = [lab.title_ru for lab in names.place_labels(world)]
    api.generate(world)
    v2 = [lab.title_ru for lab in names.place_labels(world)]
    assert v2 != legacy
    api.set_active(world, False)
    assert [lab.title_ru for lab in names.place_labels(world)] == legacy
    api.set_active(world, True)
    assert [lab.title_ru for lab in names.place_labels(world)] == v2


def test_determinism_same_seed_same_records(world):
    a = api.generate(world, preview=True)["registry"]
    b = api.generate(world, preview=True)["registry"]
    assert _display(a) == _display(b)
    assert a["name_seed"] == b["name_seed"]


def test_a04_name_seed_changes_names_not_ids(world):
    a = api.generate(world, preview=True)["registry"]
    b = api.generate(world, {"name_seed": "0123456789abcdef"}, preview=True)["registry"]
    assert set(a["records"]) == set(b["records"])
    da, db = _display(a), _display(b)
    changed = sum(1 for k in da if da[k] != db[k])
    assert changed >= 0.8 * len(da)


def test_a09_input_order_does_not_change_the_result(world):
    reg = api.generate(world, preview=True)["registry"]
    from hexworld.atlas.build import build_atlas

    atlas = build_atlas(world)
    ctx = collect(world, atlas)
    random.Random(7).shuffle(ctx)
    cfg = normalise_config(dict(reg["config"]))
    eng = Engine(ctx, world.config.seed, cfg, api._provinces_fn(world, atlas, ctx), {})
    eng.run()
    assert {k: r["display_names"]["ru"] for k, r in eng.records.items()} == _display(reg)


def test_a05_f08_save_load_and_export_round_trip(world, tmp_path):
    api.generate(world)
    reg = api.registry(world)
    path = treg.save(world, tmp_path)
    assert path is not None and path.exists()
    json.loads(path.read_text(encoding="utf-8"))  # plain JSON (no index objects)

    class P:
        pass

    q = P()
    treg.load(q, tmp_path)
    assert _display(q.toponymy["v2"]) == _display(reg)
    files = export(world, tmp_path / "exp")
    assert "names.jsonl" in files
    lines = (tmp_path / "exp" / "names.jsonl").read_text(encoding="utf-8").splitlines()
    back = {json.loads(s)["feature_id"]: json.loads(s) for s in lines}
    assert {k: v["display_names"]["ru"] for k, v in back.items()} == _display(reg)


def test_f04_preview_does_not_touch_the_project(world):
    api.generate(world, preview=True)
    assert api.registry(world) is None


def test_f01_f03_missing_keeps_records_locked_and_user_names_survive(world):
    reg = api.generate(world)["registry"]
    fids = sorted(reg["records"])
    a, b = fids[0], fids[1]
    api.rename(world, a, "Тестовая")
    api.lock(world, b)
    locked_name = api.registry(world)["records"][b]["display_names"]["ru"]
    again = api.generate(world, scope="missing")["registry"]
    assert _display(again) == _display(api.registry(world))
    new = api.generate(world, {"name_seed": "fedcba9876543210"}, scope="all_unlocked")
    recs = new["registry"]["records"]
    assert recs[a]["display_names"]["ru"] == "Тестовая"
    assert recs[b]["display_names"]["ru"] == locked_name


def test_f06_rename_shows_on_the_map_and_alias_restores(world):
    reg = api.generate(world)["registry"]
    fid, rec = next((k, r) for k, r in reg["records"].items() if r.get("label"))
    old = rec["display_names"]["ru"]
    api.rename(world, fid, "Новоимя")
    kind, ref = rec["label"]
    lab = next(x for x in names.place_labels(world) if (x.kind, x.ref) == (kind, ref))
    assert lab.title_ru == "Новоимя"
    r = api.restore_alias(world, fid)
    assert r["display_names"]["ru"] == old
    assert "Новоимя" in r["aliases"]


def test_rivers_take_v2_names_and_manual_override_wins(world):
    from hexworld.hydrography import get_hydrography

    api.generate(world)
    hg = get_hydrography(world)
    v2 = api.river_names(world)
    if not v2:
        pytest.skip("no named river in the small world")
    rid, name = next(iter(v2.items()))
    assert hg.display_name(rid) == name
    assert hg.display_name(rid, legacy=True) == hg.rivers[rid]["name"]
    hg.overrides = {hg.rivers[rid]["key"]: "Ручная"}
    assert hg.display_name(rid) == "Ручная"
    hg.overrides = {}


def test_e01_e12_no_collisions_and_no_failed_threshold(world):
    reg = api.generate(world)["registry"]
    rows = rows_from_v2(reg["records"])
    m = metrics(rows)
    v = verdict(m)
    assert not [k for k, s in v.items() if str(s).upper().startswith("FAIL")], v
    keys = [quality.loose(r["display_names"]["ru"]) for r in reg["records"].values()]
    assert len(keys) == len(set(keys))


def test_b11_no_doubled_generic_terms(world):
    reg = api.generate(world)["registry"]
    for r in reg["records"].values():
        ru = r["display_names"]["ru"].lower()
        en = r["display_names"]["en"].lower()
        assert "оз. озеро" not in ru and "озеро оз" not in ru
        assert not en.startswith("lake ") or not en.endswith(" lake")
        assert en.count(" river") <= 1


def test_b01_b02_every_archetype_gives_valid_words():
    fams = families.build("00112233445566aa", 400, "regional_hybrid", 1.0)
    profiles = families.all_profiles(fams)
    assert len(profiles) >= 6
    rnd = Rand("00112233445566aa", "test", "words", 0)
    archetypes = {prof.archetype for prof in profiles}
    assert len(archetypes) >= 4
    made = 0
    for prof in profiles:
        for _ in range(30):
            toks = prof.ph.word(rnd)
            if not toks:
                continue
            made += 1
            assert prof.ph.ok(toks)
            ru = phonology.ru_word(toks)
            assert ru and quality.safe_text(ru)
            assert names.ru(phonology.lat(toks)).lower() == ru.lower()
    assert made >= 25 * len(profiles)


def test_b13_hyphen_and_space_survive_rendering():
    assert names.ru("Квен-Дал") == "Квен-Дал"
    assert names.ru("бассейн реки Анир") == "бассейн реки Анир"
    assert render.cap("бассейн") == "Бассейн"


def test_e10_e11_blocklist_and_unsafe_text():
    bl = quality.blocklist()
    word = next(iter(bl.get("words") or ["admin"]))
    assert quality.blocked(word) is not None
    assert quality.blocked("Анир") is None
    assert not quality.safe_text("Ан‮ир")
    assert not quality.safe_text("<b>Анир</b>")
    assert quality.safe_text("Анир-Дал")


def test_e02_normalisation_finds_case_and_yo_variants():
    assert quality.loose("Ёлка") == quality.loose("елка")
    assert quality.loose("Анир Дал") == quality.loose("анир-дал")
    assert quality.near("Саарина", "Сарина")


def test_f09_invalid_settings_are_rejected():
    with pytest.raises(ConfigError):
        normalise_config({"naming_engine": "v2", "preserve_locked_names": False})
    with pytest.raises(ConfigError):
        normalise_config({"naming_engine": "v2", "regionality": 2.0})


def _osa(a, b):
    d = [[i + j if i * j == 0 else 0 for j in range(len(b) + 1)] for i in range(len(a) + 1)]
    for i in range(1, len(a) + 1):
        for j in range(1, len(b) + 1):
            d[i][j] = min(
                d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] != b[j - 1])
            )
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                d[i][j] = min(d[i][j], d[i - 2][j - 2] + 1)
    return d[-1][-1]


def test_banded_dl_matches_full_osa():
    import random

    rnd = random.Random(7)
    for _ in range(3000):
        a = "".join(rnd.choice("абвг") for _ in range(rnd.randint(0, 11)))
        b = "".join(rnd.choice("абвг") for _ in range(rnd.randint(0, 11)))
        for cap in (1, 2, 3, 4):
            assert quality.dl(a, b, cap) == min(_osa(a, b), cap)


def test_near_long_names_and_index_agree_with_brute():
    assert not quality.near("абвгдежзиклмноп", "понмлкизжедгвба")  # 15 letters, far apart
    assert quality.near("абвгдежзиклмноп", "абвгдежзиклмнпо")  # one transposition
    import random

    from hexworld.toponymy.v2 import diagnostics as D

    rnd = random.Random(11)
    base = [
        "".join(rnd.choice("аеиокрлмнст") for _ in range(rnd.randint(3, 16))) for _ in range(60)
    ]
    keys = []
    for w in base:
        keys.append(w)
        v = list(w)
        for _ in range(rnd.randint(1, 3)):
            v[rnd.randrange(len(v))] = rnd.choice("аеиокрлмнст")
        keys.append("".join(v))
    pk = [
        (k, {"feature_type": "lake", "province": i % 3, "feature_id": str(i)})
        for i, k in enumerate(keys)
    ]
    assert D._risky_indexed(pk) == D._risky_brute(pk)


#: words that name the type of a feature in a Russian display (the generic itself included)
_TYPE_WORDS = {
    "continent": {"материк"}, "island": {"остров", "о."},
    "archipelago": {"архипелаг", "острова", "островов"}, "ocean": {"океан"}, "sea": {"море"},
    "lake": {"озеро", "оз."}, "river": {"река", "р.", "реки"}, "tributary": {"река", "р.", "реки"},
    "basin": {"бассейн"}, "mountain_system": {"горы", "хребет", "нагорье"},
    "desert": {"пустыня"}, "glacier": {"ледник"},
}  # fmt: skip


def test_b12_every_display_names_the_feature_type(world):
    """Owner rule: a name always carries a geographic term («Воды Рунгу» alone does not say
    whether it is an ocean, a sea or a lake); the term is never doubled («оз. оз.»)."""
    reg = api.generate(world)["registry"]
    seen = set()
    for r in reg["records"].values():
        if r.get("fallback_unresolved"):
            continue
        ft = r["feature_type"]
        terms = set(_TYPE_WORDS.get(ft, ()))
        if ft == "region":
            continue  # its term comes from the landform («Равнина», «Плато»), checked below
        seen.add(ft)
        for text in (r["display_names"]["ru"], r["label_ru"]):
            words = text.lower().replace("-", " ").split()
            assert terms & set(words), (ft, text)
            assert sum(words.count(t) for t in terms) == 1, (ft, text)
    assert seen
    regions = [r for r in reg["records"].values() if r["feature_type"] == "region"]
    for r in regions:
        assert r["display_names"]["ru"][:1].isupper()


def test_b12_with_term_adds_and_keeps():
    from hexworld.toponymy.v2.engine import Engine

    g = {"ru": "море", "en": "Sea", "en_pos": "after"}
    add = Engine._with_term(None, "sea", g, {}, "Воды Рунгу", "Воды Рунгу", "Waters of Rungu")
    assert add == ("море Воды Рунгу", "море Воды Рунгу", "Waters of Rungu Sea")
    keep = Engine._with_term(None, "sea", g, {}, "Мелкое море", "Мелкое море", "Shallow Sea")
    assert keep == ("Мелкое море", "Мелкое море", "Shallow Sea")
    lake = {"ru": "озеро", "short": "оз.", "en": "Lake", "en_pos": "before"}
    out = Engine._with_term(None, "lake", lake, {}, "озеро Ирел", "оз. Ирел", "Lake Irel")
    assert out == ("озеро Ирел", "оз. Ирел", "Lake Irel")
    river = {"ru": "река", "short": "р.", "en": "River", "en_pos": "after"}
    out = Engine._with_term(None, "river", river, {}, "Малая Улая", "Малая Улая", "Little Ulaya")
    assert out == ("река Малая Улая", "р. Малая Улая", "Little Ulaya River")
    assert render.adjective_ru("Нусанол", "m") == "Нусанольский"
    assert render.adjective_ru("Келар", "f") == "Келарская"


def test_f02_selected_types_change_only_those_records(world):
    base = api.generate(world)["registry"]["records"]
    types = {r["feature_type"] for r in base.values()}
    pick = "lake" if "lake" in types else sorted(types)[0]
    res = api.generate(world, {"name_seed": "other-seed"}, scope="selected", types=[pick],
                       preview=True)  # fmt: skip
    new = res["registry"]["records"]
    assert set(new) == set(base)
    for fid, r in base.items():
        if r["feature_type"] != pick:
            assert new[fid]["display_names"] == r["display_names"], fid
    changed = [f for f, r in base.items() if r["feature_type"] == pick
               and new[f]["display_names"] != r["display_names"]]  # fmt: skip
    assert changed
