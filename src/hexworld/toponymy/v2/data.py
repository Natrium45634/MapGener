"""Versioned data of Toponymy 2.0 (``toponymy/data/v2/*.json``) with schema validation.

The catalogues are data, not code (TZ §14): a user profile or a longer taxonomy is a JSON
edit. :func:`load` validates every file once and raises :class:`DataError` with the path of
the bad entry."""

from __future__ import annotations

import functools
import json
from pathlib import Path

DIR = Path(__file__).resolve().parent.parent / "data" / "v2"
SEM_STATUS = ("generic", "verified", "relational", "symbolic", "opaque")


class DataError(ValueError):
    pass


def _need(cond, where):
    if not cond:
        raise DataError(f"toponymy v2 data: {where}")


def _weights(d, where):
    _need(isinstance(d, dict) and d, f"{where}: non-empty weight map expected")
    for k, v in d.items():
        _need(isinstance(k, str), f"{where}: key {k!r}")
        _need(isinstance(v, int | float) and v >= 0, f"{where}.{k}: weight {v!r}")


def validate_phonemes(p: dict) -> None:
    _need(p.get("schema", "").startswith("toponymy-v2-phonemes/"), "phonemes.schema")
    for grp in ("consonants", "vowels"):
        _need(isinstance(p.get(grp), dict) and p[grp], f"phonemes.{grp}")
        for k, t in p[grp].items():
            for f in ("lat", "ru", "en"):
                _need(isinstance(t.get(f), str) and t[f], f"phonemes.{grp}.{k}.{f}")
            _need(t["lat"].isascii() and t["lat"].isalpha(), f"phonemes.{grp}.{k}.lat ascii")


def validate_archetypes(a: dict, ph: dict) -> None:
    _need(a.get("schema", "").startswith("toponymy-v2-archetypes/"), "archetypes.schema")
    arch = a.get("archetypes")
    _need(isinstance(arch, dict) and len(arch) >= 12, "archetypes: 12 archetypes expected")
    for k, ar in arch.items():
        w = f"archetypes.{k}"
        for grp, inv in (("consonants", "consonants"), ("vowels", "vowels")):
            _weights(ar.get(grp), f"{w}.{grp}")
            for t in ar[grp]:
                _need(t in ph[inv], f"{w}.{grp}: unknown phoneme {t!r}")
        _weights(ar.get("patterns"), f"{w}.patterns")
        for pat in ar["patterns"]:
            _need(set(pat) <= {"C", "V"} and "V" in pat, f"{w}.patterns: {pat!r}")
        _weights(ar.get("syllables"), f"{w}.syllables")
        for grp in ("onsets", "codas"):
            _weights(ar.get(grp), f"{w}.{grp}")
            for cl in ar[grp]:
                for t in cl.split():
                    _need(t in ph["consonants"], f"{w}.{grp}: unknown phoneme {t!r} in {cl!r}")
        for grp in ("prefixes", "suffixes"):
            for m in ar.get(grp, []):
                for t in m.split():
                    _need(t in ph["consonants"] or t in ph["vowels"], f"{w}.{grp}: {m!r}")
        h = ar.get("harmony")
        if h:
            for row in ("front", "back"):
                for t in h[row]:
                    _need(t in ph["vowels"], f"{w}.harmony.{row}: {t!r}")


def validate_semantics(s: dict) -> None:
    _need(s.get("schema", "").startswith("toponymy-v2-semantics/"), "semantics.schema")
    rows = s.get("semantics")
    _need(isinstance(rows, list) and len(rows) >= 140, "semantics: >= 140 ids expected")
    seen = set()
    for r in rows:
        w = f"semantics.{r.get('id')}"
        _need(isinstance(r.get("id"), str) and r["id"] not in seen, f"{w}: duplicate/missing id")
        seen.add(r["id"])
        _need(r.get("status") in SEM_STATUS, f"{w}.status")
        _need(r["status"] != "verified" or r.get("evidence"), f"{w}: verified needs evidence")
        for f in ("ru", "en", "group"):
            _need(isinstance(r.get(f), str), f"{w}.{f}")
        if "ru_adj" in r:
            _need(set(r["ru_adj"]) == {"m", "f", "n", "pl"}, f"{w}.ru_adj genders")


def validate_generics(g: dict) -> None:
    _need(g.get("schema", "").startswith("toponymy-v2-generics/"), "generics.schema")
    for k, t in g["types"].items():
        w = f"generics.{k}"
        for f in ("ru", "category"):
            _need(isinstance(t.get(f), str) and t[f], f"{w}.{f}")
        _need(isinstance(t.get("en"), str), f"{w}.en")
        _need(t.get("en_pos") in ("before", "after", "none"), f"{w}.en_pos")
        _need(t.get("gender") in ("m", "f", "n", "pl"), f"{w}.gender")
        _need(t["category"] in g["category_weights"], f"{w}.category")
    for c, w in g["category_weights"].items():
        _need(set(w) == {"independent", "morph", "compound", "descriptor", "relational"},
              f"category_weights.{c}")  # fmt: skip


def validate_terms(t: dict) -> None:
    """Typed geographic dictionary of Toponymy 2.1 (``terms.json``)."""
    _need(t.get("schema", "").startswith("toponymy-v2-terms/"), "terms.schema")
    for k, e in t["types"].items():
        w = f"terms.types.{k}"
        for f in ("ru", "ru_gen", "short", "en"):
            _need(isinstance(e.get(f), str) and e[f], f"{w}.{f}")
        _need(e.get("gender") in ("m", "f", "n", "pl"), f"{w}.gender")
        _need(e.get("en_pos") in ("before", "after"), f"{w}.en_pos")
    for k, e in t["region_terms"].items():
        w = f"terms.region_terms.{k}"
        _need(isinstance(e.get("ru_gen"), str) and isinstance(e.get("en"), str) and e["en"],
              f"{w}: ru_gen/en")  # fmt: skip
        _need(e.get("gender") in ("m", "f", "n", "pl"), f"{w}.gender")
    for k, e in t["directions"].items():
        _need(set(e.get("adj_ru", {})) == {"m", "f", "n", "pl"}, f"terms.directions.{k}")


@functools.lru_cache(maxsize=1)
def terms() -> dict:
    t = _read("terms.json")
    validate_terms(t)
    return t


def _read(name):
    return json.loads((DIR / name).read_text(encoding="utf-8"))


@functools.lru_cache(maxsize=1)
def load() -> dict:
    ph = _read("phonemes.json")
    validate_phonemes(ph)
    ar = _read("archetypes.json")
    validate_archetypes(ar, ph)
    se = _read("semantics.json")
    validate_semantics(se)
    ge = _read("generics.json")
    validate_generics(ge)
    return {"phonemes": ph, "archetypes": ar["archetypes"], "semantics": se, "generics": ge}
