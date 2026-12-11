"""Naming style packs of Toponymy 2.1 (TZ 2.1 §9): registry, validation, inheritance.

A style pack is versioned data (``toponymy/data/v2/styles/<style_id>.json``) over the one
naming core: its own phonologies (archetypes), model weights, length ranges of proper names,
symbolic phrases and, for a mixed pack, weighted component packs. A pack may ``extends``
another pack; overrides are explicit keys, cycles are an error. A broken pack raises
:class:`StyleError` with the path of the bad entry; the engine never silently replaces the
chosen style by another one.

A style says how a name sounds; the spatial mode says where a profile is used. A style is
not a people, a state or a civilisation (TZ 2.1 §1.7)."""

from __future__ import annotations

import copy
import functools
import json
from pathlib import Path

from .data import DIR, DataError, load, validate_archetypes

STYLE_DIR = DIR / "styles"
SCHEMA = "toponymy-v2-style/1"
KINDS = ("pure", "mixed", "base")
#: feature types every user-selectable pack must cover (TZ 2.1 §9.2 obligatory types)
REQUIRED_TYPES = ("continent", "island", "archipelago", "ocean", "sea", "lake", "river",
                  "tributary", "basin", "mountain_system", "desert", "glacier",
                  "region")  # fmt: skip
_MERGE_DICTS = ("model_bias", "length", "syllables", "semantic_groups", "terrain_affinity",
                "symbolic_heads", "type_model_bias")  # fmt: skip


#: terrain classes of a naming province (soft affinity of a mixed style's components)
TERRAIN_CLASSES = ("other", "mountain", "foothill", "forest", "steppe")


class StyleError(ValueError):
    """A style pack or a style setting that cannot be used (never replaced silently)."""


def _need(cond, where):
    if not cond:
        raise StyleError(f"style pack: {where}")


def _read(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise StyleError(f"style pack {path.name}: {e}") from e


@functools.lru_cache(maxsize=1)
def _raw() -> dict:
    out = {}
    if not STYLE_DIR.is_dir():
        return out
    for p in sorted(STYLE_DIR.glob("*.json")):
        d = _read(p)
        sid = d.get("style_id")
        _need(isinstance(sid, str) and sid == p.stem, f"{p.name}: style_id must equal file name")
        out[sid] = d
    return out


def _merge(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        if k in _MERGE_DICTS and isinstance(v, dict) and isinstance(out.get(k), dict):
            m = dict(out[k])
            m.update(v)
            out[k] = m
        else:
            out[k] = copy.deepcopy(v)
    return out


def _resolve(sid: str, raw: dict, stack: tuple = ()) -> dict:
    _need(sid in raw, f"unknown style {sid!r}")
    _need(sid not in stack, f"inheritance cycle {' -> '.join(stack + (sid,))}")
    d = raw[sid]
    parent = d.get("extends")
    if parent:
        base = _resolve(parent, raw, stack + (sid,))
        base = {k: v for k, v in base.items() if k not in ("kind", "selectable")}
        d = _merge(base, d)
    return d


def validate(pack: dict, packs: dict | None = None) -> None:
    """Schema of a resolved pack; raises :class:`StyleError` with the path."""
    sid = pack.get("style_id")
    w = f"{sid}"
    _need(pack.get("schema") == SCHEMA, f"{w}.schema must be {SCHEMA!r}")
    for k in ("version", "name_ru", "name_en", "description_ru", "origin"):
        _need(isinstance(pack.get(k), str) and pack[k], f"{w}.{k}")
    _need(pack.get("kind") in KINDS, f"{w}.kind must be one of {KINDS}")
    for k in _MERGE_DICTS:
        v = pack.get(k, {})
        _need(isinstance(v, dict), f"{w}.{k} must be an object")
    for t, rng in pack.get("length", {}).items():
        _need(isinstance(rng, list) and len(rng) == 2 and 1 <= rng[0] <= rng[1] <= 30,
              f"{w}.length.{t}")  # fmt: skip
    for t, rng in pack.get("syllables", {}).items():
        _need(isinstance(rng, list) and len(rng) == 2 and 1 <= rng[0] <= rng[1] <= 7,
              f"{w}.syllables.{t}")  # fmt: skip
    for m, x in pack.get("model_bias", {}).items():
        _need(isinstance(x, int | float) and x >= 0, f"{w}.model_bias.{m}")
    sym = pack.get("symbolic", {})
    _need(isinstance(sym, dict), f"{w}.symbolic")
    sh = sym.get("share", [0.0, 0.0])
    _need(isinstance(sh, list) and len(sh) == 2 and 0 <= sh[0] <= sh[1] <= 0.5,
          f"{w}.symbolic.share")  # fmt: skip
    _need(isinstance(sym.get("types", []), list), f"{w}.symbolic.types")
    for i, n in enumerate(sym.get("nouns", [])):
        for k in ("id", "gen", "en"):
            _need(isinstance(n.get(k), str) and n[k], f"{w}.symbolic.nouns[{i}].{k}")
        _need(n.get("gender") in ("m", "f", "n", "pl"), f"{w}.symbolic.nouns[{i}].gender")
        for k in ("types", "require", "avoid"):
            _need(isinstance(n.get(k, []), list), f"{w}.symbolic.nouns[{i}].{k}")
    for i, a in enumerate(sym.get("adjectives", [])):
        _need(isinstance(a.get("id"), str) and isinstance(a.get("en"), str),
              f"{w}.symbolic.adjectives[{i}]")  # fmt: skip
        for k in ("nom", "gen"):
            _need(isinstance(a.get(k), dict) and set(a[k]) == {"m", "f", "n", "pl"},
                  f"{w}.symbolic.adjectives[{i}].{k}: m/f/n/pl forms")  # fmt: skip
    if sh[1] > 0 and pack["kind"] == "pure":
        _need(sym.get("nouns") or sh[1] <= 0.05,
              f"{w}.symbolic: share > 5 % needs symbolic nouns")  # fmt: skip
    if pack["kind"] == "mixed":
        comps = pack.get("components")
        _need(isinstance(comps, dict) and comps, f"{w}.components")
        for c, x in comps.items():
            _need(isinstance(x, int | float) and x >= 0, f"{w}.components.{c} weight")
            _need(packs is None or (c in packs and packs[c]["kind"] == "pure"),
                  f"{w}.components.{c}: unknown or not a pure pack")  # fmt: skip
        _need(sum(comps.values()) > 0, f"{w}.components: all weights are zero")
        for c, aff in pack.get("terrain_affinity", {}).items():
            if c.startswith("_"):
                continue
            _need(c in comps, f"{w}.terrain_affinity.{c}: not a component")
            _need(isinstance(aff, dict), f"{w}.terrain_affinity.{c} must be an object")
            for t, x in aff.items():
                _need(t in TERRAIN_CLASSES, f"{w}.terrain_affinity.{c}.{t}: unknown terrain")
                _need(isinstance(x, int | float) and 0 <= x <= 10,
                      f"{w}.terrain_affinity.{c}.{t}: weight in [0, 10]")  # fmt: skip
    elif pack["kind"] == "pure":
        arch = archetypes_of(pack)
        _need(len(arch) >= 3, f"{w}: at least 3 archetypes (families) expected")
        try:
            validate_archetypes({"schema": "toponymy-v2-archetypes/1",
                                 "archetypes": {**arch, **_pad(arch)}},
                                load()["phonemes"])  # fmt: skip
        except DataError as e:
            raise StyleError(f"{w}: {e}") from e


def _pad(arch: dict) -> dict:
    """``validate_archetypes`` wants >= 12 entries (the v2 base set); a pack has fewer."""
    if len(arch) >= 12:
        return {}
    first = next(iter(arch.values()))
    return {f"__pad{i}": first for i in range(12 - len(arch))}


def archetypes_of(pack: dict) -> dict:
    """Archetypes of a pure pack: inline ``archetypes`` plus ``archetype_refs`` to the base
    v2 set (``archetypes.json``); ids are prefixed by the pack (``elven:sylvan``)."""
    out = {}
    base = load()["archetypes"]
    for ref in pack.get("archetype_refs", []):
        _need(ref in base, f"{pack.get('style_id')}.archetype_refs: unknown {ref!r}")
        out[ref] = base[ref]
    for k, a in (pack.get("archetypes") or {}).items():
        out[f"{pack['style_id']}:{k}"] = a
    return out


@functools.lru_cache(maxsize=1)
def packs() -> dict:
    """All resolved and validated packs, ``{style_id: pack}`` (``base`` packs included)."""
    raw = _raw()
    out = {sid: _resolve(sid, raw) for sid in raw}
    for p in out.values():
        validate(p, out)
    return out


def get(style_id: str) -> dict:
    p = packs()
    if style_id not in p or p[style_id].get("kind") == "base":
        raise StyleError(f"unknown naming style {style_id!r}; known: {', '.join(list_ids())}")
    return p[style_id]


def list_ids() -> list:
    order = ("realistic", "fantasy_classic", "elven", "dwarven", "orcish", "fantasy_mixed",
             "ancient_mythic", "dark_fantasy")  # fmt: skip
    ids = [s for s, p in packs().items() if p.get("kind") != "base"]
    return sorted(ids, key=lambda s: (order.index(s) if s in order else 99, s))


def list_styles() -> list:
    """``[{style_id, version, name_ru, name_en, description_ru, kind, components}]``."""
    out = []
    for sid in list_ids():
        p = packs()[sid]
        out.append({"style_id": sid, "version": p["version"], "name_ru": p["name_ru"],
                    "name_en": p["name_en"], "description_ru": p["description_ru"],
                    "description_en": p.get("description_en", ""), "kind": p["kind"],
                    "components": dict(p.get("components") or {})})  # fmt: skip
    return out


def metadata(style_id: str) -> dict:
    p = get(style_id)
    return {"style_id": style_id, "version": p["version"], "name_ru": p["name_ru"],
            "name_en": p["name_en"], "description_ru": p["description_ru"],
            "description_en": p.get("description_en", ""), "kind": p["kind"],
            "origin": p["origin"], "families": sorted(archetypes_of(p)) if p["kind"] == "pure"
            else None, "components": dict(p.get("components") or {}),
            "symbolic_share": list(p.get("symbolic", {}).get("share", [0, 0])),
            "length": dict(p.get("length", {})),
            "syllables": dict(p.get("syllables", {}))}  # fmt: skip


def mixture(pack: dict, weights: dict | None) -> dict:
    """Validated component weights of a mixed pack (user ``weights`` override the pack's;
    a component may be switched off with 0)."""
    comps = dict(pack.get("components") or {})
    if weights:
        for c, x in weights.items():
            if c not in comps:
                raise StyleError(f"mixture_weights: {c!r} is not a component of "
                                 f"{pack['style_id']!r} ({', '.join(comps)})")  # fmt: skip
            if not isinstance(x, int | float) or isinstance(x, bool) or x < 0:
                raise StyleError(f"mixture_weights.{c} must be a number >= 0")
            comps[c] = float(x)
    tot = sum(comps.values())
    if tot <= 0:
        raise StyleError("mixture_weights: at least one component needs a weight > 0")
    return {c: x / tot for c, x in comps.items() if x > 0}


__all__ = ["StyleError", "packs", "get", "list_ids", "list_styles", "metadata", "mixture",
           "archetypes_of", "validate"]  # fmt: skip
