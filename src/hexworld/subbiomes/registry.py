"""The sub-biome registry (``data/subbiomes.json``, schema 6.1.5.1) and its tri-state rules.

* 32 entries: 14 proposed by the user, 6 cold / glacier extensions, 12 geothermal. Types are
  sub-biome *tags* on axes (surface / habitat / overlay / complex), never new exclusive
  biomes; the parent 5.0 biome stays the biome of the unit.
* Aliases resolve to one canonical record (``POLAR_CRYPT0GAM_BARREN`` with a digit zero is
  ``POLAR_CRYPTOGAM_BARREN``); an alias never creates a second class or a second area.
* Rules (MAIN §8): the realm and the parent gate are hard gates; every required predicate
  must be true; a forbidden predicate that is true, a false gate or a false requirement
  makes the record **ineligible**; otherwise any unknown input leaves it **unresolved**;
  only all-true is **eligible**. Missing data never counts as true or as false.

The numeric codes are positions in the registry list (append-only, like the biome
registry); code 0 is reserved for "none".
"""

from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np

SCHEMA = "6.1.5.1"
RULE_VERSION = "subbiomes_rules_v1"
TRUE, FALSE, UNKNOWN = np.int8(1), np.int8(0), np.int8(-1)
INELIGIBLE, UNRESOLVED, ELIGIBLE = 0, 1, 2
STATUS_NAMES = {INELIGIBLE: "ineligible", UNRESOLVED: "unresolved", ELIGIBLE: "eligible"}
AXES = ("surface", "habitat", "overlay", "complex")
REALMS = ("ice_free_land", "grounded_ice", "inland_water", "marine_water", "floating_ice_shelf")
AXIS_RU = {
    "surface": "подбиомы поверхности",
    "habitat": "локальные экосистемы",
    "overlay": "формы и наложения",
    "complex": "комплексы",
}

_DATA = Path(__file__).with_name("data") / "subbiomes.json"


@lru_cache(maxsize=1)
def load() -> dict:
    reg = json.loads(_DATA.read_text(encoding="utf-8"))
    if reg.get("schema_version") != SCHEMA:
        raise ValueError(f"subbiome registry schema {reg.get('schema_version')} != {SCHEMA}")
    validate(reg)
    return reg


def validate(reg: dict) -> None:
    rows = reg["types"]
    ids = [r["id"] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate sub-biome id")
    aliases = [a for r in rows for a in r.get("aliases", [])]
    if len(aliases) != len(set(aliases)) or set(aliases) & set(ids):
        raise ValueError("an alias collides with an id or another alias")
    preds = set(reg["predicates"])
    for r in rows:
        if r["axis"] not in AXES:
            raise ValueError(f"{r['id']}: axis {r['axis']}")
        if r["parent_gate"] not in reg["parent_gates"]:
            raise ValueError(f"{r['id']}: parent gate {r['parent_gate']}")
        if not set(r["realm_any"]) <= set(REALMS):
            raise ValueError(f"{r['id']}: realm {r['realm_any']}")
        unknown = set(r["required_all"]) | set(r["forbidden_any"])
        if not unknown <= preds:
            raise ValueError(f"{r['id']}: undeclared predicates {sorted(unknown - preds)}")
        if set(r["required_all"]) & set(r["forbidden_any"]):
            raise ValueError(f"{r['id']}: a predicate is both required and forbidden")


def types() -> list[dict]:
    return load()["types"]


@lru_cache(maxsize=1)
def index() -> dict:
    """id (and alias) -> code (1-based; 0 = none)."""
    out = {}
    for i, r in enumerate(types(), start=1):
        out[r["id"]] = i
        for a in r.get("aliases", []):
            out[a] = i
    return out


def canonical(type_id: str) -> str:
    """The canonical id of an id or an alias (KeyError for an unknown one)."""
    return types()[index()[type_id] - 1]["id"]


def by_code(code: int) -> dict | None:
    return types()[code - 1] if 1 <= code <= len(types()) else None


def rgb(type_id: str) -> tuple[int, int, int]:
    c = types()[index()[type_id] - 1]["color"].lstrip("#")
    return int(c[0:2], 16), int(c[2:4], 16), int(c[4:6], 16)


def evaluate(row: dict, preds: dict, realm_ok, parent_ok):
    """Vectorised tri-state rule of one type.

    ``preds`` maps predicate name -> int8 array (1 true, 0 false, -1 unknown) or a scalar;
    ``realm_ok`` / ``parent_ok`` are tri-state arrays too. Returns ``(status, reason)``:
    status INELIGIBLE / UNRESOLVED / ELIGIBLE per element and the index (into
    ``["realm", "parent", *required, *forbidden]``) of the first decisive input, -1 for an
    eligible element.
    """
    req = [realm_ok, parent_ok] + [preds.get(k, UNKNOWN) for k in row["required_all"]]
    forb = [preds.get(k, UNKNOWN) for k in row["forbidden_any"]]
    shape = np.broadcast_shapes(*(np.shape(x) for x in req + forb))
    status = np.full(shape, ELIGIBLE, dtype=np.int8)
    reason = np.full(shape, -1, dtype=np.int8)  # at most 2 + 8 inputs per rule
    hard = np.zeros(shape, dtype=bool)
    for i, x in enumerate(req):
        f = np.broadcast_to(np.asarray(x) == FALSE, shape) & ~hard
        reason[f] = i
        hard |= f
    for j, x in enumerate(forb):
        f = np.broadcast_to(np.asarray(x) == TRUE, shape) & ~hard
        reason[f] = len(req) + j
        hard |= f
    status[hard] = INELIGIBLE
    unk = np.zeros(shape, dtype=bool)
    for i, x in enumerate(req + forb):
        u = np.broadcast_to(np.asarray(x) == UNKNOWN, shape) & ~hard & ~unk
        reason[u] = i
        unk |= u
    status[unk] = UNRESOLVED
    return status, reason


def reason_names(row: dict) -> list[str]:
    return ["realm", "parent_gate", *row["required_all"], *row["forbidden_any"]]
