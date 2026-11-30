"""Catalogue of landscape archetypes and the tri-state classifier (TZ 6.1 §6).

Axes are independent discrete diagnostics; every support carries one code per axis:

* ``0`` — unknown / unresolved / missing (no evidence either way),
* ``1`` — ``not_applicable`` (a *known* mismatch for any rule that requires the axis),
* ``2 + i`` — the ``i``-th value of the axis in the catalogue.

A rule (``required``: ``{axis: [allowed values]}``) is TRUE when every required axis holds an
allowed value, FALSE as soon as one known value is not allowed (``not_applicable``
included), otherwise UNKNOWN. Rules are sorted by descending priority, then stable id;
the first TRUE rule of the support's ``(layer, domain)`` scope is its exclusive primary
class, every other TRUE rule an explanatory alternative. An UNKNOWN rule of higher
priority never replaces a confirmed coarser class: it is listed as a possible refinement
and lowers the confidence. No rule matches -> no archetype, the canonical facet key and a
descriptive phrase stand for the support (never the nearest stereotype).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

DATA = Path(__file__).with_name("data")
UNKNOWN, NOT_APPLICABLE = 0, 1
SCOPES = {
    ("surface", "land"),
    ("surface", "inland_water"),
    ("surface", "marine_water"),
    ("surface", "estuary_water"),
    ("seafloor", "marine_water"),
    ("shoreline", "coast_interface"),
}


@dataclass
class Rule:
    index: int
    id: str
    layer: str
    domain: str
    priority: int
    label_ru: str
    label_en: str
    required: dict  # axis -> np.ndarray of allowed codes


@dataclass
class Catalog:
    schema_version: str
    axes: dict  # axis -> tuple(values)
    rules: list  # sorted: -priority, id
    sha256: str
    problems: list = field(default_factory=list)

    def code(self, axis: str, value) -> int:
        if value in (None, "unknown", "unresolved", ""):
            return UNKNOWN
        if value == "not_applicable":
            return NOT_APPLICABLE
        return 2 + self.axes[axis].index(value)

    def value(self, axis: str, code: int) -> str:
        if code == UNKNOWN:
            return "unknown"
        if code == NOT_APPLICABLE:
            return "not_applicable"
        return self.axes[axis][int(code) - 2]

    def rule(self, rule_id: str) -> Rule:
        return next(r for r in self.rules if r.id == rule_id)

    def scope_rules(self, layer: str, domain: str) -> list:
        return [r for r in self.rules if r.layer == layer and r.domain == domain]


def load_catalog(path: Path | None = None) -> Catalog:
    raw = (path or DATA / "landscape_archetypes.json").read_bytes()
    doc = json.loads(raw.decode("utf-8"))
    axes = {k: tuple(v["values"]) for k, v in doc["axes"].items()}
    cat = Catalog(doc["schema_version"], axes, [], hashlib.sha256(raw).hexdigest())
    rules = []
    for r in doc["archetypes"]:
        req = {}
        for k, vs in r["required"].items():
            if k not in axes:
                cat.problems.append(f"{r['id']}: unknown axis {k!r}")
                continue
            bad = [v for v in vs if v not in axes[k]]
            if bad:
                cat.problems.append(f"{r['id']}: unknown tokens {bad} on {k}")
            req[k] = np.array(sorted(2 + axes[k].index(v) for v in vs if v in axes[k]), np.uint8)
        rules.append(
            Rule(
                0,
                r["id"],
                r["scope"]["layer"],
                r["scope"]["domain"],
                int(r["priority"]),
                r["label_ru"],
                r["label_en"],
                req,
            )
        )
    rules.sort(key=lambda r: (-r.priority, r.id))
    for i, r in enumerate(rules):
        r.index = i
    cat.rules = rules
    cat.problems += validate_rules(cat)
    return cat


def validate_rules(cat: Catalog) -> list[str]:
    """Catalogue contract (T24): unique ids, valid scopes, priorities, required axes."""
    out = []
    seen: dict = {}
    for r in cat.rules:
        if r.id in seen:
            out.append(f"duplicate rule id {r.id}")
        seen[r.id] = r
        if (r.layer, r.domain) not in SCOPES:
            out.append(f"{r.id}: invalid scope {(r.layer, r.domain)}")
        if not r.required:
            out.append(f"{r.id}: no required axes")
        if not r.label_ru or not r.label_en:
            out.append(f"{r.id}: missing label")
    sig: dict = {}
    for r in cat.rules:
        key = (r.layer, r.domain, tuple(sorted((k, tuple(v)) for k, v in r.required.items())))
        if key in sig:
            out.append(f"{r.id} duplicates the conditions of {sig[key]}")
        sig[key] = r.id
    return out


# -- classification ----------------------------------------------------------------------------
def rule_state(rule: Rule, codes: dict, n: int):
    """``(true, unknown)`` boolean arrays of one rule over ``n`` supports.

    TRUE: every required axis holds an allowed value. FALSE: some known value (including
    ``not_applicable``) is not allowed. UNKNOWN: otherwise (a missing or unknown axis)."""
    allok = np.ones(n, dtype=bool)
    mismatch = np.zeros(n, dtype=bool)
    for axis, allowed in rule.required.items():
        c = codes.get(axis)
        if c is None:  # the axis is not evaluated at all: unknown
            allok[:] = False
            continue
        ok = np.isin(c, allowed)
        allok &= ok
        mismatch |= (c != UNKNOWN) & ~ok
    return allok, ~allok & ~mismatch


@dataclass
class Classification:
    primary: np.ndarray  # int16 rule index or -1
    n_accepted: np.ndarray  # uint8
    n_unresolved_above: np.ndarray  # uint8: UNKNOWN rules ranked above the primary
    unresolved_first: np.ndarray  # int16: best UNKNOWN rule above the primary, -1


def classify(cat: Catalog, codes: dict, layer: str, domain: str, select=None) -> Classification:
    """Primary archetype of every support (``codes``: axis -> uint8 (N,)) in one scope."""
    n = len(next(iter(codes.values()))) if codes else 0
    sel = np.ones(n, dtype=bool) if select is None else np.asarray(select, dtype=bool)
    primary = np.full(n, -1, dtype=np.int16)
    accepted = np.zeros(n, dtype=np.uint8)
    unres = np.zeros(n, dtype=np.uint8)
    unres_first = np.full(n, -1, dtype=np.int16)
    for r in cat.scope_rules(layer, domain):  # already in priority order
        t, u = rule_state(r, codes, n)
        t &= sel
        u &= sel
        new = t & (primary < 0)
        primary[new] = r.index
        accepted += t.astype(np.uint8)
        above = u & (primary < 0)  # still nothing confirmed at this rank
        unres += above.astype(np.uint8)
        first = above & (unres_first < 0)
        unres_first[first] = r.index
    return Classification(primary, accepted, unres, unres_first)


def explain(cat: Catalog, axes: dict, layer: str, domain: str) -> dict:
    """Scalar classification of one support with every accepted and unresolved rule."""
    codes = {k: np.array([cat.code(k, v)], dtype=np.uint8) for k, v in axes.items()}
    yes, maybe = [], []
    for r in cat.scope_rules(layer, domain):
        t, u = rule_state(r, codes, 1)
        if t[0]:
            yes.append(r.id)
        elif u[0]:
            maybe.append(r.id)
    return {"primary": yes[0] if yes else None, "accepted": yes, "unresolved": maybe}


# -- facet keys ----------------------------------------------------------------------------------
def facet_keys(cat: Catalog, codes: dict, domain_code: np.ndarray, axis_order=None):
    """Stable facet key of every support: sha of schema version, domain and the sorted
    axis codes (language independent). Returns ``(key_index (N,), keys list)``."""
    order = sorted(axis_order or codes)
    n = len(domain_code)
    mat = np.zeros((n, len(order) + 1), dtype=np.uint8)
    mat[:, 0] = domain_code
    for j, a in enumerate(order):
        mat[:, j + 1] = codes[a]
    uniq, inv = np.unique(mat, axis=0, return_inverse=True)
    keys = []
    for row in uniq:
        h = hashlib.sha256(cat.schema_version.encode() + b"|" + "|".join(order).encode())
        h.update(row.tobytes())
        keys.append(h.hexdigest()[:16])
    return inv.astype(np.int64).ravel(), keys, uniq, order
