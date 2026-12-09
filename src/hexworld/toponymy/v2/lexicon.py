"""Lexicons of Toponymy 2.0 (TZ §7.1): semantic roots and a bank of opaque roots.

Roots are produced lazily and cached: nothing is pre-generated for semantic ids no object
asks for. A family owns the base root of a meaning; a profile either inherits it, changed by
its own sound rules (``inherited_from``), or has an independent root. Frequent meanings have
2-4 alternative roots per profile, rare ones 1-2."""

from __future__ import annotations

import functools
from dataclasses import dataclass

from .data import load
from .phonology import apply_rules
from .rng import Rand

FREQUENT_GROUPS = ("water", "waterbody", "relief", "land")
P_INHERIT = 0.55


def _root_syllables(r) -> int:
    """Roots: 1 syllable 35 %, 2 syllables 55 %, 3 syllables 10 %."""
    x = r.random()
    return 1 if x < 0.35 else (2 if x < 0.90 else 3)


@dataclass(frozen=True)
class Lexeme:
    lexeme_id: str
    root_id: str
    semantic_id: str | None
    tokens: tuple
    family_id: str
    profile_id: str
    inherited_from: str | None = None
    register: str = "common"


@functools.lru_cache(maxsize=1)
def semantics() -> dict:
    return {r["id"]: r for r in load()["semantics"]["semantics"]}


class Lexicon:
    def __init__(self, name_seed: str, family, profile):
        self.seed = name_seed
        self.fam = family
        self.prof = profile
        self._roots: dict = {}
        self._opaque: dict = {}
        self._archaic: dict = {}

    def n_alt(self, sem: str) -> int:
        r = Rand(self.seed, "nalt", self.prof.id, sem)
        if semantics().get(sem, {}).get("group") in FREQUENT_GROUPS:
            return 2 + r.below(3)
        return 1 + r.below(2)

    def _family_root(self, sem: str, k: int) -> tuple:
        key = (sem, k)
        cache = self.fam.__dict__.setdefault("_roots", {})
        if key not in cache:
            r = Rand(self.seed, "family_root", self.fam.id, sem, k)
            cache[key] = self.fam.ph.word(r, nsyl=_root_syllables(r))
        return cache[key]

    def root(self, sem: str, k: int) -> Lexeme | None:
        key = (sem, k % max(1, self.n_alt(sem)))
        if key in self._roots:
            return self._roots[key]
        r = Rand(self.seed, "profile_root", self.prof.id, *key)
        inherited = None
        toks: tuple = ()
        if r.chance(P_INHERIT):
            base = self._family_root(*key)
            if base:
                toks = apply_rules(base, self.prof.ph.rules[len(self.fam.ph.rules) :])
                inherited = f"root:{self.fam.id}:{key[0]}:{key[1]}"
                if not self.prof.ph.ok(toks):
                    toks, inherited = (), None
        if not toks:
            toks = self.prof.ph.word(r, nsyl=_root_syllables(r))
        lx = None
        if toks:
            rid = inherited or f"root:{self.prof.id}:{key[0]}:{key[1]}"
            lx = Lexeme(
                lexeme_id=f"lex:{self.prof.id}:{key[0]}:{key[1]}",
                root_id=rid,
                semantic_id=key[0],
                tokens=toks,
                family_id=self.fam.id,
                profile_id=self.prof.id,
                inherited_from=inherited,
            )
        self._roots[key] = lx
        return lx

    def opaque(self, i: int, nsyl: int | None = None) -> Lexeme | None:
        key = (i, nsyl)
        if key not in self._opaque:
            r = Rand(self.seed, "opaque", self.prof.id, i, nsyl or 0)
            toks = self.prof.ph.word(r, nsyl=nsyl)
            self._opaque[key] = (
                Lexeme(
                    lexeme_id=f"lex:{self.prof.id}:opaque:{i}:{nsyl or 0}",
                    root_id=f"root:{self.prof.id}:opaque:{i}:{nsyl or 0}",
                    semantic_id=None,
                    tokens=toks,
                    family_id=self.fam.id,
                    profile_id=self.prof.id,
                    register="opaque",
                )
                if toks
                else None
            )
        return self._opaque[key]

    def archaic(self, i: int) -> Lexeme | None:
        """A conditional old root shared by the family (short, may keep long vowels), in the
        profile's present shape (its own rules applied)."""
        if i not in self._archaic:
            cache = self.fam.__dict__.setdefault("_archaic", {})
            if i not in cache:
                r = Rand(self.seed, "archaic", self.fam.id, i)
                ph = self.fam.ph
                toks = []
                for _ in range(1 + (r.random() < 0.3)):
                    toks += ph.syllable(r, not toks, bool(toks) and False)
                cache[i] = tuple(toks)
            toks = apply_rules(cache[i], self.prof.ph.rules)
            self._archaic[i] = (
                Lexeme(
                    lexeme_id=f"lex:{self.prof.id}:archaic:{i}",
                    root_id=f"root:{self.fam.id}:archaic:{i}",
                    semantic_id=None,
                    tokens=toks,
                    family_id=self.fam.id,
                    profile_id=self.prof.id,
                    inherited_from=f"root:{self.fam.id}:archaic:{i}",
                    register="archaic",
                )
                if toks and self.prof.ph.ok(toks)
                else None
            )
        return self._archaic[i]
