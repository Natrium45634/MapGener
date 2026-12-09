"""Phonology of Toponymy 2.0 (TZ §5.3): phoneme tokens, syllables, junctions, sound rules.

A word is a tuple of phoneme tokens (ids of ``phonemes.json``). Its canonical Latin form is
the concatenation of the tokens' ``lat``; its Russian form is the project transliteration
:func:`hexworld.names.ru` of that Latin form, so a v2 name shows the same everywhere. A token
junction that the transliteration would merge (``s`` + ``h`` → «ш») is forbidden; the few
junctions it renders by a standard Russian spelling (``y`` + ``a`` → «я») are allowed."""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

from ...names import ru as _ru
from .data import load

#: junctions where the transliteration writes a standard Russian letter for two tokens
_EQUIV = {"йа": "я", "йу": "ю", "йе": "е", "иа": "ия"}
VOICE = {"p": "b", "t": "d", "k": "g", "f": "v", "s": "z", "sh": "zh", "ch": "j"}
DEVOICE = {v: k for k, v in VOICE.items() if k != "ch"}


@functools.lru_cache(maxsize=1)
def inventory() -> tuple[dict, dict]:
    d = load()["phonemes"]
    return d["consonants"], d["vowels"]


def is_vowel(t: str) -> bool:
    return t in inventory()[1]


def lat(tokens) -> str:
    C, V = inventory()
    return "".join((V.get(t) or C[t])["lat"] for t in tokens)


def ru_word(tokens) -> str:
    s = lat(tokens)
    return _ru(s[:1].upper() + s[1:]) if s else ""


@functools.lru_cache(maxsize=4096)
def junction_ok(a: str, b: str) -> bool:
    """``True`` if the transliteration keeps the tokens ``a`` + ``b`` apart (or writes them
    with a standard Russian letter)."""
    C, V = inventory()
    ta, tb = (V.get(a) or C[a]), (V.get(b) or C[b])
    whole = _ru(ta["lat"] + tb["lat"]).lower()
    parts = ta["ru"] + tb["ru"]
    return whole == parts or _EQUIV.get(parts) == whole


@dataclass
class Phonology:
    """Sound inventory and phonotactics of one family or profile (all weights > 0)."""

    consonants: list  # [(token, weight)]
    vowels: list
    onsets: list  # [(tuple of tokens, weight)] clusters of >= 2 tokens; singles from consonants
    codas: list  # [(tuple of tokens, weight)]
    patterns: list  # [(pattern, weight)]
    syllables: list  # [(n, weight)]
    harmony: dict | None = None  # {"front": [...], "back": [...]}
    forbid: set = field(default_factory=set)  # {(a, b)}
    max_cluster: int = 2
    templates: list = field(default_factory=list)  # vowel templates for root_pattern
    rules: list = field(default_factory=list)  # ids of sound rules (rules.py order)
    link_vowel: str = "a"

    def ok(self, tokens) -> bool:
        """Hard phonotactic check of a whole word."""
        if not tokens or not any(is_vowel(t) for t in tokens):
            return False
        run, vrun = 0, 0
        for i, t in enumerate(tokens):
            if i and (not junction_ok(tokens[i - 1], t) or (tokens[i - 1], t) in self.forbid):
                return False
            if i and tokens[i - 1] == t and not is_vowel(t) and t not in ("m", "n", "l", "r"):
                return False
            if is_vowel(t):
                run, vrun = 0, vrun + 1
                if vrun > 2:
                    return False
            else:
                run, vrun = run + 1, 0
                if run > self.max_cluster + (1 if i == len(tokens) - 1 else 0):
                    return False
        if self.harmony:
            rows = {self._row(t) for t in tokens if is_vowel(t)} - {None}
            if len(rows) > 1:
                return False
        return True

    def _row(self, v):
        h = self.harmony or {}
        if v in h.get("front", ()):
            return "front"
        if v in h.get("back", ()):
            return "back"
        return None

    def vowel(self, rnd, row=None, long: bool = False):
        """A nucleus: a short vowel, or a long vowel / diphthong for a ``VV`` slot."""
        pool = [(v, w) for v, w in self.vowels if (len(v) > 1) == long]
        pool = pool or [(v, w) for v, w in self.vowels if len(v) == 1] or self.vowels
        if row:
            pool = [(v, w) for v, w in pool if self._row(v) in (row, None)] or pool
        return rnd.weighted(pool)

    def syllable(self, rnd, first: bool, prev_vowel: bool, row=None) -> list:
        pat = rnd.weighted(self.patterns)
        lead = len(pat) - len(pat.lstrip("C"))
        trail = len(pat) - len(pat.rstrip("C"))
        nuc = pat.strip("C")
        if lead == 0 and not first and prev_vowel and rnd.chance(0.75):
            lead = 1  # avoid hiatus inside a word (open vocalic profiles keep some)
        out: list = []
        if lead >= 2:
            cl = [(c, w) for c, w in self.onsets if len(c) == lead] or [
                (c, w) for c, w in self.onsets if len(c) >= 2
            ]
            if cl:
                out += list(rnd.weighted(cl))
            else:
                lead = 1
        if lead == 1:
            out.append(rnd.weighted(self.consonants))
        out.append(self.vowel(rnd, row, long=len(nuc) >= 2))
        if trail:
            cd = [(c, w) for c, w in self.codas if len(c) == trail] or [
                (c, w) for c, w in self.codas if len(c) == 1
            ]
            out += list(rnd.weighted(cd))
        return out

    def word(self, rnd, nsyl: int | None = None, tries: int = 12) -> tuple:
        """A valid word (tuple of tokens); ``()`` if none in ``tries`` draws."""
        for _ in range(tries):
            n = nsyl or rnd.weighted(self.syllables)
            row = rnd.pick(("front", "back")) if self.harmony else None
            toks: list = []
            for i in range(int(n)):
                toks += self.syllable(rnd, i == 0, bool(toks) and is_vowel(toks[-1]), row)
            toks = apply_rules(tuple(toks), self.rules)
            if self.ok(toks):
                return toks
        return ()

    def pattern_word(self, rnd, skeleton) -> tuple:
        """Root-and-pattern form: consonant skeleton + a vowel template of the profile."""
        tpl = rnd.pick(self.templates) if self.templates else [rnd.weighted(self.vowels)] * 2
        out: list = []
        for i, c in enumerate(skeleton):
            out.append(c)
            if i < len(tpl):
                out.append(tpl[i])
        toks = apply_rules(tuple(out), self.rules)
        return toks if self.ok(toks) else ()


# -- sound rules (deterministic per profile; TZ §5.2: the same change in the same position) --


def _final_devoicing(t):
    if t and t[-1] in DEVOICE:
        return t[:-1] + (DEVOICE[t[-1]],)
    return t


def _intervocalic_voicing(t):
    out = list(t)
    for i in range(1, len(t) - 1):
        if t[i] in VOICE and is_vowel(t[i - 1]) and is_vowel(t[i + 1]) and t[i] != "ch":
            out[i] = VOICE[t[i]]
    return tuple(out)


def _shift(a, b, skip_first=True):
    def f(t):
        out, seen = list(t), False
        for i, x in enumerate(t):
            if is_vowel(x):
                if seen or not skip_first:
                    out[i] = b if x == a else x
                seen = True
        return tuple(out)

    return f


def _palatal(t):
    out = list(t)
    for i in range(len(t) - 1):
        if t[i] == "k" and t[i + 1] in ("e", "i"):
            out[i] = "ch"
        elif t[i] == "s" and t[i + 1] == "i":
            out[i] = "sh"
    return tuple(out)


def _lenition(t):
    out = list(t)
    for i in range(1, len(t) - 1):
        if is_vowel(t[i - 1]) and is_vowel(t[i + 1]):
            out[i] = {"k": "kh", "p": "f", "b": "v", "g": "h"}.get(t[i], t[i])
    return tuple(out)


def _final_vowel_drop(t):
    nv = sum(1 for x in t if is_vowel(x))
    if nv >= 3 and is_vowel(t[-1]) and len(t) >= 2 and not is_vowel(t[-2]):
        return t[:-1]
    return t


def _h_drop(t):
    return t[1:] if len(t) > 2 and t[0] == "h" else t


def _nasal_assim(t):
    out = list(t)
    for i in range(len(t) - 1):
        if t[i] == "n" and t[i + 1] in ("p", "b"):
            out[i] = "m"
    return tuple(out)


def _w_to_v(t):
    return tuple("v" if x == "w" else x for x in t)


def _degeminate(t):
    out = [t[0]] if t else []
    for x in t[1:]:
        if x != out[-1] or is_vowel(x):
            out.append(x)
    return tuple(out)


RULES = {
    "final_devoicing": _final_devoicing,
    "intervocalic_voicing": _intervocalic_voicing,
    "a_to_o": _shift("a", "o"),
    "o_to_u": _shift("o", "u"),
    "e_to_i": _shift("e", "i"),
    "u_to_o": _shift("u", "o"),
    "palatalisation": _palatal,
    "lenition": _lenition,
    "final_vowel_drop": _final_vowel_drop,
    "h_drop": _h_drop,
    "nasal_assimilation": _nasal_assim,
    "w_to_v": _w_to_v,
    "degemination": _degeminate,
}


def apply_rules(tokens: tuple, rules) -> tuple:
    for r in rules:
        tokens = RULES[r](tokens)
    return tokens


def junction(a: tuple, b: tuple, ph: Phonology) -> tuple:
    """Morphonology at a morpheme boundary (TZ §8 transformations): vowel contraction,
    a linking vowel in an over-long or forbidden cluster, degemination."""
    if not a:
        return b
    if not b:
        return a
    x, y = a[-1], b[0]
    if is_vowel(x) and is_vowel(y):
        return a[:-1] + b if len(a) > 1 else a + b[1:]
    if not is_vowel(x) and not is_vowel(y):
        if x == y:
            return a + b[1:]
        tail = 0
        for t in reversed(a):
            if is_vowel(t):
                break
            tail += 1
        head = 0
        for t in b:
            if is_vowel(t):
                break
            head += 1
        if tail + head > ph.max_cluster or not junction_ok(x, y) or (x, y) in ph.forbid:
            return a + (ph.link_vowel,) + b
    if not junction_ok(x, y):
        return a + (ph.link_vowel,) + b if not is_vowel(x) else a[:-1] + b
    return a + b
