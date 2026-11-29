"""Hydronyms (TZ 6.1.2 §7.2): keyed by the river, namespace ``hydronym`` of the seed.

A river's name depends on the seed and its own stable key only, so adding a tributary
elsewhere, changing the month or zooming never renames it. Collisions are resolved in a
stable order (larger rivers first) by drawing again from the same keyed stream, then by
a numeral."""

from __future__ import annotations

import re

from ..rng import Stream

_START = ("Ar", "Bal", "Cor", "Dar", "El", "Fen", "Gor", "Hal", "Is", "Kar", "Lor", "Mar",
          "Nar", "Or", "Pel", "Ran", "Sar", "Tor", "Ul", "Var", "Zel", "Ast", "Bor", "Kel",
          "Mir", "Ost", "Tal", "Vel", "Sev", "Dol", "Ir", "Am", "Ves", "Lun", "Sel", "Ner",
          "Ob", "Ten", "Vol", "Dan", "Ken", "Al", "Sur", "Pra", "Gal", "Ves")  # fmt: skip
_MID = ("a", "e", "i", "o", "u", "an", "en", "ar", "or", "el", "il", "ur", "ad", "om", "es")
_END = ("na", "va", "ra", "la", "ya", "sa", "da", "ka", "ta", "ma", "ga", "nda", "ssa",
        "vey", "dor", "an", "en", "ok", "ul", "ir")  # fmt: skip
GENERATOR_VERSION = "hydronym-1"
_ROMAN = ("", " II", " III", " IV", " V", " VI", " VII", " VIII", " IX", " X")


def hydronym(seed: str, key: str, used: set) -> str:
    """A name for the river ``key`` not in ``used`` (normalised lower-case names)."""
    stream = Stream(seed, f"hydronym/{GENERATOR_VERSION}/{key}")
    name = ""
    for _attempt in range(12):
        name = _START[stream.integer(len(_START))]
        if stream.integer(3) > 0:
            name += _MID[stream.integer(len(_MID))]
        name += _END[stream.integer(len(_END))]
        name = re.sub(r"(.)\1\1+", r"\1\1", name)  # no triple letters (Neresssa)
        if name.lower() not in used:
            return name
    for suffix in _ROMAN[1:]:
        if (name + suffix).lower() not in used:
            return name + suffix
    return f"{name} {key[:4]}"
