"""Localised display of Toponymy 2.0 names (TZ §14): proper name + generic term, ru / en.

Russian forms of an invented name use only checkable rules: the gender of a proper name by
its ending, the genitive by a small declension table and relative adjectives in «-ский».
When the ending gives no safe form (e.g. «-ь», «-у», «-ю»), the neutral appositive
construction is used instead of a wrong ending."""

from __future__ import annotations

_VOWELS = set("аеёиоуыэюя")
_HUSH = set("гкхжшчщ")
_NUM_RU = {2: "Два", 3: "Три", 4: "Четыре", 5: "Пять", 6: "Шесть", 7: "Семь", 8: "Восемь",
           9: "Девять", 10: "Десять", 11: "Одиннадцать", 12: "Двенадцать"}  # fmt: skip
_NUM_EN = {2: "Two", 3: "Three", 4: "Four", 5: "Five", 6: "Six", 7: "Seven", 8: "Eight",
           9: "Nine", 10: "Ten", 11: "Eleven", 12: "Twelve"}  # fmt: skip


def gender_ru(word: str) -> str | None:
    """Gender of an invented Russian-written name by its ending, ``None`` if unclear."""
    w = word.lower()
    if not w:
        return None
    if w[-1] in "ая":
        return "f"
    if w[-1] in "ое":
        return "n"
    if w[-1] not in _VOWELS and w[-1] != "ь":
        return "m"
    return None


def genitive_ru(word: str) -> str | None:
    """Genitive of an invented name, ``None`` when no safe form exists."""
    if not word or " " in word:
        return None
    w = word
    last = w[-1].lower()
    if last == "а":
        if len(w) < 2 or w[-2].lower() in _VOWELS:
            return None  # «Леа», «Оа»: no checked declension
        return w[:-1] + ("и" if w[-2].lower() in _HUSH | {"ц"} else "ы")
    if last == "я":
        return w[:-1] + "и"
    if last == "й":
        return w[:-1] + "я"
    if last in _VOWELS or last == "ь":
        return None  # «-о», «-е», «-и», «-у», «-ю», «-ь»: indeclinable or unclear
    return w + "а"


def adjective_ru(word: str, gender: str) -> str | None:
    """Relative adjective «Келар» → «Келарский/-ая/-ое/-ие» (``None`` when unsafe)."""
    if not word or " " in word or "-" in word or len(word) < 3:
        return None
    w = word
    low = w.lower()
    if low.endswith("ия"):
        stem = w[:-2] + "ий"
    elif low[-1] in "аяоеыиуюэ":
        stem = w[:-1]
        if not stem or stem[-1].lower() in _VOWELS:
            return None
    elif low[-1] == "ь":
        stem = w[:-1]
    elif low[-1] == "й":
        stem = w[:-1] if len(w) > 3 else w
    else:
        stem = w
    if stem.lower().endswith(("ск", "цк", "ст", "к", "ц", "ч")):
        return None  # «-ск-ский», «-цский» and similar: no checked rule, keep the apposition
    if stem[-1].lower() == "л":
        stem += "ь"  # «Урал» → «Уральский», «Нусанол» → «Нусанольский»
    end = {"m": "ский", "f": "ская", "n": "ское", "pl": "ские"}[gender]
    return stem + end


def numeral(n: int, lang: str) -> str | None:
    return (_NUM_RU if lang == "ru" else _NUM_EN).get(int(n))


def plural_islands_ru(n: int) -> str:
    return "острова" if 2 <= n <= 4 else "островов"


def full_ru(proper: str, generic: dict, *, has_generic: bool = True) -> str:
    """«река Кел Ар», «море Алуэна», «Алуэна океан»? — the generic goes before the name in
    Russian except for oceans («Улелиянский океан» is not derivable: «океан Улелиян»)."""
    if not has_generic or not generic.get("ru"):
        return proper
    return f"{generic['ru']} {proper}"


def full_en(proper: str, generic: dict, *, has_generic: bool = True) -> str:
    g = generic.get("en", "")
    if not has_generic or not g or generic.get("en_pos") == "none":
        return proper
    return f"{g} {proper}" if generic.get("en_pos") == "before" else f"{proper} {g}"


def cap(s: str) -> str:
    return s[:1].upper() + s[1:] if s else s
