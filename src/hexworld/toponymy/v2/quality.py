"""Name quality gate of Toponymy 2.0 (TZ §11): keys, similarity index, filters.

Exact uniqueness is checked on a normalised key of the Russian display form (two Latin
spellings that render alike count as one name). Near forms are found with a symmetric-delete
index (all names within Damerau-Levenshtein distance 1, and 2 for long names, share a key),
so no pass ever compares all pairs."""

from __future__ import annotations

import functools
import json
import re
import unicodedata
from collections import defaultdict

from .data import DIR

_DASH = re.compile(r"[‐-―−-]")
_WS = re.compile(r"\s+")
_CTRL = re.compile(r"[\u0000-\u001f\u007f-\u009f​-‏‪-‮⁦-⁩<>&]")


def nfc(s: str) -> str:
    return unicodedata.normalize("NFC", s)


def key(s: str) -> str:
    """Comparison key: NFC, casefold, one kind of dash, single spaces."""
    s = _WS.sub(" ", _DASH.sub("-", nfc(s).casefold())).strip()
    return s


def loose(s: str) -> str:
    """Soft key: no diacritics, «ё» = «е», no spaces or dashes."""
    s = key(s).replace("ё", "е").replace("й", "и")
    s = "".join(c for c in unicodedata.normalize("NFD", s) if not unicodedata.combining(c))
    return s.replace(" ", "").replace("-", "")


def safe_text(s: str) -> bool:
    """No control, bidi or markup characters (generated strings must pass)."""
    return bool(s) and not _CTRL.search(s)


def dl(a: str, b: str, cap: int = 3) -> int:
    """Damerau-Levenshtein distance (optimal string alignment), capped at ``cap``."""
    if a == b:
        return 0
    la, lb = len(a), len(b)
    if abs(la - lb) >= cap:
        return cap
    prev2 = None
    prev = list(range(lb + 1))
    for i in range(1, la + 1):
        cur = [i] + [0] * lb
        lo = cap
        for j in range(1, lb + 1):
            c = 0 if a[i - 1] == b[j - 1] else 1
            v = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + c)
            if (
                prev2 is not None
                and i > 1
                and j > 1
                and a[i - 1] == b[j - 2]
                and a[i - 2] == b[j - 1]
            ):
                v = min(v, prev2[j - 2] + 1)
            cur[j] = v
            lo = min(lo, v)
        if lo >= cap:
            return cap
        prev2, prev = prev, cur
    return min(prev[lb], cap)


def near(a: str, b: str) -> bool:
    """Risky pair of independent names (TZ §11.1 start thresholds; keys of ``loose``)."""
    if a == b:
        return True
    m = max(len(a), len(b))
    if min(len(a), len(b)) < 5:
        return False  # short names: exact checks and local rules only
    d = dl(a, b, 3)
    return d <= 1 or d / m <= 0.20


def _dels(k: str, depth: int) -> set:
    out = {k}
    frontier = {k}
    for _ in range(depth):
        nxt = set()
        for w in frontier:
            for i in range(len(w)):
                nxt.add(w[:i] + w[i + 1 :])
        out |= nxt
        frontier = nxt
    return out


class SimilarityIndex:
    """Symmetric-delete index: every pair within distance 1 (2 for keys of >= 10 letters)
    shares a deletion key. ``candidates`` returns a superset; callers confirm with
    :func:`near`. Exact keys are kept in a separate map, so an overfull bucket never hides
    an exact collision (TZ E08)."""

    LONG = 10
    BUCKET_CAP = 4096

    def __init__(self):
        self.exact: dict = {}
        self.keys: dict = defaultdict(list)
        self.overflow = 0

    def _keys(self, k):
        return _dels(k, 2 if len(k) >= self.LONG else 1)

    def add(self, k: str, item) -> None:
        self.exact.setdefault(k, item)
        for d in self._keys(k):
            b = self.keys[d]
            if len(b) < self.BUCKET_CAP:
                b.append((k, item))
            else:
                self.overflow += 1

    def has(self, k: str) -> bool:
        return k in self.exact

    def candidates(self, k: str) -> list:
        seen, out = set(), []
        for d in self._keys(k):
            for k2, item in self.keys.get(d, ()):
                if k2 not in seen:
                    seen.add(k2)
                    out.append((k2, item))
        return out

    def near_items(self, k: str) -> list:
        return [item for k2, item in self.candidates(k) if near(k, k2)]


@functools.lru_cache(maxsize=1)
def blocklist() -> dict:
    p = DIR / "blocklist.json"
    d = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
    return {
        "words": [key(w) for w in d.get("words", [])],
        "prefixes": [key(w) for w in d.get("prefixes", [])],
        "exceptions": {key(w) for w in d.get("exceptions", [])},
        "technical": [key(w) for w in d.get("technical", [])],
    }


def blocked(text: str) -> str | None:
    """Reason when a generated string hits the local list (whole words, word starts of
    >= 4 letters, technical markers); exceptions win. ``None`` if clean."""
    bl = blocklist()
    for word in re.split(r"[\s-]+", key(text)):
        if not word or word in bl["exceptions"]:
            continue
        if word in bl["words"]:
            return f"word:{word}"
        for p in bl["prefixes"]:
            if len(p) >= 4 and word.startswith(p):
                return f"prefix:{p}"
        for t in bl["technical"]:
            if (word == t) if t.isalpha() else (t in word):
                return f"technical:{t}"
    return None
