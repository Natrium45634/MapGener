"""One naming service for new geographic names (TZ 6.1.3 §6).

* Names are drawn from eight invented phonotactic profiles (``data/name_profiles.json``):
  editorial sound systems, not simulated peoples or real languages.
* Every random choice comes from a SHA-256 counter stream keyed by the world seed, the
  ``name_seed``, the namespace and the stable object id - never Python ``hash()`` or a
  global random stream - so the result does not depend on the order of the objects (N11)
  and changing ``name_seed`` changes the names only.
* The style of a name is chosen per broad naming zone (a landmass or an ocean basin), so it
  is stable under pan/zoom and does not follow temporary environmental changes.
* Allocation runs in a stable order (manual > persisted > new major > new others, then the
  object id); a candidate is rejected when its normalised form equals a name in use or is
  nearly equal to a nearby name of the same class or to a major name anywhere. Retries are
  bounded (``max_retries``); the fallback lengthens the pattern and finally adds a stable
  disambiguator, and every fallback is logged.
* The specific proper name is stored without the generic term («гора», «озеро»...).
"""

from __future__ import annotations

import hashlib
import json
import math
import unicodedata
from collections import Counter, defaultdict
from functools import lru_cache
from importlib import resources

GENERATOR_VERSION = "toponymy/v6.1.3"
VOWELS = set("аеёиоуыэюя")


@lru_cache(maxsize=1)
def load_profiles() -> dict:
    text = (
        resources.files("hexworld.toponymy")
        .joinpath("data/name_profiles.json")
        .read_text(encoding="utf-8")
    )
    return json.loads(text)


def norm(s: str) -> str:
    """Comparison key: NFC, casefold, ё→е, no spaces/hyphens/apostrophes (N10, W39).
    The display form is never changed by this."""
    s = unicodedata.normalize("NFC", str(s)).casefold()
    s = s.replace("ё", "е").replace("ё", "е")
    return "".join(ch for ch in s if ch.isalnum())


def edit_distance(a: str, b: str, cap: int = 3) -> int:
    """Levenshtein distance, stopped early above ``cap``."""
    if abs(len(a) - len(b)) > cap:
        return cap + 1
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        best = cur[0]
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb))
            best = min(best, cur[j])
        if best > cap:
            return cap + 1
        prev = cur
    return prev[-1]


def near(a: str, b: str, threshold: float = 0.15) -> bool:
    """Near duplicates of normalised names of length ≥ 5: edit distance ≤ 1 or normalised
    distance ≤ ``threshold`` [К]; shorter names are only compared exactly."""
    if a == b:
        return True
    if min(len(a), len(b)) < 5:
        return False
    d = edit_distance(a, b, cap=max(1, int(threshold * max(len(a), len(b)))) + 1)
    return d <= 1 or d / max(len(a), len(b)) <= threshold


class Stream:
    """Deterministic uniform numbers from SHA-256 of a key and a counter."""

    def __init__(self, *parts):
        self.key = "|".join(str(p) for p in parts)
        self.i = 0

    def random(self) -> float:
        h = hashlib.sha256(f"{self.key}|{self.i}".encode()).digest()
        self.i += 1
        return int.from_bytes(h[:8], "big") / 2.0**64

    def choice(self, items):
        return items[int(self.random() * len(items))]

    def weighted(self, weights: dict):
        keys = list(weights)
        tot = float(sum(weights.values()))
        r = self.random() * tot
        for k in keys:
            r -= float(weights[k])
            if r < 0:
                return k
        return keys[-1]


def capitalize(s: str) -> str:
    return s[:1].upper() + s[1:]


class NameService:
    """Allocates new names; keeps the names already in the registry."""

    def __init__(self, seed: str, name_seed: str = "", profiles: dict | None = None):
        self.cfg = profiles or load_profiles()
        self.seed = str(seed)
        self.name_seed = str(name_seed)
        self.profiles = {p["id"]: p for p in self.cfg["profiles"]}
        self.ids = sorted(self.profiles)
        self.ns = self.cfg.get("seed_namespace", "geoname/v6.1.3")
        self.max_retries = int(self.cfg.get("max_retries", 32))
        self.threshold = float(self.cfg.get("near_duplicate_threshold", 0.15))
        self.log: list = []

    # -- style -----------------------------------------------------------------------------
    def style_for(self, zone: str) -> str:
        s = Stream(self.seed, self.name_seed, self.ns, "style", zone)
        return self.ids[int(s.random() * len(self.ids))]

    # -- one candidate -----------------------------------------------------------------------
    def candidate(self, object_id: str, cls: str, style: str, attempt: int, extra: int = 0):
        p = self.profiles[style]
        lo, hi = self.cfg.get("object_classes", {}).get(cls, [2, 4])
        s = Stream(self.seed, self.name_seed, self.ns, object_id, attempt)
        counts = {int(k): w for k, w in p["syllable_counts"].items() if lo <= int(k) <= hi}
        n = int(s.weighted(counts or {lo: 1})) + extra
        out = []
        prev_coda = False
        singles = [o for o in p["onsets"] if len(o) == 1] or [""]
        for i in range(n):
            ok = False
            for _try in range(8):
                pat = s.weighted(p["patterns"])
                if pat.startswith("V") and i > 0 and not prev_coda:
                    continue  # no vowel hiatus across syllables
                onset = s.choice(p["onsets"]) if pat.startswith("C") else ""
                if prev_coda and len(onset) > 1:
                    continue  # no three-consonant cluster
                nucleus = s.choice(p["nuclei"])
                if i == 0 and nucleus in ("ы",) and not onset:
                    continue
                coda = s.choice(p["codas"]) if pat.endswith("C") else ""
                syl = onset + nucleus + coda
                if out and syl == out[-1]:
                    continue  # no repeated syllable
                if onset == "й" and nucleus in ("и", "ы"):
                    continue
                ok = True
                break
            if not ok:  # bounded: a plain open syllable that differs from the previous one
                coda = ""
                onset = singles[i % len(singles)] if not prev_coda or len(singles[0]) else ""
                for nucleus in p["nuclei"]:
                    syl = onset + nucleus
                    if not out or syl != out[-1]:
                        break
            out.append(syl)
            prev_coda = bool(coda)
        word = "".join(out)
        if word.endswith("ь") and len(word) < 4:
            word = word[:-1]
        return capitalize(word)

    # -- batch ---------------------------------------------------------------------------------
    def allocate(self, requests: list, registry: dict | None = None, radius_km: float = 2500.0):
        """Names for ``requests`` (dicts: object_id, cls, zone, x_km, y_km, major, root?,
        related_to?). Entries already in ``registry`` (manual or persisted) are kept and
        reserve their names. Returns ``{object_id: entry}`` for the new objects only."""
        registry = registry or {}
        used: dict = {}  # normalised -> object id
        spots = defaultdict(list)  # (class, cell) -> [(norm, x, y)]
        major: list = []
        cell = max(radius_km, 1.0)

        def reserve(oid, name, cls, x, y, is_major):
            k = norm(name)
            used.setdefault(k, oid)
            if x is not None and y is not None:
                spots[(cls, int(x // cell), int(y // cell))].append((k, x, y))
            if is_major:
                major.append(k)

        for oid, e in sorted(registry.items()):
            reserve(
                oid,
                e["name"],
                e.get("class", ""),
                e.get("x_km"),
                e.get("y_km"),
                e.get("major", False),
            )

        def conflicts(k, cls, x, y):
            if k in used:
                return "exact"
            if x is not None and y is not None:
                cx, cy = int(x // cell), int(y // cell)
                for dx in (-1, 0, 1):
                    for dy in (-1, 0, 1):
                        for k2, x2, y2 in spots.get((cls, cx + dx, cy + dy), ()):
                            if math.hypot(x - x2, y - y2) <= radius_km and near(
                                k, k2, self.threshold
                            ):
                                return "near_neighbour"
            for k2 in major:
                if abs(len(k2) - len(k)) <= 1 and near(k, k2, self.threshold):
                    return "near_major"
            return None

        new = {}
        order = sorted(
            (r for r in requests if r["object_id"] not in registry),
            key=lambda r: (0 if r.get("major") else 1, str(r["object_id"])),
        )
        for r in order:
            oid, cls = str(r["object_id"]), r.get("cls", "wonder")
            x, y = r.get("x_km"), r.get("y_km")
            style = r.get("style") or self.style_for(str(r.get("zone", "world")))
            if r.get("root"):
                # declared relation (a delta of a river): the parent's root, a distinct class
                name = str(r["root"])
                reserve(oid, name, cls, x, y, bool(r.get("major")))
                new[oid] = self._entry(r, name, style, 0, False, related=r.get("related_to"))
                continue
            name, attempts, fallback, reasons = None, 0, False, Counter()
            for attempt in range(self.max_retries):
                extra = 1 if attempt >= self.max_retries // 2 else 0  # lengthen the pattern
                cand = self.candidate(oid, cls, style, attempt, extra)
                why = conflicts(norm(cand), cls, x, y)
                attempts = attempt + 1
                if why is None:
                    name = cand
                    break
                reasons[why] += 1
            if name is None:
                base = self.candidate(oid, cls, style, 0, 1)
                for j in range(2, 1000):
                    cand = f"{base}-{j}"
                    if conflicts(norm(cand), cls, None, None) is None:
                        name = cand
                        break
                fallback = True
                self.log.append({"object_id": oid, "fallback": name, "rejected": dict(reasons)})
            reserve(oid, name, cls, x, y, bool(r.get("major")))
            new[oid] = self._entry(r, name, style, attempts, fallback, rejected=dict(reasons))
        return new

    def _entry(self, r, name, style, attempts, fallback, related=None, rejected=None):
        return {
            "object_id": str(r["object_id"]),
            "name": name,
            "class": r.get("cls", "wonder"),
            "style": style,
            "zone": r.get("zone", "world"),
            "x_km": r.get("x_km"),
            "y_km": r.get("y_km"),
            "major": bool(r.get("major")),
            "manual": False,
            "source": "generated",
            "generator": GENERATOR_VERSION,
            "name_seed": self.name_seed,
            "attempts": int(attempts),
            "fallback": bool(fallback),
            "related_to": related,
            "rejected": rejected or {},
            "aliases": [],
        }


# -- quality metrics (§6) ------------------------------------------------------------------------


def quality(entries, radius_km: float = 2500.0, threshold: float = 0.15) -> dict:
    """Exact and near duplicates (nearby same class + all major names), dominant endings per
    (style, class) group, lengths, retries and fallbacks, share of the profiles."""
    rows = [e for e in entries if e.get("name")]
    keys = [norm(e["name"]) for e in rows]
    n = len(rows)
    exact = n - len(set(keys))
    # near duplicates among neighbouring pairs of the same class (bucketed, not all-pairs)
    cell = max(radius_km, 1.0)
    grid = defaultdict(list)
    for i, e in enumerate(rows):
        if e.get("x_km") is None:
            continue
        grid[(e.get("class"), int(e["x_km"] // cell), int(e["y_km"] // cell))].append(i)
    pairs = near_pairs = 0
    examples = []
    for (cls, gx, gy), members in grid.items():
        for dx in (0, 1):
            for dy in (-1, 0, 1):
                if dx == 0 and dy < 0:
                    continue
                other = grid.get((cls, gx + dx, gy + dy), [])
                for i in members:
                    for j in other:
                        if (dx, dy) == (0, 0) and j <= i:
                            continue
                        a, b = rows[i], rows[j]
                        if math.hypot(a["x_km"] - b["x_km"], a["y_km"] - b["y_km"]) > radius_km:
                            continue
                        if (
                            a.get("related_to") == b["object_id"]
                            or b.get("related_to") == (a["object_id"])
                        ):
                            continue
                        pairs += 1
                        if near(keys[i], keys[j], threshold):
                            near_pairs += 1
                            if len(examples) < 10:
                                examples.append((a["name"], b["name"]))
    groups = defaultdict(list)
    for e, k in zip(rows, keys, strict=True):
        groups[(e.get("style", "legacy"), e.get("class", ""))].append(k)
    endings = {}
    for (style, cls), ks in sorted(groups.items()):
        c = Counter(k[-3:] for k in ks)
        top, cnt = c.most_common(1)[0]
        endings[f"{style}/{cls}"] = {
            "n": len(ks),
            "dominant_ending": top,
            "share": cnt / len(ks),
            "evaluated": len(ks) >= 100,
            "entropy_norm": _entropy(c),
        }
    lengths = Counter(len(k) for k in keys)
    return {
        "names": n,
        "exact_duplicates": exact,
        "unique_share": (len(set(keys)) / n) if n else 1.0,
        "neighbour_pairs": pairs,
        "near_duplicate_pairs": near_pairs,
        "near_duplicate_share": (near_pairs / pairs) if pairs else 0.0,
        "near_examples": examples,
        "endings": endings,
        "length_histogram": dict(sorted(lengths.items())),
        "retry_share": (sum(1 for e in rows if e.get("attempts", 1) > 1) / n) if n else 0.0,
        "fallback_share": (sum(1 for e in rows if e.get("fallback")) / n) if n else 0.0,
        "profiles": dict(Counter(e.get("style", "legacy") for e in rows)),
    }


def _entropy(c: Counter) -> float:
    tot = sum(c.values())
    if tot <= 0 or len(c) <= 1:
        return 0.0
    h = -sum(v / tot * math.log(v / tot) for v in c.values())
    return h / math.log(len(c))
