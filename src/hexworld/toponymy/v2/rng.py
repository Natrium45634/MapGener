"""Deterministic per-object random streams of Toponymy 2.0 (TZ §12).

A stream is ``H(name_seed, algorithm_version, feature_id, stage_id, attempt)``: SHA-256 over
a stable serialisation, then a Mersenne Twister seeded with the digest. Only
``random.Random.random()`` is used (its output for an integer seed is stable across Python
versions); every other draw is derived from it here, so the stream never depends on
``hash()``, dict order, the thread count or the UI language."""

from __future__ import annotations

import hashlib
import random

#: algorithm version that enters every stream (changing it renames every v2 object)
ALGORITHM_VERSION = "2.0.1"  # 2.0.1: every display carries a geographic term
#: version of this pseudo-random construction (recorded in the registry)
PRNG_VERSION = "sha256-mt19937/1"


def digest(*parts) -> bytes:
    h = hashlib.sha256()
    for p in parts:
        b = str(p).encode("utf-8")
        h.update(len(b).to_bytes(4, "little"))
        h.update(b)
    return h.digest()


def derive_name_seed(world_seed: str) -> str:
    """Default ``name_seed``: a stable hash of the world seed and a module constant."""
    return digest("toponymy-v2/name_seed", world_seed).hex()[:16]


class Rand:
    """A small deterministic stream: ``Rand(name_seed, feature_id, stage, attempt)``."""

    __slots__ = ("_r",)

    def __init__(self, *parts):
        self._r = random.Random(int.from_bytes(digest(ALGORITHM_VERSION, *parts), "big"))

    def random(self) -> float:
        return self._r.random()

    def below(self, n: int) -> int:
        return min(int(self._r.random() * n), n - 1) if n > 0 else 0

    def chance(self, p: float) -> bool:
        return self._r.random() < p

    def uniform(self, lo: float, hi: float) -> float:
        return lo + (hi - lo) * self._r.random()

    def pick(self, seq):
        return seq[self.below(len(seq))]

    def weighted(self, items):
        """``items``: sequence of ``(value, weight)`` in a stable order; weights >= 0."""
        tot = 0.0
        for _, w in items:
            tot += max(float(w), 0.0)
        if tot <= 0.0:
            return items[0][0] if items else None
        x = self._r.random() * tot
        for v, w in items:
            x -= max(float(w), 0.0)
            if x < 0.0:
                return v
        return items[-1][0]

    def shuffled(self, seq) -> list:
        out = list(seq)
        for i in range(len(out) - 1, 0, -1):
            j = self.below(i + 1)
            out[i], out[j] = out[j], out[i]
        return out
