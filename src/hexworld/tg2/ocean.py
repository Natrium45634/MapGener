"""TG2 M1: normal ocean basement depth from crustal age (TZ TG2 §5.5, codex 267).

GDH1 (Stein & Stein 1992), water depth in metres, positive down::

    d = 2600 + 365 sqrt(t)                 t <= 20 Ma
    d = 5651 - 2473 exp(-0.0278 t)         t >  20 Ma

The two branches meet with a small jump at 20 Ma (~5 m); ``gdh1_depth`` keeps the
published branches and ``JUMP_20MA_M`` documents the mismatch. The law is for normal
oceanic basement only: shelves, trenches, plateaus and sediment are separate mechanisms.

``legacy_depth`` is the law of the current generator (``stages/ocean.py``):
``2600 + 350 sqrt(min(t, 120))`` - a half-space cooling law without plate flattening, so
old floor keeps deepening until the 120 Ma cap.
"""

from __future__ import annotations

import numpy as np


def gdh1_depth(age_ma):
    t = np.clip(np.asarray(age_ma, dtype=np.float64), 0.0, None)
    young = 2600.0 + 365.0 * np.sqrt(t)
    old = 5651.0 - 2473.0 * np.exp(-0.0278 * t)
    return np.where(t <= 20.0, young, old)


JUMP_20MA_M = float((5651.0 - 2473.0 * np.exp(-0.0278 * 20.0)) - (2600.0 + 365.0 * np.sqrt(20.0)))


def legacy_depth(age_ma):
    t = np.clip(np.asarray(age_ma, dtype=np.float64), 0.0, 120.0)
    return 2600.0 + 350.0 * np.sqrt(t)


def compare_table(ages=(0, 5, 10, 20, 40, 60, 80, 100, 120, 150, 180)):
    return [
        dict(
            age_ma=a,
            gdh1_m=float(gdh1_depth(a)),
            legacy_m=float(legacy_depth(a)),
            legacy_minus_gdh1_m=float(legacy_depth(a) - gdh1_depth(a)),
        )
        for a in ages
    ]
