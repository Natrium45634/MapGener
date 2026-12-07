"""Local landforms: a hex adaptation of geomorphons (GM-03 §3.3) [M/A].

Method basis: Jasiewicz & Stepinski (2013); GRASS ``r.geomorphon`` (eight azimuths,
ternary up/down/flat pattern, ten idealised forms). This is **not** GRASS: the hex grid
has six true azimuths 60 deg apart, and a ray of ``k`` steps along an axial direction is
the hex at physical distance ``k * d`` (exact, no interpolation). For every direction the
largest elevation angle (up) and depression angle (down) along the ray up to
``search_km`` are taken; the direction is ``+`` (terrain rises) when the up angle exceeds
the flatness threshold and the down angle, ``-`` symmetrically, ``0`` otherwise. Rays
stop at the first non-land hex: the sea is never "lower terrain" (T24); a direction with
no land sample is unknown.

The form follows from the counts (lower ``m``, higher ``p``) through an own 6-direction
table built to be inversion-symmetric (peak <-> pit, ridge <-> valley, shoulder <->
footslope, spur <-> hollow, slope and flat self-inverse) - the square 8-tuple table is not
copied. Counts are rotation-invariant by construction; the raw base-3 pattern is kept for
research (``pattern``).

A geomorphon peak is a local form, not a named summit; a pit is not a lake.
"""

from __future__ import annotations

import numpy as np

FORMS = (
    "unknown",
    "flat",
    "peak",
    "ridge",
    "shoulder",
    "spur",
    "slope",
    "hollow",
    "footslope",
    "valley",
    "pit",
)
FORMS_RU = {
    "unknown": "нет данных",
    "flat": "равнина (плоско)",
    "peak": "вершина",
    "ridge": "гребень",
    "shoulder": "бровка",
    "spur": "отрог",
    "slope": "склон",
    "hollow": "ложбина",
    "footslope": "подножие",
    "valley": "долина",
    "pit": "замкнутое понижение",
}
FORM_COLORS = {
    "unknown": (150, 150, 150),
    "flat": (220, 220, 200),
    "peak": (120, 0, 0),
    "ridge": (200, 40, 40),
    "shoulder": (240, 150, 110),
    "spur": (230, 110, 60),
    "slope": (250, 220, 120),
    "hollow": (150, 200, 230),
    "footslope": (190, 220, 170),
    "valley": (60, 120, 200),
    "pit": (20, 40, 120),
}
FORM_CODE = {f: i for i, f in enumerate(FORMS)}

_T = {
    0: ("flat", "flat", "footslope", "footslope", "valley", "valley", "pit"),
    1: ("flat", "flat", "footslope", "hollow", "valley", "valley"),
    2: ("shoulder", "shoulder", "slope", "hollow", "hollow"),
    3: ("shoulder", "spur", "spur", "slope"),
    4: ("ridge", "ridge", "spur"),
    5: ("ridge", "ridge"),
    6: ("peak",),
}
#: (m lower, p higher) -> form code
TABLE = np.zeros((7, 7), dtype=np.uint8)
for _m, _row in _T.items():
    for _p, _f in enumerate(_row):
        TABLE[_m, _p] = FORM_CODE[_f]

SEARCH_KM = 100.0
FLAT_DEG = 0.3


def geomorphons(z, land, g, search_km=SEARCH_KM, flat_deg=FLAT_DEG) -> dict:
    """Form code (uint8, FORMS index), counts and raw base-3 pattern for every hex."""
    n = g.n
    zz = np.where(land, z, np.nan).ravel().astype(np.float64)
    lm = (land & np.isfinite(z)).ravel()
    k_max = max(1, int(round(search_km / g.spacing_km)))
    tan_flat = np.tan(np.radians(flat_deg))
    plus = np.zeros(n, np.int8)
    minus = np.zeros(n, np.int8)
    unknown = np.zeros(n, np.int8)
    pattern = np.zeros(n, np.uint16)
    plus_bits = np.zeros(n, np.uint8)
    d_m = g.spacing_km * 1000.0
    for d in range(6):
        up = np.full(n, -np.inf)
        down = np.full(n, -np.inf)
        alive = lm.copy()
        seen = np.zeros(n, bool)
        for k in range(1, k_max + 1):
            j = g.ray(d, k)
            ok = alive & (j >= 0)
            ok[ok] &= lm[j[ok]]
            alive = ok  # the ray stops at the first non-land hex
            if not ok.any():
                break
            t = np.full(n, np.nan)
            t[ok] = (zz[j[ok]] - zz[ok]) / (k * d_m)
            up = np.where(ok, np.maximum(up, t), up)
            down = np.where(ok, np.maximum(down, -t), down)
            seen |= ok
        dp = seen & (up > tan_flat) & (up > down)
        dn = seen & (down > tan_flat) & (down >= up) & ~dp
        plus += dp
        plus_bits |= (dp.astype(np.uint8) << d).astype(np.uint8)
        minus += dn
        unknown += lm & ~seen
        tern = np.where(dp, 2, np.where(dn, 0, 1)).astype(np.uint16)
        pattern += tern * (3**d)
    form = TABLE[np.clip(minus, 0, 6), np.clip(plus, 0, 6)]
    form = np.where(lm, form, 0)
    form = np.where(lm & (unknown >= 4), 0, form)  # too few directions on land
    shape = z.shape
    return {
        "form": form.reshape(shape).astype(np.uint8),
        "plus": plus.reshape(shape),
        "minus": minus.reshape(shape),
        "unknown_dirs": unknown.reshape(shape),
        "pattern": np.where(lm, pattern, 0).reshape(shape),
        "plus_bits": np.where(lm, plus_bits, 0).reshape(shape).astype(np.uint8),
        "search_km": float(k_max * g.spacing_km),
        "flat_deg": float(flat_deg),
    }


def corridor(plus_bits) -> np.ndarray:
    """True where terrain rises in at least three directions while an opposite pair of
    directions stays open (not higher): an elongated low axis (valley corridor)."""
    b = plus_bits.astype(np.int64)
    cnt = sum((b >> d) & 1 for d in range(6))
    open_pair = np.zeros(b.shape, bool)
    for d in range(3):
        open_pair |= (((b >> d) & 1) == 0) & (((b >> (d + 3)) & 1) == 0)
    return (cnt >= 3) & open_pair


def enclosure(z, land, g, search_km=600.0, rise_m=250.0) -> np.ndarray:
    """Number of the six directions (0..6) in which land within ``search_km`` rises more
    than ``rise_m`` above the hex: the rim of a basin. Rays stop at the first non-land hex
    (the sea is no rim)."""
    n = g.n
    zz = np.where(land, z, np.nan).ravel().astype(np.float64)
    lm = (land & np.isfinite(z)).ravel()
    k_max = max(1, int(round(search_km / g.spacing_km)))
    out = np.zeros(n, np.int8)
    for d in range(6):
        best = np.full(n, -np.inf)
        alive = lm.copy()
        for k in range(1, k_max + 1):
            j = g.ray(d, k)
            ok = alive & (j >= 0)
            ok[ok] &= lm[j[ok]]
            alive = ok
            if not ok.any():
                break
            best[ok] = np.maximum(best[ok], zz[j[ok]] - zz[ok])
        out += lm & (best > rise_m)
    return out.reshape(z.shape)
