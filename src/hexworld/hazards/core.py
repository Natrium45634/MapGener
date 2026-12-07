"""Shared semantics of the natural-hazards atlas (TZ Natural Hazards 1.0, HAZ-01 / HAZ-02).

Five different things are never mixed in one number:

* **susceptibility** - a unitless index of how prone a hex is (no time, no frequency);
* **rate** ``lambda`` - expected events per year that reach a threshold at the hex;
* **probability** ``P_T`` - chance of at least one such event in ``T`` model years,
  ``P_T = 1 - exp(-lambda T)`` for a Poisson process (``lambda = .02``, ``T = 50`` ->
  ``.63212056``);
* **intensity** - a physical amount at the hex for a stated event or climatology
  (kg/m^2 of ash, m/s of wind, g of ground acceleration);
* **impact** - what the intensity does to soils, plants or terrain (signed).

``NaN`` means *unknown* (an input is missing) and is kept apart from zero (*nothing
reaches the hex*); hexes where a hazard cannot occur at all (ash on the deep sea floor,
dust from a glacier) are *not applicable* and carry their own quality code. A hazard of
less than a hex is reported as the ``affected_fraction`` of the hex area
(1 km^2 of a 541.266 km^2 hex is ``0.0018475``), never as the whole hex.

The atlas only reads the generated world: building it never changes a layer of the
project (H09). Randomness comes from named streams ``hazards/<module>`` of the world seed.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

#: Quality code of a field value (``field_quality_code``).
Q_MODEL = 0  # computed by a stated physical model with conserved budgets
Q_PROXY = 1  # a calibrated or physically motivated proxy (rate or intensity)
Q_INDEX = 2  # an uncalibrated susceptibility index: no frequency, no percent
Q_MISSING = 3  # an input is missing: unknown, drawn hatched
Q_NOT_APPLICABLE = 4  # the hazard cannot happen here (masked)

QUALITY_NAMES = {
    Q_MODEL: "model",
    Q_PROXY: "proxy",
    Q_INDEX: "susceptibility_index",
    Q_MISSING: "missing_input",
    Q_NOT_APPLICABLE: "not_applicable",
}

KINDS = ("susceptibility", "rate", "probability", "intensity", "impact", "index", "mask", "count")
TIME_BASES = ("climatology", "scenario", "historical_simulation", "static")

SECONDS_PER_YEAR = 365.25 * 86400.0


def prob_from_rate(rate_per_yr, horizon_yr):
    """``P = 1 - exp(-lambda T)``: chance of at least one event in ``T`` years (H04)."""
    lam = np.asarray(rate_per_yr, dtype=np.float64)
    return -np.expm1(-np.maximum(lam, 0.0) * float(horizon_yr))


def rate_from_prob(p, horizon_yr):
    """The Poisson rate that gives probability ``p`` in ``horizon_yr`` years."""
    p = np.asarray(p, dtype=np.float64)
    return -np.log1p(-np.clip(p, 0.0, 1.0 - 1e-15)) / float(horizon_yr)


def return_period_yr(p, horizon_yr):
    """Mean return period of the level exceeded with probability ``p`` in ``horizon_yr``:
    10 % in 50 years -> 474.6 years, 2 % in 50 years -> 2474.9 years (S07)."""
    return 1.0 / rate_from_prob(p, horizon_yr)


def affected_fraction(area_km2, hex_area_km2):
    """Share of the hex covered by a footprint of ``area_km2`` (H07), within ``[0, 1]``."""
    return np.clip(np.asarray(area_km2, dtype=np.float64) / float(hex_area_km2), 0.0, 1.0)


def load_on_hex_kg_m2(mass_kg, hex_area_km2):
    """Mass spread evenly over one hex: 5e8 kg on 541.266 km^2 -> 0.924 kg/m^2 (V09)."""
    return float(mass_kg) / (float(hex_area_km2) * 1.0e6)


@dataclass
class HazardField:
    """One numeric layer of the atlas with everything needed to read it honestly."""

    name: str
    data: np.ndarray  # (H, W), (12, H, W) or (K, H, W)
    units: str
    kind: str
    basis: str = "climatology"  # climatology | scenario | historical_simulation | static
    quality: int = Q_PROXY
    title: str = ""
    note: str = ""
    thresholds: tuple = ()  # for (K, H, W) fields: the threshold of each slice
    threshold_units: str = ""
    horizon_yr: float | None = None
    probability_basis: str = ""  # annual | per_horizon | conditional_on_event
    #: How a hex value relates to the hex: mean_over_hex | max_in_hex | mean_over_affected
    hex_statistic: str = "mean_over_hex"
    quality_map: np.ndarray | None = field(default=None, repr=False)

    def meta(self) -> dict:
        d = {
            "name": self.name,
            "units": self.units,
            "kind": self.kind,
            "basis": self.basis,
            "quality": QUALITY_NAMES.get(self.quality, str(self.quality)),
            "title": self.title,
            "note": self.note,
            "shape": list(np.shape(self.data)),
            "dtype": str(np.asarray(self.data).dtype),
            "hex_statistic": self.hex_statistic,
        }
        if self.thresholds:
            d["thresholds"] = [float(t) for t in self.thresholds]
            d["threshold_units"] = self.threshold_units
        if self.horizon_yr is not None:
            d["horizon_yr"] = float(self.horizon_yr)
        if self.probability_basis:
            d["probability_basis"] = self.probability_basis
        return d


@dataclass
class Ledger:
    """Mass budget of a transported material: emitted = land + water + boundary + airborne."""

    material: str
    emitted_kg: float = 0.0
    land_kg: float = 0.0
    water_kg: float = 0.0
    boundary_out_kg: float = 0.0
    airborne_kg: float = 0.0
    #: Mass below an atlas cut-off, not placed on the map (stated, not lost).
    truncated_kg: float = 0.0

    FIELDS = ("emitted_kg", "land_kg", "water_kg", "boundary_out_kg", "airborne_kg", "truncated_kg")

    def add(self, other: Ledger, weight: float = 1.0) -> None:
        for f in self.FIELDS:
            setattr(self, f, getattr(self, f) + weight * getattr(other, f))

    @property
    def residual_kg(self) -> float:
        return self.emitted_kg - (
            self.land_kg
            + self.water_kg
            + self.boundary_out_kg
            + self.airborne_kg
            + self.truncated_kg
        )

    def relative_residual(self, floor_kg: float = 1.0) -> float:
        return abs(self.residual_kg) / max(self.emitted_kg, floor_kg)

    def to_dict(self) -> dict:
        return {
            "material": self.material,
            "emitted_kg": self.emitted_kg,
            "deposited_land_kg": self.land_kg,
            "deposited_water_kg": self.water_kg,
            "boundary_out_kg": self.boundary_out_kg,
            "airborne_kg": self.airborne_kg,
            "truncated_below_cut_kg": self.truncated_kg,
            "residual_kg": self.residual_kg,
            "relative_residual": self.relative_residual(),
        }


def wraps_east_west(project) -> bool:
    """A whole-planet map is closed east-west: material leaving one edge enters the other.
    Every other map is an open window (H06): what leaves is ``boundary_out``."""
    return getattr(getattr(project, "config", None), "mode", "") == "planet"


def gaussian_kernel(layout, x0_km, y0_km, sigma_km, *, wrap=False, radius_km=None):
    """Weights of a 2-D Gaussian at ``(x0, y0)`` on the hex lattice, summing to one.

    The lattice is extended past the map edges so that the share falling outside stays
    outside (``boundary``) instead of being squeezed back into the map. Returns
    ``(flat_index, weight)`` of the hexes inside the map and the weight outside.
    A footprint narrower than a hex goes to the hex under the point whole."""
    s = float(layout.spacing_km)
    r = layout.radius
    sig = float(sigma_km)
    if sig < 0.35 * s:
        c, w = layout.world_to_offset(x0_km, y0_km)
        c, w = int(c), int(w)
        if wrap:
            c %= layout.width
        if layout.inside(c, w):
            return np.array([w * layout.width + c]), np.array([1.0]), 0.0
        return np.zeros(0, dtype=np.int64), np.zeros(0), 1.0
    rad = 4.0 * sig if radius_km is None else min(float(radius_km), 4.0 * sig)
    rad = max(rad, s)
    c_lo = int(np.floor((x0_km - rad - layout.x0 - r) / (1.5 * r))) - 1
    c_hi = int(np.ceil((x0_km + rad - layout.x0 - r) / (1.5 * r))) + 1
    r_lo = int(np.floor((y0_km - rad - layout.y0) / s)) - 1
    r_hi = int(np.ceil((y0_km + rad - layout.y0) / s)) + 1
    cols = np.arange(c_lo, c_hi + 1, dtype=np.int64)[None, :]
    rows = np.arange(r_lo, r_hi + 1, dtype=np.int64)[:, None]
    x, y = layout.center(cols, rows)
    x = np.broadcast_to(x, (rows.size, cols.size))
    d2 = (x - x0_km) ** 2 + (y - y0_km) ** 2
    w = np.exp(-0.5 * d2 / (sig * sig))
    w[d2 > rad * rad] = 0.0
    total = w.sum()
    if total <= 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0), 1.0
    w /= total
    cc = np.broadcast_to(cols, w.shape)
    rr = np.broadcast_to(rows, w.shape)
    if wrap:
        cc = cc % layout.width
    keep = (w > 0) & (cc >= 0) & (cc < layout.width) & (rr >= 0) & (rr < layout.height)
    inside_w = w[keep]
    idx = rr[keep] * layout.width + cc[keep]
    return idx.astype(np.int64), inside_w, float(max(0.0, 1.0 - inside_w.sum()))


def hexes_within(layout, x0_km, y0_km, radius_km, *, wrap=False):
    """Flat indices and centre distances (km) of the map hexes within ``radius_km``;
    the hex under the point is always included (distance 0 if inside the map)."""
    s = float(layout.spacing_km)
    r = layout.radius
    rad = max(float(radius_km), 0.0)
    c_lo = int(np.floor((x0_km - rad - layout.x0 - r) / (1.5 * r))) - 1
    c_hi = int(np.ceil((x0_km + rad - layout.x0 - r) / (1.5 * r))) + 1
    r_lo = max(int(np.floor((y0_km - rad - layout.y0) / s)) - 1, 0)
    r_hi = min(int(np.ceil((y0_km + rad - layout.y0) / s)) + 1, layout.height - 1)
    if not wrap:
        c_lo, c_hi = max(c_lo, 0), min(c_hi, layout.width - 1)
    if c_lo > c_hi or r_lo > r_hi:
        return np.zeros(0, dtype=np.int64), np.zeros(0)
    cols = np.arange(c_lo, c_hi + 1, dtype=np.int64)[None, :]
    rows = np.arange(r_lo, r_hi + 1, dtype=np.int64)[:, None]
    x, y = layout.center(cols, rows)
    x = np.broadcast_to(x, (rows.size, cols.size))
    d = np.hypot(x - x0_km, y - y0_km)
    c0, r0 = layout.world_to_offset(x0_km, y0_km)
    keep = d <= max(rad, 0.0)
    cc = np.broadcast_to(cols, d.shape) % layout.width if wrap else np.broadcast_to(cols, d.shape)
    rr = np.broadcast_to(rows, d.shape)
    keep |= (cc == int(c0) % (layout.width if wrap else 10**9)) & (rr == int(r0))
    idx = (rr[keep] * layout.width + cc[keep]).astype(np.int64)
    return idx, d[keep]


def stable_key(*parts) -> str:
    """Deterministic key of the parts (never Python's salted ``hash``)."""
    h = hashlib.sha256()
    for p in parts:
        if isinstance(p, np.ndarray):
            h.update(str(p.dtype).encode())
            h.update(str(p.shape).encode())
            h.update(np.ascontiguousarray(p).tobytes())
        else:
            h.update(json.dumps(p, sort_keys=True, default=str).encode())
        h.update(b"|")
    return h.hexdigest()[:16]


def hex_neighbour_max(values: np.ndarray, layout) -> np.ndarray:
    """Maximum of each hex and its six neighbours (a one-hex dilation)."""
    from ..stages.raster import neighbor_index

    flat = values.ravel()
    out = flat.copy()
    for d in range(6):
        nb, valid = neighbor_index(layout, d)
        nbv = np.where(valid.ravel(), flat[nb.ravel()], out)
        out = np.maximum(out, nbv)
    return out.reshape(values.shape)
