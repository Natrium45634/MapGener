"""Units and field metadata of the water cycle (GWC 1.1, §2).

The canonical mass is kg of H2O. ``1 mm WE = 1 kg/m²`` at the reference fresh-water density
``RHO_W = 1000 kg/m³``. A depth in mm of water equivalent becomes a mass only together with
its area basis: ``M = depth_mm * A_basis``. A thickness comes back from a mass only with the
density and the area of the body that holds it: ``H = M / (rho * A_body)``.

A positive mass on a zero area is an error (unresolved geometry), never an infinite
thickness. NaN or infinite inputs are errors, never a silent zero.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

RHO_W = 1000.0  # kg/m3, reference fresh water (1 mm WE = 1 kg/m2)
RHO_SEA = 1028.0  # kg/m3, sea water (displacement of floating ice)
RHO_ICE = 917.0  # kg/m3, glacier ice
SECONDS_PER_YEAR = 365.25 * 86400.0  # the same year as cryo.handoff

BASES = ("cell", "land", "water", "body", "patch", "basin")
TIME_BASES = ("instant", "step", "monthly_mean", "annual_total", "spinup_cumulative")
QUALITY = ("ok", "legacy", "nonconservative", "prescribed", "blocked", "unknown")


class WaterUnitError(ValueError):
    """A unit or geometry contract is broken (NaN, negative area, mass on zero area)."""


def finite(name: str, value) -> np.ndarray:
    """``value`` as float64; raises on NaN or infinity (W05: no silent zero)."""
    a = np.asarray(value, dtype=np.float64)
    if not np.all(np.isfinite(a)):
        raise WaterUnitError(f"{name}: NaN or infinite value")
    return a


def mm_we_to_kg(depth_mm, area_m2) -> np.ndarray:
    """Mass (kg) of ``depth_mm`` of water equivalent on ``area_m2`` (its basis area)."""
    d = finite("depth_mm", depth_mm)
    a = finite("area_m2", area_m2)
    if np.any(a < 0):
        raise WaterUnitError("area_m2: negative area")
    return d * a  # 1 mm WE = 1 kg/m2


def kg_to_mm_we(mass_kg, area_m2) -> np.ndarray:
    """Water-equivalent depth (mm) of ``mass_kg`` spread on ``area_m2``."""
    m = finite("mass_kg", mass_kg)
    a = finite("area_m2", area_m2)
    _check_support(m, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, m / np.where(a > 0, a, 1.0), 0.0)


def thickness_m(mass_kg, density, area_body_m2) -> np.ndarray:
    """Physical thickness ``H = M / (rho * A_body)``; mass on zero area is an error (W04)."""
    m = finite("mass_kg", mass_kg)
    a = finite("area_body_m2", area_body_m2)
    rho = finite("density", density)
    if np.any(rho <= 0):
        raise WaterUnitError("density must be positive")
    _check_support(m, a)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a > 0, m / (rho * np.where(a > 0, a, 1.0)), 0.0)


def mass_from_thickness(h_m, density, area_body_m2) -> np.ndarray:
    """Inverse of :func:`thickness_m`."""
    return finite("h_m", h_m) * finite("density", density) * finite("area_body_m2", area_body_m2)


def _check_support(m: np.ndarray, a: np.ndarray) -> None:
    if np.any(a < 0):
        raise WaterUnitError("negative area")
    bad = (np.broadcast_to(a, np.broadcast(m, a).shape) <= 0) & (
        np.broadcast_to(m, np.broadcast(m, a).shape) > 0
    )
    if np.any(bad):
        raise WaterUnitError(f"positive mass on zero area in {int(bad.sum())} cell(s)")


@dataclass(frozen=True)
class FieldMeta:
    """Metadata every exported water field carries (§2)."""

    name: str
    unit: str
    basis: str
    time_basis: str
    owner: str
    revision: int
    density: float | None = None
    quality: str = "ok"
    valid_mask: str | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.basis not in BASES:
            raise WaterUnitError(f"{self.name}: unknown basis {self.basis!r}")
        if self.time_basis not in TIME_BASES:
            raise WaterUnitError(f"{self.name}: unknown time basis {self.time_basis!r}")
        if self.quality not in QUALITY:
            raise WaterUnitError(f"{self.name}: unknown quality {self.quality!r}")

    def to_dict(self) -> dict:
        d = {
            "name": self.name,
            "unit": self.unit,
            "basis": self.basis,
            "time_basis": self.time_basis,
            "owner": self.owner,
            "revision": self.revision,
            "density": self.density,
            "quality": self.quality,
            "valid_mask": self.valid_mask,
        }
        if self.note:
            d["note"] = self.note
        d.update(self.extra)
        return d
