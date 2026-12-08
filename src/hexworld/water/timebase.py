"""Time basis of the water cycle (GWC 1.1, §2).

A flux is a mass over an explicit interval. An :class:`Interval` has an id, an epoch and its
start and end in seconds; rates are kg/s or kg/yr of the same year as the cryosphere
(``365.25 d``). The cumulative history of a spin-up is a different time basis
(``spinup_cumulative``) and never a current flux (W39).
"""

from __future__ import annotations

from dataclasses import dataclass

from .units import SECONDS_PER_YEAR, TIME_BASES, WaterUnitError, finite


@dataclass(frozen=True)
class Interval:
    interval_id: str
    epoch: str
    start_s: float
    end_s: float
    time_basis: str = "step"

    def __post_init__(self):
        finite("interval bounds", [self.start_s, self.end_s])
        if self.end_s <= self.start_s:
            raise WaterUnitError(f"interval {self.interval_id}: end <= start")
        if self.time_basis not in TIME_BASES:
            raise WaterUnitError(f"interval {self.interval_id}: unknown time basis")

    @property
    def seconds(self) -> float:
        return float(self.end_s - self.start_s)

    @property
    def years(self) -> float:
        return self.seconds / SECONDS_PER_YEAR

    def kg_from_rate(self, kg_per_s):
        return finite("rate", kg_per_s) * self.seconds

    def rate_from_kg(self, kg):
        return finite("kg", kg) / self.seconds

    def is_current_flux(self) -> bool:
        return self.time_basis != "spinup_cumulative"

    @classmethod
    def years_from(cls, interval_id: str, epoch: str, start_yr: float, end_yr: float,
                   time_basis: str = "step") -> Interval:  # fmt: skip
        return cls(interval_id, epoch, start_yr * SECONDS_PER_YEAR, end_yr * SECONDS_PER_YEAR,
                   time_basis)  # fmt: skip
