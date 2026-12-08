"""Revisions, immutable snapshots and the coordinating water state (GWC 1.1, §2).

``WorldWaterState`` coordinates; it does not own arrays. Every reservoir has one owner that
books its fluxes in the :class:`~hexworld.water.ledger.WaterLedger`. Consumers receive an
immutable :class:`WaterSnapshot` with the ids of every revision it was made from
(water, terrain, cryo, climate, hydro, shore, geometry, forcing, time). A consumer states
the revisions it was built on; a snapshot of other revisions is refused (W11): no mixed
state. Only one canonical publication per epoch; a failed outer iteration rolls the ledger
back to its checkpoint, so no half-changed world is left behind (W12).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, replace
from types import MappingProxyType

import numpy as np

from .ledger import LedgerError, WaterLedger

REVISION_KEYS = ("terrain", "cryo", "climate", "hydro", "shore", "geometry", "forcing")


class StaleRevision(LedgerError):
    """A consumer was given a snapshot of other revisions than it was built on."""


@dataclass(frozen=True)
class Revisions:
    water: int = 0
    terrain: str = "none"
    cryo: str = "none"
    climate: str = "none"
    hydro: str = "none"
    shore: str = "none"
    geometry: str = "none"
    forcing: str = "none"
    time_id: str = "present"

    def as_dict(self) -> dict:
        return {
            "water": self.water,
            "terrain": self.terrain,
            "cryo": self.cryo,
            "climate": self.climate,
            "hydro": self.hydro,
            "shore": self.shore,
            "geometry": self.geometry,
            "forcing": self.forcing,
            "time_id": self.time_id,
        }


@dataclass(frozen=True)
class WaterSnapshot:
    snapshot_id: str
    revisions: Revisions
    stocks: MappingProxyType  # rid -> read-only float64 array (kg per cell)
    owners: MappingProxyType  # rid -> owner
    mode: str
    quality: str  # ok | legacy | nonconservative | prescribed
    budget: dict = field(default_factory=dict)

    def stock(self, rid: str) -> np.ndarray:
        return self.stocks[rid]

    def require(self, **expected) -> None:
        """Raise :class:`StaleRevision` when any stated revision differs (W11)."""
        have = self.revisions.as_dict()
        diff = {k: (v, have.get(k)) for k, v in expected.items() if have.get(k) != v}
        unknown = [k for k in expected if k not in have]
        if unknown:
            raise StaleRevision(f"unknown revision keys {unknown}")
        if diff:
            raise StaleRevision(
                "mixed state refused: "
                + ", ".join(f"{k} wanted {w!r}, snapshot has {h!r}" for k, (w, h) in diff.items())
            )


def _frozen(a: np.ndarray) -> np.ndarray:
    b = np.array(a, dtype=np.float64, copy=True)
    b.setflags(write=False)
    return b


class WorldWaterState:
    """Coordinator: the ledger, the input revisions and the published snapshots."""

    def __init__(self, ledger: WaterLedger, revisions: Revisions | None = None,
                 legacy: bool = False):  # fmt: skip
        self.ledger = ledger
        self.inputs = revisions or Revisions()
        self.legacy = bool(legacy)
        self.published: dict[str, WaterSnapshot] = {}  # time_id -> canonical snapshot

    def set_inputs(self, **changes) -> None:
        """A new revision of an input (terrain, cryo, ...): earlier snapshots go stale."""
        bad = [k for k in changes if k not in REVISION_KEYS and k != "time_id"]
        if bad:
            raise LedgerError(f"unknown input revisions {bad}")
        self.inputs = replace(self.inputs, **changes)

    def revisions(self) -> Revisions:
        return replace(self.inputs, water=self.ledger.revision)

    def quality(self) -> str:
        if self.legacy:
            return "legacy"
        if self.ledger.mode == "prescribed_forcing":
            return "prescribed"
        return "ok"

    def snapshot(self, budget: bool = True) -> WaterSnapshot:
        rev = self.revisions()
        stocks = {rid: _frozen(v) for rid, v in self.ledger.stock.items()}
        h = hashlib.sha256(json.dumps(rev.as_dict(), sort_keys=True).encode())
        for rid in sorted(stocks):
            h.update(rid.encode())
            h.update(stocks[rid].tobytes())
        return WaterSnapshot(
            snapshot_id=h.hexdigest()[:20],
            revisions=rev,
            stocks=MappingProxyType(stocks),
            owners=MappingProxyType({k: r.owner for k, r in self.ledger.reservoirs.items()}),
            mode=self.ledger.mode,
            quality=self.quality(),
            budget=self.ledger.residuals() if budget else {},
        )

    def publish(self) -> WaterSnapshot:
        """The one canonical snapshot of the current epoch (``time_id``)."""
        t = self.inputs.time_id
        if t in self.published:
            raise LedgerError(f"epoch {t!r} already has a canonical publication")
        snap = self.snapshot()
        self.published[t] = snap
        return snap

    def iterate(self, step) -> bool:
        """Run one outer iteration ``step(ledger)``; on any exception roll the ledger back
        and re-raise, so a failed iteration leaves the state as it was (W12)."""
        cp = self.ledger.checkpoint()
        try:
            step(self.ledger)
        except BaseException:
            self.ledger.rollback(cp)
            raise
        return True
