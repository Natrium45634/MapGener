"""Transfer ledger of the water cycle (GWC 1.1, §2-§3).

Every reservoir has exactly one owner (a module name). The ledger holds the stock of each
reservoir (kg per cell, float64) and the journal of the transfers between them; it is the
place where an owner books its fluxes, not a second copy of the owner's physics.

A transfer moves ``kg`` from a source to a target over one interval for one process. It is
booked as a mirrored debit and credit. Transfers are grouped into transactions with a unique
id: a transaction is validated in full and applied atomically (all or nothing), and a
transaction id that was committed is never applied again (W06). A transfer larger than the
available stock is an error, or is limited to the stock with the shortfall booked, never a
negative reservoir (W07).

External reservoirs (``kind="external"``) have no stock: what enters from them is
``external_in``, what leaves into them ``external_out``. Which external reservoirs a ledger
accepts depends on its mode:

* ``closed_world`` — none (a fixed H2O inventory; only declared numerical corrections);
* ``open_region`` — boundary reservoirs (rivers, vapour, ice, groundwater across the edge);
* ``isolated_test`` — none (an analytic bath);
* ``prescribed_forcing`` — boundary and ``forcing`` reservoirs; the forcing residual is
  published, and the result is never called a closed planetary cycle.

Per reservoir ``M_end = M_start + in - out + external_in - external_out``; the residual of
an owner's actual stock against that is reported with the throughput-based denominator of
§3, so that a giant ocean cannot hide a small loss (W10).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from .units import finite

MODES = ("closed_world", "open_region", "isolated_test", "prescribed_forcing")
EXTERNAL_KINDS = ("boundary", "forcing")
#: what an external reservoir of each kind may be used for in each mode
ALLOWED_EXTERNAL = {
    "closed_world": (),
    "open_region": ("boundary",),
    "isolated_test": (),
    "prescribed_forcing": ("boundary", "forcing"),
}


class LedgerError(RuntimeError):
    """A transfer or transaction breaks the ledger contract; nothing was applied."""


class ReplayedTransaction(LedgerError):
    """The transaction id was already committed (W06)."""


@dataclass
class Reservoir:
    rid: str
    owner: str
    n: int  # cells (1 for a lumped reservoir)
    kind: str = "internal"  # internal | external
    external_kind: str | None = None  # boundary | forcing (external only)
    phase: str = "liquid"
    note: str = ""


@dataclass
class Transfer:
    source: str
    target: str
    kg: np.ndarray  # (k,) kg over the interval, >= 0
    interval_id: str
    process_id: str
    src_cells: np.ndarray | None = None  # (k,) cells of the source (None: 0..k-1)
    dst_cells: np.ndarray | None = None  # (k,) cells of the target (None: 0..k-1)
    revisions: dict = field(default_factory=dict)


def transaction_id(*parts) -> str:
    """Deterministic id of a transaction from its identifying parts."""
    key = json.dumps([str(p) for p in parts])
    return hashlib.sha256(key.encode()).hexdigest()[:24]


class WaterLedger:
    """Stocks, transactions and residuals of the water reservoirs."""

    def __init__(self, mode: str = "closed_world", overdraw: str = "error"):
        if mode not in MODES:
            raise LedgerError(f"unknown mode {mode!r}")
        if overdraw not in ("error", "limit"):
            raise LedgerError("overdraw must be 'error' or 'limit'")
        self.mode = mode
        self.overdraw = overdraw
        self.reservoirs: dict[str, Reservoir] = {}
        self.stock: dict[str, np.ndarray] = {}
        self.start: dict[str, np.ndarray] = {}
        self.flow_in: dict[str, float] = {}
        self.flow_out: dict[str, float] = {}
        self.external_in = 0.0
        self.external_out = 0.0
        self.external_by: dict[str, float] = {}
        self.throughput = 0.0
        self.committed: list[str] = []
        self._committed_set: set[str] = set()
        self.journal: list[dict] = []
        self.corrections: list[dict] = []
        self.shortfalls: list[dict] = []
        self.revision = 0

    # ------------------------------------------------------------------ reservoirs
    def add_reservoir(
        self,
        rid: str,
        owner: str,
        n: int = 1,
        initial_kg=None,
        *,
        phase: str = "liquid",
        external: str | None = None,
        note: str = "",
    ) -> Reservoir:
        if rid in self.reservoirs:
            raise LedgerError(f"reservoir {rid!r} already has an owner")
        if external is not None:
            if external not in EXTERNAL_KINDS:
                raise LedgerError(f"unknown external kind {external!r}")
            r = Reservoir(rid, owner, 1, "external", external, phase, note)
            self.reservoirs[rid] = r
            self.external_by[rid] = 0.0
            return r
        r = Reservoir(rid, owner, int(n), "internal", None, phase, note)
        m0 = np.zeros(r.n) if initial_kg is None else finite(rid, initial_kg).reshape(-1).copy()
        if m0.size == 1 and r.n > 1:
            m0 = np.full(r.n, float(m0[0]))
        if m0.size != r.n:
            raise LedgerError(f"{rid}: initial stock has {m0.size} cells, expected {r.n}")
        if np.any(m0 < 0):
            raise LedgerError(f"{rid}: negative initial stock")
        self.reservoirs[rid] = r
        self.stock[rid] = m0
        self.start[rid] = m0.copy()
        self.flow_in[rid] = 0.0
        self.flow_out[rid] = 0.0
        return r

    def total_kg(self, rid: str | None = None) -> float:
        if rid is not None:
            return float(self.stock[rid].sum())
        return float(sum(float(v.sum()) for v in self.stock.values()))

    # ------------------------------------------------------------------ transactions
    def commit(self, tx_id: str, transfers: list[Transfer]) -> dict:
        """Validate every transfer, then apply all of them; raises without changing
        anything when one is invalid. A replayed ``tx_id`` raises
        :class:`ReplayedTransaction` and changes nothing."""
        if tx_id in self._committed_set:
            raise ReplayedTransaction(f"transaction {tx_id} already committed")
        plan = [self._prepare(t) for t in transfers]
        # overdraw check on the net debit of the whole transaction, per source cell
        debit: dict[str, np.ndarray] = {}
        for p in plan:
            if p["src_internal"]:
                d = debit.setdefault(p["source"], np.zeros(self.reservoirs[p["source"]].n))
                np.add.at(d, p["src_cells"], p["kg"])
        credit: dict[str, np.ndarray] = {}
        for p in plan:
            if p["dst_internal"]:
                c = credit.setdefault(p["target"], np.zeros(self.reservoirs[p["target"]].n))
                np.add.at(c, p["dst_cells"], p["kg"])
        scale: dict[str, np.ndarray] = {}
        for rid, d in debit.items():
            avail = self.stock[rid]
            over = d > avail * (1.0 + 1e-15) + 1e-300
            if np.any(over):
                if self.overdraw == "error":
                    i = int(np.argmax(np.where(over, d - avail, -np.inf)))
                    raise LedgerError(
                        f"{tx_id}: debit {d[i]:.6g} kg > stock {avail[i]:.6g} kg of {rid}[{i}]"
                    )
                s = np.ones_like(d)
                s[over] = avail[over] / d[over]
                scale[rid] = s
        shortfall = []
        if scale:
            for p in plan:
                s = scale.get(p["source"]) if p["src_internal"] else None
                if s is not None:
                    want = p["kg"]
                    p["kg"] = want * s[p["src_cells"]]
                    lost = float((want - p["kg"]).sum())
                    if lost > 0:
                        shortfall.append(
                            {"tx": tx_id, "source": p["source"], "process": p["process"],
                             "requested_kg": float(want.sum()), "shortfall_kg": lost}
                        )  # fmt: skip
        # apply (cannot fail any more)
        moved = 0.0
        for p in plan:
            kg = p["kg"]
            tot = float(kg.sum())
            if p["src_internal"]:
                np.subtract.at(self.stock[p["source"]], p["src_cells"], kg)
                self.flow_out[p["source"]] += tot
            else:
                self.external_in += tot
                self.external_by[p["source"]] -= tot
            if p["dst_internal"]:
                np.add.at(self.stock[p["target"]], p["dst_cells"], kg)
                self.flow_in[p["target"]] += tot
            else:
                self.external_out += tot
                self.external_by[p["target"]] += tot
            moved += tot
            self.journal.append(
                {"tx": tx_id, "entry": "debit", "reservoir": p["source"], "kg": -tot,
                 "process": p["process"], "interval": p["interval"]}
            )  # fmt: skip
            self.journal.append(
                {"tx": tx_id, "entry": "credit", "reservoir": p["target"], "kg": tot,
                 "process": p["process"], "interval": p["interval"]}
            )  # fmt: skip
        for rid in debit:  # round-off of a full withdrawal must not leave -1e-30
            s = self.stock[rid]
            np.maximum(s, 0.0, out=s)
        self.throughput += moved
        self.shortfalls.extend(shortfall)
        self.committed.append(tx_id)
        self._committed_set.add(tx_id)
        self.revision += 1
        return {"tx": tx_id, "transfers": len(plan), "kg": moved, "shortfall": shortfall,
                "revision": self.revision}  # fmt: skip

    def transfer(self, tx_id: str, source: str, target: str, kg, interval_id: str,
                 process_id: str, src_cells=None, dst_cells=None, **revisions) -> dict:  # fmt: skip
        """One transfer as its own transaction."""
        t = Transfer(source, target, kg, interval_id, process_id, src_cells, dst_cells, revisions)
        return self.commit(tx_id, [t])

    def _prepare(self, t: Transfer) -> dict:
        for rid in (t.source, t.target):
            if rid not in self.reservoirs:
                raise LedgerError(f"unknown reservoir {rid!r}")
        if t.source == t.target:
            raise LedgerError(f"transfer from {t.source} to itself")
        if not t.interval_id or not t.process_id:
            raise LedgerError("a transfer needs an interval id and a process id")
        kg = finite(f"{t.process_id} kg", t.kg).reshape(-1)
        if np.any(kg < 0):
            raise LedgerError(f"{t.process_id}: negative transfer (book it the other way)")
        rs, rt = self.reservoirs[t.source], self.reservoirs[t.target]
        for r in (rs, rt):
            if r.kind == "external" and r.external_kind not in ALLOWED_EXTERNAL[self.mode]:
                raise LedgerError(
                    f"{t.process_id}: external {r.external_kind} reservoir {r.rid} "
                    f"is not allowed in mode {self.mode}"
                )
        src_cells = self._cells(rs, t.src_cells, kg.size, "source")
        dst_cells = self._cells(rt, t.dst_cells, kg.size, "target")
        return {
            "source": t.source,
            "target": t.target,
            "kg": kg.copy(),
            "src_cells": src_cells,
            "dst_cells": dst_cells,
            "src_internal": rs.kind == "internal",
            "dst_internal": rt.kind == "internal",
            "process": t.process_id,
            "interval": t.interval_id,
        }

    @staticmethod
    def _cells(r: Reservoir, cells, k: int, what: str) -> np.ndarray:
        if r.kind == "external":
            return np.zeros(k, dtype=np.int64)
        if cells is None:
            if k == r.n:
                return np.arange(k, dtype=np.int64)
            if r.n == 1:
                return np.zeros(k, dtype=np.int64)
            raise LedgerError(f"{what} {r.rid}: {k} amounts for {r.n} cells need cell indices")
        c = np.asarray(cells, dtype=np.int64).reshape(-1)
        if c.size != k:
            raise LedgerError(f"{what} {r.rid}: {c.size} cells for {k} amounts")
        if c.size and (c.min() < 0 or c.max() >= r.n):
            raise LedgerError(f"{what} {r.rid}: cell index outside 0..{r.n - 1}")
        return c

    # ------------------------------------------------------------------ corrections
    def correction(self, rid: str, kg, reason: str, cells=None) -> None:
        """An explicit, booked correction (e.g. numerical dust). Never hidden in a stock."""
        if not reason:
            raise LedgerError("a correction needs a reason")
        r = self.reservoirs[rid]
        kg = finite("correction kg", kg).reshape(-1)
        c = self._cells(r, cells, kg.size, "correction")
        new = self.stock[rid].copy()
        np.add.at(new, c, kg)
        if np.any(new < 0):
            raise LedgerError(f"correction would make {rid} negative")
        self.stock[rid] = new
        self.corrections.append({"reservoir": rid, "kg": float(kg.sum()), "reason": reason,
                                 "revision": self.revision + 1})  # fmt: skip
        self.revision += 1

    # ------------------------------------------------------------------ checkpoints
    def checkpoint(self) -> dict:
        """Everything needed to roll an outer iteration back (W12)."""
        return {
            "stock": {k: v.copy() for k, v in self.stock.items()},
            "flow_in": dict(self.flow_in),
            "flow_out": dict(self.flow_out),
            "external": (self.external_in, self.external_out, dict(self.external_by)),
            "throughput": self.throughput,
            "n_committed": len(self.committed),
            "n_journal": len(self.journal),
            "n_corrections": len(self.corrections),
            "n_shortfalls": len(self.shortfalls),
            "revision": self.revision,
        }

    def rollback(self, cp: dict) -> None:
        """Restore a checkpoint: the rolled-back transactions are forgotten, so the
        repeated iteration books them exactly once."""
        self.stock = {k: v.copy() for k, v in cp["stock"].items()}
        self.flow_in = dict(cp["flow_in"])
        self.flow_out = dict(cp["flow_out"])
        self.external_in, self.external_out, by = cp["external"]
        self.external_by = dict(by)
        self.throughput = cp["throughput"]
        for tx in self.committed[cp["n_committed"] :]:
            self._committed_set.discard(tx)
        del self.committed[cp["n_committed"] :]
        del self.journal[cp["n_journal"] :]
        del self.corrections[cp["n_corrections"] :]
        del self.shortfalls[cp["n_shortfalls"] :]
        # a new revision number: a snapshot of the rolled-back state is not this state
        self.revision = max(self.revision, cp["revision"]) + 1

    # ------------------------------------------------------------------ residuals
    def residuals(self, observed: dict | None = None) -> dict:
        """Budget of every reservoir and of the whole ledger (§3).

        ``observed`` maps reservoir ids to the stock an owner actually holds (kg per cell);
        the residual is then ``observed - expected``. Without it the ledger's own stock is
        checked against its flows (round-off only).
        """
        observed = observed or {}
        per = {}
        sum_abs_local = 0.0
        max_local = 0.0
        signed = 0.0
        for rid, r in self.reservoirs.items():
            if r.kind == "external":
                continue
            m0 = float(self.start[rid].sum())
            expected = m0 + self.flow_in[rid] - self.flow_out[rid] + self._corr(rid)
            if rid in observed:
                obs = finite(rid, observed[rid]).reshape(-1)
                m1 = float(obs.sum())
                local = obs - self.stock[rid]
            else:
                m1 = float(self.stock[rid].sum())
                local = np.zeros(1)
            res = m1 - expected
            denom = max(1.0, self.flow_in[rid] + self.flow_out[rid], abs(m0), abs(m1))
            turnover = max(1.0, self.flow_in[rid] + self.flow_out[rid])
            per[rid] = {
                "owner": r.owner,
                "start_kg": m0,
                "end_kg": m1,
                "in_kg": self.flow_in[rid],
                "out_kg": self.flow_out[rid],
                "correction_kg": self._corr(rid),
                "residual_kg": res,
                "relative_residual": abs(res) / denom,
                "residual_per_turnover": abs(res) / turnover,
                "sum_abs_local_residual_kg": float(np.abs(local).sum()),
                "max_abs_local_residual_kg": float(np.abs(local).max()) if local.size else 0.0,
            }
            signed += res
            sum_abs_local += float(np.abs(local).sum())
            max_local = max(max_local, per[rid]["max_abs_local_residual_kg"])
        start = sum(float(v.sum()) for v in self.start.values())
        end = sum(p["end_kg"] for p in per.values())
        corr = sum(c["kg"] for c in self.corrections)
        ext = self.external_in - self.external_out
        # The global residual is the sum of the reservoir residuals: every reservoir's
        # in/out already holds what came from or went to the external reservoirs. Summing
        # small per-reservoir residuals keeps the precision that ``end - start`` of a
        # 1e21 kg ocean loses (one ulp there is ~2e5 kg). The difference is published.
        glob = signed
        total_form = end - start - ext - corr
        denom = max(1.0, self.throughput, abs(start), abs(end))
        return {
            "mode": self.mode,
            "revision": self.revision,
            "transactions": len(self.committed),
            "start_kg": start,
            "end_kg": end,
            "external_in_kg": self.external_in,
            "external_out_kg": self.external_out,
            "external_by_reservoir_kg": dict(self.external_by),
            "corrections_kg": corr,
            "throughput_kg": self.throughput,
            "signed_residual_kg": glob,
            "relative_residual": abs(glob) / denom,
            "residual_per_throughput": abs(glob) / max(1.0, self.throughput),
            "total_form_residual_kg": total_form,
            "sum_abs_local_residual_kg": sum_abs_local,
            "max_abs_local_residual_kg": max_local,
            "max_reservoir_residual_per_turnover": max(
                (p["residual_per_turnover"] for p in per.values()), default=0.0
            ),
            "shortfall_kg": sum(s["shortfall_kg"] for s in self.shortfalls),
            "reservoirs": per,
        }

    def _corr(self, rid: str) -> float:
        return sum(c["kg"] for c in self.corrections if c["reservoir"] == rid)
