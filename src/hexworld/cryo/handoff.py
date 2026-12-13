"""``cryo_flux_handoff``: verified source terms of the land cryosphere for a future water
cycle (CRYO-FIX-02 N02). Not a water cycle itself.

The published state is continued **on a copy** over fixed windows (1 / 10 / 30 years by
default) with the same forcing and the adaptive step, capped at one year
(``WINDOW_STEP_CAP_YR``); the published state is not changed. Every term is a mass in kg
over the window per cell, with its physical support, receiver and status:

=====================  ========================  ===================  ======================
term                   support / receiver        status               note
=====================  ========================  ===================  ======================
accumulation           source cell -> cryo       applied              snow surviving the year
firn_melt, ice_melt    source cell, liquid       applied              ``routing_pending``
firn_sub, ice_sub      atmospheric column        applied              vapour, not rivers
calving_sea            ocean receiver cell       applied              ice to the sea
calving_lake           lake receiver cell        applied              ice to a lake
snowfall, rain,        source cell               diagnostic           owned by the
snow_melt, snow_sub                                                   precipitation / seasonal
                                                                      snow ledger (no double
                                                                      count)
boundary               external reservoir        applied (0 closed)   window edge
dust, clamp            numerical                 numerical            not physical sources
refreeze               -                         not_implemented
=====================  ========================  ===================  ======================

Rates are kg/yr (and water equivalent m3/s = kg/s / 1000, fresh water). The history of the
spin-up (its cumulative ledger) is kept apart: ``history`` is never a current flux. A
delivery is a transaction keyed by revision, forcing hash, epoch and window; the stub
consumer :class:`HandoffReceiver` applies a transaction once (idempotent).
"""

from __future__ import annotations

import hashlib
import json

import numpy as np

SECONDS_PER_YEAR = 365.25 * 86400.0
RHO_FRESH = 1000.0
WINDOWS = (1.0, 10.0, 30.0)
#: internal step cap of a handoff window (yr). The SMB of a step is taken from the state at
#: its start, so a retreating body over 8-16 yr steps misstated the melt by 15-22 % against
#: a 1 yr reference (CRYO-FIX-02 N02 refinement, calWarm); one year is the annual cycle the
#: SMB integrates. Checked against 0.5 yr with tol/4 (<= 5 % global, <= 10 % per basin).
WINDOW_STEP_CAP_YR = 1.0
TERMS = {
    # term: (receiver kind, status)
    "accumulation": ("cryo_reservoir", "applied"),
    "firn_melt": ("source_cell_liquid_routing_pending", "applied"),
    "ice_melt": ("source_cell_liquid_routing_pending", "applied"),
    "firn_sublimation": ("atmospheric_column", "applied"),
    "ice_sublimation": ("atmospheric_column", "applied"),
    "calving_sea": ("ocean_receiver_cell", "applied"),
    "calving_lake": ("lake_receiver_cell", "applied"),
    "snowfall": ("source_cell", "diagnostic"),
    "rain": ("source_cell", "diagnostic"),
    "snow_melt": ("source_cell", "diagnostic"),
    "snow_sublimation": ("source_cell", "diagnostic"),
    "dust_removed": ("numerical", "numerical"),
}
NOT_IMPLEMENTED = ("refreeze", "wind_drift", "basal_melt", "monthly_norms")


def forcing_hash(forcing) -> str:
    h = hashlib.sha256()
    for a in (forcing.t_m, forcing.p_m, forcing.sub_m, forcing.z_m):
        h.update(np.ascontiguousarray(np.asarray(a, dtype=np.float64)).tobytes())
    return h.hexdigest()[:16]


def window(cr, st, years: float, step_cap: float | None = None, tol_scale: float = 1.0):
    """Integrate a copy of ``st`` over ``years``; returns ``(cells, record)``: per-cell kg
    over the window per term and the window record (time, numerics, closure)."""
    return windows(cr, st, (years,), step_cap, tol_scale)[0]


def _on_grid(t: float, cap: float) -> bool:
    q = t / cap
    return abs(q - round(q)) <= 1e-12 * max(1.0, abs(q))


def windows(cr, st, years, step_cap: float | None = None, tol_scale: float = 1.0):
    """:func:`window` for several lengths from the same state: one list of ``(cells,
    record)`` in the order of ``years``.

    Exact reuse (Cryo 2.0 E2): when the start and every window end lie on the grid of the
    step cap, a shorter window is the beginning of the longest one - the adaptive steps end
    on multiples of their length (at most the cap), so no step crosses such an end and the
    controller takes the same steps up to it. The shorter windows are then read off the run
    of the longest one at their ends (same sums in the same order, the same ledger), bit for
    bit equal to separate runs. Otherwise each window is integrated on its own."""
    cap = float(step_cap or cr.p.step_years)
    t0 = float(st.time_yr)
    ys = [float(y) for y in years]
    if len(ys) > 1 and all(_on_grid(t0 + y, cap) for y in ys) and _on_grid(t0, cap):
        return _integrate(cr, st, ys, step_cap, tol_scale)
    return [_integrate(cr, st, [y], step_cap, tol_scale)[0] for y in ys]


def _integrate(cr, st, ys, step_cap, tol_scale):
    from dataclasses import replace

    from . import model as M

    p0 = cr.p
    if step_cap is not None or tol_scale != 1.0:
        cr.p = replace(
            p0,
            step_years=float(step_cap or p0.step_years),
            solver_atol_m=p0.solver_atol_m * tol_scale,
            solver_rtol=p0.solver_rtol * tol_scale,
        )
    work = st.copy()
    work.dt_level = 0
    work.dt_streak = 0
    work.dt_backoff = 0
    work.dt_probe_cap = 0.0
    led = M.new_ledger(work)
    acc = {k: np.zeros(cr.n) for k in TERMS}
    clamp = [0.0]
    t0 = work.time_yr
    longest = max(ys)
    snaps: dict[float, tuple] = {}

    def capture():
        return ({k: v.copy() for k, v in acc.items()}, clamp[0], dict(led), work.copy())

    def on_accept(d, dt):
        for k, v in d.get("cell_kg", {}).items():
            if k in acc:
                acc[k] += v
        clamp[0] += float(d.get("clamp_correction_kg", 0.0))
        for y in ys:
            if y < longest and y not in snaps and work.time_yr >= t0 + y - 1e-9:
                snaps[y] = capture()

    status = "TRANSIENT_VALID"
    try:
        cr.run(work, longest, led, on_accept=on_accept)
    except M.NumericalFailure as exc:
        status = f"NUMERICAL_FAILURE: {exc}"
    finally:
        cr.p = p0
    out = []
    for y in ys:
        if y in snaps:
            a, c, lg, w = snaps[y]
            stt = "TRANSIENT_VALID"
        else:  # the longest window, or a window cut short by the same failure
            a, c, lg, w = acc, clamp[0], led, work
            stt = status
        out.append(_record(cr, st, y, t0, a, c, lg, w, stt, step_cap, tol_scale, p0))
    return out


def _record(cr, st, years, t0, acc, clamp, led, work, status, step_cap, tol_scale, p0):
    from . import model as M

    M.close_ledger(led, work)
    m0 = float(st.mass_kg())
    applied_out = sum(float(acc[k].sum()) for k in TERMS if k.endswith(("melt", "sublimation"))
                      and TERMS[k][1] == "applied") + float(acc["calving_sea"].sum()) + float(
        acc["calving_lake"].sum())  # fmt: skip
    closure = (
        float(work.mass_kg())
        - m0
        - (float(acc["accumulation"].sum()) - applied_out - float(acc["dust_removed"].sum()))
        - clamp
    )
    rec = {
        "window_start_yr": float(t0),
        "window_end_yr": float(work.time_yr),
        "years": float(years),
        "status": status,
        "solver": M.solver_record(led),
        "ledger_relative_residual": float(led["relative_residual"]),
        "storage_change_kg": float(work.mass_kg()) - m0,
        "clamp_correction_kg": clamp,
        "closure_residual_kg": closure,
        "step_cap_yr": float(step_cap or p0.step_years),
        "tol_scale": float(tol_scale),
    }
    return acc, rec


_windows = windows


def handoff(cr, st, revision, windows=WINDOWS, epoch="present_published_state"):
    """The ``cryo_flux_handoff`` export: per window the global terms (kg over the window and
    kg/yr), the transaction id and the per-cell arrays of the climatological window."""
    fh = forcing_hash(cr.f)
    out = {
        "schema": "cryo-flux-handoff/1",
        "revision": revision,
        "forcing_hash": fh,
        "epoch": epoch,
        "seconds_per_year": SECONDS_PER_YEAR,
        "units": {
            "mass": "kg over the window",
            "rate": "kg/yr",
            "water_equivalent": "m3/s of fresh water = kg/s / 1000",
        },  # fmt: skip
        "routing": "routing_pending (no river delivery claimed)",
        "boundary": "closed window: no boundary flux"
        if not getattr(cr.g, "wrap_x", False)
        else "planet seam wrapped; no boundary",
        "not_implemented": list(NOT_IMPLEMENTED),
        "history_is_not_current": True,
        "windows": [],
    }
    cells = None
    res = _windows(cr, st, windows, step_cap=WINDOW_STEP_CAP_YR)
    for y, (acc, rec) in zip(windows, res, strict=True):
        mode = "instantaneous_estimate" if y <= 1.0 else (
            "climatological_diagnostic" if y >= 30.0 else "transient_integrated")  # fmt: skip
        terms = {}
        for k, (recv, stt) in TERMS.items():
            tot = float(acc[k].sum())
            terms[k] = {
                "kg": tot,
                "kg_yr": tot / y,
                "water_m3_s": tot / y / SECONDS_PER_YEAR / RHO_FRESH,
                "receiver": recv,
                "status": stt,
                "known": True,
            }
        terms["boundary"] = {"kg": 0.0, "kg_yr": 0.0, "water_m3_s": 0.0,
                             "receiver": "external_reservoir", "status": "applied",
                             "known": True}  # fmt: skip
        tx = transaction_id(revision, fh, epoch, rec["window_start_yr"], rec["window_end_yr"],
                            mode)  # fmt: skip
        out["windows"].append({"mode": mode, "transaction_id": tx, **rec, "terms": terms})
        if cells is None or y >= 30.0:
            cells = {"years": y, "mode": mode, "transaction_id": tx, "kg": acc}
    return out, cells


def transaction_id(revision, fh, epoch, t0, t1, mode) -> str:
    key = json.dumps([revision, fh, epoch, round(t0, 6), round(t1, 6), mode])
    return hashlib.sha256(key.encode()).hexdigest()[:20]


class HandoffReceiver:
    """Stub consumer: applies the applied terms of a transaction once (R19)."""

    def __init__(self):
        self.seen: set = set()
        self.reservoirs: dict = {}

    def deliver(self, window_record) -> bool:
        tx = window_record["transaction_id"]
        if tx in self.seen:
            return False
        self.seen.add(tx)
        for t in window_record["terms"].values():
            if t["status"] == "applied":
                self.reservoirs[t["receiver"]] = self.reservoirs.get(t["receiver"], 0.0) + t["kg"]
        return True


# -- K5: the handoff on request (CSE, class E) ------------------------------------------------
#: the per-cell layers of the handoff (the climatological window), as the stage published them
HANDOFF_LAYERS = (
    "cryo_handoff_accumulation_kg_yr",
    "cryo_handoff_melt_kg_yr",
    "cryo_handoff_sublimation_kg_yr",
    "cryo_handoff_calving_receiver_kg_yr",
)
#: attribute of the stage data object (EarthData / BiomeData) that holds a pending handoff;
#: never saved (a save, a checkpoint and the export materialise it first)
PENDING_ATTR = "_cryo_handoff_pending"


class PendingHandoff:
    """The inputs of a deferred handoff: the kernel and the published state of one revision
    (references, not copies: the stage does not touch them after publishing). Pickling or
    copying it keeps no kernel: the copy reports the source as lost instead of guessing."""

    __slots__ = ("cr", "state", "revision", "shape")

    def __init__(self, cr, state, revision, shape):
        self.cr, self.state, self.revision, self.shape = cr, state, revision, tuple(shape)

    def __reduce__(self):
        return (_lost_pending, (self.revision,))

    def __copy__(self):
        return self

    def __deepcopy__(self, memo):
        return self


class LostHandoff:
    """A pending handoff whose kernel did not survive a copy or a pickle (never computed from
    a guessed state)."""

    __slots__ = ("revision",)

    def __init__(self, revision):
        self.revision = revision


def _lost_pending(revision):
    return LostHandoff(revision)


def pending_record(revision, gate_reasons) -> dict:
    """``flux_handoff`` of a stage that deferred it: the gate (cheap, from the spin-up status)
    is known now; the windows are ``NOT_GENERATED`` until a consumer asks."""
    return {
        "schema": "cryo-flux-handoff/1",
        "revision": revision,
        "status": "NOT_GENERATED",
        "computed": "on_request",
        "gate_reasons": list(gate_reasons),
        "ready_for_water_coupling": not gate_reasons,
    }


def materialize(layers: dict, summary: dict, pending) -> str:
    """Compute the deferred handoff of ``pending`` into ``layers`` / ``summary`` exactly as the
    stage did before K5 (same call, same windows, same order of the record keys). Returns the
    resulting status: ``COMPUTED``, ``STALE`` (the published revision is another one) or
    ``LOST`` (the kernel did not survive a copy)."""
    rec = summary.get("flux_handoff") or {}
    if isinstance(pending, LostHandoff):
        rec["status"] = "NOT_GENERATED"
        rec["source"] = "lost (copied or pickled before materialisation)"
        summary["flux_handoff"] = rec
        return "LOST"
    if summary.get("revision") != pending.revision:
        rec["status"] = "STALE"
        summary["flux_handoff"] = rec
        return "STALE"
    gate = list(rec.get("gate_reasons", []))
    ho, ho_cells = handoff(pending.cr, pending.state, pending.revision)
    ho["gate_reasons"] = gate
    ho["ready_for_water_coupling"] = not gate
    y = float(ho_cells["years"])
    k = ho_cells["kg"]
    g = lambda a: np.asarray(a).reshape(pending.shape).astype(np.float32)  # noqa: E731
    layers["cryo_handoff_accumulation_kg_yr"] = g(k["accumulation"] / y)
    layers["cryo_handoff_melt_kg_yr"] = g((k["firn_melt"] + k["ice_melt"]) / y)
    layers["cryo_handoff_sublimation_kg_yr"] = g((k["firn_sublimation"] + k["ice_sublimation"]) / y)
    layers["cryo_handoff_calving_receiver_kg_yr"] = g((k["calving_sea"] + k["calving_lake"]) / y)
    summary["flux_handoff"] = ho
    return "COMPUTED"


def attach(data, pending) -> None:
    """Keep ``pending`` on the stage data object until a consumer asks (no-op for None)."""
    if pending is not None and data is not None:
        setattr(data, PENDING_ATTR, pending)


def ensure(project) -> dict:
    """Materialise every deferred handoff of ``project`` (Earth and biome owners); returns
    ``{stage: status}``. Called by the export, the save and the checkpoint store."""
    from . import stage as CS

    out = {}
    for stage in ("earth", "biomes"):
        data = getattr(project, stage, None)
        pend = getattr(data, PENDING_ATTR, None) if data is not None else None
        if pend is None:
            continue
        layers, summary = CS.canonical(project, (stage,))
        if layers is None:
            out[stage] = "NO_CANONICAL_STATE"
        else:
            out[stage] = materialize(layers, summary, pend)
        try:
            delattr(data, PENDING_ATTR)
        except AttributeError:
            pass
    return out
