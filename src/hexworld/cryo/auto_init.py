"""Cryo 4.0 A3: experimental AUTO initialisation of the canonical cryosphere.

Protocol: ``docs/cryo4/BENCHMARK_PLAN.md`` section 15 (written before this code). Used only
when ``earth.ice_init_selector == "auto_experimental"``; the default (``legacy``) path of
:mod:`hexworld.cryo.stage` never imports this module.

1. Classifier H3 and per-system seed (:func:`hexworld.cryo.seed_select.seed_h3`) with the
   frozen thresholds and A′ parameters of the research stages (no tuning here): A′ for bed
   dominated systems with the operator check and the fallback to D0, D0 (the working
   ``analytic_steady_seed``) for ice sheets and uncertain systems, nothing when no ice can
   start.
2. The operator the seed and its check see is an adapter of the working kernel: the body
   fraction and the bed under the body of :class:`~hexworld.cryo.model.Cryosphere`, the
   annual balance of the same 9 facets of a bare-ice surface raised to ``s`` (the lapse and
   precipitation feedback of :func:`hexworld.cryo.smb.annual`), and the source
   ``b > 0 ? b : f b``. It serves the seed only; the refinement is the working kernel.
3. Refinement: :meth:`Cryosphere.run` in windows of ``window_years`` until the
   INITIALIZED_STANDARD criteria (section 9.3, all six, two windows in a row, not before two
   windows nor ``min_years``) hold, then -- as the working spin-up does -- again at the
   refined step length; or until the horizon of the spin-up mode. Statuses:
   ``QUASI_STEADY``, ``BUDGET_STOP`` (horizon), ``NUMERICAL_FAILURE``; never ``CONVERGED``.
4. Firn, firn age, snow and meltwater at the seed are UNKNOWN (metadata): the seed writes no
   values for them; the published fields are those after the physical refinement.
"""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

from . import model as M
from . import seed_plus as SP
from . import seed_select as SS
from . import smb as S
from .smb import FACET_W, RHO_ICE

SELECTORS = ("legacy", "auto_experimental")
THIN_M = 1.0
#: INITIALIZED_STANDARD thresholds (BENCHMARK_PLAN section 9.3, worlds: W = 500 yr)
IS = dict(mass=0.005, system=0.01, small_m3=0.01e9, area=0.01, flips=0.01, dh_p95=0.01,
          rms_rate=0.05, runoff=0.01)  # fmt: skip
STATUS_QUASI = "QUASI_STEADY"
STATUS_BUDGET = "BUDGET_STOP"
STATUS_FAIL = "NUMERICAL_FAILURE"

_FROZEN = Path(__file__).resolve().parent / "data"


def frozen_thresholds() -> SS.Thresholds:
    return SS.Thresholds(**json.loads((_FROZEN / "auto_h3_thresholds.json").read_text()))


def frozen_seed_params() -> SP.SeedParams:
    return SP.SeedParams(**json.loads((_FROZEN / "auto_a2_params.json").read_text()))


# -- operator adapter --------------------------------------------------------------------------
class KernelOperator:
    """The working kernel seen by the seeds: ``f(h)``, bed under the body, ``b(s)``, source."""

    def __init__(self, cr: M.Cryosphere):
        self.cr = cr
        self.n = cr.n
        self.on = cr.on
        self.z = np.asarray(cr.f.z_m, dtype=np.float64)

    def balance_at(self, s):
        """(n,) annual bare-ice balance (m ice/yr) of a surface at ``s`` (m); off land -1 m."""
        cr, on = self.cr, self.on
        out = np.full(self.n, -1.0)
        if not on.size:
            return out
        rise = np.maximum(np.asarray(s, np.float64)[on] - self.z[on], 0.0)
        f = cr.f
        pot = S.annual(f.t_m[:, on], f.p_m[:, on], f.sub_m[:, on], f.sigma_m[on], cr.kf, cr.p.smb,
                       rise)  # fmt: skip
        bal = S.facet_balance_bare(pot, cr.p.smb)  # (9, m) mm w.e./yr
        out[on] = (bal * FACET_W[:, None]).sum(axis=0) / RHO_ICE  # mm w.e. -> m ice
        return out

    def f_of(self, h):
        return self.cr.body_fraction(np.maximum(np.asarray(h, np.float64), 0.0))

    def zb_of(self, h):
        return self.cr.bed_under_body(np.maximum(np.asarray(h, np.float64), 0.0))

    def surface(self, h):
        h = np.maximum(np.asarray(h, np.float64), 0.0)
        f = self.f_of(h)
        return self.zb_of(h) + np.where(f > 0, h / np.maximum(f, 1e-12), 0.0)

    def source_of(self, h):
        h = np.maximum(np.asarray(h, np.float64), 0.0)
        f = self.f_of(h)
        b = self.balance_at(self.surface(h))
        return np.where(self.cr.land, np.where(b > 0, b, f * b), 0.0)

    def view(self) -> SP.OperatorView:
        cr = self.cr
        return SP.OperatorView(self.f_of, self.zb_of, self.source_of, land=cr.land,
                               ocean=cr.ocean, lake=cr.lake,
                               water_surface=np.asarray(cr.f.water_surface_m, float))  # fmt: skip


def thickness(cr, st) -> np.ndarray:
    return st.ice_kg / (RHO_ICE * cr.A)


# -- seed --------------------------------------------------------------------------------------
def seed(cr: M.Cryosphere, thr: SS.Thresholds | None = None, params=None):
    """AUTO seed: ``(CryoState, meta)``. ``meta`` lists the systems, their classes and seeds,
    the timings and the UNKNOWN fields of the seed."""
    t0 = time.perf_counter()
    op = KernelOperator(cr)
    view = op.view()
    bed = np.asarray(cr.f.z_m, dtype=np.float64)

    def d0():
        return thickness(cr, cr.initial_state("analytic_steady_seed"))

    r = SS.seed_h3(cr.g, bed, op.balance_at, view, d0, thr or frozen_thresholds(),
                   params or frozen_seed_params())  # fmt: skip
    h = np.where(cr.land, np.maximum(r.h, 0.0), 0.0)
    st = cr.initial_state(seed_thickness_m=h)
    st.init_mode = "auto_experimental"
    systems = []
    for f in r.systems:
        systems.append({k: (v.item() if isinstance(v, np.generic) else v) for k, v in f.items()
                        if isinstance(v, (int, float, str, bool, np.generic))})  # fmt: skip
    seeds = [s.get("seed") for s in systems]
    meta = {
        "selector": "auto_experimental",
        "status": r.status,
        "timing_s": {k: float(v) for k, v in r.timing.items() if isinstance(v, (int, float))},
        "wall_s": time.perf_counter() - t0,
        "systems": systems,
        "classes": {c: sum(1 for s in systems if s.get("class") == c)
                    for c in (SS.BED, SS.MIXED, SS.ICE, SS.UNCERTAIN)},  # fmt: skip
        "seeds": {k: seeds.count(k) for k in ("A2", "D0", "INITIAL")},
        "fallbacks_to_d0": sum(1 for s in systems
                               if s.get("class") in (SS.BED, SS.MIXED) and s.get("seed") == "D0"),
        "unknown_at_seed": list(SP.UNKNOWN_FIELDS),
        "seed_kg": float(st.seed_kg),
        "labels": r.labels,
    }  # fmt: skip
    return st, meta


# -- INITIALIZED_STANDARD window -----------------------------------------------------------
def is_window(cr, op: KernelOperator, h0, h1, window_yr, adj):
    """Section 9.3 criteria for one window ``h0 -> h1``: ``(passed, metrics)``."""
    A = cr.A
    m0, m1 = float((A * h0).sum()), float((A * h1).sum())
    i0, i1 = h0 > THIN_M, h1 > THIN_M
    a0, a1 = float(A[i0].sum()), float(A[i1].sum())
    out = dict(mass_rel=abs(m1 - m0) / max(m1, 1e-30), area_rel=abs(a1 - a0) / max(a1, 1e-30))
    out["flips_rel"] = float((i0 != i1).sum()) / max(int(i1.sum()), 1)
    if not i1.any():
        out["empty"] = True
        return m0 == 0.0 and m1 == 0.0, out
    dh = np.abs(h1 - h0)[i1]
    out["dh_p95_rel"] = float(np.percentile(dh, 95) / max(np.percentile(h1[i1], 95), 1e-9))
    b1 = np.asarray(op.source_of(h1), float)
    b0 = np.asarray(op.source_of(h0), float)
    out["rms_rate_rel"] = float(np.sqrt(np.mean(((h1 - h0)[i1] / window_yr) ** 2))
                                / max(float(np.mean(np.abs(b1[i1]))), 1e-12))  # fmt: skip
    r1 = float((np.maximum(-b1, 0.0) * A).sum())
    r0 = float((np.maximum(-b0, 0.0) * A).sum())
    out["runoff_rel"] = abs(r1 - r0) / max(r1, 1e-30)
    indptr, nbr = adj
    cid = SP.components(i1, indptr, nbr)
    worst, ok_sys = 0.0, True
    for k in range(int(cid.max()) + 1):
        cells = cid == k
        s0, s1 = float((A * h0)[cells].sum()), float((A * h1)[cells].sum())
        if s1 >= 0.01 * m1:
            rel = abs(s1 - s0) / max(s1, 1e-30)
            worst = max(worst, rel)
            ok_sys = ok_sys and rel <= IS["system"]
        else:
            ok_sys = ok_sys and abs(s1 - s0) <= IS["small_m3"]
    out["system_rel_max"] = worst
    keys = ("mass", "area", "flips", "dh_p95", "rms_rate", "runoff")
    names = ("mass_rel", "area_rel", "flips_rel", "dh_p95_rel", "rms_rate_rel", "runoff_rel")
    ok = ok_sys and all(out[nm] <= IS[k] for k, nm in zip(keys, names, strict=True))
    return bool(ok), out


def refine(cr: M.Cryosphere, st: M.CryoState, progress=None) -> M.SpinupResult:
    """Physical refinement with the working kernel until INITIALIZED_STANDARD (section 15.1)."""
    t0 = time.perf_counter()
    p0 = cr.p
    op = KernelOperator(cr)
    indptr, nbr, *_ = SP.adjacency(cr.g)
    ledger = M.new_ledger(st)
    history, diag = [], {}
    status = STATUS_BUDGET
    refined = p0.polish_step_years is not None and p0.flow and p0.polish_step_years < p0.step_years
    phase = "adaptive"
    phases = {"polish_step_years": p0.polish_step_years if refined else None}
    good = 0
    h_prev = thickness(cr, st)
    try:
        while st.time_yr < p0.max_years - 1e-9:
            win = min(p0.window_years, p0.max_years - st.time_yr)
            try:
                st, d_run = cr.run(st, win, ledger, None)
                diag = d_run or diag
            except M.NumericalFailure as exc:
                status = STATUS_FAIL
                ledger["numerical_failure"] = str(exc)
                break
            if not (np.all(np.isfinite(st.ice_kg)) and np.all(np.isfinite(st.firn_kg))):
                status = STATUS_FAIL
                break
            h = thickness(cr, st)
            ok, m = is_window(cr, op, h_prev, h, win, (indptr, nbr))
            h_prev = h
            good = good + 1 if ok else 0
            m.update(phase=phase, year=round(st.time_yr, 1), ok=ok,
                     mass_kg=float(st.ice_kg.sum()))  # fmt: skip
            history.append(m)
            if progress is not None:
                progress(min(1.0, st.time_yr / max(p0.max_years, 1.0)))
            if (st.time_yr >= max(p0.min_years, 2 * p0.window_years) - 1e-9
                    and good >= 2):  # fmt: skip
                if refined and phase == "adaptive":
                    phase = "refined"
                    phases["adaptive_converged_yr"] = round(st.time_yr, 1)
                    cr.p = replace(p0, step_years=p0.polish_step_years)
                    st.dt_level = st.dt_streak = st.dt_backoff = 0
                    st.dt_probe_cap = 0.0
                    good = 0
                    continue
                status = STATUS_QUASI
                break
    finally:
        cr.p = p0
    M.close_ledger(ledger, st)
    phases["final_phase"] = phase
    if phase == "refined":
        phases["refined_years"] = round(st.time_yr - phases.get("adaptive_converged_yr", 0.0), 1)
    phases["residual_drift"] = history[-1] if history else {}
    return M.SpinupResult(st, status, ledger, history, diag, time.perf_counter() - t0, phases)


def run(cr: M.Cryosphere, progress=None):
    """AUTO seed + refinement: ``(SpinupResult, seed_meta)``."""
    st0, meta = seed(cr)
    t = time.perf_counter()
    res = refine(cr, st0, progress)
    meta["refine_wall_s"] = time.perf_counter() - t
    meta["seed_h"] = st0.ice_kg / (RHO_ICE * cr.A)
    return res, meta
