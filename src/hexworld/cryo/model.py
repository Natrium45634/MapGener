"""State, time step, initialisation and spin-up of the unified land cryosphere.

Stocks (kg, float64 in memory): dense grounded ice per cell, firn per facet of a cell (with
its age span). Seasonal snow is zero at the state's time (the end of the balance year); its
monthly course is a diagnostic. Per step of ``dt`` years (operator splitting):

1. surface balance of every facet (:mod:`.smb`): the snow that survives is accumulation;
   the ablation potential removes firn first, then the dense ice of the covered part (only
   what exists: actual fluxes are capped by the stocks);
2. firn ages, the part older than the close-off age becomes dense ice (:mod:`.firn`);
3. the dense ice flows (:mod:`.transport`); ice entering the sea or a lake is calving.

``M_next = M_old + snowfall - melt - sublimation - calving`` closes per step and over the
run (``ledger``); there is **no** end-of-run retreat or any other unbooked sink (D1): a body
disappears only by melt, sublimation or calving. The spin-up runs windows of
``window_years`` and stops with an explicit status (``CONVERGED``,
``MAX_YEARS_NOT_CONVERGED``, ``BUDGET_STOP``, ``NUMERICAL_FAILURE``); the maximum time is
never reported as convergence.
"""

from __future__ import annotations

import hashlib
import math
import time
from dataclasses import dataclass, field, replace

import numpy as np

from . import firn as F
from . import smb as S
from . import transport as T
from .smb import FACET_DZ, FACET_W, N_FACETS, RHO_ICE, SURFACE_RISE_SHARE, SMBParams

STATUSES = (
    "CONVERGED",
    "TRANSIENT_VALID",
    "MAX_YEARS_NOT_CONVERGED",
    "NUMERICAL_FAILURE",
    "UNKNOWN_FORCING",
    "BUDGET_STOP",
)
INIT_MODES = (
    "cold_start",
    "analytic_steady_seed",
    "paleoclimate_spinup",
    "paleo_seed_v50",
    "initial_state",
)


#: longest step of a time-accurate run (the refined final spin-up phase, transient studies):
#: the dt refinement result of CRYO-FIX-02 (8 yr vs 2 yr with tol/4: < 1e-4 of the mass on
#: four worlds). The flux handoff windows use 1 yr (``handoff.WINDOW_STEP_CAP_YR``)
TRANSIENT_STEP_YEARS = 8.0


@dataclass(frozen=True)
class CryoParams:
    smb: SMBParams = field(default_factory=SMBParams)
    init_mode: str = "analytic_steady_seed"
    min_years: float = 500.0
    max_years: float = 50000.0
    window_years: float = 500.0
    step_years: float = 100.0  # longest step
    first_step_years: float = 1.0  # the steps double from here (resolves the early firn)
    paleo_cooling_k: float = 6.0
    flow: bool = True
    picard: int = 30  # iteration limit of one implicit transport solve
    max_flow_splits: int = 12  # direct ``advance`` calls: transport halvings (250 yr -> 3 wk)
    # adaptive step (CRYO-FIX-02 N01): a step whose transport solve does not converge is
    # rolled back whole (SMB, firn, ledger, time) and retried with half the length; after
    # ``dt_grow_after`` accepted steps the length doubles again, up to ``step_years``
    dt_grow_after: int = 3
    dt_min_years: float = 1.0e-3
    solver_atol_m: float = 0.05
    solver_rtol: float = 0.01
    # convergence of a window (engineering thresholds of the TZ, to be calibrated)
    tol_mass: float = 1.0e-3
    tol_area: float = 5.0e-3
    tol_shape: float = 5.0e-3
    windows_needed: int = 2
    # refined final phase (CRYO-FIX-02 N01/R13): transport is implicit, the SMB explicit per
    # step, so the margin of a long-step equilibrium carries an O(dt) splitting error. After
    # convergence at ``step_years`` the spin-up continues with steps of at most
    # ``polish_step_years`` until the same window criteria hold again; only that state is
    # CONVERGED. The length is the dt refinement result (8 yr vs 2 yr / tol/4: <1e-4 mass),
    # not a threshold. None = no refined phase (synthetic tests, studies)
    polish_step_years: float | None = TRANSIENT_STEP_YEARS
    # body footprint (P0 hypsometric approximation): volume-area scaling of the ice complex
    # of a cell [Bahr et al. 1997], the cell buried once the mean ice exceeds the relief
    va_c_km: float = 0.034
    va_gamma: float = 1.375
    bury_sigma_k: float = 2.0
    bury_min_m: float = 100.0
    time_budget_s: float | None = None
    #: step controller (Cryo 2.0 CR4): ``legacy`` (above) or the experimental ``adaptive_v2``
    #: (no iteration lock on growth, a rejection halves the attempted step at once, backoff
    #: after a failed growth). Kept last: ``legacy`` is left out of the revision string
    dt_controller: str = "legacy"
    #: SMB / transport splitting (Cryo 2.0, experimental): ``lie`` (SMB of the whole step,
    #: then the transport) or ``strang`` (half the SMB, the transport, the other half: the
    #: ice the flow moves into the ablation zone during the step meets its ablation in the
    #: same step). ``lie`` is left out of the revision string
    smb_split: str = "lie"


@dataclass
class Forcing:
    """Frozen climate of the hexes (fixed forcing with the surface-elevation correction)."""

    t_m: np.ndarray  # (12, n) degC at the mean bare surface of the hex
    p_m: np.ndarray  # (12, n) mm
    sub_m: np.ndarray  # (12, n) mm sublimation potential
    lat_deg: np.ndarray  # (n,)
    sigma_m: np.ndarray  # (n,) sub-hex height spread
    z_m: np.ndarray  # (n,) mean bare surface, m above sea level
    land: np.ndarray  # (n,) cells that can hold grounded ice
    ocean: np.ndarray
    lake: np.ndarray
    water_surface_m: np.ndarray  # (n,) sea 0, lake level
    sublimation_scheme: str = "pet_share"


@dataclass
class CryoState:
    ice_kg: np.ndarray  # (n,)
    firn_kg: np.ndarray  # (9, n)
    span_yr: np.ndarray  # (9, n)
    time_yr: float = 0.0
    revision: str = ""
    seed_kg: float = 0.0
    init_mode: str = "cold_start"
    # step controller (part of the state: a restart continues with the same step lengths)
    dt_level: int = 0  # current step = step_years / 2**dt_level (capped by the ramp)
    dt_streak: int = 0  # accepted steps since the last change of the level
    # adaptive_v2 only: doublings of the streak a growth needs after failed growths, and the
    # step cap before the last growth while that growth is untested (0: none pending)
    dt_backoff: int = 0
    dt_probe_cap: float = 0.0

    def copy(self):
        return CryoState(
            self.ice_kg.copy(),
            self.firn_kg.copy(),
            self.span_yr.copy(),
            self.time_yr,
            self.revision,
            self.seed_kg,
            self.init_mode,
            self.dt_level,
            self.dt_streak,
            self.dt_backoff,
            self.dt_probe_cap,
        )

    def fork(self):
        """A trial copy for :meth:`Cryosphere.run`: the ice is copied, the firn arrays are
        shared and :meth:`Cryosphere.advance` records the columns it overwrites, so a
        rejected trial is undone with :meth:`rollback` (GWC-PERF-05: no copy of the whole
        firn state per step)."""
        t = CryoState(self.ice_kg.copy(), self.firn_kg, self.span_yr, self.time_yr,
                      self.revision, self.seed_kg, self.init_mode, self.dt_level,
                      self.dt_streak, self.dt_backoff, self.dt_probe_cap)  # fmt: skip
        t._undo = []
        return t

    def rollback(self):
        """Restore the firn columns a forked trial overwrote (newest first)."""
        for idx, firn, span in reversed(self.__dict__.pop("_undo", [])):
            self.firn_kg[:, idx] = firn
            self.span_yr[:, idx] = span

    def assign(self, other: CryoState):
        """Commit an accepted trial state into this object (in place)."""
        self.ice_kg = other.ice_kg
        self.firn_kg = other.firn_kg
        self.span_yr = other.span_yr
        self.time_yr = other.time_yr
        self.dt_level = other.dt_level
        self.dt_streak = other.dt_streak
        self.dt_backoff = other.dt_backoff
        self.dt_probe_cap = other.dt_probe_cap

    def mass_kg(self) -> float:
        return float(self.ice_kg.sum() + self.firn_kg.sum())


LEDGER_KEYS = (
    "initial_kg",
    "snowfall_kg",
    "rain_kg",
    "snow_melt_kg",
    "snow_sublimation_kg",
    "firn_melt_kg",
    "firn_sublimation_kg",
    "ice_melt_kg",
    "ice_sublimation_kg",
    "firn_to_ice_kg",
    "calving_sea_kg",
    "calving_lake_kg",
    "flow_moved_kg",
    "clamp_correction_kg",
    "dust_removed_kg",
    "final_kg",
    "residual_kg",
)
# solver record of a run (counts and extremes; not masses)
SOLVER_KEYS = (
    "steps_attempted",
    "steps_accepted",
    "steps_rejected",
    "rejected_nonlinear",
    "rejected_linear",
    "rejected_pileup",
    "accepted_unconverged",
    "transport_iterations",
    "numerical_stop",
)


class NumericalFailure(RuntimeError):
    """The step controller reached ``dt_min_years`` without a converged transport solve."""


PILEUP_RATIO = 1.0
PILEUP_M = 5
# a cell-mean dense ice below this (1 micrometre) is numerical dust of the flux limiter
# (seen down to 1e-310 kg): it is removed as a booked sink, so that a body, its form and
# its thickness exist on exactly the same cells (no body fraction that underflows to 0)
ICE_DUST_M = 1.0e-6
#: the snow-budget fluxes of the ledger (bare value outside the ice)
BUDGET_FLUXES = ("snowfall", "rain", "snow_melt", "snow_sublimation")
# body share of the cell below which its bed is blended towards the cell mean (top band)
BED_RAMP_F = 1.0 / 6.0


def _take_cols(x, cols):
    """``x[:, cols]`` (C-contiguous ``x``) as a C-contiguous array (fancy indexing returns the
    columns in Fortran order)."""
    assert x.flags.c_contiguous
    return np.ascontiguousarray(x[:, cols])


class Cryosphere:
    """Kernel bound to one geometry and one forcing (bare potentials cached)."""

    def __init__(self, geom, forcing: Forcing, params: CryoParams, nbr=None):
        self.g = geom
        self.f = forcing
        self.p = params
        self.nbr = nbr
        n = geom.n
        self.n = n
        reasons = S.validate_forcing(
            forcing.land,
            temperature=forcing.t_m,
            precip=forcing.p_m,
            sublimation=forcing.sub_m,
            sigma=forcing.sigma_m,
            elevation=forcing.z_m,
        )
        bad_g = geom.validate()
        if bad_g:
            reasons["invalid_geometry"] = {"cells": 0, "first": bad_g}
        if reasons:
            raise S.ForcingError(reasons)
        self.land = np.asarray(forcing.land, dtype=bool)
        self.ocean = np.asarray(forcing.ocean, dtype=bool) & ~self.land
        self.lake = np.asarray(forcing.lake, dtype=bool) & ~self.land & ~self.ocean
        self.A = geom.area_m2
        self.A_land = np.where(self.land, self.A, 0.0)
        self.on = np.nonzero(self.land)[0]
        sp = params.smb
        on = self.on
        self.kf = S.radiation_factors(forcing.lat_deg[on], forcing.sigma_m[on], sp)
        self.bare = S.annual(
            forcing.t_m[:, on],
            forcing.p_m[:, on],
            forcing.sub_m[:, on],
            forcing.sigma_m[on],
            self.kf,
            sp,
        )
        bal = S.facet_balance_bare(self.bare, sp)
        # the body covers the facets with the best balance first (high, shaded)
        self.order = np.argsort(-bal, axis=0, kind="stable")  # (9, m)
        self.on_pos = -np.ones(self.n, dtype=np.int64)  # cell -> column of the land arrays
        self.on_pos[self.on] = np.arange(self.on.size)
        self.bare_balance = bal
        self.sigma = np.maximum(np.nan_to_num(forcing.sigma_m), 0.0)
        self.revision = self._revision()
        # constants of the facet balance (GWC-PERF-05): facet areas, the cover order and the
        # bare snow fluxes of the land columns
        self.A_f = FACET_W[:, None] * self.A_land[on][None, :]  # (9, m) m2
        self._w_sorted = FACET_W[self.order]
        self._cum_sorted = np.cumsum(self._w_sorted, axis=0)
        self._bare_flux = {k: self.A_f * self.bare[k] for k in BUDGET_FLUXES}
        self._bare_flux_sum = {k: v.sum() for k, v in self._bare_flux.items()}
        self._colsum_cache: dict = {}
        # solve the transport on the window around the ice (False: on the whole world, the
        # reference form the tests compare it with)
        self._window = True
        # a column without firn, firn age, ice or surviving snow stays empty and all its terms
        # are exact (+) zeros when the bare potentials it reads are finite, non-negative and
        # carry no negative zero (the temperature only finite); otherwise every column is
        # evaluated every step
        nonneg = ("surviving", "snowfall", "rain", "snow_melt", "snow_sublimation", "e_left",
                  "sub_left")  # fmt: skip
        self._dead_ok = bool(
            all(np.all(np.isfinite(self.bare[k])) for k in nonneg + ("t_mean",))
            and all(not np.any(np.signbit(self.bare[k])) for k in nonneg)
        )
        surv = self.A_f * self.bare["surviving"]
        self._static_live = (surv.view(np.uint64) != 0).any(axis=0)

    def _live_columns(self, st: CryoState, f):
        """Land columns (indices into ``on``) whose facet balance can differ from the empty
        bare column: surviving snow, any firn or firn age, ice or a body (bit patterns: a
        negative zero counts as present)."""
        on = self.on
        live = self._static_live.copy()
        live |= st.firn_kg.view(np.uint64).any(axis=0)[on]
        live |= st.span_yr.view(np.uint64).any(axis=0)[on]
        live |= st.ice_kg.view(np.uint64)[on] != 0
        live |= f[on] != 0
        if live.sum() < 2:  # a (9, 1) array is C and F contiguous at once: keep two columns
            live[:2] = True
        return np.nonzero(live)[0]

    def _bare_flux_colsum(self, key, dt):
        """Per land column ``(bare flux * dt).sum(axis=0)`` (kg over the step), cached by the
        step length (a spin-up uses a handful of lengths)."""
        k = (key, float(dt))
        hit = self._colsum_cache.get(k)
        if hit is None:
            if len(self._colsum_cache) >= 32:
                self._colsum_cache.clear()
            hit = (self._bare_flux[key] * dt).sum(axis=0)
            self._colsum_cache[k] = hit
        return hit

    # -- geometry of the body ------------------------------------------------------------------
    def body_fraction(self, h):
        """Body fraction of the cell (0..1) for the cell-mean dense ice ``h`` (m)."""
        p = self.p
        h = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
        if h.shape == (self.n,):
            # evaluated on the cells with ice only (the others are 0): the same values
            idx = np.nonzero((h > 0) & self.land)[0]
            out = np.zeros(self.n)
            hs, A = h[idx], self.A[idx]
            v_km3 = hs * A / 1e9
            a_cell_km2 = A / 1e6
            f_va = np.where(v_km3 > 0, (v_km3 / p.va_c_km) ** (1.0 / p.va_gamma), 0.0) / a_cell_km2
            h_bury = np.maximum(p.bury_sigma_k * self.sigma[idx], p.bury_min_m)
            out[idx] = np.clip(np.maximum(f_va, hs / h_bury), 0.0, 1.0)
            return out
        v_km3 = h * self.A / 1e9
        a_cell_km2 = self.A / 1e6
        f_va = np.where(v_km3 > 0, (v_km3 / p.va_c_km) ** (1.0 / p.va_gamma), 0.0) / a_cell_km2
        h_bury = np.maximum(p.bury_sigma_k * self.sigma, p.bury_min_m)
        f = np.clip(np.maximum(f_va, h / h_bury), 0.0, 1.0)
        return np.where((h > 0) & self.land, f, 0.0)

    def facet_cover(self, f_cell):
        """(9, m) covered share of each facet of the land cells for body fractions ``f``."""
        f = np.asarray(f_cell, dtype=np.float64)[self.on]
        w_sorted = FACET_W[self.order]
        cum = np.cumsum(w_sorted, axis=0)
        cov_sorted = np.clip((f[None, :] - (cum - w_sorted)) / w_sorted, 0.0, 1.0)
        cov = np.empty_like(cov_sorted)
        np.put_along_axis(cov, self.order, cov_sorted, axis=0)
        return cov

    def bed_under_body(self, h):
        """Mean bed elevation under the body (m); the cell mean where there is no body.

        The body sits on the facets it covers (best balance first). A body smaller than the
        top height band of the cell (``BED_RAMP_F`` = 1/6 of the cell) is not resolved in
        height: its bed blends linearly from the cell mean (f -> 0) to the covered facets.
        Without the blend the bed jumped by up to 1.7 sigma (500 m on polN1) between an
        empty cell and the first metre of ice, the implicit transport had no solution at
        such a margin (ice flows in while the cell is empty, out once it holds ice) and its
        residual could not converge (CRYO-FIX-02 N01)."""
        z = np.asarray(self.f.z_m, dtype=np.float64)
        f = self.body_fraction(h)
        out = z.copy()
        if self.on.size:
            cov = self.facet_cover(f)
            fon = f[self.on]
            mean_dz = (cov * FACET_W[:, None] * FACET_DZ[:, None]).sum(axis=0)
            mean_dz = np.where(fon > 0, mean_dz / np.maximum(fon, 1e-12), 0.0)
            ramp = np.clip(fon / BED_RAMP_F, 0.0, 1.0)
            out[self.on] = z[self.on] + ramp * mean_dz * self.sigma[self.on]
        return out

    def _local_geometry(self, h, near=None, cells=None):
        """``(f_of, zb_of)`` evaluated only on the cells within two rings of the ice (all a
        transport solve and its residual read); identical values there, the cell mean bed
        and no body elsewhere. Saves the full-grid facet sort in every Picard iteration.

        ``near`` the mask of the cells within two rings (computed when None); with ``cells``
        (ascending global ids of a solve window that contains them) the functions take and
        return the values of those cells only."""
        g = self.g
        if near is None:
            near = T.ring_masks(g, (np.asarray(h) > 0) & self.land, 2)[2]
        sub = np.nonzero(near & self.land)[0]
        pos = self.on_pos[sub]
        z = np.asarray(self.f.z_m, dtype=np.float64)
        p = self.p
        A_s = self.A[sub]
        h_bury = np.maximum(p.bury_sigma_k * self.sigma[sub], p.bury_min_m)
        w_sorted = FACET_W[self.order[:, pos]]
        cum = np.cumsum(w_sorted, axis=0)
        dz_sorted = FACET_DZ[self.order[:, pos]]
        sig = self.sigma[sub]

        def f_sub(hs):
            hs = np.maximum(hs, 0.0)
            v_km3 = hs * A_s / 1e9
            f_va = np.where(v_km3 > 0, (np.maximum(v_km3, 0) / p.va_c_km) ** (1.0 / p.va_gamma),
                            0.0) / (A_s / 1e6)  # fmt: skip
            f = np.clip(np.maximum(f_va, hs / h_bury), 0.0, 1.0)
            return np.where(hs > 0, f, 0.0)

        if cells is None:
            at, size, z_out = sub, self.n, z
        else:
            at, size, z_out = np.searchsorted(cells, sub), cells.size, z[cells]
        z_sub = z[sub]

        last: list = [None, None]  # the thickness of the last call and its body fraction

        def f_at(hh):
            # every Picard iteration asks f_of and zb_of for the same thickness: the body
            # fraction (a power per cell) is computed once for both
            v = np.asarray(hh, dtype=np.float64)[at]
            if last[0] is not None and np.array_equal(last[0], v):
                return last[1]
            last[0], last[1] = v, f_sub(v)
            return last[1]

        def f_of(hh):
            out = np.zeros(size)
            out[at] = f_at(hh)
            return out

        def zb_of(hh):
            out = z_out.copy()
            fs = f_at(hh)
            # facets are sorted only where there is a body (fs > 0); elsewhere the mean
            # displacement is 0 as before (column sums do not depend on the other columns)
            body = np.nonzero(fs > 0)[0]
            mean_dz = np.zeros(fs.size)
            if body.size:
                fb, wb = fs[body], w_sorted[:, body]
                cov = np.clip((fb[None, :] - (cum[:, body] - wb)) / wb, 0.0, 1.0)
                md = (cov * wb * dz_sorted[:, body]).sum(axis=0)
                mean_dz[body] = md / np.maximum(fb, 1e-12)
            ramp = np.clip(fs / BED_RAMP_F, 0.0, 1.0)
            out[at] = z_sub + ramp * mean_dz * sig
            return out

        return f_of, zb_of

    # -- initial state -------------------------------------------------------------------------
    def initial_state(self, mode=None, seed_thickness_m=None) -> CryoState:
        mode = mode or self.p.init_mode
        n = self.n
        h = np.zeros(n)
        if seed_thickness_m is not None:
            h = np.where(self.land, np.maximum(np.asarray(seed_thickness_m, float), 0.0), 0.0)
            mode = "initial_state" if mode in (None, "cold_start") else mode
        elif mode in ("analytic_steady_seed", "paleoclimate_spinup"):
            from ..earth.icesheet import seed as vialov_seed

            if self.nbr is None:
                raise ValueError("a neighbour table is needed for the analytic seed")
            cool = self.p.paleo_cooling_k if mode == "paleoclimate_spinup" else 0.0
            smb_m = self.hex_bare_balance_mm(cool) / 1000.0 * 1000.0 / RHO_ICE
            t_ann = self.f.t_m.mean(axis=0)
            h = vialov_seed(
                mode, np.where(self.land, smb_m, -1.0), t_ann, self.land, self.nbr, self.g.spacing_m
            )
        elif mode == "paleo_seed_v50":
            from ..biomes.cryosphere import CryoParams as OldP
            from ..biomes.cryosphere import paleo_seed

            snow = (self.f.p_m * S._phase(self.f.t_m)).sum(axis=0)
            h = paleo_seed(self.f.t_m.mean(axis=0), snow, self.land, OldP())
        elif mode != "cold_start":
            raise ValueError(f"unknown init mode {mode!r}")
        ice = np.where(self.land, h * RHO_ICE * self.A, 0.0)
        st = CryoState(
            ice_kg=ice,
            firn_kg=np.zeros((N_FACETS, n)),
            span_yr=np.zeros((N_FACETS, n)),
            time_yr=0.0,
            revision=self.revision,
            seed_kg=float(ice.sum()),
            init_mode=mode,
        )
        return st

    def hex_bare_balance_mm(self, cooling_k: float = 0.0):
        """(n,) area-weighted facet balance of a bare ice surface (mm w.e./yr)."""
        out = np.full(self.n, -1.0e3)
        if not self.on.size:
            return out
        if cooling_k:
            on = self.on
            pot = S.annual(
                self.f.t_m[:, on] - cooling_k,
                self.f.p_m[:, on],
                self.f.sub_m[:, on],
                self.f.sigma_m[on],
                self.kf,
                self.p.smb,
            )
            bal = S.facet_balance_bare(pot, self.p.smb)
        else:
            bal = self.bare_balance
        out[self.on] = (bal * FACET_W[:, None]).sum(axis=0)
        return out

    # -- one step ------------------------------------------------------------------------------
    def advance(self, st: CryoState, dt: float, ledger: dict | None = None, diag=None,
                split_transport: bool = True, flow: bool | None = None):  # fmt: skip
        """One step of ``dt`` years in place; fluxes added to ``ledger`` (kg).

        Returns True when the transport of the step converged. With ``split_transport``
        (direct calls) a transport solve that does not converge is retried in halves (the
        SMB of the step is applied once, before the transport: Lie splitting); a sub-step
        that still does not converge after ``max_flow_splits`` halvings is not applied and the
        step returns False. :meth:`run` calls it without splitting on a trial copy and rolls
        the whole step back instead (CRYO-FIX-02 N01).

        The facet balance is evaluated on the land columns that can change (GWC-PERF-05): a
        column with no firn, no firn age, no ice and no surviving snow on any facet gives
        exact zeros for every firn, ice and body term (checked on the bare potentials, see
        ``_dead_ok``), so those columns are not computed; every array and every sum is then
        assembled in the layout of the whole land and is bitwise the one of the full loop."""
        if flow is None and self.p.flow and self.p.smb_split == "strang":
            return self._advance_strang(st, dt, ledger, diag, split_transport)
        use_flow = self.p.flow if flow is None else flow
        sp = self.p.smb
        on = self.on
        m = on.size
        h = st.ice_kg / (RHO_ICE * self.A)
        f = self.body_fraction(h)
        cols = self._live_columns(st, f) if self._dead_ok else None
        full = cols is None or cols.size >= m - 1
        if full:
            cols = np.arange(m)
            A_f = self.A_f
            b = self.bare
            w_s, cum_s, order = self._w_sorted, self._cum_sorted, self.order
        else:
            # the column subsets keep the memory layout of the land arrays (C order): numpy
            # reduces a (9, k) array along the facets in the order of its memory, so the sums
            # of a column are those of the full loop only in the same layout
            A_f = _take_cols(self.A_f, cols)
            b = {k: _take_cols(v, cols) for k, v in self.bare.items()}
            w_s, cum_s, order = (
                _take_cols(x, cols) for x in (self._w_sorted, self._cum_sorted, self.order)
            )
        oc = on[cols]
        fc = f[oc]
        cov_sorted = np.clip((fc[None, :] - (cum_s - w_s)) / w_s, 0.0, 1.0)
        cov = np.empty_like(cov_sorted)
        np.put_along_axis(cov, order, cov_sorted, axis=0)  # (9, k)
        covered = np.nonzero(fc > 0)[0]
        ice_pot = None
        if covered.size:
            cells = oc[covered]
            rise = SURFACE_RISE_SHARE * h[cells] / np.maximum(f[cells], 1e-12)
            ice_pot = S.annual(
                self.f.t_m[:, cells],
                self.f.p_m[:, cells],
                self.f.sub_m[:, cells],
                self.f.sigma_m[cells],
                self.kf[:, :, cols[covered]],
                sp,
                rise,
            )

        def blend(key):
            v = b[key].copy()
            if ice_pot is not None:
                c = cov[:, covered]
                v[:, covered] = (1.0 - c) * v[:, covered] + c * ice_pot[key]
            return v

        def part(key, use_ice):
            if not use_ice:
                return b[key]
            v = b[key].copy()
            if ice_pot is not None:
                v[:, covered] = ice_pot[key]
            return v

        u_share = 1.0 - cov
        c_share = cov
        # accumulation (kg / yr) and the snow fluxes (budget)
        acc = A_f * blend("surviving")
        snowfall = A_f * blend("snowfall")
        rain = A_f * blend("rain")
        s_melt = A_f * blend("snow_melt")
        s_sub = A_f * blend("snow_sublimation")
        # ablation of the firn, per part (uncovered / covered)
        firn0 = st.firn_kg[:, oc]
        removed_f = np.zeros_like(firn0)
        melt_f = np.zeros_like(firn0)
        used_cov = np.zeros_like(firn0)  # share of the covered ablation energy the firn used
        removed_cov = np.zeros_like(firn0)
        melt_cov = np.zeros_like(firn0)
        for share, use_ice in ((u_share, False), (c_share, True)):
            e = part("e_left", use_ice)
            sl = part("sub_left", use_ice)
            d_melt = A_f * share * sp.k_firn_mm * e * dt
            d_sub = A_f * share * sl * dt
            dem = d_melt + d_sub
            avail = firn0 * share
            take = np.minimum(avail, dem)
            frac = np.where(dem > 0, take / np.maximum(dem, 1e-30), 0.0)
            # take = melt + sublimation exactly, neither part negative by round-off
            d_sub_take = np.maximum(take - d_melt * frac, 0.0)
            d_melt_take = take - d_sub_take
            removed_f += take
            melt_f += d_melt_take
            if use_ice:
                used_cov = frac
                removed_cov = take
                melt_cov = d_melt_take
        firn1 = firn0 - removed_f
        sub_f = np.maximum(removed_f - melt_f, 0.0)
        melt_f = removed_f - sub_f
        # the rest of the covered ablation potential works on the dense ice
        e_i = part("e_left", True)
        sl_i = part("sub_left", True)
        left = 1.0 - used_cov
        dem_melt_i = (A_f * c_share * sp.k_ice_mm * e_i * dt * left).sum(axis=0)
        dem_sub_i = (A_f * c_share * sl_i * dt * left).sum(axis=0)
        dem_i = dem_melt_i + dem_sub_i
        ice_on = st.ice_kg[oc]
        take_i = np.minimum(ice_on, dem_i)
        fr_i = np.where(dem_i > 0, take_i / np.maximum(dem_i, 1e-30), 0.0)
        sub_i = np.maximum(take_i - dem_melt_i * fr_i, 0.0)
        melt_i = take_i - sub_i
        ice_on = ice_on - take_i
        # firn ages; the old part becomes ice
        # Herron-Langway close-off age from the temperature and the accumulation (N07)
        span0 = st.span_yr[:, oc]
        b_mwe = F.accumulation_mwe(acc, firn1, span0, A_f)
        t_c = F.close_off_age_hl(blend("t_mean"), b_mwe)
        firn2, span2, to_ice = F.step(firn1, span0, acc, dt, t_c)
        ice_on = ice_on + to_ice.sum(axis=0)
        undo = getattr(st, "_undo", None)
        if undo is not None:  # a trial step on shared firn arrays (``run``): keep the old columns
            undo.append((oc, st.firn_kg[:, oc], span0))
        st.firn_kg[:, oc] = firn2
        st.span_yr[:, oc] = span2
        st.ice_kg[oc] = ice_on

        # the arrays of the whole land: the columns not computed hold exact zeros (firn, ice,
        # body terms) or the bare fluxes (snow budget)
        def land_zero(v):
            if full:
                return v
            fortran = v.ndim > 1 and v.flags.f_contiguous and not v.flags.c_contiguous
            out = np.zeros(v.shape[:-1] + (m,), order="F" if fortran else "C")
            out[..., cols] = v
            return out

        def land_flux(key, v):
            if full:
                return v
            out = self._bare_flux[key].copy()
            out[:, cols[covered]] = v[:, covered]
            return out

        if ledger is not None:
            for key, val in (("snowfall_kg", ("snowfall", snowfall)), ("rain_kg", ("rain", rain)),
                             ("snow_melt_kg", ("snow_melt", s_melt)),
                             ("snow_sublimation_kg", ("snow_sublimation", s_sub))):  # fmt: skip
                if full or covered.size:
                    total = land_flux(*val).sum()
                else:
                    total = self._bare_flux_sum[val[0]]
                ledger[key] += float(total * dt)
            ledger["firn_melt_kg"] += float(land_zero(melt_f).sum())
            ledger["firn_sublimation_kg"] += float(land_zero(sub_f).sum())
            ledger["ice_melt_kg"] += float(land_zero(melt_i).sum())
            ledger["ice_sublimation_kg"] += float(land_zero(sub_i).sum())
            ledger["firn_to_ice_kg"] += float(land_zero(to_ice).sum())
        smb_cell = np.zeros(self.n)
        smb_cell[oc] = (acc.sum(axis=0) * dt - removed_f.sum(axis=0) - take_i) / max(dt, 1e-12)
        smb_body = np.zeros(self.n)
        acc_body = (A_f * cov * part("surviving", True)).sum(axis=0)
        smb_body[oc] = (acc_body * dt - removed_cov.sum(axis=0) - take_i) / max(dt, 1e-12)
        # the actual terms of the body balance (kg / yr): snowfall - melt - sublimation = SMB
        body_terms = {}
        if ice_pot is not None:
            w_b = A_f * cov
            inv = 1.0 / max(dt, 1e-12)
            for key, val in (
                ("snowfall", (w_b * part("snowfall", True)).sum(axis=0)),
                ("melt", (w_b * part("snow_melt", True)).sum(axis=0)
                 + melt_cov.sum(axis=0) * inv + melt_i * inv),
                ("sublimation", (w_b * part("snow_sublimation", True)).sum(axis=0)
                 + np.maximum(removed_cov - melt_cov, 0.0).sum(axis=0) * inv + sub_i * inv),
            ):  # fmt: skip
                body_terms[key] = np.zeros(self.n)
                body_terms[key][oc] = val
        if diag is not None:
            diag["firn_b_mwe"] = land_zero(F.accumulation_mwe(acc, firn2, span2, A_f))
        ok, flow_div, calv_sea, calv_lake, clamp_kg = self._flow(
            st, dt, ledger, diag, split_transport, use_flow
        )
        if diag is not None:
            # per-cell masses of the step (kg over dt) for the flux handoff (N02)
            ck = {}

            def put(key, facet_or_cell):
                a = np.zeros(self.n)
                v = np.asarray(facet_or_cell, dtype=np.float64)
                a[oc] = v.sum(axis=0) if v.ndim == 2 else v
                ck[key] = a

            def put_flux(key, v):  # the bare columns from the cache of this step length
                if full:
                    return put(key, v * dt)
                col = self._bare_flux_colsum(key, dt).copy()
                col[cols] = (v * dt).sum(axis=0)
                a = np.zeros(self.n)
                a[on] = col
                ck[key] = a

            put_flux("snowfall", snowfall)
            put_flux("rain", rain)
            put_flux("snow_melt", s_melt)
            put_flux("snow_sublimation", s_sub)
            put("accumulation", acc * dt)
            put("firn_melt", melt_f)
            put("firn_sublimation", sub_f)
            put("ice_melt", melt_i)
            put("ice_sublimation", sub_i)
            put("firn_to_ice", to_ice)
            ck["calving_sea"] = np.asarray(calv_sea, dtype=np.float64).copy()
            ck["calving_lake"] = np.asarray(calv_lake, dtype=np.float64).copy()
            diag["cell_kg"] = ck
        dust = (st.ice_kg > 0) & (st.ice_kg < ICE_DUST_M * RHO_ICE * self.A)
        if diag is not None:
            diag["cell_kg"]["dust_removed"] = np.where(dust, st.ice_kg, 0.0)
            diag["clamp_correction_kg"] = clamp_kg
        if dust.any():
            if ledger is not None:
                ledger["dust_removed_kg"] = ledger.get("dust_removed_kg", 0.0) + float(
                    st.ice_kg[dust].sum()
                )
            st.ice_kg = np.where(dust, 0.0, st.ice_kg)
        st.time_yr += dt
        if diag is not None:
            diag["smb_kg_yr"] = smb_cell
            diag["smb_body_kg_yr"] = smb_body
            for key, val in body_terms.items():
                diag[f"body_{key}_kg_yr"] = val
            diag["flux_div_kg_yr"] = flow_div
            diag["calving_sea_kg_yr"] = calv_sea / max(dt, 1e-12)
            diag["calving_lake_kg_yr"] = calv_lake / max(dt, 1e-12)
            diag["dt_yr"] = dt
        return ok

    def _flow(self, st, dt, ledger, diag, split_transport, use_flow):
        """The transport part of :meth:`advance` (in place on ``st.ice_kg``). Returns
        ``(ok, flow_div, calv_sea, calv_lake, clamp_kg)``."""
        flow_div = np.zeros(self.n)
        calv_sea = np.zeros(self.n)
        calv_lake = np.zeros(self.n)
        clamp_kg = 0.0
        ok = True
        if use_flow and (st.ice_kg > 0).any():
            h = st.ice_kg / (RHO_ICE * self.A)
            h_new, info = self.transport(h, dt, 0 if split_transport else self.p.max_flow_splits)
            ok = info["unconverged_substeps"] == 0
            if diag is not None:
                diag["transport_info"] = {
                    k: info.get(k) for k in ("reason", "iterations", "residual_max_m",
                                             "residual_p95_m", "residual_l1_rel", "linear_fail",
                                             "pileup", "substeps", "limited_donors",
                                             "limited_defect_m3")
                }  # fmt: skip
            clamp_kg = float(info["clamp_correction_m3"]) * RHO_ICE
            new_ice = h_new * RHO_ICE * self.A
            flow_div = (new_ice - st.ice_kg) / max(dt, 1e-12)
            calv_sea = info["calving_sea_m3"] * RHO_ICE
            calv_lake = info["calving_lake_m3"] * RHO_ICE
            flow_div = np.where(self.land, flow_div, 0.0)
            st.ice_kg = np.where(self.land, new_ice, 0.0)
            if diag is not None:
                diag["edges"] = info["edges"]
                diag["edge_q_m3"] = info["q_m3"]
                diag["edge_dt_yr"] = info.get("dt_last", dt)  # the last sub-step
                diag["flow_substeps"] = info.get("substeps", 1)
            if ledger is not None:
                ledger["calving_sea_kg"] += float(calv_sea.sum())
                ledger["calving_lake_kg"] += float(calv_lake.sum())
                ledger["clamp_correction_kg"] += info["clamp_correction_m3"] * RHO_ICE
                ledger["flow_moved_kg"] += (
                    info.get("flow_moved_m3", float(np.abs(info["q_m3"]).sum())) * RHO_ICE
                )
                ledger["flow_substeps"] = ledger.get("flow_substeps", 0) + info.get("substeps", 1)
                ledger["flow_unconverged_substeps"] = ledger.get(
                    "flow_unconverged_substeps", 0
                ) + info.get("unconverged_substeps", 0)
                ledger["transport_iterations"] = ledger.get("transport_iterations", 0) + int(
                    info.get("iterations_total", info.get("iterations", 0))
                )
                ledger["residual_max_m"] = max(
                    ledger.get("residual_max_m", 0.0), float(info.get("residual_max_m", 0.0))
                )
                ledger["limited_donors"] = ledger.get("limited_donors", 0) + info["limited_donors"]
        return ok, flow_div, calv_sea, calv_lake, clamp_kg

    def _advance_strang(self, st, dt, ledger, diag, split_transport):
        """``smb_split = strang``: SMB over ``dt/2``, the transport over ``dt``, SMB over
        ``dt/2``. The ledger takes the three parts; the per-cell masses of the diagnostic are
        the sums of the parts and its rates the means over the step."""
        t0 = st.time_yr
        d1 = {} if diag is not None else None
        d2 = {} if diag is not None else None
        df = {} if diag is not None else None
        self.advance(st, dt / 2.0, ledger, d1, flow=False)
        ok, flow_div, calv_sea, calv_lake, clamp_kg = self._flow(
            st, dt, ledger, df, split_transport, True
        )
        self.advance(st, dt / 2.0, ledger, d2, flow=False)
        st.time_yr = t0 + dt
        if diag is not None:
            diag.update(df)
            ck = {k: d1["cell_kg"][k] + d2["cell_kg"][k] for k in d1["cell_kg"]}
            ck["calving_sea"] = np.asarray(calv_sea, dtype=np.float64).copy()
            ck["calving_lake"] = np.asarray(calv_lake, dtype=np.float64).copy()
            diag["cell_kg"] = ck
            for k, v in d1.items():
                if k.endswith("_kg_yr") and not k.startswith(("flux_div", "calving")):
                    diag[k] = 0.5 * (v + d2[k])
            diag["firn_b_mwe"] = d2["firn_b_mwe"]
            diag["clamp_correction_kg"] = clamp_kg
            diag["flux_div_kg_yr"] = flow_div
            diag["calving_sea_kg_yr"] = calv_sea / max(dt, 1e-12)
            diag["calving_lake_kg_yr"] = calv_lake / max(dt, 1e-12)
            diag["dt_yr"] = dt
        return ok

    def _surface_at(self, h, cells):
        """:meth:`_surface` at the ascending ``cells`` only (bitwise the same values)."""
        cells = np.asarray(cells, dtype=np.int64)
        f = self.body_fraction(h)
        hc = np.asarray(h, dtype=np.float64)[cells]
        z = np.asarray(self.f.z_m, dtype=np.float64)
        bed = z[cells].copy()
        pos = self.on_pos[cells]
        lk = np.nonzero(pos >= 0)[0]
        if lk.size:
            cols = pos[lk]
            if cols.size < 2:  # (9, 1) is C and F contiguous at once: compute two columns
                cols = np.array([cols[0], (cols[0] + 1) % max(self.on.size, 1)])
            fon = f[self.on[cols]]
            w_s, cum_s, order = (
                _take_cols(x, cols) for x in (self._w_sorted, self._cum_sorted, self.order)
            )
            cov_sorted = np.clip((fon[None, :] - (cum_s - w_s)) / w_s, 0.0, 1.0)
            cov = np.empty_like(cov_sorted)
            np.put_along_axis(cov, order, cov_sorted, axis=0)
            mean_dz = (cov * FACET_W[:, None] * FACET_DZ[:, None]).sum(axis=0)
            mean_dz = np.where(fon > 0, mean_dz / np.maximum(fon, 1e-12), 0.0)
            ramp = np.clip(fon / BED_RAMP_F, 0.0, 1.0)
            val = z[self.on[cols]] + ramp * mean_dz * self.sigma[self.on[cols]]
            bed[lk] = val[: lk.size]
        fe = np.clip(f[cells], T.F_FLOOR, 1.0)
        s = bed + np.where(hc > 0, hc / fe, 0.0)
        return np.where(self.land[cells], s, np.asarray(self.f.water_surface_m)[cells])

    def _surface(self, h):
        """Ice (or bed / water) surface of the cells for cell-mean dense ice ``h`` (m)."""
        fe = np.clip(self.body_fraction(h), T.F_FLOOR, 1.0)
        s = self.bed_under_body(h) + np.where(h > 0, h / fe, 0.0)
        return np.where(self.land, s, self.f.water_surface_m)

    def transport(self, h, dt, depth: int = 0):
        """Flow of the dense ice over ``dt`` years.

        One fully implicit solve (:func:`transport.step`); it is valid when its residual
        converged and it did not pile ice up: within one step no cell gets much thicker than
        the thickest ice around it unless it fills a bed depression (surface maximum
        principle of the diffusion of ``s``). An invalid solve is split in two halves until
        ``depth`` reaches ``max_flow_splits``; a sub-step still invalid there is **not
        applied** (ice unchanged, ``unconverged_substeps`` counts it) - an unconverged solve
        is never accepted. The fluxes of the halves are summed, the ledger stays exact."""
        tol = T.SolverTol(atol_m=self.p.solver_atol_m, rtol=self.p.solver_rtol,
                          max_iter=self.p.picard)  # fmt: skip
        g = self.g
        seeds = (h > 0) & self.land
        if self._window and seeds.any() and dt > 0 and not np.any((h != 0) & ~self.land):
            # the solve on the window it reads (GWC-PERF-04): the ice and three rings around
            # it, renumbered in the order of the world - the same floating-point operations
            # as the solve on the whole world, whose other cells it never changes
            rings = T.ring_masks(g, seeds, T.SOLVE_RINGS)
            sub = T.SubGeometry(g, rings[T.SOLVE_RINGS])
            c = sub.cells
            f_of, zb_of = self._local_geometry(h, near=rings[2], cells=c)
            args = (f_of, zb_of, self.land[c], self.ocean[c], self.lake[c],
                    self.f.water_surface_m[c])  # fmt: skip
            h_loc, info = T.step(sub, h[c], *args, dt, tol=tol, embed=(c, self.n))
            h_new = np.zeros(self.n)
            h_new[c] = h_loc
            info["edges"] = sub.edges[info["edges"]]
            for k in ("calving_sea_m3", "calving_lake_m3"):
                full = np.zeros(self.n)
                full[c] = info[k]
                info[k] = full
            # thickest old ice of the cell and its neighbours (outside the window: no ice)
            hl = h[c]
            top = hl.copy()
            np.maximum.at(top, sub.i, hl[sub.j])
            np.maximum.at(top, sub.j, hl[sub.i])
            thin = np.ones(self.n, dtype=bool)
            thin[c] = h_loc <= PILEUP_RATIO * top + PILEUP_M
        else:
            f_of, zb_of = self._local_geometry(h)
            args = (f_of, zb_of, self.land, self.ocean, self.lake, self.f.water_surface_m)
            h_new, info = T.step(g, h, *args, dt, tol=tol)
            top = h.copy()  # thickest old ice of the cell and its neighbours
            np.maximum.at(top, g.i, h[g.j])
            np.maximum.at(top, g.j, h[g.i])
            thin = h_new <= PILEUP_RATIO * top + PILEUP_M
        info["iterations_total"] = info["iterations"]
        pile_ok = bool(np.all(thin))
        if not pile_ok:
            # the surface test on the thickened cells and their neighbours only (the others
            # pass ``thin``): the same values as the surfaces of the whole world
            bad = np.nonzero(~thin)[0]
            e = T.edges_of(g, bad)
            nb = np.unique(np.concatenate([bad, g.i[e], g.j[e]]))
            s_old = self._surface_at(h, nb)
            pos = np.searchsorted(nb, bad)
            s_top = s_old[pos].copy()
            loc = -np.ones(self.n, dtype=np.int64)
            loc[bad] = np.arange(bad.size)
            for a, b_ in ((g.i[e], g.j[e]), (g.j[e], g.i[e])):
                k = loc[a] >= 0
                np.maximum.at(s_top, loc[a[k]], s_old[np.searchsorted(nb, b_[k])])
            s_new = self._surface_at(h_new, bad)
            pile_ok = bool(np.all(s_new <= s_top + PILEUP_M))
        info["pileup"] = not pile_ok
        if not pile_ok and info["converged"]:
            info["reason"] = "pileup"
        valid = info["converged"] and pile_ok
        info["substeps"] = 1
        info["unconverged_substeps"] = 0 if valid else 1
        if valid:
            return h_new, info
        if depth >= self.p.max_flow_splits:
            # not applied: no flux, no calving (the caller sees unconverged_substeps)
            keep = dict(info)
            keep.update(edges=np.zeros(0, dtype=np.int64), q_m3=np.zeros(0),
                        calving_sea_m3=np.zeros(self.n), calving_lake_m3=np.zeros(self.n),
                        clamp_correction_m3=0.0, flow_moved_m3=0.0)  # fmt: skip
            return h.copy(), keep
        h1, a = self.transport(h, dt / 2.0, depth + 1)
        h2, b = self.transport(h1, dt / 2.0, depth + 1)
        out = dict(b)
        for k in ("calving_sea_m3", "calving_lake_m3"):
            out[k] = a[k] + b[k]
        for k in ("clamp_correction_m3", "limited_donors", "substeps", "unconverged_substeps",
                  "iterations_total"):  # fmt: skip
            out[k] = a[k] + b[k]
        out["residual_max_m"] = max(a["residual_max_m"], b["residual_max_m"])
        out["flow_moved_m3"] = a.get("flow_moved_m3", float(np.abs(a["q_m3"]).sum())) + b.get(
            "flow_moved_m3", float(np.abs(b["q_m3"]).sum())
        )
        out["dt_last"] = b.get("dt_last", dt / 2.0)
        return h2, out

    # -- time loop -----------------------------------------------------------------------------
    def dt_at(self, t_yr: float, level: int = 0) -> float:
        """Step length at time ``t``: doubling from ``first_step_years`` up to
        ``step_years / 2**level`` (the controller level of the state), deterministic in the
        absolute time. Steps end on multiples of their length, so a run split at a multiple
        of the longest step takes the same steps as a continuous one (U42)."""
        p = self.p
        cap = p.step_years / (2.0**level)
        dt = min(p.first_step_years, cap)
        while True:
            nxt = min(dt * 2.0, cap)
            if nxt <= dt or t_yr < dt * 2.0 - p.first_step_years - 1e-9:
                break
            dt = nxt
        end = (np.floor(t_yr / dt + 1e-9) + 1.0) * dt
        return float(end - t_yr)

    def run(self, st: CryoState, years: float, ledger=None, progress=None, t_stop=None,
            on_accept=None):  # fmt: skip
        """Advance ``st`` by ``years`` with the adaptive step controller. Every step is
        tried on a copy; a step whose transport does not converge is discarded whole (state,
        firn ages, ledger, time) and retried with half the length. Raises
        :class:`NumericalFailure` (``st`` = the last accepted state) when the step would fall
        below ``dt_min_years``. Returns the state and the last accepted step's diagnostic."""
        end = st.time_yr + years
        diag = {}
        p = self.p
        while st.time_yr < end - 1e-9:
            dt = min(self.dt_at(st.time_yr, st.dt_level), end - st.time_yr)
            trial = st.fork()
            led_t = dict(ledger) if ledger is not None else None
            d = {}
            try:
                ok = self.advance(trial, dt, led_t, d, split_transport=False)
            except BaseException:
                trial.rollback()
                raise
            if not ok:
                trial.rollback()
            trial.__dict__.pop("_undo", None)
            if ledger is not None:
                ledger["steps_attempted"] = ledger.get("steps_attempted", 0) + 1
            if ok:
                if p.dt_controller == "adaptive_v2":
                    _grow_v2(trial, p, dt)
                else:
                    # the step may grow only after easy solves (no more than a third of the
                    # iteration limit), never because the mass changed little
                    it_used = d.get("transport_info", {}).get("iterations") or 0
                    trial.dt_streak = trial.dt_streak + 1 if it_used <= p.picard // 3 else 0
                    if trial.dt_level > 0 and trial.dt_streak >= p.dt_grow_after:
                        trial.dt_level -= 1
                        trial.dt_streak = 0
                st.assign(trial)
                if ledger is not None:
                    led_t["steps_attempted"] = ledger["steps_attempted"]
                    ledger.clear()
                    ledger.update(led_t)
                    ledger["steps_accepted"] = ledger.get("steps_accepted", 0) + 1
                    ledger["dt_min_yr"] = min(ledger.get("dt_min_yr", np.inf), dt)
                    ledger["dt_max_yr"] = max(ledger.get("dt_max_yr", 0.0), dt)
                diag = d
                if on_accept is not None:
                    on_accept(d, dt)
                if progress is not None:
                    progress(st.time_yr)
                continue
            ti = d.get("transport_info", {})
            if ledger is not None:
                ledger["steps_rejected"] = ledger.get("steps_rejected", 0) + 1
                key = ("rejected_linear" if ti.get("linear_fail") else
                       "rejected_pileup" if ti.get("reason") == "pileup" else
                       "rejected_nonlinear")  # fmt: skip
                ledger[key] = ledger.get(key, 0) + 1
            if p.dt_controller == "adaptive_v2":
                _shrink_v2(st, p, dt)
            else:
                st.dt_level += 1
            st.dt_streak = 0
            if p.step_years / (2.0**st.dt_level) < p.dt_min_years:
                if ledger is not None:
                    ledger["numerical_stop"] = 1
                raise NumericalFailure(
                    f"transport did not converge at t={st.time_yr:.3f} yr with dt down to "
                    f"{dt:.3g} yr ({ti.get('reason')})"
                )
        return st, diag

    def spinup(self, st: CryoState, progress=None):
        """Spin-up in windows until convergence or the limits. Returns ``SpinupResult``."""
        p = self.p
        t0 = time.perf_counter()
        ledger = new_ledger(st)
        history = []
        good = 0
        status = "MAX_YEARS_NOT_CONVERGED"
        diag = {}
        prev = self._metrics(st)
        throughput_rate = float(self.hex_snowfall_kg_yr().sum())
        coarse = self.p
        refined = p.polish_step_years is not None and p.flow and p.polish_step_years < p.step_years
        phase = "adaptive"
        phase_info = {"polish_step_years": p.polish_step_years if refined else None}
        try:
            return self._spinup_loop(st, progress, ledger, history, good, status, diag, prev,
                                     throughput_rate, refined, phase, phase_info, t0)  # fmt: skip
        finally:
            self.p = coarse

    def _spinup_loop(self, st, progress, ledger, history, good, status, diag, prev,
                     throughput_rate, refined, phase, phase_info, t0):  # fmt: skip
        p = self.p
        max_years = p.max_years
        # reported progress (GWC-PERF-06): how far the window criteria are from being met, not
        # the share of ``max_years`` (a spin-up that converges after 20 000 of 50 000 years
        # showed 40 % at its end and seemed to stand still); never moves backwards
        est = {"done": 0.0, "r0": None}

        def report(t):
            progress(min(1.0, max(t / max(max_years, 1.0), est["done"])))

        while st.time_yr < max_years - 1e-9:
            win = min(p.window_years, p.max_years - st.time_yr)
            try:
                st, d_run = self.run(st, win, ledger, None if progress is None else report)
                diag = d_run or diag
            except NumericalFailure as exc:
                status = "NUMERICAL_FAILURE"
                ledger["numerical_failure"] = str(exc)
                break
            if not (np.all(np.isfinite(st.ice_kg)) and np.all(np.isfinite(st.firn_kg))):
                status = "NUMERICAL_FAILURE"
                break
            cur = self._metrics(st)
            scale_m = max(cur["mass_kg"], throughput_rate * win, 1.0)
            dm = abs(cur["mass_kg"] - prev["mass_kg"]) / scale_m
            scale_a = max(cur["area_m2"], prev["area_m2"], float(self.A_land.sum()) * 1e-6, 1.0)
            da = abs(cur["area_m2"] - prev["area_m2"]) / scale_a
            shape = float(np.abs(st.ice_kg - prev["ice_kg"]).sum()) / scale_m
            ok = dm <= p.tol_mass and da <= p.tol_area and shape <= p.tol_shape
            good = good + 1 if ok else 0
            est["done"] = max(est["done"], _spinup_share(est, p, phase, good, dm, da, shape))
            history.append(
                {
                    "phase": phase,
                    "year": round(st.time_yr, 1),
                    "mass_kg": cur["mass_kg"],
                    "ice_kg": cur["ice_only_kg"],
                    "area_km2": cur["area_m2"] / 1e6,
                    "rel_dmass": dm,
                    "rel_darea": da,
                    "rel_shape": shape,
                    "ok": bool(ok),
                }
            )
            prev = cur
            if cur["mass_kg"] <= 0 and throughput_rate <= 0:
                status = "CONVERGED"  # nothing can accumulate: the bare state is the answer
                break
            if st.time_yr >= p.min_years - 1e-9 and good >= p.windows_needed:
                if refined and phase == "adaptive":
                    # converged at long steps: continue at the refined step length
                    phase = "refined"
                    phase_info["adaptive_converged_yr"] = round(st.time_yr, 1)
                    self.p = replace(p, step_years=p.polish_step_years)
                    p = self.p
                    st.dt_level = 0
                    st.dt_streak = 0
                    st.dt_backoff = 0
                    st.dt_probe_cap = 0.0
                    good = 0
                    continue
                status = "CONVERGED"
                break
            if p.time_budget_s is not None and time.perf_counter() - t0 > p.time_budget_s:
                status = "BUDGET_STOP"
                break
        close_ledger(ledger, st)
        phase_info["final_phase"] = phase
        if phase == "refined":
            phase_info["refined_years"] = round(
                st.time_yr - phase_info.get("adaptive_converged_yr", st.time_yr), 1
            )
        return SpinupResult(st, status, ledger, history, diag, time.perf_counter() - t0,
                            phase_info)  # fmt: skip

    # -- helpers -------------------------------------------------------------------------------
    def hex_snowfall_kg_yr(self):
        out = np.zeros(self.n)
        out[self.on] = (self.bare["snowfall"] * FACET_W[:, None]).sum(axis=0) * self.A_land[self.on]
        return out

    def _metrics(self, st):
        h = st.ice_kg / (RHO_ICE * self.A)
        f = self.body_fraction(h)
        return {
            "mass_kg": st.mass_kg(),
            "ice_only_kg": float(st.ice_kg.sum()),
            "area_m2": float((f * self.A).sum()),
            "ice_kg": st.ice_kg.copy(),
        }

    def _revision(self):
        hsh = hashlib.sha1()
        for a in (
            self.f.t_m,
            self.f.p_m,
            self.f.sub_m,
            self.f.sigma_m,
            self.f.z_m,
            self.f.land,
            self.f.ocean,
            self.f.lake,
            self.g.area_m2,
        ):
            hsh.update(np.ascontiguousarray(np.asarray(a, dtype=np.float32)).tobytes())
        r = repr(replace(self.p, time_budget_s=None))
        if self.p.smb_split == "lie":
            r = r.replace(", smb_split='lie')", ")")
        if self.p.dt_controller == "legacy":  # the revisions of the legacy controller stay
            r = r.replace(", dt_controller='legacy')", ")")
        hsh.update(r.encode())
        return hsh.hexdigest()[:12]


#: adaptive_v2: longest streak a growth can require after repeated failed growths
DT_V2_MAX_STREAK = 48


def _grow_v2(st: CryoState, p: CryoParams, dt: float) -> None:
    """adaptive_v2 after an accepted step of ``dt``: a pending growth that this step tested
    (longer than the cap before it) succeeded; after the required streak of accepted steps
    the level drops by one whatever the iteration count (the legacy lock on more than
    ``picard // 3`` iterations held B05 at 15.6 yr for 317 steps, CR0)."""
    if st.dt_probe_cap > 0.0 and dt > st.dt_probe_cap * (1.0 + 1e-12):
        st.dt_backoff = 0
        st.dt_probe_cap = 0.0
    st.dt_streak += 1
    need = min(p.dt_grow_after * 2**st.dt_backoff, DT_V2_MAX_STREAK)
    if st.dt_level > 0 and st.dt_streak >= need:
        st.dt_probe_cap = p.step_years / (2.0**st.dt_level)
        st.dt_level -= 1
        st.dt_streak = 0


def _shrink_v2(st: CryoState, p: CryoParams, dt: float) -> None:
    """adaptive_v2 after a rejected step of ``dt`` (the state is rolled back): the level
    rises until the cap is at most ``dt / 2``, so the next attempt is really shorter (the
    legacy +1 level kept a ramp- or alignment-limited step at the same length). A rejected
    test of a growth doubles the streak the next growth needs."""
    if st.dt_probe_cap > 0.0 and dt > st.dt_probe_cap * (1.0 + 1e-12):
        st.dt_backoff += 1
        st.dt_probe_cap = 0.0
    level = st.dt_level + 1
    while p.step_years / (2.0**level) > dt / 2.0 * (1.0 + 1e-12):
        level += 1
    st.dt_level = level


def _spinup_share(est, p, phase, good, dm, da, shape) -> float:
    """Estimated share of a spin-up done after a window (progress display only): the long-step
    phase covers 0..0.85 by the log distance of the worst window criterion to its threshold
    (relative to the first window), the refined phase 0.85..1 by its windows in a row."""
    r = max(dm / p.tol_mass, da / p.tol_area, shape / p.tol_shape, 1e-12)
    if phase != "adaptive":
        return 0.85 + 0.15 * min(1.0, good / max(p.windows_needed, 1))
    if est["r0"] is None:
        est["r0"] = max(r, 1.0 + 1e-9)
    r0 = est["r0"]
    near = 1.0 if r <= 1.0 else max(0.0, math.log(r0 / r) / math.log(r0)) if r0 > 1.0 else 0.0
    share = 0.75 * min(1.0, near) + 0.10 * min(1.0, good / max(p.windows_needed, 1))
    return min(0.85, share)


@dataclass
class SpinupResult:
    state: CryoState
    status: str
    ledger: dict
    history: list
    diag: dict
    runtime_s: float
    phases: dict = field(default_factory=dict)


def new_ledger(st: CryoState) -> dict:
    led = {k: 0.0 for k in LEDGER_KEYS}
    led["initial_kg"] = st.mass_kg()
    led["limited_donors"] = 0
    for k in SOLVER_KEYS:
        led[k] = 0
    return led


def solver_record(led: dict) -> dict:
    """The solver counters of a ledger and the published validity flag: the transport of a
    run is valid when no unconverged solve was accepted and the controller did not stop."""
    rec = {k: led.get(k, 0) for k in SOLVER_KEYS}
    for k in ("dt_min_yr", "dt_max_yr", "residual_max_m", "flow_unconverged_substeps"):
        if k in led:
            rec[k] = led[k]
    rec["transport_valid"] = bool(
        rec["accepted_unconverged"] == 0
        and not rec["numerical_stop"]
        and led.get("flow_unconverged_substeps", 0) == 0
    )
    return rec


def close_ledger(led: dict, st: CryoState) -> dict:
    led["final_kg"] = st.mass_kg()
    expect = (
        led["initial_kg"]
        + led["snowfall_kg"]
        - led["snow_melt_kg"]
        - led["snow_sublimation_kg"]
        - led["firn_melt_kg"]
        - led["firn_sublimation_kg"]
        - led["ice_melt_kg"]
        - led["ice_sublimation_kg"]
        - led["calving_sea_kg"]
        - led["calving_lake_kg"]
        + led["clamp_correction_kg"]
        - led.get("dust_removed_kg", 0.0)
    )
    led["residual_kg"] = led["final_kg"] - expect
    thr = max(
        led["initial_kg"],
        led["snowfall_kg"],
        led["final_kg"],
        led["snow_melt_kg"]
        + led["firn_melt_kg"]
        + led["ice_melt_kg"]
        + led["calving_sea_kg"]
        + led["calving_lake_kg"],
        1.0,
    )
    led["throughput_kg"] = thr
    led["relative_residual"] = abs(led["residual_kg"]) / thr
    return led
