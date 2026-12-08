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
    picard: int = 6
    max_flow_splits: int = 7  # a transport step may be halved this often (250 yr -> ~2 yr)
    # convergence of a window (engineering thresholds of the TZ, to be calibrated)
    tol_mass: float = 1.0e-3
    tol_area: float = 5.0e-3
    tol_shape: float = 5.0e-3
    windows_needed: int = 2
    # body footprint (P0 hypsometric approximation): volume-area scaling of the ice complex
    # of a cell [Bahr et al. 1997], the cell buried once the mean ice exceeds the relief
    va_c_km: float = 0.034
    va_gamma: float = 1.375
    bury_sigma_k: float = 2.0
    bury_min_m: float = 100.0
    time_budget_s: float | None = None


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

    def copy(self):
        return CryoState(
            self.ice_kg.copy(),
            self.firn_kg.copy(),
            self.span_yr.copy(),
            self.time_yr,
            self.revision,
            self.seed_kg,
            self.init_mode,
        )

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


PILEUP_RATIO = 1.0
PILEUP_M = 5
# a cell-mean dense ice below this (1 micrometre) is numerical dust of the flux limiter
# (seen down to 1e-310 kg): it is removed as a booked sink, so that a body, its form and
# its thickness exist on exactly the same cells (no body fraction that underflows to 0)
ICE_DUST_M = 1.0e-6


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
        self.bare_balance = bal
        self.sigma = np.maximum(np.nan_to_num(forcing.sigma_m), 0.0)
        self.revision = self._revision()

    # -- geometry of the body ------------------------------------------------------------------
    def body_fraction(self, h):
        """Body fraction of the cell (0..1) for the cell-mean dense ice ``h`` (m)."""
        p = self.p
        h = np.maximum(np.asarray(h, dtype=np.float64), 0.0)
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
        """Mean bed elevation under the body (m); the cell mean where there is no body."""
        z = np.asarray(self.f.z_m, dtype=np.float64)
        f = self.body_fraction(h)
        out = z.copy()
        if self.on.size:
            cov = self.facet_cover(f)
            fon = f[self.on]
            mean_dz = (cov * FACET_W[:, None] * FACET_DZ[:, None]).sum(axis=0)
            mean_dz = np.where(fon > 0, mean_dz / np.maximum(fon, 1e-12), 0.0)
            out[self.on] = z[self.on] + mean_dz * self.sigma[self.on]
        return out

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
    def advance(self, st: CryoState, dt: float, ledger: dict | None = None, diag=None):
        """One step of ``dt`` years in place; fluxes added to ``ledger`` (kg)."""
        sp = self.p.smb
        on = self.on
        A_f = FACET_W[:, None] * self.A_land[on][None, :]  # (9, m) m2
        h = st.ice_kg / (RHO_ICE * self.A)
        f = self.body_fraction(h)
        cov = self.facet_cover(f)  # (9, m)
        b = self.bare
        covered = np.nonzero(f[on] > 0)[0]
        ice_pot = None
        if covered.size:
            cells = on[covered]
            rise = SURFACE_RISE_SHARE * h[cells] / np.maximum(f[cells], 1e-12)
            ice_pot = S.annual(
                self.f.t_m[:, cells],
                self.f.p_m[:, cells],
                self.f.sub_m[:, cells],
                self.f.sigma_m[cells],
                self.kf[:, :, covered],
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
        firn0 = st.firn_kg[:, on]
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
        ice_on = st.ice_kg[on]
        take_i = np.minimum(ice_on, dem_i)
        fr_i = np.where(dem_i > 0, take_i / np.maximum(dem_i, 1e-30), 0.0)
        sub_i = np.maximum(take_i - dem_melt_i * fr_i, 0.0)
        melt_i = take_i - sub_i
        ice_on = ice_on - take_i
        # firn ages; the old part becomes ice
        t_c = F.close_off_age(blend("t_mean"), 15.0)
        firn2, span2, to_ice = F.step(firn1, st.span_yr[:, on], acc, dt, t_c)
        ice_on = ice_on + to_ice.sum(axis=0)
        st.firn_kg[:, on] = firn2
        st.span_yr[:, on] = span2
        st.ice_kg[on] = ice_on
        if ledger is not None:
            ledger["snowfall_kg"] += float(snowfall.sum() * dt)
            ledger["rain_kg"] += float(rain.sum() * dt)
            ledger["snow_melt_kg"] += float(s_melt.sum() * dt)
            ledger["snow_sublimation_kg"] += float(s_sub.sum() * dt)
            ledger["firn_melt_kg"] += float(melt_f.sum())
            ledger["firn_sublimation_kg"] += float(sub_f.sum())
            ledger["ice_melt_kg"] += float(melt_i.sum())
            ledger["ice_sublimation_kg"] += float(sub_i.sum())
            ledger["firn_to_ice_kg"] += float(to_ice.sum())
        smb_cell = np.zeros(self.n)
        smb_cell[on] = (acc.sum(axis=0) * dt - removed_f.sum(axis=0) - take_i) / max(dt, 1e-12)
        smb_body = np.zeros(self.n)
        acc_body = (A_f * cov * part("surviving", True)).sum(axis=0)
        smb_body[on] = (acc_body * dt - removed_cov.sum(axis=0) - take_i) / max(dt, 1e-12)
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
                body_terms[key][on] = val
        flow_div = np.zeros(self.n)
        calv_sea = np.zeros(self.n)
        calv_lake = np.zeros(self.n)
        if self.p.flow and (st.ice_kg > 0).any():
            h = st.ice_kg / (RHO_ICE * self.A)
            h_new, info = self.transport(h, dt)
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
                ledger["limited_donors"] = ledger.get("limited_donors", 0) + info["limited_donors"]
        dust = (st.ice_kg > 0) & (st.ice_kg < ICE_DUST_M * RHO_ICE * self.A)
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
        return st

    def _surface(self, h):
        """Ice (or bed / water) surface of the cells for cell-mean dense ice ``h`` (m)."""
        fe = np.clip(self.body_fraction(h), T.F_FLOOR, 1.0)
        s = self.bed_under_body(h) + np.where(h > 0, h / fe, 0.0)
        return np.where(self.land, s, self.f.water_surface_m)

    def transport(self, h, dt, depth: int = 0):
        """Flow of the dense ice over ``dt`` years with adaptive sub-steps.

        Shallow-ice flow spreads ice; within one step no cell gets much thicker than the
        thickest ice around it. A step whose lagged (Picard) coefficients piled ice up
        beyond ``PILEUP_RATIO * max + PILEUP_M`` of the neighbourhood and raised its surface
        above every old surface around it - the artefact of a
        too long linearised step (on polN1 one 250-yr step stacked 37 km of ice into one
        cell) - is rejected. Otherwise the step is split in two halves (at most ``max_flow_splits``
        times); the fluxes of the halves are summed, the ledger stays exact either way."""
        args = (self.body_fraction, self.bed_under_body, self.land, self.ocean, self.lake,
                self.f.water_surface_m)  # fmt: skip
        h_new, info = T.step(self.g, h, *args, dt, picard=self.p.picard)
        g = self.g
        top = h.copy()  # thickest old ice of the cell and its neighbours
        np.maximum.at(top, g.i, h[g.j])
        np.maximum.at(top, g.j, h[g.i])
        thin = h_new <= PILEUP_RATIO * top + PILEUP_M
        ok = bool(np.all(thin))
        if not ok:
            # a cell filling a bed depression legitimately grows thicker than its neighbours;
            # it is a pile-up only when its ice surface also rises above every old surface of
            # the neighbourhood (surface maximum principle of the diffusion of s)
            s_old, s_new = self._surface(h), self._surface(h_new)
            s_top = s_old.copy()
            np.maximum.at(s_top, g.i, s_old[g.j])
            np.maximum.at(s_top, g.j, s_old[g.i])
            ok = bool(np.all(thin | (s_new <= s_top + PILEUP_M)))
        if ok or depth >= self.p.max_flow_splits:
            info["substeps"] = 1
            info["unconverged_substeps"] = 0 if ok else 1
            return h_new, info
        h1, a = self.transport(h, dt / 2.0, depth + 1)
        h2, b = self.transport(h1, dt / 2.0, depth + 1)
        out = dict(b)
        for k in ("calving_sea_m3", "calving_lake_m3"):
            out[k] = a[k] + b[k]
        for k in ("clamp_correction_m3", "limited_donors", "substeps", "unconverged_substeps"):
            out[k] = a[k] + b[k]
        out["flow_moved_m3"] = a.get("flow_moved_m3", float(np.abs(a["q_m3"]).sum())) + b.get(
            "flow_moved_m3", float(np.abs(b["q_m3"]).sum())
        )
        out["dt_last"] = b.get("dt_last", dt / 2.0)
        return h2, out

    # -- time loop -----------------------------------------------------------------------------
    def dt_at(self, t_yr: float) -> float:
        """Step length at time ``t``: doubling from ``first_step_years`` up to
        ``step_years``, deterministic in the absolute time."""
        p = self.p
        dt = min(p.first_step_years, p.step_years)
        while True:
            nxt = min(dt * 2.0, p.step_years)
            # the doubled step starts once the shorter steps have covered 2 dt - first
            if nxt <= dt or t_yr < dt * 2.0 - p.first_step_years - 1e-9:
                break
            dt = nxt
        # steps end on multiples of their length: a run split at a multiple of the longest
        # step (every spin-up window boundary) takes the same steps as a continuous one (U42)
        end = (np.floor(t_yr / dt + 1e-9) + 1.0) * dt
        return float(end - t_yr)

    def run(self, st: CryoState, years: float, ledger=None, progress=None, t_stop=None):
        """Advance ``st`` by ``years`` with the step schedule; stops early at ``t_stop``
        (absolute time of a safe boundary). Returns the state and the last-step diagnostic."""
        end = st.time_yr + years
        diag = {}
        while st.time_yr < end - 1e-9:
            dt = min(self.dt_at(st.time_yr), end - st.time_yr)
            self.advance(st, dt, ledger, diag)
            if progress is not None:
                progress(st.time_yr)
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
        while st.time_yr < p.max_years - 1e-9:
            win = min(p.window_years, p.max_years - st.time_yr)
            st, diag = self.run(
                st,
                win,
                ledger,
                None
                if progress is None
                else (lambda t: progress(min(1.0, t / max(p.max_years, 1.0)))),
            )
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
            history.append(
                {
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
                status = "CONVERGED"
                break
            if p.time_budget_s is not None and time.perf_counter() - t0 > p.time_budget_s:
                status = "BUDGET_STOP"
                break
        close_ledger(ledger, st)
        return SpinupResult(st, status, ledger, history, diag, time.perf_counter() - t0)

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
        hsh.update(repr(replace(self.p, time_budget_s=None)).encode())
        return hsh.hexdigest()[:12]


@dataclass
class SpinupResult:
    state: CryoState
    status: str
    ledger: dict
    history: list
    diag: dict
    runtime_s: float


def new_ledger(st: CryoState) -> dict:
    led = {k: 0.0 for k in LEDGER_KEYS}
    led["initial_kg"] = st.mass_kg()
    led["limited_donors"] = 0
    return led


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
