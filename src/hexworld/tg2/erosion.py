"""TG2 M1: Erosion & Sediment 2.0 prototype (TZ TG2 §5.4; codex 88, 111-115, 122-125).

Each hex keeps a **sub-hex hypsometry** instead of one height: an interfluve surface
``z_ridge`` and a valley floor ``z_valley`` that covers the share ``f_v`` of the hex
(codex 115). The mean surface is ``(1 - f_v) z_ridge + f_v z_valley``; at a given
``f_v`` an incision ``dz`` of the valley lowers the mean by ``f_v dz`` and removes the
volume ``A f_v dz`` (TZ T05: 1000 m of incision at f = 0.08 on 1000 km^2 is 80 m of mean
and 80 km^3).

``f_v`` is a per-hex state (TG2 M2): it is the hex's place in the Strahler (1952) cycle.
A freshly incised surface is *young* (narrow valleys, f_v = 0.08, hypsometric integral
~0.9); the valley sides retreat in parallel and widen the valleys until the interfluves
become crests (*mature*, f_v = f_max); after that the crests are lowered by creep (*old
age*). Without this the hex mean never shows the dissection of a plateau: with a fixed
f_v = 0.08 a 660 m deep valley network moved the mean of a 30 Myr old plateau by ~50 m
(measured on a 500x300 world against the ETOPO1 reference, docs/TG2_AUDIT.md §10).

One step of length ``dt``:

1. **Uplift** ``U dt`` lifts ridge and valley alike (no erosion, no mass).
2. **Routing** of the valley floors by priority flood; the flooded surface is only a
   routing surface (lakes), the physical heights are never filled (TZ §5.4).
3. **River incision** of the valley floors: ``E = max(0, K A^m S - E_c)``, n = 1, solved
   implicitly from the outlets up (Braun & Willett 2013; codex 88, 124)::

       a = K A^m / d,  z* = z + U dt
       dz = dt max(0, a (z* - z_receiver_new) - E_c) / (1 + a dt),  z_new = z* - dz

   ``A`` is the discharge-equivalent area ``Q / q_ref`` in m^2; ``K`` therefore has units
   m^(1-2m)/yr. Sediment on the valley floor is taken first and lowers the bedrock
   erodibility by ``exp(-H_s / H*)`` (codex 113). Nothing is cut inside a lake.
4. **Sub-hex hillslopes**: the valley sides retreat at ``r_s`` (m/yr, scaled by rock
   resistance and runoff like K): ``df_v/dt = 2 r_s / lambda_v * rel / (rel + h_0)`` with
   the valley spacing ``lambda_v`` (a physical length, so the result does not depend on the
   hex size); the rock between the old and the new valley edge (``A df_v rel``) joins the
   river load. A surface whose relief is filled (< 1 m) starts young again. Then the
   interfluve relaxes towards the valley floor: in old age (f_v = f_max) in proportion to
   the relief at Ahnert's 1970 rate (0.15 mm/yr per km of relief), before that by linear
   creep over the ridge-to-valley length ``l_h`` (``d(z_r - z_v)/dt = -2 D_h (z_r - z_v) / l_h^2``
   with a physical ``D_h`` in m^2/yr); relief above the threshold ``S_c l_h`` fails at once
   (landslides, codex 90), so in an active belt the mean surface follows the valley
   incision. The removed rock becomes sediment in the valley and joins the river load.
   Mean-surface slopes between hexes above ``S_hex`` fail into the lower neighbour's load.
   No hex-to-hex smoothing: the neighbouring hexes are coupled by the rivers (optional
   conservative edge diffusion ``D_hex`` with a stability limit).
5. **Sediment routing**: the load moves down the receivers with capacity
   ``Q_c = k_t A S`` (m^3/yr of solids); the excess is deposited on the valley floor, never
   above the receiver's level (no new pits); lakes keep everything up to their spill level;
   what reaches the sea or the window edge leaves (``M_out``; marine deposition is M5).
6. **Regional isostasy** of the net load change (eroded rock minus deposited sediment):
   ``w = G_alpha * (-dsigma) / rho_m``, a Gaussian flexural kernel of width ``alpha``
   (codex 114). It moves ridge and valley; it creates no mass. The prescribed uplift is
   *rock uplift* and already contains the isostatic response of the active belt, so with
   ``uplift_includes_isostasy`` a hex rises by ``max(u dt, w)``, not ``u dt + w``; where
   nothing is prescribed (an ancient belt) the rebound acts in full.

Ledger in kg of solids, float64 (codex 123, 125, TZ T15)::

    M_eroded_bedrock + M_eroded_sediment + M_in = M_deposited + M_out + dM_in_transport

Bulk sediment volume and solid mass are kept apart through the porosity ``phi``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace

import numpy as np

from ..stages.hydrology import Graph, accumulate
from .routing import fast_route

YEAR_S = 365.25 * 86400.0


@dataclass(frozen=True)
class Params:
    """[К] engineering values of the prototype; the legacy v4 values where they overlap."""

    k_stream: float = 1.0e-6  # m^(1-2m)/yr on valley floors; Alps-like relief (ADR-TG2-002)
    m_exponent: float = 0.5
    incision_threshold_m_yr: float = 0.0  # E_c
    # alluvial grade: a river does not cut below this slope to its receiver (Amazon ~2e-5,
    # Ob ~4e-5); 3000 km of lowland river keep ~100 m, not 0 m, at their head
    alluvial_slope: float = 3.0e-5
    # lake fills are graded plains rising upstream from the outlet by the river grade below
    # (False: the fill of 1.25 and earlier, one flat level per lake)
    lake_fill_graded: bool = True
    # steepest grade of such a plain. The default is alluvial_slope (0.03 m/km, the Amazon
    # lowland; lacustrine plains are as flat): with 0.1-0.3 m/km the wedges built above the
    # spill of the many shallow lakes of a noisy table held the knickpoint back at coarse
    # steps (test T27: 6 / 24 steps 0.29 instead of 0.53; 0.03 m/km gives 0.59)
    lake_fill_max_slope: float = 3.0e-5
    # graded river (Mackin 1948): an alluvial river keeps the slope that carries its load
    # with its discharge, S = c Q^-b (m^3/s; Leopold & Wolman 1957 slope-discharge relation,
    # b = 0.44). c = 2.3e-3 gives 4e-5 at 10^4 m^3/s (lower Mississippi ~5e-5), 3e-4 at
    # 100 m^3/s, 2.3e-3 at 1 m^3/s. Without it every lowland river is cut to
    # ``alluvial_slope`` over 70 Myr and the plains become a sea-level peneplain (inter-hex
    # gradient 0.26 m/km against 0.46-0.49 for the Amazon and West Siberia, ETOPO1 at 50 km).
    # 0: the constant ``alluvial_slope`` only.
    grade_coeff: float = 2.3e-3
    grade_exponent: float = 0.44
    grade_max_slope: float = 0.01
    reference_runoff_mm_yr: float = 300.0  # A = Q / q_ref (legacy v4)
    valley_fraction: float = 0.08  # initial f_v of a young surface, codex 115 example
    # Strahler cycle (M2): parallel retreat of the valley sides widens the valleys
    slope_retreat_m_yr: float = 5.0e-4  # r_s, 0.5 km/Myr (escarpment retreat order)
    valley_spacing_m: float = 8000.0  # lambda_v, spacing of the incised valleys
    max_valley_fraction: float = 0.65  # f_max: the interfluves are crests (maturity)
    retreat_relief_m: float = 50.0  # h_0: below this relief there is no slope to retreat
    # old age: once the interfluves are crests (f_v = f_max) they are lowered in proportion
    # to the local relief, Ahnert (1970): denudation 0.1535 mm/kyr per metre of relief
    old_age_rate_per_yr: float = 1.535e-7
    hillslope_d_m2_yr: float = 0.01  # D_h, soil-creep order (not a 25-km effective value)
    hillslope_length_m: float = 1500.0  # l_h, ridge-to-valley distance
    critical_slope: float = 0.6  # S_c (~31 deg): relief above S_c l_h fails (codex 90)
    hex_diffusivity_m2_yr: float = 0.0  # D_hex between hexes (0: none)
    hex_critical_slope: float = 0.05  # S_hex between hex means; 0.05: same relief at 25/75 km
    k_transport: float = 0.2  # Q_c = k_t A S, m/yr; 10x legacy: no hex diffusion carries load
    cover_scale_m: float = 2.0  # H* of the sediment cover
    sediment_k_factor: float = 2.0  # K of loose sediment / K of default rock
    rho_rock: float = 2700.0
    rho_grain: float = 2650.0
    porosity: float = 0.35
    rho_mantle: float = 3300.0
    flexure_km: float = 60.0  # 0: no isostatic response
    # flexure of old, stiff lithosphere (``SurfaceState.stiffness`` = 1): cratons have an
    # elastic thickness Te 60-100 km, flexural parameter alpha = (4D / (rho_m g))^1/4
    # ~115-170 km, against ~60 km for Te ~25 km of young belts. With 60 km everywhere the
    # most eroded valley hexes rebounded more than their neighbours and reversed the graded
    # platform rivers (closed pits on 4-6 % of the hexes, Earth 1-4 %). 0: ``flexure_km``.
    flexure_old_km: float = 150.0
    # tectonic ceiling of the *uplift* (crustal strength, the legacy soft knee at 0.82 cap);
    # 0 = none. Applied to the uplift input only - erosion and the result are never clipped
    uplift_limit_m: float = 0.0
    uplift_includes_isostasy: bool = True  # rise = max(u dt, w): no double counting
    steps: int = 8
    duration_yr: float = 2.0e6


@dataclass
class SurfaceState:
    """Sub-hex surface; all arrays 1-D over the graph cells."""

    z_ridge: np.ndarray
    z_valley: np.ndarray
    sediment_m: np.ndarray  # bulk thickness on the valley floor
    valley_fraction: np.ndarray  # f_v per hex (float accepted, broadcast)
    area_m2: float
    # bulk sediment on the interfluves: a lake or a subsiding basin filled above the ridges
    ridge_sediment_m: np.ndarray | None = None

    # per-hex totals for the pipeline (hex-mean metres of rock / bulk sediment), and the
    # sediment flux of the last step and the total delivery at the outlets (kg)
    eroded_m: np.ndarray | None = None
    deposited_m: np.ndarray | None = None
    flux_kg: np.ndarray | None = None
    delivered_kg: np.ndarray | None = None
    # lithosphere stiffness 0 (young belt, ``Params.flexure_km``) .. 1 (craton,
    # ``Params.flexure_old_km``); the engine derives it from the crust age
    stiffness: np.ndarray | None = None

    def __post_init__(self):
        f = np.asarray(self.valley_fraction, dtype=np.float64)
        self.valley_fraction = np.broadcast_to(f, self.z_ridge.shape).copy()
        for name in ("ridge_sediment_m", "eroded_m", "deposited_m", "flux_kg", "delivered_kg"):
            if getattr(self, name) is None:
                setattr(self, name, np.zeros_like(self.z_ridge))

    def stored_sediment_m3(self) -> float:
        """Bulk sediment volume in the hexes (valley floors and buried interfluves), m^3."""
        f = self.valley_fraction
        return float(np.sum(self.sediment_m * f + self.ridge_sediment_m * (1.0 - f)) * self.area_m2)

    @property
    def z_mean(self) -> np.ndarray:
        f = self.valley_fraction
        return (1.0 - f) * self.z_ridge + f * self.z_valley

    @classmethod
    def from_mean(cls, z_mean, area_m2, valley_fraction=0.08, valley_depth_m=0.0, sediment_m=None):
        """A hex with a known mean and a valley ``valley_depth_m`` below the interfluve."""
        z = np.asarray(z_mean, dtype=np.float64)
        f = float(valley_fraction)
        d = np.broadcast_to(np.asarray(valley_depth_m, dtype=np.float64), z.shape)
        zr = z + f * d
        zv = zr - d
        sed = np.zeros_like(z) if sediment_m is None else np.asarray(sediment_m, np.float64).copy()
        return cls(zr.copy(), zv.copy(), sed, f, float(area_m2))

    def incise_valley(self, dz_m) -> float:
        """Lower the valley floors by ``dz_m`` (fixed ``f_v``); returns the bulk volume, m^3."""
        dz = np.asarray(dz_m, dtype=np.float64)
        self.z_valley = self.z_valley - dz
        return float(np.sum(self.area_m2 * self.valley_fraction * dz))


@dataclass
class Ledger:
    eroded_bedrock_kg: float = 0.0
    eroded_sediment_kg: float = 0.0
    hillslope_kg: float = 0.0  # rock moved from interfluves into the valleys (part of bedrock)
    inflow_kg: float = 0.0
    deposited_kg: float = 0.0
    out_sea_kg: float = 0.0
    out_edge_kg: float = 0.0
    in_transport_kg: float = 0.0
    isostatic_volume_m3: float = 0.0  # geometry only, no mass
    steps: list = field(default_factory=list)

    def residual_kg(self) -> float:
        lhs = self.eroded_bedrock_kg + self.eroded_sediment_kg + self.inflow_kg
        rhs = self.deposited_kg + self.out_sea_kg + self.out_edge_kg + self.in_transport_kg
        return lhs - rhs

    def relative_residual(self) -> float:
        moved = self.eroded_bedrock_kg + self.eroded_sediment_kg + self.inflow_kg
        return abs(self.residual_kg()) / moved if moved > 0 else abs(self.residual_kg())


def implicit_incision(z_star, receiver, order, a_dt, ec_dt, skip, min_drop=None):
    """The implicit threshold pass of the docstring; downstream first. Returns new heights.

    ``a_dt = K A^m dt / d`` per cell, ``ec_dt = E_c dt``. A cell never ends below its
    receiver's new height because ``a_dt (z* - z_r) - ec_dt <= a_dt (z* - z_r)``.
    ``min_drop`` (per cell, m): the cell is never cut below ``z_r + min_drop`` (grade).
    """
    zs = np.asarray(z_star, dtype=np.float64).tolist()
    zn = list(zs)
    al = np.asarray(a_dt, dtype=np.float64).tolist()
    rc = np.asarray(receiver).tolist()
    sk = np.asarray(skip).tolist()
    md = [0.0] * len(zs) if min_drop is None else np.asarray(min_drop, np.float64).tolist()
    ec = float(ec_dt)
    for c in np.asarray(order).tolist():
        r = rc[c]
        if sk[c] or r == c:
            continue
        drop = zs[c] - zn[r] - md[c]
        cut = al[c] * drop - ec
        if drop > 0.0 and cut > 0.0:
            zn[c] = zs[c] - cut / (1.0 + al[c])
    return np.asarray(zn)


def _gauss_flexure(load, shape, spacing_m, alpha_km):
    from scipy.ndimage import gaussian_filter

    if alpha_km <= 0:
        return load
    sig_y = alpha_km * 1000.0 / spacing_m
    sig_x = alpha_km * 1000.0 / (spacing_m * math.sqrt(3.0) / 2.0)
    g = gaussian_filter(load.reshape(shape), (sig_y, sig_x), mode="constant", truncate=3.0)
    return g.ravel()


def step(
    state: SurfaceState,
    graph: Graph,
    outlet,
    runoff_mm_yr,
    uplift_m_yr,
    p: Params,
    dt: float,
    ledger: Ledger,
    shape=None,
    spacing_m=None,
    resistance=None,
    sea=None,
    frozen=None,
    rebound: bool = True,
):
    """Advance ``state`` by ``dt`` years in place; returns a dict of step diagnostics.
    ``frozen`` hexes are not uplifted, their slopes do not erode and they collect no
    sediment (a load passes through); rivers are graded across them. The platform
    spin-up of ``tg2.engine`` keeps the young orogens out of the long history this way.
    ``rebound=False``: no isostatic response to this step's unloading (the last step of a
    history, see ``evolve``)."""
    n = state.z_ridge.size
    A = state.area_m2
    f = state.valley_fraction.copy()  # this step's valley share (incision, deposition)
    sea = np.zeros(n, bool) if sea is None else np.asarray(sea, bool)
    frz = np.zeros(n, bool) if frozen is None else np.asarray(frozen, bool)
    # 1. uplift
    u = np.where(frz, 0.0, np.asarray(uplift_m_yr, dtype=np.float64) * dt)
    if p.uplift_limit_m > 0:
        from ..mountains.backend import limit_elevation

        zm = state.z_mean
        up = u > 0
        u = np.where(up, np.maximum(limit_elevation(zm + u, p.uplift_limit_m) - zm, 0.0), u)
    state.z_ridge = state.z_ridge + u
    state.z_valley = state.z_valley + u
    # 2. routing on the valley floors
    rt = fast_route(state.z_valley, np.asarray(outlet, bool), graph)
    q = np.maximum(np.asarray(runoff_mm_yr, dtype=np.float64), 0.0) * 1e-3 * A  # m^3/yr
    Q = accumulate(rt, q)
    a_eff = Q / max(p.reference_runoff_mm_yr * 1e-3, 1e-9)  # m^2
    dist = graph.dist[:, 0]
    lake = rt.routing_m > state.z_valley + 1e-6
    # no incision: no receiver, sea, frozen. A lake is not skipped: its surface takes part
    # at the lake level (below), so a knickpoint that lowers the spill drains the lake and
    # runs on upstream in the same step; with lakes skipped the front stopped at every
    # spill and its speed depended on the step count (8 / 35 / 140 steps over 70 Myr on a
    # noisy table: 306 / 1302 / 2038 km)
    skip = rt.outlet | sea | frz
    still = lake | sea | frz  # no hillslope / failure under water; window-edge hexes erode
    # 3. implicit incision with the sediment cover
    soft = 1.0 if resistance is None else np.exp(3.0 * (0.62 - np.asarray(resistance)))
    k_rock = p.k_stream * soft
    # SPACE-like cover: the bedrock is shielded by exp(-H/H*), the loose cover itself is
    # entrained with its own (higher) coefficient; the mix is the effective K of the step
    cover = np.exp(-state.sediment_m / max(p.cover_scale_m, 1e-9))
    k = k_rock * cover + p.k_stream * p.sediment_k_factor * (1.0 - cover)
    a_dt = k * np.power(np.maximum(a_eff, 0.0), p.m_exponent) * dt / dist
    # base level: a river ends at the sea surface (height 0, the state is relative to sea
    # level), not on the sea floor of the receiving sea hex
    z_old = np.where(sea, np.maximum(state.z_valley, 0.0), state.z_valley)
    if frz.any():
        # a river crossing a frozen range is graded across it (an antecedent gorge): the
        # platform behind it sees the base level where the river leaves the range, while
        # the range itself keeps its heights
        virt = z_old.copy()
        rc_ = rt.receiver
        for _ in range(256):
            nv = np.where(frz & (rc_ != np.arange(n)), virt[rc_], virt)
            if np.array_equal(nv, virt):
                break
            virt = nv
        z_old = np.where(frz, virt, z_old)
    # lake cells enter at the water level; they end at the new level or their own floor
    z_in = np.where(lake & ~sea & ~frz, np.maximum(rt.routing_m, z_old), z_old)
    grade = np.full(n, p.alluvial_slope)
    if p.grade_coeff > 0:
        q_s = np.maximum(Q / YEAR_S, 1e-2)  # m^3/s
        grade = np.maximum(
            grade, np.minimum(p.grade_coeff * q_s ** (-p.grade_exponent), p.grade_max_slope)
        )
    z_new = implicit_incision(
        z_in, rt.receiver, rt.order, a_dt, p.incision_threshold_m_yr * dt, skip,
        np.where(lake, 0.0, grade * dist),
    )  # fmt: skip
    z_new = np.minimum(z_new, z_old)
    # a window-edge outlet on land is where a river leaves the window, not a fixed base
    # level: it has no receiver inside, so it lowers with the incision of the land that
    # drains into it (the user log of world #20: without this the uplift raised every edge
    # hex ~550 m above its neighbours over the history, a rim along the whole map edge)
    edge = rt.outlet & ~sea & ~frz
    if edge.any():
        e_idx = np.flatnonzero(edge)
        nb = graph.nbr[e_idx]
        ok = nb >= 0
        nbc = np.where(ok, nb, 0)
        inner = ok & ~edge[nbc] & ~sea[nbc] & ~frz[nbc]
        drop = np.where(inner, z_in[nbc] - z_new[nbc], 0.0)
        cnt = inner.sum(axis=1)
        low = np.where(cnt > 0, drop.sum(axis=1) / np.maximum(cnt, 1), 0.0)
        z_new[e_idx] = np.minimum(z_new[e_idx], z_in[e_idx] - np.maximum(low, 0.0))
        z_new[e_idx] = np.maximum(z_new[e_idx], 0.0)  # never below the sea surface
    z_new = np.where(sea | frz, state.z_valley, z_new)
    z_old = np.where(frz, state.z_valley, z_old)
    cut = np.where(sea, 0.0, np.maximum(z_old - z_new, 0.0))
    from_sed = np.minimum(cut, state.sediment_m)
    from_rock = cut - from_sed
    state.sediment_m = state.sediment_m - from_sed
    state.z_valley = z_new
    solid_sed = p.rho_grain * (1.0 - p.porosity)  # kg of solids per m^3 of bulk sediment
    m_sed = A * f * from_sed * solid_sed
    m_rock = A * f * from_rock * p.rho_rock
    # 4. sub-hex hillslopes (rock from the interfluve into the valley load)
    rel = np.maximum(state.z_ridge - state.z_valley, 0.0)
    # 4a. Strahler cycle: parallel retreat of the valley sides widens the valleys
    m_retreat = np.zeros(n)
    if p.slope_retreat_m_yr > 0 and p.max_valley_fraction > p.valley_fraction:
        wet = np.clip(np.sqrt(np.maximum(np.asarray(runoff_mm_yr, np.float64), 0.0) / 300.0),
                      0.2, 2.0)  # fmt: skip
        rate = 2.0 * p.slope_retreat_m_yr * soft * wet / max(p.valley_spacing_m, 1.0)
        rate = rate * rel / (rel + max(p.retreat_relief_m, 1e-9))
        f_new = np.minimum(f + rate * dt, p.max_valley_fraction)
        f_new = np.where(still, f, np.maximum(f_new, f))
        df = f_new - f
        # the retreating strip: its sediment cap (buried interfluve) and the rock below
        rs = np.minimum(state.ridge_sediment_m, rel)
        m_retreat = A * df * (rel - rs) * p.rho_rock
        m_sed = m_sed + A * df * rs * solid_sed
        # the valley sediment spreads over the wider floor (same volume); a buried cap
        # thicker than the relief leaves its lower part on the widened floor
        below = np.maximum(state.ridge_sediment_m - rel, 0.0)
        state.sediment_m = (state.sediment_m * f + df * below) / f_new
        state.valley_fraction = f_new
        f = f_new
    lam = 2.0 * p.hillslope_d_m2_yr / max(p.hillslope_length_m, 1.0) ** 2
    if p.old_age_rate_per_yr > 0:
        wet_o = np.clip(np.sqrt(np.maximum(np.asarray(runoff_mm_yr, np.float64), 0.0) / 300.0),
                        0.2, 2.0)  # fmt: skip
        old = state.valley_fraction >= p.max_valley_fraction - 1e-9
        lam = np.where(old, np.maximum(lam, p.old_age_rate_per_yr * soft * wet_o), lam)
    drel = rel * (1.0 - np.exp(-lam * dt))
    # threshold hillslopes: relief above S_c l_h fails into the valley (landslides)
    rel_max = p.critical_slope * p.hillslope_length_m
    drel = np.maximum(drel, rel - rel_max)
    drel = np.where(still, 0.0, np.maximum(drel, 0.0))
    state.z_ridge = state.z_ridge - drel  # the valley does not rise: the load leaves by river
    # creep takes the interfluve's sediment cap first
    d_sed = np.minimum(drel, state.ridge_sediment_m)
    state.ridge_sediment_m = state.ridge_sediment_m - d_sed
    m_sed = m_sed + A * (1.0 - f) * d_sed * solid_sed
    m_hill = A * (1.0 - f) * (drel - d_sed) * p.rho_rock + m_retreat
    # optional conservative hex-to-hex creep of the mean surface (D_hex, m^2/yr)
    if p.hex_diffusivity_m2_yr > 0:
        _edge_diffusion(state, graph, p.hex_diffusivity_m2_yr, dt, still)
    # 4b. threshold failure between hexes (conservative, into the lower hex's river load)
    m_fail_out, m_fail_in = _hex_failure(
        state, graph, p.hex_critical_slope, still, p.rho_rock, sea=sea
    )
    # 5. sediment routing, downstream: load in kg of solids
    load = m_sed + m_rock + m_hill + m_fail_in
    m_hill = m_hill + m_fail_out  # bookkeeping: failed rock counts as hillslope erosion
    deposited = np.zeros(n)
    # the slope to a sea receiver is the slope to the sea surface (0), not to the sea floor:
    # otherwise every river mouth has a huge capacity and no delta plain is ever built
    z_rec = state.z_valley[rt.receiver]
    z_rec = np.where(sea[rt.receiver], np.maximum(z_rec, 0.0), z_rec)
    s_rec = np.maximum(state.z_valley - z_rec, 0.0) / dist
    cap = p.k_transport * a_eff * s_rec * dt * solid_sed  # kg per step
    vol_per_kg = 1.0 / (A * f * solid_sed)  # bulk metres of valley fill per kg, per hex
    vpk_hex = 1.0 / (A * solid_sed)  # bulk metres over the whole hex per kg
    sr = _route_sediment(
        rt, load, cap, state.z_valley, state.z_ridge, vol_per_kg, f, A, solid_sed, lake, sea,
        frz, graph,
        np.clip(grade, p.alluvial_slope, p.lake_fill_max_slope) * dist
        if p.lake_fill_graded
        else None,
    )  # fmt: skip
    deposited, rdep = sr["dep"], sr["ridge_dep"]
    out_sea, out_edge = sr["out_sea"], sr["out_edge"]
    state.flux_kg = sr["flux"]
    state.delivered_kg = state.delivered_kg + sr["delivered"]
    state.z_valley = sr["z_valley"]
    state.z_ridge = sr["z_ridge"]
    # the whole-hex fill is ridge_dep thick on the interfluves and on the valley floor
    valley_dep_kg = deposited - rdep / vpk_hex
    state.sediment_m = state.sediment_m + valley_dep_kg * vol_per_kg + rdep
    state.ridge_sediment_m = state.ridge_sediment_m + rdep
    # a surface whose valleys are filled to the interfluves (a plain, a filled lake) is a
    # new young surface: f_v back to the initial share at the same mean height
    flat = (state.z_ridge - state.z_valley < 1.0) & (state.valley_fraction > p.valley_fraction)
    if flat.any():
        zm = state.z_mean[flat]
        fo = state.valley_fraction[flat]
        sed_vol = state.sediment_m[flat] * fo + state.ridge_sediment_m[flat] * (1.0 - fo)
        # the buried surface keeps its sediment as an even sheet over the whole hex
        sheet = sed_vol
        state.valley_fraction[flat] = p.valley_fraction
        state.sediment_m[flat] = sheet
        state.ridge_sediment_m[flat] = sheet
        state.z_ridge[flat] = zm
        state.z_valley[flat] = zm
    # 6. regional isostasy of the net load change (kg/m^2 of the hex)
    dsig = (deposited - (m_sed + m_rock + m_hill)) / A
    w = np.zeros(n)
    if rebound and p.flexure_km > 0 and shape is not None:
        w = _gauss_flexure(-dsig / p.rho_mantle, shape, spacing_m, p.flexure_km)
        c = state.stiffness
        if p.flexure_old_km > 0 and c is not None and np.any(c > 0):
            w_old = _gauss_flexure(-dsig / p.rho_mantle, shape, spacing_m, p.flexure_old_km)
            w = (1.0 - c) * w + c * w_old
        w = np.where(sea | frz, 0.0, w)
        if p.uplift_includes_isostasy:
            w = np.where(w > 0, np.maximum(w - np.maximum(u, 0.0), 0.0), w)
        state.z_ridge = state.z_ridge + w
        state.z_valley = state.z_valley + w
    state.eroded_m = state.eroded_m + (m_rock + m_hill) / (A * p.rho_rock) + m_sed / (A * solid_sed)
    state.deposited_m = state.deposited_m + deposited / (A * solid_sed)
    ledger.eroded_bedrock_kg += float(m_rock.sum() + m_hill.sum())
    ledger.hillslope_kg += float(m_hill.sum())
    ledger.eroded_sediment_kg += float(m_sed.sum())
    ledger.deposited_kg += float(deposited.sum())
    ledger.out_sea_kg += out_sea
    ledger.out_edge_kg += out_edge
    ledger.isostatic_volume_m3 += float((w * A).sum())
    info = dict(
        dt_yr=dt,
        incision_max_m=float(cut.max(initial=0.0)),
        eroded_kg=float(m_rock.sum() + m_hill.sum() + m_sed.sum()),
        deposited_kg=float(deposited.sum()),
        out_kg=out_sea + out_edge,
        lakes=int(lake.sum()),
        rebound_max_m=float(w.max(initial=0.0)),
    )
    ledger.steps.append(info)
    return info


def _route_sediment(
    rt, load, cap, z_valley, z_ridge, vpk, f, A, solid, lake, sea, frz, graph, drop=None
):
    """Downstream sediment routing, one flow-tree level at a time (vectorised).

    The cells of one level (same number of steps to their outlet) are independent: all
    their donors lie one level up and are final, their receivers one level down. For each
    cell, upstream first: lakes spilling through it are filled (bottom-up, the excess goes
    on); a lake cell pools its load into its lake; an outlet passes it to the sea or out
    of the window; any other cell deposits the load above its capacity, never above its
    donors (no new pits upstream) nor above its own ridge, and passes the rest on.

    Lakes are single depositional bodies: everything that enters a lake is pooled and
    fills it from the bottom up (by level), whatever the routing path inside the lake; the
    excess leaves through the spill hex. A per-hex path deposit leaves the deep centre of a
    subsiding basin empty (measured: 6000 hexes of > 100 m deep pits).

    ``drop`` (m per hex, optional): the graded fall from a hex to its receiver. The fill of a
    lake is then a depositional plain that rises upstream from the lake's outlet (or its
    lowest point) along the flow paths by that grade, not one flat level: a flat fill gave
    a 1.3 million km^2 plain at exactly one height with zero relief (TG2-12, world #21)."""
    from .routing import flow_levels

    n = z_valley.size
    zl = z_valley.copy()
    zr = z_ridge.copy()
    ld = np.asarray(load, np.float64).copy()
    dep = np.zeros(n)
    ridge_dep = np.zeros(n)
    flx = np.zeros(n)
    dlv = np.zeros(n)
    donor_min = np.full(n, np.inf)
    rc = rt.receiver
    lid, spill = _lake_bodies(lake, rc, rt.routing_m, graph)
    pool = np.zeros(spill.size)
    members = _members(lid, spill.size)
    lvl_of = rt.routing_m
    depth, levels = flow_levels(rc, rt.order)
    # rise of the graded fill above the lake's outlet, accumulated along the flow tree
    off = np.zeros(n)
    if drop is not None and (lid >= 0).any():
        dr = np.asarray(drop, np.float64)
        for idx in levels[1:]:
            k = idx[lid[idx] >= 0]
            if k.size:
                same = lid[rc[k]] == lid[k]
                off[k] = np.where(same, off[rc[k]] + dr[k], 0.0)
    # lakes grouped by the level of their spill hex
    by_level: dict[int, list[int]] = {}
    for k, sc in enumerate(spill.tolist()):
        if sc >= 0:
            by_level.setdefault(int(depth[sc]), []).append(k)
    out_sea = out_edge = 0.0
    for d in range(len(levels) - 1, -1, -1):
        idx = levels[d]
        for k in by_level.get(d, ()):  # every lake spilling at this level is complete
            sc = int(spill[k])
            cells = members[k]
            excess, level = _fill_lake(
                cells,
                pool[k],
                float(lvl_of[cells[0]]),
                zl,
                zr,
                f,
                A,
                solid,
                dep,
                ridge_dep,
                off[cells],
            )
            ld[sc] += excess
            if level < donor_min[sc]:
                donor_min[sc] = level
        m = ld[idx]
        ld[idx] = 0.0
        in_lake = lid[idx] >= 0
        if in_lake.any():
            np.add.at(pool, lid[idx[in_lake]], m[in_lake])
        r = rc[idx]
        is_out = (r == idx) & ~in_lake
        if is_out.any():
            o = idx[is_out]
            mo = m[is_out]
            so = sea[o]
            out_sea += float(mo[so].sum())
            out_edge += float(mo[~so].sum())
            dlv[o] += mo
        go = ~in_lake & ~is_out
        if not go.any():
            continue
        c = idx[go]
        mc = m[go]
        rr = r[go]
        act = (mc > 0.0) & ~frz[c]
        want = np.maximum(mc - cap[c], 0.0)
        top = np.minimum(donor_min[c] - 1e-3, zr[c])
        room = np.maximum(top - zl[c], 0.0) / vpk[c]
        put = np.where(act, np.minimum(want, room), 0.0)
        dep[c] += put
        zl[c] += put * vpk[c]
        mc = mc - put
        np.add.at(ld, rr, mc)
        flx[c] = mc
        np.minimum.at(donor_min, rr, zl[c])
    # a lake without a spill hex keeps its pool as a deposit at its floor (no ceiling)
    for k in np.flatnonzero((spill < 0) & (pool > 0)).tolist():
        _fill_lake(
            members[k], pool[k], math.inf, zl, zr, f, A, solid, dep, ridge_dep, off[members[k]]
        )
    return {
        "dep": dep, "ridge_dep": ridge_dep, "flux": flx, "delivered": dlv,
        "out_sea": out_sea, "out_edge": out_edge, "z_valley": zl, "z_ridge": zr,
    }  # fmt: skip


def _lake_bodies(lake, receiver, level, graph):
    """Connected lake bodies (same spill level) and the hex each one spills through.
    Returns (body id per hex, -1 outside lakes; spill hex per body, -1 if none)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = lake.size
    lid = np.full(n, -1, dtype=np.int64)
    idx = np.flatnonzero(lake)
    if idx.size == 0:
        return lid, np.zeros(0, dtype=np.int64)
    j = np.maximum(graph.nbr, 0)
    ok = (graph.nbr >= 0) & lake[:, None] & lake[j]
    ok &= np.abs(level[:, None] - level[j]) < 1e-6
    rows = np.repeat(np.arange(n), graph.nbr.shape[1])[ok.ravel()]
    cols = j.ravel()[ok.ravel()]
    pos = np.full(n, -1, dtype=np.int64)
    pos[idx] = np.arange(idx.size)
    g = coo_matrix((np.ones(rows.size), (pos[rows], pos[cols])), shape=(idx.size, idx.size))
    nb, lab = connected_components(g, directed=False)
    lid[idx] = lab
    spill = np.full(nb, -1, dtype=np.int64)
    r = receiver[idx]
    leaves = lid[r] != lab
    spill[lab[leaves]] = r[leaves]
    return lid, spill


def _members(lid, nbodies):
    order = np.argsort(lid, kind="stable")
    sl = lid[order]
    start = np.searchsorted(sl, np.arange(nbodies), side="left")
    stop = np.searchsorted(sl, np.arange(nbodies), side="right")
    return [order[a:b] for a, b in zip(start, stop, strict=True)]


def _fill_lake(cells, mass_kg, ceiling, zl, zr_a, f, area, solid, dep, ridge_dep, off=None):
    """Fill one lake body bottom-up with ``mass_kg`` of solids, not above ``ceiling``.
    Each hex holds ``f (L - z_v)`` up to its ridge and the full hex above it. ``off`` (m per
    cell, >= 0) raises the fill surface of each cell above the level ``L`` of the outlet
    (a graded depositional plain); the level itself stays at or below the ceiling. Updates
    the height arrays in place; returns (excess kg, fill level at the outlet)."""
    cells = np.asarray(cells, dtype=np.int64)
    if cells.size == 0:
        return mass_kg, math.inf
    zv = zl[cells]
    if mass_kg <= 0.0:
        return mass_kg, float(zv.min())
    zr = zr_a[cells]
    fv = np.asarray(f)[cells]
    rise = np.zeros(cells.size) if off is None else np.maximum(np.asarray(off, np.float64), 0.0)
    vol = mass_kg / solid  # bulk m^3
    zt = np.maximum(zr, zv)

    def cap(level):
        lv = level + rise
        a = fv * np.clip(lv - zv, 0.0, zt - zv)
        b = np.maximum(lv - zt, 0.0)
        return float(np.sum(a + b)) * area

    top = ceiling if math.isfinite(ceiling) else float(zr.max()) + vol / (area * cells.size) + 1.0
    excess = 0.0
    if cap(top) <= vol:
        level = top
        excess = (vol - cap(top)) * solid
    else:
        lo, hi = float((zv - rise).min()), top
        for _ in range(60):
            mid = 0.5 * (lo + hi)
            if cap(mid) < vol:
                lo = mid
            else:
                hi = mid
        level = hi
    lvc = level + rise
    wet = lvc > zv
    if wet.any():
        cw = cells[wet]
        zvw, ztw, fw = zv[wet], zt[wet], fv[wet]
        level_w = lvc[wet]
        dv = np.minimum(level_w, ztw) - zvw
        above = np.maximum(level_w - ztw, 0.0)
        dep[cw] += (fw * dv + above) * area * solid
        ab = above > 0.0
        zr_a[cw[ab]] = level_w[ab]
        zl[cw[ab]] = level_w[ab]
        ridge_dep[cw[ab]] += above[ab]
        zl[cw[~ab]] = zvw[~ab] + dv[~ab]
    return excess, level


def _hex_failure(
    state: SurfaceState,
    graph: Graph,
    s_crit: float,
    skip,
    rho_rock: float,
    passes: int = 6,
    sea=None,
):
    """Mean-surface slopes above ``s_crit`` between neighbouring hexes fail: the excess
    rock of the higher hex is taken (half of the excess per pass, Jacobi-damped) and added
    to the river load of its steepest lower neighbour. Returns (kg lost per hex, kg gained
    per hex as load); the two sums are equal. A sea neighbour counts at the sea surface
    (height 0): subaerial slopes fail towards the shore, not towards the sea floor."""
    n = state.z_ridge.size
    A = state.area_m2
    out = np.zeros(n)
    gain = np.zeros(n)
    if s_crit <= 0:
        return out, gain
    valid = graph.nbr >= 0
    j = np.maximum(graph.nbr, 0)
    for _ in range(passes):
        z = state.z_mean
        zb = z if sea is None else np.where(sea, np.maximum(z, 0.0), z)
        drop = np.where(valid, (z[:, None] - zb[j]) / graph.dist, -np.inf)
        k = np.argmax(drop, axis=1)
        s = drop[np.arange(n), k]
        lower = j[np.arange(n), k]
        exc = np.where((s > s_crit) & ~skip, 0.5 * (s - s_crit) * graph.dist[np.arange(n), k], 0.0)
        exc = 0.5 * exc  # damping: a hex may be both a giver and a receiver in one pass
        if not (exc > 0).any():
            break
        state.z_ridge = state.z_ridge - exc
        state.z_valley = state.z_valley - exc
        m = exc * A * rho_rock
        out += m
        np.add.at(gain, lower, m)
    return out, gain


def _edge_diffusion(state: SurfaceState, graph: Graph, d_m2_yr: float, dt: float, skip):
    """Conservative edge exchange of the mean surface (both sub-surfaces shift equally)."""
    L = graph.dist[:, 0]
    lim = 0.25 * float(L.min()) ** 2 / d_m2_yr  # explicit stability bound on the hex graph
    nsub = max(1, int(math.ceil(dt / lim)))
    h = dt / nsub
    valid = graph.nbr >= 0
    j = np.maximum(graph.nbr, 0)
    for _ in range(nsub):
        z = state.z_mean
        zn = np.where(valid, z[j], z[:, None])
        dz = h * d_m2_yr * (2.0 / 3.0) * (zn - z[:, None]).sum(axis=1) / (L * L)
        dz = np.where(skip, 0.0, dz)
        state.z_ridge = state.z_ridge + dz
        state.z_valley = state.z_valley + dz


def evolve(
    state: SurfaceState,
    graph: Graph,
    outlet,
    runoff_mm_yr,
    uplift_m_yr,
    p: Params | None = None,
    shape=None,
    spacing_m=None,
    resistance=None,
    sea=None,
    uplift_decay_yr: float = 0.0,
    background_uplift_m_yr=None,
    frozen=None,
    ledger: Ledger | None = None,
    report=None,
    last_rebound: bool = True,
):
    """``p.steps`` steps over ``p.duration_yr``; returns the ledger. ``uplift_decay_yr``:
    the legacy e-folding of the epoch's uplift (0 = constant). ``background_uplift_m_yr``:
    a constant rate added every step without decay (epeirogeny, ``tg2.epeirogeny``).
    ``last_rebound=False``: the last step gets no isostatic response (ADR-TG2-006). In
    nature the rebound runs together with the incision and a graded river keeps pace with
    it; here the response of a step comes after its incision, and on the last step of the
    history nothing cuts it any more: the differential rebound (metres) reverses the
    graded big rivers (drop 0.5-1 m per hex) into chains of shallow lakes. That left about
    a third of the valley-floor lakes of the 500x300 test world (3.4 % of the land against
    2.4 % without it). The surface is then lower by at most one step's rebound.
    ``runoff_mm_yr`` may be a function ``(state, step) -> runoff``: the climate of the
    surface at the start of each step (``erosion.update_climate``)."""
    p = Params() if p is None else p
    ledger = Ledger() if ledger is None else ledger
    dt = p.duration_yr / max(p.steps, 1)
    t = 0.0
    u0 = np.asarray(uplift_m_yr, dtype=np.float64)
    for k in range(max(p.steps, 1)):
        if report is not None:
            report(k / max(p.steps, 1))
        if uplift_decay_yr > 0:
            fac = (
                uplift_decay_yr
                * (math.exp(-t / uplift_decay_yr) - math.exp(-(t + dt) / uplift_decay_yr))
                / dt
            )
        else:
            fac = 1.0
        step(
            state,
            graph,
            outlet,
            runoff_mm_yr(state, k) if callable(runoff_mm_yr) else runoff_mm_yr,
            u0 * fac if background_uplift_m_yr is None else u0 * fac + background_uplift_m_yr,
            p,
            dt,
            ledger,
            shape,
            spacing_m,
            resistance,
            sea,
            frozen,
            last_rebound or k < max(p.steps, 1) - 1,
        )
        t += dt
    return ledger


def with_params(p: Params, **kw) -> Params:
    return replace(p, **kw)
