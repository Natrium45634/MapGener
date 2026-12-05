"""TG2 terrain engine: the landscape history that replaces the legacy v4 erosion stage.

Two clocks. A generated world has young mountains (the tectonic history built them in
the last few Myr) standing on platforms that, on Earth, have been weathered for 10^8 years.
One erosion duration cannot be right for both: 2 Myr leaves the platforms as fresh tables
(ETOPO1 comparison, ``earthref``), 100 Myr wears the young ranges down. So:

1. **Platform history** (``platform_history_yr``, 35 Myr by default). The orogens, high
   plateaus and the hexes still being uplifted are frozen (with a buffer of foreland
   hexes); everything else evolves under epeirogeny (``tg2.epeirogeny``): valleys incise
   from the coast inland, widen (Strahler cycle), the interfluves are lowered (Ahnert),
   arches are dissected and basins fill with sediment. The runoff of this phase is the
   **drift-averaged paleoclimate**: over 50-70 Myr a plate moves ~2000 km across the climate
   belts (and the Sahara and Australia were humid in the Paleogene), so today's runoff is
   averaged over ``paleo_drift_km``. Without it a third of the platforms of the 500x300
   test world (runoff 0) never saw a river and stayed a 700 m table.
2. **Active epoch** (the world's own erosion duration, legacy ``erosion.duration_ma``). All
   hexes, with the tectonic uplift of the history stage and its decay, plus epeirogeny.

The user's land fraction is a world setting, so the sea surface is finally re-levelled to
the land share the world had before erosion (``keep_land_fraction``); the shift is
reported. Heights are relative to the sea surface throughout.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import epeirogeny as EP
from . import erosion as E
from . import sealevel


@dataclass(frozen=True)
class EngineParams:
    # 35 Myr in 1-Myr steps (ADR-TG2-006): since the Eocene-Oligocene fall of the sea
    # level (~34 Ma). With 2-Myr steps (M3, 50 Myr) one step's isostatic tilt raised
    # barriers the step could not cut: 2x Earth's closed pits on the platforms, the
    # history length had been tuned against that artifact. At 1 Myr the result changes
    # little with a finer step (70 steps: hypsometry within 0.02)
    platform_history_yr: float = 35.0e6
    platform_steps: int = 35
    epeirogeny: EP.EpeirogenyParams = field(default_factory=lambda: EP.EpeirogenyParams(4.0))
    orogen_height_m: float = 1500.0  # higher hexes are young relief: frozen in phase 1
    orogen_uplift_m_yr: float = 5.0e-5  # so are hexes uplifted faster than 0.05 mm/yr
    orogen_buffer_hexes: int = 2
    # beyond the buffer the platform history fades in over this width (km): the rock
    # resistance of phase 1 is raised by up to ``orogen_taper_resistance`` (erodibility
    # x exp(-3 * 1.5) ~ 1 %) at the buffer and falls linearly to nothing. A sharp freeze
    # boundary left the foreland planed to ~100 m beside an untouched 1.3 km buffer hex: a
    # straight >1 km step along the mask (world #20, hex 194,413)
    orogen_taper_km: float = 100.0
    orogen_taper_resistance: float = 1.5
    paleo_drift_km: float = 1500.0  # 0: the platform history uses today's runoff
    # Latitudinal drift through the climate belts: share of the paleo-runoff taken from the
    # world's zonal land-runoff profile averaged over +-``paleo_lat_drift_km``. A continent
    # lying wholly in today's desert belt was not dry for 70 Myr (the Sahara was humid in
    # the Paleogene and Miocene); the local smoothing above cannot see that. 0: local only.
    paleo_zonal_share: float = 0.5
    paleo_lat_drift_km: float = 2000.0
    # Eustatic fall over the platform history, m: the sea starts this much higher (Late
    # Cretaceous highstand, ~+100 m: Miller et al. 2005) and falls to today's level. Low
    # platforms start as epicontinental seas and emerge; rivers follow the retreating
    # shore and cut into the rising plain (base-level fall). 0: a fixed shoreline.
    eustatic_fall_m: float = 100.0
    # crust age -> lithosphere stiffness for the flexure (``erosion.Params.flexure_old_km``)
    young_lithosphere_ma: float = 300.0
    craton_lithosphere_ma: float = 1500.0
    keep_land_fraction: bool = True
    erosion: E.Params = field(default_factory=E.Params)


@dataclass
class EngineResult:
    z_mean: np.ndarray  # relative to the (re-levelled) sea surface
    state: E.SurfaceState
    ledger_platform: E.Ledger
    ledger_active: E.Ledger
    frozen: np.ndarray
    epeirogeny_m_yr: np.ndarray
    sea_level_shift_m: float
    diagnostics: dict


def paleo_runoff(runoff, land, layout, drift_km: float, zonal_share=0.0, lat_drift_km=0.0):
    """Today's runoff averaged over land within ~``drift_km`` (Gaussian, sigma = drift/2),
    blended (``zonal_share``) with the zonal land-runoff profile averaged over a latitudinal
    drift of +-``lat_drift_km`` (rows are latitude)."""
    from scipy.ndimage import gaussian_filter, uniform_filter1d

    r = np.where(land, np.maximum(runoff, 0.0), 0.0).reshape(layout.height, layout.width)
    m = np.asarray(land, np.float64).reshape(layout.height, layout.width)
    if zonal_share > 0 and lat_drift_km > 0 and m.sum() > 0:
        rows = m.sum(axis=1)
        prof_num = uniform_filter1d(r.sum(axis=1), int(2 * lat_drift_km / layout.spacing_km) + 1,
                                    mode="nearest")  # fmt: skip
        prof_den = uniform_filter1d(rows, int(2 * lat_drift_km / layout.spacing_km) + 1,
                                    mode="nearest")  # fmt: skip
        zonal = np.where(prof_den > 0, prof_num / np.maximum(prof_den, 1e-9), r[m > 0].mean())
        local = paleo_runoff(runoff, land, layout, drift_km).reshape(r.shape)
        mix = (1.0 - zonal_share) * local + zonal_share * zonal[:, None]
        return np.where(m > 0, mix, 0.0).ravel()
    if drift_km <= 0:
        return r.ravel()
    sy = 0.5 * drift_km / layout.spacing_km
    sx = 0.5 * drift_km / (1.5 * layout.radius)
    num = gaussian_filter(r, (sy, sx), mode="nearest", truncate=3.0)
    den = gaussian_filter(m, (sy, sx), mode="nearest", truncate=3.0)
    return np.where(land.reshape(r.shape), num / np.maximum(den, 1e-6), 0.0).ravel()


def lithosphere_stiffness(crust_age_ma, n, p):
    """0 (young crust, Te ~25 km) .. 1 (craton, Te 60-100 km), linear in the crust age
    between ``young_lithosphere_ma`` and ``craton_lithosphere_ma``. Without an age field
    every hex counts as a mature platform (0.5)."""
    if crust_age_ma is None:
        return np.full(n, 0.5)
    age = np.nan_to_num(np.asarray(crust_age_ma, np.float64).ravel(), nan=0.0)
    lo, hi = p.young_lithosphere_ma, p.craton_lithosphere_ma
    return np.clip((age - lo) / max(hi - lo, 1.0), 0.0, 1.0)


def _dilate(mask, graph, rings):
    m = np.asarray(mask, bool).copy()
    valid = graph.nbr >= 0
    j = np.maximum(graph.nbr, 0)
    for _ in range(max(rings, 0)):
        m = m | (np.where(valid, m[j], False)).any(axis=1)
    return m


def _taper_resistance(resistance, frozen, land, graph, spacing_km, p):
    """Rock resistance of the platform history: raised in a band outside the frozen
    orogens, ``orogen_taper_resistance`` at the first ring falling linearly to 0 at
    ``orogen_taper_km``."""
    n = frozen.size
    base = np.full(n, 0.62) if resistance is None else np.asarray(resistance, np.float64)
    rings = int(np.ceil(max(p.orogen_taper_km, 0.0) / max(spacing_km, 1e-9)))
    if rings <= 0 or p.orogen_taper_resistance <= 0.0 or not frozen.any():
        return resistance
    add = np.zeros(n)
    m = np.asarray(frozen, bool)
    for k in range(1, rings + 1):
        grown = _dilate(m, graph, 1)
        ring = grown & ~m & land
        add[ring] = p.orogen_taper_resistance * (1.0 - (k - 1) / rings)
        m = grown
    return base + add


def _eustatic_history(
    st, graph, border, sea0, frozen, runoff, epei, p, shape, spacing_m, resistance, led, rep
):
    """Platform history under a falling sea. Heights are kept relative to the *moving* sea
    surface: the start is lowered by ``eustatic_fall_m`` and everything but the frozen
    orogens rises at the fall rate, so the surface returns to today's datum. The sea of each
    step is the low ground connected to today's ocean."""
    from ..geomorph.surface_water import flood

    fall = p.eustatic_fall_m
    nsteps = p.platform_steps
    dt = p.platform_history_yr / nsteps
    rate = np.where(frozen, 0.0, fall / p.platform_history_yr)
    st.z_ridge = st.z_ridge - np.where(frozen, 0.0, fall)
    st.z_valley = st.z_valley - np.where(frozen, 0.0, fall)
    p1 = E.with_params(p.erosion, duration_yr=dt, steps=1, uplift_limit_m=0.0)
    zero = np.zeros_like(rate)
    for k in range(nsteps):
        rep(k / nsteps)
        sea = flood(st.z_mean <= 0.0, sea0, graph.nbr) | sea0
        E.evolve(
            st, graph, sea | border, runoff, zero, p1, shape, spacing_m, resistance, sea,
            0.0, background_uplift_m_yr=epei + rate, frozen=frozen, ledger=led,
        )  # fmt: skip


def run(
    z_rel,
    layout,
    graph,
    runoff_mm_yr,
    uplift_m_yr,
    resistance,
    crust_age_ma,
    seed: str,
    active_duration_yr: float,
    active_steps: int,
    uplift_decay_yr: float,
    uplift_limit_m: float = 0.0,
    p: EngineParams | None = None,
    sea=None,
    edge_outlet=None,
    sediment_m=None,
    report=None,
    runoff_fn=None,
) -> EngineResult:
    """``z_rel``: pre-erosion heights relative to the sea surface (flat array).

    ``sea``: the sea mask (default ``z_rel <= 0``; the pipeline passes the world-ocean flood,
    so a closed depression below the datum stays land). ``edge_outlet``: the border hexes
    through which rivers may leave the window (default all). ``sediment_m``: the initial
    loose cover (bulk m) on valley floors and interfluves alike. ``report(fraction)``.
    ``runoff_fn(state, step)``: the runoff of each active step from the current surface
    (the climate re-run of ``erosion.update_climate``); None keeps ``runoff_mm_yr``."""
    p = EngineParams() if p is None else p
    z0 = np.asarray(z_rel, np.float64).ravel()
    sea = z0 <= 0.0 if sea is None else np.asarray(sea, bool).ravel()
    land = ~sea
    border = graph.border if edge_outlet is None else graph.border & np.asarray(edge_outlet, bool)
    outlet = sea | border
    area = layout.hex_area_km2 * 1e6
    spacing_m = layout.spacing_km * 1000.0
    shape = (layout.height, layout.width)
    runoff = np.maximum(np.asarray(runoff_mm_yr, np.float64).ravel(), 0.0)
    upl = np.asarray(uplift_m_yr, np.float64).ravel()
    coast = EP.coast_distance_km(graph, land, layout.spacing_km)
    epei = EP.rate_field(seed, layout, land, coast, crust_age_ma, p.epeirogeny)
    young = land & ((z0 > p.orogen_height_m) | (upl > p.orogen_uplift_m_yr))
    frozen = _dilate(young, graph, p.orogen_buffer_hexes) & land
    res1 = _taper_resistance(resistance, frozen, land, graph, layout.spacing_km, p)
    st = E.SurfaceState.from_mean(z0, area, p.erosion.valley_fraction)
    st.stiffness = lithosphere_stiffness(crust_age_ma, z0.size, p)
    if sediment_m is not None:
        sed = np.where(land, np.maximum(np.asarray(sediment_m, np.float64).ravel(), 0.0), 0.0)
        st.sediment_m = sed.copy()
        st.ridge_sediment_m = sed.copy()
    n1 = p.platform_steps if p.platform_history_yr > 0 else 0
    n2 = active_steps if active_duration_yr > 0 else 0
    share = n1 / max(n1 + n2, 1)

    def rep1(f):
        if report is not None:
            report(share * f)

    def rep2(f):
        if report is not None:
            report(share + (1.0 - share) * f)

    led1 = E.Ledger()
    if p.platform_history_yr > 0 and p.platform_steps > 0:
        r_paleo = paleo_runoff(
            runoff, land, layout, p.paleo_drift_km, p.paleo_zonal_share, p.paleo_lat_drift_km
        )
        if p.eustatic_fall_m > 0:
            _eustatic_history(
                st, graph, border, sea, frozen, r_paleo, epei, p, shape, spacing_m,
                res1, led1, rep1,
            )  # fmt: skip
        else:
            p1 = E.with_params(
                p.erosion,
                duration_yr=p.platform_history_yr,
                steps=p.platform_steps,
                uplift_limit_m=0.0,
            )
            E.evolve(
                st, graph, outlet, r_paleo, np.zeros_like(z0), p1, shape, spacing_m,
                res1, sea, 0.0, background_uplift_m_yr=epei, frozen=frozen,
                ledger=led1, report=rep1,
            )  # fmt: skip
    led2 = E.Ledger()
    if active_duration_yr > 0 and active_steps > 0:
        p2 = E.with_params(
            p.erosion,
            duration_yr=active_duration_yr,
            steps=active_steps,
            uplift_limit_m=uplift_limit_m,
        )
        E.evolve(
            st, graph, outlet, runoff if runoff_fn is None else runoff_fn, upl, p2, shape,
            spacing_m, resistance, sea,
            uplift_decay_yr, background_uplift_m_yr=epei, ledger=led2, report=rep2,
            last_rebound=False,
        )  # fmt: skip
    z = st.z_mean.copy()
    # sea hexes keep their floor; the erosion state only describes the land
    z = np.where(sea, z0, z)
    shift = 0.0
    if p.keep_land_fraction:
        target = float(land.mean())
        shift = float(sealevel.level_for_land_fraction(z, area, target))
        z = z - shift
    diag = {
        "land_fraction_before": float(land.mean()),
        "land_fraction_after": float((z > 0).mean()),
        "sea_level_shift_m": shift,
        "frozen_share_of_land": float(frozen[land].mean()) if land.any() else 0.0,
        "epeirogeny_rms_m_myr": float(np.sqrt(np.mean((epei[land] * 1e6) ** 2)))
        if land.any()
        else 0.0,
        "platform_relative_residual": led1.relative_residual(),
        "active_relative_residual": led2.relative_residual(),
    }
    return EngineResult(z, st, led1, led2, frozen, epei, shift, diag)
