"""TG2 terrain engine behind the legacy v4 erosion interface (``erosion.engine = "tg2"``).

``evolve_tg2`` takes the arguments of ``stages.landscape.evolve`` and returns the same
dictionary, so the rest of the v4 pipeline (final climate, hydrology, rivers, coasts, save
and load) does not know which engine shaped the surface. What differs:

* the surface is evolved by ``tg2.engine.run``: a long platform history (default 35 Myr,
  orogens frozen, epeirogeny, drift-averaged paleo-runoff) and then the world's own active
  epoch (``erosion.duration_ma`` / ``steps``, the tectonic uplift and its decay);
* the platform history runs on the drift-averaged paleo-runoff of the pre-erosion surface;
  in the active epoch, with ``erosion.update_climate`` (the default), the hex climate is
  re-run on the surface of every step (lapse rate, orographic rain) as in the legacy
  engine; the external inflow of the world rivers is added as the runoff of the hex it
  enters;
* the budget is the TG2 mass ledger converted to bulk sediment volume; its keys are the
  legacy ones, with the TG2 details under ``tg2_*``.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ..geomorph.surface_water import flood as ocean_flood
from ..stages.climate import SECONDS_PER_YEAR, hex_climate
from ..stages.landscape import _uplift_reach
from ..stages.orography import spec_from_config
from . import engine as EN
from . import erosion as E

# fill the depressions that the last step's sediment inflow fills (TG2-02, 1.26)
FILL_TRANSIENT_LAKES = True
#: A valley-floor pond that its sediment fills within one glacial-interglacial cycle
#: (~100 kyr: the pluvials, ice advances and base-level swings that reset lake basins)
#: is an alluvial plain, not a lake of the map (1.28, ADR-TG2-013).
LAKE_PERSISTENCE_YR = 100_000.0


def engine_params(config) -> EN.EngineParams:
    """Engine parameters from the world settings (only the history length is exposed)."""
    ma = float(getattr(config.erosion, "tg2_platform_history_ma", 35.0))
    p = EN.EngineParams()
    per_step = p.platform_history_yr / max(p.platform_steps, 1)
    steps = max(int(round(ma * 1e6 / per_step)), 1) if ma > 0 else 0
    return replace(p, platform_history_yr=ma * 1e6, platform_steps=steps)


def evolve_tg2(
    config,
    layout,
    graph,
    z0,
    sea_level_m,
    rock_resistance,
    sediment0,
    uplift_mm_yr,
    world_climate,
    external_inflow_m3_s,
    report=None,
    edge_outlet=None,
    ocean_sources=None,
    crust_age_ma=None,
    p: EN.EngineParams | None = None,
):
    params = config.erosion
    p = engine_params(config) if p is None else p
    shape = (layout.height, layout.width)
    z = np.asarray(z0, dtype=np.float64).ravel()
    n = z.size
    area = layout.hex_area_km2 * 1e6
    sea_level_m = float(sea_level_m)
    if ocean_sources is None:
        sea = z <= sea_level_m
    else:
        sea = ocean_flood(z <= sea_level_m, ocean_sources, graph.nbr)
    oro = spec_from_config(config)
    clim = hex_climate(
        config.climate, world_climate, layout, z.reshape(shape), sea_level_m,
        ocean=sea.reshape(shape), orography=oro,
    )  # fmt: skip
    runoff = np.maximum(np.asarray(clim["runoff_mm_yr"], np.float64).ravel(), 0.0)
    inflow = None
    if external_inflow_m3_s is not None:
        q = np.maximum(np.asarray(external_inflow_m3_s, np.float64).ravel(), 0.0)
        inflow = q * SECONDS_PER_YEAR * 1000.0 / area  # m^3/s -> mm/yr over the hex
        runoff = runoff + inflow

    def runoff_now(state, k):
        """Runoff of active step ``k`` from the current mean surface (step 0: as above)."""
        if k == 0:
            return runoff
        zz = np.where(sea, z, state.z_mean + sea_level_m).reshape(shape)
        c = hex_climate(
            config.climate, world_climate, layout, zz, sea_level_m, ocean=sea.reshape(shape),
            orography=oro,
        )  # fmt: skip
        r = np.maximum(np.asarray(c["runoff_mm_yr"], np.float64).ravel(), 0.0)
        return r if inflow is None else r + inflow

    upl = (
        np.asarray(uplift_mm_yr, np.float64).ravel() / 1000.0 * _uplift_reach(z, sea_level_m)
        if params.continue_uplift
        else np.zeros(n)
    )
    active_yr = params.duration_ma * 1e6 if params.enabled else 0.0
    active_steps = params.steps if active_yr > 0 else 0
    sed0 = np.maximum(np.asarray(sediment0, np.float64).ravel(), 0.0)
    edge_outlet = valid_edge_outlets(graph, z, sea, sea_level_m, edge_outlet)
    res = EN.run(
        z - sea_level_m,
        layout,
        graph,
        runoff,
        upl,
        np.asarray(rock_resistance, np.float64).ravel(),
        crust_age_ma,
        config.seed,
        active_yr,
        active_steps,
        params.uplift_decay_ma * 1e6,
        config.mountains.max_elevation_m,
        p,
        sea=sea,
        edge_outlet=edge_outlet,
        sediment_m=sed0,
        report=report,
        runoff_fn=runoff_now if params.update_climate else None,
    )
    st = res.state
    land = ~sea
    sh = res.sea_level_shift_m
    z_out, fill = drained_depressions_filled(
        res.z_mean, st.z_valley - sh, st.z_ridge - sh, sea, graph, edge_outlet
    )
    solid = p.erosion.rho_grain * (1.0 - p.erosion.porosity)  # kg per m^3 of bulk sediment
    f = st.valley_fraction
    sediment = np.where(land, st.sediment_m * f + st.ridge_sediment_m * (1.0 - f), sed0)
    years = p.platform_history_yr + active_yr
    dt_active = active_yr / active_steps if active_steps else 0.0
    dt_last = dt_active if active_steps else (p.platform_history_yr / max(p.platform_steps, 1))
    flux_m3_yr = st.flux_kg / solid / dt_last if dt_last > 0 else np.zeros(n)
    transient = np.zeros(n)
    valley_fill = np.zeros(n)
    # the drainage surface of the pipeline's hydrology: the valley floors (water runs and
    # ponds there; the hex mean holds pits over drained valleys, ADR-TG2-013)
    zv_out = np.asarray(st.z_valley - sh, np.float64).copy()
    zr_out = np.asarray(st.z_ridge - sh, np.float64).copy()
    if FILL_TRANSIENT_LAKES and dt_last > 0:
        z_out, transient = sediment_filled_depressions(
            z_out, sea, graph, flux_m3_yr, dt_last, area, p.erosion.alluvial_slope, edge_outlet
        )
        # the same fill on the valley floors, with the volume of a valley-floor pond
        zv_out, valley_fill = sediment_filled_depressions(
            zv_out, sea, graph, flux_m3_yr, LAKE_PERSISTENCE_YR, area, p.erosion.alluvial_slope,
            edge_outlet, ridge=zr_out, valley_fraction=f,
        )  # fmt: skip
    zv_out = np.where(sea, z_out, zv_out)
    zr_out = np.maximum(zr_out, np.maximum(zv_out, z_out))
    budget = _budget(res.ledger_platform, res.ledger_active, solid, res)
    budget["tg2_drained_depressions_filled_m3"] = float(fill.sum() * area)
    budget["tg2_drained_depression_hexes"] = int((fill > 0).sum())
    budget["tg2_transient_lakes_filled_m3"] = float(transient.sum() * area)
    # that sediment is caught in the lakes instead of reaching the sea: the budget closes
    budget["deposited_land_m3"] += budget["tg2_transient_lakes_filled_m3"]
    budget["offshore_m3"] -= budget["tg2_transient_lakes_filled_m3"]
    budget["tg2_transient_lake_hexes"] = int((transient > 0).sum())
    steps_log = []
    for phase, led, t0 in (
        ("platform", res.ledger_platform, -p.platform_history_yr),
        ("active", res.ledger_active, 0.0),
    ):
        for i, s in enumerate(led.steps):
            dts = s["dt_yr"]
            t_end = t0 + (i + 1) * dts
            steps_log.append(
                {
                    "step": len(steps_log) + 1,
                    "phase": phase,
                    "time_ma": round(t_end / 1e6, 4),
                    "eroded_m3": s["eroded_kg"] / solid,
                    "deposited_m3": s["deposited_kg"] / solid,
                    "max_incision_m": s["incision_max_m"],
                    "lakes": s["lakes"],
                }
            )
    return {
        "elevation": z_out + sea_level_m,
        "valley_floor_m": zv_out + sea_level_m,
        "ridge_m": zr_out + sea_level_m,
        "valley_fraction": np.broadcast_to(np.asarray(f, np.float64), (n,)).copy(),
        # depressions that hold no lake, for the diagnostics (TZ Mountain lakes section 10)
        "drained_pit_fill_m": np.asarray(fill, np.float64),
        "valley_pond_fill_m": np.asarray(valley_fill, np.float64),
        "erosion_total_m": np.where(land, st.eroded_m, 0.0),
        "deposition_total_m": np.where(land, st.deposited_m + transient, 0.0),
        "sediment_thickness_m": sediment + transient,
        "sediment_flux_m3_yr": flux_m3_yr,
        "sediment_delivery_m3_yr": st.delivered_kg / solid / years if years > 0 else st.flux_kg,
        "budget": budget,
        "steps": steps_log,
        "dt_years": dt_active,
    }


def valid_edge_outlets(graph, z, sea, sea_level_m, edge_outlet=None):
    """Border hexes through which a river may leave the window (TG-01, audit of five worlds).

    An exit carries a river out of the window, so its ground is at or above the sea
    surface. A land border hex below it (a tectonic basin cut by the window edge, not the
    world ocean) is no exit: as one, no depression fill reached it, and the TG2 edge rule
    lifted only its valley floor to the sea surface while its interfluves stayed ~1 km
    below, a one-hex pit along the map edge (topo04/topo06, world #5). Without the exit
    the hex belongs to the depression of its neighbours: it is filled or holds a lake by
    the same rules. Returns a bool per hex."""
    z = np.asarray(z, np.float64).ravel()
    base = graph.border if edge_outlet is None else graph.border & np.asarray(edge_outlet, bool)
    return base & ((z > float(sea_level_m)) | np.asarray(sea, bool).ravel())


def drained_depressions_filled(z_mean, z_valley, z_ridge, sea, graph, edge_outlet=None):
    """The hex-mean surface handed to the pipeline, without averaging artifacts.

    TG2 water runs on the valley floors. The hex mean ``f z_v + (1 - f) z_r`` can still
    hold a closed depression where the valley floors drain (a hex with wide valleys or
    low interfluves between neighbours with narrow valleys): the pipeline's hydrology,
    which sees only the mean, made a lake there (60 % of the lake hexes of the 500x300
    test world, median depth 8 m). A depression of the mean surface is filled to its
    spill level when the water would stand on the valley floors only: no closed valley
    floor anywhere in it, and the spill level nowhere above the interfluves of its hexes.
    A depression over a real TG2 lake (closed valley floor), or one deep enough to drown
    the interfluves (an intermontane basin drained by a gorge narrower than a hex), is
    kept. Returns (surface, fill per hex in metres)."""
    from .routing import fast_route

    z = np.asarray(z_mean, np.float64).ravel()
    zv = np.asarray(z_valley, np.float64).ravel()
    zr = np.asarray(z_ridge, np.float64).ravel()
    sea = np.asarray(sea, bool).ravel()
    border = graph.border if edge_outlet is None else graph.border & np.asarray(edge_outlet, bool)
    out = sea | border
    a = fast_route(z, out, graph)
    b = fast_route(np.where(sea, z, zv), out, graph)
    pit = (a.routing_m > z + 1e-6) & ~sea
    closed_valley = (b.routing_m > zv + 1e-6) & ~sea
    if not pit.any():
        return z.copy(), np.zeros_like(z)
    lid, _ = E._lake_bodies(pit, a.receiver, a.routing_m, graph)
    nb = int(lid.max()) + 1
    bad = np.zeros(nb, bool)
    bad[lid[pit & closed_valley]] = True  # a depression over a real (valley-floor) lake
    bad[lid[pit & (a.routing_m > zr + 1e-6)]] = True  # the water would top the interfluves
    fill_it = pit & ~bad[np.maximum(lid, 0)]
    fill = np.where(fill_it, a.routing_m - z, 0.0)
    return z + fill, fill


def sediment_filled_depressions(z_mean, sea, graph, flux_m3_yr, years, area_m2, grade,
                                edge_outlet=None, max_rounds=12, ridge=None,
                                valley_fraction=None):  # fmt: skip
    """Depressions of the final surface that their own sediment inflow fills within
    ``years`` (the last TG2 step), graded as a plain (TG2-02, log v1.2).

    A closed depression of the hex-mean surface becomes a lake in the pipeline's
    hydrology. Half the open lakes of world #21 were 5-10 m deep while the sediment that
    TG2 delivers into them (its flux of the last step) fills them in < 10 kyr: a lake that
    cannot outlast one step of the erosion model is a lacustrine / alluvial plain, not a
    lake of the map (shallow deltas and floodplain lakes are sub-hex features). Deep
    basins and starved ones (mountain tarns without inflow, closed basins in deserts)
    keep their lake.

    The fill is the lowest surface over the body on which every hex has a neighbour
    lower by the plain's gradient over that edge (no pit, no flat: TG2-12). The local
    gradient is ``grade`` scaled by (q / median q)^-0.25 within 0.5-2x (alluvial slope
    falls with discharge: gentler along the large rivers) and by (1 + fill / 50 m)^-0.3
    (thick fill compacts more), so the plain is not a stack of equal-height rings.

    A rising plain can dam the valleys that drain into it. The dammed valley is judged
    the same way in the next round: filled and graded if its own sediment fills it, or
    if it is shallower than the plain's rise over two hexes; otherwise it stays a lake
    dammed by aggradation (the ria lakes of Amazon tributaries). Returns (surface, fill
    in m).

    With ``ridge`` and ``valley_fraction`` the surface is the valley floor of the TG2
    two-level hexes: a pond on it holds only the volume up to its level of the hex
    hypsometry (:func:`hexworld.stages.hydrology.lake_volume_m3`), not the whole hex, and
    the sediment supply is routed: each hex adds what it produces (its outflux minus the
    influx of the TG2 drainage, a lake catches everything), the sum runs down the current
    surface and stops in the ponds not yet filled, so a pond on a river gets the load of
    the filled ponds upstream in the next round (a chain of lakes on a large river fills
    from the top instead of starving below the first lake)."""
    from ..stages.hydrology import lake_volume_m3
    from .routing import fast_route

    z0 = np.asarray(z_mean, np.float64).ravel()
    z = z0.copy()
    sea = np.asarray(sea, bool).ravel()
    border = graph.border if edge_outlet is None else graph.border & np.asarray(edge_outlet, bool)
    q = np.maximum(np.nan_to_num(np.asarray(flux_m3_yr, np.float64).ravel()), 0.0)
    n = z.size
    nbr = graph.nbr
    valid = nbr >= 0
    j = np.maximum(nbr, 0)
    step = float(graph.dist[valid].mean())  # hex centre spacing, m
    qpos = q[(q > 0) & ~sea]
    qref = float(np.median(qpos)) if qpos.size else 1.0
    gq = grade * np.clip((np.maximum(q, 1e-12) / qref) ** -0.25, 0.5, 2.0)
    routed = ridge is not None
    if routed:
        a0 = fast_route(z0, sea | border, graph)
        own = a0.receiver != np.arange(n)
        prod = np.maximum(q - np.bincount(a0.receiver[own], q[own], minlength=n), 0.0)
    kept = np.zeros(n, bool)  # lakes judged to stay: not reconsidered
    plain = np.zeros(n, bool)  # hexes the fill has graded
    # a routed supply can reach a pond in a later round: ponds are judged again until no
    # pond fills (the plain grows by whole bodies, so a few dozen rounds settle it)
    for rnd in range(max_rounds if not routed else max(max_rounds, 48)):
        a = fast_route(z, sea | border, graph)
        lvl = a.routing_m
        pit = (lvl > z + 1e-6) & ~sea & ~kept
        if not pit.any():
            break
        lid, _spill = E._lake_bodies(pit, a.receiver, lvl, graph)
        nb = int(lid.max()) + 1
        if ridge is None:
            v_hex = (lvl - z)[pit] * area_m2
        else:
            top = np.maximum(np.asarray(ridge, np.float64).ravel(), z)
            fv = np.broadcast_to(np.asarray(valley_fraction, np.float64), z.shape)
            v_hex = lake_volume_m3(lvl[pit], z[pit], top[pit], fv[pit], area_m2)
        vol = np.bincount(lid[pit], v_hex, nb)
        rc = a.receiver
        into = ~pit & (lid[rc] >= 0)  # hexes that drain into a body from outside it
        supply = _routed_supply(prod, a, pit) if routed else q
        sed_in = np.bincount(lid[rc[into]], supply[into], nb)
        full = sed_in * float(years) >= vol
        if rnd > 0:  # ponds the plain made: a sub-hex step of it is always graded over
            depth = np.zeros(nb)
            np.maximum.at(depth, lid[pit], (lvl - z)[pit])
            full |= depth <= 2.0 * grade * step + 1e-6
        fill_it = pit & full[np.maximum(lid, 0)]
        if not routed:
            kept |= pit & ~fill_it
        if not fill_it.any():
            break
        plain |= fill_it
        # gradient per edge: thick fill (to the flat level) compacts and grades gentler
        g_loc = gq * (1.0 + np.maximum(lvl - z0, 0.0) / 50.0) ** -0.3
        idx = np.flatnonzero(plain)
        nb_i = j[idx]
        ok_i = valid[idx]
        rise = graph.dist[idx] * 0.5 * (g_loc[idx, None] + g_loc[nb_i])
        f = z.copy()
        f[idx] = np.inf
        for _ in range(idx.size + 1):  # Bellman-Ford from the hexes around the plain
            cand = np.where(ok_i, f[nb_i] + rise, np.inf).min(axis=1)
            new = np.maximum(z0[idx], cand)
            if np.array_equal(new, f[idx]):
                break
            f[idx] = new
        z[idx] = np.where(np.isfinite(f[idx]), np.maximum(f[idx], z[idx]), z[idx])
    return z, z - z0


def _routed_supply(prod, routing, trap):
    """Sediment production summed down ``routing`` (upstream first); the ``trap`` hexes
    (ponds) keep what reaches them."""
    acc = np.asarray(prod, np.float64).copy()
    rc = routing.receiver.tolist()
    tr = np.asarray(trap, bool).tolist()
    acc_l = acc.tolist()
    for c in routing.order[::-1].tolist():
        r = rc[c]
        if r != c and not tr[c]:
            acc_l[r] += acc_l[c]
    return np.asarray(acc_l)


def _budget(l1: E.Ledger, l2: E.Ledger, solid: float, res) -> dict:
    """The legacy budget keys (bulk sediment m^3) from the two TG2 ledgers."""

    def tot(name):
        return (getattr(l1, name) + getattr(l2, name)) / solid

    eroded = tot("eroded_bedrock_kg") + tot("eroded_sediment_kg") + tot("inflow_kg")
    b = {
        "fluvial_eroded_m3": eroded,
        "hillslope_moved_m3": tot("hillslope_kg"),
        "hillslope_to_sea_m3": 0.0,
        "deposited_land_m3": tot("deposited_kg"),
        "deposited_lakes_m3": 0.0,
        "deposited_sea_m3": 0.0,
        "offshore_m3": tot("out_sea_kg"),
        "left_window_m3": tot("out_edge_kg"),
        "uplift_m3": 0.0,
        "tg2_in_transport_m3": tot("in_transport_kg"),
        "tg2_platform_eroded_m3": (l1.eroded_bedrock_kg + l1.eroded_sediment_kg) / solid,
        "tg2_sea_level_shift_m": float(res.sea_level_shift_m),
        "tg2_frozen_share_of_land": float(res.diagnostics["frozen_share_of_land"]),
        "tg2_epeirogeny_rms_m_myr": float(res.diagnostics["epeirogeny_rms_m_myr"]),
    }
    # deposits, the load still in transit and the outflow close the budget
    b["closure_error_m3"] = (
        eroded
        - b["deposited_land_m3"]
        - b["offshore_m3"]
        - b["left_window_m3"]
        - b["tg2_in_transport_m3"]
    )
    return b
