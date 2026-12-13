"""The single owner of the land cryosphere in the pipeline (CRYO-03, D3).

``run(config, project, owner)`` builds the forcing of the hexes, spins the unified kernel up
and returns the canonical layers (prefix ``cryo_``) plus the legacy views. It runs **once**
per world: in the Earth stage (``owner = "earth_v53"``) when the Earth system and its ice
sheets are on, otherwise in the biome stage (``owner = "biomes_v50"``). Every consumer reads
the published layers of that one revision (:func:`canonical`); nothing else spins ice up.
"""

from __future__ import annotations

import numpy as np

from ..config import FAST_ICE_SPINUP_YEARS
from . import geometry as CG
from . import model as M
from . import views as V
from .smb import RHO_ICE, SMBParams, sublimation_monthly

STEP_YEARS = {"fast": 500.0, "balanced": 250.0, "high": 100.0}
SCHEMA = "cryo-unified/1"
LEGACY_SEMANTICS = {
    "land_ice_thickness_m": "v2: dense ice volume / full cell area (m)",
    "ice_thickness_m (biomes)": "v2: physical body thickness on the body support (m)",
    "glacier_fraction (biomes)": "v2: actual body area / dry land of the hex",
    "cover_glacier_ice (biomes)": "v2: actual body area / full cell",
}
# canonical layers published with the cryo_ prefix (float32 unless listed)
CANON = (
    "ice_mass_kg",
    "firn_mass_kg",
    "firn_on_body_kg",
    "standalone_firn_kg",
    "firn_density_kg_m3",
    "body_fraction_cell",
    "standalone_firn_fraction_cell",
    "relic_firn_fraction_cell",
    "firn_unknown_area_kg",
    "perennial_snow_fraction_cell",
    "firn_on_glacier_fraction_cell",
    "bare_ice_fraction_cell",
    "dense_ice_thickness_on_body_m",
    "body_thickness_on_body_m",
    "ice_equivalent_thickness_on_body_m",
    "bed_under_body_m",
    "ice_surface_elevation_m",
    "accumulation_potential_fraction",
    "cell_area_m2",
)


def build(config, project, progress=None):
    """Kernel, initial state and the hex arrays of the current project."""
    lay = project.layout
    n = lay.width * lay.height
    L = project.hydro.layers
    Mo = project.env.monthly
    flat = lambda a: np.asarray(a).ravel()  # noqa: E731
    t_m = Mo["temperature_monthly_c"].reshape(12, n).astype(np.float64)
    p_raw = Mo["precip_monthly_mm"].reshape(12, n).astype(np.float64)
    pet_raw = Mo["pet_monthly_mm"].reshape(12, n).astype(np.float64)
    sea = float(getattr(project.hydro, "sea_level_m", 0.0) or 0.0)
    z = flat(L["elevation_m"]).astype(np.float64) - sea
    ocean = flat(L["ocean_mask"]).astype(bool)
    land = ~ocean
    lat = flat(L["latitude_deg"]).astype(np.float64)
    H = project.hist.layers if getattr(project, "hist", None) is not None else {}
    if "local_relief_m" in H:
        sigma = np.nan_to_num(flat(H["local_relief_m"]).astype(np.float64)) / 3.29
    else:
        sigma = np.zeros(n)
    # one sublimation scheme for the world: bulk-aerodynamic with the synthetic humidity
    # profile of TZ 4.7 (P/PET of the month, sea air by the marine influence) and the hex wind
    tc = config.topoclimate
    E = project.env.layers
    wet = np.maximum(np.nan_to_num(p_raw), 0.0) / np.maximum(np.nan_to_num(pet_raw), 5.0)
    rh_in = np.clip(tc.rh_inland + 0.12 * np.log(np.clip(wet, 0.03, 8.0)), 0.15, 0.92)
    mar = (
        np.nan_to_num(flat(E["coastal_marine_influence"]).astype(np.float64))
        if ("coastal_marine_influence" in E)
        else np.zeros(n)
    )
    rh = np.clip(rh_in + (tc.rh_marine - rh_in) * mar[None, :], 0.05, 1.0)
    if "wind_u_ms" in L and "wind_v_ms" in L:
        wind = np.hypot(
            np.nan_to_num(flat(L["wind_u_ms"]).astype(np.float64)),
            np.nan_to_num(flat(L["wind_v_ms"]).astype(np.float64)),
        )
        sub_m, scheme = sublimation_monthly(t_m, pet_raw, SMBParams(), rh, wind, np.maximum(z, 0))
    else:
        sub_m, scheme = sublimation_monthly(t_m, np.nan_to_num(pet_raw), SMBParams())
    # unknown forcing (D8): an invalid land cell is excluded from the support and reported;
    # nothing is silently set to zero
    bad = land & (
        ~np.isfinite(t_m).all(axis=0)
        | ~np.isfinite(p_raw).all(axis=0)
        | (p_raw < 0).any(axis=0)
        | ~np.isfinite(sub_m).all(axis=0)
        | ~np.isfinite(z)
    )
    invalid = {"cells": int(bad.sum()), "first": np.nonzero(bad)[0][:10].tolist()}
    if bad.sum() > max(10, 0.01 * land.sum()):
        raise ValueError(f"cryosphere: invalid forcing on {int(bad.sum())} land cells")
    support = land & ~bad
    fill = lambda a: np.where(np.isfinite(a), a, 0.0)  # noqa: E731 - off-support cells only
    forcing = M.Forcing(
        t_m=np.where(support[None], t_m, fill(t_m)),
        p_m=np.where(support[None], p_raw, 0.0),
        sub_m=np.where(support[None], sub_m, 0.0),
        lat_deg=lat,
        sigma_m=sigma,
        z_m=np.where(support, z, 0.0),
        land=support,
        ocean=ocean & ~support,
        lake=np.zeros(n, dtype=bool),
        water_surface_m=np.zeros(n),
        sublimation_scheme=scheme,
    )
    planet = getattr(config, "mode", "regional") == "planet"
    geom = CG.build(lay, lat, planet=planet)
    from ..pipeline_v50 import _hex_neighbours

    return geom, forcing, _hex_neighbours(lay), invalid


def params(config, owner: str) -> M.CryoParams:
    ep = config.earth
    bp = config.biomes
    if owner == "earth_v53":
        mode = ep.ice_init_mode
    else:
        mode = "paleo_seed_v50" if bp.paleo_ice_initialization else "cold_start"
    max_years = float(ep.ice_max_spinup_years)
    if getattr(ep, "ice_spinup", "full") == "fast":
        # a quick world: the spin-up stops early (not the equilibrium; the status says so)
        max_years = min(max_years, FAST_ICE_SPINUP_YEARS)
    return M.CryoParams(
        init_mode=mode,
        min_years=min(float(ep.ice_min_spinup_years), max_years),
        max_years=max_years,
        window_years=float(ep.ice_window_years),
        step_years=STEP_YEARS.get(ep.quality, 250.0),
        flow=bool(bp.glacier_flow),
        smb=SMBParams(lapse_k_per_m=lapse_k_per_m(config)),
        dt_controller=getattr(ep, "ice_dt_controller", "legacy"),
    )


def lapse_k_per_m(config) -> float:
    """The world lapse rate (``config.climate.lapse_rate_c_per_km``) in K/m (N10)."""
    cl = getattr(config, "climate", None)
    v = getattr(cl, "lapse_rate_c_per_km", None)
    return 0.0065 if v is None else float(v) / 1000.0


def handoff_gate(status: str, solver: dict, edge: dict) -> list[str]:
    """Reasons that keep the flux handoff from the water cycle (empty = ready): the spin-up
    did not reach its equilibrium (not the present epoch), the transport is not valid, or the
    body lies at the edge of a cropped window (no external reservoir, N08)."""
    return [r for r, bad in (
        ("spinup_not_converged", status != "CONVERGED"),
        ("transport_not_valid", not solver.get("transport_valid", False)),
        ("boundary_sensitive_window", bool(edge.get("boundary_sensitive")))) if bad]  # fmt: skip


def run(config, project, owner: str, progress=None, lazy_handoff: bool = False):
    """Spin the canonical cryosphere up; returns ``(layers, summary, kernel, result)``.

    ``lazy_handoff`` (K5): the flux handoff (``cryo_handoff_*``, ``flux_handoff``) is not
    computed here; ``result.handoff_pending`` holds its inputs for
    :func:`hexworld.cryo.handoff.ensure`, which computes it identically on request."""
    geom, forcing, nbr, invalid = build(config, project)
    cp = params(config, owner)
    cr = M.Cryosphere(geom, forcing, cp, nbr=nbr)
    selector = getattr(config.earth, "ice_init_selector", "legacy") if owner == "earth_v53" \
        else "legacy"  # fmt: skip
    auto_meta = None
    if selector == "auto_experimental":
        # experimental (Cryo 4.0 A3, BENCHMARK_PLAN section 15): per-system seed and the
        # INITIALIZED_STANDARD stop; the legacy path below is unchanged
        from . import auto_init as AI

        res, auto_meta = AI.run(cr, progress=progress)
        seed_h = auto_meta.pop("seed_h")
        auto_meta.pop("labels", None)
    else:
        st0 = cr.initial_state()
        seed_h = st0.ice_kg / (RHO_ICE * cr.A)
        res = cr.spinup(st0, progress=progress)
    v = V.derive(cr, res.state, res.diag)
    lay = project.layout
    shape = (lay.height, lay.width)
    g = lambda a, dt=np.float32: np.asarray(a).reshape(shape).astype(dt)  # noqa: E731
    layers = {f"cryo_{k}": g(v[k]) for k in CANON}
    # the restart stock in full precision (the firn facets below are float32: a restart is
    # exact for the ice and within float32 rounding for the firn)
    layers["cryo_ice_mass_kg"] = g(v["ice_mass_kg"], np.float64)
    layers["cryo_smb_kg_m2_yr"] = g(v.get("smb_kg_yr", np.zeros(cr.n)) / cr.A)
    layers["cryo_flux_div_kg_m2_yr"] = g(v.get("flux_div_kg_yr", np.zeros(cr.n)) / cr.A)
    layers["cryo_calving_sea_kg_yr"] = g(v.get("calving_sea_kg_yr", np.zeros(cr.n)))
    for k in (
        "bare_snowfall_mm_yr",
        "bare_rain_mm_yr",
        "bare_melt_potential_mm_yr",
        "bare_sublimation_potential_mm_yr",
        "bare_balance_mm_yr",
    ):
        layers[f"cryo_{k}"] = g(np.where(forcing.land, v[k], np.nan))
    layers["cryo_body_smb_mm_yr"] = g(v.get("body_smb_mm_yr", np.full(cr.n, np.nan)))
    # its actual terms: snowfall - melt - sublimation = body SMB (one SMB, D9)
    for k in ("snowfall", "melt", "sublimation"):
        layers[f"cryo_body_{k}_mm_yr"] = g(v.get(f"body_{k}_mm_yr", np.full(cr.n, np.nan)))
    layers["cryo_ice_id"] = g(v["ice_id"], np.int32)
    layers["cryo_ice_form"] = g(v["ice_form"], np.uint8)
    layers["cryo_state_class"] = g(v["state_class"], np.uint8)
    # restart: the full firn state (facets), float32 on disk (checked separately)
    layers["cryo_firn_facet_kg"] = res.state.firn_kg.reshape((9,) + shape).astype(np.float32)
    layers["cryo_firn_facet_span_yr"] = res.state.span_yr.reshape((9,) + shape).astype(np.float32)
    # legacy views (named semantics, see LEGACY_SEMANTICS)
    layers["land_ice_thickness_m"] = g(v["land_ice_thickness_m"])
    layers["ice_seed_m"] = g(seed_h)
    layers["land_ice_smb_m_yr"] = g(
        np.where(forcing.land, v.get("smb_kg_yr", 0.0) / cr.A / RHO_ICE, np.nan)
    )
    layers["ice_velocity_m_yr"] = g(velocity(cr, res.state, res.diag))
    ledger = {k: (float(x) if isinstance(x, (int, float, np.number)) else x)
              for k, x in res.ledger.items()}  # fmt: skip
    solver = M.solver_record(res.ledger)
    # the current-epoch source terms on a copy of the state (N02): never the spin-up history.
    # K5: computed on request (export, save, checkpoint) by ``handoff.ensure``; the gate is
    # known now. A boundary-sensitive window has no external reservoir and a state that did
    # not reach its equilibrium is not the present epoch: their fluxes are not handed on
    from . import handoff as HO

    edge = edge_meta(cr, v["body_area_m2"])
    ho = HO.pending_record(res.state.revision, handoff_gate(res.status, solver, edge))
    pending = HO.PendingHandoff(cr, res.state, res.state.revision, shape)
    layers["cryo_dt_level"] = g(np.full(cr.n, res.state.dt_level), np.int16)
    det = [b for b in v["bodies"] if b["detectable"]]
    body_area = float(v["body_area_m2"].sum()) / 1e6
    summary = {
        "schema": SCHEMA,
        "owner": owner,
        "revision": res.state.revision,
        "status": res.status,
        # four separate verdicts (N01): equilibrium does not imply the others
        "statuses": {
            "SPINUP_CONVERGED": res.status == "CONVERGED",
            "TRANSPORT_VALID": bool(solver["transport_valid"]),
            "TIME_STEP_VERIFIED": (
                "refined final phase: converged again at steps <= "
                f"{res.phases.get('polish_step_years')} yr (step length from the offline dt "
                "refinement study)"
                if res.phases.get("final_phase") == "refined"
                else "offline (dt refinement study), not per world"
            ),
            "PHYSICS_CALIBRATED": False,
        },
        "solver": solver,
        "dt_level": int(res.state.dt_level),
        "dt_streak": int(res.state.dt_streak),
        "dt_controller": cp.dt_controller,
        "dt_backoff": int(res.state.dt_backoff),
        "dt_probe_cap": float(res.state.dt_probe_cap),
        "flux_handoff": ho,
        "init_mode": res.state.init_mode,
        "init_selector": selector,
        # ``fast``: stopped at FAST_ICE_SPINUP_YEARS by design (world_tools.complete_ice)
        "spinup_mode": getattr(config.earth, "ice_spinup", "full"),
        "years": round(res.state.time_yr, 1),
        "runtime_s": round(res.runtime_s, 2),
        "ledger": ledger,
        "spinup_phases": res.phases,
        "convergence_history": res.history[-6:],
        "windows": len(res.history),
        "seed_kg": res.state.seed_kg,
        "ice_mass_kg": float(res.state.ice_kg.sum()),
        "firn_mass_kg": float(res.state.firn_kg.sum()),
        "body_area_km2": round(body_area, 1),
        "bodies": len(v["bodies"]),
        "detectable_bodies": len(det),
        "largest_bodies": [dict(b) for b in sorted(det, key=lambda b: -b["area_km2"])[:10]],
        "body_table": [dict(b) for b in v["bodies"][:200]],  # by id = rank of the area
        "invalid_forcing": invalid,
        "sublimation_scheme": forcing.sublimation_scheme,
        "refreezing": "no_refreeze (melt leaves as runoff)",
        "wind_drift": "not_implemented",
        "floating_ice": "not modelled here (shelves: earth.shelves from the sea calving)",
        "lakes": "grounded ice allowed over lake cells (subglacial when covered)",
        "boundary": "planet seam wrapped" if geom.wrap_x else "closed window (no flux)",
        "window_edge": edge,
        "lapse_rate_k_per_m": cp.smb.lapse_k_per_m,
        "lapse_rule": "config.climate.lapse_rate_c_per_km; applied only to sub-hex height and "
        "ice-surface departures from the hex mean bare surface (the climate stage holds the "
        "rest)",
        "geometry_issues": geom.validate(),
        "legacy_semantics": LEGACY_SEMANTICS,
        "quality": {
            "smb": "PDD_proxy_monthly",
            "firn": "mean_age_span_approximation; Herron-Langway dry-firn close-off age "
            "and density (T, accumulation); refreezing not_implemented",
            "flow": "SIA_implicit_finite_volume",
            "footprint": "P0_volume_area_and_burial_approximation",
            "forcing": "fixed_forcing_with_surface_elevation_feedback",
        },
    }
    if auto_meta is not None:
        summary["auto_init"] = auto_meta
    if lazy_handoff:
        res.handoff_pending = pending
    else:  # the eager contract of the direct callers (tools, tests): computed now
        HO.materialize(layers, summary, pending)
    return layers, summary, cr, res


#: a world is boundary sensitive when more than this share of the body area lies within
#: ``EDGE_RING`` cells of the window edge (fixed before any run, CRYO-FIX-02 N08)
EDGE_SHARE_LIMIT = 0.05
EDGE_RING = 2


def edge_meta(cr, body_area_m2):
    """Window-edge contract of the published bodies (N08)."""
    g = cr.g
    dist = CG.edge_distance(g)
    A = np.asarray(body_area_m2, dtype=np.float64)
    tot = float(A.sum())
    near = float(A[dist <= EDGE_RING].sum())
    share = near / tot if tot > 0 else 0.0
    wrapped = bool(getattr(g, "wrap_x", False))
    edge_cells = int((dist == 0).sum())
    return {
        "domain_kind": "planet_wrapped_x" if wrapped else "regional_window",
        "boundary_mode": "no_flow",
        "geometry_support": "flat hex graph (no spherical correction beyond cell areas)",
        "edge_cells": edge_cells,
        "edge_ring_cells": EDGE_RING,
        "body_area_near_edge_km2": round(near / 1e6, 1),
        "body_share_near_edge": round(share, 4),
        "min_body_edge_distance_cells": int(dist[A > 0].min()) if (A > 0).any() else None,
        "boundary_flux_kg_yr": 0.0,
        "boundary_sensitive": bool(edge_cells > 0 and share > EDGE_SHARE_LIMIT),
        "rule": f"body area within {EDGE_RING} cells of the edge > {EDGE_SHARE_LIMIT:.0%}",
        "note": "no-flow is an artificial wall for a cropped region; the open-outflow "
        "sensitivity is measured offline (boundary_sensitivity.csv)",
    }


def velocity(cr, st, diag):
    """Depth-mean speed (m/yr) of the cells from the last step's edge fluxes."""
    out = np.zeros(cr.n)
    e = diag.get("edges")
    if e is None or not len(e):
        return out
    q = np.abs(diag["edge_q_m3"]) / max(diag["edge_dt_yr"], 1e-9)
    g = cr.g
    h = st.ice_kg / (RHO_ICE * cr.A)
    f = np.clip(cr.body_fraction(h), 1e-3, 1.0)
    hb = np.where(h > 0, h / f, 0.0)
    a, b = g.i[e], g.j[e]
    up = np.where(hb[a] >= hb[b], a, b)
    den = g.face_m[e] * f[up] * np.maximum(hb[up], 1.0)
    u = np.where(hb[up] > 1.0, q / den, 0.0)
    np.maximum.at(out, a, u)
    np.maximum.at(out, b, u)
    return out


def canonical(project, stages=("earth", "biomes")):
    """``(layers, summary)`` of the one published cryosphere revision of a project, or
    ``(None, None)`` for a world built before the unification (legacy)."""
    for stage in stages:
        data = getattr(project, stage, None)
        if data is None:
            continue
        s = (
            (data.summary or {}).get("cryosphere_unified")
            if stage == "biomes"
            else ((data.summary or {}).get("ice") or {})
        )
        if s and s.get("schema") == SCHEMA and s.get("owner", "").startswith(stage):
            return data.layers, s
    return None, None


def grounded_ice_view(layers):
    """Thickness (m) of the ice body where it covers at least half of the cell, else 0.

    The hex-level masks (ice cover code 5, subglacial lakes, frozen sand) follow the actual
    body of the unified cryosphere, not the cell-mean volume (CRYO-04/06). A world built
    before the unification has no body layers: its cell-mean thickness is used (legacy)."""
    if "cryo_body_fraction_cell" not in layers:
        return layers.get("land_ice_thickness_m")
    f = np.nan_to_num(np.asarray(layers["cryo_body_fraction_cell"], np.float64))
    hb = np.nan_to_num(np.asarray(layers["cryo_body_thickness_on_body_m"], np.float64))
    return np.where(f >= 0.5, hb, 0.0)


def grounded_ice(project):
    """Grounded body thickness (m, flat) of the canonical revision, the cell-mean thickness of
    a legacy world, or None when the project holds no land ice."""
    C, _s = canonical(project)
    if C is None:
        e = getattr(project, "earth", None)
        C = e.layers if e is not None else {}
    v = grounded_ice_view(C)
    return None if v is None else np.nan_to_num(np.asarray(v, np.float64)).ravel()


class StaleCryosphereState(ValueError):
    """A saved cryosphere state that belongs to other inputs (U48: rejected, not mixed)."""


def restore(cr, layers, summary) -> M.CryoState:
    """The saved state of a published revision as a kernel state, to continue the spin-up
    (C20 restart). Refuses a state of another revision (inputs or parameters changed)."""
    if summary.get("schema") != SCHEMA:
        raise StaleCryosphereState("legacy_inconsistent: no unified cryosphere state saved")
    if summary.get("revision") != cr.revision:
        raise StaleCryosphereState(
            f"state of revision {summary.get('revision')} cannot continue {cr.revision}"
        )
    n = cr.n
    ice = np.asarray(layers["cryo_ice_mass_kg"], np.float64).reshape(n)
    firn = np.asarray(layers["cryo_firn_facet_kg"], np.float64).reshape(9, n)
    span = np.asarray(layers["cryo_firn_facet_span_yr"], np.float64).reshape(9, n)
    st = M.CryoState(ice.copy(), firn.copy(), span.copy(), float(summary.get("years", 0.0)),
                     cr.revision, float(summary.get("seed_kg", 0.0)),
                     summary.get("init_mode", "initial_state"))  # fmt: skip
    # the step controller continues where it stopped (C20 / R34 comparable restart)
    st.dt_level = int(summary.get("dt_level", 0))
    st.dt_streak = int(summary.get("dt_streak", 0))
    st.dt_backoff = int(summary.get("dt_backoff", 0))
    st.dt_probe_cap = float(summary.get("dt_probe_cap", 0.0))
    return st
