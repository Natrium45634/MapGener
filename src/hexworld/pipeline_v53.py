"""HexWorld v5.3a: the Earth system on the hexes (stage ``v53_earth``, after v4.5).

The ocean, the sea ice and the winds aloft are computed with the climate on the world
raster (``hexworld.earth.coupler``, inside the v4 climate stage, so the moisture budget,
the hex climate and the rivers already feel them). This stage samples their state to the
hexes, adds the lake ice and the realm / cover axes, and keeps the coupler report, so that
a saved project carries them (the world raster itself is not saved).

Realm and cover are separate axes (TZ 5.3 sec. 2): realm 1 land, 2 inland water,
3 ocean; ``ice_cover`` 0 none, 1 seasonal sea ice, 2 multiyear sea ice, 3 fast ice,
4 lake ice. A frozen lake is ``inland_water`` + ``lake_ice``, never sea ice.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import asdict

import numpy as np
from scipy import ndimage

from .atmosphere import settings as atmosphere_settings
from .config import earth_key_params
from .cryo.support import IceSupport
from .project import EarthData
from .version import EARTH_ALGORITHM_VERSION

QUALITY = {
    "sst_monthly_c": "CALIBRATED_APPROXIMATION",
    "sea_ice_concentration_monthly": "CALIBRATED_APPROXIMATION",
    "current_u_ms": "CALIBRATED_APPROXIMATION",
    "winds_aloft_u_ms": "CALIBRATED_APPROXIMATION",
    "pet": "CALIBRATED_APPROXIMATION",
    "salinity": "SYNTHETIC_PROXY",
    "lake_ice_months": "SYNTHETIC_PROXY",
}


def _key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()


def earth_stage_keys(config, project) -> dict:
    from .cryo.stage import SCHEMA as CRYO_SCHEMA

    # the unified cryosphere reads these settings too (one owner, CRYO-FIX-01)
    cryo = {"schema": CRYO_SCHEMA, "glacier_flow": bool(config.biomes.glacier_flow),
            "rh": [config.topoclimate.rh_inland, config.topoclimate.rh_marine],
            "mode": getattr(config, "mode", "regional")}  # fmt: skip
    return {"v53_earth": _key("v53", EARTH_ALGORITHM_VERSION, earth_key_params(config.earth, True),
                              project.env.stage_keys if project.env else {}, cryo)}  # fmt: skip


def _world_climate(config, project):
    entry = project.cache.get("v4_climate")
    wc = entry.get("world") if isinstance(entry, dict) else None
    if wc is not None and getattr(wc, "earth", None) is not None:
        return wc
    from .stages.climate import resolve_latitude, world_climate

    hist = project.hist
    latitude = resolve_latitude(config.climate, project.geometry.simulation_bounds)
    return world_climate(config.climate, hist.world["grid"], hist.world["elevation_m"],
                         hist.sea_level_m, latitude, earth=config.earth,
                         atmosphere=atmosphere_settings(config))  # fmt: skip


def _filled(field_, valid):
    """Copy of a raster field with every invalid cell taking its nearest valid value."""
    if valid.all() or not valid.any():
        return field_
    _d, (jj, ii) = ndimage.distance_transform_edt(~valid, return_indices=True)
    return field_[..., jj, ii]


STEP_YEARS = {"fast": 500.0, "balanced": 250.0, "high": 100.0}
#: least ice thickness, m, that counts as ice in a month (as the ocean model's own types)
SEA_ICE_TYPE_MIN_M = 0.02


def _hex_sea_ice_type(multiyear_share, ice_share, ocean_hex, layout):
    """0 open, 1 seasonal, 2 multiyear, 3 fast ice, per hex. ``multiyear_share`` and
    ``ice_share`` are the ocean model's own masks (ice all year; ice in some month, by
    ``earth.ocean``'s rule) sampled bilinearly onto the hexes, so the edge of each class runs
    halfway between the coarse cells. Taking the type of the nearest coarse cell drew the
    multiyear ice and its margin as steps of whole cells."""
    from .pipeline_v50 import _hex_neighbours

    multi = np.asarray(multiyear_share, dtype=np.float32) >= 0.5
    ice = np.asarray(ice_share, dtype=np.float32) >= 0.5
    t = np.where(multi, 2, np.where(ice, 1, 0)).astype(np.uint8)
    ocean = np.asarray(ocean_hex, dtype=bool)
    nbr = _hex_neighbours(layout)
    flat_ocean = ocean.ravel()
    coast = np.zeros(flat_ocean.size, dtype=bool)
    for k in range(nbr.shape[1]):
        j = nbr[:, k]
        coast |= (j >= 0) & ~flat_ocean[np.maximum(j, 0)]
    coast = coast.reshape(ocean.shape) & ocean
    t = np.where(coast & (t > 0), 3, t)  # land-fast ice along the coast
    return np.where(ocean, t, 0).astype(np.uint8)


def _ice_sheets(config, project, out, ocean_hex, shape, progress=None, holder=None):
    """The canonical land cryosphere (CRYO-FIX-01: one owner, :mod:`hexworld.cryo`), then the
    shelves from its sea calving, isostasy, erosion and the sea-level equivalent.

    ``holder`` (a dict): the flux handoff is deferred (K5) and its inputs are put there under
    ``"cryo_handoff_pending"``; without it the handoff is computed here as before."""
    from .cryo import stage as cryo_stage
    from .earth.icesheet import glacial_erosion_rate, isostatic_deflection, sea_level_equivalent_m
    from .earth.shelves import build_shelves
    from .pipeline_v50 import _hex_neighbours

    ep = config.earth
    lay = project.layout
    L = project.hydro.layers
    n = lay.width * lay.height
    nbr = _hex_neighbours(lay)
    ocean = ocean_hex.ravel()
    layers, csum, cr, res = cryo_stage.run(config, project, "earth_v53", progress,
                                           lazy_handoff=holder is not None)  # fmt: skip
    if holder is not None:
        holder["cryo_handoff_pending"] = res.handoff_pending
    out.update(layers)
    h = layers["land_ice_thickness_m"].ravel().astype(np.float64)
    bed = (L["elevation_m"].astype(np.float64) - project.hydro.sea_level_m).ravel()
    spacing = lay.spacing_km * 1000.0
    area = lay.hex_area_km2 * 1e6
    shelf = np.zeros(n)
    gl = np.zeros(n, dtype=bool)
    shelf_ledger = {}
    calving_m3_yr = layers["cryo_calving_sea_kg_yr"].ravel().astype(np.float64) / 917.0
    if ep.ice_shelves and h.any():
        depth = np.nan_to_num(L["water_depth_m"].ravel().astype(np.float64))
        sst = out.get("sst_monthly_c")
        if sst is not None:
            sst_ann = np.nan_to_num(sst.astype(np.float64), nan=0.0).mean(axis=0).ravel()
        else:
            sst_ann = np.full(n, -1.8)
        sh = build_shelves(h, bed, depth, ocean, sst_ann, nbr, spacing,
                           inflow_hex=calving_m3_yr)  # fmt: skip
        shelf, gl, shelf_ledger = sh.thickness_m, sh.grounding_line, sh.ledger
    # N06: the load of every reservoir (dense ice + firn on and off the body), once
    sup = IceSupport.from_layers(layers, csum)
    load_ie = sup.load_ie_cell_m
    w = np.zeros(n)
    if ep.isostasy and load_ie.any():
        years = res.state.time_yr if ep.ice_init_mode == "cold_start" else 1e6
        w = isostatic_deflection(load_ie, years, grid_shape=shape)
    t_ann = (
        project.env.monthly["temperature_monthly_c"].reshape(12, n).astype(np.float64).mean(axis=0)
    )
    speed = layers["ice_velocity_m_yr"].ravel().astype(np.float64)
    # erosion acts under the body (its own thickness), spread over the cell by the body share
    f_body = layers["cryo_body_fraction_cell"].ravel().astype(np.float64)
    h_body = layers["cryo_body_thickness_on_body_m"].ravel().astype(np.float64)
    erosion = glacial_erosion_rate(speed, h_body, t_ann) * 1000.0 * f_body  # mm/yr
    # the ice above flotation is what would raise the sea (bed below sea level displaces);
    # all reservoirs (firn too), relative to an ice-free base state (conditional, N06)
    above = np.maximum(load_ie + np.minimum(bed, 0.0) * 1028.0 / 917.0, 0.0)
    sea_share = float(ocean.mean()) if n else 0.7
    radius_m = config.earth.planet_radius_km * 1000.0
    ocean_area = max(sea_share, 0.05) * 4.0 * np.pi * radius_m**2
    g = lambda a, dt=np.float32: np.asarray(a).reshape(shape).astype(dt)  # noqa: E731
    land = ~ocean
    out["shelf_thickness_m"] = g(shelf)
    out["grounding_line"] = g(gl, np.bool_)
    out["bedrock_deflection_m"] = g(w)
    # cell-mean surface on the sea-level datum: f zb_body + (1 - f) zb_bare = bed, so the
    # mean is bed + f H_geom_on; the delayed deflection w is shown here once (diagnostic:
    # not applied to the relief nor to the kernel bed, whose SMB uses its own Airy rise)
    out["land_surface_with_ice_m"] = g(np.where(land, bed + sup.f * sup.h_geom_on + w, np.nan))
    out["glacial_erosion_mm_yr"] = g(erosion)
    ice = sup.display_mask(0.5, 10.0)  # display count only (physics reads f and H)
    body = f_body > 0
    cell_a = layers["cryo_cell_area_m2"].ravel().astype(np.float64)
    vol = float((h * cell_a).sum())
    csum.update({
        "ice_hexes": int(ice.sum()),
        "body_hexes": int(body.sum()),
        "area_km2": csum["body_area_km2"],
        "volume_km3": round(vol / 1e9, 1),
        "h_max_m": round(float(h.max()), 1) if n else 0.0,
        "h_mean_m": round(float((sup.h_geom_on * sup.body_area_m2).sum()
                                / max(float(sup.body_area_m2.sum()), 1e-30)), 1),
        "h_basis": "h_max: cell-mean dense ice; h_mean: body-area weighted H_geom_on",
        "sea_level_equivalent_m": round(sea_level_equivalent_m((above * area).sum(),
                                                               ocean_area), 3),
        "sea_level_equivalent_basis": (
            "CONDITIONAL: all reservoirs above flotation vs an ice-free base state, over an "
            "assumed ocean (window ocean share x planet area); not applied to the sea"),
        "ice_hexes_basis": "display only: f >= 0.5 and H_geom_on > 10 m",
        "load_basis": "g (M_dense + M_firn_on + M_firn_free) / A_cell; seasonal snow not a stock",
        "datum": {
            "kernel_bed": "hydro elevation_m - sea_level_m (m above sea level)",
            "sea_level_m": float(project.hydro.sea_level_m),
            "ice_surface": "bed_under_body + H_geom_on (undeformed bed)",
            "smb_altitude": "facet bed + (1 - rho_i/rho_m) H_dense_on (Airy, SMB only)",
            "land_surface_with_ice_m": "cell mean: bed + f H_geom_on + delayed deflection w",
            "deflection_applied_to": "land_surface_with_ice_m only (diagnostic)",
        },
        "unsupported_mass_kg": float(sup.unsupported_mass_kg.sum()),
        "shelves": {k: float(v) for k, v in shelf_ledger.items()},
        "shelf_hexes": int((shelf > 0).sum()),
        "max_bed_deflection_m": round(float(w.min()), 1) if n else 0.0,
        "applied_to_relief": False,
    })  # fmt: skip
    csum["quality"].update({"shelves": "flux_constrained_P0_no_buttressing",
                            "isostasy": "delayed_local_airy_smoothed_P1",
                            "erosion": "sliding_proxy_SYNTHETIC_PROXY"})  # fmt: skip
    return csum


def _morphodynamics(project, out, ocean_hex, lake_hex, shape):
    """Coastal sand budget first (beach stores), then wind-blown sand and dust."""
    from .earth.morpho import aeolian, coastal, mobile_sand
    from .pipeline_v50 import _hex_neighbours
    from .stages.coasts import COAST_TYPES
    from .stages.environment import PM

    lay = project.layout
    L, E = project.hydro.layers, project.env.layers
    n = lay.width * lay.height
    nbr = _hex_neighbours(lay)
    spacing = lay.spacing_km * 1000.0
    ocean = ocean_hex.ravel()
    lake = lake_hex.ravel()
    pm = E["parent_material_class"].ravel()
    resist = np.select([pm == PM["crystalline_bedrock"], pm == PM["orogenic_bedrock"],
                        np.isin(pm, [PM["young_volcanic"], PM["weathered_volcanic"]]),
                        pm == PM["sedimentary_bedrock"]], [1.0, 0.8, 0.6, 0.4], 0.3)  # fmt: skip
    ct = L["coast_type"].ravel() if "coast_type" in L else np.zeros(n, dtype=np.uint8)
    co = coastal(nbr, spacing, COAST_TYPES, ct, L["wave_exposure"].ravel(), ocean,
                 L["wind_u_ms"].ravel().astype(np.float64),
                 L["wind_v_ms"].ravel().astype(np.float64),
                 L["sediment_delivery_m3_yr"].ravel().astype(np.float64), resist)  # fmt: skip
    inv = mobile_sand(pm, E["sand_frac"].ravel(), E["soil_depth_m"].ravel(), co["beach_sand_m"])
    t_m = project.env.monthly["temperature_monthly_c"].reshape(12, n)
    frozen = np.stack([(t_m[list(mm)] < 0.0).mean(axis=0) for mm in
                       ((11, 0, 1), (2, 3, 4), (5, 6, 7), (8, 9, 10))])  # fmt: skip
    wet = np.clip(np.nan_to_num(E["aridity_p_over_pet"].ravel(), nan=1.0), 0.0, 1.0)
    veg = np.clip(np.nan_to_num(E["aet_over_pet"].ravel(), nan=0.0) * 1.2, 0.0, 1.0)
    sup = IceSupport.from_layers(out)
    if sup is not None:  # sand under the ice body does not blow: only its share of the hex
        fb = np.clip(sup.f, 0.0, 1.0)[None]
        frozen = fb + (1.0 - fb) * frozen
    us = out["wind_surface_u_seasonal_ms"].reshape(4, n).astype(np.float64)
    vs = out["wind_surface_v_seasonal_ms"].reshape(4, n).astype(np.float64)
    ae = aeolian(nbr, spacing, us, vs, inv, wet, veg, frozen, ocean, lake,
                 silt_frac=E["silt_frac"].ravel(), beach_source=co["beach_sand_m"])  # fmt: skip
    g = lambda a, dt=np.float32: np.asarray(a).reshape(shape).astype(dt)  # noqa: E731
    out["sand_thickness_m"] = g(ae["sand_thickness_m"])
    out["sand_accumulation_m"] = g(ae["sand_accumulation_m"])
    out["sand_flux_kg_m_yr"] = g(ae["sand_flux_kg_m_yr"])
    out["dune_type"] = g(ae["dune_type"], np.uint8)
    out["loess_mm_kyr"] = g(ae["loess_mm_kyr"])
    out["shoreline_change_m_yr"] = g(co["shoreline_change_m_yr"])
    out["longshore_transport_m3_yr"] = g(co["longshore_m3_yr"])
    names = ("нет", "барханы", "поперечные гряды", "продольные гряды", "звёздчатые",
             "прибрежные дюны")  # fmt: skip
    counts = np.bincount(ae["dune_type"], minlength=6)
    return {
        "sand_ledger": ae["ledger"],
        "dust_ledger": ae.get("dust_ledger"),
        "coast_ledger": co["ledger"],
        "dune_hexes": {names[i]: int(counts[i]) for i in range(1, 6)},
        "loess_hexes_over_10mm_kyr": int((ae["loess_mm_kyr"] > 10.0).sum()),
        "eroding_coast_hexes": int((np.nan_to_num(co["shoreline_change_m_yr"]) < -0.05).sum()),
        "accreting_coast_hexes": int((np.nan_to_num(co["shoreline_change_m_yr"]) > 0.05).sum()),
        "quality": {"aeolian": "bagnold_threshold_fv_CALIBRATED_APPROXIMATION",
                    "coast": "one_line_hex_scale_P1_APPROXIMATE",
                    "relief": "layers_only (dunes are not added to elevation_m)"},
    }  # fmt: skip


def run_earth(config, project, progress=None) -> dict:
    from .stages.climate import _bilinear

    t0 = time.perf_counter()
    wc = _world_climate(config, project)
    es = wc.earth
    lay = project.layout
    shape = (lay.height, lay.width)
    g = wc.grid
    hx, hy = lay.centers()
    L = project.hydro.layers
    ocean_hex = L["ocean_mask"].astype(bool)
    lake_hex = (L["lake_id"] >= 0) & ~ocean_hex
    oc = es.ocean
    out = {}
    if oc is not None:
        sea_r = oc.ocean

        def sample(a, fill=np.nan, dtype=np.float32):
            a = np.asarray(a, dtype=np.float64)
            valid = sea_r if a.ndim == 2 else np.broadcast_to(sea_r, a.shape)
            filled = _filled(np.where(valid, np.nan_to_num(a), 0.0), sea_r)
            if filled.ndim == 2:
                v = _bilinear(filled, g, hx, hy)
            else:
                v = np.stack([_bilinear(filled[k], g, hx, hy) for k in range(filled.shape[0])])
            return np.where(ocean_hex, v, fill).astype(dtype)

        out["sst_monthly_c"] = sample(oc.sst_monthly)
        out["sea_ice_concentration_monthly"] = np.clip(
            sample(oc.sea_ice_monthly, 0.0, np.float16), 0, 1)  # fmt: skip
        out["sea_ice_thickness_monthly_m"] = sample(oc.ice_thickness_monthly, 0.0, np.float16)
        out["current_u_ms"] = sample(oc.current_u, 0.0, np.float16)
        out["current_v_ms"] = sample(oc.current_v, 0.0, np.float16)
        out["upwelling_m_day"] = sample(oc.upwelling_m_day, 0.0, np.float16)
        out["sea_surface_salinity_psu"] = sample(oc.salinity_psu)
        # categorical fields: nearest world cell
        col = np.clip(((hx - g["x0_km"]) / g["cell_km"]).astype(int), 0, g["nx"] - 1)
        row = np.clip(((hy - g["y0_km"]) / g["cell_km"]).astype(int), 0, g["ny"] - 1)
        basin = _filled(oc.basin_id.astype(np.int64), sea_r)[row, col]
        th = np.nan_to_num(np.asarray(oc.ice_thickness_monthly, dtype=np.float64))
        out["sea_ice_type"] = _hex_sea_ice_type(
            sample((th.min(axis=0) > SEA_ICE_TYPE_MIN_M).astype(np.float64), 0.0),
            sample((th.max(axis=0) > SEA_ICE_TYPE_MIN_M).astype(np.float64), 0.0),
            ocean_hex,
            project.layout,
        )
        out["ocean_basin_id"] = np.where(ocean_hex, basin, -1).astype(np.int32)
        cu = _filled(oc.coastal_upwelling.astype(np.int64), sea_r)[row, col] > 0
        out["coastal_upwelling"] = (cu & ocean_hex).astype(np.bool_)
    al = es.aloft
    if al is not None:
        nlev = len(al.levels_hpa)

        def column(a):
            return np.stack(
                [np.stack([_bilinear(a[s, k], g, hx, hy) for k in range(nlev)]) for s in range(4)]
            )

        su, sv, sz = column(al.u), column(al.v), column(al.z)
        surface = np.maximum(L["elevation_m"].astype(np.float64) - project.hydro.sea_level_m, 0.0)
        out["winds_aloft_u_ms"] = su.astype(np.float16)
        out["winds_aloft_v_ms"] = sv.astype(np.float16)
        out["winds_aloft_height_m"] = sz.astype(np.float16)
        out["winds_aloft_below_ground"] = (sz < surface[None, None]).astype(np.bool_)
        out["jet_intensity_ms"] = np.stack([_bilinear(al.jet_intensity[s], g, hx, hy)
                                            for s in range(4)]).astype(np.float16)  # fmt: skip
    # seasonal surface winds (the climate's own) for the sediment transport and the map
    out["wind_surface_u_seasonal_ms"] = np.stack(
        [_bilinear(wc.seasonal_wind_u[s], g, hx, hy) for s in range(4)]
    ).astype(np.float16)
    out["wind_surface_v_seasonal_ms"] = np.stack(
        [_bilinear(wc.seasonal_wind_v[s], g, hx, hy) for s in range(4)]
    ).astype(np.float16)
    ice_summary = None
    holder: dict = {}
    if config.earth.ice_sheets:
        if progress is not None:
            progress(0.1)
        ice_summary = _ice_sheets(
            config,
            project,
            out,
            ocean_hex,
            shape,
            None if progress is None else (lambda f: progress(0.1 + 0.8 * f)),
            holder=holder,
        )
    lake_summary = None
    if "land_ice_thickness_m" in out:
        lake_summary = _reconcile_lakes(config, project, IceSupport.from_layers(out))
        lake_hex = (L["lake_id"] >= 0) & ~ocean_hex
    morpho_summary = None
    if getattr(config.earth, "morphodynamics", False):
        morpho_summary = _morphodynamics(project, out, ocean_hex, lake_hex, shape)
    # lake ice: a lake freezes in the months with a mean air temperature below -1 degC
    t_m = project.env.monthly["temperature_monthly_c"]
    lake_ice = ((t_m < -1.0).sum(axis=0) * lake_hex).astype(np.uint8)
    if "lake_subglacial_mask" in L:  # a subglacial lake has no seasonal lake ice
        lake_ice = np.where(L["lake_subglacial_mask"], 0, lake_ice).astype(np.uint8)
    out["lake_ice_months"] = lake_ice
    realm = np.where(ocean_hex, 3, np.where(lake_hex, 2, 1)).astype(np.uint8)
    out["realm"] = realm
    cover = np.zeros(shape, dtype=np.uint8)
    if "sea_ice_type" in out:
        st = out["sea_ice_type"]
        cover = np.where(st == 1, 1, np.where(st == 2, 2, np.where(st == 3, 3, 0)))
    cover = np.where(lake_ice > 0, 4, cover).astype(np.uint8)
    if "land_ice_thickness_m" in out:  # display code (f >= 0.5); physics reads f and H
        disp = IceSupport.from_layers(out).display_mask(0.5, 10.0).reshape(shape)
        cover = np.where(disp, 5, cover)
        cover = np.where(out["shelf_thickness_m"] > 0.0, 6, cover).astype(np.uint8)
    out["ice_cover"] = cover
    pet = project.env.monthly["pet_monthly_mm"].astype(np.float64).sum(axis=0)
    out["et0_annual_mm"] = np.where(realm == 1, pet, np.nan).astype(np.float32)
    summary = {
        "algorithm_version": EARTH_ALGORITHM_VERSION,
        "coupler": es.report,
        "pet_method": project.env.summary.get("pet_method"),
        "quality": QUALITY,
        "levels_hpa": list(al.levels_hpa) if al is not None else [],
        "ocean_hexes": int(ocean_hex.sum()),
        "sea_ice_hexes_max": int((np.asarray(out.get("sea_ice_concentration_monthly", 0)).max(
            axis=0) > 0.15).sum()) if "sea_ice_concentration_monthly" in out else 0,  # fmt: skip
        "lake_ice_hexes": int((lake_ice > 0).sum()),
        "ice": ice_summary,
        "morphodynamics": morpho_summary,
        "subglacial_lakes": lake_summary,
        "conventions": {"current_v_ms / winds_aloft_v_ms": "+ south (map y), like wind_v_ms",
                        "realm": "1 land, 2 inland water, 3 ocean",
                        "ice_cover": "0 none, 1 seasonal sea ice, 2 multiyear, 3 fast, 4 lake, "
                                     "5 grounded ice, 6 floating ice shelf"},
    }  # fmt: skip
    return {"layers": out, "summary": summary,
            "timings": {"v53_earth": round(time.perf_counter() - t0, 3)},
            "cryo_handoff_pending": holder.get("cryo_handoff_pending")}  # fmt: skip


def run_v53(config, geometry, project, old_keys: dict, old_cache: dict, report):
    keys = earth_stage_keys(config, project)
    if old_keys.get("v53_earth") == keys["v53_earth"] and "v53_earth" in old_cache:
        data = old_cache["v53_earth"]
        if "land_ice_thickness_m" in data.layers:  # a fresh hydrology meets the reused ice
            _reconcile_lakes(config, project, IceSupport.from_layers(data.layers))
        return data, {"v53_earth": data}, ["v53_earth"]
    from .progress import sub_report

    report("v53_earth", 0.997)
    res = run_earth(config, project, lambda f: report(sub_report("v53_earth", f), 0.997))
    data = EarthData(layers=res["layers"], summary=res["summary"],
                     provenance={"algorithm_version": EARTH_ALGORITHM_VERSION,
                                 "params": asdict(config.earth)},
                     stage_keys=keys, warnings=[], timings=res["timings"])  # fmt: skip
    from .cryo import handoff as HO

    HO.attach(data, res.get("cryo_handoff_pending"))  # K5: computed on request
    if res["summary"]["coupler"].get("status") == "NOT_CONVERGED":
        data.warnings.append("v5.3: ocean-ice-climate coupler NOT_CONVERGED (see the report)")
    return data, {"v53_earth": data}, []


def _reconcile_lakes(config, project, ice) -> dict:
    """Lakes under the ice sheet become subglacial; the lake inventory of the hexes is
    recomputed without them (TZ Mountain lakes section 7)."""
    from .lakes import inventory as LI

    hydro = project.hydro
    L = hydro.layers
    info = LI.reconcile_subglacial(hydro, ice)
    if "lake_body_id" not in L or not getattr(hydro, "lake_bodies", None):
        return info
    shape = L["lake_id"].shape
    bodies = [b for b in hydro.lake_bodies]
    inv, summary = LI.build_inventory(
        L, bodies, project.layout.hex_area_km2, LI.drivers_from_layers(L, ice), config.seed
    )
    L.update({k: np.asarray(v).reshape(shape) for k, v in inv.items()})
    if "lake_rejection_reason" in L:
        r = L["lake_rejection_reason"].copy()
        r[L["lake_subglacial_mask"]] = LI.REJECT["subglacial"]
        L["lake_rejection_reason"] = r
    old = dict(getattr(hydro, "lake_inventory", {}) or {})
    summary["glacial_scour"] = old.get("glacial_scour")
    summary["subglacial"] = info
    hydro.lake_inventory = summary
    return info
