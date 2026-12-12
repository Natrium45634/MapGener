"""GWC-C2: one owner of the land water balance (``hydrology.soil_mode = unified_v1``).

In the legacy mode the rivers follow the runoff of the seasonal v4 bucket, while the soils,
snow and groundwater of v4.5 run a second, monthly balance whose runoff reaches no river, and
whose deep percolation leaves the model. In ``unified_v1``:

1. the relief-forming v4 run (climate, erosion, its network) is unchanged;
2. the v4.5 monthly balance runs on every land hex of the relief-forming network (its lake
   hexes too: the present-day lakes are found again below);
3. the deep percolation feeds a periodic linear store (``deep_groundwater_tau_yr``) that
   drains to the rivers instead of leaving the model;
4. snow that piles up every year is handed on as runoff, as the v4 bucket does with its
   ``ice_discharge``; it is reported separately (``ice_discharge_pending_gwc_d``) until the
   cryosphere hand-off of GWC-D takes it over;
5. the present-day network is the same routing (:func:`hexworld.stages.hydrology.hydrology`)
   on the same surface and graph, fed with that runoff; lake evaporation and channel losses
   work as before (GWC-F).

The v4.6 terrain composition (canyons, massif graphs, basin water) keeps the relief-forming
network; its copies are stored as ``*_relief_forming`` layers.
"""

from __future__ import annotations

import hashlib

import numpy as np

ALGORITHM_VERSION = "gwc-c2-unified-1"

#: hydrology layers of the relief-forming network kept next to the present-day ones
RELIEF_FORMING_COPIES = {
    "runoff_mm_yr": "runoff_relief_forming_mm_yr",
    "discharge_m3_s": "discharge_relief_forming_m3_s",
    "river_mask": "river_mask_relief_forming",
    "lake_id": "lake_id_relief_forming",
}

#: relief layers that v4.6 ``finish_terrain`` changed after v4: the present-day network must
#: not overwrite them
_FINISHED_RELIEF = (
    "elevation_m",
    "post_erosion_elevation_m",
    "v4_delta_elevation_m",
    "slope_m_per_km",
)

#: calendar seasons of the v4 climate (0 = DJF, 1 = MAM, 2 = JJA, 3 = SON) by month
_SEASON_OF_MONTH = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])


def build_override(shape, idx, wb_annual, monthly_runoff, deep_out, precip_year, snowpack_max):
    """Runoff source and land water views of the present-day network.

    ``idx``: flat indices of the hexes of the balance; ``wb_annual``: annual sums of the
    monthly balance on them; ``monthly_runoff`` (12, k): bucket runoff + deep outflow;
    ``deep_out`` (12, k): outflow of the deep store; ``precip_year`` (k,); ``snowpack_max``
    (k,): the largest end-of-month snowpack.
    Returns ``(override, source)`` where ``source`` is the per-hex injected runoff (k,).
    """
    n = int(np.prod(shape))
    ice = wb_annual["snow_accumulation"]
    deep_year = deep_out.sum(axis=0)
    source = wb_annual["runoff"] + deep_year + ice
    aet = wb_annual["aet"]

    def grid(values, fill=0.0, dtype=np.float32):
        out = np.full(n, fill, dtype=np.float64)
        out[idx] = values
        return out.reshape(shape).astype(dtype)

    seasonal = np.zeros((4, source.size))
    for m in range(12):
        seasonal[_SEASON_OF_MONTH[m]] += monthly_runoff[m]
    peak = np.where(source > 1.0, np.argmax(seasonal, axis=0), 255)
    views = {
        "runoff_mm_yr": grid(source),
        "actual_evapotranspiration_mm_yr": grid(aet),
        "infiltration_loss_mm_yr": grid(np.zeros_like(source)),
        "baseflow_index": grid(
            np.clip((wb_annual["baseflow"] + deep_year) / np.maximum(source, 1e-9), 0.0, 1.0)
        ),
        "snow_fraction": grid(
            np.clip(wb_annual["snowfall"] / np.maximum(precip_year, 1e-9), 0.0, 1.0)
        ),
        "snowmelt_share": grid(
            np.clip((wb_annual["melt"] + ice) / np.maximum(source + aet, 1e-9), 0.0, 1.0)
        ),
        "runoff_peak_season": grid(peak, 255, np.uint8),
        "snow_storage_mm": grid(snowpack_max),
    }
    runoff = np.zeros(n)
    runoff[idx] = source
    h = hashlib.sha256()
    h.update(runoff.tobytes())
    for name in sorted(views):
        h.update(name.encode())
        h.update(np.ascontiguousarray(views[name]).tobytes())
    return {"runoff": runoff, "views": views, "key": h.hexdigest()[:16]}, source


def present_day_network(config, geometry, project, override, previous, report):
    """Build the present-day network with the unified runoff and merge it into
    ``project.hydro`` (in place).

    ``previous``: the ``{"network", "network_key"}`` entry of an earlier run (or ``None``);
    the network is reused when its key matches. Returns the entry to keep."""
    from ..geomorph.surface_water import water_layers
    from ..pipeline_v4 import run_v4
    from ..stages.validate import validate_hydro

    h0 = project.hydro
    old_keys = dict(h0.stage_keys)
    cache_in = dict(project.cache)
    if previous:
        cache_in["v4_network_c2"] = previous["network"]
        old_keys["v4_network_c2"] = previous["network_key"]
    h1, cache, _reused = run_v4(
        config, geometry, project, old_keys, cache_in, lambda *_a: report(), override
    )
    L0, L1 = h0.layers, h1.layers
    merged = dict(L1)
    for name in _FINISHED_RELIEF:
        merged[name] = L0[name]
    sea_level = float(h0.sea_level_m)
    merged.update(
        {
            k: (v if v.dtype != np.float64 else v.astype(np.float32))
            for k, v in water_layers(
                np.asarray(L0["elevation_m"], np.float64),
                sea_level,
                np.asarray(L0["ocean_mask"], bool),
                L1["lake_level_m"],
            ).items()
        }
    )
    for src, dst in RELIEF_FORMING_COPIES.items():
        merged[dst] = L0[src]
    for name, arr in L0.items():  # layers added after v4 (none today) stay
        merged.setdefault(name, arr)
    net = cache["v4_network_c2"]
    ledger = dict(net["hyd"].get("ledger", {}))
    relief = {
        "rivers": h0.summary.get("rivers"),
        "river_segments": h0.summary.get("river_segments"),
        "lakes": h0.summary.get("lakes"),
        "closed_lakes": h0.summary.get("closed_lakes"),
        "lake_share_of_land": h0.summary.get("lake_share_of_land"),
        "endorheic_share_of_land": h0.summary.get("endorheic_share_of_land"),
        "max_discharge_m3_s": h0.summary.get("max_discharge_m3_s"),
        "runoff_ratio": h0.summary.get("runoff_ratio"),
    }
    summary = dict(h1.summary)
    summary["soil_mode"] = "unified_v1"
    summary["relief_forming_network"] = relief
    summary["routing_ledger_m3_yr"] = ledger
    summary["water_balance"] = {
        "owner": "v4.5 monthly balance (GWC-C2 unified_v1)",
        "seasonal_bucket_of_relief_forming_run": h0.summary.get("water_balance"),
    }
    h0.layers = merged
    h0.rivers = h1.rivers
    h0.river_systems = h1.river_systems
    h0.lakes = h1.lakes
    h0.lake_bodies = h1.lake_bodies
    h0.lake_inventory = h1.lake_inventory
    h0.basins = h1.basins
    h0.landmasses = h1.landmasses
    h0.summary = summary
    h0.stage_keys = {**h0.stage_keys, "v4_network_c2": h1.stage_keys["v4_network_c2"]}
    h0.timings = {**h0.timings, "v4_network_c2": h1.timings.get("v4_network_c2", 0.0)}
    h0.validation = validate_hydro(project)
    return {"network": net, "network_key": h1.stage_keys["v4_network_c2"]}


__all__ = [
    "ALGORITHM_VERSION",
    "RELIEF_FORMING_COPIES",
    "build_override",
    "present_day_network",
]
