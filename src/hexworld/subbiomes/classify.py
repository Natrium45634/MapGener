"""Derived sub-biome classification of a generated world (TZ 6.1.5 P0, ``static_analysis``).

Read-only over an immutable snapshot: it reads the 5.0 biome units (the existing sub-hex
partition: every unit has a hex, an area weight, a parent biome, PFT cover, ground-cover
fractions and its cryosphere), the 4.5 soils / substrate, the 4.0 hydrology, the 5.1
hydrothermal fields and the 5.3 sand stock, and it changes none of them. The result is
built once per project and cached on ``project._subbiomes``; nothing is saved - it is
recomputed deterministically after loading (no write on open, old saves stay as they are).

Per unit: the realm, every predicate of the registry as a tri-state value (1 / 0 / -1),
and the status of each of the 32 types (eligible / ineligible / unresolved) with the
decisive input. Areas use the units' own partition (``unit_weight_hex`` x hex area): one
exclusive surface class and one exclusive habitat class per unit, overlays and complexes
never add area. Local types (strips, snowbeds, heated ground) get a physical area estimate
with its method, or ``unknown`` - never the whole hex and never 0.

Predicate mapping (fields, units, [К] thresholds) is in :data:`PREDICATE_SOURCES`; every
threshold is a provisional setting, not a natural boundary.
"""

from __future__ import annotations

import numpy as np

from ..biomes.registry import BIOMES, COVER_CLASSES
from ..biomes.registry import INDEX as BI
from . import physics
from . import registry as R

T, F, U = R.TRUE, R.FALSE, R.UNKNOWN
REALM_CODE = {name: i for i, name in enumerate(R.REALMS)}

# -- [К] settings -----------------------------------------------------------------------------
SPARSE_COVER = 0.20  # vegetation cover below which a unit is "sparse" (TZ range 0.1-0.2)
SPARSE_VASCULAR = 0.15
OCCUPIED_MIN = 0.02  # PFT cover that counts as an established community
SUBSTRATE_DOMINANCE = 0.55  # dominant substrate within a patch (CONFIG default)
DISPLAY_DOMINANCE = 0.55  # dominant display class of a hex, share of its land (CONFIG)
FWI_TRUE, FWI_FALSE = 0.25, 0.10  # frost-weathering index bands
WET_BANK_M = 25.0  # wet width on each side of a polar stream
U_GROUND = physics.U_GROUND
#: parent-material weathering susceptibility to frost (blocks), [К]
FROST_SUSCEPTIBILITY = {
    "crystalline_bedrock": 0.8,
    "orogenic_bedrock": 0.9,
    "sedimentary_bedrock": 0.6,
    "young_volcanic": 0.6,
    "weathered_volcanic": 0.4,
    "colluvium": 0.8,
}
SEDIMENT_PM = (
    "alluvium",
    "glacial_till",
    "aeolian_sand",
    "loess",
    "marine_lacustrine",
    "colluvium",
)
BEDROCK_PM = (
    "crystalline_bedrock",
    "sedimentary_bedrock",
    "orogenic_bedrock",
    "young_volcanic",
    "weathered_volcanic",
)
FINE_PM = ("loess", "marine_lacustrine", "alluvium", "glacial_till")
COARSE_PM = ("glacial_till", "alluvium", "colluvium")

POLAR_BARREN = ("barren_polar_rock", "tundra_polar_desert_sparse")
CONT_COLD = ("desert_temperate_cold",)
ALPINE_COLD = ("desert_high_mountain_cold", "scree_alpine_sparse")
LAPSE_K_PER_M = 0.0065
WIND_STRONG_MS = 5.0  # [proxy] annual mean 10 m wind of a windswept surface
WIND_WEAK_MS = 3.5
DRY_P_MM = 150.0  # cold hyper-arid / dry-frozen threshold of precipitation
TALUS_COLLUVIUM_DEG = 6.0  # hex-mean slope of colluvial slope aprons

#: hydrothermal kinds of 5.1 (pipeline_v51.HYDROTHERMAL_KINDS)
HK_SUBGLACIAL, HK_HOT_SPRING = 4, 5

#: predicates owned by the volcanism / hydrothermal stage (unknown without it)
GEO_PREDICATES = (
    "surface_thermal_source",
    "warm_ground_supported",
    "fumarole_present",
    "sulfur_deposit_or_sulfataric_evidence",
    "hydrothermal_alteration_supported",
    "acidic_substrate_supported",
    "suitable_chemistry",
    "root_zone_thermal_suitable",
    "actual_water_body",
    "hot_water_supported",
    "temperature_gradient_supported",
    "microbial_thermal_chemistry_suitable",
    "thermal_habitat_occupied",
    "geyser_or_hydrothermal_mudpot_present",
    "hydrothermal_supply_supported",
    "actual_mineral_terraces",
    "precipitation_history_supported",
    "subglacial_heat_supported",
    "basal_melt_or_margin_anomaly_supported",
)

#: occupancy predicates: unknown / false here with every physical gate true = potential
OCCUPANCY = {
    "cryptogam_occupied",
    "moss_occupied",
    "cold_plant_occupied",
    "plant_or_cryptogam_occupied",
    "seabird_colony_occupied",
    "microbial_occupied",
    "vascular_occupied",
    "wetland_occupied",
    "thermal_habitat_occupied",
}

#: predicate -> (source fields, unit / rule, quality); the documented mapping of §11.1
PREDICATE_SOURCES = {
    "sparse_cover": ("biomes.units vegetation_fraction", f"< {SPARSE_COVER}", "pnv_cover"),
    "sparse_vascular_cover": (
        "pft_cover (all but MOSS_LICHEN)",
        f"< {SPARSE_VASCULAR}",
        "pnv_cover",
    ),
    "cryptogam_occupied": ("pft_cover MOSS_LICHEN", f">= {OCCUPIED_MIN}", "pnv_cover"),
    "moss_occupied": ("pft_cover MOSS_LICHEN", f">= {OCCUPIED_MIN}", "pnv_cover"),
    "cold_plant_occupied": (
        "pft_cover SHRUB_DWARF_COLD+SEDGE_RUSH+FORB_ALPINE+MOSS_LICHEN",
        f">= {OCCUPIED_MIN}",
        "pnv_cover",
    ),
    "plant_or_cryptogam_occupied": ("pft_cover sum", f">= {OCCUPIED_MIN}", "pnv_cover"),
    "vascular_occupied": ("pft_cover vascular", ">= 0.05", "pnv_cover"),
    "wetland_occupied": ("pft_cover SEDGE_RUSH", ">= 0.05", "pnv_cover"),
    "bedrock_exposed": (
        "cover_fractions rock / ice-free cover",
        f">= {SUBSTRATE_DOMINANCE}",
        "derived",
    ),
    "thin_or_absent_soil": ("env soil_depth_m, soil_present", "< 0.3 m or no soil", "derived"),
    "angular_block_cover": (
        "env coarse_fragment_frac, terrain_rocky_fraction, parent material",
        ">= 0.35 and rocky >= 0.3 on bedrock/colluvium; < 0.2 false; between unknown",
        "proxy",
    ),
    "blockfield_genesis_supported": (
        "frost_weathering_index = susceptibility x freeze-thaw months/6 x P/400 mm x exposure",
        f">= {FWI_TRUE} true, < {FWI_FALSE} false (months crossing 0 C are not cycles)",
        "proxy",
    ),
    "gravel_cover": (
        "parent material (till/alluvium/colluvium), coarse_fragment_frac, frost weathering",
        ">= 0.2 coarse on a coarse sediment, or >= 0.35 residual regolith on bedrock with "
        f"frost-weathering index >= {FWI_FALSE}",
        "proxy",
    ),
    "sediment_origin_supported": (
        "env parent_material_class; residual frost regolith",
        "a sediment class or in-situ frost-shattered debris",
        "derived",
    ),
    "sand_cover": (
        "earth sand_thickness_m, cover_fractions sand, parent aeolian_sand",
        "> 0.5 m or sand >= 0.3 of ice-free cover",
        "derived",
    ),
    "salt_crust_present": (
        "cover_fractions salt, soil_salinity_proxy + endorheic_mask",
        "salt >= 0.2 of ice-free cover or saline closed basin floor",
        "derived",
    ),
    "salt_source_supported": (
        "endorheic_mask, soil_salinity_proxy, coastal_marine_influence",
        "closed basin with saline soil / salt cover",
        "derived",
    ),
    "till_present": ("env parent_material_class", "glacial_till", "derived"),
    "glacial_history_supported": (
        "lgm_ice_mask, glacier_fraction, ice_initial_condition, glacial_erosion_mm_yr",
        "any",
        "derived",
    ),
    "patterned_ground_supported": (
        "frost_number, permafrost_potential, slope_deg, soil",
        "frost >= 0.5 on < 10 deg soil; < 0.3 or >= 20 deg false",
        "proxy",
    ),
    "ice_rich_ground": (
        "permafrost_potential, parent material, waterlogging_months",
        ">= 0.67 on fine wet ground; < 0.33 false",
        "proxy",
    ),
    "thaw_history_supported": ("no degradation history in the generator", "unknown", "missing"),
    "actual_water_mosaic": (
        "topo_lake_fraction, lake_id, waterlogging_months",
        ">= 0.05 lakes or >= 4 waterlogged months",
        "derived",
    ),
    "ice_free_anchor": ("unit realm", "ice_free_land", "derived"),
    "relative_refuge_supported": (
        "glacier_fraction of the hex and its 6 neighbours; vegetation contrast",
        ">= 0.4 ice matrix, or veg >= 0.15 inside a < 0.05 matrix",
        "derived",
    ),
    "meltwater_supply": (
        "glacier / perennial snow fraction (hex + neighbours), cryo_annual_melt_mm",
        ">= 0.02 ice-snow and melt > 0",
        "derived",
    ),
    "wet_stable_bank": ("river_mask, waterlogging_months, slope_deg", "wet and < 15 deg", "proxy"),
    "photic_active_window": ("warmest_month_c (summer light)", "> 0 C", "derived"),
    "post_melt_active_window": ("cryo_snow_months, warmest_month_c", "<= 10 and > 2 C", "derived"),
    "late_snow_edge": (
        "cryo_snow_months, cover snow_perennial",
        ">= 8 months not perennial; < 6 false",
        "derived",
    ),
    "coastal_context": ("coast_type, coastal_marine_influence", "coast or >= 0.3", "derived"),
    "seabird_colony_occupied": ("no seabird colony model in 5.5", "unknown", "missing"),
    "marine_food_supported": (
        "marine_productivity_potential of the neighbouring sea",
        ">= 0.3",
        "proxy",
    ),
    "nutrient_transfer_supported": ("no nutrient ledger of colonies", "unknown", "missing"),
    "life_disabled": ("no lifeless profile exists in the generator", "false", "derived"),
    "glacier_present": ("unit realm", "grounded_ice", "derived"),
    "debris_on_ice": (
        "ice_form, terrain_rocky_fraction, slope_deg, cryo balance",
        "ablating mountain glacier under rocky slopes, or a rocky ablating ice-cap/sheet margin",
        "proxy",
    ),
    "persistent_exposed_ice": ("cryo balance, firn SWE", "balance < 0 and firn < 100 mm", "proxy"),
    "ablation_or_wind_exposure": ("cryo balance, wind_exposure_mean", "< 0 or >= 0.7", "proxy"),
    "dark_particles_on_ice": (
        "ice-free share of the hex, tephra_load_kg_m2",
        ">= 0.1 rock nearby or tephra; interior sheet false",
        "proxy",
    ),
    "liquid_meltwater": ("cryo_annual_melt_mm", "> 10 mm", "derived"),
    "microbial_occupied": ("life present (microbes assumed cosmopolitan)", "true", "assumed"),
    "rock_emerges_from_grounded_ice": (
        "barren_nunatak or rocky ice-free unit in >= 0.7 ice neighbourhood",
        "",
        "derived",
    ),
    "subglacial_heat_supported": (
        "5.1 hydrothermal_kind subglacial / geothermal_heat_mw under ice",
        "",
        "derived",
    ),
    "basal_melt_or_margin_anomaly_supported": ("5.1 subglacial_geothermal field", "", "derived"),
    "surface_thermal_source": (
        "5.1 hydrothermal_kind hot_spring_fumarole / subglacial",
        "a surface field; a deep reservoir alone is false",
        "derived",
    ),
    "warm_ground_supported": ("5.1 geothermal_heat_mw", "> 0 MW", "derived"),
    "fumarole_present": ("5.1 degassing_stress_fraction", "> 0 true, else unknown", "proxy"),
    "sulfur_deposit_or_sulfataric_evidence": (
        "5.1 degassing (sulfataric proxy)",
        "> 0 true, else unknown",
        "proxy",
    ),
    "hydrothermal_alteration_supported": ("5.1 surface hydrothermal field", "", "derived"),
    "acidic_substrate_supported": ("degassing (acid-sulfate proxy)", "else unknown", "proxy"),
    "moisture_supported": (
        "precipitation_mm_yr, waterlogging_months, river_mask",
        ">= 300 mm or wet; < 150 dry",
        "derived",
    ),
    "suitable_chemistry": (
        "chemistry regime proxy (acid-sulfate / neutral-chloride / unknown)",
        "neutral true, acid false, else unknown",
        "proxy",
    ),
    "root_zone_thermal_suitable": ("warmest_month_c + warm-ground dT", ">= 5 C", "proxy"),
    "aerial_thermal_suitable": ("warmest_month_c (air)", ">= 5 C; < 0 false", "derived"),
    "groundwater_supply": (
        "groundwater_recharge_annual_mm, waterlogging",
        ">= 50 mm or >= 2 months",
        "derived",
    ),
    "saturated_ground": ("waterlogging_months", ">= 3 true, 0 false", "derived"),
    "actual_water_body": ("hot spring with water supply", "", "proxy"),
    "hot_water_supported": ("5.1 hot_spring_fumarole", "", "derived"),
    "water_supply": ("precipitation_mm_yr, river_mask", ">= 300 mm or river", "derived"),
    "connected_outflow": ("river_mask / discharge leaving the hex", "> 0", "derived"),
    "temperature_gradient_supported": ("connected outflow", "", "derived"),
    "liquid_water_or_film": ("water supply", "", "derived"),
    "microbial_thermal_chemistry_suitable": ("chemistry regime known", "", "proxy"),
    "microbial_energy_supported": ("light window or degassing redox source", "", "proxy"),
    "thermal_habitat_occupied": ("moss or microbes present", "", "assumed"),
    "geyser_or_hydrothermal_mudpot_present": (
        "no geyser model (mud volcanoes excluded)",
        "",
        "missing",
    ),
    "hydrothermal_supply_supported": ("hot spring with >= 300 mm", "", "derived"),
    "actual_mineral_terraces": ("no terrace / sinter geometry", "unknown", "missing"),
    "precipitation_history_supported": ("no mineral precipitation history", "unknown", "missing"),
    "sedimentary_basin_supported": (
        "endorheic_mask, parent material sediment, geo basin fill",
        "",
        "derived",
    ),
    "talus_supported": ("slope_deg, terrain_rocky_fraction, colluvium", ">= 25 deg rocky", "proxy"),
    # -- 2.1 cryolandscape facies (proxy substrate chain over existing owners) --
    "wind_strong": ("earth wind_surface_u/v_seasonal_ms", ">= 5 m/s true, < 3.5 false", "proxy"),
    "deflation_pavement_supported": (
        "coarse_fragment_frac, parent material, wind speed, precipitation_mm_yr, slope_deg",
        "coarse >= 0.2, wind >= 5 m/s, P < 250 mm, slope < 10 deg, no river",
        "proxy",
    ),
    "outwash_supported": (
        "glacial history, river_mask / meltwater, parent material, slope_deg",
        "meltwater channel below (paleo) ice, slope < 3 deg, alluvium or till",
        "proxy",
    ),
    "alluvial_gravel_supported": (
        "river_mask, parent material alluvium / colluvium, slope_deg",
        "river channel, slope < 3 deg, no glacial history",
        "proxy",
    ),
    "lacustrine_sediment_supported": (
        "parent material marine_lacustrine, lake_id ring, endorheic_mask, slope_deg",
        "lake material or basin floor, slope < 2 deg",
        "proxy",
    ),
    "fine_regolith_supported": (
        "parent material, coarse_fragment_frac, soil_depth_m",
        "loess / weathered volcanic / lake-marine / overbank alluvium / fine sedimentary "
        "regolith, coarse < 0.3",
        "proxy",
    ),
    "polar_talus_supported": ("talus_supported + frost weathering", "slope >= 25 deg", "proxy"),
    "dry_permafrost_supported": (
        "permafrost_potential, precipitation_mm_yr, waterlogging_months, ground ice",
        ">= 0.67, P < 150 mm, no waterlogging, not ice-rich",
        "proxy",
    ),
    "snowpatch_supported": (
        "cryo_snow_months, cryo_snow_max_mm, perennial snow, warmest_month_c",
        "7-11 snow months, snow pack >= 50 mm w.e., melts out, warm > 0",
        "proxy",
    ),
    "wind_scoured_supported": (
        "wind speed, cryo_snow_max_mm, frost months",
        "wind >= 5 m/s, snow pack < 30 mm w.e., >= 6 frost months (no drift model)",
        "proxy",
    ),
    "firn_accumulation": (
        "cryo_annual_balance_mm, cryo_firn_swe_mm",
        "> 0 and firn >= 100 mm",
        "derived",
    ),
    "crevasse_supported": (
        "earth ice_velocity_m_yr, slope_deg",
        ">= 100 m/yr or slope >= 8 deg",
        "proxy",
    ),
    "ice_margin_mosaic_supported": (
        "glacier_fraction, ice ring, till / rocky fraction",
        "hex ice 0.5-0.95, ring < 0.9, till or rock supply",
        "derived",
    ),
}


def _tri(true_mask, false_mask=None, shape=None):
    """int8 tri-state: true where ``true_mask``, false where ``false_mask`` (default: the
    complement), unknown elsewhere."""
    tm = np.asarray(true_mask, dtype=bool)
    out = np.full(tm.shape if shape is None else shape, U, dtype=np.int8)
    if false_mask is None:
        out[:] = F
    else:
        out[np.asarray(false_mask, dtype=bool)] = F
    out[tm] = T
    return out


def neighbours(width: int, height: int, wrap_x: bool = False) -> np.ndarray:
    """(n, 6) neighbour flat indices of a flat-top odd-q grid (-1 outside); ``wrap_x`` closes
    the east-west seam of a whole planet (an even width keeps the odd-q parity)."""
    col, row = np.meshgrid(np.arange(width), np.arange(height))
    col, row = col.ravel(), row.ravel()
    odd = (col % 2) == 1
    out = np.full((width * height, 6), -1, dtype=np.int64)
    dirs_even = ((1, -1), (1, 0), (0, 1), (-1, 0), (-1, -1), (0, -1))
    dirs_odd = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (0, -1))
    for k in range(6):
        dc = np.where(odd, dirs_odd[k][0], dirs_even[k][0])
        dr = np.where(odd, dirs_odd[k][1], dirs_even[k][1])
        c2, r2 = col + dc, row + dr
        if wrap_x and width % 2 == 0:
            c2 = c2 % width
        ok = (c2 >= 0) & (c2 < width) & (r2 >= 0) & (r2 < height)
        out[ok, k] = r2[ok] * width + c2[ok]
    return out


def ring_mean(values: np.ndarray, nb: np.ndarray) -> np.ndarray:
    """Mean of a hex field over the hex and its existing neighbours."""
    v = np.nan_to_num(values.astype(np.float64))
    s = v.copy()
    n = np.ones_like(v)
    for k in range(6):
        j = nb[:, k]
        ok = j >= 0
        s[ok] += v[j[ok]]
        n[ok] += 1
    return s / n


# -- inputs ---------------------------------------------------------------------------------
def gather(project) -> dict:
    """The (U,) unit and (N,) hex inputs; missing owners give NaN / unknown, never zeros."""
    b = project.biomes
    if b is None:
        raise LookupError("no 5.0 biome units: sub-biomes need the biome stage")
    lay = project.layout
    n = lay.width * lay.height
    Uu = b.units
    h = Uu["unit_hex"].astype(np.int64)

    # hex fields in float32 / int32: they are thresholded, never integrated, and every one
    # is gathered to the units (U ~ 0.9 M on a 1000x800 world), so the width is the memory
    def hexl(name, dtype=np.float32, fill=np.nan):
        try:
            a = np.asarray(project.layer(name)).ravel()
            return a.astype(dtype) if dtype is not None else a
        except Exception:  # noqa: BLE001 - an absent owner stays unknown
            return np.full(n, fill, dtype=dtype if dtype is not None else np.float64)

    def owner(obj, name, dtype=np.float32, fill=np.nan):
        lay_ = getattr(obj, "layers", None) if obj is not None else None
        if lay_ is not None and name in lay_:
            return np.asarray(lay_[name]).ravel().astype(dtype)
        return np.full(n, fill, dtype=dtype)

    volc = getattr(project, "volcanism", None)
    earth = getattr(project, "earth", None)
    c = {
        "n_hex": n,
        "hex_area_m2": float(
            (lay.hex_area_km2() if callable(lay.hex_area_km2) else lay.hex_area_km2) * 1e6
        ),
        "spacing_m": float(lay.spacing_km) * 1000.0,
        "h": h,
        "w": Uu["unit_weight_hex"].astype(np.float64),
        "type": Uu["unit_surface_type"].astype(np.int64),
        "biome": Uu["biome"].astype(np.int64),
        "veg": Uu["vegetation_fraction"].astype(np.float64),
        "pft": np.asarray(Uu["pft_cover"], dtype=np.float32),
        "cover": np.asarray(Uu["cover_fractions"], dtype=np.float32),
        "snow_months_u": Uu["cryo_snow_months"].astype(np.float64),
        "melt_u": Uu["cryo_annual_melt_mm"].astype(np.float64),
        "balance_u": Uu["cryo_annual_balance_mm"].astype(np.float64),
        "firn_u": Uu["cryo_firn_swe_mm"].astype(np.float64),
        "snowfall_u": Uu["cryo_annual_snowfall_mm"].astype(np.float64),
        "z_u": Uu["z_m"].astype(np.float64),
    }
    for name in (
        "coarse_fragment_frac",
        "soil_depth_m",
        "terrain_rocky_fraction",
        "permafrost_potential",
        "frost_number",
        "waterlogging_months",
        "warmest_month_c",
        "temperature_mean_c",
        "precipitation_mm_yr",
        "slope_deg",
        "glacier_fraction",
        "perennial_snow_fraction",
        "coastal_marine_influence",
        "topo_lake_fraction",
        "groundwater_recharge_annual_mm",
        "wind_exposure_mean",
        "discharge_m3_s",
        "latitude_deg",
        "marine_productivity_potential",
        "elevation_m",
    ):
        c[name] = hexl(name)
    for name in (
        "parent_material_class",
        "soil_present",
        "soil_salinity_proxy",
        "endorheic_mask",
        "lgm_ice_mask",
        "river_mask",
        "coast_type",
        "lake_id",
        "ice_form",
        "ice_initial_condition",
        "flow_receiver",
    ):
        c[name] = hexl(name, dtype=np.int32, fill=-1)
    c["sea_level_m"] = float(project.current_sea_level_m or 0.0)
    c["snow_max_u"] = (
        Uu["cryo_snow_max_mm"].astype(np.float64)
        if "cryo_snow_max_mm" in Uu
        else np.full(h.size, np.nan)
    )
    c["wind_speed_ms"] = _wind_speed(earth, n)
    c["ice_velocity_m_yr"] = owner(earth, "ice_velocity_m_yr")
    c["sand_thickness_m"] = owner(earth, "sand_thickness_m")
    c["glacial_erosion_mm_yr"] = owner(earth, "glacial_erosion_mm_yr")
    c["hydrothermal_kind"] = owner(volc, "hydrothermal_kind", np.int32, 0)
    c["geothermal_heat_mw"] = owner(volc, "geothermal_heat_mw", fill=0.0)
    c["degassing"] = owner(volc, "degassing_stress_fraction", fill=0.0)
    c["tephra"] = owner(volc, "tephra_load_kg_m2", fill=0.0)
    c["has_volcanism"] = volc is not None
    c["has_earth"] = earth is not None
    tm = getattr(getattr(project, "env", None), "monthly", {}) or {}
    t_m = tm.get("temperature_monthly_c")
    if t_m is not None:
        t_m = np.asarray(t_m, dtype=np.float64).reshape(12, -1)
        c["freeze_thaw_months"] = ((t_m > -10.0) & (t_m < 5.0)).sum(axis=0).astype(np.float64)
        c["frost_months"] = (t_m < 0.0).sum(axis=0).astype(np.float64)
    else:
        c["freeze_thaw_months"] = np.full(n, np.nan)
        c["frost_months"] = np.full(n, np.nan)
    return c


def _wind_speed(earth, n: int) -> np.ndarray:
    """Annual mean 10 m wind speed (m/s) of the 5.3 seasonal winds; NaN without the owner."""
    lay = getattr(earth, "layers", None) if earth is not None else None
    if not lay or "wind_surface_u_seasonal_ms" not in lay:
        return np.full(n, np.nan, dtype=np.float32)
    u = np.asarray(lay["wind_surface_u_seasonal_ms"], dtype=np.float32).reshape(-1, n)
    v = np.asarray(lay["wind_surface_v_seasonal_ms"], dtype=np.float32).reshape(-1, n)
    return np.sqrt(u * u + v * v).mean(axis=0)


# -- predicates ---------------------------------------------------------------------------------
def realms(c) -> np.ndarray:
    cov = c["cover"]
    ci = {k: i for i, k in enumerate(COVER_CLASSES)}
    ice = cov[ci["glacier_ice"]] + cov[ci["firn"]] + cov[ci["snow_perennial"]]
    r = np.full(c["h"].size, REALM_CODE["ice_free_land"], dtype=np.uint8)
    r[c["type"] == 1] = REALM_CODE["inland_water"]
    r[c["type"] == 2] = REALM_CODE["marine_water"]
    r[(c["type"] == 0) & (ice >= 0.5)] = REALM_CODE["grounded_ice"]
    shelf = c["biome"] == BI.get("marine_ice_shelf_floating", -99)
    r[shelf] = REALM_CODE["floating_ice_shelf"]
    return r


class _UnitView(dict):
    """Hex fields gathered to the units on first use only (a dict of all of them would
    hold every hex field once more per unit)."""

    def __init__(self, c):
        super().__init__()
        self._c = c

    def __missing__(self, key):
        v = self._c[key]
        if not (isinstance(v, np.ndarray) and v.shape == (self._c["n_hex"],)):
            raise KeyError(key)
        out = v[self._c["h"]]
        self[key] = out
        return out


def predicates(c, realm) -> tuple[dict, dict]:
    """All registry predicates as (U,) int8 tri-state arrays, plus helper fields."""
    from ..stages.environment import PM

    h = c["h"]
    H = _UnitView(c)
    ci = {k: i for i, k in enumerate(COVER_CLASSES)}
    cov = c["cover"]
    icefree = np.maximum(
        1.0 - cov[ci["glacier_ice"]] - cov[ci["firn"]] - cov[ci["snow_perennial"]]
        - cov[ci["open_water"]],
        1e-6,
    )  # fmt: skip
    rock = cov[ci["rock"]] / icefree
    sand = cov[ci["sand"]] / icefree
    salt = cov[ci["salt"]] / icefree
    bare = cov[ci["bare_soil"]] / icefree
    from ..biomes import pft as P

    pi = P.PFT_INDEX
    pc = c["pft"]
    moss = pc[pi["MOSS_LICHEN"]]
    total = pc.sum(axis=0)
    vascular = total - moss
    cold_plants = pc[pi["SHRUB_DWARF_COLD"]] + pc[pi["SEDGE_RUSH"]] + pc[pi["FORB_ALPINE"]] + moss
    land = realm == REALM_CODE["ice_free_land"]
    ice = realm == REALM_CODE["grounded_ice"]
    pm = H["parent_material_class"]

    def pm_in(names):
        return np.isin(pm, [PM[k] for k in names])

    nb = c["_nb"]
    ice_ring = ring_mean(c["glacier_fraction"], nb)[h]
    snow_ring = ring_mean(np.nan_to_num(c["perennial_snow_fraction"]), nb)[h]
    veg_hex = np.zeros(c["n_hex"])
    np.add.at(veg_hex, h, c["veg"] * c["w"])
    veg_ring = ring_mean(veg_hex, nb)[h]
    warm = H["warmest_month_c"]
    p_yr = H["precipitation_mm_yr"]
    river = H["river_mask"] > 0
    wlog = H["waterlogging_months"]
    slope = H["slope_deg"]
    hk = H["hydrothermal_kind"]
    heat = np.nan_to_num(H["geothermal_heat_mw"])
    degas = np.nan_to_num(H["degassing"])
    surf_src = np.isin(hk, [HK_HOT_SPRING, HK_SUBGLACIAL])
    wet_months_known = np.isfinite(wlog)
    soil_depth = H["soil_depth_m"]
    no_soil = H["soil_present"] == 0
    known = np.isfinite

    p: dict = {}
    p["sparse_cover"] = _tri(c["veg"] < SPARSE_COVER)
    p["sparse_vascular_cover"] = _tri(vascular < SPARSE_VASCULAR)
    p["cryptogam_occupied"] = _tri(moss >= OCCUPIED_MIN)
    p["moss_occupied"] = p["cryptogam_occupied"]
    p["cold_plant_occupied"] = _tri(cold_plants >= OCCUPIED_MIN)
    p["plant_or_cryptogam_occupied"] = _tri(total >= OCCUPIED_MIN)
    p["vascular_occupied"] = _tri(vascular >= 0.05)
    p["wetland_occupied"] = _tri(pc[pi["SEDGE_RUSH"]] >= 0.05)
    p["life_disabled"] = np.full(h.size, F, dtype=np.int8)
    p["microbial_occupied"] = np.full(h.size, T, dtype=np.int8)

    p["bedrock_exposed"] = _tri(rock >= SUBSTRATE_DOMINANCE)
    p["thin_or_absent_soil"] = _tri(
        no_soil | (soil_depth < 0.3), known(soil_depth) & (soil_depth >= 0.3) & ~no_soil
    )
    coarse = H["coarse_fragment_frac"]
    blocky_pm = pm_in(list(FROST_SUSCEPTIBILITY))
    p["angular_block_cover"] = _tri(
        (coarse >= 0.35) & (H["terrain_rocky_fraction"] >= 0.3) & blocky_pm,
        (coarse < 0.2) | ~blocky_pm,
    )
    sus = np.zeros(h.size)
    for k, v in FROST_SUSCEPTIBILITY.items():
        sus[pm == PM[k]] = v
    ftm = H["freeze_thaw_months"]
    fwi = sus * np.clip(ftm / 6.0, 0, 1) * np.clip(p_yr / 400.0, 0, 1) * (~ice)
    fwi_known = known(ftm) & known(p_yr)
    p["blockfield_genesis_supported"] = _tri(
        fwi_known & (fwi >= FWI_TRUE), fwi_known & (fwi < FWI_FALSE)
    )
    # residual frost-shattered regolith: coarse debris weathered in place on bedrock (a real
    # substrate with a cause - frost weathering - not sediment invented from the climate)
    perma = np.nan_to_num(H["permafrost_potential"])
    # 2.1: in a cold hyper-arid desert the regolith is shattered by thermal and salt
    # weathering rather than by wet frost (dry valleys): the same coarse regolith, a cause
    dry_weathering = (perma >= 0.5) & known(p_yr) & (p_yr < DRY_P_MM)
    residual = (
        pm_in(BEDROCK_PM)
        & (coarse >= 0.35)
        & (rock < SUBSTRATE_DOMINANCE)
        & ((fwi_known & (fwi >= FWI_FALSE)) | dry_weathering)
    )
    p["gravel_cover"] = _tri(
        (pm_in(COARSE_PM) & (coarse >= 0.2)) | residual,
        pm_in(("aeolian_sand", "loess", "marine_lacustrine")) | (pm_in(BEDROCK_PM) & ~residual),
    )
    p["sediment_origin_supported"] = _tri(
        pm_in(SEDIMENT_PM) | residual, pm_in(BEDROCK_PM) & ~residual
    )
    sand_m = H["sand_thickness_m"]
    p["sand_cover"] = _tri(
        (np.nan_to_num(sand_m) > 0.5) | (sand >= 0.3) | (pm == PM["aeolian_sand"]),
        None,
    )
    endor = H["endorheic_mask"] > 0
    saline = H["soil_salinity_proxy"] > 0
    p["salt_crust_present"] = _tri((salt >= 0.2) | (endor & saline & (slope < 2.0)))
    p["salt_source_supported"] = _tri(
        (endor & saline) | (salt > 0.0),
        ~endor & ~saline & (np.nan_to_num(H["coastal_marine_influence"]) < 0.2),
    )
    p["till_present"] = _tri(pm == PM["glacial_till"])
    p["glacial_history_supported"] = _tri(
        (H["lgm_ice_mask"] > 0)
        | (np.nan_to_num(H["glacier_fraction"]) > 0.0)
        | (H["ice_initial_condition"] > 0)
        | (np.nan_to_num(H["glacial_erosion_mm_yr"]) > 0.0)
    )
    frost = np.maximum(np.nan_to_num(H["frost_number"]), np.nan_to_num(H["permafrost_potential"]))
    p["patterned_ground_supported"] = _tri(
        (frost >= 0.5) & (slope < 10.0) & ~p_bool(p["bedrock_exposed"]) & ~no_soil,
        (frost < 0.3) | (slope >= 20.0) | no_soil,
    )
    p["ice_rich_ground"] = _tri(
        (perma >= 0.67) & pm_in(FINE_PM) & ((wlog >= 1) | (p_yr >= 200)), perma < 0.33
    )
    p["thaw_history_supported"] = np.full(h.size, U, dtype=np.int8)
    p["actual_water_mosaic"] = _tri(
        (np.nan_to_num(H["topo_lake_fraction"]) >= 0.05) | (H["lake_id"] >= 0) | (wlog >= 4)
    )
    p["ice_free_anchor"] = _tri(land)
    p["relative_refuge_supported"] = _tri(
        land & ((ice_ring >= 0.4) | ((c["veg"] >= 0.15) & (veg_ring < 0.05)))
    )
    melt_hex = np.zeros(c["n_hex"])
    np.add.at(melt_hex, h, np.nan_to_num(c["melt_u"]) * c["w"])
    p["meltwater_supply"] = _tri(
        ((ice_ring + snow_ring) >= 0.02) & (melt_hex[h] > 0.0),
        ((ice_ring + snow_ring) < 0.005) & (np.nan_to_num(c["snow_months_u"]) < 3),
    )
    p["wet_stable_bank"] = _tri(
        (river | (wlog >= 1)) & (slope < 15.0), (slope >= 25.0) | (~river & (wlog == 0))
    )
    p["photic_active_window"] = _tri(warm > 0.0, known(warm) & (warm <= 0.0))
    sm = c["snow_months_u"]
    p["post_melt_active_window"] = _tri((sm <= 10.0) & (warm > 2.0), (sm >= 11.5) | (warm <= 0))
    p["late_snow_edge"] = _tri(
        (sm >= 8.0) & (cov[ci["snow_perennial"]] < 0.5),
        (sm < 6.0) | (cov[ci["snow_perennial"]] >= 0.5),
    )
    coast = (H["coast_type"] > 0) | (np.nan_to_num(H["coastal_marine_influence"]) >= 0.3)
    p["coastal_context"] = _tri(coast)
    p["seabird_colony_occupied"] = np.full(h.size, U, dtype=np.int8)
    mp = c["marine_productivity_potential"]
    mp_ring = np.full(c["n_hex"], np.nan)
    if np.isfinite(mp).any():
        mp_ring = ring_mean(np.nan_to_num(mp), nb)
    p["marine_food_supported"] = _tri(
        coast & (mp_ring[h] >= 0.3), ~coast | (np.nan_to_num(mp_ring[h]) < 0.1)
    )
    p["nutrient_transfer_supported"] = np.full(h.size, U, dtype=np.int8)

    # ice surfaces
    bal = c["balance_u"]
    form = H["ice_form"]
    p["glacier_present"] = _tri(ice)
    rocky = np.nan_to_num(H["terrain_rocky_fraction"])
    # a debris mantle needs ablation and a rock supply: the rock walls of a valley glacier,
    # or the rocky margin of an ice cap / sheet where moraine and nunatak debris melt out
    mountain_debris = (form == 1) & ((rocky >= 0.3) | (slope >= 15.0))
    margin_debris = np.isin(form, (2, 3)) & (rocky >= 0.3) & (ice_ring < 0.95)
    p["debris_on_ice"] = _tri(
        ice & (bal < 0) & (mountain_debris | margin_debris),
        ~ice | ((form == 3) & (rocky < 0.1)),
    )
    p["persistent_exposed_ice"] = _tri(ice & (bal < 0) & (c["firn_u"] < 100.0), ~ice | (bal > 0))
    p["ablation_or_wind_exposure"] = _tri(
        ice & ((bal < 0) | (np.nan_to_num(H["wind_exposure_mean"]) >= 0.7)), ~ice
    )
    hex_ice = np.nan_to_num(H["glacier_fraction"])
    p["dark_particles_on_ice"] = _tri(
        ice & (((1.0 - hex_ice) >= 0.1) | (np.nan_to_num(H["tephra"]) > 0.0)),
        ~ice | ((hex_ice >= 0.98) & (ice_ring >= 0.95)),
    )
    p["liquid_meltwater"] = _tri(np.nan_to_num(c["melt_u"]) > 10.0)
    nunatak = c["biome"] == BI["barren_nunatak"]
    p["rock_emerges_from_grounded_ice"] = _tri(
        nunatak | (land & (ice_ring >= 0.7) & ((rocky > 0.4) | (rock > 0.5))),
        ~land | (ice_ring < 0.3),
    )
    p["subglacial_heat_supported"] = _tri(
        (hk == HK_SUBGLACIAL) | ((heat > 0) & (hex_ice >= 0.5)), (heat <= 0)
    )
    p["basal_melt_or_margin_anomaly_supported"] = _tri(
        hk == HK_SUBGLACIAL, (heat <= 0) | (hk != HK_SUBGLACIAL) & (hex_ice < 0.5)
    )

    # geothermal (a surface field of 5.1; a deep reservoir alone never makes a surface class)
    p["surface_thermal_source"] = _tri(surf_src)
    p["warm_ground_supported"] = _tri(surf_src & (heat > 0), heat <= 0)
    p["fumarole_present"] = _tri(surf_src & (degas > 0), ~surf_src)
    p["sulfur_deposit_or_sulfataric_evidence"] = _tri(surf_src & (degas > 0), ~surf_src)
    p["hydrothermal_alteration_supported"] = _tri(surf_src, ~surf_src)
    p["acidic_substrate_supported"] = _tri(surf_src & (degas > 0), ~surf_src)
    p["moisture_supported"] = _tri(
        (p_yr >= 300) | (wlog >= 1) | river, known(p_yr) & (p_yr < 150) & ~river & (wlog == 0)
    )
    chem = chemistry_regime(surf_src, degas, p_yr)
    p["suitable_chemistry"] = _tri(chem == 1, (chem == 2) | ~surf_src)
    p["root_zone_thermal_suitable"] = _tri(
        surf_src & (warm + physics.DT_WARM_K >= 5.0), ~surf_src | (warm + physics.DT_WARM_K < 5.0)
    )
    p["aerial_thermal_suitable"] = _tri(warm >= 5.0, known(warm) & (warm < 0.0))
    gw = H["groundwater_recharge_annual_mm"]
    p["groundwater_supply"] = _tri((np.nan_to_num(gw) >= 50) | (wlog >= 2))
    p["saturated_ground"] = _tri(wlog >= 3, wet_months_known & (wlog == 0))
    hot = hk == HK_HOT_SPRING
    p["actual_water_body"] = _tri(hot & (p_yr >= 300), ~hot)
    p["hot_water_supported"] = _tri(hot)
    p["water_supply"] = _tri((p_yr >= 300) | river)
    fr = H["flow_receiver"]
    outflow = river | ((np.nan_to_num(H["discharge_m3_s"]) > 0) & (fr >= 0) & (fr != h))
    p["connected_outflow"] = _tri(outflow)
    p["temperature_gradient_supported"] = _tri(surf_src & outflow, ~surf_src | ~outflow)
    p["liquid_water_or_film"] = p["water_supply"]
    p["microbial_thermal_chemistry_suitable"] = _tri(surf_src & (chem > 0), ~surf_src)
    p["microbial_energy_supported"] = _tri((warm > 0) | (degas > 0))
    p["thermal_habitat_occupied"] = _tri(surf_src)
    p["geyser_or_hydrothermal_mudpot_present"] = _tri(np.zeros(h.size, bool), ~surf_src)
    p["hydrothermal_supply_supported"] = _tri(hot & (p_yr >= 300), ~hot)
    p["actual_mineral_terraces"] = _tri(np.zeros(h.size, bool), ~surf_src)
    p["precipitation_history_supported"] = _tri(np.zeros(h.size, bool), ~surf_src)
    p["sedimentary_basin_supported"] = _tri(
        (endor | pm_in(SEDIMENT_PM)) & land, pm_in(BEDROCK_PM) & ~endor
    )
    p["talus_supported"] = _tri(
        ((slope >= 25.0) & (rocky >= 0.4)) | (pm == PM["colluvium"]), (slope < 10.0) & (rocky < 0.2)
    )
    _facies(p, c, H, h, pm_in, coarse, rock, slope, p_yr, wlog, river, perma, ice_ring, ice, land)
    if not c["has_volcanism"]:
        # no volcanism owner: every thermal predicate is unknown, never false
        for k in GEO_PREDICATES:
            p[k] = np.full(h.size, U, dtype=np.int8)
    for k in R.load()["predicates"]:
        p.setdefault(k, np.full(h.size, U, dtype=np.int8))
    aux = {
        "rock": rock,
        "sand": sand,
        "salt": salt,
        "bare": bare,
        "fwi": np.where(fwi_known, fwi, np.nan),
        "ice_ring": ice_ring,
        "chemistry": chem,
        "ice_wedge": (perma >= 0.67) & pm_in(FINE_PM),
    }
    return p, aux


def _facies(p, c, H, h, pm_in, coarse, rock, slope, p_yr, wlog, river, perma, ice_ring, ice, land):
    """2.1 cryolandscape facies and modifiers: a proxy substrate chain over existing owners
    (geology -> regolith and sediment -> climate / snow / water -> permafrost and history).
    Unknown inputs stay unknown; nothing here is random or a quota."""
    from ..stages.environment import PM

    known = np.isfinite
    pm = H["parent_material_class"]
    wind = c["wind_speed_ms"][h]
    wind_k = known(wind)
    p["wind_strong"] = _tri(wind >= WIND_STRONG_MS, wind_k & (wind < WIND_WEAK_MS))
    windy = p_bool(p["wind_strong"])
    glacial = p_bool(p["glacial_history_supported"])
    coarse_ok = (coarse >= 0.2) & (pm_in(BEDROCK_PM) | pm_in(COARSE_PM))
    p["deflation_pavement_supported"] = _tri(
        coarse_ok & windy & (p_yr < 250.0) & (slope < 10.0) & ~river,
        (wind_k & (wind < WIND_WEAK_MS)) | (known(p_yr) & (p_yr >= 400.0)) | (coarse < 0.1),
    )
    # meltwater below today's ice or below the former (paleo) ice margin
    melt_route = river & (
        (ice_ring > 0.0) | (H["lgm_ice_mask"] > 0) | (H["ice_initial_condition"] > 0)
    )
    loose = pm_in(("alluvium", "glacial_till"))
    p["outwash_supported"] = _tri(
        glacial & melt_route & loose & (slope < 3.0),
        ~river | (slope >= 6.0) | (p["glacial_history_supported"] == F),
    )
    p["alluvial_gravel_supported"] = _tri(
        river & pm_in(("alluvium", "colluvium")) & (slope < 3.0) & ~glacial,
        ~river | (slope >= 6.0) | glacial,
    )
    lake_ring = ring_mean((c["lake_id"] >= 0).astype(np.float32), c["_nb"])[h] > 0.0
    lake_bed = (pm == PM["marine_lacustrine"]) | lake_ring | (H["endorheic_mask"] > 0)
    p["lacustrine_sediment_supported"] = _tri(
        lake_bed & (slope < 2.0) & ~pm_in(BEDROCK_PM)
        | ((pm == PM["marine_lacustrine"]) & (slope < 2.0)),
        (~lake_bed & pm_in(BEDROCK_PM)) | (slope >= 5.0),
    )
    fine_pm = pm_in(("loess", "weathered_volcanic", "marine_lacustrine"))
    overbank = (pm == PM["alluvium"]) & ~river
    fine_bedrock = (pm == PM["sedimentary_bedrock"]) & (np.nan_to_num(H["soil_depth_m"]) >= 0.3)
    p["fine_regolith_supported"] = _tri(
        (fine_pm | overbank | fine_bedrock) & (coarse < 0.3) & (rock < SUBSTRATE_DOMINANCE),
        (coarse >= 0.35) | (rock >= SUBSTRATE_DOMINANCE) | pm_in(("aeolian_sand", "glacial_till")),
    )
    frosty = (perma >= 0.5) | p_bool(p["blockfield_genesis_supported"])
    # a hex-mean slope of a few degrees already means steep valley sides in a 25-75 km hex;
    # colluvium of gentle ground (> 25 m/km) alone is not a talus apron
    steep = (slope >= 25.0) & (np.nan_to_num(H["terrain_rocky_fraction"]) >= 0.4)
    colluvial = (pm == PM["colluvium"]) & (slope >= TALUS_COLLUVIUM_DEG)
    p["polar_talus_supported"] = _tri(
        (steep | colluvial) & frosty, (slope < 3.0) | (perma < 0.2) | (p["talus_supported"] == F)
    )
    p["dry_permafrost_supported"] = _tri(
        (perma >= 0.67) & (p_yr < DRY_P_MM) & (np.nan_to_num(wlog) == 0)
        & ~p_bool(p["ice_rich_ground"]),
        (perma < 0.33) | (known(p_yr) & (p_yr >= 300.0)) | (wlog >= 2),
    )  # fmt: skip
    sm = c["snow_months_u"]
    smax = c["snow_max_u"]
    warm = H["warmest_month_c"]
    perennial = np.nan_to_num(H["perennial_snow_fraction"]) >= 0.5
    p["snowpatch_supported"] = _tri(
        land & (sm >= 7.0) & (sm <= 11.0) & (smax >= 50.0) & (warm > 0.0) & ~perennial,
        ~land | (sm < 5.0) | perennial | (known(smax) & (smax < 20.0)),
    )
    fm = H["frost_months"]
    p["wind_scoured_supported"] = _tri(
        land & windy & known(smax) & (smax < 30.0) & (fm >= 6.0),
        ~land | (wind_k & (wind < WIND_WEAK_MS)) | (smax >= 80.0) | (fm < 3.0),
    )
    bal = c["balance_u"]
    p["firn_accumulation"] = _tri(ice & (bal > 0.0) & (c["firn_u"] >= 100.0), ~ice | (bal <= 0.0))
    vel = H["ice_velocity_m_yr"]
    p["crevasse_supported"] = _tri(
        ice & ((np.nan_to_num(vel) >= 100.0) | (slope >= 8.0)),
        ~ice | (known(vel) & (vel < 30.0) & (slope < 3.0)),
    )
    hex_ice = np.nan_to_num(H["glacier_fraction"])
    supply = p_bool(p["till_present"]) | (np.nan_to_num(H["terrain_rocky_fraction"]) >= 0.3)
    p["ice_margin_mosaic_supported"] = _tri(
        ice & (hex_ice >= 0.5) & (hex_ice < 0.95) & (ice_ring < 0.9) & supply,
        ~ice | (hex_ice >= 0.98) | (ice_ring >= 0.95),
    )


def p_bool(x):
    return np.asarray(x) == T


def chemistry_regime(surf_src, degas, p_yr) -> np.ndarray:
    """[proxy] 0 unknown, 1 near-neutral chloride (hot water, no open degassing, wet),
    2 acid-sulfate (steam-heated, degassing vent). Not a pH; never a number."""
    out = np.zeros(np.shape(surf_src), dtype=np.int8)
    out[surf_src & (degas > 0)] = 2
    out[surf_src & (degas <= 0) & (np.nan_to_num(p_yr) >= 300)] = 1
    return out


def parent_gates(c, realm) -> dict:
    h = c["h"]
    warm = c["warmest_month_c"][h]
    z = np.nan_to_num(c["z_u"]) - c["sea_level_m"]
    # sea-level equivalent warmest month: cold because of latitude (polar) or of height
    # (alpine) - polar marking is never applied only because a hex is high
    warm_sl = warm + LAPSE_K_PER_M * np.maximum(z, 0.0)
    fam = np.array(
        [BIOMES[int(k)].family if 0 <= k < len(BIOMES) else "" for k in range(len(BIOMES))]
    )
    bfam = fam[np.clip(c["biome"], 0, len(BIOMES) - 1)]
    polar_clim = (warm < 10.0) & (warm_sl < 10.0)
    land = realm == REALM_CODE["ice_free_land"]
    is_ice = realm == REALM_CODE["grounded_ice"]
    alpine_biomes = np.isin(
        c["biome"], [BI[k] for k in ("tundra_alpine", "scree_alpine_sparse", "steppe_alpine")]
    )
    polar_env = (land | is_ice | (realm == REALM_CODE["inland_water"])) & (
        (np.isin(bfam, ["polar", "tundra", "ice"]) & ~alpine_biomes) | polar_clim
    )
    alpine = (warm < 10.0) & ~polar_clim
    known = np.isfinite(warm)
    g = {
        "polar_barren": _tri(np.isin(c["biome"], [BI[k] for k in POLAR_BARREN]) & land),
        "polar_environment": _tri(polar_env, known & ~polar_env),
        "continental_cold_desert": _tri(np.isin(c["biome"], [BI[k] for k in CONT_COLD]) & land),
        "alpine_cold_barren": _tri(np.isin(c["biome"], [BI[k] for k in ALPINE_COLD]) & land),
        "cold_environment": _tri(
            polar_env | alpine | is_ice, known & ~(polar_env | alpine | is_ice)
        ),
        "any": np.full(h.size, T, dtype=np.int8),
    }
    # 2.1 facies: any ice-free sparse cold barren parent (polar, continental, alpine)
    cold_barren = np.isin(c["biome"], [BI[k] for k in POLAR_BARREN + CONT_COLD + ALPINE_COLD])
    g["cold_barren"] = _tri(cold_barren & land)
    return g


# -- classification -------------------------------------------------------------------------------
#: 2.1 genetic facies, most specific confirmed genesis first (outwash vs river vs till, then
#: lake beds, then slope / deflation): a patch has one genesis, never two areas (§4.2)
GENETIC_ORDER = (
    "POLAR_OUTWASH_PLAIN",
    "POLAR_ALLUVIAL_GRAVEL",
    "POLAR_LACUSTRINE_SILT",
    "POLAR_MORAINE_DESERT",
    "POLAR_TALUS_DESERT",
    "POLAR_DEFLATION_PAVEMENT",
)
#: texture classes (6.1.5), ranked by the substrate fraction that supports them; ties go to
#: the earlier (more specific) class
SURFACE_ORDER = (
    ("POLAR_SALT_DESERT", "salt"),
    ("POLAR_SAND_DESERT", "sand"),
    ("POLAR_BLOCKFIELD", "rock"),
    ("POLAR_BEDROCK_DESERT", "rock"),
    ("POLAR_GRAVEL_DESERT", "bare"),
    ("POLAR_SILT_CLAY_BARREN", "bare"),
    ("COLD_CONTINENTAL_BASIN_BARREN", None),
    ("ALPINE_COLD_TALUS_DESERT", None),
)
#: modifiers of a surface (overlap the substrate, never an extra area)
MODIFIERS = ("POLAR_WIND_SCOURED", "POLAR_SNOWPATCH_MOSAIC", "POLAR_DRY_PERMAFROST")
#: regional habitats that take a unit's whole area (exclusive habitat partition)
REGIONAL_HABITATS = ("POLAR_CRYPTOGAM_BARREN",)


def classify(project) -> dict:
    c = gather(project)
    lay = project.layout
    c["_nb"] = neighbours(lay.width, lay.height)
    return classify_inputs(c)


def classify_inputs(c: dict) -> dict:
    """The classification of gathered inputs ``c`` (``gather`` output plus ``_nb``) - the
    entry point of the physical test fixtures, which build ``c`` from input quantities."""
    reg = R.load()
    realm = realms(c)
    preds, aux = predicates(c, realm)
    gates = parent_gates(c, realm)
    rows = reg["types"]
    nU = c["h"].size
    status = np.zeros((len(rows), nU), dtype=np.int8)
    reason = np.zeros((len(rows), nU), dtype=np.int8)
    potential = np.zeros((len(rows), nU), dtype=bool)
    for i, row in enumerate(rows):
        realm_ok = _tri(np.isin(realm, [REALM_CODE[r] for r in row["realm_any"]]))
        st, rs = R.evaluate(row, preds, realm_ok, gates[row["parent_gate"]])
        status[i], reason[i] = st, rs
        occ = [k for k in row["required_all"] if k in OCCUPANCY]
        if occ:
            phys = {k: v for k, v in preds.items() if k not in occ}
            phys.update({k: np.full(nU, T, np.int8) for k in occ})
            st2, _ = R.evaluate(row, phys, realm_ok, gates[row["parent_gate"]])
            potential[i] = (st2 == R.ELIGIBLE) & (st != R.ELIGIBLE)
    code = {r["id"]: i for i, r in enumerate(rows)}
    elig = status == R.ELIGIBLE
    # exclusive surface class per unit (substrate-ranked, ties to the more specific class)
    surface = np.zeros(nU, dtype=np.uint8)
    best = np.full(nU, -1.0)
    for tid, sub in SURFACE_ORDER:
        i = code[tid]
        frac = aux[sub] if sub else np.full(nU, 0.5)
        take = elig[i] & (frac > best + 1e-9)
        surface[take] = i + 1
        best[take] = frac[take]
    # a confirmed genesis is more specific than a texture of the same patch (§4.2)
    for tid in reversed(GENETIC_ORDER):
        i = code[tid]
        surface[elig[i]] = i + 1
    habitat = np.zeros(nU, dtype=np.uint8)
    for tid in REGIONAL_HABITATS:
        i = code[tid]
        habitat[elig[i] & (habitat == 0)] = i + 1
    area_u = c["w"] * c["hex_area_m2"]
    return {
        "c": c,
        "realm": realm,
        "preds": preds,
        "gates": gates,
        "aux": aux,
        "status": status,
        "reason": reason,
        "potential": potential,
        "surface": surface,
        "habitat": habitat,
        "area_u": area_u,
        "code": code,
        "rows": rows,
    }
