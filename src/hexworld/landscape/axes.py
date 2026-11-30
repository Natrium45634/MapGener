"""Supports, domains and normalized diagnostic axes (TZ 6.1 §§1-6, contracts C01-C21).

**Supports.** The surface view uses the joint statistical terrain units of 4.7 (one record
per TU: area, surface type, slope, monthly climate) aligned 1:1 with the 5.0 biome units,
plus one whole-hex marine unit for every sea hex without TUs. They are *statistical*
supports: they carry an exact area and joint attributes, never a position inside the hex
(T14). The seafloor view has one support per marine hex (its projected footprint), the
shoreline view one per wet/dry shared hex edge.

**Domains** (disjoint, area closing per hex, T08): land (dry TUs, incl. dry land below sea
level and grounded ice), inland water (lake TUs), estuary water (the sea part of a hex that a
6.1.2 estuary mouth enters), marine water (other sea), unknown.

**Axes** carry codes of the catalogue (0 unknown, 1 not applicable, 2+ value). Every token
comes from an owner field with a stated method; where the owner has no evidence the code
stays unknown (karst, canyons, thermokarst, outwash, marine terraces, fronts), never "no".
"""

from __future__ import annotations

import math
import warnings

import numpy as np
from scipy.signal import fftconvolve

from .catalog import NOT_APPLICABLE, UNKNOWN, Catalog
from .morphometry import TERRAIN_CLASSES, _disc_kernel, disc_any

DOMAINS = ("unknown_domain", "land", "inland_water", "estuary_water", "marine_water")
D = {k: i for i, k in enumerate(DOMAINS)}

# -- biome crosswalk (all 110 owner ids, T39) ---------------------------------------------------
#: cover token and hints per owner biome id; ``None`` = no evidence from the class
_C = {}


def _x(ids, cover=None, **hints):
    for i in ids.split():
        _C[i] = {"cover": cover, **hints}


_x("unresolved")
_x("coastal_dune_vegetation", "sparse", substrate="sand", feat_coastal_dune="yes")
_x("desert_hot_sand_erg", "bare", substrate="sand")
_x("desert_hot_gravel_reg", "bare", substrate="gravel")
_x("desert_hot_rock_hamada", "bare", substrate="rock")
_x("desert_hot_salt_flat desert_saline_crust", "bare", feat_salt_flat="yes")
_x("desert_playa_dry_lake", "bare", substrate="clay", hydro="intermittent")
_x("desert_badlands_barren", "bare", feat_badlands="yes", substrate="regolith")
_x(
    "desert_hot_fog_coast desert_semi_arid_sparse desert_temperate_cold desert_high_mountain_cold"
    " desert_sparse_undifferentiated",
    "sparse",
)
_x("barren_volcanic_recent", "bare", substrate="lava")
_x("barren_rock_cliff barren_polar_rock barren_nunatak", "bare", substrate="rock")
_x("barren_erosional_surface", "bare", substrate="regolith")
_x("barren_gypsum_alkali", "bare", substrate="other")
_x(
    "forest_tropical_everwet forest_subtropical_evergreen forest_temperate_evergreen_broadleaf"
    " forest_temperate_deciduous forest_mediterranean_sclerophyll",
    "forest",
    forest_type="broadleaf",
)
_x(
    "forest_tropical_monsoon forest_tropical_seasonal_dry forest_subtropical_seasonal",
    "forest",
    forest_type="broadleaf",
    feat_seasonal_forest="yes",
)
_x("forest_tropical_cloud_montane", "forest", feat_cloud_forest="yes")
_x("forest_tropical_swamp forest_wetland_temperate", "forest", hydro="saturated")
_x(
    "forest_tropical_floodplain forest_floodplain_temperate",
    "forest",
    hydro="seasonal_flood",
    feat_floodplain="yes",
)
_x("forest_tropical_mangrove", "forest", hydro="tidal", feat_mangrove="yes")
_x("forest_temperate_mixed forest_boreal_mixed", "forest", forest_type="mixed")
_x(
    "forest_temperate_conifer forest_boreal_dark_conifer forest_boreal_light_conifer"
    " forest_boreal_deciduous_larch",
    "forest",
    forest_type="needleleaf",
)
_x("forest_temperate_rainforest forest_montane_temperate", "forest")
_x("boreal_peat_swamp_forest", "forest", hydro="saturated", substrate="peat")
_x(
    "woodland_tropical_dry woodland_temperate_open woodland_boreal_sparse woodland_dry_tropical",
    "woodland",
)
_x("forest_tundra_mosaic", "forest_tundra")
_x(
    "shrubland_mediterranean shrubland_temperate_dry scrub_subtropical heath_alpine"
    " oceanic_heathland tropical_thorn_scrub",
    "shrubland",
)
_x("savanna_tree_grass savanna_shrub_grass savanna_open_grass", "savanna")
_x(
    "grassland_temperate_prairie grassland_montane grassland_alpine meadow_subalpine"
    " tropical_montane_paramo",
    "grassland",
)
_x("grassland_steppe grassland_dry_steppe steppe_alpine", "grassland", feat_steppe="yes")
_x("forest_steppe_mosaic", "forest_steppe")
_x("scree_alpine_sparse", "sparse", substrate="scree")
_x("tundra_shrub tundra_sedge_graminoid tundra_moss_lichen tundra_alpine", "tundra")
_x("tundra_polar_desert_sparse", "sparse")
_x("snow_perennial_field", "bare", ice="perennial_snow")
_x("firn_field", "bare", ice="perennial_firn")
_x("glacier_mountain", "bare", ice="mountain_glacier")
_x("glacier_ice_sheet", "bare", ice="ice_sheet")
_x("glacier_ice_cap glacier_ablation_zone", "bare", ice="from_ice_form")
_x(
    "wetland_fresh_marsh wetland_unclassified wetland_inland_saline",
    "wet_vegetation",
    hydro="saturated",
)
_x("wetland_fen", "wet_vegetation", hydro="saturated", substrate="peat", feat_fen="yes")
_x("wetland_bog", "wet_vegetation", hydro="saturated", substrate="peat", feat_raised_bog="yes")
_x("wetland_peatland_mosaic", "wet_vegetation", hydro="saturated", substrate="peat")
_x("wetland_swamp_forest", "forest", hydro="saturated")
_x("wetland_floodplain_seasonal", "wet_vegetation", hydro="seasonal_flood", feat_floodplain="yes")
_x("wetland_riparian_gallery", "woodland", hydro="seasonal_flood")
_x("wetland_saltmarsh_tidal", "wet_vegetation", hydro="tidal", feat_salt_marsh="yes")
_x("wetland_mangrove_intertidal", "forest", hydro="tidal", feat_mangrove="yes")
_x("water_shallow_marsh", "wet_vegetation", hydro="saturated")
_x("water_river_channel", None, water_type="river")
_x("water_river_ephemeral", None, water_type="river", hydro="intermittent")
_x("water_lake_fresh_open", None, water_type="lake", water_salt="fresh")
_x("water_lake_saline", None, water_type="lake", water_salt="saline")
_x("water_lake_seasonal", None, water_type="seasonal_lake", hydro="intermittent")
_x("lake_unknown_salinity", None, water_type="lake")  # salinity stays unknown
_x(
    "marine_shelf_shallow marine_shelf_deep marine_slope_benthic marine_abyssal_benthic"
    " marine_pelagic_open marine_coral_reef_potential marine_hadal_trench",
    None,
)
_x("marine_polar_ice_margin", None, sea_ice="seasonal")
_x("marine_estuary_transition", None, water_type="estuary")
_x("marine_kelp_forest", None, feat_kelp="yes")
_x("marine_seagrass_meadow", None, feat_seagrass="yes")
_x("marine_hydrothermal_field", None, feat_vent="yes")
_x("marine_ice_shelf_floating", None, ice="floating_shelf")
_x("marine_sea_ice_multiyear", None, sea_ice="persistent")
BIOME_CROSSWALK = _C

#: owner lithology (5.2 ``geo_lithology_inferred``) -> bedrock token
LITH_TO_BEDROCK = {
    "unknown": None,
    "oceanic_basalt": "igneous",
    "granite_gneiss": "metamorphic",
    "greenstone_belt": "metamorphic",
    "platform_siliciclastic": "sedimentary",
    "carbonate_platform": "carbonate",
    "metamorphic_schist": "metamorphic",
    "granitoid_intrusion": "igneous",
    "ophiolite_ultramafic": "ultramafic",
    "layered_mafic_intrusion": "igneous",
    "arc_volcanic": "igneous",
    "basaltic_volcanic": "igneous",
    "unconsolidated_sediment": "sedimentary",
    "red_beds_evaporitic": "evaporite",
    "coal_measures": "sedimentary",
    "black_shale": "sedimentary",
}
#: owner parent material (4.5) -> surficial substrate token
PM_TO_SUBSTRATE = {
    "none": None,
    "crystalline_bedrock": "rock",
    "sedimentary_bedrock": "regolith",
    "orogenic_bedrock": "rock",
    "young_volcanic": "lava",
    "weathered_volcanic": "regolith",
    "alluvium": "alluvium",
    "glacial_till": "till",
    "aeolian_sand": "sand",
    "loess": "loess",
    "marine_lacustrine": "clay",
    "colluvium": "regolith",
}
#: owner marine province (4.6) -> bottom form token
PROVINCE_TO_BOTTOM = {
    "continental_shelf": "shelf",
    "submerged_continental_plateau": "other",
    "continental_slope": "slope",
    "continental_rise": "rise",
    "abyssal_plain": "abyssal_plain",
    "abyssal_hills": "abyssal_hills",
    "mid_ocean_ridge": "ridge",
    "axial_rift_valley": "ridge",
    "transform_fault": "other",
    "fracture_zone": "other",
    "subduction_trench": "trench",
    "outer_rise": "other",
    "forearc": "slope",
    "marginal_sea": "other",
    "seamount": "seamount",
    "guyot": "guyot",
    "volcanic_plateau": "oceanic_plateau",
    "submarine_canyon": "canyon",
    "submarine_fan": "rise",
}
#: owner coast type (4.6 coasts) -> shoreline token (material of a beach from sand evidence)
COAST_TO_TOKEN = {
    "ice": "ice_front",
    "fjord": "fjord",
    "skerry": "other",
    "volcanic": "other",
    "delta": "delta",
    "estuary": "estuary",
    "liman": "estuary",
    "ria": "estuary",
    "coral_reef": "reef",
    "mangrove": "mangrove",
    "sabkha": "tidal_flat",
    "tidal_flat": "tidal_flat",
    "fault_scarp": "cliff",
    "dalmatian": "other",
    "cliff": "cliff",
    "barrier_lagoon": "barrier_lagoon",
    "beach": "beach",
}

CLIMATE_TOKENS = ("tropical", "subtropical", "temperate", "boreal", "polar")


def thermal_class(coldest, warmest, warm_months):
    """Thermal climate token index (CLIMATE_TOKENS) from monthly means [К]: tropical coldest
    >= 18 °C; polar warmest < 10 °C; boreal coldest < -3 °C with <= 3 months >= 10 °C;
    subtropical coldest >= 6 °C; temperate otherwise. NaN -> -1."""
    c = np.full(np.shape(coldest), 2, dtype=np.int16)
    c = np.where(coldest >= 6.0, 1, c)
    c = np.where(coldest >= 18.0, 0, c)
    c = np.where((coldest < -3.0) & (warm_months <= 3), 3, c)
    c = np.where(warmest < 10.0, 4, c)
    return np.where(np.isfinite(coldest) & np.isfinite(warmest), c, -1)


def moisture_class(p, pet):
    """UNEP-style aridity P/PET [К]; PET < 50 mm/yr (polar) -> undefined (-1)."""
    ai = np.where(pet >= 50.0, p / np.maximum(pet, 1e-9), np.nan)
    bins = np.array([0.05, 0.2, 0.5, 0.65, 1.5])
    tok = ("hyperarid", "arid", "semiarid", "subhumid", "humid", "perhumid")
    idx = np.searchsorted(bins, np.nan_to_num(ai, nan=-1.0), side="right")
    return np.where(np.isfinite(ai), idx, -1), tok, ai


def _tok(cat: Catalog, axis, names, idx):
    """Codes of ``axis`` from token ``names[idx]`` (idx -1 -> unknown)."""
    table = np.array([cat.code(axis, n) if n is not None else UNKNOWN for n in names], np.uint8)
    idx = np.asarray(idx)
    return np.where(idx >= 0, table[np.clip(idx, 0, len(names) - 1)], UNKNOWN).astype(np.uint8)


def _yes_no(cat, axis, yes, known=True):
    y, n = cat.code(axis, "yes"), cat.code(axis, "no")
    out = np.where(yes, y, n).astype(np.uint8)
    if known is not True:
        out = np.where(known, out, UNKNOWN).astype(np.uint8)
    return out


def build(
    project, morph: dict, prof: dict, cat: Catalog, view: str = "actual", hydrography=None
) -> dict:
    """Supports of the surface view with their axis codes, plus seafloor supports."""
    from ..biomes.registry import BIOMES

    lay = project.layout
    n = lay.width * lay.height
    shape = (lay.height, lay.width)
    hex_km2 = float(lay.hex_area_km2)
    L, E = project.hydro.layers, project.env.layers
    B = project.biomes
    U = B.units
    T = project.topo.units
    uh = U["unit_hex"].astype(np.int64)
    S = uh.size
    w = U["unit_weight_hex"].astype(np.float64)
    st = U["unit_surface_type"].astype(np.int64)
    nt = T["unit_hex"].size
    # biome units are the TUs (same order) plus whole-hex sea units of hexes without TUs,
    # all sorted by hex: the TU of a biome unit is found through the hexes that have TUs
    has_tu = np.diff(T["hex_offsets"])[uh] > 0 if nt else np.zeros(S, dtype=bool)
    tu = np.full(S, -1, dtype=np.int64)
    tu[has_tu] = np.arange(int(has_tu.sum()))
    if nt and (int(has_tu.sum()) != nt or not np.array_equal(uh[has_tu], T["unit_hex"])):
        raise ValueError("biome units are not aligned with the terrain units")
    ti = np.nonzero(has_tu)[0]  # supports that are TUs, in TU order
    area = w * hex_km2
    ocean_hex = np.asarray(L["ocean_mask"], dtype=bool).ravel()

    # -- domains ------------------------------------------------------------------------
    dom = np.where(st == 0, D["land"], np.where(st == 1, D["inland_water"], D["marine_water"]))
    estuary_hex = np.zeros(n, dtype=bool)
    if hydrography is not None:
        for r in hydrography.rivers:
            if r.get("mouth_type") == "estuary" and r["parent"] < 0:
                t = int(r["mouth_target_cell"])
                if ocean_hex[t]:
                    estuary_hex[t] = True
    dom = np.where((dom == D["marine_water"]) & estuary_hex[uh], D["estuary_water"], dom)
    dom = dom.astype(np.uint8)

    biome_ids = [b.id for b in BIOMES]
    bid = U["biome"].astype(np.int64)
    cw = [BIOME_CROSSWALK.get(i, {}) for i in biome_ids]

    def from_cw(axis, key=None):
        key = key or axis
        names = [c.get(key) for c in cw]
        table = np.array(
            [cat.code(axis, v) if v not in (None, "from_ice_form") else UNKNOWN for v in names],
            np.uint8,
        )
        return table[bid]

    codes: dict[str, np.ndarray] = {}
    hx = lambda a: np.asarray(a).ravel()[uh]  # noqa: E731  hex field -> support
    land_s = dom == D["land"]
    water_s = dom == D["inland_water"]
    sea_s = (dom == D["marine_water"]) | (dom == D["estuary_water"])

    # -- terrain (hex morphometry; valley floor TUs as L0 facets) ------------------------
    tcls = morph["terrain"].ravel()
    terr = _tok(cat, "terrain", TERRAIN_CLASSES, tcls[uh])
    if nt:
        lf = np.full(S, -1, dtype=np.int64)
        lf[ti] = T["unit_landform"].astype(np.int64)
        upland = np.isin(
            tcls[uh],
            [TERRAIN_CLASSES.index(k) for k in ("mountains", "hills", "foothills", "plateau")],
        )
        vf = land_s & upland & (lf == 2)  # 4.7 landform "valley_floor"
        terr = np.where(vf, cat.code("terrain", "valley_floor"), terr)
    amb = morph["ambiguous"].ravel()[uh]
    terr = np.where(amb & land_s, UNKNOWN, terr)
    codes["terrain"] = np.where(land_s, terr, NOT_APPLICABLE).astype(np.uint8)

    # -- climate: effective (the unit's own monthly temperature) and macro (lowland disc) --
    tm = U.get("temperature_c") if "temperature_c" in U else None
    if nt and "temperature_c" in T:
        tmon = np.full((12, S), np.nan)
        tmon[:, ti] = T["temperature_c"]
        pmon = np.full((12, S), np.nan)
        pmon[:, ti] = T["precip_mm"]
        petm = np.full((12, S), np.nan)
        petm[:, ti] = T["pet_mm"]
        zu = np.full(S, np.nan)
        zu[ti] = T["z_surface_m"]
    else:
        tmon = np.asarray(project.env.monthly["temperature_monthly_c"]).reshape(12, n)[:, uh]
        pmon = np.asarray(project.env.monthly["precip_monthly_mm"]).reshape(12, n)[:, uh]
        petm = np.asarray(project.env.monthly["pet_monthly_mm"]).reshape(12, n)[:, uh]
        zu = hx(L["elevation_m"])
    del tm
    with np.errstate(invalid="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # sea units: all-NaN months
        cold, warm = np.nanmin(tmon, axis=0), np.nanmax(tmon, axis=0)
        wm = (tmon >= 10.0).sum(axis=0)
    eff = thermal_class(cold, warm, wm)
    # macroclimate: the thermal class of the lowland (< 500 m) land climate within the macro
    # radius (actual climate of nearby lowlands; no lapse-rate correction of this hex)
    Tm = np.asarray(project.env.monthly["temperature_monthly_c"]).reshape(12, n)
    zh = np.asarray(L["elevation_m"]).ravel()
    landh = np.asarray(L["land_mask"]).ravel()
    low = landh & (zh < 500.0) & np.isfinite(Tm).all(axis=0)
    k = _disc_kernel(
        prof["physical_radii_km"]["macro"], lay.spacing_km * math.sqrt(3) / 2, lay.spacing_km
    )
    cnt = fftconvolve(low.reshape(shape).astype(np.float32), k, mode="same")
    with np.errstate(invalid="ignore"):
        tl = np.where(low, Tm, 0.0)
        mc = np.where(low, tl.min(axis=0), 0.0)
        mw = np.where(low, tl.max(axis=0), 0.0)
    mwm = np.where(low, (Tm >= 10.0).sum(axis=0), 0)
    with np.errstate(invalid="ignore", divide="ignore"):
        c_mean = fftconvolve(mc.reshape(shape), k, mode="same") / cnt
        w_mean = fftconvolve(mw.reshape(shape), k, mode="same") / cnt
        m_mean = fftconvolve(mwm.reshape(shape).astype(float), k, mode="same") / cnt
    ok = cnt > 0.5
    macro_h = thermal_class(
        np.where(ok, c_mean, np.nan), np.where(ok, w_mean, np.nan), np.where(ok, m_mean, 0)
    ).ravel()
    macro = macro_h[uh]
    codes["macroclimate"] = np.where(
        land_s | water_s, _tok(cat, "macroclimate", CLIMATE_TOKENS, macro), NOT_APPLICABLE
    ).astype(np.uint8)
    colder = (eff > macro) & (macro >= 0) & (eff >= 3)
    alpine = colder & (zu >= 1500.0)
    eff_codes = _tok(cat, "climate", CLIMATE_TOKENS, eff)
    eff_codes = np.where(alpine, cat.code("climate", "alpine_effective"), eff_codes)
    codes["climate"] = np.where(land_s | water_s, eff_codes, NOT_APPLICABLE).astype(np.uint8)

    # -- moisture ------------------------------------------------------------------------
    mi, mtok, ai = moisture_class(np.nansum(pmon, axis=0), np.nansum(petm, axis=0))
    codes["moisture"] = np.where(land_s, _tok(cat, "moisture", mtok, mi), NOT_APPLICABLE).astype(
        np.uint8
    )

    # -- cover, forest type, hydro, ice (5.0 classes; actual view uses disturbance) --------
    cover = from_cw("cover")
    cf = U["cover_fractions"].astype(np.float64)  # (9, S): vegetation bare rock sand salt ...
    if view == "actual":
        V = getattr(project, "volcanism", None)
        if V is not None and "volcanic_barren_fraction" in V.layers:
            barren = hx(V.layers["volcanic_barren_fraction"]) >= 0.5
            cover = np.where(barren & land_s, cat.code("cover", "bare"), cover)
        burn = hx(B.layers.get("burn_fraction_last_decade", np.zeros(shape)))
        forestish = np.isin(cover, [cat.code("cover", "forest"), cat.code("cover", "woodland")])
        cover = np.where(forestish & (burn >= 0.5), cat.code("cover", "sparse"), cover)
    codes["cover"] = np.where(land_s, cover, NOT_APPLICABLE).astype(np.uint8)
    ft = from_cw("forest_type")
    if "pft_cover" in U:
        pc = U["pft_cover"].astype(np.float64)
        from ..biomes import pft as pftmod

        ids = [t.id.lower() for t in pftmod.TRAITS]
        trees = [i for i, t in enumerate(ids) if t.startswith("tree_")]
        needle = [i for i, t in enumerate(ids) if "conifer" in t or "boreal_evergreen" in t]
        tsum = pc[trees].sum(axis=0)
        nsh = np.where(tsum > 0.05, pc[needle].sum(axis=0) / np.maximum(tsum, 1e-9), np.nan)
        ft_p = np.where(
            nsh >= 0.75,
            cat.code("forest_type", "needleleaf"),
            np.where(
                nsh <= 0.25, cat.code("forest_type", "broadleaf"), cat.code("forest_type", "mixed")
            ),
        )
        ft = np.where((ft == UNKNOWN) & np.isfinite(nsh), ft_p, ft)
    is_forest = codes["cover"] == cat.code("cover", "forest")
    codes["forest_type"] = np.where(is_forest, ft, NOT_APPLICABLE).astype(np.uint8)
    hyd = from_cw("hydro")
    wl = hx(E.get("waterlogging_months", np.zeros(shape)))
    hyd = np.where((hyd == UNKNOWN) & (wl >= 6), cat.code("hydro", "saturated"), hyd)
    hyd = np.where((hyd == UNKNOWN) & (wl == 0), cat.code("hydro", "well_drained"), hyd)
    codes["hydro"] = np.where(land_s | water_s, hyd, NOT_APPLICABLE).astype(np.uint8)
    ice = from_cw("ice")
    need_form = np.array([c.get("ice") == "from_ice_form" for c in cw])[bid]
    form = hx(B.layers.get("ice_form", np.zeros(shape, np.uint8))).astype(np.int64)
    form_tok = np.array(
        [
            UNKNOWN,
            cat.code("ice", "mountain_glacier"),
            cat.code("ice", "other"),
            cat.code("ice", "ice_sheet"),
        ],
        np.uint8,
    )
    ice = np.where(need_form, form_tok[np.clip(form, 0, 3)], ice)
    glacier = cf[7] >= 0.5
    ice = np.where((ice == UNKNOWN) & glacier, form_tok[np.clip(form, 0, 3)], ice)
    ice = np.where(ice == UNKNOWN, cat.code("ice", "none"), ice)  # cryosphere ran: no ice
    codes["ice"] = np.where(land_s, ice, NOT_APPLICABLE).astype(np.uint8)

    # -- geology and surface material ------------------------------------------------------
    from ..resources.deposits import LITHOLOGY
    from ..stages.environment import PARENT_MATERIALS

    R = getattr(project, "resources", None)
    if R is not None and "geo_lithology_inferred" in R.layers:
        lith = hx(R.layers["geo_lithology_inferred"]).astype(np.int64)
        br_names = [LITH_TO_BEDROCK.get(x) for x in LITHOLOGY]
        codes["bedrock"] = _tok(cat, "bedrock", br_names, lith)
    else:
        codes["bedrock"] = np.zeros(S, np.uint8)
    codes["bedrock"] = np.where(land_s, codes["bedrock"], NOT_APPLICABLE).astype(np.uint8)
    pm = hx(E["parent_material_class"]).astype(np.int64)
    sub = _tok(cat, "substrate", [PM_TO_SUBSTRATE.get(x) for x in PARENT_MATERIALS], pm)
    hint = from_cw("substrate")
    sub = np.where(hint != UNKNOWN, hint, sub)
    sub = np.where((hint == UNKNOWN) & (cf[2] >= 0.5), cat.code("substrate", "rock"), sub)
    sub = np.where((hint == UNKNOWN) & (cf[3] >= 0.5), cat.code("substrate", "sand"), sub)
    V = getattr(project, "volcanism", None)
    lava_recent = np.zeros(S, dtype=bool)
    if V is not None:
        lf_ = hx(V.layers.get("lava_fraction", np.zeros(shape)))
        young = hx(V.layers.get("lava_youngest_years_bp", np.full(shape, np.inf)))
        lava_recent = (lf_ >= 0.3) & (np.nan_to_num(young, nan=np.inf) <= 10_000.0)
        sub = np.where(lava_recent, cat.code("substrate", "lava"), sub)
        teph = hx(V.layers.get("tephra_thickness_m", np.zeros(shape)))
        sub = np.where(~lava_recent & (teph >= 0.5), cat.code("substrate", "ash"), sub)
    codes["substrate"] = np.where(land_s, sub, NOT_APPLICABLE).astype(np.uint8)

    # -- genesis (evidence from owners, never from shape alone) ----------------------------
    Ea = getattr(project, "earth", None)
    dune = (
        hx(Ea.layers["dune_type"]).astype(np.int64)
        if Ea is not None and "dune_type" in Ea.layers
        else np.zeros(S, np.int64)
    )
    lgm = hx(L.get("lgm_ice_mask", np.zeros(shape, bool))).astype(bool)
    pm_name = np.array(PARENT_MATERIALS)[np.clip(pm, 0, len(PARENT_MATERIALS) - 1)]
    volc_hex = np.zeros(n, dtype=bool)
    caldera_hex = np.zeros(n, dtype=bool)
    if V is not None:
        for s_ in V.systems:
            hf = s_.get("hex_flat")
            if hf is None or hf < 0:
                continue
            volc_hex[int(hf)] = True
            if s_.get("edifice_type") == "caldera_complex":
                caldera_hex[int(hf)] = True
    near_ocean = morph["near_ocean"].ravel()[uh]
    gen = np.full(S, UNKNOWN, dtype=np.uint8)
    order = (
        ("volcanic", lava_recent | volc_hex[uh] | (pm_name == "young_volcanic")),
        ("glacial", lgm & (pm_name == "glacial_till")),
        (
            "aeolian",
            ((dune >= 1) & (dune <= 4)) | (pm_name == "aeolian_sand") | (pm_name == "loess"),
        ),
        ("fluvial", pm_name == "alluvium"),
        ("marine", (pm_name == "marine_lacustrine") & near_ocean),
        ("lacustrine", (pm_name == "marine_lacustrine") & ~near_ocean),
    )
    tags = np.zeros(S, dtype=np.uint16)
    for bit, (name, ev) in enumerate(order):
        gen = np.where((gen == UNKNOWN) & ev, cat.code("genesis", name), gen)
        tags |= np.where(ev, 1 << bit, 0).astype(np.uint16)
    gen = np.where(water_s & lgm, cat.code("genesis", "glacial"), gen)
    codes["genesis"] = np.where(land_s | water_s, gen, NOT_APPLICABLE).astype(np.uint8)

    # -- features (evidence yes/no; unknown where no owner models it) -----------------------
    def cw_feat(axis):
        v = from_cw(axis)
        return v == cat.code(axis, "yes")

    hydro_ran = True
    feats = {}
    feats["feat_lava"] = _yes_no(cat, "feat_lava", lava_recent, V is not None)
    gk = (
        hx(V.layers["hydrothermal_kind"]).astype(np.int64)
        if V is not None
        else np.zeros(S, np.int64)
    )
    feats["feat_geothermal"] = _yes_no(cat, "feat_geothermal", gk == 5, V is not None)
    feats["feat_salt_flat"] = _yes_no(
        cat, "feat_salt_flat", cw_feat("feat_salt_flat") | (cf[4] >= 0.3)
    )
    for f_ in (
        "feat_mangrove",
        "feat_salt_marsh",
        "feat_raised_bog",
        "feat_fen",
        "feat_badlands",
        "feat_cloud_forest",
        "feat_seasonal_forest",
        "feat_steppe",
    ):
        feats[f_] = _yes_no(cat, f_, cw_feat(f_))
    delta_hex = np.zeros(n, dtype=bool)
    channel = np.zeros(n, dtype=bool)
    if hydrography is not None:
        channel = hydrography.channel.copy()
        for r in hydrography.rivers:
            d_ = r.get("delta")
            if d_ and d_["branches"]:
                delta_hex[int(d_["apex_cell"])] = True
                for br in d_["branches"]:
                    delta_hex[np.asarray(br["cells"], dtype=np.int64)] = True
                cells = hydrography.reach_cells_of(r["trunk"][-1]).tolist()
                a = (
                    cells.index(int(d_["apex_cell"]))
                    if int(d_["apex_cell"]) in cells
                    else len(cells) - 1
                )
                delta_hex[np.asarray(cells[a:], dtype=np.int64)] = True
    feats["feat_delta"] = _yes_no(cat, "feat_delta", delta_hex[uh], hydrography is not None)
    fp = hx(E.get("floodplain_potential", np.zeros(shape)))
    feats["feat_floodplain"] = _yes_no(
        cat, "feat_floodplain", cw_feat("feat_floodplain") | ((fp >= 0.5) & channel[uh])
    )
    arid = np.isin(
        codes["moisture"], [cat.code("moisture", "arid"), cat.code("moisture", "hyperarid")]
    )
    # an oasis: a vegetated support in an arid hex matrix, with a known water source on the
    # same support (channel, lake, waterlogging); unknown source -> unknown, never "yes"
    hex_ai = np.asarray(project.biomes.layers.get("aridity_index", np.full(shape, np.nan))).ravel()[
        uh
    ]
    arid_matrix = np.nan_to_num(hex_ai, nan=1.0) < 0.2
    vegetated = np.isin(
        codes["cover"],
        [cat.code("cover", k) for k in ("forest", "woodland", "grassland", "wet_vegetation")],
    )
    water_src = (
        channel[uh]
        | (wl >= 1)
        | np.isin(hyd, [cat.code("hydro", "saturated"), cat.code("hydro", "seasonal_flood")])
    )
    oasis = np.where(arid_matrix & vegetated & ~arid, np.where(water_src, 1, 2), 0)
    feats["feat_oasis"] = np.where(
        oasis == 1,
        cat.code("feat_oasis", "yes"),
        np.where(oasis == 2, UNKNOWN, cat.code("feat_oasis", "no")),
    ).astype(np.uint8)
    feats["feat_dune_field"] = _yes_no(
        cat, "feat_dune_field", (dune >= 1) & (dune <= 4), Ea is not None
    )
    feats["feat_coastal_dune"] = _yes_no(
        cat, "feat_coastal_dune", (dune == 5) | cw_feat("feat_coastal_dune")
    )
    feats["feat_caldera"] = _yes_no(cat, "feat_caldera", caldera_hex[uh], V is not None)
    lake_hex = np.asarray(L["lake_id"]).ravel() >= 0
    lakes_near = disc_any(
        lake_hex.reshape(shape), lay.spacing_km, prof["physical_radii_km"]["meso"]
    ).ravel()
    kk = _disc_kernel(
        prof["physical_radii_km"]["meso"], lay.spacing_km * math.sqrt(3) / 2, lay.spacing_km
    )
    lake_cnt = fftconvolve(lake_hex.reshape(shape).astype(np.float32), kk, mode="same").ravel()
    feats["feat_glacial_lakefield"] = _yes_no(
        cat, "feat_glacial_lakefield", (lgm & (lake_cnt[uh] >= 3.0) & lakes_near[uh])
    )
    kop = hx(B.layers["climate_zone_koppen"]).astype(np.int64)
    feats["feat_med_climate"] = _yes_no(cat, "feat_med_climate", kop == 8)
    basin_floor = codes["terrain"] == cat.code("terrain", "basin_floor")
    msh = morph["mountain_share_macro"].ravel()[uh]
    feats["feat_intermontane"] = _yes_no(cat, "feat_intermontane", basin_floor & (msh >= 0.15))
    closed_hex = np.asarray(L.get("endorheic_mask", np.zeros(shape, bool))).ravel()
    closed_lakes = {int(lk["id"]) for lk in project.hydro.lakes if lk.get("closed")}
    lake_id = np.asarray(L["lake_id"]).ravel()
    closed_lake_hex = np.isin(lake_id, sorted(closed_lakes)) if closed_lakes else np.zeros(n, bool)
    feats["feat_closed_basin"] = _yes_no(
        cat, "feat_closed_basin", (closed_hex | closed_lake_hex)[uh]
    )
    feats["feat_crater_lake"] = _yes_no(
        cat, "feat_crater_lake", water_s & caldera_hex[uh], V is not None
    )
    for f_ in (
        "feat_thermokarst",
        "feat_canyon",
        "feat_karst",
        "feat_outwash",
        "feat_marine_terrace",
        "feat_rift_lake",
    ):
        feats[f_] = np.zeros(S, np.uint8)  # no owner models these: unknown, never "no"
    coast = np.asarray(L.get("coast_type", np.zeros(shape, np.uint8))).ravel()
    from ..stages.coasts import COAST_TYPES

    tidal_flat_hex = np.isin(coast, [COAST_TYPES.index("tidal_flat"), COAST_TYPES.index("sabkha")])
    feats["feat_tidal_flat"] = _yes_no(cat, "feat_tidal_flat", tidal_flat_hex[uh])
    # marine benthic evidence
    feats["feat_vent"] = _yes_no(
        cat, "feat_vent", np.isin(gk, [1, 2, 3]) | cw_feat("feat_vent"), V is not None
    )
    feats["feat_kelp"] = _yes_no(cat, "feat_kelp", cw_feat("feat_kelp"))
    feats["feat_seagrass"] = _yes_no(cat, "feat_seagrass", cw_feat("feat_seagrass"))
    reef_pot = hx(B.layers.get("marine_coral_reef_potential", np.zeros(shape)))
    if view == "potential":
        feats["feat_coral_reef"] = _yes_no(cat, "feat_coral_reef", reef_pot >= 0.5)
    else:  # the owner models the potential only: an actual reef is never asserted
        feats["feat_coral_reef"] = np.zeros(S, np.uint8)
    del hydro_ran
    land_feats = (
        "feat_lava",
        "feat_geothermal",
        "feat_salt_flat",
        "feat_mangrove",
        "feat_salt_marsh",
        "feat_raised_bog",
        "feat_fen",
        "feat_delta",
        "feat_floodplain",
        "feat_oasis",
        "feat_thermokarst",
        "feat_dune_field",
        "feat_coastal_dune",
        "feat_badlands",
        "feat_canyon",
        "feat_karst",
        "feat_caldera",
        "feat_glacial_lakefield",
        "feat_outwash",
        "feat_marine_terrace",
        "feat_cloud_forest",
        "feat_seasonal_forest",
        "feat_med_climate",
        "feat_steppe",
        "feat_intermontane",
    )
    water_feats = ("feat_crater_lake", "feat_rift_lake", "feat_closed_basin")
    for f_, v in feats.items():
        if f_ in land_feats:
            v = np.where(land_s, v, NOT_APPLICABLE)
        elif f_ in water_feats:
            v = np.where(water_s, v, NOT_APPLICABLE)
        elif f_ == "feat_tidal_flat":
            v = np.where(dom == D["estuary_water"], v, NOT_APPLICABLE)
        elif f_ in ("feat_vent", "feat_kelp", "feat_seagrass", "feat_coral_reef"):
            # benthic evidence belongs to the seafloor view (its own supports): on surface
            # supports of any domain it is not applicable (never a land or sea-surface key)
            v = np.full(S, NOT_APPLICABLE)
        codes[f_] = v.astype(np.uint8)

    # -- inland water ----------------------------------------------------------------------
    wt = from_cw("water_type")
    lake_area = np.zeros(n)
    for lk in project.hydro.lakes:
        lake_area[np.asarray(lk["cells"], dtype=np.int64)] = float(lk["area_km2"])
    wt = np.where(water_s & (wt == UNKNOWN), cat.code("water_type", "lake"), wt)
    wt = np.where(water_s & (lake_area[uh] >= 50_000.0), cat.code("water_type", "inland_sea"), wt)
    wt = np.where(dom == D["estuary_water"], cat.code("water_type", "estuary"), wt)
    codes["water_type"] = np.where(
        water_s | (dom == D["estuary_water"]), wt, NOT_APPLICABLE
    ).astype(np.uint8)
    codes["water_salt"] = np.where(water_s, from_cw("water_salt"), NOT_APPLICABLE).astype(np.uint8)

    # -- marine surface ----------------------------------------------------------------------
    if Ea is not None and "sst_monthly_c" in Ea.layers:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)  # land hexes have no SST
            sst = np.nanmean(
                np.asarray(Ea.layers["sst_monthly_c"], dtype=np.float64).reshape(12, n), axis=0
            )
        th = np.where(sst >= 25.0, 2, np.where(sst >= 18.0, 3, np.where(sst >= 5.0, 1, 0)))
        th = np.where(np.isfinite(sst), th, -1)
        codes["ocean_thermal"] = _tok(
            cat, "ocean_thermal", ("polar", "temperate", "tropical", "subtropical"), th[uh]
        )
        ci = np.asarray(Ea.layers["sea_ice_concentration_monthly"], dtype=np.float32).reshape(12, n)
        si = np.where(ci.min(axis=0) >= 0.15, 2, np.where(ci.max(axis=0) >= 0.15, 1, 0))
        codes["sea_ice"] = _tok(cat, "sea_ice", ("none", "seasonal", "persistent"), si[uh])
        up = np.asarray(Ea.layers.get("upwelling_m_day", np.zeros((4, *shape))), np.float32)
        upw = np.nanmean(up.reshape(up.shape[0], n), axis=0) >= 0.5
        nut = np.asarray(
            B.layers.get("marine_nutrient_supply_proxy", np.full(shape, np.nan))
        ).ravel()
        olig = np.isfinite(nut) & (nut < 0.2) & ~upw
        reg = np.where(upw, 0, np.where(olig, 2, 3))
        codes["ocean_regime"] = _tok(
            cat, "ocean_regime", ("upwelling", "front", "oligotrophic", "other"), reg[uh]
        )
        shelf_ice = np.asarray(Ea.layers.get("shelf_thickness_m", np.zeros(shape))).ravel() > 0.0
        m_ice = np.where(shelf_ice, cat.code("ice", "floating_shelf"), cat.code("ice", "none"))
    else:
        codes["ocean_thermal"] = np.zeros(S, np.uint8)
        codes["sea_ice"] = np.zeros(S, np.uint8)
        codes["ocean_regime"] = np.zeros(S, np.uint8)
        m_ice = np.full(n, UNKNOWN, np.uint8)
    for a_ in ("ocean_thermal", "sea_ice", "ocean_regime"):
        codes[a_] = np.where(sea_s, codes[a_], NOT_APPLICABLE).astype(np.uint8)
    codes["ice"] = np.where(sea_s, m_ice[uh], codes["ice"]).astype(np.uint8)

    # -- unique ids / provenance -------------------------------------------------------------
    return {
        "hex": uh,
        "tu": tu,
        "area_km2": area,
        "domain": dom,
        "codes": codes,
        "genesis_tags": tags,
        "genesis_order": tuple(o[0] for o in order),
        "aridity": ai,
        "effective_climate": eff,
        "macroclimate": macro,
        "biome": bid,
        "n_hex": n,
        "hex_area_km2": hex_km2,
        "view": view,
        "seafloor": _seafloor(project, cat, shape, n, w, st, uh),
    }


def _seafloor(project, cat, shape, n, w, st, uh):
    """One seafloor support per marine hex: its marine footprint (projected), bottom form,
    substrate and benthic evidence."""
    from ..biomes.registry import BIOMES
    from ..geomorph.classify import PROVINCES

    marine_w = np.bincount(uh[st == 2], weights=w[st == 2], minlength=n)
    hexes = np.nonzero(marine_w > 0)[0]
    area = marine_w[hexes] * float(project.layout.hex_area_km2)
    Tl = project.terrain.layers
    prov = np.asarray(Tl["marine_province"]).ravel()[hexes].astype(np.int64)
    names = [PROVINCE_TO_BOTTOM.get(p) for p in PROVINCES]
    bottom = _tok(cat, "bottom_form", names, prov)
    sed = np.asarray(Tl.get("marine_sediment_thickness_m", np.full(shape, np.nan))).ravel()[hexes]
    sub = np.where(
        sed >= 100.0,
        cat.code("substrate", "soft_sediment"),
        np.where(sed < 20.0, cat.code("substrate", "hard_substrate"), UNKNOWN),
    )
    sub = np.where(np.isfinite(sed), sub, UNKNOWN).astype(np.uint8)
    dom_b = np.asarray(project.biomes.layers["dominant_biome"]).ravel()[hexes].astype(np.int64)
    ids = [b.id for b in BIOMES]
    is_ = lambda name: dom_b == ids.index(name)  # noqa: E731
    reef_pot = np.asarray(
        project.biomes.layers.get("marine_coral_reef_potential", np.zeros(shape))
    ).ravel()[hexes]
    vol = getattr(project, "volcanism", None)
    gk = (
        np.asarray(vol.layers["hydrothermal_kind"]).ravel()[hexes]
        if vol is not None
        else np.zeros(hexes.size, np.int64)
    )
    codes = {
        "bottom_form": bottom,
        "substrate": sub,
        "feat_vent": _yes_no(
            cat,
            "feat_vent",
            np.isin(gk, [1, 2, 3]) | is_("marine_hydrothermal_field"),
            vol is not None,
        ),
        "feat_kelp": _yes_no(cat, "feat_kelp", is_("marine_kelp_forest")),
        "feat_seagrass": _yes_no(cat, "feat_seagrass", is_("marine_seagrass_meadow")),
        "feat_coral_reef": np.zeros(hexes.size, np.uint8),  # actual reef: owner has potential only
    }
    trench_deep = is_("marine_hadal_trench")
    codes["bottom_form"] = np.where(
        trench_deep, cat.code("bottom_form", "trench"), codes["bottom_form"]
    ).astype(np.uint8)
    return {
        "hex": hexes,
        "area_km2": area,
        "codes": codes,
        "reef_potential": reef_pot,
        "depth_m": -np.asarray(project.hydro.layers["elevation_m"]).ravel()[hexes],
    }
