"""Read-only adapter of the natural snapshot for the civilization-potential analysis
(TZ 6.0.1 §§0.3, 13, 19-20; contracts C01-C38).

``adapt_snapshot(project)`` converts the owners' fields once (SI units, hex IDs, monthly
arrays) into a :class:`Context`. Every array handed out is a read-only view or copy; the
owners are never written (T03). Each input carries a contract status:

* ``observed_modelled`` — produced by a physical model of an owner;
* ``derived`` — computed here from owner fields by a documented formula;
* ``scenario_proxy`` — a stand-in with a reduced evidence level (labelled in outputs);
* ``missing`` — not available: the dependent metric is blocked or reported as unknown;
* ``known_absent`` — the owner states the thing does not exist (a true zero);
* ``not_applicable``.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field

import numpy as np

from ..geometry import HexLayout  # noqa: F401  (type of project.layout)

ANALYSIS_VERSION = "civ-potential-6.0.1-1"
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31], dtype=np.float64)
SEASON_OF_MONTH = np.array([0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 0])  # DJF, MAM, JJA, SON

NATURAL_OWNERS = (
    "geo",
    "hist",
    "hydro",
    "env",
    "terrain",
    "topo",
    "biomes",
    "volcanism",
    "earth",
    "atmosphere",
    "resources",
    "minerals",
    "biosphere",
)


def natural_hash(project) -> str:
    """sha256 over the content hashes of every natural owner (incl. 5.5 and 5.5.1)."""
    parts = []
    for a in NATURAL_OWNERS:
        v = getattr(project, a, None)
        if v is not None and hasattr(v, "content_hashes"):
            parts += [f"{a}:{k}={h}" for k, h in sorted(v.content_hashes().items())]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def _ro(a, dtype=None):
    """A read-only *view* of an owner array (no copy when the dtype already matches); the
    owner's own array stays writeable for its owner, the analysis cannot write through it."""
    a = np.asarray(a, dtype=dtype)
    v = a.view()
    v.setflags(write=False)
    return v


def neighbour_table(layout) -> np.ndarray:
    from ..stages.raster import neighbor_index

    cols = []
    for d in range(6):
        nb, ok = neighbor_index(layout, d)
        cols.append(np.where(ok.ravel(), nb.ravel(), -1))
    return np.stack(cols, axis=1).astype(np.int64)


#: contracts of TZ 6.0 / 6.0.1 with the actual owner paths (filled by :func:`contracts`)
CONTRACT_TITLES = {
    "C01": "base geometry -> patches",
    "C02": "relief -> terrain",
    "C03": "coast/bathymetry",
    "C04": "hydrology -> water",
    "C05": "river geometry -> navigation",
    "C06": "climate -> exposure",
    "C07": "soil -> cultivation",
    "C08": "ocean -> marine edges",
    "C09": "cryosphere",
    "C10": "geology -> paleo topology",
    "C11": "climate history -> origin",
    "C12": "bio 5.5 -> origin lineage",
    "C13": "bio 5.5 -> forage & livestock",
    "C14": "bio traits -> domestication",
    "C15": "bio/soil -> land use",
    "C16": "minerals 5.5.1 -> technology",
    "C17": "fluids/groundwater -> water/resource",
    "C18": "hazards -> risk",
    "C19": "map parent -> mobility",
    "C20": "user scenario",
    "C21": "graph/patch -> opportunity",
    "C22": "origin -> future module",
    "C23": "opportunity/strategic -> future module",
    "C24": "diagnostics -> UI/export",
    "C25": "6.1.2 HydroNode/Reach -> river mobility",
    "C26": "6.1.2 rivers/system -> basins",
    "C27": "6.1.2 lake connection / mouth -> transfers",
    "C28": "hydraulics -> gates",
    "C29": "climate/cryo -> seasonal navigation",
    "C30": "6.1.1 + 6.1 -> banks & crossings",
    "C31": "vessel scenario -> river graph",
    "C32": "river graph -> access",
    "C33": "river water & soil -> food/water",
    "C34": "5.5 & 5.5.1 -> river livelihood",
    "C35": "river head & flow -> energy",
    "C36": "basin metrics -> significance",
    "C37": "6.1.2 UI -> analytics UI",
    "C38": "counterfactual & export -> future module",
}


@dataclass
class Context:
    """Read-only, unit-converted view of the natural snapshot."""

    layout: object
    n: int
    shape: tuple
    spacing_km: float
    hex_area_km2: float
    x_km: np.ndarray
    y_km: np.ndarray
    nbr: np.ndarray
    f: dict  # per-hex fields (read-only arrays)
    monthly: dict  # (12, n) fields
    units: dict  # joint terrain units (4.7) per hex (CSR via unit_hex)
    hg: object  # 6.1.2 hydrography (read-only use)
    bio: dict  # renewable inventory of 5.5 (layers, meta)
    lots: list  # material lots of 5.5.1 (dicts, never modified)
    estimates: list
    systems: list
    bodies: dict
    contracts: dict
    source_hash: str
    boundary: str = "regional_unknown_boundary"
    seed: str = ""
    notes: list = field(default_factory=list)


def _layer(owner, key, n, dtype=np.float64):
    v = getattr(owner, "layers", {}).get(key) if owner is not None else None
    if v is None:
        return None
    return _ro(np.asarray(v).ravel(), dtype)


def adapt_snapshot(project, hydrography=None) -> Context:
    """Build the read-only context of the analysis. Missing owners give ``missing``
    contracts (no fabricated values)."""
    lay = project.layout
    n = lay.width * lay.height
    hx, hy = lay.centers()
    H = project.hydro
    E = project.env
    f: dict = {}
    for k in (
        "elevation_m",
        "land_mask",
        "ocean_mask",
        "lake_id",
        "lake_depth_m",
        "endorheic_mask",
        "below_sea_level_land_mask",
        "discharge_m3_s",
        "river_mask",
        "flow_receiver",
        "basin_id",
        "slope_m_per_km",
        "coast_type",
        "wave_exposure",
        "tidal_range_m",
        "water_depth_m",
        "shelf_mask",
        "landmass_id",
        "precipitation_mm_yr",
        "temperature_mean_c",
        "wind_u_ms",
        "wind_v_ms",
        "external_inflow_m3_s",
        "sea_surface_temperature_c",
        "inland_water_mask",
    ):
        v = _layer(H, k, n, None)
        if v is not None:
            f[k] = v
    for k in (
        "soil_depth_m",
        "awc_mm",
        "drainage_class",
        "soil_salinity_proxy",
        "slope_deg",
        "floodplain_potential",
        "hand_m",
        "waterlogging_months",
        "permafrost_potential",
        "permanent_ice_mask",
        "groundwater_recharge_annual_mm",
        "frost_number",
        "coldest_month_c",
        "warmest_month_c",
        "dry_month_count",
        "growing_month_count",
        "terrain_rocky_fraction",
        "aridity_p_over_pet",
        "snow_cover_months",
        "annual_max_swe_mm",
        "clay_frac",
        "sand_frac",
    ):
        v = _layer(E, k, n, None)
        if v is not None:
            f[k] = v
    R = getattr(project, "resources", None)
    for k in (
        "soil_ph",
        "soil_fertility_potential",
        "soil_salinity_ec_ds_m",
        "soil_nutrient_supply_index",
        "soil_erosion_risk",
    ):
        v = _layer(R, k, n, None)
        if v is not None:
            f[k] = v
    B = getattr(project, "biomes", None)
    for k in (
        "tree_canopy_fraction",
        "vegetation_fraction",
        "glacier_fraction",
        "bare_fraction",
        "burn_fraction_last_decade",
        "cover_sand",
        "cover_salt",
        "actual_biomass_kg_c_m2",
    ):
        v = _layer(B, k, n, None)
        if v is not None:
            f[k] = v
    V = getattr(project, "volcanism", None)
    for k in (
        "volcanic_hazard_index",
        "lava_fraction",
        "pdc_hazard_fraction",
        "lahar_fraction",
        "geothermal_heat_mw",
    ):
        v = _layer(V, k, n, None)
        if v is not None:
            f[k] = v
    A = getattr(project, "atmosphere", None)
    for k in ("tc_passage_per_yr", "tc_surge_potential_index", "tc_max_wind_ms"):
        v = _layer(A, k, n, None)
        if v is not None:
            f[k] = v
    Ea = getattr(project, "earth", None)
    if Ea is not None:
        for k in (
            "lake_ice_months",
            "ocean_basin_id",
            "sea_surface_salinity_psu",
            "et0_annual_mm",
            "land_ice_thickness_m",
            "shelf_thickness_m",
        ):
            v = _layer(Ea, k, n, None)
            if v is not None:
                f[k] = v
    T = getattr(project, "topo", None)
    if T is not None:
        for k in ("topo_dry_fraction", "topo_lake_fraction", "topo_ocean_fraction"):
            v = _layer(T, k, n, None)
            if v is not None:
                f[k] = v
    monthly: dict = {}
    if E is not None:
        for k in (
            "temperature_monthly_c",
            "precip_monthly_mm",
            "pet_monthly_mm",
            "runoff_monthly_mm",
            "snowpack_monthly_swe_mm",
            "aet_monthly_mm",
        ):
            v = E.monthly.get(k)
            if v is not None:
                monthly[k] = _ro(np.asarray(v).reshape(12, n))
    if T is not None and "topo_radiation_mj_m2_day" in getattr(T, "monthly", {}):
        monthly["radiation_mj_m2_day"] = _ro(
            np.asarray(T.monthly["topo_radiation_mj_m2_day"]).reshape(12, n)
        )
    if Ea is not None:
        L = Ea.layers
        if "sea_ice_concentration_monthly" in L:
            monthly["sea_ice"] = _ro(
                np.asarray(L["sea_ice_concentration_monthly"], dtype=np.float32).reshape(12, n)
            )
        for k in (
            "current_u_ms",
            "current_v_ms",
            "wind_surface_u_seasonal_ms",
            "wind_surface_v_seasonal_ms",
        ):
            if k in L:
                monthly["season_" + k] = _ro(np.asarray(L[k], dtype=np.float32).reshape(4, n))
    units: dict = {}
    if T is not None and getattr(T, "units", None):
        U = T.units
        for k in (
            "unit_hex",
            "unit_weight_hex",
            "unit_surface_type",
            "unit_landform",
            "slope_deg",
            "valley_index",
            "z_surface_m",
            "soil_depth_m",
            "awc_mm",
        ):
            if k in U:
                units[k] = _ro(np.asarray(U[k]))
    if hydrography is None:
        from ..hydrography import get_hydrography

        hydrography = get_hydrography(project)
    bio: dict = {}
    if getattr(project, "biosphere", None) is not None:
        from ..biosphere.resources import inventory

        inv = inventory(project.biosphere.state, float(lay.hex_area_km2))
        bio = {"layers": {k: _ro(v) for k, v in inv["layers"].items()}, "meta": inv["meta"]}
        st = project.biosphere.state
        bio["frac"] = {k: _ro(np.asarray(v)) for k, v in st.frac.items() if np.ndim(v) == 1}
        bio["history_quality"] = st.quality.get("history")
        bio["groups"] = sorted(st.groups)
    lots, estimates, systems, bodies = [], [], [], {}
    M = getattr(project, "minerals", None)
    if M is not None and getattr(M, "plan", None) is not None:
        lots = list(M.plan.lots)
        estimates = list(M.plan.estimates)
        systems = list(M.plan.systems)
        bodies = dict(M.plan.bodies)
    border = np.zeros((lay.height, lay.width), dtype=bool)
    border[0, :] = border[-1, :] = border[:, 0] = border[:, -1] = True
    f["border"] = _ro(border.ravel())
    ctx = Context(
        layout=lay,
        n=n,
        shape=(lay.height, lay.width),
        spacing_km=float(lay.spacing_km),
        hex_area_km2=float(lay.hex_area_km2),
        x_km=_ro(np.asarray(hx).ravel()),
        y_km=_ro(np.asarray(hy).ravel()),
        nbr=_ro(neighbour_table(lay)),
        f=f,
        monthly=monthly,
        units=units,
        hg=hydrography,
        bio=bio,
        lots=lots,
        estimates=estimates,
        systems=systems,
        bodies=bodies,
        contracts={},
        source_hash=natural_hash(project),
        seed=str(getattr(project.config, "seed", "")),
    )
    # a parent world (its own whole domain) vs a cut-out window: the generator always
    # simulates a closed window without wrap; water may enter across its edge
    ext = f.get("external_inflow_m3_s")
    ctx.boundary = (
        "regional_known_boundary"
        if ext is not None and float(np.nansum(ext)) > 0
        else "global_or_parent"
    )
    ctx.contracts = contracts(project, ctx)
    return ctx


def contracts(project, ctx: Context) -> dict:
    """Status of every input contract with its real owner path and unit (G0 / RG0)."""
    f = ctx.f
    hg = ctx.hg
    has = lambda *ks: all(k in f for k in ks)  # noqa: E731
    c = {}

    def put(cid, status, path, unit, note=""):
        c[cid] = {
            "title": CONTRACT_TITLES[cid],
            "status": status,
            "path": path,
            "unit": unit,
            "note": note,
        }

    put(
        "C01",
        "observed_modelled",
        "project.layout (flat-top odd-q), hydrography._nbr_table",
        "km, km²",
        "planar window, no wrap; hex area from the layout",
    )
    put(
        "C02",
        "observed_modelled" if ctx.units else "missing",
        "topo.units (slope_deg, unit_landform, unit_weight_hex), hydro.elevation_m",
        "m, deg",
        "joint terrain units 4.7 (area without position)",
    )
    put(
        "C03",
        "observed_modelled" if has("coast_type", "water_depth_m") else "missing",
        "hydro.coast_type, water_depth_m, shelf_mask, wave_exposure",
        "m",
        "no sub-hex shoreline: straits and harbours narrower than a hex are unresolved",
    )
    put(
        "C04",
        "observed_modelled" if has("discharge_m3_s", "basin_id") else "missing",
        "hydro.discharge_m3_s, basin_id, lakes; hydrography reaches",
        "m³/s",
        "routed annual Q + 4.5 monthly runoff shape; salinity of lakes from closure only",
    )
    put(
        "C05",
        "scenario_proxy",
        "owner width W(Q) + Manning depth on a slope interval (civ.navigation)",
        "m",
        "no surveyed sections, bed profile, rapids or fairway: method C/D proxy",
    )
    put(
        "C06",
        "observed_modelled" if "temperature_monthly_c" in ctx.monthly else "missing",
        "env.monthly temperature/precip/pet; topo radiation; hydro wind",
        "°C, mm, MJ/m²/day",
        "monthly normals only: no daily extremes (mean_climate_only)",
    )
    put(
        "C07",
        "observed_modelled" if has("soil_depth_m", "awc_mm") else "missing",
        "env soils (depth, AWC, drainage, salinity class), resources soil_ph/fertility",
        "m, mm",
    )
    put(
        "C08",
        "observed_modelled" if "sea_ice" in ctx.monthly else "missing",
        "earth.sea_ice_concentration_monthly, current_u/v (4 seasons), SST",
        "fraction, m/s",
    )
    put(
        "C09",
        "observed_modelled" if has("permanent_ice_mask") else "missing",
        "env.permanent_ice_mask, biomes.glacier_fraction, earth.lake_ice_months",
        "fraction",
    )
    put(
        "C10",
        "missing",
        "hist (Myr events only)",
        "-",
        "no dated paleo topography / shorelines at kyr resolution",
    )
    put(
        "C11",
        "missing",
        "biosphere.quality.history = " + str(ctx.bio.get("history_quality")),
        "-",
        "present-only climate: paleo_network blocked on real worlds (synthetic only)",
    )
    put(
        "C12",
        "missing",
        "biosphere registry (94 functional groups)",
        "-",
        "no primate / hominin lineage group: lineage_presence_status = unknown",
    )
    put(
        "C13",
        "derived" if ctx.bio else "missing",
        "biosphere.resources.inventory: game/fish/fruit/forage harvest caps",
        "t/yr",
        "renewable increments with safe-share caps (5.5, provisional)",
    )
    put(
        "C14",
        "scenario_proxy" if ctx.bio else "missing",
        "biosphere.resources.PRECURSORS (group trait score × presence)",
        "0-1",
        "group-level traits, not species; domestication opportunity labelled proxy",
    )
    put(
        "C15",
        "observed_modelled" if has("tree_canopy_fraction") else "missing",
        "biomes cover / canopy / actual biomass",
        "fraction, kgC/m²",
    )
    put(
        "C16",
        "observed_modelled" if ctx.lots else "missing",
        "minerals.plan.lots / estimates / systems (5.5.1)",
        "t, m³ (unit_basis per lot)",
    )
    has_aq = any(lt.get("unit_basis") == "aquifer_water" for lt in ctx.lots)
    put(
        "C17",
        "observed_modelled" if has_aq else "missing",
        "minerals lots AQUIFER (recharge_m3_per_year, water_stored_m3), env recharge",
        "m³/yr",
    )
    put(
        "C18",
        "scenario_proxy",
        "volcanism hazard index, atmosphere TC passage, env flood/waterlogging, slope",
        "index",
        "exposure proxies; no annual probabilities",
    )
    put(
        "C19",
        "derived",
        "layout border; hydro.external_inflow_m3_s",
        "-",
        "standalone window: outside routes unknown, no world rank across the edge",
    )
    put("C20", "derived", "civ/data/*.json (provisional profiles)", "-", "scenario only")
    for cid in ("C21", "C22", "C23", "C24"):
        put(cid, "derived", "hexworld.civ", "-", "analysis products")
    put(
        "C25",
        "observed_modelled" if hg is not None else "missing",
        "hydrography.reaches (cells, length_m, q_m3s, q_monthly, slope_m_per_km)",
        "m, m³/s",
    )
    put(
        "C26",
        "observed_modelled" if hg is not None else "missing",
        "hydrography.rivers / systems (terminal, upstream union)",
        "km², m³/s",
    )
    put(
        "C27",
        "derived" if hg is not None else "missing",
        "hydrography rivers mouth_type, delta branches; hydro.lakes (closed)",
        "-",
        "lake connections from receivers; delta branches with own Q share",
    )
    put(
        "C28",
        "scenario_proxy",
        "hydraulic geometry W,D ~ Q^b, Q^f (owner), slope",
        "m",
        "no stage/bed/sections/obstacles: interval proxy, rapids from slope screen",
    )
    put(
        "C29",
        "derived",
        "reach q_monthly; lake_ice_months; monthly T",
        "m³/s, months",
        "ice from monthly temperature proxy; no ice jams / break-up dates",
    )
    put(
        "C30",
        "derived" if ctx.units else "missing",
        "topo units slope/landform + env HAND",
        "deg, m",
        "bank sectors of channel hexes; no sub-hex bank geometry",
    )
    put("C31", "derived", "civ/data/river_navigation_profiles.json", "m, m/s", "provisional")
    for cid in ("C32", "C33", "C34", "C35", "C36", "C37", "C38"):
        put(cid, "derived", "hexworld.civ", "-", "analysis products")
    return c
