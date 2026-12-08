"""TZ 6.1.5: sub-biome registry, tri-state rules, physical fixtures of all 32 types, numeric
references N01-N16, read-only analysis, determinism, map modes and the hex passport.

The per-type fixtures are *physical*: a 5×5 hex world is described by input quantities
(cover fractions, parent material, warmest month, hydrothermal kind, ...) and goes through
the real predicate code (``classify_inputs``); nothing is handed a ready "true".
"""

from __future__ import annotations

import copy
import hashlib
import math

import numpy as np
import pytest

from hexworld.biomes import pft as P
from hexworld.biomes.registry import BIOMES, COVER_CLASSES
from hexworld.biomes.registry import INDEX as BI
from hexworld.stages.environment import PM
from hexworld.subbiomes import catalog, physics
from hexworld.subbiomes import classify as C
from hexworld.subbiomes import registry as R

W = H = 5
CENTRE = 12  # the middle hex (col 2, row 2)


# -- fixture world ----------------------------------------------------------------------------
def make_c(centre=None, **world):
    """A 5×5 world, one relief unit per hex, given by input quantities.

    The default is a polar barren crystalline plateau. ``world`` overrides every hex,
    ``centre`` only the middle one. Cover / PFT are dicts of fractions; ``biome`` a biome id.
    """
    n = W * H
    base = {
        "biome": "barren_polar_rock",
        "type": 0,
        "veg": 0.03,
        "pft": {},
        "cover": {"rock": 0.7, "bare_soil": 0.3},
        "snow_months_u": 9.0,
        "melt_u": 0.0,
        "balance_u": 0.0,
        "firn_u": 0.0,
        "snowfall_u": 50.0,
        "z_u": 200.0,
        "coarse_fragment_frac": 0.5,
        "soil_depth_m": 0.1,
        "terrain_rocky_fraction": 0.5,
        "permafrost_potential": 0.8,
        "frost_number": 0.7,
        "waterlogging_months": 0.0,
        "warmest_month_c": 2.0,
        "temperature_mean_c": -15.0,
        "precipitation_mm_yr": 150.0,
        "slope_deg": 3.0,
        "glacier_fraction": 0.0,
        "perennial_snow_fraction": 0.0,
        "coastal_marine_influence": 0.0,
        "topo_lake_fraction": 0.0,
        "groundwater_recharge_annual_mm": 5.0,
        "wind_exposure_mean": 0.3,
        "discharge_m3_s": 0.0,
        "latitude_deg": 80.0,
        "marine_productivity_potential": np.nan,
        "elevation_m": 200.0,
        "parent_material_class": "crystalline_bedrock",
        "soil_present": 0,
        "soil_salinity_proxy": 0,
        "endorheic_mask": 0,
        "lgm_ice_mask": 0,
        "river_mask": 0,
        "coast_type": 0,
        "lake_id": -1,
        "ice_form": 0,
        "ice_initial_condition": 0,
        "sand_thickness_m": 0.0,
        "glacial_erosion_mm_yr": 0.0,
        "hydrothermal_kind": 0,
        "geothermal_heat_mw": 0.0,
        "degassing": 0.0,
        "tephra": 0.0,
        "freeze_thaw_months": 4.0,
        # 2.1 inputs: a calm, thinly snow-covered, slow-ice default
        "wind_speed_ms": 2.0,
        "snow_max_u": 40.0,
        "ice_velocity_m_yr": 0.0,
        "frost_months": 9.0,
    }
    vals = [dict(base, **world) for _ in range(n)]
    vals[CENTRE].update(centre or {})
    c = {
        "n_hex": n,
        "hex_area_m2": 100e6,
        "spacing_m": 10_000.0,
        "h": np.arange(n, dtype=np.int64),
        "w": np.ones(n),
        "sea_level_m": 0.0,
        "has_volcanism": world.pop("has_volcanism", True),
        "has_earth": True,
        "flow_receiver": np.arange(n, dtype=np.int64),  # no outflow by default
    }
    for k in base:
        if k in ("cover", "pft"):
            continue
        col = [v[k] for v in vals]
        if k == "biome":
            col = [BI[x] for x in col]
        elif k == "parent_material_class":
            col = [PM[x] for x in col]
        dt = np.float64 if isinstance(base[k], float) else np.int64
        c[k] = np.asarray(col, dtype=dt)
    c["cover"] = np.zeros((len(COVER_CLASSES), n))
    for i, v in enumerate(vals):
        for k, f in v["cover"].items():
            c["cover"][COVER_CLASSES.index(k), i] = f
    c["pft"] = np.zeros((len(P.PFT_INDEX), n))
    for i, v in enumerate(vals):
        for k, f in v["pft"].items():
            c["pft"][P.PFT_INDEX[k], i] = f
    c["_nb"] = C.neighbours(W, H)
    return c


def status_of(c, tid, unit=CENTRE):
    k = C.classify_inputs(c)
    return int(k["status"][k["code"][tid], unit]), k


ICE = {"cover": {"glacier_ice": 0.9, "rock": 0.1}, "glacier_fraction": 0.95}
GEO = {"hydrothermal_kind": C.HK_HOT_SPRING, "geothermal_heat_mw": 5.0}

#: physical positive fixture of every type: (world, centre) input quantities
POSITIVE = {
    "POLAR_BEDROCK_DESERT": ({}, {}),
    "POLAR_BLOCKFIELD": ({"freeze_thaw_months": 6.0, "precipitation_mm_yr": 400.0}, {}),
    "POLAR_GRAVEL_DESERT": (
        {"parent_material_class": "glacial_till", "coarse_fragment_frac": 0.3,
         "cover": {"bare_soil": 0.7, "rock": 0.3}},
        {},
    ),
    "POLAR_PATTERNED_GROUND": (
        {"soil_present": 1, "cover": {"bare_soil": 0.8, "rock": 0.2}}, {}
    ),
    "POLAR_SAND_DESERT": (
        {"parent_material_class": "aeolian_sand", "cover": {"sand": 0.6, "bare_soil": 0.4}}, {}
    ),
    "POLAR_SALT_DESERT": (
        {"cover": {"salt": 0.3, "bare_soil": 0.7}, "endorheic_mask": 1, "soil_salinity_proxy": 1,
         "slope_deg": 1.0, "parent_material_class": "marine_lacustrine"},
        {},
    ),
    "POLAR_MORAINE_DESERT": ({"parent_material_class": "glacial_till", "lgm_ice_mask": 1}, {}),
    "POLAR_CRYPTOGAM_BARREN": ({"pft": {"MOSS_LICHEN": 0.05}}, {}),
    "POLAR_OASIS": ({"glacier_fraction": 0.8}, {"glacier_fraction": 0.0}),
    "POLAR_MELTWATER_MOSS": (
        {"glacier_fraction": 0.3},
        {"glacier_fraction": 0.0, "melt_u": 50.0, "river_mask": 1,
         "pft": {"MOSS_LICHEN": 0.05}},
    ),
    "POLAR_SNOWBED_COMMUNITY": (
        {"warmest_month_c": 4.0, "snow_months_u": 9.0, "pft": {"SEDGE_RUSH": 0.05}}, {}
    ),
    "POLAR_GEOTHERMAL_OASIS": ({"glacier_fraction": 0.8}, dict(GEO, glacier_fraction=0.0)),
    "COLD_CONTINENTAL_BASIN_BARREN": (
        {"biome": "desert_temperate_cold", "parent_material_class": "alluvium",
         "warmest_month_c": 22.0, "latitude_deg": 45.0},
        {},
    ),
    "ALPINE_COLD_TALUS_DESERT": (
        {"biome": "scree_alpine_sparse", "slope_deg": 30.0, "latitude_deg": 0.0,
         "z_u": 4500.0, "warmest_month_c": 5.0},
        {},
    ),
    "POLAR_NUNATAK_PATCH": (ICE, {"cover": {"rock": 0.7, "bare_soil": 0.3},
                                  "glacier_fraction": 0.0}),
    "ICE_DEBRIS_COVER": ({}, dict(ICE, ice_form=1, balance_u=-100.0)),
    "ICE_BLUE_ABLATION": ({}, dict(ICE, balance_u=-100.0)),
    "ICE_CRYOCONITE_HABITAT": (
        {}, dict(ICE, glacier_fraction=0.8, melt_u=50.0, warmest_month_c=1.0)
    ),
    "GEO_WARM_GROUND_BARREN": ({}, dict(GEO)),
    "GEO_FUMAROLE_SULFUR_FIELD": ({}, dict(GEO, degassing=0.5)),
    "GEO_ACID_ALTERED_BARREN": ({}, dict(GEO, degassing=0.5)),
    "GEO_THERMAL_MOSS_HEATH": (
        {}, dict(GEO, precipitation_mm_yr=500.0, warmest_month_c=3.0,
                 pft={"MOSS_LICHEN": 0.05})
    ),
    "GEO_WARM_GRASS_HERB": (
        {}, dict(GEO, precipitation_mm_yr=500.0, warmest_month_c=8.0,
                 pft={"GRASS_C3": 0.1})
    ),
    "GEO_WARM_FEN": (
        {}, dict(GEO, precipitation_mm_yr=500.0, warmest_month_c=3.0,
                 groundwater_recharge_annual_mm=60.0, waterlogging_months=4.0,
                 pft={"SEDGE_RUSH": 0.06})
    ),
    "GEO_HOT_SPRING_POOL": ({}, dict(GEO, type=1, precipitation_mm_yr=400.0,
                                     cover={"open_water": 1.0})),
    "GEO_THERMAL_OUTFLOW": ({}, dict(GEO, river_mask=1)),
    "GEO_THERMOPHILE_MAT": ({}, dict(GEO, precipitation_mm_yr=400.0)),
    "GEO_SUBGLACIAL_MARGIN": (
        {}, dict(ICE, hydrothermal_kind=C.HK_SUBGLACIAL, geothermal_heat_mw=5.0)
    ),
    # -- polar 2.1 facies (B01-B12): substrate, water and wind decide, never a quota ----------
    "POLAR_DEFLATION_PAVEMENT": ({"wind_speed_ms": 6.0}, {}),
    "POLAR_OUTWASH_PLAIN": (
        {"parent_material_class": "alluvium", "lgm_ice_mask": 1, "river_mask": 1,
         "slope_deg": 1.0},
        {},
    ),
    "POLAR_ALLUVIAL_GRAVEL": (
        {"parent_material_class": "alluvium", "river_mask": 1, "slope_deg": 1.0}, {}
    ),
    "POLAR_LACUSTRINE_SILT": (
        {"parent_material_class": "marine_lacustrine", "slope_deg": 1.0,
         "cover": {"bare_soil": 0.9, "rock": 0.1}},
        {},
    ),
    "POLAR_TALUS_DESERT": ({"parent_material_class": "colluvium", "slope_deg": 8.0}, {}),
    "POLAR_SILT_CLAY_BARREN": (
        {"parent_material_class": "loess", "coarse_fragment_frac": 0.1,
         "cover": {"bare_soil": 0.9, "rock": 0.1}},
        {},
    ),
    "POLAR_WIND_SCOURED": ({"wind_speed_ms": 6.0, "snow_max_u": 20.0}, {}),
    "POLAR_SNOWPATCH_MOSAIC": ({"snow_max_u": 120.0}, {}),
    "POLAR_DRY_PERMAFROST": ({"precipitation_mm_yr": 100.0}, {}),
    "ICE_FIRN_FIELD": ({}, dict(ICE, balance_u=200.0, firn_u=500.0)),
    "ICE_WIND_GLAZED": ({}, dict(ICE, balance_u=200.0, firn_u=500.0, wind_speed_ms=6.0)),
    "ICE_CREVASSE_ZONE": ({}, dict(ICE, ice_velocity_m_yr=150.0)),
    "ICE_MARGIN_MORAINE_MOSAIC": ({}, dict(ICE, glacier_fraction=0.8)),
}  # fmt: skip

#: types whose decisive input has no owner in the generator: the fixture with every modelled
#: condition satisfied stays UNRESOLVED (blocked), and the missing predicate is named
BLOCKED = {
    "POLAR_PERMAFROST_LAKE_MOSAIC": (
        {"parent_material_class": "loess", "precipitation_mm_yr": 250.0,
         "topo_lake_fraction": 0.1, "cover": {"bare_soil": 0.8, "open_water": 0.1}},
        {},
        "thaw_history_supported",
    ),
    "POLAR_ORNITHOGENIC_OASIS": (
        {"coast_type": 1, "coastal_marine_influence": 0.5,
         "marine_productivity_potential": 0.6, "warmest_month_c": 3.0,
         "pft": {"MOSS_LICHEN": 0.05}},
        {},
        "seabird_colony_occupied",
    ),
    "GEO_GEYSER_MUDPOT_FIELD": (
        {}, dict(GEO, precipitation_mm_yr=400.0), "geyser_or_hydrothermal_mudpot_present"
    ),
    "GEO_MINERAL_TERRACES": ({}, dict(GEO), "actual_mineral_terraces"),
}  # fmt: skip


# -- A. registry -----------------------------------------------------------------------------
def test_registry_has_45_types_with_aliases_and_valid_rules():
    rows = R.types()
    assert len(rows) == 45  # 32 of 6.1.5 + 13 of polar 2.1
    assert set(POSITIVE) | set(BLOCKED) == {r["id"] for r in rows}
    assert R.load()["schema_version"] == R.SCHEMA


def test_T01_parent_biome_ids_unchanged():
    # the 5.0 registry is append-only: the parents the gates use still exist at their ids
    for k in C.POLAR_BARREN + C.CONT_COLD + C.ALPINE_COLD + ("barren_nunatak",):
        assert BIOMES[BI[k]].id == k
    # the sub-biome codes never collide with or replace a biome id
    assert all(r["id"] not in BI for r in R.types())


def test_T02_alias_resolves_to_one_record():
    assert R.canonical("POLAR_CRYPT0GAM_BARREN") == "POLAR_CRYPTOGAM_BARREN"
    assert R.index()["POLAR_CRYPT0GAM_BARREN"] == R.index()["POLAR_CRYPTOGAM_BARREN"]
    assert sum(r["id"] == "POLAR_CRYPTOGAM_BARREN" for r in R.types()) == 1
    bad = copy.deepcopy(R.load())
    bad["types"][1]["aliases"] = ["POLAR_CRYPT0GAM_BARREN"]
    with pytest.raises(ValueError):
        R.validate(bad)


def test_registry_rejects_duplicates_and_undeclared_predicates():
    bad = copy.deepcopy(R.load())
    bad["types"].append(dict(bad["types"][0]))
    with pytest.raises(ValueError):
        R.validate(bad)
    bad = copy.deepcopy(R.load())
    bad["types"][0]["required_all"] = ["no_such_predicate"]
    with pytest.raises(ValueError):
        R.validate(bad)


# -- tri-state rule truth table (T08, T09) ----------------------------------------------------
ROW = {"required_all": ["a", "b"], "forbidden_any": ["z"]}


@pytest.mark.parametrize(
    "realm,gate,a,b,z,expect",
    [
        (1, 1, 1, 1, 0, R.ELIGIBLE),
        (1, 1, 1, -1, 0, R.UNRESOLVED),  # T08 unknown requirement
        (1, 1, 1, 1, -1, R.UNRESOLVED),  # unknown forbidden predicate
        (1, 1, 0, -1, 0, R.INELIGIBLE),  # T09 a false requirement beats an unknown one
        (0, 1, -1, -1, -1, R.INELIGIBLE),  # false realm is a hard gate
        (1, 0, 1, 1, 0, R.INELIGIBLE),  # false parent gate
        (1, -1, 1, 1, 0, R.UNRESOLVED),
        (1, 1, 1, 1, 1, R.INELIGIBLE),  # forbidden true
        (1, 1, -1, 1, 1, R.INELIGIBLE),
    ],
)
def test_truth_table(realm, gate, a, b, z, expect):
    st, rs = R.evaluate(ROW, {"a": np.int8(a), "b": np.int8(b), "z": np.int8(z)},
                        np.int8(realm), np.int8(gate))  # fmt: skip
    assert int(st) == expect
    if expect == R.ELIGIBLE:
        assert int(rs) == -1
    else:
        assert int(rs) >= 0  # the decisive input is traced


def test_T09_trace_names_the_false_gate():
    st, rs = R.evaluate(ROW, {"a": np.int8(-1), "b": np.int8(1), "z": np.int8(0)},
                        np.int8(1), np.int8(0))  # fmt: skip
    assert int(st) == R.INELIGIBLE
    assert ["realm", "parent_gate", "a", "b", "z"][int(rs)] == "parent_gate"


def test_missing_predicate_is_unknown_never_false():
    st, _ = R.evaluate(ROW, {"a": np.int8(1)}, np.int8(1), np.int8(1))
    assert int(st) == R.UNRESOLVED


# -- B. every type: physical positive fixture, then each condition removed / unknown -----------
@pytest.mark.parametrize("tid", sorted(POSITIVE))
def test_type_positive_fixture(tid):
    world, centre = POSITIVE[tid]
    st, k = status_of(make_c(centre, **copy.deepcopy(world)), tid)
    row = k["rows"][k["code"][tid]]
    names = R.reason_names(row)
    assert st == R.ELIGIBLE, (
        f"{tid}: {R.STATUS_NAMES[st]} by {names[k['reason'][k['code'][tid], CENTRE]]}"
    )


@pytest.mark.parametrize("tid", sorted(POSITIVE))
def test_type_each_condition_false_unknown_and_forbidden(tid):
    """Start from the real predicates of the positive fixture; removing any required
    condition gives no actual result, an unknown one gives unresolved, a forbidden one that
    holds (e.g. life disabled) makes the type ineligible; a false realm / parent too."""
    world, centre = POSITIVE[tid]
    c = make_c(centre, **copy.deepcopy(world))
    realm = C.realms(c)
    preds, _ = C.predicates(c, realm)
    gates = C.parent_gates(c, realm)
    row = R.types()[R.index()[tid] - 1]
    realm_ok = C._tri(np.isin(realm, [C.REALM_CODE[r] for r in row["realm_any"]]))
    gate = gates[row["parent_gate"]]
    pick = slice(CENTRE, CENTRE + 1)
    base = {k: v[pick] for k, v in preds.items()}
    ev = lambda p, r=realm_ok[pick], g=gate[pick]: int(R.evaluate(row, p, r, g)[0][0])  # noqa: E731
    assert ev(base) == R.ELIGIBLE
    for name in row["required_all"]:
        assert ev(dict(base, **{name: np.array([R.FALSE])})) == R.INELIGIBLE, name
        assert ev(dict(base, **{name: np.array([R.UNKNOWN])})) == R.UNRESOLVED, name
    for name in row["forbidden_any"]:
        assert ev(dict(base, **{name: np.array([R.TRUE])})) == R.INELIGIBLE, name
    assert ev(base, r=np.array([R.FALSE])) == R.INELIGIBLE
    assert ev(base, g=np.array([R.FALSE])) == R.INELIGIBLE


@pytest.mark.parametrize("tid", sorted(BLOCKED))
def test_type_blocked_by_missing_model(tid):
    world, centre, missing = BLOCKED[tid]
    st, k = status_of(make_c(centre, **copy.deepcopy(world)), tid)
    assert st == R.UNRESOLVED
    i = k["code"][tid]
    assert R.reason_names(k["rows"][i])[k["reason"][i, CENTRE]] == missing
    # reachable: once the missing owner supplies the input, the same rule admits the type
    preds = dict(k["preds"])
    row = k["rows"][i]
    for name in row["required_all"]:
        if int(preds[name][CENTRE]) == R.UNKNOWN:
            preds[name] = np.full_like(preds[name], R.TRUE)
    realm_ok = C._tri(np.isin(k["realm"], [C.REALM_CODE[r] for r in row["realm_any"]]))
    st2, _ = R.evaluate(row, preds, realm_ok, k["gates"][row["parent_gate"]])
    assert int(st2[CENTRE]) == R.ELIGIBLE


# -- physical negatives and causal branches ----------------------------------------------------
def test_B13_genesis_outranks_texture_and_no_quota():
    """Polar 2.1: outwash gravel is both a gravel texture and a confirmed genesis - the
    genesis wins the exclusive surface class; the same inputs give the same class (no
    random draw, no area quota)."""
    world, centre = POSITIVE["POLAR_OUTWASH_PLAIN"]
    world = dict(copy.deepcopy(world), coarse_fragment_frac=0.4,
                 cover={"bare_soil": 0.7, "rock": 0.3})  # fmt: skip
    k1 = C.classify_inputs(make_c(centre, **copy.deepcopy(world)))
    k2 = C.classify_inputs(make_c(centre, **copy.deepcopy(world)))
    assert int(k1["status"][k1["code"]["POLAR_GRAVEL_DESERT"], CENTRE]) == R.ELIGIBLE
    assert int(k1["surface"][CENTRE]) == k1["code"]["POLAR_OUTWASH_PLAIN"] + 1
    assert np.array_equal(k1["surface"], k2["surface"])


def test_B14_dry_permafrost_needs_dry_ground_not_wet_tundra():
    wet = make_c(None, precipitation_mm_yr=400.0, waterlogging_months=3.0)
    assert status_of(wet, "POLAR_DRY_PERMAFROST")[0] == R.INELIGIBLE
    calm = make_c(None, wind_speed_ms=2.0, snow_max_u=20.0)
    assert status_of(calm, "POLAR_WIND_SCOURED")[0] == R.INELIGIBLE


def test_T12_warm_summer_cold_winter_is_continental_not_polar():
    world, centre = POSITIVE["COLD_CONTINENTAL_BASIN_BARREN"]
    c = make_c(centre, **copy.deepcopy(world))
    k = C.classify_inputs(c)
    assert int(k["gates"]["polar_environment"][CENTRE]) == R.FALSE
    for tid in ("POLAR_GRAVEL_DESERT", "POLAR_OASIS", "POLAR_BEDROCK_DESERT"):
        assert int(k["status"][k["code"][tid], CENTRE]) != R.ELIGIBLE


def test_T13_high_equatorial_mountain_is_alpine_not_polar():
    world, centre = POSITIVE["ALPINE_COLD_TALUS_DESERT"]
    k = C.classify_inputs(make_c(centre, **copy.deepcopy(world)))
    assert int(k["gates"]["polar_environment"][CENTRE]) == R.FALSE
    assert int(k["gates"]["cold_environment"][CENTRE]) == R.TRUE


def test_T14_wet_tundra_is_not_a_desert():
    c = make_c(biome="tundra_shrub", veg=0.6, pft={"SHRUB_DWARF_COLD": 0.4, "SEDGE_RUSH": 0.2})
    k = C.classify_inputs(c)
    for tid in ("POLAR_BEDROCK_DESERT", "POLAR_GRAVEL_DESERT", "POLAR_CRYPTOGAM_BARREN"):
        assert int(k["status"][k["code"][tid], CENTRE]) == R.INELIGIBLE


def test_T15_substrate_decides_the_surface_class():
    out = {}
    for tid in ("POLAR_BEDROCK_DESERT", "POLAR_GRAVEL_DESERT", "POLAR_SAND_DESERT"):
        world, centre = POSITIVE[tid]
        k = C.classify_inputs(make_c(centre, **copy.deepcopy(world)))
        out[tid] = int(k["surface"][CENTRE]) - 1
    assert {R.types()[v]["id"] for v in out.values()} == set(out)


def test_T16_no_sand_reservoir_no_sand_desert_despite_wind():
    c = make_c(wind_exposure_mean=1.0, sand_thickness_m=0.0)
    st, k = status_of(c, "POLAR_SAND_DESERT")
    assert st != R.ELIGIBLE


def test_T21_debris_on_ice_is_not_exposed_moraine():
    world, centre = POSITIVE["ICE_DEBRIS_COVER"]
    k = C.classify_inputs(make_c(centre, parent_material_class="glacial_till", lgm_ice_mask=1))
    assert int(k["realm"][CENTRE]) == C.REALM_CODE["grounded_ice"]
    assert int(k["status"][k["code"]["POLAR_MORAINE_DESERT"], CENTRE]) == R.INELIGIBLE


def test_debris_on_rocky_ablating_ice_cap_margin():
    """Debris cover is not only a valley-glacier feature: a rocky ablating ice-cap margin
    qualifies; a clean ice-sheet interior does not (seed run: the old form==1 gate made the
    type absent on every seed)."""
    margin = make_c(dict(ICE, ice_form=2, balance_u=-100.0, terrain_rocky_fraction=0.5))
    st, _ = status_of(margin, "ICE_DEBRIS_COVER")
    assert st == R.ELIGIBLE
    interior = make_c(None, **dict(ICE, ice_form=3, balance_u=-100.0,
                                   terrain_rocky_fraction=0.05))  # fmt: skip
    st, _ = status_of(interior, "ICE_DEBRIS_COVER")
    assert st == R.INELIGIBLE
    accumulating = make_c(dict(ICE, ice_form=2, balance_u=100.0, terrain_rocky_fraction=0.5))
    st, _ = status_of(accumulating, "ICE_DEBRIS_COVER")
    assert st != R.ELIGIBLE


def test_hot_spring_pool_on_land_spring_unit():
    """A hot-spring pool is a sub-hex patch of a land unit fed by a 5.1 hot spring, not a
    mapped lake; its area stays unknown (a mark, never a fill)."""
    k = C.classify_inputs(make_c(dict(GEO, precipitation_mm_yr=400.0)))
    assert int(k["realm"][CENTRE]) == C.REALM_CODE["ice_free_land"]
    assert int(k["status"][k["code"]["GEO_HOT_SPRING_POOL"], CENTRE]) == R.ELIGIBLE
    dry = C.classify_inputs(make_c(dict(GEO, precipitation_mm_yr=100.0)))
    assert int(dry["status"][dry["code"]["GEO_HOT_SPRING_POOL"], CENTRE]) != R.ELIGIBLE
    from hexworld.subbiomes.catalog import UNKNOWN_AREA_LOCAL

    assert "GEO_HOT_SPRING_POOL" in UNKNOWN_AREA_LOCAL


def test_T22_nunatak_needs_real_ice_around():
    world, centre = POSITIVE["POLAR_NUNATAK_PATCH"]
    st, _ = status_of(make_c(centre), "POLAR_NUNATAK_PATCH")  # rock, no ice around
    assert st == R.INELIGIBLE


def test_T26_patterned_ground_two_causal_branches():
    world, centre = POSITIVE["POLAR_PATTERNED_GROUND"]
    sorted_ = make_c(centre, **dict(copy.deepcopy(world), permafrost_potential=0.2,
                                    frost_number=0.6))  # fmt: skip
    wedge = make_c(centre, **dict(copy.deepcopy(world), parent_material_class="loess",
                                  permafrost_potential=0.9))  # fmt: skip
    for c, is_wedge in ((sorted_, False), (wedge, True)):
        k = C.classify_inputs(c)
        assert int(k["status"][k["code"]["POLAR_PATTERNED_GROUND"], CENTRE]) == R.ELIGIBLE
        assert bool(k["aux"]["ice_wedge"][CENTRE]) is is_wedge


def test_T30_dry_basin_without_salt_is_not_salt_desert():
    c = make_c(endorheic_mask=1, soil_salinity_proxy=0, cover={"bare_soil": 1.0})
    st, _ = status_of(c, "POLAR_SALT_DESERT")
    assert st == R.INELIGIBLE
    assert physics.concentration_kg_m3(5.0, 0.0) is None  # V = 0: no Inf concentration


def test_T40_T42_no_surface_outlet_no_thermal_patch():
    # heat in the crust without a surface source (hydrothermal kind 0) makes no class
    c = make_c(centre={"geothermal_heat_mw": 50.0, "hydrothermal_kind": 0})
    k = C.classify_inputs(c)
    for tid in ("GEO_WARM_GROUND_BARREN", "GEO_THERMAL_MOSS_HEATH", "GEO_THERMOPHILE_MAT"):
        assert int(k["status"][k["code"][tid], CENTRE]) == R.INELIGIBLE


def test_no_volcanism_owner_leaves_geothermal_unknown():
    world, centre = POSITIVE["GEO_WARM_GROUND_BARREN"]
    c = make_c(centre, has_volcanism=False)
    st, _ = status_of(c, "GEO_WARM_GROUND_BARREN")
    assert st == R.UNRESOLVED


def test_T49_chemistry_separates_niches_and_mat_has_two_energy_branches():
    neutral = make_c(dict(GEO, precipitation_mm_yr=500.0))
    acid = make_c(dict(GEO, precipitation_mm_yr=500.0, degassing=0.5))
    kn, ka = C.classify_inputs(neutral), C.classify_inputs(acid)
    assert int(kn["aux"]["chemistry"][CENTRE]) == 1 and int(ka["aux"]["chemistry"][CENTRE]) == 2
    mat = "GEO_THERMOPHILE_MAT"
    for k in (kn, ka):
        assert int(k["status"][k["code"][mat], CENTRE]) == R.ELIGIBLE
    acid_k = ka["code"]["GEO_ACID_ALTERED_BARREN"]
    assert int(ka["status"][acid_k, CENTRE]) == R.ELIGIBLE
    assert int(kn["status"][kn["code"]["GEO_ACID_ALTERED_BARREN"], CENTRE]) != R.ELIGIBLE
    # negative control: no liquid water or film -> no mat
    dry = make_c(dict(GEO, precipitation_mm_yr=100.0))
    st, _ = status_of(dry, mat)
    assert st == R.INELIGIBLE


def test_T35_polar_night_no_photic_window():
    world, centre = POSITIVE["POLAR_MELTWATER_MOSS"]
    c = make_c(dict(centre, warmest_month_c=-5.0), **copy.deepcopy(world))
    st, _ = status_of(c, "POLAR_MELTWATER_MOSS")
    assert st == R.INELIGIBLE


def test_T10_life_disabled_removes_biota_not_physical_classes():
    world, centre = POSITIVE["POLAR_CRYPTOGAM_BARREN"]
    c = make_c(centre, **copy.deepcopy(world))
    realm = C.realms(c)
    preds, _ = C.predicates(c, realm)
    preds["life_disabled"] = np.full_like(preds["life_disabled"], R.TRUE)
    gates = C.parent_gates(c, realm)
    for tid, alive in (("POLAR_CRYPTOGAM_BARREN", False), ("POLAR_BEDROCK_DESERT", True)):
        row = R.types()[R.index()[tid] - 1]
        st, _ = R.evaluate(row, preds, C._tri(realm == 0), gates[row["parent_gate"]])
        assert (int(st[CENTRE]) == R.ELIGIBLE) is alive


# -- D. numeric references N01-N16 ---------------------------------------------------------------
def test_numeric_references():
    assert physics.shares(5, 100, 25) == (0.05, 0.2)  # N01
    assert physics.partition_total([20, 30, 50], overlays=[30]) == 100  # N02
    assert physics.union_two(20, 15, 5) == 30  # N03
    assert physics.gdd([-2, 5, 8, 12]) == 10  # N04
    assert physics.tdd_fdd([-2, 0, 4]) == (4, 2)
    assert math.isclose(physics.water_balance_m3(1000, 0.01, 0.003, 2, 0, 3, 4, 1), 7)  # N05
    assert physics.concentration_kg_m3(100, 20) == 5 and physics.concentration_kg_m3(100, 10) == 10
    assert physics.snow_resistance(0.4, 0.2) == 2  # N07
    assert math.isclose(physics.stefan_depth_m(1, 86400, 0.25), 0.045491, rel_tol=1e-4)  # N08
    assert physics.stefan_depth_m(1, 86400, 0.0) is None
    assert physics.strip_area_m2(2000, 10) == 20000  # N09
    assert math.isclose(physics.nitrogen_input_kg(100, 10, 0.002, 0.5), 1.0)  # N10
    assert math.isclose(physics.advective_heat_w(0.001, 50, 10), 167200)  # N11
    p, rest = physics.distribute_heat(1000, [1, 0.5], [10, 20])  # N12
    assert np.allclose(p, [500, 500]) and abs(rest) < 1e-9
    assert physics.warming_k(500, 10, 10) == 5  # N13
    q = 1.0
    x = math.log(2) * 1000 * 4180 * q / (1.0 * 1.0)  # exponent -ln 2
    assert math.isclose(physics.outflow_excess_k(40, 1.0, 1.0, x, q), 20)  # N14
    assert physics.outflow_excess_k(40, 1, 1, 10, 0) is None
    assert physics.melt_cap_kg(3_340_000) == 10 and physics.melt_cap_kg(3_340_000, 4) == 4  # N15
    assert physics.array_bytes(800_000, 4) == 12_800_000  # N16
    assert physics.array_bytes(800_000, 32, months=12) == 1_228_800_000


def test_unknown_flux_is_not_zero():
    with pytest.raises(ValueError):
        physics.water_balance_m3(1000, 0.01, 0.003, 2, 0, None, 4, 1)
    assert physics.advective_heat_w(None, 50, 10) is None


# -- integration on a generated world -----------------------------------------------------------
def _hash(a) -> str:
    return hashlib.sha1(np.ascontiguousarray(a).tobytes()).hexdigest()


@pytest.fixture(scope="module")
def world(hist_project):
    catalog.invalidate(hist_project)
    return hist_project


def test_T56_read_only_and_T58_deterministic(world):
    keys = ("elevation_m", "precipitation_mm_yr", "river_mask", "temperature_mean_c")
    before = {k: _hash(world.layer(k)) for k in keys}
    bio = _hash(world.biomes.layers["dominant_biome"])
    a = catalog.build(world)
    catalog.invalidate(world)
    b = catalog.build(world)
    assert {k: _hash(world.layer(k)) for k in keys} == before
    assert _hash(world.biomes.layers["dominant_biome"]) == bio
    assert a is not b
    assert np.array_equal(a["display"], b["display"])
    assert a["summary"] == b["summary"]
    assert {h: [r["type"] for r in v] for h, v in a["records"].items()} == {
        h: [r["type"] for r in v] for h, v in b["records"].items()
    }


def test_areas_never_exceed_the_hex_and_partition_adds_up(world):
    cat = catalog.build(world)
    A = world.layout.hex_area_km2 * 1e6
    for hx, recs in cat["records"].items():
        part = sum(r["area_m2"] or 0 for r in recs
                   if r["status"] == "actual" and r["area_method"] == "unit_partition")  # fmt: skip
        assert part <= 2 * cat["land_area_m2"][hx] + 1  # surface + habitat partitions
        for r in recs:
            assert r["area_m2"] is None or 0 <= r["area_m2"] <= A * (1 + 1e-9)
            if r["status"] == "potential":
                assert r["area_m2"] is None  # potential is never counted in area


def test_summary_and_genlog_section(world):
    s = catalog.summary(world)
    assert set(s) >= {"present_types", "blocked_inputs", "actual_hexes"}
    assert "thaw_history_supported" in s["blocked_inputs"]


def test_T75_map_modes_and_legend(world):
    from hexworld import views

    v = views.VIEWS["biomes"]
    shape = world.biomes.layers["dominant_biome"].shape
    for mode in ("sub_surface", "sub_local", "sub_geo", "sub_cryo"):
        assert mode in [o.id for o in v.modes]
        rgb = v.render(world, mode, frozenset({"coast", "sub_potential"}))
        assert rgb.shape == (*shape, 3) and rgb.dtype == np.uint8
        assert v.legend(world, mode)
        for layer in v.vectors(world, mode, frozenset({"sub_potential"})):
            assert len(layer.x) == len(layer.y) > 0
    assert v.vectors(world, "dominant", frozenset()) == []


def test_T61_T63_T72_passport_blocks(world):
    from hexworld.hex_report import hex_report

    land = np.argwhere(world.hydro.layers["land_mask"])
    sea = np.argwhere(world.hydro.layers["ocean_mask"])
    r, c = land[len(land) // 2]
    rep = hex_report(world, int(c), int(r))
    keys = [s.key for s in rep.sections]
    assert keys.index("geo_place") < keys.index("relief")
    place = dict(rep.section("geo_place").rows)
    assert "Материк / остров" in place and "Литосферная плита" in place
    assert "Акватория" not in place
    sub = dict(rep.section("subbiomes").rows)
    assert "Родительский биом (5.0)" in sub
    r, c = sea[len(sea) // 2]
    rep = hex_report(world, int(c), int(r))
    place = dict(rep.section("geo_place").rows)
    assert place["Материк / остров"].startswith("не применимо")  # open ocean: mainland N/A
    assert "Акватория" in place
    # no wonder catalogue on a big world: a distinct "not built" message, not "no objects"
    from hexworld import geo_passport as gp

    old = gp.WONDER_BUILD_ON_CLICK_MAX_HEX
    saved = getattr(world, "_wonder_catalog", None)
    try:
        gp.WONDER_BUILD_ON_CLICK_MAX_HEX = 0
        world._wonder_catalog = None
        rows = dict(gp.object_rows(world, int(c), int(r), world.hex_info(int(c), int(r))))
        assert "каталог ещё не построен" in rows.get("Чудеса природы", "")
    finally:
        gp.WONDER_BUILD_ON_CLICK_MAX_HEX = old
        world._wonder_catalog = saved


def test_T68_nearby_volcano_is_not_in_the_hex(world):
    from hexworld import geo_passport as gp

    data, _ = gp._wonder_index(world)
    feats = data["cat"]["features"]
    pts = [feats[i] for i in data["points"]]
    if not pts:
        pytest.skip("no point features in this world")
    f = pts[0]
    w = world.layout.width
    hx = int(f["hex"])
    col, row = hx % w, hx // w
    inside, near, _ = gp._wonders_at(world, col, row)
    assert any(gp.wonder_title(f) in t for t in inside)
    nb = C.neighbours(w, world.layout.height)[hx]
    j = int(nb[nb >= 0][0])
    inside2, near2, _ = gp._wonders_at(world, j % w, j // w)
    if hx not in [int(x) for i in data["by_hex"].get(j, []) for x in [feats[i]["hex"]]]:
        assert all(gp.wonder_title(f) not in t for t in inside2)
        assert any(gp.wonder_title(f) in t for t in near2)


def test_hex_panel_shows_new_sections_for_old_prefs(monkeypatch):
    from hexworld import saved_worlds as sw
    from hexworld.gui import hex_panel as hp

    monkeypatch.setattr(sw, "load_prefs", lambda: {"hex_sections": ["relief"]})
    shown = hp.shown_sections()
    assert {"geo_place", "geo_objects", "subbiomes", "relief"} <= shown
    assert "climate" not in shown  # the old choice is kept
    monkeypatch.setattr(
        sw,
        "load_prefs",
        lambda: {"hex_sections": ["relief"], "hex_sections_seen": sorted(hp.SECTION_TITLES)},
    )
    assert hp.shown_sections() == {"relief"}  # a choice made after 6.1.5 is respected


def test_T73_gui_warms_the_catalogue_off_the_gui_thread(hist_project, monkeypatch):
    import os

    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from hexworld.gui.app import MainWindow

    _app = QApplication.instance() or QApplication([])
    monkeypatch.delenv("HEXWORLD_NO_WARMUP", raising=False)
    catalog.invalidate(hist_project)
    w = MainWindow()
    w._warm_caches(hist_project)
    job = w._warm_jobs[-1]
    assert job.wait(300_000)
    assert getattr(hist_project, catalog.CACHE_ATTR, None) is not None
    w.show_hex_panel(10, 10)
    w.close()
