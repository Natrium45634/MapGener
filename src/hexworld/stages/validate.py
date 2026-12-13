"""Stage ``validate``: structural checks of a generated or loaded project."""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .. import hexgrid
from .raster import component_table, neighbor_index

TINY_FRAGMENT_HEXES = 3


def validate_project(project) -> dict:
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict = {}
    layout = project.layout
    plate_id = project.layer("plate_id")
    n_plates = len(project.plates)

    # 1. every hex belongs to exactly one existing plate
    if plate_id.shape != (layout.height, layout.width):
        errors.append("plate_id shape does not match the hex grid")
    in_range = bool(plate_id.min() >= 0 and plate_id.max() < n_plates)
    checks["all_hexes_assigned"] = in_range
    if not in_range:
        errors.append("plate_id refers to a non-existent plate")

    # 2. connectivity within the window
    _labels, comp_plate, size, touches, largest = component_table(plate_id, layout)
    detached = ~touches & ~largest
    checks["plates_in_view"] = int(np.unique(plate_id).size)
    checks["components"] = int(size.size)
    checks["detached_components"] = int(detached.sum())
    checks["edge_split_components"] = int((touches & ~largest).sum())
    if detached.any():
        errors.append(
            f"{int(detached.sum())} plate fragment(s) are disconnected inside the window "
            f"(plates {sorted(set(comp_plate[detached].tolist()))[:8]})"
        )
    tiny = (size <= TINY_FRAGMENT_HEXES) & ~largest
    checks["tiny_fragments"] = int(tiny.sum())
    if tiny.sum() > max(3, 0.0005 * plate_id.size):
        errors.append(f"{int(tiny.sum())} tiny plate fragments - mass single-hex artefacts")
    elif tiny.any():
        warnings.append(
            f"{int(tiny.sum())} tiny fragment(s) at the window edge (plates continuing outside)"
        )

    # 3. boundary graph == plate adjacency
    edges = project.boundaries
    expected = 0
    flat = plate_id.ravel()
    for d in hexgrid.HALF_DIRECTIONS:
        nb, valid = neighbor_index(layout, d)
        expected += int(np.count_nonzero(valid.ravel() & (flat[nb.ravel()] != flat)))
    checks["boundary_edges"] = len(edges)
    if expected != len(edges):
        errors.append(f"boundary graph has {len(edges)} edges, adjacency implies {expected}")
    if len(edges):
        if (
            not layout.inside(edges.col_a, edges.row_a).all()
            or not layout.inside(edges.col_b, edges.row_b).all()
        ):
            errors.append("boundary edge refers to a hex outside the grid")
        else:
            pa = plate_id[edges.row_a, edges.col_a]
            pb = plate_id[edges.row_b, edges.col_b]
            if not (np.array_equal(pa, edges.plate_a) and np.array_equal(pb, edges.plate_b)):
                errors.append("boundary edge plates do not match plate_id")
            if not np.all(edges.plate_a < edges.plate_b):
                errors.append("boundary edges must satisfy plate_a < plate_b")
            dist = hexgrid.offset_distance(edges.col_a, edges.row_a, edges.col_b, edges.row_b)
            if not np.all(dist == 1):
                errors.append("boundary edge joins hexes that do not share an edge")
            norm = np.hypot(edges.normal_x, edges.normal_y)
            if not np.allclose(norm, 1.0, atol=1e-4):
                errors.append("boundary normals are not unit vectors")
            speed2 = edges.vrel_x.astype(np.float64) ** 2 + edges.vrel_y.astype(np.float64) ** 2
            comp2 = edges.vn.astype(np.float64) ** 2 + edges.vt.astype(np.float64) ** 2
            if not np.allclose(speed2, comp2, rtol=1e-3, atol=1e-2):
                errors.append("vn/vt do not decompose the relative velocity")

    # 4. numeric sanity of layers
    for name, arr in project.layers.items():
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            errors.append(f"layer {name} contains non-finite values")
    for name in ("uplift", "rifting", "subduction", "volcanism", "seismicity"):
        arr = project.layer(name)
        if arr.min() < 0.0 or arr.max() > 1.0:
            errors.append(f"layer {name} is outside [0, 1]")

    # 5. world-level connectivity on the reference raster (model area)
    ref = project.cache.get("reference")
    if ref is not None and ref.plate is not None:
        split = []
        edge = np.zeros(ref.plate.shape, dtype=bool)
        edge[0, :] = edge[-1, :] = edge[:, 0] = edge[:, -1] = True
        for pid in np.unique(ref.plate[ref.in_sim]):
            labels, count = ndimage.label(ref.plate == pid)
            if count < 2:
                continue
            sizes = np.bincount(labels.ravel(), minlength=count + 1)[1:]
            on_edge = np.zeros(count + 1, dtype=bool)
            on_edge[labels[edge]] = True
            # pieces cut off by the raster rectangle may join outside it: ignore them
            inner = ~on_edge[1:] & (sizes > 2)
            inner[np.argmax(sizes)] = False
            if inner.any():
                split.append(int(pid))
        checks["world_split_plates"] = len(split)
        if split:
            warnings.append(
                f"plates {split[:8]} are disconnected on the world reference raster "
                "(lower plates.warp_strength to avoid this)"
            )

    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks}


def validate_geo(project) -> dict:
    """Structural checks of the v2.0 data (continental blocks, relief, sea, land)."""
    from .sea import label_mask

    geo = project.geo
    layout = project.layout
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict = {}
    shape = (layout.height, layout.width)
    for name, arr in geo.layers.items():
        if arr.shape != shape:
            errors.append(f"layer {name} has shape {arr.shape}, expected {shape}")
        if np.issubdtype(arr.dtype, np.floating) and not np.isfinite(arr).all():
            errors.append(f"layer {name} contains non-finite values")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "checks": checks}

    elev = geo.layers["macro_elevation_m"]
    land = geo.layers["land_mask"]
    land_id = geo.layers["landmass_id"]
    block_id = geo.layers["continental_block_id"]
    fraction = geo.layers["continental_fraction"]
    shelf = geo.layers["shelf_mask"]

    # land is derived from elevation and sea level only
    if not np.array_equal(land, elev > np.float32(geo.sea_level_m)):
        errors.append("land_mask is not (macro_elevation_m > sea_level_m)")
    if not np.array_equal(land_id >= 0, land):
        errors.append("landmass_id must be >= 0 exactly on land hexes")
    if fraction.min() < 0.0 or fraction.max() > 1.0:
        errors.append("continental_fraction is outside [0, 1]")
    if not np.array_equal(block_id >= 0, fraction >= 0.5):
        errors.append("continental_block_id must cover exactly continental_fraction >= 0.5")
    if np.any(shelf & land):
        errors.append("shelf_mask overlaps land")
    if np.any(shelf & (fraction < 0.5)):
        errors.append("shelf_mask lies on oceanic crust")

    # ids are exactly the edge-connected components
    for name, ids, table in (
        ("landmass_id", land_id, geo.landmasses),
        ("continental_block_id", block_id, geo.blocks),
    ):
        relabelled, sizes = label_mask(ids >= 0, layout)
        if not np.array_equal(relabelled, ids):
            errors.append(f"{name} is not the set of edge-connected components")
        if len(table) != sizes.size:
            errors.append(f"{name}: {len(table)} table rows for {sizes.size} components")
    checks["landmasses"] = len(geo.landmasses)
    checks["continental_blocks"] = len(geo.blocks)

    # fringe: land that lives in one- or two-hex specks
    n_land = int(land.sum())
    if n_land:
        sizes = np.array([m["hexes"] for m in geo.landmasses])
        speck = int(sizes[sizes <= 2].sum())
        checks["speck_land_share"] = round(speck / n_land, 5)
        checks["speck_landmasses"] = int((sizes <= 2).sum())
        if speck / n_land > 0.02:
            warnings.append(
                f"{100 * speck / n_land:.1f} % of land hexes are 1-2 hex specks (coast fringe)"
            )
    checks["land_fraction_viewport"] = round(float(land.mean()), 5)
    checks["sea_level_m"] = geo.sea_level_m
    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks}


def validate_history(project) -> dict:
    """Structural and physical checks of the v3.0 data of the selected epoch."""
    from .sea import label_mask

    hist = project.hist
    layout = project.layout
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict = {}
    shape = (layout.height, layout.width)
    for name, arr in hist.layers.items():
        if arr.shape != shape:
            errors.append(f"layer {name} has shape {arr.shape}, expected {shape}")
    if errors:
        return {"ok": False, "errors": errors, "warnings": warnings, "checks": checks}
    nan_ok = {
        "orogen_age_ma",
        "basement_age_ma",  # 6.1.1: NaN = no province (oceanic crust)
        "inherited_orogeny_age_ma",  # NaN = no inherited belt at the hex
        "last_tectonic_ma",
        "volcanic_age_ma",
        "volcano_summit_m",
        "continentality_km",
    }
    for name, arr in hist.layers.items():
        if np.issubdtype(arr.dtype, np.floating) and name not in nan_ok:
            if not np.isfinite(arr).all():
                errors.append(f"layer {name} contains non-finite values")
    elev = hist.layers["elevation_m"]
    land = hist.layers["land_mask"]
    ids = hist.layers["landmass_id"]
    cap = project.config.mountains.max_elevation_m
    # v4.6: the ocean is the below-datum ground connected to the world ocean, so land may
    # lie below the sea level; the sea may never lie above it
    if (~land & (elev > np.float32(hist.sea_level_m))).any():
        errors.append("a sea hex lies above the sea level")
    if not np.array_equal(ids >= 0, land):
        errors.append("landmass_id must be >= 0 exactly on land hexes")
    if not np.array_equal(label_mask(land, layout)[0], ids):
        errors.append("landmass_id is not the set of edge-connected components")
    if float(elev.max()) > cap + 0.5:
        errors.append(f"elevation exceeds the absolute limit of {cap:g} m")
    for name in ("erosion_total_m", "sediment_thickness_m"):
        if float(hist.layers[name].min()) < 0.0:
            errors.append(f"{name} is negative")
    for name in ("volcanic_potential", "rock_resistance", "continental_fraction"):
        a = hist.layers[name]
        if float(a.min()) < 0.0 or float(a.max()) > 1.0:
            errors.append(f"{name} is outside [0, 1]")
    if project.geo is not None:
        expected = elev - project.geo.layers["macro_elevation_m"]
        if not np.allclose(hist.layers["delta_elevation_m"], expected, atol=0.01):
            errors.append("delta_elevation_m is not elevation_m - base_macro_elevation_m")
        if hist.sea_level_m != project.geo.sea_level_m:
            errors.append("v3 and v2 use different sea levels")
    n_plates = len(project.plates)
    owner = hist.layers["plate_id_epoch"]
    if owner.min() < 0 or owner.max() >= n_plates:
        errors.append("plate_id_epoch refers to a non-existent plate")
    times = [e["time_ma"] for e in hist.events]
    if times != sorted(times):
        errors.append("events are not ordered by time")
    if len({e["id"] for e in hist.events}) != len(hist.events):
        errors.append("event ids are not unique")
    if any(not 0.0 <= e["time_ma"] <= hist.duration_ma + 1e-6 for e in hist.events):
        errors.append("an event lies outside the simulated time span")
    peaks = {p["id"] for p in hist.plan["peaks"]}
    for item in hist.plan["passes"]:
        if not set(item["between_peaks"]) <= peaks:
            errors.append("a pass refers to a peak that does not exist")
            break
    checks.update(
        epoch_time_ma=hist.epoch_time_ma,
        epochs=len(hist.epochs),
        events=len(hist.events),
        mountain_systems=len(hist.plan["systems"]),
        volcanoes=len(hist.volcanoes),
        max_elevation_m=float(elev.max()),
        land_fraction_viewport=round(float(land.mean()), 5),
    )
    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks}


def validate_hydro(project) -> dict:
    """Invariants of v4: one surface, acyclic routing, non-negative water and sediment."""
    from .sea import label_mask

    h = project.hydro
    layout = project.layout
    L = h.layers
    errors: list[str] = []
    checks: dict = {}
    shape = (layout.height, layout.width)
    nan_ok = {
        "lake_level_m",
        "lake_depth_m",
        "lake_level_m_hydrology",  # 1.28: lakes before the subglacial reconciliation
        "lake_depth_m_hydrology",
        # coast drivers exist only at the coast (NaN = not a coast hex, not zero)
        "wave_exposure",
        "tidal_range_m",
        "shelf_width_km",
        "sea_surface_temperature_c",
        "lake_surface_level_m",
        "water_surface_level_m",
    }
    for name, arr in L.items():
        if arr.shape != shape:
            errors.append(f"layer {name} has shape {arr.shape}, expected {shape}")
        elif (
            np.issubdtype(arr.dtype, np.floating)
            and name not in nan_ok
            and not np.isfinite(arr).all()
        ):
            errors.append(f"layer {name} contains non-finite values")
    if errors:
        return {"ok": False, "errors": errors, "warnings": [], "checks": checks}
    z = L["elevation_m"]
    if L["post_erosion_elevation_m"] is not z:
        errors.append("post_erosion_elevation_m and elevation_m are different arrays")
    if (~L["land_mask"] & (z > np.float32(h.sea_level_m))).any():
        errors.append("a sea hex of the final surface lies above the sea level")
    if "ocean_mask" in L:
        parts = L["ocean_mask"].astype(int) + L["inland_water_mask"] + L["dry_land_mask"]
        if not np.array_equal(parts, np.ones_like(parts)):
            errors.append("ocean / inland water / dry land are not mutually exclusive and complete")
        if not np.array_equal(L["land_mask"], ~L["ocean_mask"]):
            errors.append("land_mask is not the complement of ocean_mask")
        wd = L["water_depth_m"]
        if not np.isfinite(wd).all() or float(wd.min()) < 0.0:
            errors.append("water_depth_m must be finite and >= 0")
        checks["below_sea_level_land_hexes"] = int(L["below_sea_level_land_mask"].sum())
    if not np.array_equal(label_mask(L["land_mask"], layout)[0], L["landmass_id"]):
        errors.append("landmass_id is not the set of edge-connected land components")
    for name in (
        "precipitation_mm_yr",
        "runoff_mm_yr",
        "discharge_m3_s",
        "v4_erosion_m",
        "v4_deposition_m",
        "sediment_thickness_m",
        "actual_evapotranspiration_mm_yr",
        "potential_evapotranspiration_mm_yr",
        "flow_accumulation_area_km2",
    ):
        if float(L[name].min()) < 0.0:
            errors.append(f"{name} is negative")
    dry_land = L["land_mask"] & (L["lake_id"] < 0)  # lakes may evaporate their inflow
    if np.any(
        L["actual_evapotranspiration_mm_yr"][dry_land] > L["precipitation_mm_yr"][dry_land] + 1e-3
    ):
        errors.append("actual evaporation exceeds precipitation on land")
    rc = L["flow_receiver"].ravel()
    n = rc.size
    # acyclic: following receivers from every cell ends at an outlet within n steps
    depth = 0
    cur = np.arange(n)
    while depth <= n:
        nxt = rc[cur]
        if np.array_equal(nxt, cur):
            break
        cur = nxt
        depth += 1
    if depth > n:
        errors.append("the flow graph contains a cycle")
    checks["longest_flow_path_hexes"] = depth
    q = L["discharge_m3_s"].ravel()
    lake = L["lake_id"].ravel() >= 0
    if "lake_body_id" in L:  # 1.28: a hex partly under a lake body loses its surface water
        lake = lake | (L["lake_body_id"].ravel() >= 0)
    land = L["land_mask"].ravel()
    nz = (rc != np.arange(n)) & land & ~lake
    losing = L["channel_loss_m3_s"].ravel() > 0  # dry-climate channels lose water
    ups = (
        nz
        & ~lake[rc]
        & land[rc]
        & (q[rc] + 1e-6 < q * 0.999)
        & ~L["endorheic_mask"].ravel()
        & ~losing[rc]
    )
    checks["discharge_decreases_downstream"] = int(ups.sum())
    if ups.sum() > 0:
        errors.append(f"discharge decreases downstream at {int(ups.sum())} hexes outside lakes")
    if L["river_mask"].any() and float(L["flow_accumulation_area_km2"][L["river_mask"]].min()) < (
        project.config.hydrology.river_min_upstream_hexes * layout.hex_area_km2 - 1e-3
    ):
        errors.append("a river hex drains less than the minimum upstream area")
    if L["river_mask"].any() and float(L["discharge_m3_s"][L["river_mask"]].min()) < (
        project.config.hydrology.river_min_discharge_m3_s - 1e-6
    ):
        errors.append("a river hex has less than the river threshold discharge")
    b = h.budget
    if b:
        closure = abs(b.get("closure_error_m3", 0.0))
        checks["sediment_budget_closure_m3"] = closure
        if closure > 1e-6 * max(b.get("fluvial_eroded_m3", 0.0), 1.0):
            errors.append("the sediment budget does not close")
    checks.update(
        rivers=len(h.river_systems),
        lakes=len(h.lakes),
        land_fraction=round(float(L["land_mask"].mean()), 5),
    )
    return {"ok": not errors, "errors": errors, "warnings": [], "checks": checks}


def validate_env(project) -> dict:
    """Invariants of v4.5: no NaN on valid land, physical soil limits, closed water budget."""
    e = project.env
    L, M = e.layers, e.monthly
    hydro = project.hydro.layers
    land = hydro["land_mask"] & (hydro["lake_id"] < 0)
    soil = L["soil_present"]
    errors: list[str] = []
    checks: dict = {}
    for name, arr in M.items():
        if not np.isfinite(arr[:, land]).all():
            errors.append(f"{name} has non-finite values on land")
        if name != "temperature_monthly_c" and float(np.nanmin(arr)) < -1e-6:
            errors.append(f"{name} is negative")
    tex = L["sand_frac"][soil] + L["silt_frac"][soil] + L["clay_frac"][soil]
    checks["texture_sum_max_error"] = float(np.abs(tex - 1.0).max()) if tex.size else 0.0
    if tex.size and checks["texture_sum_max_error"] > 1e-5:
        errors.append("sand + silt + clay != 1 on soil")
    if soil.any():
        wp, fc, por = (
            L[k][soil] for k in ("wilting_point_vol", "field_capacity_vol", "porosity_vol")
        )
        if not ((wp >= 0) & (wp < fc) & (fc <= por + 1e-6)).all():
            errors.append("0 <= PWP < FC <= porosity is violated")
    if np.isfinite(L["sand_frac"][~soil]).any():
        errors.append("texture is defined where there is no soil")
    if float(np.nanmin(L["awc_mm"])) < 0.0 or float(np.nanmin(L["soil_depth_m"])) < 0.0:
        errors.append("negative AWC or soil depth")
    wb = e.summary["water_balance"]
    checks["water_residual_mm"] = wb["max_abs_residual_mm"]
    if wb["max_abs_residual_mm"] > max(wb["tolerance_mm"], 1e-6):
        errors.append("the monthly water balance does not close")
    mc = e.summary["month_check"]
    checks.update(mc)
    if mc["max_rel_precip_sum_error"] > 1e-6 or mc["max_abs_annual_temperature_error_c"] > 1e-3:
        errors.append("the months do not add up to the seasons / the annual mean")
    return {"ok": not errors, "errors": errors, "warnings": [], "checks": checks}


def validate_topo(project) -> dict:
    """Invariants of v4.7: area closure, conserved precipitation, closed unit water budget."""
    t = project.topo
    U, L, s = t.units, t.layers, t.summary
    errors: list[str] = []
    warnings: list[str] = []
    checks: dict = {
        "area_closure_max_error": s["area_closure_max_error"],
        "precipitation_conservation_max_rel": s["precipitation_conservation_max_rel"],
        "water_budget_max_residual_mm": s["water_budget_max_residual_mm"],
        "spinup_converged_share": s["spinup_converged_share"],
    }
    if s["area_closure_max_error"] > 1e-9:
        errors.append("f_dry + f_lake + f_ocean != 1")
    if s["precipitation_conservation_max_rel"] > 1e-6:
        errors.append("the redistributed precipitation of a hex is not conserved")
    if s["water_budget_max_residual_mm"] > 1e-6:
        errors.append("the water balance of the terrain units does not close")
    off = U["hex_offsets"]
    if off[0] != 0 or off[-1] != U["unit_hex"].size or (np.diff(off) < 0).any():
        errors.append("hex_offsets is not a valid CSR index of the units")
    w = np.bincount(U["unit_hex"], weights=U["unit_weight_hex"].astype(np.float64),
                    minlength=off.size - 1)  # fmt: skip
    sampled = np.diff(off) > 0
    checks["unit_weight_max_error"] = float(np.abs(w[sampled] - 1.0).max()) if sampled.any() else 0
    if checks["unit_weight_max_error"] > 1e-5:
        errors.append("the unit weights of a hex do not sum to 1")
    dry = U["unit_surface_type"] == 0
    for name in ("temperature_c", "precip_mm", "pet_mm", "swe_mm", "radiation_mj_m2_day"):
        if not np.isfinite(U[name][:, dry]).all():
            errors.append(f"unit field {name} has non-finite values on dry land")
        if name != "temperature_c" and U[name].size and float(U[name].min()) < -1e-4:
            errors.append(f"unit field {name} is negative")
    share = sum(v for k, v in L.items() if k.startswith("belt_share_"))
    land = L["topo_dry_fraction"] > 0
    checks["belt_share_max_error"] = float(np.abs(share[land] - 1.0).max()) if land.any() else 0
    if checks["belt_share_max_error"] > 1e-4:
        errors.append("the thermal belt shares of the dry land do not sum to 1")
    if s["spinup_converged_share"] < 0.99:
        warnings.append("the water spin-up did not converge on >1% of the dry units")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks}


def validate_biomes(project) -> dict:
    """Invariants of v5.0: fractions close, cover closes, cryosphere mass closes, IDs valid."""
    from ..biomes.registry import BIOMES, validate_registry

    b = project.biomes
    s = b.summary
    errors: list[str] = list(validate_registry())
    cs = s.get("cryosphere", {})
    warnings: list[str] = []
    checks = {
        "fraction_sum_max_error": s["fraction_sum_max_error"],
        "cover_sum_max_error": s["cover_sum_max_error"],
        "cryo_relative_residual": cs.get("relative_residual"),
        "cryo_status": cs.get("status"),
        "cryo_revision": cs.get("revision"),
    }
    if s["fraction_sum_max_error"] > 1e-5:
        errors.append("the biome fractions of a hex do not sum to its area")
    if s["cover_sum_max_error"] > 1e-5:
        errors.append("the cover fractions of a unit do not sum to 1")
    if cs.get("schema") is None:
        # a world built before the unified cryosphere (CRYO-FIX-01): its glacier fields
        # mixed two models; shown, but marked
        warnings.append("legacy_inconsistent: cryosphere from before the unification")
    else:
        if (cs.get("relative_residual") or 0.0) > 1e-9:
            errors.append("the snow / firn / ice mass budget does not close")
        if cs.get("status") in ("NUMERICAL_FAILURE", "UNKNOWN_FORCING"):
            errors.append(f"cryosphere status {cs.get('status')}")
        elif cs.get("status") in ("MAX_YEARS_NOT_CONVERGED", "BUDGET_STOP", "QUASI_STEADY"):
            warnings.append(f"cryosphere not converged ({cs.get('status')})")
        if cs.get("ice_without_form_units", 0):
            errors.append("ice cover without a body form (CRYO-05)")
        # U48: every consumer must read the published revision, never a stale snapshot
        e = getattr(project, "earth", None)
        e_ice = e.summary.get("ice", {}) if e is not None else {}
        if cs.get("owner") == "earth_v53" and e_ice.get("revision") != s.get("cryo_revision_used"):
            errors.append(
                f"stale cryosphere revision: biomes read {s.get('cryo_revision_used')}, "
                f"the Earth stage publishes {e_ice.get('revision')}"
            )
    fr = b.fractions
    if fr["biome"].size and int(fr["biome"].max()) >= len(BIOMES):
        errors.append("unknown biome code")
    if (fr["fraction"] < 0).any():
        errors.append("negative biome fraction")
    if int(b.layers["dominant_biome"].max()) >= len(BIOMES):
        errors.append("unknown dominant biome code")
    if (np.nan_to_num(b.layers["ice_thickness_m"]) < 0).any():
        errors.append("negative ice thickness")
    return {"ok": not errors, "errors": errors, "warnings": warnings, "checks": checks}


def validate_resources(project) -> dict:
    """Invariants of v5.2: finite non-negative bodies, grades 0..1, contained <= ore,
    element ledgers close, NoData off the soil, unique ids."""
    r = project.resources
    s = r.summary
    errors: list[str] = []
    ids = [x["deposit_id"] for x in r.catalog["systems"]]
    if len(ids) != len(set(ids)):
        errors.append("duplicate deposit ids")
    bids = [b["body_id"] for b in r.catalog["bodies"]]
    if len(bids) != len(set(bids)):
        errors.append("duplicate body ids")
    for b in r.catalog["bodies"]:
        vals = [b["ore_t"], b["volume_m3"], *b["axes_m"]]
        if not all(np.isfinite(v) and v >= 0 for v in vals):
            errors.append(f"body {b['body_id']}: negative / non-finite geometry or mass")
            break
        bad = [el for el, g in b["grades"].items() if not el.endswith("_mg_per_l")
               and not 0.0 <= g <= 1.0]  # fmt: skip
        if bad:
            errors.append(f"body {b['body_id']}: grade outside 0..1 ({bad})")
            break
        if b["shape"] != "evaporite_bed" and sum(b["contained_t"].values()) > b["ore_t"] * (
            1 + 1e-9
        ):
            errors.append(f"body {b['body_id']}: contained mass above the ore mass")
            break
    worst = max((v["max_relative_residual"] for v in s["element_budget_over_soil_age"].values()),
                default=0.0)  # fmt: skip
    if worst > 1e-9:
        errors.append(f"soil element ledger residual {worst:.2e}")
    for el, led in s["erosion_transport_ledger"].items():
        if abs(led["residual_kg_yr"]) > 1e-6 * max(led["eroded_kg_yr"], 1.0):
            errors.append(f"erosion transport ledger of {el} does not close")
    for el, led in s["placer_ledger"].items():
        if abs(led["residual_t"]) > 1e-6 * max(led["released_t"], 1e-9):
            errors.append(f"placer ledger of {el} does not close")
    L = r.layers
    soil = project.env.layers["soil_present"].astype(bool)
    if np.isfinite(L["soil_ph"][~soil]).any():
        errors.append("soil chemistry outside the soil (must be NoData)")
    ph = L["soil_ph"][soil]
    if ph.size and (np.nanmin(ph) < 3.0 or np.nanmax(ph) > 10.5):
        errors.append("soil pH outside 3..10.5")
    checks = {"systems": s["systems"], "bodies": s["bodies"], "soil_ledger_worst": worst,
              "monthly_check": s.get("monthly_check")}  # fmt: skip
    return {"ok": not errors, "errors": errors, "warnings": [], "checks": checks}


def validate_earth(project) -> dict:
    """Invariants of v5.3a: closed heat budget, valid ranges, ice in the right realm."""
    e = project.earth
    L = e.layers
    s = e.summary
    errors: list[str] = []
    oc = (s.get("coupler") or {}).get("ocean") or {}
    checks = {
        "heat_relative_residual": float(oc.get("heat_relative_residual", 0.0)),
        "coupler_status": (s.get("coupler") or {}).get("status"),
    }
    if checks["heat_relative_residual"] > 1e-9:
        errors.append("v5.3: the mixed-layer heat budget does not close")
    ocean = project.hydro.layers["ocean_mask"].astype(bool)
    if "sst_monthly_c" in L:
        sst = L["sst_monthly_c"][:, ocean]
        if not np.isfinite(sst).all():
            errors.append("v5.3: non-finite SST on the ocean")
        if sst.size and float(sst.min()) < -1.9:
            errors.append("v5.3: SST below the freezing point of sea water")
    if "sea_ice_concentration_monthly" in L:
        c = L["sea_ice_concentration_monthly"].astype(np.float32)
        if (c < 0).any() or (c > 1.0001).any():
            errors.append("v5.3: sea-ice concentration outside [0, 1]")
        if (c[:, ~ocean] > 0).any():
            errors.append("v5.3: sea ice on land or on a lake")
        if (L["sea_ice_thickness_monthly_m"].astype(np.float32) < 0).any():
            errors.append("v5.3: negative sea-ice thickness")
    lake = (project.hydro.layers["lake_id"] >= 0) & ~ocean
    if (L["lake_ice_months"][~lake] > 0).any():
        errors.append("v5.3: lake ice outside lakes")
    return {"ok": not errors, "errors": errors, "warnings": [], "checks": checks}


def validate_atmosphere(project) -> dict:
    """Invariants of v5.4: closed vapour budget, no negative water, finite winds."""
    a = project.atmosphere
    errors: list[str] = []
    if not a.grid_fields:
        return {"ok": True, "errors": [], "warnings": ["v5.4 blocked"], "checks": {}}
    G = a.grid_fields
    months = a.summary.get("budget_months", [])
    worst = max((m.get("relative_residual", 0.0) for m in months), default=0.0)
    checks = {"vapour_budget_worst_relative_residual": worst}
    if worst > 1e-8:
        errors.append("v5.4: the monthly vapour budget does not close")
    # evaporation may be negative: dew / fog deposition onto cold water is booked as -E
    for k in ("column_vapor_kg_m2", "precipitation_mm"):
        if (G[k] < -1e-6).any():
            errors.append(f"v5.4: negative {k}")
    for k in ("wind_u_ms", "wind_v_ms", "slp_pa", "pressure_sfc_pa"):
        if not np.isfinite(G[k]).all():
            errors.append(f"v5.4: non-finite {k}")
    if (G["precip_components_mm"] < -1e-6).any():
        errors.append("v5.4: a negative rain component")
    for e in a.events:
        if e.get("budget_ledger", {}).get("residual_mm", 0.0) > 1e-6:
            errors.append(f"v5.4: event {e.get('event_id')} water does not close")
    return {"ok": not errors, "errors": errors, "warnings": [], "checks": checks}


def validate_volcanism(project) -> dict:
    """Invariants of v5.1: closed reservoir / lava / tephra / PDC / lahar budgets, ranges."""
    v = project.volcanism
    s = v.summary
    b = s.get("budgets", {})
    errors: list[str] = []
    rel = lambda a, d: abs(b.get(a, 0.0)) / max(b.get(d, 0.0), 1.0)  # noqa: E731
    checks = {
        "reservoir_relative_residual": s["reservoir_max_relative_residual"],
        "lava_relative_residual": rel("lava_residual_m3", "lava_injected_m3"),
        "tephra_relative_residual": rel("tephra_residual_kg", "tephra_source_kg"),
        "pdc_relative_residual": rel("pdc_residual_m3", "pdc_m3"),
        "lahar_relative_residual": rel("lahar_residual_m3", "lahar_m3"),
    }
    for k, val in checks.items():
        if val > 1e-6:
            errors.append(f"v5.1 mass budget does not close: {k} = {val:.2e}")
    L = v.layers
    for name in ("lava_fraction", "pdc_deposit_fraction", "lahar_fraction",
                 "volcanic_barren_fraction", "pdc_hazard_fraction"):  # fmt: skip
        a = np.nan_to_num(L[name])
        if (a < -1e-9).any() or (a > 1 + 1e-6).any():
            errors.append(f"{name} outside [0, 1]")
    if (np.nan_to_num(L["tephra_load_kg_m2"]) < 0).any():
        errors.append("negative tephra load")
    ocean = project.hydro.layers["ocean_mask"]
    if (np.nan_to_num(L["volcanic_barren_fraction"])[ocean] > 0).any():
        errors.append("volcanic barren land in the sea")
    if s["world_profile"] != "icy_world" and any(
        "cryovolcanic" in e.get("quality_flags", []) for e in v.events
    ):  # fmt: skip
        errors.append("cryovolcanism on a silicate world")
    ids = [e["event_id"] for e in v.events]
    if len(set(ids)) != len(ids):
        errors.append("duplicate eruption event ids")
    return {"ok": not errors, "errors": errors, "warnings": [], "checks": checks}


def validate_terrain(project) -> dict:
    """Invariants of v4.6: one finite surface, bedrock under sediment, kept continents."""
    t = project.terrain
    L = t.layers
    hist = project.hist
    errors: list[str] = []
    checks: dict = {}
    z = L["surface_elevation_m"]
    if not np.isfinite(z).all():
        errors.append("surface_elevation_m has non-finite values")
    sed = L["sediment_thickness_m"]
    if float(sed.min()) < -1e-3:
        errors.append("sediment_thickness_m is negative")
    if float((L["bedrock_elevation_m"] - z).max()) > 1e-2:
        errors.append("bedrock lies above the surface")
    marine = L["marine_floor_mask"]
    in_basin = L["basin_subsidence_m"] > 0.0
    shelf_hi = L["shelf_highs_m"] > 0.0 if "shelf_highs_m" in L else np.zeros_like(marine)
    untouched = ~marine & ~in_basin & ~shelf_hi & (np.abs(L["basin_delta_m"]) < 1e-6)
    diff = np.abs(z - hist.layers["elevation_m"])[untouched]
    checks["continental_max_change_m"] = float(diff.max()) if diff.size else 0.0
    if diff.size and checks["continental_max_change_m"] > 0.01:
        errors.append("v4.6 changed continental hexes outside its basins and shelf highs")
    sea = np.float32(hist.sea_level_m)
    if (L["ocean_mask_pre_v4"] & (z > sea)).any():
        errors.append("an ocean hex lies above the sea level")
    age = L["oceanic_crust_age_ma"][marine]
    if age.size and (not np.isfinite(age).all() or float(age.min()) < 0.0):
        errors.append("oceanic_crust_age_ma must be finite and >= 0 on the sea floor")
    checks["marine_hexes"] = int(marine.sum())
    checks["below_sea_not_ocean_hexes"] = int(((z <= sea) & ~L["ocean_mask_pre_v4"]).sum())
    return {"ok": not errors, "errors": errors, "warnings": [], "checks": checks}
