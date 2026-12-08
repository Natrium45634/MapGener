"""Lake inventory of the hexes (TZ Mountain lakes sections 5, 6, 10).

A hex of 541 km2 holds lakes of every size. The hydrology resolves the water bodies it
can see on the TG2 valley floors (``lake_body_id`` / ``lake_fraction``, from ~40 km2 up;
a hex is drawn as lake where the water covers half of it). The many lakes below that
size are added here as an expected population per size class, calibrated to HydroLAKES
(Messager et al. 2016; natural lakes, 541 km2 Earth cells, see docs/tg2/answer_1_28.md):
their abundance follows the drivers that make small lakes on the Earth - a bed scoured by
the ice of the last glacial maximum (the shields: 2 % of the land at 50-66 deg is lakes
of 0.1-40 km2), permafrost (thermokarst: 3 % at 66-90 deg), a humid climate and a flat
surface - not a quota per region.

Per hex (TZ section 6): ``lake_count``, ``lake_area_total_km2``, ``lake_fraction_total``,
``largest_lake_area_km2``, ``dominant_lake_type``, ``has_permanent_lake``,
``has_seasonal_lake``; the ids of the resolved bodies are ``lake_body_id`` (one per hex)
and the table ``lake_bodies``. Origin classes (section 5) and the reasons a depression
holds no lake (section 10) are kept for the diagnostics.
"""

from __future__ import annotations

import numpy as np

from ..rng import Stream

#: origin classes (``dominant_lake_type`` / ``lake_origin`` codes)
ORIGINS = (
    "none",
    "glacial_scour",  # rock basins of an ice-sheet bed (shields)
    "glacial_trough",  # overdeepened valley of a valley glacier (Alpine, fjord lakes)
    "cirque",  # small lakes of glaciated mountains (statistical)
    "moraine",  # dammed at the margin of the LGM ice
    "tectonic",  # rift, pull-apart, sag or foreland basin
    "volcanic",  # crater, caldera, lava dam
    "endorheic",  # closed intermontane / interior basin
    "fluvial",  # on a large river: aggradation dams, floodplain lakes
    "thermokarst",  # permafrost lowland (statistical)
    "seasonal_pan",  # dry closed basin: a pan wet in the rainy season
    "other",
)
CODE = {name: i for i, name in enumerate(ORIGINS)}

#: why a depression holds no lake (``lake_rejection_reason``)
REJECTIONS = (
    "none",
    "drained_valley_floor",  # a pit of the hex mean whose valley floors drain (a gorge)
    "sediment_filled",  # its sediment fills it within one glacial cycle: an alluvial plain
    "shallow",  # flood depth below the minimum lake depth
    "evaporated",  # a closed basin whose inflow evaporates: a dry pan
    "subglacial",  # under the ice sheet
)
REJECT = {name: i for i, name in enumerate(REJECTIONS)}

#: size classes of the statistical lakes (km2): HydroLAKES classes; the smallest one
#: (0.01-0.1) is below the HydroLAKES limit and extrapolated with the same power law
SMALL_CLASSES = ((0.01, 0.1), (0.1, 1.0), (1.0, 10.0), (10.0, 40.0))
#: area share of each class in the small-lake area (HydroLAKES 50-66 deg: 0.78 / 0.90 /
#: 0.72 % for 0.1-1 / 1-10 / 10-100 km2; 10-40 is 63 % of the last class for an equal
#: area per decade); the extrapolated class adds 0.7 of the next one (not in the total
#: compared with HydroLAKES)
CLASS_SHARE = (0.0, 0.365, 0.423, 0.212)
EXTRAPOLATED_SHARE = 0.7 * 0.365
#: mean lake area per class (km2), HydroLAKES 50-66 deg (area / count)
CLASS_MEAN_KM2 = (0.028, 0.276, 2.51, 22.0)

#: small-lake area fraction: F = F0 * wet * flat * (1 + K_GLACIAL g + K_PERMAFROST p),
#: against HydroLAKES (0.1-40 km2: 0.13 / 0.38 / 2.1 / 3.1 % of the land at 0-27 / 27-50 /
#: 50-66 / 66-90 deg, 0.24 % of the mountains at 27-66 deg). F0 and SLOPE_FLAT_M_KM are
#: fitted on the even seeds of the 1.28 ensemble (100x100, 360x240, 500x300) and checked
#: on the odd seeds; K_GLACIAL and K_PERMAFROST are kept from the shield / tundra bands
F0 = 0.0036
K_GLACIAL = 44.0
K_PERMAFROST = 50.0
F_PAN = 0.004  # seasonal pans of the dry closed basins
PERMANENT_ARIDITY = 0.5  # P / E_open below which a small or closed lake is seasonal
#: small lakes sit on flat ground (glacial plains, floodplains): the flatness falls with
#: the drainage slope between hexes to FLAT_FLOOR at SLOPE_FLAT_M_KM
SLOPE_FLAT_M_KM = 4.3
FLAT_FLOOR = 0.1
#: thermokarst lakes need a flat lowland of ice-rich sediment: none at a drainage slope
#: of 5 m/km and more (mountain permafrost is in rock and coarse debris)
SLOPE_THERMOKARST_M_KM = 5.0


def small_lake_fraction(aridity, glacial, permafrost, relief_m, land, slope_m_km=None):
    """Expected area share of the lakes of 0.1-40 km2 per hex, and of the seasonal
    pans; ``glacial`` and ``permafrost`` in [0, 1]; ``slope_m_km`` the drainage slope."""
    ai = np.nan_to_num(np.asarray(aridity, np.float64))
    wet = np.clip((ai - 0.2) / 0.8, 0.0, 1.0)
    flat = np.clip(1.0 - np.asarray(relief_m, np.float64) / 800.0, 0.25, 1.0)
    permafrost = np.asarray(permafrost, np.float64)
    if slope_m_km is not None:
        s = np.nan_to_num(np.asarray(slope_m_km, np.float64))
        flat = np.minimum(flat, np.clip(1.0 - s / SLOPE_FLAT_M_KM, FLAT_FLOOR, 1.0))
        permafrost = permafrost * np.clip(1.0 - s / SLOPE_THERMOKARST_M_KM, 0.0, 1.0)
    f = F0 * wet * flat * (1.0 + K_GLACIAL * glacial + K_PERMAFROST * permafrost)
    f = np.where(land, np.minimum(f, 0.3), 0.0)
    return f


def permafrost_index(temperature_mean_c):
    """0 at a mean annual air temperature of -2 degC, 1 at -8 degC and below."""
    return np.clip((-2.0 - np.asarray(temperature_mean_c, np.float64)) / 6.0, 0.0, 1.0)


def body_origins(bodies, scour_m, volcano, tectonic_basin, duration=None, relief_m=None):
    """Origin class of each resolved body (TZ section 5) from its deepest hex. Karst and
    landslide-dammed lakes are not modelled (no soluble-rock class, no landslides)."""
    out = []
    for b in bodies:
        c = int(b["deepest_cell"])
        depth = max(float(b["max_depth_m"]), 1e-6)
        if volcano is not None and bool(volcano[c]):
            o = "volcanic"
        elif scour_m is not None and float(scour_m[c]) >= max(0.3 * depth, 2.0):
            if relief_m is not None and float(relief_m[c]) >= 300.0:
                o = "glacial_trough"
            elif duration is not None and float(duration[c]) < 0.35:
                o = "moraine"  # near the ice margin: basins between end moraines
            else:
                o = "glacial_scour"
        elif tectonic_basin is not None and bool(tectonic_basin[c]):
            o = "tectonic"
        elif b.get("closed"):
            o = "endorheic"
        elif float(b.get("inflow_m3_s", 0.0)) >= 50.0:
            o = "fluvial"
        else:
            o = "other"
        out.append(o)
    return out


def build_inventory(hyd_layers: dict, bodies: list, cell_area_km2: float, drivers: dict, seed):
    """Per-hex lake fields of TZ section 6 and their summary.

    ``hyd_layers`` holds ``lake_fraction`` and ``lake_body_id`` (any shape, flattened);
    ``drivers``: ``land``, ``aridity``, ``glacial``, ``permafrost``, ``relief_m``,
    ``endorheic``, ``ice`` (bool: no surface lakes) per hex."""
    frac = np.asarray(hyd_layers["lake_fraction"], np.float64).ravel()
    body = np.asarray(hyd_layers["lake_body_id"], np.int64).ravel()
    n = frac.size
    land = np.asarray(drivers["land"], bool).ravel()
    ice = np.asarray(drivers.get("ice", np.zeros(n, bool)), bool).ravel()
    ai = np.nan_to_num(np.asarray(drivers["aridity"], np.float64).ravel())
    g = np.asarray(drivers["glacial"], np.float64).ravel()
    p = np.asarray(drivers["permafrost"], np.float64).ravel()
    relief = np.asarray(drivers["relief_m"], np.float64).ravel()
    endo = np.asarray(drivers["endorheic"], bool).ravel()
    free = land & ~ice
    slope = drivers.get("slope_m_km")
    slope = None if slope is None else np.asarray(slope, np.float64).ravel()
    f_small = small_lake_fraction(ai, g, p, relief, free, slope)
    if slope is not None:  # the thermokarst class needs the flat lowland too
        p = p * np.clip(1.0 - np.nan_to_num(slope) / SLOPE_THERMOKARST_M_KM, 0.0, 1.0)
    dry = ai < PERMANENT_ARIDITY
    f_pan = np.where(free & endo & dry, F_PAN * np.clip(1.0 - frac * 2.0, 0.0, 1.0), 0.0)
    # the small lakes share the hex with the resolved water: never above the dry rest
    ice_f = np.asarray(drivers.get("ice_fraction", np.zeros(n)), np.float64).ravel()
    room = np.clip(1.0 - frac - ice_f, 0.0, 1.0)
    f_small = np.minimum(f_small, 0.5 * room)
    u = Stream(str(seed), "lakes/small_counts").random(n * len(SMALL_CLASSES))
    u = u.reshape(len(SMALL_CLASSES), n)
    counts = np.zeros((len(SMALL_CLASSES), n), np.int64)
    for k, (share, mean) in enumerate(zip(CLASS_SHARE, CLASS_MEAN_KM2, strict=True)):
        if k == 0:
            share = EXTRAPOLATED_SHARE
        expected = f_small * share * cell_area_km2 / mean
        counts[k] = np.floor(expected + u[k]).astype(np.int64)  # stochastic rounding
    pans = np.floor(f_pan * cell_area_km2 / CLASS_MEAN_KM2[2] + u[2]).astype(np.int64)
    pans = np.where(f_pan > 0, np.maximum(pans, 1), 0)
    has_body = body >= 0
    area_body = frac * cell_area_km2
    area_small = f_small * cell_area_km2
    total_frac = np.minimum(frac + f_small + f_pan, 1.0)
    count = has_body.astype(np.int64) + counts[1:].sum(axis=0) + pans
    b_area = np.array([float(b["area_km2"]) for b in bodies] + [0.0])
    largest_small = np.zeros(n)
    for k in range(1, len(SMALL_CLASSES)):
        largest_small = np.where(counts[k] > 0, CLASS_MEAN_KM2[k], largest_small)
    largest = np.where(has_body, b_area[np.where(has_body, body, -1)], largest_small)
    origin_b = np.array([CODE[b.get("origin", "other")] for b in bodies] + [0], np.int64)
    glacial_small = np.where(relief >= 300.0, CODE["cirque"], CODE["glacial_scour"])
    small_type = np.where(
        g >= 0.3, glacial_small, np.where(p >= 0.3, CODE["thermokarst"], CODE["fluvial"])
    )
    dominant = np.where(
        has_body & (area_body >= area_small), origin_b[np.where(has_body, body, -1)], small_type
    )
    dominant = np.where(~has_body & (f_small <= 0) & (f_pan > 0), CODE["seasonal_pan"], dominant)
    dominant = np.where(total_frac > 0, dominant, CODE["none"])
    seasonal_b = np.array([bool(b.get("seasonal")) for b in bodies] + [False])
    permanent = (has_body & ~seasonal_b[np.where(has_body, body, -1)]) | (
        (counts[1:].sum(axis=0) > 0) & ~dry
    )
    seasonal = (
        (has_body & seasonal_b[np.where(has_body, body, -1)])
        | (pans > 0)
        | ((counts[1:].sum(axis=0) > 0) & dry)
    )
    layers = {
        "lake_count": np.minimum(count, 65535).astype(np.uint16),
        "lake_area_total_km2": (total_frac * cell_area_km2).astype(np.float32),
        "lake_fraction_total": total_frac.astype(np.float32),
        "largest_lake_area_km2": largest.astype(np.float32),
        "dominant_lake_type": dominant.astype(np.uint8),
        "has_permanent_lake": permanent,
        "has_seasonal_lake": seasonal,
        "small_lake_fraction": f_small.astype(np.float32),
    }
    land_area = max(float(land.sum()) * cell_area_km2, 1e-9)
    summary = {
        "resolved_bodies": int(len(bodies)),
        "lake_hex_bodies": int(sum(1 for b in bodies if b.get("lake_hexes", 0) > 0)),
        "resolved_area_km2": round(float(area_body[land].sum()), 1),
        "small_lake_area_km2": round(float(area_small[land].sum()), 1),
        "seasonal_pan_area_km2": round(float((f_pan * cell_area_km2)[land].sum()), 1),
        "lake_share_of_land_total": round(
            float(total_frac[land].sum()) * cell_area_km2 / land_area, 5
        ),
        "small_lakes_by_class": {
            f"{lo:g}-{hi:g}_km2": int(counts[k][land].sum())
            for k, (lo, hi) in enumerate(SMALL_CLASSES)
        },
        "small_lake_class_0.01-0.1_extrapolated": True,
        "origins": {o: int(sum(1 for b in bodies if b.get("origin") == o)) for o in ORIGINS[1:]},
    }
    return layers, summary


def rejection_reasons(n, drained_fill=None, valley_fill=None, depression=None, flood_depth=None,
                      body=None, dry_cells=(), subglacial=None):  # fmt: skip
    """Why a hex with a closed depression holds no lake (TZ section 10), uint8 codes of
    :data:`REJECTIONS`; the later cause wins."""
    r = np.zeros(n, np.uint8)
    if drained_fill is not None:
        r[np.asarray(drained_fill).ravel() > 0.01] = REJECT["drained_valley_floor"]
    if valley_fill is not None:
        r[np.asarray(valley_fill).ravel() > 0.01] = REJECT["sediment_filled"]
    if depression is not None and flood_depth is not None and body is not None:
        shallow = (
            (np.asarray(depression).ravel() >= 0)
            & (np.asarray(flood_depth).ravel() > 0.01)
            & (np.asarray(body).ravel() < 0)
        )
        r[shallow] = REJECT["shallow"]
    for c in dry_cells:
        r[int(c)] = REJECT["evaporated"]
    if subglacial is not None:
        r[np.asarray(subglacial, bool).ravel()] = REJECT["subglacial"]
    return r


SUBGLACIAL_ICE_M = 10.0
_RAW = ("lake_id", "lake_level_m", "lake_depth_m", "lake_fraction", "lake_body_id")


def _ice_share(ice):
    """Share of each cell under ice thicker than ``SUBGLACIAL_ICE_M``: an
    :class:`~hexworld.cryo.support.IceSupport` (body fraction, thickness on the body) or a
    legacy cell thickness array (the whole cell)."""
    if ice is None:
        return None
    if hasattr(ice, "thick_fraction"):
        return np.asarray(ice.thick_fraction(SUBGLACIAL_ICE_M), np.float64)
    return (np.asarray(ice, np.float64).ravel() > SUBGLACIAL_ICE_M).astype(np.float64)


def _body_fraction(ice, n):
    """Perennially frozen surface share of the cell: the ice body (any thickness) plus the
    standalone firn and perennial snow outside it when the canonical layers publish them.
    Open water cannot share that part of the cell surface."""
    if ice is None:
        return np.zeros(n)
    if hasattr(ice, "frozen_surface_share"):
        return np.asarray(ice.frozen_surface_share, np.float64)
    if hasattr(ice, "f"):
        return np.clip(np.asarray(ice.f, np.float64), 0.0, 1.0)
    return (np.asarray(ice, np.float64).ravel() > 0).astype(np.float64)


def reconcile_subglacial(hydro, ice) -> dict:
    """Lakes under the ice body of the canonical cryosphere are subglacial, not surface lakes.

    The hydrology runs before the ice spin-up; its lakes are kept as ``*_hydrology`` (the
    spin-up and every stage before it read those, so a reused and a fresh run agree). The
    lake and the ice body share a hex with unknown sub-hex positions, so the ice-covered
    lake area is only bounded (Fréchet: ``max(0, f_lake + f_ice - 1) .. min(f_lake, f_ice)``,
    CRYO-FIX-02 N03/N04). A body whose **lower** bound reaches half of its area is
    subglacial; one whose upper bound reaches it but not the lower is ``ice_contact
    uncertain`` and stays a surface lake (never removed on a guess). Idempotent."""
    from ..cryo.support import overlap_bounds

    L = hydro.layers
    for name in _RAW:
        if name in L and f"{name}_hydrology" not in L:
            L[f"{name}_hydrology"] = L[name].copy()
    if "lake_body_id_hydrology" not in L:
        return {"subglacial_bodies": 0}
    shape = L["lake_id"].shape
    body = L["lake_body_id_hydrology"].ravel().astype(np.int64)
    frac = L["lake_fraction_hydrology"].ravel().astype(np.float64)
    share = _ice_share(ice)
    share = np.zeros(frac.size) if share is None else share
    lo, hi = overlap_bounds(frac, share)
    bodies = getattr(hydro, "lake_bodies", []) or []
    nb = len(bodies)
    if nb == 0:
        return {"subglacial_bodies": 0}
    inb = body >= 0
    w = np.bincount(np.maximum(body, 0), frac * inb, nb)
    w_lo = np.bincount(np.maximum(body, 0), lo * inb, nb)
    w_hi = np.bincount(np.maximum(body, 0), hi * inb, nb)
    half = 0.5 * np.maximum(w, 1e-12)
    sub = w_lo >= half
    uncertain = ~sub & (w_hi >= half)
    cells = (body >= 0) & sub[np.maximum(body, 0)]
    lid_raw = L["lake_id_hydrology"].ravel()
    gone_ids = set(np.unique(lid_raw[cells & (lid_raw >= 0)]).tolist())
    L["lake_id"] = np.where(cells, -1, lid_raw).reshape(shape).astype(np.int32)
    for name in ("lake_level_m", "lake_depth_m"):
        L[name] = (
            np.where(cells, np.nan, L[f"{name}_hydrology"].ravel())
            .reshape(shape)
            .astype(np.float32)
        )
    # a lake body that stays a surface lake may still reach under the ice margin or under
    # perennial snow / firn: in each cell its open share is what the frozen surface leaves
    # free (<= 1 - f_body - firn - snow), the rest is the perennially ice-covered part of the
    # lake in that cell (all-cell vertical stack, N04)
    f_full = _body_fraction(ice, frac.size)
    open_frac = np.where(cells, 0.0, np.minimum(frac, np.maximum(1.0 - f_full, 0.0)))
    covered = np.where(cells | (body < 0), 0.0, frac - open_frac)
    L["lake_fraction"] = open_frac.reshape(shape).astype(np.float32)
    L["lake_ice_covered_fraction"] = covered.reshape(shape).astype(np.float32)
    L["lake_body_id"] = np.where(cells, -1, body).reshape(shape).astype(np.int32)
    L["lake_subglacial_mask"] = cells.reshape(shape)
    L["lake_ice_contact_uncertain"] = ((body >= 0) & uncertain[np.maximum(body, 0)]).reshape(shape)
    for i, b in enumerate(bodies):
        b["subglacial"] = bool(sub[i])
        b["ice_contact"] = "subglacial" if sub[i] else ("uncertain" if uncertain[i] else "open")
        b["ice_covered_share_bounds"] = [
            round(float(w_lo[i] / max(w[i], 1e-12)), 4),
            round(float(w_hi[i] / max(w[i], 1e-12)), 4),
        ]
    if not getattr(hydro, "lakes_hydrology", None):
        hydro.lakes_hydrology = list(hydro.lakes)
    hydro.lakes = [lk for lk in hydro.lakes_hydrology if int(lk["id"]) not in gone_ids]
    return {
        "subglacial_bodies": int(sub.sum()),
        "subglacial_area_km2": round(
            float(sum(b["area_km2"] for b, s in zip(bodies, sub, strict=True) if s)), 1
        ),
        "subglacial_lake_hexes": int((cells & (lid_raw >= 0)).sum()),
        "ice_contact_uncertain_bodies": int(uncertain.sum()),
        "lake_cells_ice_covered": int((covered > 0).sum()),
        "rule": "lower Fréchet bound of the ice-covered lake area >= 1/2 (N03)",
    }


def drivers_from_layers(L: dict, ice=None) -> dict:
    """The small-lake drivers from the v4 hydro layers (and the ice of the Earth stage)."""
    precip = np.asarray(L["precipitation_mm_yr"], np.float64).ravel()
    pet = np.asarray(L["potential_evapotranspiration_mm_yr"], np.float64).ravel() * 1.1
    n = precip.size
    if "ridge_m" in L and "valley_floor_m" in L:
        relief = (
            np.asarray(L["ridge_m"], np.float64).ravel()
            - np.asarray(L["valley_floor_m"], np.float64).ravel()
        )
    else:
        relief = np.zeros(n)
    glacial = (
        np.asarray(L["lgm_ice_duration"], np.float64).ravel()
        if "lgm_ice_duration" in L
        else np.zeros(n)
    )
    return {
        "land": ~np.asarray(L["ocean_mask"], bool).ravel(),
        "aridity": precip / np.maximum(pet, 1.0),
        "glacial": glacial,
        "permafrost": permafrost_index(np.asarray(L["temperature_mean_c"]).ravel()),
        "relief_m": np.maximum(relief, 0.0),
        "endorheic": np.asarray(L["endorheic_mask"], bool).ravel(),
        "slope_m_km": np.asarray(L["slope_m_per_km"], np.float64).ravel()
        if "slope_m_per_km" in L
        else None,
        # surface lakes need an ice-free share: none where the body covers the whole hex;
        # the small lakes of a part-covered hex share only its ice-free rest (N03)
        "ice": np.zeros(n, bool) if ice is None else _ice_share(ice) >= 1.0 - 1e-9,
        "ice_fraction": np.zeros(n)
        if ice is None
        else np.maximum(_ice_share(ice), _body_fraction(ice, n)),
    }
