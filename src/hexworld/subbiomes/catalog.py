"""Sub-biome records, hex display layers and the summary (TZ 6.1.5 §§2, 5, 7, 9.4).

``build(project)`` runs the classification once and caches the result on the project
(``project._subbiomes``). Records are sparse per hex (CSR-like lists): only actual and
potential records are stored per hex; unresolved / ineligible counts live in the summary,
with the inputs that decided them.

Areas (m2):

* surface classes and the regional cryptogam habitat use the units' own partition - one
  class per unit, the sum of the units is the class area;
* overlays (patterned ground, moraine, nunatak, glacier surfaces) record their *extent* and
  never add to land area; complexes record the union of their units;
* local types have a physical estimate with its method - meltwater moss strips
  ``L w`` (one channel across the hex, wet banks of ``2 x 25 m``), heated ground from the
  heat budget ``A = P / (U dT)`` of the 5.1 hydrothermal field (capped by the ice-free land
  of the hex, the rest of the heat counted as loss), thermal outflow strips - or
  ``unknown`` (NaN): snowbeds, cryoconite, pools, subglacial margins. Unknown is never 0
  and never the whole hex; an unknown-area record has no map footprint, only a badge.
"""

from __future__ import annotations

import numpy as np

from . import physics
from . import registry as R
from .classify import (
    DISPLAY_DOMINANCE,
    PREDICATE_SOURCES,
    REALM_CODE,
    WET_BANK_M,
    classify,
)

CACHE_ATTR = "_subbiomes"
MIXED = 255
STATUS_ACTUAL, STATUS_POTENTIAL = "actual", "potential"
#: wet cryptogam barren (2.1): meltwater of the cryosphere model (mm/yr) or a moist climate
WET_CRYPTOGAM_MELT_MM = 20.0
WET_CRYPTOGAM_P_MM = 250.0

UNIT_EXTENT_OVERLAYS = (
    "POLAR_PATTERNED_GROUND",
    "POLAR_MORAINE_DESERT",
    "POLAR_NUNATAK_PATCH",
    "ICE_DEBRIS_COVER",
    "ICE_BLUE_ABLATION",
    # polar 2.1: overlapping modifiers of the cold barren and glacier surface facies
    "POLAR_WIND_SCOURED",
    "POLAR_SNOWPATCH_MOSAIC",
    "POLAR_DRY_PERMAFROST",
    "ICE_FIRN_FIELD",
    "ICE_WIND_GLAZED",
    "ICE_CREVASSE_ZONE",
    "ICE_MARGIN_MORAINE_MOSAIC",
)
UNIT_COMPLEXES = ("POLAR_OASIS", "POLAR_PERMAFROST_LAKE_MOSAIC")
UNKNOWN_AREA_LOCAL = (
    "POLAR_SNOWBED_COMMUNITY",
    "POLAR_ORNITHOGENIC_OASIS",
    "ICE_CRYOCONITE_HABITAT",
    "GEO_SUBGLACIAL_MARGIN",
    "GEO_HOT_SPRING_POOL",
    "GEO_GEYSER_MUDPOT_FIELD",
    "GEO_MINERAL_TERRACES",
)
#: exclusive geothermal classes sharing the heated area of one field
GEO_PARTITION = (
    "GEO_WARM_GROUND_BARREN",
    "GEO_ACID_ALTERED_BARREN",
    "GEO_THERMAL_MOSS_HEATH",
    "GEO_WARM_GRASS_HERB",
    "GEO_WARM_FEN",
)
GEO_OVERLAYS = ("GEO_FUMAROLE_SULFUR_FIELD", "GEO_THERMOPHILE_MAT")
OUTFLOW_WIDTH_M = 10.0


def build(project) -> dict:
    cached = getattr(project, CACHE_ATTR, None)
    if cached is not None:
        return cached
    out = _build(project)
    try:
        setattr(project, CACHE_ATTR, out)
    except AttributeError:
        pass
    return out


def invalidate(project) -> None:
    if hasattr(project, CACHE_ATTR):
        delattr(project, CACHE_ATTR)


def _hex_sum(h, values, n):
    out = np.zeros(n)
    np.add.at(out, h, values)
    return out


def _build(project) -> dict:
    k = classify(project)
    c, rows, code = k["c"], k["rows"], k["code"]
    h, area_u, n = c["h"], k["area_u"], c["n_hex"]
    elig = k["status"] == R.ELIGIBLE
    land_u = k["realm"] == REALM_CODE["ice_free_land"]
    land_area = _hex_sum(h, np.where(land_u, area_u, 0.0), n)
    records: dict[int, list] = {}
    # unit areas are float32: a unit covering the whole hex sums to 1 + 3e-8 of it
    hex_area = float(project.layout.hex_area_km2) * 1e6

    def add(hx, tid, area, status, method, quality="derived", geometry="aggregate", extra=None):
        ok = area is not None and np.isfinite(area)
        rec = {
            "type": tid,
            "area_m2": min(float(area), hex_area) if ok else None,
            "status": status,
            "area_method": method,
            "quality": quality,
            "geometry_kind": geometry,
        }
        if extra:
            rec.update(extra)
        records.setdefault(int(hx), []).append(rec)

    # -- partitioned surface classes and the regional habitat ---------------------------------
    disp_area = np.zeros((len(rows) + 1, n)) if n * (len(rows) + 1) < 60_000_000 else None
    # 2.1: the cryptogam barren is wet where melt / seepage water reaches it (waterlogged
    # months, meltwater of the cryosphere model or a moist climate), else dry; a subtype of
    # the same record, never extra area
    wet_u = (
        (np.nan_to_num(c["waterlogging_months"][h]) >= 1.0)
        | (np.nan_to_num(c["melt_u"]) >= WET_CRYPTOGAM_MELT_MM)
        | (np.nan_to_num(c["precipitation_mm_yr"][h]) >= WET_CRYPTOGAM_P_MM)
    )
    crypt = code["POLAR_CRYPTOGAM_BARREN"] + 1
    for arr, axis in ((k["surface"], "surface"), (k["habitat"], "habitat")):
        for cd in np.unique(arr[arr > 0]):
            m = arr == cd
            a = _hex_sum(h[m], area_u[m], n)
            if disp_area is not None and axis == "surface":
                disp_area[cd] += a
            tid = rows[cd - 1]["id"]
            wet = _hex_sum(h[m & wet_u], area_u[m & wet_u], n) if cd == crypt else None
            for hx in np.flatnonzero(a > 0):
                extra = None
                if wet is not None:
                    extra = {
                        "subtype": "влажная (талые и просачивающиеся воды)"
                        if wet[hx] >= 0.5 * a[hx]
                        else "сухая"
                    }
                add(hx, tid, a[hx], STATUS_ACTUAL, "unit_partition", geometry="polygon",
                    extra=extra)  # fmt: skip
    # the display class of a hex: a surface class, else the cryptogam habitat of the unit
    disp_unit = np.where(k["surface"] > 0, k["surface"], k["habitat"])
    lead = np.zeros(n, dtype=np.uint8)
    lead_share = np.zeros(n)
    best = np.zeros(n)
    for cd in np.unique(disp_unit[disp_unit > 0]):
        m = disp_unit == cd
        a = _hex_sum(h[m], area_u[m], n)
        take = a > best
        lead[take] = cd
        best[take] = a[take]
    with np.errstate(invalid="ignore", divide="ignore"):
        lead_share = np.where(land_area > 0, best / land_area, 0.0)
    display = np.where(lead_share >= DISPLAY_DOMINANCE, lead, np.where(lead > 0, MIXED, 0))

    # -- overlays and complexes over units ----------------------------------------------------
    for tid in UNIT_EXTENT_OVERLAYS + UNIT_COMPLEXES:
        i = code[tid]
        m = elig[i]
        if m.any():
            a = _hex_sum(h[m], area_u[m], n)
            method = "unit_union" if tid in UNIT_COMPLEXES else "overlay_extent"
            wedge_hex = np.bincount(h[k["aux"]["ice_wedge"] & m], minlength=n) > 0
            for hx in np.flatnonzero(a > 0):
                extra = None
                if tid == "POLAR_PATTERNED_GROUND":
                    wedge = wedge_hex[hx]
                    extra = {
                        "subtype": "мерзлотные полигоны"
                        if wedge
                        else "морозно-сортированная поверхность"
                    }
                add(hx, tid, a[hx], STATUS_ACTUAL, method, geometry="polygon", extra=extra)

    # -- local polar habitats -------------------------------------------------------------------
    river = c["river_mask"] > 0
    i = code["POLAR_MELTWATER_MOSS"]
    if elig[i].any():
        cand = _hex_sum(h[elig[i]], area_u[elig[i]], n)
        for hx in np.flatnonzero(cand > 0):
            if river[hx]:
                a = min(physics.strip_area_m2(c["spacing_m"], 2 * WET_BANK_M), cand[hx])
                add(
                    hx,
                    "POLAR_MELTWATER_MOSS",
                    a,
                    STATUS_ACTUAL,
                    "strip_L_x_w",
                    "proxy",
                    "line_with_width",
                )
            else:
                add(hx, "POLAR_MELTWATER_MOSS", None, STATUS_ACTUAL, "unknown", "proxy")
    for tid in UNKNOWN_AREA_LOCAL:
        i = code[tid]
        if elig[i].any():
            for hx in np.unique(h[elig[i]]):
                add(hx, tid, None, STATUS_ACTUAL, "unknown", "proxy")

    # -- geothermal fields: one heat budget per hex -------------------------------------------
    heat_w = np.nan_to_num(c["geothermal_heat_mw"]) * 1e6
    geo_rows = [code[t] for t in GEO_PARTITION]
    geo_hex = np.unique(h[np.any(elig[geo_rows + [code[t] for t in GEO_OVERLAYS]], axis=0)])
    by_hex = np.argsort(h, kind="stable")
    h_sorted = h[by_hex]
    for hx in geo_hex:
        a_heat = physics.heated_area_m2(heat_w[hx])
        a_heat_capped = min(a_heat, land_area[hx]) if land_area[hx] > 0 else 0.0
        lo, hi = np.searchsorted(h_sorted, [hx, hx + 1])
        in_hex = by_hex[lo:hi]  # the units of this hex (index array)
        present = [t for t in GEO_PARTITION if elig[code[t]][in_hex].any()]
        loss = 0.0
        if a_heat > 0 and a_heat_capped < a_heat:
            loss = heat_w[hx] * (1.0 - a_heat_capped / a_heat)
        for t in present:
            extra = {
                "heat_w": float(heat_w[hx]),
                "heat_loss_w": loss,
                "chemistry": _chem_name(k["aux"]["chemistry"][in_hex]),
            }
            share = a_heat_capped / len(present)
            add(hx, t, share, STATUS_ACTUAL, "heat_budget_equal_split", "proxy", "point_with_area",
                extra)  # fmt: skip
        for t in GEO_OVERLAYS:
            if elig[code[t]][in_hex].any():
                add(
                    hx,
                    t,
                    a_heat_capped,
                    STATUS_ACTUAL,
                    "overlay_heat_extent",
                    "proxy",
                    "point_with_area",
                )
        i = code["GEO_THERMAL_OUTFLOW"]
        if elig[i][in_hex].any():
            add(hx, "GEO_THERMAL_OUTFLOW", physics.strip_area_m2(c["spacing_m"], OUTFLOW_WIDTH_M),
                STATUS_ACTUAL, "strip_L_x_w", "proxy", "line_with_width")  # fmt: skip
        i = code["POLAR_GEOTHERMAL_OASIS"]
        if elig[i][in_hex].any():
            add(hx, "POLAR_GEOTHERMAL_OASIS", a_heat_capped, STATUS_ACTUAL,
                "union_of_heated_patches", "proxy", "point_with_area")  # fmt: skip

    # -- potential (suitable, occupancy not established) --------------------------------------
    for ti, row in enumerate(rows):
        pm = k["potential"][ti]
        if not pm.any():
            continue
        for hx in np.unique(h[pm]):
            if any(
                r["type"] == row["id"] and r["status"] == STATUS_ACTUAL
                for r in records.get(int(hx), [])
            ):
                continue
            add(hx, row["id"], None, STATUS_POTENTIAL, "not_counted", "suitability")

    summary = _summary(k, records, land_area)
    for hx in records:
        records[hx].sort(
            key=lambda r: (r["status"] != STATUS_ACTUAL, -(r["area_m2"] or 0.0), r["type"])
        )
    bits = np.zeros(n, dtype=np.uint64)
    for hx, recs in records.items():
        for r in recs:
            if r["status"] == STATUS_ACTUAL:
                bits[hx] |= np.uint64(1) << np.uint64(code[r["type"]])
    return {
        "rule_version": R.RULE_VERSION,
        "schema": R.SCHEMA,
        "records": records,
        "display": display.astype(np.uint8),
        "lead": lead,
        "lead_share": lead_share.astype(np.float32),
        "land_area_m2": land_area,
        "present_bits": bits,
        "summary": summary,
        "unit": {
            "realm": k["realm"],
            "surface": k["surface"],
            "habitat": k["habitat"],
            "status": k["status"],
            "reason": k["reason"],
            "hex": h,
        },
        "geothermal_heat_w": heat_w,
    }


def _chem_name(vals) -> str:
    v = int(np.max(vals)) if np.size(vals) else 0
    return {0: "unknown", 1: "near_neutral_chloride (proxy)", 2: "acid_sulfate (proxy)"}[v]


def _summary(k, records, land_area) -> dict:
    rows = k["rows"]
    st, rs = k["status"], k["reason"]
    area_u = k["area_u"]
    out_types = {}
    actual_area: dict = {}
    hexes: dict = {}
    unknown_area: dict = {}
    pot: dict = {}
    for recs in records.values():
        for r in recs:
            t = r["type"]
            if r["status"] == STATUS_ACTUAL:
                hexes[t] = hexes.get(t, 0) + 1
                if r["area_m2"] is None:
                    unknown_area[t] = unknown_area.get(t, 0) + 1
                else:
                    actual_area[t] = actual_area.get(t, 0.0) + r["area_m2"]
            else:
                pot[t] = pot.get(t, 0) + 1
    for i, row in enumerate(rows):
        names = R.reason_names(row)
        unres = st[i] == R.UNRESOLVED
        inel = st[i] == R.INELIGIBLE
        top_unknown = {}
        if unres.any():
            v, cnt = np.unique(rs[i][unres], return_counts=True)
            top_unknown = {
                names[int(a)]: int(b)
                for a, b in sorted(zip(v, cnt, strict=True), key=lambda x: -x[1])[:4]
            }
        top_false = {}
        if inel.any():
            v, cnt = np.unique(rs[i][inel], return_counts=True)
            top_false = {
                names[int(a)]: int(b)
                for a, b in sorted(zip(v, cnt, strict=True), key=lambda x: -x[1])[:3]
            }
        out_types[row["id"]] = {
            "axis": row["axis"],
            "eligible_units": int((st[i] == R.ELIGIBLE).sum()),
            "unresolved_units": int(unres.sum()),
            "ineligible_units": int(inel.sum()),
            "actual_hexes": hexes.get(row["id"], 0),
            "actual_area_km2": round(actual_area.get(row["id"], 0.0) / 1e6, 3),
            "actual_unknown_area_hexes": unknown_area.get(row["id"], 0),
            "potential_hexes": pot.get(row["id"], 0),
            "unresolved_by_first_unknown": top_unknown,
            "ineligible_by_first_false": top_false,
        }
    polar_parent = k["gates"]["polar_barren"] == R.TRUE
    polar_area = float(area_u[polar_parent].sum())
    sub_area = float(area_u[polar_parent & ((k["surface"] > 0) | (k["habitat"] > 0))].sum())
    return {
        "types": out_types,
        "polar_barren_area_km2": round(polar_area / 1e6, 1),
        "polar_barren_with_subtype_share": round(sub_area / polar_area, 4) if polar_area else None,
        "land_area_km2": round(float(land_area.sum()) / 1e6, 1),
        "present_types": sorted(t for t, v in out_types.items() if v["actual_hexes"]),
        "blocked_inputs": sorted(
            name for name, (_src, _rule, q) in PREDICATE_SOURCES.items() if q == "missing"
        ),
    }


def summary(project) -> dict:
    """Compact summary for logs / exports."""
    s = build(project)["summary"]
    return {
        "present_types": s["present_types"],
        "polar_barren_area_km2": s["polar_barren_area_km2"],
        "polar_barren_with_subtype_share": s["polar_barren_with_subtype_share"],
        "actual_area_km2": {
            t: v["actual_area_km2"] for t, v in s["types"].items() if v["actual_hexes"]
        },
        "actual_hexes": {t: v["actual_hexes"] for t, v in s["types"].items() if v["actual_hexes"]},
        "potential_hexes": {
            t: v["potential_hexes"] for t, v in s["types"].items() if v["potential_hexes"]
        },
        "blocked_inputs": s["blocked_inputs"],
    }


def hex_records(project, flat_index: int) -> list[dict]:
    return list(build(project)["records"].get(int(flat_index), []))
