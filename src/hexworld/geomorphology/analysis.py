"""World Intelligence 1.0: the analytical geomorphology of a frozen world snapshot.

``analyse(project)`` (or ``analyse_arrays`` for fixtures) runs stages A-I of TZ §5.1 and
returns a ``GeomorphAnalysis``: G1/G2/G3 region ids for every land hex, local forms,
selected metrics, the region registry with passports, exact boundaries and the validator
report. The analysis is **read-only**: it never writes a layer of the project (hashes of
the inputs are compared before and after, T38) and never smooths or fills the DEM.

Land domain: the final land mask of the hydrology minus water-dominant lake hexes (lake
holes, T09); sea-level datum = the model sea level (negative land heights stay land, T06);
grounded ice stays land (T10). The model is binary per hex (``binary_land_mask``): the
area of a hex is the full hex area, the land share of mixed coastal hexes is not
modelled at this level (T12 documented approximation).
"""

from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field

import numpy as np

from . import classify as C
from . import naming
from .forms import FORMS, corridor, enclosure, geomorphons
from .graph import build_graph, components
from .metrics import disc_mean, morphometry, scale_radii, shore_distance_km
from .regions import g1_groups, g1_partition, g2_partition, g3_partition, section_code

ANALYSIS_VERSION = "geomorphology-1.0"
LEVELS = (1, 2, 3)
LEVEL_RU = {1: "Область (G1)", 2: "Регион (G2)", 3: "Подрегион (G3)"}
QUALITY_BITS = {
    1: "low_support",
    2: "ambiguous_class",
    4: "boundary_truncated",
    8: "no_elevation",
    16: "suspect_flat_artifact",
    32: "sharp_step",
    64: "substrate_unknown",
}
G1_TERM = {
    "MOUNTAIN": "горная система",
    "HIGHLAND": "нагорье",
    "TABLELAND": "плоскогорье",
    "PLAIN": "равнина",
    "UPLAND_HILLS": "возвышенность",
    "ICE_SURFACE_COMPLEX": "ледниковый щит",
    "MIXED": "край",
    "UNRESOLVED": "неопределённый район",
}
GENITIVE = {
    "горы": "гор",
    "равнина": "равнины",
    "низменность": "низменности",
    "возвышенная равнина": "возвышенной равнины",
    "возвышенность": "возвышенности",
    "плато": "плато",
    "нагорье": "нагорья",
    "котловина": "котловины",
    "долина": "долины",
    "предгорья": "предгорий",
    "уступ": "уступа",
    "приморская низменность": "приморской низменности",
    "ледниковое плато": "ледникового плато",
    "край": "края",
    "горная система": "горной системы",
    "плоскогорье": "плоскогорья",
    "ледниковый щит": "ледникового щита",
}


@dataclass
class GeomorphAnalysis:
    shape: tuple
    spacing_km: float
    hex_area_km2: float
    #: level -> (H, W) int32 global region id (0 outside the land domain)
    region_id: dict
    local_form: np.ndarray
    family: np.ndarray
    margin: np.ndarray
    quality: np.ndarray
    metrics: dict
    #: records[id] = dict (records[0] is None)
    records: list
    manifest: dict
    validation: dict = field(default_factory=dict)
    timings: dict = field(default_factory=dict)
    _edges: dict = field(default_factory=dict, repr=False)
    _outline_cache: dict = field(default_factory=dict, repr=False)
    _graph: object = field(default=None, repr=False)
    _layout: object = field(default=None, repr=False)
    #: family of the solid surface where ice covers the hex (ground mode), else = family
    bed_family: object = field(default=None, repr=False)

    # -- API (GM-11) -------------------------------------------------------------------------
    def region_at(self, col: int, row: int, level: int = 2) -> dict | None:
        rid = int(self.region_id[level][row, col])
        return self.records[rid] if rid > 0 else None

    def path(self, col: int, row: int) -> list:
        """[G1, G2, G3] records of the hex (G3 is the G2 record when not subdivided)."""
        return [self.region_at(col, row, lv) for lv in LEVELS]

    def summary(self, rid: int) -> dict:
        return self.records[rid]

    def children(self, rid: int) -> list:
        return [self.records[c] for c in self.records[rid]["children"]]

    def neighbours(self, rid: int) -> list:
        return list(self.records[rid].get("neighbours", []))

    def find(self, text: str) -> list:
        t = text.strip().lower()
        return [r for r in self.records[1:] if t in r["name"].lower()]

    def outline(self, rid: int):
        """Exact boundary of a region: hex sides with exactly one side in it (XOR, T29),
        world km ``(starts, ends)``; cached per region (no flood fill on hover)."""
        hit = self._outline_cache.get(rid)
        if hit is not None:
            return hit
        rec = self.records[rid]
        lv = rec["level"]
        cells, dirs = self._boundary_edges(lv)
        lo, hi = np.searchsorted(self._edges[lv]["rid"], [rid, rid + 1])
        c, d = cells[lo:hi], dirs[lo:hi]
        g = self._graph
        half = 0.5 * g.spacing_km / np.sqrt(3.0)  # half a hex side
        ux, uy = g.dirs[d, 0], g.dirs[d, 1]
        mx = g.x[c] + ux * 0.5 * g.spacing_km
        my = g.y[c] + uy * 0.5 * g.spacing_km
        px, py = -uy * half, ux * half
        out = (np.column_stack([mx - px, my - py]), np.column_stack([mx + px, my + py]))
        if len(self._outline_cache) > 256:
            self._outline_cache.clear()
        self._outline_cache[rid] = out
        return out

    def _boundary_edges(self, level):
        e = self._edges.get(level)
        if e is not None:
            return e["cells"], e["dirs"]
        g = self._graph
        rid = self.region_id[level].ravel()
        cells_all, dirs_all = [], []
        for d in range(6):
            j = g.nb[:, d]
            inside = rid > 0
            other = np.where(j >= 0, rid[np.maximum(j, 0)], -1)
            # window-edge sides stay open: the region continues beyond the map (truncated)
            b = inside & (j >= 0) & (other != rid)
            cells_all.append(np.flatnonzero(b))
            dirs_all.append(np.full(int(b.sum()), d, np.int64))
        cells = np.concatenate(cells_all)
        dirs = np.concatenate(dirs_all)
        order = np.argsort(rid[cells], kind="stable")
        cells, dirs = cells[order], dirs[order]
        self._edges[level] = {"cells": cells, "dirs": dirs, "rid": rid[cells]}
        return cells, dirs

    def region_mask(self, rid: int) -> np.ndarray:
        lv = self.records[rid]["level"]
        return self.region_id[lv] == rid


# -- inputs ---------------------------------------------------------------------------------
SURFACES = ("ground", "ice")
SURFACE_RU = {"ground": "твёрдая поверхность (ложе)", "ice": "поверхность льда"}


def ice_surface_m(project):
    """Land surface with the ice sheet on top (v5.3 ``land_surface_with_ice_m``) on the datum of
    ``elevation_m``, or ``None``. The Earth stage publishes it on the sea-level datum (bed =
    ``elevation_m - hydro.sea_level_m``); it is shifted back here so that it compares with the
    ground the analysis reads (K4). NaN off land."""
    try:
        s = np.asarray(project.layer("land_surface_with_ice_m"), np.float64)
    except (KeyError, AttributeError, ValueError):
        return None
    if not np.isfinite(s).any():
        return None
    return s + float(project.hydro.sea_level_m)


def snapshot_inputs(project, surface: str = "ground") -> dict:
    """The authoritative fields the analysis reads (references, never modified).

    ``surface`` (T11): ``ground`` - the solid surface ``elevation_m`` (default); ``ice`` -
    the ice surface where an ice sheet lies (``land_surface_with_ice_m``), the ground
    elsewhere. The choice is explicit and recorded in the manifest, never automatic."""
    if surface not in SURFACES:
        raise ValueError(f"surface must be one of {SURFACES}")
    L = project.hydro.layers
    sea = float(project.current_sea_level_m)
    ground = np.asarray(L["elevation_m"], dtype=np.float64)
    land = np.asarray(L["land_mask"], bool)
    lake = np.asarray(L.get("inland_water_mask", np.zeros_like(land)), bool)
    surf_src = "elevation_m"
    if surface == "ice":
        ice_s = ice_surface_m(project)
        if ice_s is None:
            raise ValueError("no ice surface in this world (land_surface_with_ice_m)")
        use = land & np.isfinite(ice_s) & (ice_s > ground + 1.0)
        if not use.any():  # the same test as ``has_ice_surface``: no ice above the ground
            raise ValueError("no ice surface in this world (land_surface_with_ice_m)")
        ground = np.where(use, ice_s, ground)
        surf_src = f"land_surface_with_ice_m on {int(use.sum())} hexes, elevation_m elsewhere"
    z = ground - sea

    def opt(name):
        try:
            return np.asarray(project.layer(name))
        except (KeyError, AttributeError, ValueError):
            return None

    ice_thk = opt("ice_thickness_m")
    gf = opt("glacier_fraction")
    if gf is not None:
        ice = np.clip(np.nan_to_num(gf.astype(np.float64)), 0.0, 1.0)
    elif ice_thk is not None:
        ice = (np.nan_to_num(ice_thk) > 50.0).astype(np.float64)
    else:
        ice = None
    return {
        "layout": project.layout,
        "z": z,
        "land": land,
        "lake": lake,
        "ice_frac": ice,
        "ice_thickness_m": ice_thk,
        "mountain_id": opt("mountain_system_id"),
        "landmass_id": opt("landmass_id"),
        "basin_id": opt("basin_id"),
        "plate_id": opt("plate_id"),
        "lake_id": opt("lake_id"),
        "temperature_mean_c": opt("temperature_mean_c"),
        "precipitation_mm_yr": opt("precipitation_mm_yr"),
        "seed": str(project.config.seed),
        "sea_level_m": sea,
        "project": project,
        "surface": surface,
        "surface_source": surf_src,
        # a whole planet closes east-west (T18); regional windows never wrap
        "wrap_x": getattr(project.config, "mode", "regional") == "planet",
    }


def input_hash(inp: dict) -> str:
    h = hashlib.sha1()
    for k in ("z", "land", "lake", "ice_frac", "mountain_id"):
        v = inp.get(k)
        if v is not None:
            h.update(k.encode())
            h.update(np.ascontiguousarray(v).tobytes())
    h.update(ANALYSIS_VERSION.encode())
    return h.hexdigest()


def project_hash(project) -> str:
    """Hash of the authoritative layers (height, masks, ice) for the read-only check."""
    L = project.hydro.layers
    h = hashlib.sha1()
    for name in ("elevation_m", "land_mask", "inland_water_mask", "ocean_mask"):
        if name in L:
            h.update(np.ascontiguousarray(L[name]).tobytes())
    return h.hexdigest()


def analyse(project, report=None, surface: str = "ground") -> GeomorphAnalysis:
    if project is None or getattr(project, "hydro", None) is None:
        raise ValueError("geomorphology needs a generated world (hydrology stage)")
    before = project_hash(project)
    res = analyse_arrays(snapshot_inputs(project, surface), report=report)
    after = project_hash(project)
    res.validation["read_only"] = {"before": before, "after": after, "ok": before == after}
    res.manifest["authoritative_hash"] = before
    return res


# -- the pipeline ----------------------------------------------------------------------------
def analyse_arrays(inp: dict, report=None) -> GeomorphAnalysis:
    t0 = time.perf_counter()
    tm = {}
    lay = inp["layout"]
    if lay is None or lay.width < 1 or lay.height < 1:
        raise ValueError("geomorphology: no topology (empty grid) - analysis refused (T15)")
    g = build_graph(lay, wrap_x=bool(inp.get("wrap_x")))
    shape = (lay.height, lay.width)
    z = np.asarray(inp["z"], np.float64)
    land = np.asarray(inp["land"], bool)
    lake = np.asarray(inp.get("lake") if inp.get("lake") is not None else np.zeros(shape), bool)
    domain = land & ~lake
    valid = domain & np.isfinite(z)
    ice = inp.get("ice_frac")
    ice = np.zeros(shape) if ice is None else np.asarray(ice, np.float64)
    say = report or (lambda *_a: None)

    # B. morphometry and local forms ---------------------------------------------------------
    say("морфометрия", 0.05)
    m = morphometry(z, valid, g)
    tm["morphometry_s"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    gm = geomorphons(z, valid, g)
    gm_meso = geomorphons(z, valid, g, search_km=max(150.0, 4 * g.spacing_km))
    enc = enclosure(z, valid, g)
    tm["forms_s"] = time.perf_counter() - t1
    say("классификация", 0.35)
    t1 = time.perf_counter()
    ocean = ~land
    shore = shore_distance_km(ocean, g)
    radii = scale_radii(g.spacing_km)

    def smooth(v):
        mm, _ = disc_mean(np.nan_to_num(v), valid, g.spacing_km, radii["loc"] * 1.5)
        return np.where(valid, mm, np.nan)

    # C. evidence: mountain distance needs the raw mountain evidence first
    raw = C.scores(
        m,
        {"enclosure": enc, "corridor": corridor(gm_meso["plus_bits"])},
        z,
        shore,
        ice,
        np.zeros(shape),
    )
    mtn_core = valid & (smooth(raw["MOUNTAIN"]) > 0.6)
    from scipy import ndimage

    if mtn_core.any():
        mdist = ndimage.distance_transform_edt(
            ~mtn_core, sampling=(g.spacing_km, g.spacing_km * np.sqrt(3.0) / 2.0)
        )
    else:
        mdist = np.full(shape, np.inf)
    sc = C.scores(
        m, {"enclosure": enc, "corridor": corridor(gm_meso["plus_bits"])}, z, shore, ice, mdist
    )
    fm = C.family_map(sc, valid, smooth)
    fam = np.where(domain, fm["family"], C.FAM["UNRESOLVED"]).astype(np.uint8)
    tm["classify_s"] = time.perf_counter() - t1

    # D-F. G2 -----------------------------------------------------------------------------
    say("районирование G2", 0.5)
    t1 = time.perf_counter()
    mid = inp.get("mountain_id")
    if mid is not None and (np.asarray(mid) >= 0).any():
        mid = np.asarray(mid)
        _, (iy, ix) = ndimage.distance_transform_edt(mid < 0, return_indices=True)
        mkey = mid[iy, ix]
    else:
        mkey = np.zeros(shape, np.int64)
    zf = np.nan_to_num(z)
    feats = [
        (np.clip(zf, -500, 6000) / 800.0).ravel(),
        (np.nan_to_num(m["relief_meso"]) / 400.0).ravel(),
        (np.nan_to_num(m["tpi_macro"]) / 400.0).ravel(),
    ]
    dom_r = domain.ravel()
    fam_r = fam.ravel()
    g2 = g2_partition(g, dom_r, fam_r, feats, mkey.ravel(), g.hex_area_km2)
    tm["g2_s"] = time.perf_counter() - t1

    # G2 family per region and adjacency to the high group
    n2 = int(g2.max()) + 1 if (g2 >= 0).any() else 0
    fam_hist2 = np.zeros((n2, len(C.FAMILIES)))
    np.add.at(fam_hist2, (g2[dom_r], fam_r[dom_r].astype(np.int64)), 1.0)
    fam2 = _region_kind(fam_hist2)
    mean_z2 = _region_mean(g2, dom_r, zf.ravel(), n2)
    high_share = _adj_share(
        g,
        g2,
        dom_r,
        n2,
        np.isin(fam2, [C.FAM[f] for f in ("MOUNTAIN", "FOOTHILL", "TABLELAND", "VALLEY")]),
    )

    # G1 / G3 -------------------------------------------------------------------------------
    say("районирование G1 и G3", 0.65)
    t1 = time.perf_counter()
    groups = g1_groups(fam2, mean_z2, high_share)
    g1 = g1_partition(g, dom_r, g2, groups, feats, fam_r, g.hex_area_km2)
    tpi_s = smooth(m["tpi_meso"])  # sections follow the smoothed position, not hex noise
    sec = section_code(fam2, zf.ravel(), tpi_s.ravel(), g2)
    g3 = g3_partition(g, dom_r, g2, sec, feats, fam_r, g.hex_area_km2)
    tm["g1_g3_s"] = time.perf_counter() - t1

    # quality bits per hex -------------------------------------------------------------------
    q = np.zeros(shape, np.uint8)
    if m["support"]["loc"]["low_support"]:
        q |= np.where(domain, 1, 0).astype(np.uint8)
    q |= np.where(domain & (fm["margin"] < C.P["mixed_margin"]), 2, 0).astype(np.uint8)
    q |= np.where(domain & ~np.isfinite(z), 8, 0).astype(np.uint8)
    q |= np.where(domain & (np.nan_to_num(m["edge_grade"]) > 0.06), 32, 0).astype(np.uint8)
    q |= np.where(domain & (ice > 0.5), 64, 0).astype(np.uint8)
    flat_art = _flat_artifacts(g, zf.ravel(), valid.ravel()).reshape(shape)
    q |= np.where(flat_art, 16, 0).astype(np.uint8)

    # registry ------------------------------------------------------------------------------
    say("реестр и паспорта", 0.8)
    t1 = time.perf_counter()
    if domain.any():
        res = _build_registry(g, lay, inp, domain, valid, zf, m, gm, fam, q, g1, g2, g3, sec, mdist)
        for rec in res.records[1:]:
            rec["subtype"] = C.subtype(rec)
    else:  # all ocean: no land regions, coverage not applicable (T13)
        res = GeomorphAnalysis(
            shape=shape,
            spacing_km=g.spacing_km,
            hex_area_km2=g.hex_area_km2,
            region_id={lv: np.zeros(shape, np.int32) for lv in LEVELS},
            local_form=None,
            family=None,
            margin=None,
            quality=None,
            metrics={},
            records=[None],
            manifest={},
        )
    tm["registry_s"] = time.perf_counter() - t1
    res.metrics = {
        "grad_deg": m["grad_deg"],
        "edge_grade": m["edge_grade"],
        "rugged_m": m["rugged_m"],
        "relief_loc": m["relief_loc"],
        "relief_meso": m["relief_meso"],
        "relief_macro": m["relief_macro"],
        "tpi_meso": m["tpi_meso"],
        "tpi_macro": m["tpi_macro"],
        "dev_meso": m["dev_meso"],
        "flat_frac_meso": m["flat_frac_meso"],
        "upper_flat_frac_meso": m["upper_flat_frac_meso"],
        "ridge_axis_deg": m["ridge_axis_deg"],
        "shore_distance_km": shore,
        "enclosure_dirs": enc,
        "evidence_top": fm["top"],
        "support": m["support"],
        "radii_km": m["radii_km"],
    }
    res.local_form = gm["form"]
    res._z = z  # analysis-side reference (read only) for the P1 features
    res._lake = lake
    res._features = None
    res.family = fam
    res.bed_family = np.where(domain, fm["family_bed"], C.FAM["UNRESOLVED"]).astype(np.uint8)
    res.margin = fm["margin"]
    res.quality = q
    res._graph = g
    res._layout = lay
    res.manifest = _manifest(inp, g, m, gm)
    res.validation.update(validate(res, domain))
    tm["total_s"] = time.perf_counter() - t0
    res.timings = {k: round(v, 3) for k, v in tm.items()}
    res.manifest["timings_s"] = res.timings
    say("готово", 1.0)
    return res


def _region_kind(fam_hist):
    """Dominant family by area; MIXED when no family reaches 45 % of the region."""
    share = fam_hist / np.maximum(fam_hist.sum(1, keepdims=True), 1.0)
    top = share.argmax(1)
    mixed = share.max(1) < 0.45
    unres = top == C.FAM["UNRESOLVED"]
    return np.where(mixed & ~unres, C.FAM["MIXED"], top).astype(np.int64)


def _region_mean(lab, dom, v, n):
    s = np.bincount(lab[dom], weights=v[dom], minlength=n)
    c = np.bincount(lab[dom], minlength=n)
    return s / np.maximum(c, 1)


def _adj_share(g, lab, dom, n, high):
    """Share of each region's land boundary shared with ``high`` regions."""
    from .graph import edge_list

    a, b = edge_list(g, dom)
    la, lb = lab[a], lab[b]
    d = la != lb
    la, lb = la[d], lb[d]
    tot = np.bincount(la, minlength=n) + np.bincount(lb, minlength=n)
    hi = np.bincount(la, weights=high[lb], minlength=n) + np.bincount(
        lb, weights=high[la], minlength=n
    )
    return hi / np.maximum(tot, 1)


def _flat_artifacts(g, z, valid, min_cells=20):
    """Hexes of connected patches of exactly equal height (>= ``min_cells``): a diagnostic
    of artificial flats (TG2-12), never smoothed or changed here."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    from .graph import edge_list

    a, b = edge_list(g, valid)
    eq = z[a] == z[b]
    a, b = a[eq], b[eq]
    if a.size == 0:
        return np.zeros(g.n, bool)
    mtx = coo_matrix((np.ones(a.size, np.int8), (a, b)), shape=(g.n, g.n))
    _k, lab = connected_components(mtx, directed=False)
    size = np.bincount(lab)
    return valid & (size[lab] >= min_cells)


def _manifest(inp, g, m, gm) -> dict:
    return {
        "analysis_version": ANALYSIS_VERSION,
        "seed": inp.get("seed"),
        "input_hash": input_hash(inp),
        "topology": "hex flat-top odd-q offset, 6 real neighbours, "
        + ("east-west periodic (planet seam)" if g.wrap_x else "non-periodic window"),
        "grid": {"width": g.width, "height": g.height},
        "spacing_km": g.spacing_km,
        "hex_area_km2": g.hex_area_km2,
        "area_convention": "regular plane hex grid, A = sqrt(3)/2 d^2; binary land mask",
        "vertical_datum": "model sea level (heights relative to it, m, positive up)",
        "sea_level_m": inp.get("sea_level_m"),
        "surface": inp.get("surface", "ground"),
        "surface_source": inp.get("surface_source", "elevation_m"),
        "surface_note": "ground: solid surface after erosion, ice thickness is a cover "
        "attribute (ICE_SURFACE_COMPLEX); ice: the ice-sheet surface is classified as relief "
        "(an ice dome is not bedrock mountains - see ground mode)",
        "wrap_note": "neighbour graph, rays and regions wrap; disc statistics (FFT) do not, "
        "so morphometry within one macro radius of the seam is one-sided",
        "units": {"height": "m", "distance": "km", "area": "km2", "slope": "deg"},
        "scales_km": m["radii_km"],
        "support": m["support"],
        "geomorphons": {"search_km": gm["search_km"], "flat_deg": gm["flat_deg"], "directions": 6},
        "thresholds": {k: v for k, v in C.P.items()},
        "mmu_km2": {
            f"G{k}": v
            for k, v in __import__(
                "hexworld.geomorphology.regions", fromlist=["MMU_KM2"]
            ).MMU_KM2.items()
        },
        "dependencies": {
            k: ("available" if inp.get(k) is not None else "missing")
            for k in (
                "ice_frac",
                "mountain_id",
                "landmass_id",
                "basin_id",
                "plate_id",
                "temperature_mean_c",
                "precipitation_mm_yr",
            )
        },
        "name_namespace": naming.NAMESPACE,
    }


# -- registry and passports ---------------------------------------------------------------
def _quantiles_by_region(lab, v, n, qs):
    """Area-weighted (equal hex areas) quantiles of ``v`` per region (exact, sorted)."""
    ok = (lab >= 0) & np.isfinite(v)
    la, vv = lab[ok], v[ok]
    order = np.lexsort((vv, la))
    la, vv = la[order], vv[order]
    starts = np.searchsorted(la, np.arange(n))
    ends = np.searchsorted(la, np.arange(n), side="right")
    out = np.full((n, len(qs)), np.nan)
    for i in range(n):
        s, e = starts[i], ends[i]
        if e > s:
            seg = vv[s:e]
            out[i] = np.quantile(seg, qs)
    return out


def _build_registry(g, lay, inp, domain, valid, zf, m, gm, fam, q, g1, g2, g3, sec, mdist):
    dom = domain.ravel()
    n1 = int(g1.max()) + 1 if (g1 >= 0).any() else 0
    n2 = int(g2.max()) + 1 if (g2 >= 0).any() else 0
    # G3: a G2 with a single section is not subdivided (projection to the G2 leaf)
    n3raw = int(g3.max()) + 1 if (g3 >= 0).any() else 0
    g3_parent = np.full(n3raw, -1, np.int64)
    g3_parent[g3[dom]] = g2[dom]
    n_sec = np.bincount(g3_parent[g3_parent >= 0], minlength=n2)
    split = n_sec[np.maximum(g3_parent, 0)] > 1
    g3_keep = np.flatnonzero(split)
    g3_new = np.full(n3raw, -1, np.int64)
    g3_new[g3_keep] = np.arange(g3_keep.size)
    n3 = g3_keep.size
    # global ids: 1..n1 G1, then G2, then G3
    base = {1: 1, 2: 1 + n1, 3: 1 + n1 + n2}
    N = g.n
    rid = {lv: np.zeros(N, np.int32) for lv in LEVELS}
    rid[1][dom] = base[1] + g1[dom]
    rid[2][dom] = base[2] + g2[dom]
    g3n = np.where(g3 >= 0, g3_new[np.maximum(g3, 0)], -1)
    rid[3][dom] = np.where(g3n[dom] >= 0, base[3] + g3n[dom], rid[2][dom])

    records: list = [None] * (1 + n1 + n2 + n3)
    area = g.hex_area_km2
    zr = zf.ravel()
    famr = fam.ravel().astype(np.int64)
    form = gm["form"].ravel().astype(np.int64)
    qr = q.ravel()
    x, y = g.x, g.y
    cols = np.tile(np.arange(g.width), g.height)
    rows = np.repeat(np.arange(g.height), g.width)
    on_edge = (cols == 0) | (rows == 0) | (cols == g.width - 1) | (rows == g.height - 1)
    side_km = g.spacing_km / np.sqrt(3.0)

    ids_by_level = {1: (base[1], n1), 2: (base[2], n2), 3: (base[3], n3)}
    lab_level = {lv: np.where(rid[lv] > 0, rid[lv], -1) for lv in LEVELS}
    total = 1 + n1 + n2 + n3
    # vectorised per-id statistics on every level at once (each hex counted once per level)
    stats = {}
    for lv in LEVELS:
        lab = lab_level[lv].astype(np.int64)
        if lv == 3:
            lab = np.where((lab >= base[3]), lab, -1)  # projected hexes belong to the G2
        ok = lab >= 0
        la = lab[ok]
        cnt = np.bincount(la, minlength=total)
        st = {
            "cnt": cnt,
            "sx": np.bincount(la, weights=x[ok], minlength=total),
            "sy": np.bincount(la, weights=y[ok], minlength=total),
            "sz": np.bincount(la, weights=np.where(valid.ravel()[ok], zr[ok], 0), minlength=total),
            "nz": np.bincount(la, weights=valid.ravel()[ok].astype(float), minlength=total),
            "edge": np.bincount(la, weights=on_edge[ok].astype(float), minlength=total),
            "q": np.bincount(la, weights=(qr[ok] & 1 > 0).astype(float), minlength=total),
            "amb": np.bincount(la, weights=((qr[ok] & 2) > 0).astype(float), minlength=total),
            "flatart": np.bincount(la, weights=((qr[ok] & 16) > 0).astype(float), minlength=total),
        }
        fh = np.zeros((total, len(C.FAMILIES)))
        np.add.at(fh, (la, famr[ok]), 1.0)
        st["fam"] = fh
        fo = np.zeros((total, len(FORMS)))
        np.add.at(fo, (la, form[ok]), 1.0)
        st["form"] = fo
        zq = _quantiles_by_region(
            np.where(valid.ravel(), lab, -1), zr, total, (0.0, 0.1, 0.5, 0.9, 0.95, 1.0)
        )
        st["zq"] = zq
        st["rq"] = _quantiles_by_region(
            lab, m["relief_meso"].ravel().astype(float), total, (0.1, 0.5, 0.9)
        )
        st["gq"] = _quantiles_by_region(lab, m["grad_deg"].ravel().astype(float), total, (0.5, 0.9))
        # perimeter: sides between the region and anything else (land, water, window rim)
        per = np.zeros(total)
        for d in range(6):
            j = g.nb[:, d]
            other = np.where(j >= 0, lab_level[lv][np.maximum(j, 0)], -1)
            if lv == 3:
                other = np.where(j >= 0, rid[3][np.maximum(j, 0)], -1)
            here = rid[lv] if lv != 3 else rid[3]
            b = (here > 0) & (other != here)
            per += np.bincount(here[b].astype(np.int64), minlength=total)
        st["perimeter_km"] = per * side_km
        stats[lv] = st

    # neighbours and shared boundary lengths per level
    from .graph import edge_list

    a, b = edge_list(g, dom)
    neigh = {}
    for lv in LEVELS:
        ra, rb = rid[lv][a], rid[lv][b]
        d = ra != rb
        ra, rb = ra[d].astype(np.int64), rb[d].astype(np.int64)
        lo, hi = np.minimum(ra, rb), np.maximum(ra, rb)
        key, cnt = np.unique(lo * total + hi, return_counts=True)
        nl: dict = {}
        for k, c in zip(key.tolist(), cnt.tolist(), strict=True):
            i, j = divmod(k, total)
            nl.setdefault(i, []).append((j, c * side_km))
            nl.setdefault(j, []).append((i, c * side_km))
        neigh[lv] = nl

    # parents
    parent_of = {}
    for lv, plv in ((2, 1), (3, 2)):
        child = rid[lv][dom]
        par = rid[plv][dom]
        m_ = child != par  # projected G3 hexes point to themselves
        pmap = np.zeros(total, np.int64)
        pmap[child[m_]] = par[m_]
        parent_of[lv] = pmap
    # context: landmass, mountain systems, basins, plates, lakes, climate
    ctx_fields = {k: inp.get(k) for k in ("landmass_id", "mountain_id", "basin_id", "plate_id")}
    proj = inp.get("project")
    fnames = _feature_names(proj)
    landmass_title = _landmass_titles(proj)

    def top_ids(field_arr, lab, k=3):
        if field_arr is None:
            return {}
        v = np.asarray(field_arr).ravel().astype(np.int64)
        ok = (lab >= 0) & (v >= 0)
        if not ok.any():
            return {}
        base_v = int(v[ok].max()) + 1
        key, cnt = np.unique(lab[ok] * base_v + v[ok], return_counts=True)
        out: dict = {}
        for kk, c in zip(key.tolist(), cnt.tolist(), strict=True):
            i, j = divmod(kk, base_v)
            out.setdefault(i, []).append((j, c))
        return {i: sorted(lst, key=lambda t: (-t[1], t[0]))[:k] for i, lst in out.items()}

    tops = {
        lv: {
            k: top_ids(f, lab_level[lv] if lv != 3 else np.where(rid[3] >= base[3], rid[3], -1), 4)
            for k, f in ctx_fields.items()
        }
        for lv in LEVELS
    }
    lake_lab = np.asarray(inp.get("lake")).ravel() if inp.get("lake") is not None else None
    clim = {}
    for k in ("temperature_mean_c", "precipitation_mm_yr"):
        v = inp.get(k)
        if v is not None:
            vv = np.asarray(v, np.float64).ravel()
            clim[k] = vv

    for lv in LEVELS:
        b0, n = ids_by_level[lv]
        st = stats[lv]
        for k in range(n):
            i = b0 + k
            cnt = int(st["cnt"][i])
            fh = st["fam"][i]
            fshare = fh / max(cnt, 1)
            kind_code = int(_region_kind(fh[None])[0])
            rec = {
                "id": i,
                "code": f"G{lv}-{k + 1:04d}",
                "level": lv,
                "kind": C.FAMILIES[kind_code],
                "cell_count": cnt,
                "area_land_km2": cnt * area,
                "centroid_km": (st["sx"][i] / max(cnt, 1), st["sy"][i] / max(cnt, 1)),
                "perimeter_km": float(st["perimeter_km"][i]),
                "elevation_m": {
                    "datum": "sea_level",
                    "valid_cells": int(st["nz"][i]),
                    "mean": float(st["sz"][i] / st["nz"][i]) if st["nz"][i] else None,
                    "min": _f(st["zq"][i][0]),
                    "p10": _f(st["zq"][i][1]),
                    "median": _f(st["zq"][i][2]),
                    "p90": _f(st["zq"][i][3]),
                    "p95": _f(st["zq"][i][4]),
                    "max_coarse": _f(st["zq"][i][5]),
                },
                "relief_meso_m": {
                    "p10": _f(st["rq"][i][0]),
                    "median": _f(st["rq"][i][1]),
                    "p90": _f(st["rq"][i][2]),
                },
                "slope_deg": {"median": _f(st["gq"][i][0]), "p90": _f(st["gq"][i][1])},
                "family_area_fraction": {
                    C.FAMILIES[j]: round(float(s), 4) for j, s in enumerate(fshare) if s > 0
                },
                "local_form_area_fraction": {
                    FORMS[j]: round(float(s) / max(cnt, 1), 4)
                    for j, s in enumerate(st["form"][i])
                    if s > 0
                },
                "children": [],
                "parent": None,
                "not_subdivided": False,
                "quality_flags": [],
                "neighbours": sorted(neigh[lv].get(i, []), key=lambda t: (-t[1], t[0])),
            }
            if st["edge"][i] > 0:
                rec["quality_flags"].append("boundary_truncated")
            if st["q"][i] > 0:
                rec["quality_flags"].append("low_support")
            if st["amb"][i] > 0.5 * cnt:
                rec["quality_flags"].append("ambiguous_class")
            if st["flatart"][i] > 0:
                rec["quality_flags"].append("suspect_flat_artifact")
            if not rec["neighbours"]:
                rec["quality_flags"].append("isolated_land")
            rec["quality_flags"].append("coarse_only")
            ctx = tops[lv]
            rec["landmass_ids"] = [int(j) for j, _c in ctx["landmass_id"].get(i, [])]
            rec["mountain_system_ids"] = [
                int(j) for j, c in ctx["mountain_id"].get(i, []) if c >= 0.1 * cnt
            ]
            rec["basin_ids"] = [int(j) for j, _c in ctx["basin_id"].get(i, [])]
            rec["plate_ids"] = [int(j) for j, _c in ctx["plate_id"].get(i, [])]
            records[i] = rec

    # hierarchy links
    for lv in (2, 3):
        b0, n = ids_by_level[lv]
        for k in range(n):
            i = b0 + k
            p = int(parent_of[lv][i])
            records[i]["parent"] = p
            records[p]["children"].append(i)
    # G1 kind from its children's composition
    for k in range(n1):
        i = base[1] + k
        records[i]["kind"] = _g1_kind(records[i])
    # projection of unsplit G2 leaves
    for k in range(n2):
        i = base[2] + k
        records[i]["not_subdivided"] = not records[i]["children"]
    # cross-references: climate and lakes (area-weighted means over the region)
    for lv in LEVELS:
        lab = (rid[lv] if lv != 3 else np.where(rid[3] >= base[3], rid[3], 0)).astype(np.int64)
        ok = lab > 0
        for k, vv in clim.items():
            good = ok & np.isfinite(vv)
            s = np.bincount(lab[good], weights=vv[good], minlength=total)
            c = np.bincount(lab[good], minlength=total)
            b0, n = ids_by_level[lv]
            for i in range(b0, b0 + n):
                records[i].setdefault("climate", {})[k] = (
                    round(float(s[i] / c[i]), 2) if c[i] else None
                )
        if lake_lab is not None:
            adj = np.zeros(total)
            for d in range(6):
                j = g.nb[:, d]
                lk = (j >= 0) & lake_lab[np.maximum(j, 0)]
                adj += np.bincount(lab[ok & lk], minlength=total)
            b0, n = ids_by_level[lv]
            for i in range(b0, b0 + n):
                records[i]["lake_shore_sides"] = int(adj[i])

    _anchor_and_axes(records, rid, g, total)
    _name_all(records, base, n1, n2, n3, inp, fnames, landmass_title, sec, rid, g)
    shape = (g.height, g.width)
    res = GeomorphAnalysis(
        shape=shape,
        spacing_km=g.spacing_km,
        hex_area_km2=g.hex_area_km2,
        region_id={lv: rid[lv].reshape(shape) for lv in LEVELS},
        local_form=None,
        family=None,
        margin=None,
        quality=None,
        metrics={},
        records=records,
        manifest={},
    )
    res.levels_base = base
    return res


def _f(v):
    return None if v is None or not np.isfinite(v) else round(float(v), 1)


def _g1_kind(rec) -> str:
    fs = rec["family_area_fraction"]
    hi = sum(
        fs.get(k, 0) for k in ("MOUNTAIN", "FOOTHILL", "TABLELAND", "VALLEY", "ESCARPMENT_BREAKS")
    )
    if fs.get("UNRESOLVED", 0) > 0.5:
        return "UNRESOLVED"
    if fs.get("ICE_SURFACE_COMPLEX", 0) > 0.5:
        return "ICE_SURFACE_COMPLEX"
    mz = rec["elevation_m"]["mean"] or 0.0
    if hi >= 0.5 or mz > 1200.0:
        if fs.get("MOUNTAIN", 0) >= 0.5:
            return "MOUNTAIN"
        if fs.get("TABLELAND", 0) >= 0.5:
            return "TABLELAND"
        return "HIGHLAND"
    low = fs.get("PLAIN", 0) + fs.get("COASTAL_COMPLEX", 0) + fs.get("BASIN_DEPRESSION", 0)
    if low >= 0.6:
        return "PLAIN"
    if fs.get("UPLAND_HILLS", 0) >= 0.4:
        return "UPLAND_HILLS"
    return "MIXED"


def _anchor_and_axes(records, rid, g, total):
    """Label anchor (a hex of the region nearest its centroid - always inside), bbox,
    main axis length and axial orientation from the second moments of the hex centres."""
    for lv in LEVELS:
        lab = rid[lv].astype(np.int64)
        ok = lab > 0
        idx = np.flatnonzero(ok)
        la = lab[idx]
        order = np.argsort(la, kind="stable")
        idx, la = idx[order], la[order]
        u, starts = np.unique(la, return_index=True)
        ends = np.append(starts[1:], la.size)
        for r, s, e in zip(u.tolist(), starts.tolist(), ends.tolist(), strict=True):
            rec = records[r]
            if rec is None or rec["level"] != lv:
                continue  # projected G3 hexes (they carry the G2 id)
            cells = idx[s:e]
            xs, ys = g.x[cells], g.y[cells]
            cx, cy = rec["centroid_km"]
            k = int(np.argmin((xs - cx) ** 2 + (ys - cy) ** 2))
            rec["anchor_hex"] = (int(cells[k] % g.width), int(cells[k] // g.width))
            rec["bbox_km"] = (float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max()))
            if cells.size >= 3:
                cov = np.cov(np.vstack([xs, ys]))
                w, v = np.linalg.eigh(cov)
                ax = v[:, 1]
                proj = (xs - cx) * ax[0] + (ys - cy) * ax[1]
                perp = (xs - cx) * -ax[1] + (ys - cy) * ax[0]
                rec["main_axis_length_km"] = round(float(proj.max() - proj.min()) + g.spacing_km, 1)
                rec["width_km"] = round(float(perp.max() - perp.min()) + g.spacing_km, 1)
                rec["orientation_deg"] = round(
                    float(np.degrees(np.arctan2(ax[0], -ax[1])) % 180), 1
                )
            else:
                rec["main_axis_length_km"] = round(g.spacing_km * cells.size, 1)
                rec["width_km"] = round(g.spacing_km, 1)
                rec["orientation_deg"] = None
            rec["extent_max_km"] = round(
                float(np.hypot(xs.max() - xs.min(), ys.max() - ys.min())) + g.spacing_km, 1
            )


def _feature_names(project) -> dict:
    if project is None:
        return {}
    try:
        from .. import names

        return names.feature_names(project)
    except Exception:  # noqa: BLE001 - names need the hydro stage
        return {}


def _landmass_titles(project) -> dict:
    if project is None:
        return {}
    try:
        from ..names import ru

        lands = project.hist.landmasses if project.hist is not None else []
        return {int(m.get("id", i)): ru(m.get("name", str(i))) for i, m in enumerate(lands)}
    except Exception:  # noqa: BLE001
        return {}


def _name_all(records, base, n1, n2, n3, inp, fnames, landmass_title, sec, rid, g):
    seed = inp.get("seed") or "synthetic0"
    mtn_names = {int(k): v for k, v in fnames.get("mountains", {}).items()}
    from ..names import ru

    for lv, n in ((1, n1), (2, n2)):
        recs = [records[base[lv] + k] for k in range(n)]
        # stable allocation order: area desc, then first hex (code)
        order = sorted(recs, key=lambda r: (-r["cell_count"], r["id"]))
        need: dict = {}
        for r in order:
            r["term"] = (
                G1_TERM.get(r["kind"], "край")
                if lv == 1
                else naming.term(r["kind"], r["elevation_m"]["mean"] or 0.0)
            )
            # reuse the existing mountain-system name (registry 6.1.3 renames included)
            if r["kind"] in ("MOUNTAIN", "HIGHLAND") and r["mountain_system_ids"]:
                sid = r["mountain_system_ids"][0]
                if sid in mtn_names:
                    r["proper"] = ru(mtn_names[sid])
                    r["name_source"] = f"mountain_system:{sid}"
                    continue
            if r["area_land_km2"] < naming.PROPER_NAME_MIN_KM2:
                continue  # descriptive label below
            need.setdefault(r["kind"], []).append(r)
        for fam_, lst in sorted(need.items()):
            names_ = naming.proper_names(seed, fam_, len(lst), level=lv)
            for r, nm in zip(lst, names_, strict=True):
                r["proper"] = nm
                r["name_source"] = naming.NAMESPACE
        for r in recs:
            if "proper" in r:
                r["name"] = f"{r['term'][:1].upper()}{r['term'][1:]} {r['proper']}"
        # descriptive labels: small regions near a named neighbour, islands by landmass
        for r in recs:
            if "proper" in r:
                continue
            r["name_source"] = "descriptive"
            host = next((records[j] for j, _l in r["neighbours"] if "proper" in records[j]), None)
            term_ = r["term"]
            if host is not None:
                r["name"] = f"{term_[:1].upper()}{term_[1:]} близ {_genitive(host)}"
            elif r["landmass_ids"] and r["landmass_ids"][0] in landmass_title:
                lm = landmass_title[r["landmass_ids"][0]]
                r["name"] = f"Остров {lm} — неразделённый регион"
            else:
                r["name"] = f"{term_[:1].upper()}{term_[1:]} {r['code']}"
    # G3 sections: descriptive inside the G2
    r3 = rid[3].astype(np.int64)
    ok3 = r3 >= base[3]
    total = len(records)
    sec_hist = np.zeros((total, 8))
    np.add.at(sec_hist, (r3[ok3], np.asarray(sec)[ok3].astype(np.int64)), 1.0)
    for k in range(n3):
        r = records[base[3] + k]
        p = records[r["parent"]]
        code = int(sec_hist[r["id"]].argmax())
        r["section"] = int(code)
        dx = r["centroid_km"][0] - p["centroid_km"][0]
        dy = r["centroid_km"][1] - p["centroid_km"][1]
        central = np.hypot(dx, dy) < 0.15 * max(p.get("extent_max_km", 1.0), 1.0)
        r["term"] = naming._SECTION.get(code, ("участок", ""))[0]
        r["name"] = naming.section_name(code, dx, dy, bool(central))
        r["name_source"] = "descriptive_section"
    for k in range(n2):
        p = records[base[2] + k]
        seen: dict = {}
        for c in sorted(p["children"], key=lambda c: (-records[c]["cell_count"], c)):
            nm = records[c]["name"]
            seen[nm] = seen.get(nm, 0) + 1
            if seen[nm] > 1:
                records[c]["name"] = f"{nm} {seen[nm]}"


def _genitive(rec) -> str:
    t = rec.get("term", "")
    return f"{GENITIVE.get(t, t)} {rec.get('proper', '')}".strip()


# -- validator (GM-13, hard gates) ---------------------------------------------------------
def validate(res: GeomorphAnalysis, domain) -> dict:
    out: dict = {"hard": {}, "warnings": [], "counts": {}}
    dom = domain.ravel()
    land_cells = int(dom.sum())
    g = res._graph
    for lv in LEVELS:
        rid = res.region_id[lv].ravel()
        missing = int((dom & (rid <= 0)).sum())
        outside = int((~dom & (rid > 0)).sum())
        out["hard"][f"G{lv}_coverage"] = {
            "land_cells": land_cells,
            "missing": missing,
            "outside_domain": outside,
            "coverage": (1.0 - missing / land_cells) if land_cells else None,
            "ok": missing == 0 and outside == 0,
        }
        # connectivity: every region one component over real edges
        ids = np.unique(rid[dom]) if land_cells else np.array([], int)
        comp = components(g, dom, labels=rid.astype(np.int64)) if land_cells else None
        ncomp = int(comp.max()) + 1 if comp is not None and (comp >= 0).any() else 0
        out["hard"][f"G{lv}_connected"] = {
            "regions": int(ids.size),
            "components": ncomp,
            "ok": ncomp == ids.size,
        }
        out["counts"][f"G{lv}"] = sum(1 for r in res.records[1:] if r["level"] == lv)
    # nesting: the parent of every hex's child region is its parent-level region
    r1, r2, r3 = (res.region_id[lv].ravel() for lv in LEVELS)
    par = np.array([0] + [r["parent"] or 0 for r in res.records[1:]], dtype=np.int64)
    bad12 = int((dom & (par[r2] != r1)).sum())
    proj = r3 == r2
    bad23 = int((dom & ~proj & (par[r3] != r2)).sum())
    out["hard"]["nesting"] = {
        "G2_in_G1_bad": bad12,
        "G3_in_G2_bad": bad23,
        "ok": bad12 == 0 and bad23 == 0,
    }
    # exact area reconciliation parent = sum(children), with projected leaves
    worst = 0.0
    for r in res.records[1:]:
        if r["children"]:
            s = sum(res.records[c]["area_land_km2"] for c in r["children"])
            worst = max(worst, abs(s - r["area_land_km2"]))
    out["hard"]["area_reconciliation"] = {"max_abs_km2": worst, "ok": worst < 1e-6}
    # no cycles: parents always one level up
    cyc = any(
        r["parent"] is not None and res.records[r["parent"]]["level"] != r["level"] - 1
        for r in res.records[1:]
    )
    out["hard"]["hierarchy_acyclic"] = {"ok": not cyc}
    out["ok"] = all(v.get("ok", True) for v in out["hard"].values())
    # warnings (not errors): flats, sharp steps, large regions, unresolved
    q = res.quality.ravel() if res.quality is not None else np.zeros(dom.size, np.uint8)
    out["warnings"] = [
        {"kind": "suspect_flat_artifact", "cells": int(((q & 16) > 0).sum())},
        {"kind": "sharp_step_edge_grade_gt_0.06", "cells": int(((q & 32) > 0).sum())},
        {"kind": "ambiguous_class", "cells": int(((q & 2) > 0).sum())},
        {"kind": "no_elevation", "cells": int(((q & 8) > 0).sum())},
    ]
    if not land_cells:
        out["coverage_note"] = "no land: coverage not applicable (T13)"
    return out
