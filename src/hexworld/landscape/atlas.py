"""The landscape atlas of a project (TZ 6.1): supports -> classes -> hex composition ->
regions, a read-only analytical layer over the natural snapshot.

Nothing here writes into the natural layers (T02): the atlas is a cached object on the
project keyed by the natural content hash, the profile and the catalogue, never saved into
the world files (an optional sidecar export only).
"""

from __future__ import annotations

import hashlib
import json
import math
import time
from dataclasses import dataclass, field

import numpy as np

from . import axes as ax
from .catalog import DATA, UNKNOWN, Catalog, classify, facet_keys, load_catalog
from .morphometry import morphometry

ATLAS_VERSION = "landscape-atlas-6.1-1"
#: class code of supports without an archetype: 10000 + facet key index (descriptive type)
FACET_BASE = 10000
#: the unknown mass of a hex (no evidence for the essential axes, or unknown domain)
UNKNOWN_CLASS = -1


def load_profile(path=None) -> dict:
    return json.loads((path or DATA / "reference_profile.json").read_text(encoding="utf-8"))


def natural_hash(project) -> str:
    """Hash of every natural content array of the project (owners' content hashes)."""
    parts = []
    for a in (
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
    ):
        v = getattr(project, a, None)
        if v is not None and hasattr(v, "content_hashes"):
            parts += [f"{a}:{k}={h}" for k, h in sorted(v.content_hashes().items())]
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


@dataclass
class LandscapeAtlas:
    version: str
    view: str
    source_hash: str
    profile_hash: str
    catalog_hash: str
    shape: tuple
    hex_area_km2: float
    supports: dict  # arrays over S supports
    facet_keys: list
    facet_rows: np.ndarray
    facet_axes: tuple
    composition: dict  # CSR over hexes: offsets, cls, area
    hex: dict  # per-hex summary arrays
    seafloor: dict
    shoreline: dict
    morph: dict
    regions: dict = field(default_factory=dict)
    thematic: dict = field(default_factory=dict)
    diagnostics: dict = field(default_factory=dict)
    catalog: Catalog | None = None
    profile: dict | None = None

    # -- queries ------------------------------------------------------------------------
    def class_label(self, c: int, lang: str = "ru") -> str:
        if c == UNKNOWN_CLASS:
            return "нет данных" if lang == "ru" else "unknown"
        if c >= FACET_BASE:
            return describe_facet(self, c - FACET_BASE, lang)
        r = self.catalog.rules[c]
        return r.label_ru if lang == "ru" else r.label_en

    def class_id(self, c: int) -> str:
        if c == UNKNOWN_CLASS:
            return "unknown"
        if c >= FACET_BASE:
            return "facet:" + self.facet_keys[c - FACET_BASE]
        return self.catalog.rules[c].id

    def hex_composition(self, flat: int) -> list[tuple[int, float]]:
        off = self.composition["offsets"]
        a, b = int(off[flat]), int(off[flat + 1])
        rows = list(
            zip(
                self.composition["cls"][a:b].tolist(),
                self.composition["area"][a:b].tolist(),
                strict=True,
            )
        )
        return sorted(rows, key=lambda t: -t[1])

    def supports_of_hex(self, flat: int) -> np.ndarray:
        return np.nonzero(self.supports["hex"] == int(flat))[0]


# -- classification ------------------------------------------------------------------------
def _classify_surface(cat, sup):
    dom = sup["domain"]
    codes = sup["codes"]
    S = dom.size
    primary = np.full(S, -1, dtype=np.int16)
    accepted = np.zeros(S, dtype=np.uint8)
    unres = np.zeros(S, dtype=np.uint8)
    unres_first = np.full(S, -1, dtype=np.int16)
    for dname in ("land", "inland_water", "estuary_water", "marine_water"):
        sel = dom == ax.D[dname]
        if not sel.any():
            continue
        c = classify(cat, codes, "surface", dname, sel)
        primary = np.where(sel, c.primary, primary)
        accepted = np.where(sel, c.n_accepted, accepted)
        unres = np.where(sel, c.n_unresolved_above, unres)
        unres_first = np.where(sel, c.unresolved_first, unres_first)
    return primary, accepted, unres, unres_first


ESSENTIAL = {
    "land": ("terrain", "cover"),
    "inland_water": ("water_type",),
    "estuary_water": ("water_type",),
    "marine_water": ("ocean_thermal", "sea_ice"),
}


def _known_mask(sup):
    dom, codes = sup["domain"], sup["codes"]
    known = np.zeros(dom.size, dtype=bool)
    for dname, need in ESSENTIAL.items():
        sel = dom == ax.D[dname]
        k = np.zeros(dom.size, dtype=bool)
        for a in need:
            k |= codes[a] >= 2
        known |= sel & k
    return known


def composition_csr(hexes, cls, area, n):
    """Sparse class areas per hex: one entry per (hex, class), exact sums."""
    key = hexes.astype(np.int64) * 2**20 + (cls.astype(np.int64) + 1)
    order = np.argsort(key, kind="stable")
    key_s = key[order]
    uniq, start = np.unique(key_s, return_index=True)
    sums = np.add.reduceat(area[order], start) if uniq.size else np.zeros(0)
    h = uniq // 2**20
    c = uniq % 2**20 - 1
    offsets = np.zeros(n + 1, dtype=np.int64)
    np.add.at(offsets, h + 1, 1)
    offsets = np.cumsum(offsets)
    return {"offsets": offsets, "cls": c.astype(np.int64), "area": sums}


def hex_summary(comp, n, hex_area, prof):
    """Dominant class (share of the *whole* area), mosaic flag, known coverage, Shannon H,
    effective number of types, Simpson (T42-T44)."""
    off, cls, area = comp["offsets"], comp["cls"], comp["area"]
    counts = np.diff(off)
    hid = np.repeat(np.arange(n), counts)
    total = np.bincount(hid, weights=area, minlength=n)
    unknown = np.bincount(hid, weights=np.where(cls == UNKNOWN_CLASS, area, 0.0), minlength=n)
    share = area / np.maximum(total[hid], 1e-12)
    known_share = np.where(cls == UNKNOWN_CLASS, 0.0, share)
    # dominant: largest share of the full area among known classes
    order = np.lexsort((cls, -known_share, hid))
    first = np.zeros(n, dtype=bool)
    dom = np.full(n, UNKNOWN_CLASS, dtype=np.int64)
    dom_share = np.zeros(n)
    second = np.zeros(n)
    idx_sorted = order
    h_sorted = hid[idx_sorted]
    start = np.r_[0, np.nonzero(np.diff(h_sorted))[0] + 1] if h_sorted.size else np.zeros(0, int)
    hs = h_sorted[start] if h_sorted.size else np.zeros(0, int)
    dom[hs] = cls[idx_sorted[start]]
    dom_share[hs] = known_share[idx_sorted[start]]
    nxt = start + 1
    okn = nxt < h_sorted.size
    okn[okn] &= h_sorted[nxt[okn]] == hs[okn]
    second[hs[okn]] = known_share[idx_sorted[nxt[okn]]]
    first[hs] = True
    dom = np.where(dom_share > 0, dom, UNKNOWN_CLASS)
    m = prof["mosaic"]
    coverage = np.where(total > 0, 1.0 - unknown / np.maximum(total, 1e-12), 0.0)
    mosaic = (dom_share < m["min_dominant_fraction"]) | (dom_share - second < m["min_top_gap"])
    mosaic &= total > 0
    low_cov = coverage < m["min_known_coverage"]
    p = np.where(cls == UNKNOWN_CLASS, 0.0, share)
    with np.errstate(divide="ignore", invalid="ignore"):
        plogp = np.where(p > 0, p * np.log(p), 0.0)
    h_full = -np.bincount(hid, weights=plogp, minlength=n)  # over the known partition
    simpson = 1.0 - np.bincount(hid, weights=p * p, minlength=n)
    # conditional entropy on the known part only (labelled separately, T44)
    pk = np.where(cls == UNKNOWN_CLASS, 0.0, area / np.maximum((total - unknown)[hid], 1e-12))
    with np.errstate(divide="ignore", invalid="ignore"):
        pklog = np.where(pk > 0, pk * np.log(pk), 0.0)
    h_known = -np.bincount(hid, weights=pklog, minlength=n)
    del first
    return {
        "dominant": dom,
        "dominant_share": dom_share,
        "second_share": second,
        "mosaic": mosaic,
        "known_coverage": coverage,
        "dominant_known_only": low_cov & (dom >= 0),
        "total_km2": total,
        "unknown_km2": unknown,
        "shannon_h": h_full,
        "shannon_h_known_conditional": h_known,
        "effective_types": np.exp(h_known),
        "simpson": simpson,
    }


# -- shoreline ---------------------------------------------------------------------------------
def shoreline(project, cat, hydrography=None) -> dict:
    """Coarse coastal interface: every shared edge between a land hex and an ocean hex
    (length = hex side, ``coarse``), typed by the owner coast class of the land hex, and
    connected coastal stretches of one type along neighbouring land hexes (opposite banks
    of a strait are never neighbours, so never one stretch)."""
    from ..hydrography.geometry import _nbr_table
    from ..stages.coasts import COAST_TYPES

    lay = project.layout
    L = project.hydro.layers
    land = np.asarray(L["land_mask"]).ravel()
    ocean = np.asarray(L["ocean_mask"]).ravel()
    lake = np.asarray(L["lake_id"]).ravel() >= 0
    nbr = _nbr_table(lay)
    side_km = lay.spacing_km / math.sqrt(3.0)
    a_, b_ = [], []
    lake_edges = 0
    for d in range(6):
        j = nbr[:, d]
        ok = (j >= 0) & land
        jj = np.where(ok, j, 0)
        e = ok & ocean[jj]
        a_.append(np.nonzero(e)[0])
        b_.append(jj[e])
        lake_edges += int((ok & lake[jj] & ~land[jj]).sum())
    a = np.concatenate(a_)
    b = np.concatenate(b_)
    coast = np.asarray(L.get("coast_type", np.zeros(lay.height * lay.width))).ravel()
    names = list(COAST_TYPES)
    tok_names = [ax.COAST_TO_TOKEN.get(x) for x in names]
    # a "beach" is sandy only with sand evidence of the 5.3 aeolian / coastal owner
    Ea = getattr(project, "earth", None)
    sand = (
        (np.asarray(Ea.layers["sand_thickness_m"]).ravel() >= 0.5)
        if (Ea is not None and "sand_thickness_m" in Ea.layers)
        else np.zeros(land.size, bool)
    )
    t = coast[a].astype(np.int64)
    tok = np.array(
        [tok_names[k] if 0 <= k < len(tok_names) else None for k in t.tolist()], dtype=object
    )
    beach = tok == "beach"
    tok[beach & sand[a]] = "sandy_beach"
    tok[beach & ~sand[a]] = None  # material unknown
    codes = np.array(
        [cat.code("coast_type", x) if x is not None else UNKNOWN for x in tok.tolist()],
        dtype=np.uint8,
    )
    c = classify(cat, {"coast_type": codes}, "shoreline", "coast_interface")
    length = np.full(a.size, side_km)
    # stretches: land coastal hexes of one type that are neighbours
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    coast_hex = np.unique(a)
    pos = -np.ones(land.size, dtype=np.int64)
    pos[coast_hex] = np.arange(coast_hex.size)
    hex_type = np.full(land.size, -2, dtype=np.int64)
    np.maximum.at(hex_type, a, c.primary.astype(np.int64))
    src, dst = [], []
    for d in range(6):
        j = nbr[coast_hex, d]
        ok = (j >= 0) & (pos[np.maximum(j, 0)] >= 0)
        ok &= hex_type[coast_hex] == hex_type[np.maximum(j, 0)]
        src.append(pos[coast_hex[ok]])
        dst.append(pos[j[ok]])
    src, dst = np.concatenate(src), np.concatenate(dst)
    g = coo_matrix((np.ones(src.size), (src, dst)), shape=(coast_hex.size,) * 2)
    _k, lab = connected_components(g, directed=False) if coast_hex.size else (0, np.zeros(0, int))
    stretch = lab[pos[a]] if a.size else np.zeros(0, int)
    return {
        "land_hex": a,
        "sea_hex": b,
        "length_km": length,
        "token": codes,
        "primary": c.primary,
        "stretch": stretch.astype(np.int64),
        "n_stretches": int(stretch.max() + 1) if stretch.size else 0,
        "lake_margin_edges": lake_edges,
        "support": "coarse wet/dry shared hex edges",
        "measurement_scale_km": side_km,
    }


# -- the atlas -----------------------------------------------------------------------------------
def build_atlas(
    project,
    view: str = "actual",
    profile=None,
    catalog=None,
    regions=True,
    hydrography=None,
    report=None,
) -> LandscapeAtlas:
    """Build the atlas. ``report(stage, fraction)`` (optional) is called between stages; it
    may raise to cancel (the GUI worker does), nothing is stored until the build ends."""
    report = report or (lambda _stage, _fraction: None)
    t0 = time.perf_counter()
    report("landscape_hydrography", 0.0)
    cat = catalog or load_catalog()
    prof = profile or load_profile()
    tim = {}
    if hydrography is None:
        from ..hydrography import get_hydrography

        hydrography = get_hydrography(project)
    tim["hydrography"] = time.perf_counter() - t0
    report("landscape_morphometry", 0.05)
    t = time.perf_counter()
    morph = morphometry(project, prof)
    tim["morphometry"] = time.perf_counter() - t
    report("landscape_axes", 0.15)
    t = time.perf_counter()
    sup = ax.build(project, morph, prof, cat, view=view, hydrography=hydrography)
    tim["axes"] = time.perf_counter() - t
    report("landscape_classes", 0.22)
    t = time.perf_counter()
    primary, accepted, unres, unres_first = _classify_surface(cat, sup)
    codes = sup["codes"]
    fk_idx, keys, rows, order = facet_keys(cat, codes, sup["domain"])
    known = _known_mask(sup)
    cls = np.where(
        primary >= 0, primary.astype(np.int64), np.where(known, FACET_BASE + fk_idx, UNKNOWN_CLASS)
    )
    cls = np.where(sup["domain"] == ax.D["unknown_domain"], UNKNOWN_CLASS, cls)
    sup.update(
        {
            "primary": primary,
            "n_accepted": accepted,
            "n_unresolved_above": unres,
            "unresolved_first": unres_first,
            "facet": fk_idx,
            "cls": cls,
            "known": known,
        }
    )
    tim["classify"] = time.perf_counter() - t
    report("landscape_composition", 0.35)
    t = time.perf_counter()
    n = sup["n_hex"]
    comp = composition_csr(sup["hex"], cls, sup["area_km2"], n)
    hs = hex_summary(comp, n, sup["hex_area_km2"], prof)
    sf = sup.pop("seafloor")
    c_sf = classify(cat, sf["codes"], "seafloor", "marine_water")
    sf["primary"] = c_sf.primary
    sf["unresolved_first"] = c_sf.unresolved_first
    shore = shoreline(project, cat, hydrography)
    tim["composition"] = time.perf_counter() - t
    atlas = LandscapeAtlas(
        version=ATLAS_VERSION,
        view=view,
        source_hash=natural_hash(project),
        profile_hash=hashlib.sha256(json.dumps(prof, sort_keys=True).encode()).hexdigest()[:16],
        catalog_hash=cat.sha256[:16],
        shape=(project.layout.height, project.layout.width),
        hex_area_km2=sup["hex_area_km2"],
        supports=sup,
        facet_keys=keys,
        facet_rows=rows,
        facet_axes=tuple(order),
        composition=comp,
        hex=hs,
        seafloor=sf,
        shoreline=shore,
        morph=morph,
        catalog=cat,
        profile=prof,
    )
    if regions:
        from .regions import regionalize

        report("landscape_regions", 0.4)
        t = time.perf_counter()
        atlas.regions = regionalize(project, atlas)
        tim["regions"] = time.perf_counter() - t
        from .thematic import thematic_links

        report("landscape_thematic", 0.95)
        t = time.perf_counter()
        atlas.thematic = thematic_links(project, atlas, hydrography)
        tim["thematic"] = time.perf_counter() - t
    tim["total"] = time.perf_counter() - t0
    atlas.diagnostics = diagnostics(atlas, tim)
    return atlas


def diagnostics(atlas, tim) -> dict:
    sup = atlas.supports
    a = sup["area_km2"]
    n = sup["n_hex"]
    hex_total = np.bincount(sup["hex"], weights=a, minlength=n)
    err = float(np.max(np.abs(hex_total - atlas.hex_area_km2)) / atlas.hex_area_km2) if n else 0.0
    by_dom = {d: float(a[sup["domain"] == i].sum()) for i, d in enumerate(ax.DOMAINS)}
    out = {
        "supports": int(a.size),
        "facet_keys": len(atlas.facet_keys),
        "area_closure_max_rel_error": err,
        "area_by_domain_km2": by_dom,
        "classified_share_land": float(
            a[(sup["domain"] == ax.D["land"]) & (sup["primary"] >= 0)].sum()
            / max(by_dom["land"], 1e-9)
        ),
        "unknown_share": float(a[sup["cls"] == UNKNOWN_CLASS].sum() / max(a.sum(), 1e-9)),
        "classes_present": int(np.unique(sup["primary"][sup["primary"] >= 0]).size),
        "seafloor_supports": int(atlas.seafloor["hex"].size),
        "shoreline_edges": int(atlas.shoreline["land_hex"].size),
        "coast_stretches": atlas.shoreline["n_stretches"],
        "morphometry": atlas.morph["status"],
        "water_column": "disabled: the ocean owner has surface fields only (SST, sea ice, "
        "upwelling); no deep temperature / salinity / oxygen, so no 3D classes (T70)",
        "views": {
            "surface": "supports",
            "seafloor": "marine hexes (projected footprint)",
            "shoreline": "wet/dry shared hex edges (coarse)",
        },
        "timings_s": {k: round(v, 3) for k, v in tim.items()},
    }
    if atlas.regions:
        out["regions"] = {lv: len(r["records"]) for lv, r in atlas.regions["levels"].items()}
    return out


# -- names ------------------------------------------------------------------------------------
TOKEN_RU = {
    "terrain": {
        "plain": "равнина",
        "hills": "холмы",
        "plateau": "плато",
        "foothills": "предгорья",
        "mountains": "горы",
        "valley_floor": "днище долины",
        "basin_floor": "днище котловины",
        "escarpment": "уступ",
        "coastal_lowland": "приморская низменность",
        "other": "прочий рельеф",
    },
    "cover": {
        "forest": "лес",
        "woodland": "редколесье",
        "grassland": "травяной покров",
        "savanna": "саванна",
        "shrubland": "кустарники",
        "tundra": "тундра",
        "sparse": "разреженный покров",
        "bare": "без растительности",
        "wet_vegetation": "болотная растительность",
        "forest_steppe": "лесостепь",
        "forest_tundra": "лесотундра",
        "other": "прочий покров",
    },
    "climate": {
        "tropical": "тропический",
        "subtropical": "субтропический",
        "temperate": "умеренный",
        "boreal": "бореальный",
        "polar": "полярный",
        "alpine_effective": "высокогорный",
    },
    "moisture": {
        "perhumid": "переувлажнённый",
        "humid": "влажный",
        "subhumid": "полувлажный",
        "semiarid": "полузасушливый",
        "arid": "аридный",
        "hyperarid": "гипераридный",
    },
    "water_type": {
        "lake": "озеро",
        "inland_sea": "внутреннее море",
        "seasonal_lake": "пересыхающий водоём",
        "river": "река",
        "estuary": "эстуарий",
    },
    "substrate": {
        "rock": "скальный",
        "gravel": "щебнистый",
        "scree": "осыпной",
        "sand": "песчаный",
        "silt": "алевритовый",
        "clay": "глинистый",
        "alluvium": "аллювиальный",
        "till": "моренный",
        "loess": "лёссовый",
        "peat": "торфяной",
        "regolith": "элювиальный",
        "lava": "лавовый",
        "ash": "пепловый",
        "soft_sediment": "мягкий осадок",
        "hard_substrate": "твёрдое дно",
        "mixed": "смешанный",
    },
    "genesis": {
        "fluvial": "речное",
        "lacustrine": "озёрное",
        "glacial": "ледниковое",
        "glaciofluvial": "водно-ледниковое",
        "aeolian": "эоловое",
        "marine": "морское",
        "tectonic": "тектоническое",
        "volcanic": "вулканическое",
        "karst": "карстовое",
        "periglacial": "мерзлотное",
        "mass_movement": "склоновое",
        "weathering": "выветривания",
        "biogenic": "биогенное",
        "mixed": "смешанное",
    },
    "ocean_thermal": {
        "polar": "полярные воды",
        "temperate": "умеренные воды",
        "tropical": "тропические воды",
        "subtropical": "субтропические воды",
    },
}


def describe_facet(atlas, k: int, lang="ru") -> str:
    """Descriptive name of an unnamed axis combination from its confirmed tokens only."""
    cat = atlas.catalog
    row = atlas.facet_rows[k]
    vals = {a: cat.value(a, int(row[j + 1])) for j, a in enumerate(atlas.facet_axes)}
    if lang != "ru":
        parts = [
            vals.get(a)
            for a in ("climate", "moisture", "cover", "terrain", "water_type", "ocean_thermal")
            if vals.get(a) not in ("unknown", "not_applicable", None)
        ]
        return " ".join(parts) or "undifferentiated"
    t = TOKEN_RU
    words = []
    for a in ("cover", "terrain", "water_type", "ocean_thermal"):
        v = vals.get(a)
        if v in t.get(a, {}):
            words.append(t[a][v])
    clim = [t[a][vals[a]] for a in ("climate", "moisture") if vals.get(a) in t.get(a, {})]
    if vals.get("substrate") in t["substrate"]:
        clim.append(f"субстрат {t['substrate'][vals['substrate']]}")
    s = ", ".join(words) if words else "неопределённый комплекс"
    if clim:
        s += " (" + ", ".join(clim) + ")"
    return s[0].upper() + s[1:]
