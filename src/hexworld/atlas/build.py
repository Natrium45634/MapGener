"""Natural atlas core (ATL-01 ... ATL-04): the feature registry, the membership schemes, the
grouped statistics and the typed relations of one world snapshot.

Read-only: every array of the project is read, nothing is written into the world (A57).
The atlas keeps foreign keys to the owners of the source objects (landmasses of the history
stage, the GM regions, the hydrography rivers and systems, hydrology lakes, volcanism,
minerals, the landscape regionalization, the wonders registry) and never copies a second
entity of the same object.

Membership schemes are dense ``int32`` arrays (feature index per hex, ``-1`` none): the
hover lookup is ``O(1)`` and the exact boundary of a polygon feature is the set of hex sides
whose two hexes differ in the scheme (``outline``), cached per scheme, never a flood fill.
Inside one scheme the features are disjoint (a partition of its domain); between schemes the
relations are many-to-many (``overlaps`` with both fractions, ``adjacent_to`` with the border
length, ``drains_to`` / ``flows_to``, ``originates_in`` / ``mouth_in``, ``located_in``,
``member_of``, ``parent_of``).
"""

from __future__ import annotations

import hashlib
import time
import warnings
from dataclasses import dataclass, field

import numpy as np

from . import metrics as M

SCHEMA_VERSION = "natural-atlas/1.0"
ATLAS_VERSION = "1.0.0"
#: a landmass of at least this area is a continent (the toponymy rule, places._landmass_title)
CONTINENT_KM2 = 1.0e6

SCHEMES = {
    "landmass": "Материки и острова",
    "g1": "GM-области (G1)",
    "g2": "GM-регионы (G2)",
    "g3": "GM-подрегионы (G3)",
    "mountain": "Горные системы",
    "basin": "Водосборы",
    "sea": "Океаны и моря",
    "lake": "Озёра",
    "glacier": "Ледники",
    "landscape": "Ландшафтные страны (L5)",
}
SCHEME_DOMAIN = {
    "landmass": "land",
    "g1": "land",
    "g2": "land",
    "g3": "land",
    "mountain": "land",
    "basin": "land",
    "sea": "ocean",
    "lake": "inland_water",
    "glacier": "land",
    "landscape": "land",
}

KIND_RU = {
    "continent": "материк",
    "island": "остров",
    "archipelago": "архипелаг",
    "gm_g1": "GM-область (G1)",
    "gm_g2": "GM-регион (G2)",
    "gm_g3": "GM-подрегион (G3)",
    "mountain_system": "горная система",
    "basin": "водосборный бассейн",
    "river": "река",
    "lake": "озеро",
    "ocean": "океан",
    "sea": "море",
    "marine_unit": "морская техническая единица",
    "glacier": "ледник / ледниковая система",
    "landscape_region": "ландшафтная страна",
    "volcano": "вулкан / вулканическая система",
    "mineral_province": "минеральная провинция",
    "mineral_system": "рудная система (месторождение)",
    "natural_feature": "природный объект",
}
FAMILY_OF_KIND = {
    "continent": "land",
    "island": "land",
    "archipelago": "land",
    "gm_g1": "geomorphology",
    "gm_g2": "geomorphology",
    "gm_g3": "geomorphology",
    "mountain_system": "geomorphology",
    "basin": "hydrology",
    "river": "hydrology",
    "lake": "inland_water",
    "ocean": "marine",
    "sea": "marine",
    "marine_unit": "marine",
    "glacier": "cryosphere",
    "landscape_region": "landscape",
    "volcano": "volcanism",
    "mineral_province": "minerals",
    "mineral_system": "minerals",
    "natural_feature": "records",
}
#: relation kinds (ATL-03 table)
RELATIONS = (
    "parent_of",
    "member_of",
    "overlaps",
    "adjacent_to",
    "drains_to",
    "flows_to",
    "originates_in",
    "mouth_in",
    "connects",
    "located_in",
    "affects",
    "derived_from",
)
#: wonders types that are already objects of their owners (no second entity)
_WONDER_SKIP = {"mountain_massif", "river_system", "lake", "volcanic_cone"}


@dataclass
class Feature:
    idx: int
    fid: str
    kind: str
    name: str
    geometry: str  # polygon | line | point | group
    scheme: str | None = None
    source: dict = field(default_factory=dict)
    aliases: list = field(default_factory=list)
    named: bool = False
    parent: int | None = None
    anchor: tuple | None = None  # (col, row) label / point hex
    xy_km: tuple | None = None
    tags: list = field(default_factory=list)
    quality: list = field(default_factory=list)
    metrics: dict = field(default_factory=dict)
    info: dict = field(default_factory=dict)

    @property
    def family(self) -> str:
        return FAMILY_OF_KIND.get(self.kind, "other")

    @property
    def kind_ru(self) -> str:
        return KIND_RU.get(self.kind, self.kind)

    def area(self) -> float | None:
        for k in ("dry_land_area_km2", "ocean_area_km2", "inland_water_area_km2", "area_km2"):
            v = self.metrics.get(k)
            if v is not None and v.get("value") is not None:
                return float(v["value"])
        return None


@dataclass
class NaturalAtlas:
    shape: tuple
    spacing_km: float
    hex_area_km2: float
    features: list
    schemes: dict
    relations: list
    manifest: dict
    world: dict
    input_hashes: dict
    timings: dict = field(default_factory=dict)
    issues: list = field(default_factory=list)
    by_fid: dict = field(default_factory=dict, repr=False)
    rel_index: dict = field(default_factory=dict, repr=False)
    _edges: dict = field(default_factory=dict, repr=False)
    _outline: dict = field(default_factory=dict, repr=False)
    _nb: object = field(default=None, repr=False)
    _cx: object = field(default=None, repr=False)
    _cy: object = field(default=None, repr=False)
    _lines: dict = field(default_factory=dict, repr=False)
    _search: object = field(default=None, repr=False)
    part_keys: dict = field(default_factory=dict, repr=False)

    # -- registry API (ATL-10 get_feature / get_context) ----------------------------------
    def get(self, key) -> Feature | None:
        if isinstance(key, (int, np.integer)):
            return self.features[int(key)] if 0 <= int(key) < len(self.features) else None
        return self.by_fid.get(str(key))

    def at(self, col: int, row: int, scheme: str) -> Feature | None:
        lab = self.schemes.get(scheme)
        if lab is None:
            return None
        i = int(lab[row * self.shape[1] + col])
        return self.features[i] if i >= 0 else None

    def context(self, col: int, row: int, schemes=None) -> dict:
        """Feature of every scheme at a hex (``None`` where the hex is outside its domain)."""
        return {s: self.at(col, row, s) for s in (schemes or self.schemes)}

    def relations_of(self, idx: int, kind: str | None = None, direction: str = "any") -> list:
        out = []
        for r in self.rel_index.get(int(idx), ()):
            rel = self.relations[r]
            if kind is not None and rel["rel"] != kind:
                continue
            if direction == "out" and rel["a"] != idx:
                continue
            if direction == "in" and rel["b"] != idx:
                continue
            out.append(rel)
        return out

    def children(self, idx: int) -> list:
        return [
            self.features[r["b"]]
            for r in self.relations_of(idx, "parent_of", "out")
            if r["a"] == idx
        ]

    def members(self, idx: int) -> list:
        return [self.features[r["a"]] for r in self.relations_of(idx, "member_of", "in")]

    # -- geometry (ATL-04) -------------------------------------------------------------------
    def mask(self, idx: int) -> np.ndarray:
        f = self.features[idx]
        if f.scheme is None:
            if f.geometry == "group":
                m = np.zeros(self.shape[0] * self.shape[1], bool)
                for mem in self.members(idx):
                    m |= self.mask(mem.idx).ravel()
                return m.reshape(self.shape)
            out = np.zeros(self.shape, bool)
            if f.anchor is not None:
                out[f.anchor[1], f.anchor[0]] = True
            for c in f.info.get("cells", ()):  # line features: the channel cells
                out.flat[int(c)] = True
            return out
        return (self.schemes[f.scheme] == idx).reshape(self.shape)

    def _boundary(self, scheme: str):
        e = self._edges.get(scheme)
        if e is not None:
            return e
        lab = self.schemes[scheme]
        nb = self._nb
        cells, dirs = [], []
        for d in range(6):
            j = nb[:, d]
            other = np.where(j >= 0, lab[np.maximum(j, 0)], -2)
            # a window-edge side stays open: the feature continues beyond the map (A19)
            b = (lab >= 0) & (j >= 0) & (other != lab)
            cells.append(np.flatnonzero(b))
            dirs.append(np.full(int(b.sum()), d, np.int8))
        c = np.concatenate(cells)
        d = np.concatenate(dirs)
        o = np.argsort(lab[c], kind="stable")
        c, d = c[o], d[o]
        e = {"cells": c, "dirs": d, "lab": lab[c]}
        self._edges[scheme] = e
        return e

    def outline(self, idx: int):
        """Exact boundary of a polygon feature: hex sides with exactly one side inside
        (holes and every part included), world km ``(starts, ends)``; cached."""
        hit = self._outline.get(idx)
        if hit is not None:
            return hit
        f = self.features[idx]
        if f.geometry == "group":
            parts = [self.outline(m.idx) for m in self.members(idx)]
            parts = [p for p in parts if p is not None]
            if not parts:
                return None
            out = (np.vstack([p[0] for p in parts]), np.vstack([p[1] for p in parts]))
        elif f.scheme is None:
            return None
        else:
            e = self._boundary(f.scheme)
            lo, hi = np.searchsorted(e["lab"], [idx, idx + 1])
            c, d = e["cells"][lo:hi], e["dirs"][lo:hi].astype(np.int64)
            out = side_segments(self, c, d)
        if len(self._outline) > 512:
            self._outline.clear()
        self._outline[idx] = out
        return out

    def line(self, idx: int) -> list:
        """Polylines (km) of a line feature (river main stem)."""
        return self._lines.get(idx, [])


def side_segments(atlas, cells, dirs):
    from .. import hexgrid

    sp = atlas.spacing_km
    half = 0.5 * sp / np.sqrt(3.0)
    dv = np.zeros((6, 2))
    for d, (dq, dr) in enumerate(hexgrid.AXIAL_DIRECTIONS):
        x, y = hexgrid.axial_to_plane(dq, dr, 1.0)
        ln = float(np.hypot(float(x), float(y)))
        dv[d] = (float(x) / ln, float(y) / ln)
    ux, uy = dv[dirs, 0], dv[dirs, 1]
    cx, cy = atlas._cx[cells], atlas._cy[cells]
    mx = cx + ux * 0.5 * sp
    my = cy + uy * 0.5 * sp
    px, py = -uy * half, ux * half
    return np.column_stack([mx - px, my - py]), np.column_stack([mx + px, my + py])


# ==========================================================================================
# build
# ==========================================================================================
def _layer(project, name):
    try:
        v = project.layer(name)
    except Exception:  # noqa: BLE001 - a missing stage or an old save
        v = None
    return None if v is None else np.asarray(v)


def _monthly(project, name):
    env = getattr(project, "env", None)
    mon = getattr(env, "monthly", None) if env is not None else None
    if isinstance(mon, dict) and name in mon:
        return np.asarray(mon[name])
    v = _layer(project, name)
    return v if v is not None and v.ndim == 3 and v.shape[0] == 12 else None


def _sha(a) -> str | None:
    if a is None:
        return None
    a = np.ascontiguousarray(a)
    h = hashlib.sha256()
    h.update(str(a.dtype).encode())
    h.update(str(a.shape).encode())
    h.update(a.view(np.uint8).ravel() if a.dtype != bool else a.astype(np.uint8).ravel())
    return h.hexdigest()[:16]


#: primary arrays hashed before / after atlas actions (A57)
PRIMARY = (
    "elevation_m",
    "land_mask",
    "ocean_mask",
    "lake_id",
    "landmass_id",
    "soil_fertility_potential",
    "dominant_land_biome",
)


def primary_hashes(project) -> dict:
    out = {k: _sha(_layer(project, k)) for k in PRIMARY}
    for k in ("temperature_monthly_c", "precip_monthly_mm"):
        out[k] = _sha(_monthly(project, k))
    return out


def _short(*parts) -> str:
    return hashlib.sha256("|".join(map(str, parts)).encode()).hexdigest()[:12]


class _Builder:
    def __init__(self, project, report=None, landscape: bool = True, wonders: bool = True):
        self.p = project
        self.report = report
        self.want_landscape = landscape
        self.want_wonders = wonders
        lay = project.layout
        self.w, self.h = int(lay.width), int(lay.height)
        self.n = self.w * self.h
        self.A = float(lay.hex_area_km2)
        self.sp = float(lay.spacing_km)
        self.side = self.sp / np.sqrt(3.0)
        cx, cy = lay.centers()
        self.cx = np.asarray(cx, np.float64).ravel()
        self.cy = np.asarray(cy, np.float64).ravel()
        self.features: list[Feature] = []
        self.schemes: dict = {}
        self.ranges: dict = {}
        self.relations: list = []
        self.timings: dict = {}
        self.notes: list = []
        self.missing: dict = {}
        from ..geomorphology.graph import build_graph

        wrap = getattr(getattr(project, "config", None), "mode", "") == "planet"
        self.graph = build_graph(lay, wrap_x=wrap)
        self.nb = self.graph.nb

    # -- helpers ---------------------------------------------------------------------------
    def step(self, frac, text):
        if self.report is not None:
            try:
                self.report(frac, text)
            except TypeError:
                self.report(text)

    def add(self, **kw) -> Feature:
        f = Feature(idx=len(self.features), **kw)
        self.features.append(f)
        return f

    def rel(self, a, rel, b, directed=True, scope="", source="", quality="model", **metrics):
        self.relations.append(
            {
                "a": int(a),
                "rel": rel,
                "b": int(b),
                "directed": bool(directed),
                "scope": scope,
                "source": source,
                "quality": quality,
                "metrics": {
                    k: M.finite(v) if not isinstance(v, str) else v for k, v in metrics.items()
                },  # fmt: skip
            }
        )

    def anchor_of(self, cells) -> tuple:
        """A member hex nearest the centroid (the label point lies inside the support)."""
        cells = np.asarray(cells, np.int64)
        mx, my = self.cx[cells].mean(), self.cy[cells].mean()
        k = int(cells[np.argmin((self.cx[cells] - mx) ** 2 + (self.cy[cells] - my) ** 2)])
        return (k % self.w, k // self.w)

    def scheme_from_ids(self, name, ids, fmap):
        """Dense scheme array from a source id raster and {source id: feature idx}."""
        lab = np.full(self.n, -1, np.int32)
        ids = np.asarray(ids).ravel().astype(np.int64)
        if fmap:
            top = max(int(ids.max(initial=-1)), max(fmap)) + 1
            lut = np.full(top + 1, -1, np.int32)
            for k, v in fmap.items():
                if k >= 0:
                    lut[k] = v
            ok = ids >= 0
            lab[ok] = lut[np.minimum(ids[ok], top)]
        self.schemes[name] = lab
        return lab

    # -- inputs ------------------------------------------------------------------------------
    def inputs(self):
        p = self.p
        L = p.hydro.layers
        self.land = np.asarray(L["land_mask"], bool).ravel()
        om = L.get("ocean_mask")
        self.ocean = (np.asarray(om, bool) if om is not None else ~self.land.reshape(
            self.h, self.w)).ravel()  # fmt: skip
        self.lake_id = np.asarray(L.get("lake_id", np.full(self.n, -1))).ravel()
        self.z = np.asarray(L["elevation_m"], np.float64).ravel()
        wd = L.get("water_depth_m")
        self.depth = None if wd is None else np.asarray(wd, np.float64).ravel()
        T = getattr(getattr(p, "topo", None), "layers", None) or {}
        if "topo_dry_fraction" in T:
            self.f_dry = np.asarray(T["topo_dry_fraction"], np.float64).ravel()
            self.f_lake = np.asarray(T["topo_lake_fraction"], np.float64).ravel()
            self.f_ocean = np.asarray(T["topo_ocean_fraction"], np.float64).ravel()
            self.fraction_source = "topo.topo_*_fraction (sub-hex)"
        else:  # an old save: whole hexes by the masks
            lake = self.lake_id >= 0
            self.f_dry = (self.land & ~lake).astype(np.float64)
            self.f_lake = (lake & ~self.ocean).astype(np.float64)
            self.f_ocean = self.ocean.astype(np.float64)
            self.fraction_source = "hydro masks (whole hexes; no sub-hex fractions in save)"
        gf = _layer(p, "glacier_fraction")
        self.f_ice = None if gf is None else np.clip(np.nan_to_num(gf.ravel()), 0, 1)
        self.T = _monthly(p, "temperature_monthly_c")
        self.P = _monthly(p, "precip_monthly_mm")
        self.PET = _monthly(p, "pet_monthly_mm")
        self.RO = _monthly(p, "runoff_monthly_mm")
        for k, v in (("temperature_monthly_c", self.T), ("precip_monthly_mm", self.P),
                     ("pet_monthly_mm", self.PET), ("runoff_monthly_mm", self.RO)):  # fmt: skip
            if v is None:
                self.missing[k] = "нет месячной климатологии в мире (старое сохранение?)"
        self.T = None if self.T is None else self.T.reshape(12, -1).astype(np.float64)
        self.P = None if self.P is None else self.P.reshape(12, -1).astype(np.float64)
        self.PET = None if self.PET is None else self.PET.reshape(12, -1).astype(np.float64)
        self.RO = None if self.RO is None else self.RO.reshape(12, -1).astype(np.float64)
        self.fert = _layer(p, "soil_fertility_potential")
        self.ph = _layer(p, "soil_ph")
        self.soc = _layer(p, "soil_soc_kg_m2")
        sp = _layer(p, "soil_present")
        self.soil = None if sp is None else sp.ravel().astype(bool)
        self.biome = _layer(p, "dominant_land_biome")
        self.koppen = _layer(p, "climate_zone_koppen")
        sst = _layer(p, "sst_monthly_c")
        self.sst = (sst.astype(np.float64).mean(0) if sst is not None and sst.ndim == 3
                    else _layer(p, "sea_surface_temperature_c"))  # fmt: skip
        self.seaice = _layer(p, "sea_ice_potential_months")
        u = _layer(p, "wind_surface_u_seasonal_ms")
        v = _layer(p, "wind_surface_v_seasonal_ms")
        if u is not None and v is not None and u.ndim == 3:
            uu = u.reshape(u.shape[0], -1).astype(np.float64)
            vv = v.reshape(v.shape[0], -1).astype(np.float64)
            self.wind = (uu.mean(0), vv.mean(0), np.hypot(uu, vv).mean(0))
        else:
            self.wind = None

    # -- features ----------------------------------------------------------------------------
    def geomorph(self):
        from ..geomorphology import ensure_analysis

        t = time.perf_counter()
        res = ensure_analysis(self.p)
        self.gm = res
        fmap = {}
        for lv in (1, 2, 3):
            start = len(self.features)
            for rec in res.records[1:]:
                if rec["level"] != lv:
                    continue
                f = self.add(
                    fid=f"geomorph:{rec['code']}",
                    kind=f"gm_g{lv}",
                    name=rec["name"],
                    geometry="polygon",
                    scheme=f"g{lv}",
                    source={
                        "namespace": "geomorphology",
                        "id": rec["code"],
                        "revision": res.manifest.get("analysis_version", ""),
                    },  # fmt: skip
                    named=rec.get("name_source") not in (None, "descriptive"),
                    anchor=tuple(int(x) for x in rec["anchor_hex"]),
                    quality=list(rec.get("quality_flags", [])),
                    info={
                        "gm_id": rec["id"],
                        "relief_kind": rec["kind"],
                        "term": rec.get("term"),
                        "subtype": rec.get("subtype"),
                        "not_subdivided": rec.get("not_subdivided", False),
                    },
                )
                fmap[rec["id"]] = f.idx
            self.ranges[f"g{lv}"] = (start, len(self.features))
        self.gm_fmap = fmap
        for lv in (1, 2, 3):
            self.scheme_from_ids(f"g{lv}", res.region_id[lv], fmap)
        for rec in res.records[1:]:
            if rec.get("parent"):
                self.rel(fmap[rec["parent"]], "parent_of", fmap[rec["id"]], scope="gm",
                         source="geomorphology")  # fmt: skip
                self.features[fmap[rec["id"]]].parent = fmap[rec["parent"]]
        self.timings["geomorphology"] = round(time.perf_counter() - t, 3)

    def landmasses(self):
        from ..names import feature_names, ru

        p = self.p
        lands = (
            p.hist.landmasses
            if getattr(p, "hist", None) is not None
            else (p.geo.landmasses if getattr(p, "geo", None) is not None else [])
        )
        lid = _layer(p, "landmass_id")
        if lid is None or not lands:
            self.missing["landmass"] = "нет реестра материков (landmass_id) в мире"
            self.schemes["landmass"] = np.full(self.n, -1, np.int32)
            self.ranges["landmass"] = (len(self.features), len(self.features))
            return
        try:
            over = feature_names(p).get("landmass", {})
        except Exception:  # noqa: BLE001
            over = {}
        ids = lid.ravel().astype(np.int64)
        start = len(self.features)
        fmap = {}
        cnt = np.bincount(ids[ids >= 0], minlength=max(int(ids.max(initial=-1)) + 1, 1))
        for m in sorted(lands, key=lambda m: int(m["id"])):
            k = int(m["id"])
            if k >= cnt.size or cnt[k] == 0:
                continue
            latin = over.get(k, m.get("name") or f"LM{k}")
            area = float(m.get("area_km2", cnt[k] * self.A))
            kind = "continent" if area >= CONTINENT_KM2 else "island"
            cells = np.flatnonzero(ids == k)
            f = self.add(
                fid=f"geography:LM-{k}",
                kind=kind,
                name=f"{'материк' if kind == 'continent' else 'остров'} {ru(latin)}",
                geometry="polygon",
                scheme="landmass",
                source={"namespace": "history.landmasses", "id": k},
                aliases=[latin, ru(latin)],
                named=True,
                anchor=self.anchor_of(cells),
                quality=(["boundary_truncated"] if m.get("touches_window_edge") else [])
                + (["single_hex"] if cells.size == 1 else []),
                info={
                    "is_major": bool(m.get("is_major")),
                    "source_area_km2": area,
                    "plates": m.get("plates"),
                },  # fmt: skip
            )
            fmap[k] = f.idx
        self.ranges["landmass"] = (start, len(self.features))
        self.scheme_from_ids("landmass", lid, fmap)

    def archipelagos(self, gap_hex: int = 3, min_islands: int = 3):
        """P1 grouping: islands (never continents) whose coasts lie within ``gap_hex`` hexes
        of open water of each other are linked (multi-source BFS through water); a group of
        at least ``min_islands`` islands is an archipelago. Continents never join a group,
        so a chain of islets cannot weld two continents (ATL-02)."""
        lo, hi = self.ranges.get("landmass", (0, 0))
        isl = [f for f in self.features[lo:hi] if f.kind == "island"]
        if len(isl) < min_islands:
            return
        lab = self.schemes["landmass"].astype(np.int64)
        is_island = np.zeros(len(self.features), bool)
        for f in isl:
            is_island[f.idx] = True
        src = np.where((lab >= 0) & is_island[np.maximum(lab, 0)], lab, -1)
        own = src.copy()
        frontier = np.flatnonzero(own >= 0)
        water = ~self.land
        pairs = set()
        for _ in range(gap_hex):
            nxt_c, nxt_o = [], []
            for d in range(6):
                j = self.nb[frontier, d]
                ok = j >= 0
                jj, oo = j[ok], own[frontier[ok]]
                meet = own[jj]
                m = (meet >= 0) & (meet != oo)
                for a, b in zip(oo[m].tolist(), meet[m].tolist(), strict=True):
                    pairs.add((min(a, b), max(a, b)))
                free = (meet < 0) & water[jj]
                nxt_c.append(jj[free])
                nxt_o.append(oo[free])
            if not nxt_c:
                break
            c = np.concatenate(nxt_c)
            o = np.concatenate(nxt_o)
            if c.size == 0:
                break
            u, first = np.unique(c, return_index=True)
            own[u] = o[first]
            frontier = u
        parent = {f.idx: f.idx for f in isl}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for a, b in sorted(pairs):
            if a in parent and b in parent:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
        groups: dict = {}
        for f in isl:
            groups.setdefault(find(f.idx), []).append(f.idx)
        n = 0
        for _root, mem in sorted(groups.items()):
            if len(mem) < min_islands:
                continue
            mem = sorted(mem, key=lambda i: -(self.features[i].info.get("source_area_km2") or 0))
            big = self.features[mem[0]]
            n += 1
            g = self.add(
                fid="geography:ARCH-" + _short(*sorted(self.features[i].fid for i in mem)),
                kind="archipelago",
                name=f"архипелаг у острова {big.name.split(' ', 1)[-1]}",
                geometry="group",
                source={
                    "namespace": "atlas.archipelago",
                    "id": "derived",
                    "rule": f"islands within {gap_hex} hex of water, >= {min_islands}",
                },
                anchor=big.anchor,
                tags=["derived_group"],
                quality=["p1_heuristic"],
                info={"members": len(mem), "gap_hex": gap_hex},
            )
            for i in mem:
                self.rel(i, "member_of", g.idx, scope="archipelago", source="atlas",
                         quality="derived")  # fmt: skip

    def seas(self):
        from ..names import place_labels

        try:
            labels = place_labels(self.p)
        except Exception:  # noqa: BLE001
            labels = []
        seas = [lab for lab in labels if lab.kind in ("sea", "ocean")]
        lab = np.full(self.n, -1, np.int32)
        start = len(self.features)
        if seas:
            from ..toponymy.places import _water_owner

            owner = np.asarray(_water_owner(self.p, seas)).ravel()
        else:
            owner = np.full(self.n, -1, np.int64)
        for k, s in enumerate(seas):
            cells = np.flatnonzero((owner == k) & self.ocean)
            if cells.size == 0:
                continue
            f = self.add(
                fid=f"marine:{s.kind}-{s.ref}",
                kind=s.kind,
                name=s.title_ru,
                geometry="polygon",
                scheme="sea",
                source={
                    "namespace": "names.place_labels",
                    "id": f"{s.kind}:{s.ref}",
                    "rule": "geodesic Voronoi through water (toponymy._water_owner)",
                },
                aliases=[s.name],
                named=True,
                anchor=self.anchor_of(cells),
                tags=["open_water_label"],
            )
            lab[cells] = f.idx
        # water no label reaches (an enclosed or cut-off basin): technical marine units
        rest = self.ocean & (lab < 0)
        if rest.any():
            from ..geomorphology.graph import components

            comp = components(self.graph, rest)
            k = int(comp.max()) + 1
            for c in range(k):
                cells = np.flatnonzero(comp == c)
                f = self.add(
                    fid=f"marine:unit-{int(cells.min())}",
                    kind="marine_unit",
                    name=f"морская акватория без названия №{c + 1}",
                    geometry="polygon",
                    scheme="sea",
                    source={"namespace": "atlas.marine_unit", "id": int(cells.min())},
                    anchor=self.anchor_of(cells),
                    quality=["unresolved_marine_unit"],
                )
                lab[cells] = f.idx
        self.schemes["sea"] = lab
        self.ranges["sea"] = (start, len(self.features))

    def lakes(self):
        from ..names import feature_names, ru

        hyd = self.p.hydro
        bodies = list(getattr(hyd, "lake_bodies", None) or [])
        lakes = {int(lk["id"]): lk for lk in (getattr(hyd, "lakes", None) or [])}
        try:
            nm = feature_names(self.p).get("lake", {})
        except Exception:  # noqa: BLE001
            nm = {}
        start = len(self.features)
        fmap = {}
        rows = bodies or [dict(lk, lake_id=lk["id"]) for lk in lakes.values()]
        for b in rows:
            lid = int(b.get("lake_id", b.get("id")))
            cells = np.flatnonzero(self.lake_id == lid)
            if cells.size == 0 or lid in fmap:
                continue
            latin = nm.get(lid)
            f = self.add(
                fid=f"lake:L-{lid}",
                kind="lake",
                name=f"оз. {ru(latin)}" if latin else f"озеро №{lid}",
                geometry="polygon",
                scheme="lake",
                source={
                    "namespace": "hydro.lake_bodies" if bodies else "hydro.lakes",
                    "id": lid,
                },  # fmt: skip
                aliases=[latin] if latin else [],
                named=bool(latin),
                anchor=self.anchor_of(cells),
                info={
                    k: M.finite(b.get(k)) if not isinstance(b.get(k), (str, bool)) else b.get(k)
                    for k in (
                        "area_km2",
                        "volume_km3",
                        "level_m",
                        "max_depth_m",
                        "closed",
                        "seasonal",
                        "inflow_m3_s",
                        "outflow_m3_s",
                        "catchment_area_km2",
                        "balance",
                        "origin",
                        "subglacial",
                    )
                    if k in b
                },  # fmt: skip
            )
            fmap[lid] = f.idx
        self.ranges["lake"] = (start, len(self.features))
        self.scheme_from_ids("lake", self.lake_id, fmap)

    def basins(self):
        from ..hydrography import get_hydrography
        from ..names import ru

        t = time.perf_counter()
        try:
            hg = get_hydrography(self.p)
        except Exception as e:  # noqa: BLE001
            hg = None
            self.missing["hydrography"] = f"гидрография недоступна: {type(e).__name__}"
        self.hg = hg
        start = len(self.features)
        if hg is None:
            self.schemes["basin"] = np.full(self.n, -1, np.int32)
            self.ranges["basin"] = (start, start)
            return
        fmap = {}
        cnt = np.bincount(hg.system_of_cell[hg.system_of_cell >= 0],
                          minlength=len(hg.systems))  # fmt: skip
        for s in hg.systems:
            k = int(s["id"])
            if k >= cnt.size or cnt[k] == 0:
                continue
            tr = s.get("trunk_river")
            rv = hg.rivers[tr] if tr is not None and tr >= 0 else None
            nm = hg.display_name(tr) if rv is not None else None
            key = rv["key"] if rv is not None else f"S{k}"
            cells = np.flatnonzero(hg.system_of_cell == k) if cnt[k] < 64 else None
            f = self.add(
                fid=f"hydro:basin-{key}",
                kind="basin",
                name=(f"бассейн р. {ru(nm)}" if nm else f"водосбор №{k}"),
                geometry="polygon",
                scheme="basin",
                source={"namespace": "hydrography.systems", "id": k},
                aliases=[nm] if nm else [],
                named=bool(nm),
                anchor=None if cells is None else self.anchor_of(cells),
                quality=(["partial_window_edge"] if s.get("partial") else []),
                info={
                    "terminal": s.get("terminal"),
                    "trunk_river": tr,
                    "outlet_q_m3s": M.finite(s.get("outlet_q_m3s")),
                    "source_area_km2": M.finite(s.get("area_km2")),
                },  # fmt: skip
            )
            fmap[k] = f.idx
        self.ranges["basin"] = (start, len(self.features))
        lab = self.scheme_from_ids("basin", hg.system_of_cell, fmap)
        # anchors of large basins (one pass)
        need = [f for f in self.features[start:] if f.anchor is None]
        if need:
            ok = lab >= 0
            ii = lab[ok].astype(np.int64)
            x, y = self.cx[ok], self.cy[ok]
            n = np.bincount(ii, minlength=len(self.features))
            mx = np.bincount(ii, x, minlength=len(self.features)) / np.maximum(n, 1)
            my = np.bincount(ii, y, minlength=len(self.features)) / np.maximum(n, 1)
            d = (x - mx[ii]) ** 2 + (y - my[ii]) ** 2
            o = np.lexsort((d, ii))
            first = o[np.r_[True, ii[o][1:] != ii[o][:-1]]]
            cells = np.flatnonzero(ok)
            for k in first:
                f = self.features[int(ii[k])]
                if f.anchor is None:
                    c = int(cells[k])
                    f.anchor = (c % self.w, c // self.w)
        self.timings["hydrography"] = round(time.perf_counter() - t, 3)

    def glaciers(self):
        ice = _layer(self.p, "ice_id")
        start = len(self.features)
        if ice is None or (ice < 0).all():
            self.schemes["glacier"] = np.full(self.n, -1, np.int32)
            self.ranges["glacier"] = (start, start)
            if ice is None:
                self.missing["glacier"] = "нет реестра ледников (ice_id)"
            return
        ids = ice.ravel().astype(np.int64)
        th = _layer(self.p, "ice_thickness_m")
        fmap = {}
        for k in np.unique(ids[ids >= 0]).tolist():
            cells = np.flatnonzero(ids == k)
            f = self.add(
                fid=f"cryo:ice-{k}",
                kind="glacier",
                name=f"ледниковая система №{k}",
                geometry="polygon",
                scheme="glacier",
                source={"namespace": "biomes.ice_id", "id": int(k)},
                anchor=self.anchor_of(cells),
                quality=["coarse_ice_fraction"],
                info={
                    "max_thickness_m": M.finite(np.nanmax(th.ravel()[cells]))
                    if th is not None
                    else None
                },  # fmt: skip
            )
            fmap[int(k)] = f.idx
        self.ranges["glacier"] = (start, len(self.features))
        self.scheme_from_ids("glacier", ice, fmap)

    def mountains(self):
        from ..names import feature_names, make_names, ru

        p = self.p
        hist = getattr(p, "hist", None)
        systems = list((getattr(hist, "plan", None) or {}).get("systems", [])) if hist else []
        lay = _layer(p, "mountain_system_id")
        start = len(self.features)
        if not systems or lay is None:
            self.schemes["mountain"] = np.full(self.n, -1, np.int32)
            self.ranges["mountain"] = (start, start)
            self.missing["mountain"] = "нет плана горных систем"
            return
        names = make_names(p.config.seed, "mountains", len(systems))
        try:
            over = feature_names(p).get("mountains", {})
        except Exception:  # noqa: BLE001
            over = {}
        ids = lay.ravel().astype(np.int64)
        fmap = {}
        for s, nm in zip(systems, names, strict=True):
            k = int(s["id"])
            cells = np.flatnonzero(ids == k)
            if cells.size == 0:
                continue
            latin = over.get(k, nm)
            f = self.add(
                fid=f"mountain:MS-{k}",
                kind="mountain_system",
                name=f"горы {ru(latin)}",
                geometry="polygon",
                scheme="mountain",
                source={"namespace": "history.plan.systems", "id": k},
                aliases=[latin],
                named=True,
                anchor=self.anchor_of(cells),
                info={
                    kk: (M.finite(s.get(kk)) if not isinstance(s.get(kk), str) else s.get(kk))
                    for kk in ("kind", "morphology", "age_ma", "length_km", "area_km2")
                    if kk in s
                },  # fmt: skip
            )
            fmap[k] = f.idx
        self.ranges["mountain"] = (start, len(self.features))
        self.scheme_from_ids("mountain", lay, fmap)

    def landscape(self):
        start = len(self.features)
        self.schemes["landscape"] = np.full(self.n, -1, np.int32)
        self.ranges["landscape"] = (start, start)
        if not self.want_landscape:
            self.missing["landscape"] = "ландшафтные районы не запрошены (ленивый расчёт)"
            return
        t = time.perf_counter()
        try:
            from ..landscape import cached_atlas, get_atlas

            la = cached_atlas(self.p) if self.want_landscape == "cached" else get_atlas(self.p)
        except Exception as e:  # noqa: BLE001
            la = None
            self.missing["landscape"] = f"ландшафтный атлас недоступен: {type(e).__name__}"
        if la is None:
            self.missing.setdefault("landscape", "ландшафтный атлас ещё не рассчитан")
            return
        reg = la.regions or {}
        levels = reg.get("levels", {})
        lab5 = (reg.get("labels", {}).get("land") or {}).get(5)
        if lab5 is None or 5 not in levels:
            self.missing["landscape"] = "нет уровня L5 в ландшафтном атласе"
            return
        recs = levels[5]["records"]
        lab5 = np.asarray(lab5).ravel().astype(np.int64)
        from ..landscape.passport import region_title

        fmap = {}
        used = np.unique(lab5[lab5 >= 0]).tolist()
        for i in used:
            if i >= len(recs):
                continue
            r = recs[i]
            if r.get("realm") != "land":
                continue
            try:
                title = region_title(la, r)
            except Exception:  # noqa: BLE001
                title = f"ландшафтная страна {r['id']}"
            f = self.add(
                fid=f"landscape:{r['id']}",
                kind="landscape_region",
                name=title,
                geometry="polygon",
                scheme="landscape",
                source={"namespace": "landscape.regions.L5", "id": r["id"]},
                anchor=(int(r["rep_hex"]) % self.w, int(r["rep_hex"]) // self.w),
                quality=["potential_ecological_region"],
                info={
                    "dominant_class": r.get("dominant_class"),
                    "dominant_share": M.finite(r.get("dominant_share")),
                },  # fmt: skip
            )
            fmap[i] = f.idx
        self.ranges["landscape"] = (start, len(self.features))
        self.scheme_from_ids("landscape", lab5, fmap)
        self.timings["landscape"] = round(time.perf_counter() - t, 3)

    def rivers(self):
        from ..names import ru

        hg = getattr(self, "hg", None)
        start = len(self.features)
        self.river_fmap = {}
        if hg is None:
            self.ranges["river"] = (start, start)
            return
        lines = {}
        for r in hg.rivers:
            k = int(r["id"])
            nm = hg.display_name(k)
            cells = []
            poly = []
            for rid in r.get("trunk", []) or []:
                a, b = int(hg.reach_ptr[rid]), int(hg.reach_ptr[rid + 1])
                cells.extend(hg.reach_cells[a:b].tolist())
                rc = hg.reaches[rid]
                xs, ys = rc.get("xs"), rc.get("ys")
                if xs is not None and ys is not None:
                    poly.append(np.column_stack([np.asarray(xs, float), np.asarray(ys, float)]))
            head = int(r["head_cell"])
            f = self.add(
                fid=f"hydro:river-{r['key']}",
                kind="river",
                name=f"р. {ru(nm)}" if nm else f"река №{k} (без названия)",
                geometry="line",
                source={"namespace": "hydrography.rivers", "id": r["key"]},
                aliases=[nm] if nm else [],
                named=bool(nm),
                anchor=(head % self.w, head // self.w),
                quality=(["partial_window_edge"] if r.get("partial") else []),
                info={
                    "river_id": k,
                    "cells": cells,
                    "head_cell": head,
                    "mouth_cell": int(r["mouth_cell"]),
                    "mouth_target_cell": int(r.get("mouth_target_cell", -1)),
                    "mouth_kind": r.get("mouth_kind"),
                    "strahler": r.get("strahler"),
                    "size_label": r.get("size_label"),
                    "regime": r.get("regime"),
                    "mouth_type": r.get("mouth_type"),
                    "n_tributaries_total": r.get("n_tributaries_total"),
                    "system": r.get("system"),
                },
            )
            lines[f.idx] = poly
            self.river_fmap[k] = f.idx
            mon = None
            if r.get("trunk"):
                last = hg.reaches[int(r["trunk"][-1])]
                mon = last.get("q_monthly")
            q = M.finite(r.get("q_m3s"))
            hx, hy = self.cx[head], self.cy[head]
            mc = int(r["mouth_cell"])
            straight = float(np.hypot(self.cx[mc] - hx, self.cy[mc] - hy))
            length = M.finite(r.get("length_m"))
            f.metrics = {
                "length_km": M.value(None if length is None else length / 1000.0, "km",
                                     "main_stem_path",
                                     method="сумма длин звеньев главного русла (6.1.2)"),
                "straight_distance_km": M.value(straight, "km", "head_to_mouth",
                                                method="прямое расстояние исток-устье"),
                "discharge_m3s": M.value(q, "m3/s", "outlet_section",
                                         method="расход в устьевом сечении"),
                "discharge_volume_km3_yr": M.value(M.discharge_volume_km3_yr(q), "km3/yr",
                                                   "outlet_section", period="год 365 сут"),
                "discharge_monthly_m3s": M.value(mon, "m3/s", "outlet_section_monthly")
                if mon is not None else M.not_applicable("m3/s", "нет помесячного расхода"),
                "catchment_area_km2": M.value(r.get("area_km2"), "km2", "upstream_at_outlet"),
                "head_elevation_m": M.value(r.get("z_head_m"), "m"),
                "mouth_elevation_m": M.value(r.get("z_mouth_m"), "m"),
                "drop_m": M.value(None if r.get("z_head_m") is None or r.get("z_mouth_m")
                                  is None else float(r["z_head_m"]) - float(r["z_mouth_m"]),
                                  "m", method="высота истока − высота устья (грубая сетка)"),
                "imported_m3s": M.value(r.get("imported_m3s"), "m3/s", "inflow_from_outside"),
            }  # fmt: skip
            if length and straight > 0:
                f.metrics["sinuosity"] = M.value(
                    length / 1000.0 / straight, "1", status="estimated",
                    method="длина пути / прямое расстояние; масштаб гекса — оценка",
                )  # fmt: skip
        self._lines = lines
        self.ranges["river"] = (start, len(self.features))

    def volcanoes(self):
        vol = getattr(self.p, "volcanism", None)
        systems = list(getattr(vol, "systems", None) or []) if vol is not None else []
        start = len(self.features)
        for s in systems:
            if not bool(s.get("in_window", True)):
                continue
            hx = s.get("hex")
            if hx is None:
                continue
            col, row = int(hx[0]), int(hx[1])
            if not (0 <= col < self.w and 0 <= row < self.h):
                continue
            ed = s.get("edifice_type") or "volcano"
            self.add(
                fid=f"volcano:{s['volcano_id']}",
                kind="volcano",
                name=f"вулкан {s['volcano_id']} ({_VOLC_RU.get(ed, ed)})",
                geometry="point",
                source={"namespace": "volcanism.systems", "id": s["volcano_id"]},
                anchor=(col, row),
                xy_km=(M.finite(s.get("x_km")), M.finite(s.get("y_km"))),
                quality=[s.get("geometry_quality") or "hex_scale"],
                info={
                    "province_id": s.get("province_id"),
                    "source_type": s.get("source_type"),
                    "edifice_type": ed,
                    "environment": s.get("environment"),
                    "magmatic_status": s.get("magmatic_status"),
                    "activity_phase": s.get("activity_phase"),
                },
                metrics={
                    "summit_m": M.value(s.get("summit_m"), "m"),
                    "erupted_dre_km3": M.value(
                        None if s.get("erupted_dre_m3") is None
                        else float(s["erupted_dre_m3"]) / 1e9, "km3", "cumulative",
                        method="извергнутый объём DRE модели 5.1"),
                    "last_eruption_years_bp": M.value(s.get("last_eruption_years_bp"), "yr"),
                    "radius_km": M.value(s.get("radius_km"), "km", "system_radius"),
                },
            )  # fmt: skip
        self.ranges["volcano"] = (start, len(self.features))

    def minerals(self):
        mn = getattr(self.p, "minerals", None)
        plan = getattr(mn, "plan", None) if mn is not None else None
        start = len(self.features)
        if plan is None:
            self.missing["minerals"] = "минеральный план не рассчитан"
            self.ranges["mineral"] = (start, start)
            return
        est = list(getattr(plan, "estimates", None) or [])
        per_sys: dict = {}
        for e in est:
            if e.get("unit") != "t":
                continue
            sid = str(e.get("lot_id", "")).split("-B")[0]
            d = per_sys.setdefault(sid, {})
            c = e.get("commodity_id")
            row = d.setdefault(c, {"t": 0.0, "group": e.get("not_additive_group"),
                                   "basis": e.get("basis")})  # fmt: skip
            row["t"] += float(e.get("quantity") or 0.0)
        for pv in list(getattr(plan, "provinces", None) or []):
            pv = pv if isinstance(pv, dict) else vars(pv)
            x, y = pv.get("x_km"), pv.get("y_km")
            if x is None or y is None:
                continue
            col, row = self.p.layout.world_to_offset(float(x), float(y))
            if not (0 <= int(col) < self.w and 0 <= int(row) < self.h):
                continue
            self.add(
                fid=f"mineral:{pv['province_id']}",
                kind="mineral_province",
                name=f"минеральная провинция {pv['province_id']} ({pv.get('model_id')})",
                geometry="point",
                source={"namespace": "minerals.plan.provinces", "id": pv["province_id"]},
                anchor=(int(col), int(row)),
                xy_km=(M.finite(x), M.finite(y)),
                quality=[str(pv.get("calibration_status") or "provisional")],
                tags=[] if int(pv.get("count") or 0) else ["no_systems"],
                info={"model_id": pv.get("model_id"), "systems": int(pv.get("count") or 0)},
                metrics={
                    "area_km2": M.value(
                        pv.get("area_km2"), "km2", "province_support", status="estimated"
                    )
                },  # fmt: skip
            )
        for s in list(getattr(plan, "systems", None) or []):
            s = s if isinstance(s, dict) else vars(s)
            hx = s.get("hex")
            if hx is None or not (0 <= int(hx) < self.n):
                continue
            inv = per_sys.get(str(s["system_id"]), {})
            self.add(
                fid=f"mineral:{s['system_id']}",
                kind="mineral_system",
                name=f"{s.get('title') or s.get('model_id')} {s['system_id']}",
                geometry="point",
                source={"namespace": "minerals.plan.systems", "id": s["system_id"]},
                anchor=(int(hx) % self.w, int(hx) // self.w),
                tags=list(s.get("principal") or []),
                quality=[str(s.get("calibration_status") or "provisional")],
                info={
                    "model_id": s.get("model_id"),
                    "province_id": s.get("province_id"),
                    "environment": s.get("environment"),
                    "discovery_state": s.get("discovery_state"),
                    "principal": list(s.get("principal") or []),
                    "morphology": s.get("morphology"),
                    "host": s.get("host"),
                    "age_ma": M.finite(s.get("age_ma")),
                    "inventory": {c: {"contained_t": M.finite(v["t"]),
                                      "not_additive_group": v["group"], "basis": v["basis"]}
                                  for c, v in sorted(inv.items())},
                },
                metrics={
                    "depth_top_m": M.value(s.get("depth_top_m"), "m", "top_of_body"),
                    "water_column_m": M.value(s.get("water_column_m"), "m"),
                    "ice_cover_m": M.value(s.get("ice_cover_m"), "m"),
                    "rock_t": M.value(s.get("rock_t"), "t", "mineralized_rock"),
                },
            )  # fmt: skip
        self.ranges["mineral"] = (start, len(self.features))

    def wonders(self):
        start = len(self.features)
        self.ranges["wonder"] = (start, start)
        if not self.want_wonders:
            return
        t = time.perf_counter()
        try:
            from ..wonders.detect import World, detect_all

            out, status = detect_all(World(self.p))
        except Exception as e:  # noqa: BLE001
            self.missing["wonders"] = f"реестр природных объектов недоступен: {type(e).__name__}"
            return
        self.wonder_status = status
        from ..wonders.catalog import TYPE_RU as tname

        for wd in out:
            if wd["type"] in _WONDER_SKIP:
                continue
            hx = wd.get("hex")
            if hx is None:
                continue
            hx = int(hx)
            self.add(
                fid=f"wonder:{wd['id']}",
                kind="natural_feature",
                name=(wd.get("name") or tname.get(wd["type"], wd["type"]))
                + ("" if wd.get("name") else f" {wd['id'][3:9]}"),
                geometry="point" if wd.get("support") == "point" else "polygon_cells",
                source={"namespace": "wonders.detect", "id": wd["id"], "type": wd["type"]},
                named=bool(wd.get("name")),
                anchor=(hx % self.w, hx // self.w),
                tags=[wd["type"]],
                quality=[str(wd.get("quality") or "model")],
                info={
                    "type": wd["type"],
                    "type_ru": tname.get(wd["type"], wd["type"]),
                    "evidence": list(wd.get("evidence") or [])[:3],
                    "cells": [int(c) for c in np.asarray(wd.get("hexes", [hx])).ravel()[:4096]],
                },  # fmt: skip
                metrics={
                    k: M.value(v, (wd.get("units") or {}).get(k, ""))
                    for k, v in (wd.get("metrics") or {}).items()
                    if not isinstance(v, (str, list, dict))
                },  # fmt: skip
            )
        self.ranges["wonder"] = (start, len(self.features))
        self.timings["wonders"] = round(time.perf_counter() - t, 3)

    # -- statistics of polygon features --------------------------------------------------------
    def polygon_metrics(self):
        t = time.perf_counter()
        A = self.A
        nf = len(self.features)
        for sname, lab in self.schemes.items():
            lo, hi = self.ranges.get(sname, (0, 0))
            if hi <= lo:
                continue
            k = hi - lo
            g = np.where(lab >= 0, lab.astype(np.int64) - lo, -1)
            g = np.where((g >= 0) & (g < k), g, -1)
            ones = np.ones(self.n)
            cnt = M.grouped_sum(g, ones, k)
            area = cnt * A
            dry = M.grouped_sum(g, self.f_dry * A, k)
            lakea = M.grouped_sum(g, self.f_lake * A, k)
            oce = M.grouped_sum(g, self.f_ocean * A, k)
            dom = SCHEME_DOMAIN[sname]
            water = dom in ("ocean", "inland_water")
            res = {}
            res["cell_count"] = [M.value(int(c), "1", "count") for c in cnt]
            res["area_km2"] = [M.value(a, "km2", "sum", method="число гексов x площадь гекса")
                               for a in area]  # fmt: skip
            res["dry_land_area_km2"] = [M.value(a, "km2", "sum", method="sum A_i f_dry")
                                        for a in dry]  # fmt: skip
            res["inland_water_area_km2"] = [M.value(a, "km2", "sum", method="sum A_i f_lake")
                                            for a in lakea]  # fmt: skip
            res["ocean_area_km2"] = [M.value(a, "km2", "sum", method="sum A_i f_ocean")
                                     for a in oce]  # fmt: skip
            if self.f_ice is not None and not water:
                ice = M.grouped_sum(g, self.f_ice * self.f_dry * A, k)
                res["ice_covered_land_km2"] = [
                    M.value(a, "km2", "sum", method="sum A_i f_dry g_ice; подмножество суши")
                    for a in ice
                ]
            # intensive statistics over the hexes of the scheme's own domain (a mountain system
            # reaching under the sea: its heights are those of the land part)
            if dom == "ocean":
                dmask = self.ocean
            elif dom == "inland_water":
                dmask = self.lake_id >= 0
            else:
                dmask = self.land
            w = np.where(dmask, A, 0.0)
            area = M.grouped_sum(g, w, k)  # support area of the domain inside the feature
            if water:
                if self.depth is not None:
                    self._intensive(res, "water_depth_m", g, self.depth, w, k, area, "m",
                                    quantiles=True, positive_down=True)  # fmt: skip
            else:
                self._intensive(res, "elevation_m", g, self.z, w, k, area, "m", quantiles=True)
            self._climate(res, g, w, k, area, land=not water)
            if not water:
                self._soils(res, g, k, area)
                self._categories(res, g, k, area)
            elif sname == "sea":
                if self.sst is not None:
                    self._intensive(res, "sst_c", g, self.sst.ravel(), w, k, area, "degC")
                if self.seaice is not None:
                    self._intensive(res, "sea_ice_months", g, self.seaice.ravel(), w, k,
                                    area, "month")  # fmt: skip
            if self.wind is not None:
                um, sw = M.grouped_mean(g, self.wind[0], w, k)
                vm, _ = M.grouped_mean(g, self.wind[1], w, k)
                sm, _ = M.grouped_mean(g, self.wind[2], w, k)
                vals = []
                for i in range(k):
                    if sw[i] <= 0:
                        vals.append(M.value(None, "m/s"))
                        continue
                    to_deg = float(np.degrees(np.arctan2(um[i], vm[i])) % 360.0)
                    vals.append(M.value(
                        float(np.hypot(um[i], vm[i])), "m/s", "resultant_vector",
                        coverage=sw[i] / max(area[i], 1e-12),
                        mean_speed_ms=M.finite(sm[i]),
                        direction_to_deg=round(to_deg, 1),
                        direction_from_deg=round((to_deg + 180.0) % 360.0, 1),
                        method="среднее компонент u (восток), v (север) по 4 сезонам и площади",
                    ))  # fmt: skip
                res["wind_surface"] = vals
            for mid, vals in res.items():
                for i, v in enumerate(vals):
                    self.features[lo + i].metrics[mid] = v
        self.timings["polygon_metrics"] = round(time.perf_counter() - t, 3)
        assert nf == len(self.features)

    def _intensive(self, res, mid, g, x, w, k, area, unit, quantiles=False,
                   positive_down=False):  # fmt: skip
        mean, sw = M.grouped_mean(g, x, w, k)
        lo, hi = M.grouped_minmax(g, x, k)
        q = M.grouped_quantiles(g, x, w, k, (0.1, 0.5, 0.9)) if quantiles else None
        out = []
        for i in range(k):
            cov = sw[i] / area[i] if area[i] > 0 else None
            extra = {"min": M.finite(lo[i]), "max": M.finite(hi[i])}
            if q is not None:
                extra.update(p10=M.finite(q[i, 0]), median=M.finite(q[i, 1]),
                             p90=M.finite(q[i, 2]))  # fmt: skip
            if positive_down:
                extra["convention"] = "положительно вниз"
            out.append(M.value(mean[i] if sw[i] > 0 else None, unit, "weighted_mean",
                               coverage=cov, valid_area_km2=sw[i], support_area_km2=area[i],
                               **extra))  # fmt: skip
        res[mid] = out

    def _climate(self, res, g, w, k, area, land=True):
        if self.T is not None:
            mon = np.stack([M.grouped_mean(g, self.T[m], w, k)[0] for m in range(12)], 1)
            _, sw = M.grouped_mean(g, self.T.mean(0), w, k)
            with np.errstate(invalid="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                ann = np.nanmean(mon, 1) if k else mon
            out, outm = [], []
            for i in range(k):
                cov = sw[i] / area[i] if area[i] > 0 else None
                if sw[i] <= 0:
                    out.append(M.value(None, "degC"))
                    outm.append(M.value(None, "degC"))
                    continue
                mm = mon[i]
                out.append(M.value(ann[i], "degC", "weighted_mean_of_12_months", coverage=cov,
                                   valid_area_km2=sw[i],
                                   warmest_month=int(np.nanargmax(mm)) + 1,
                                   coldest_month=int(np.nanargmin(mm)) + 1,
                                   warmest_c=M.finite(np.nanmax(mm)),
                                   coldest_c=M.finite(np.nanmin(mm)),
                                   period="месяцы календаря модели"))  # fmt: skip
                outm.append(M.value(mm, "degC", "weighted_mean_per_month", coverage=cov,
                                    period="месяцы 1-12 модели"))  # fmt: skip
            res["temperature_c"] = out
            res["temperature_monthly_c"] = outm
        if self.P is not None:
            Pann = self.P.sum(0)
            pm, sw = M.grouped_mean(g, Pann, w, k)
            mon = np.stack([M.grouped_mean(g, self.P[m], w, k)[0] for m in range(12)], 1)
            res["precip_mm_yr"] = [
                M.value(pm[i] if sw[i] > 0 else None, "mm/yr", "weighted_mean_of_annual_sum",
                        coverage=sw[i] / area[i] if area[i] > 0 else None,
                        valid_area_km2=sw[i])
                for i in range(k)
            ]  # fmt: skip
            res["precip_monthly_mm"] = [
                M.value(mon[i] if sw[i] > 0 else None, "mm/month", "weighted_mean_per_month")
                for i in range(k)
            ]
            res["precip_volume_km3_yr"] = [
                M.value(M.depth_volume_km3(pm[i], sw[i]) if sw[i] > 0 else None, "km3/yr",
                        "depth_x_area", method="слой осадков x площадь x 1e-6",
                        note="объём осадков, не доступная вода")
                for i in range(k)
            ]  # fmt: skip
            if land and self.PET is not None:
                E = self.PET.sum(0)
                em, swe = M.grouped_mean(g, E, w, k)
                res["pet_mm_yr"] = [M.value(em[i] if swe[i] > 0 else None, "mm/yr",
                                            "weighted_mean_of_annual_sum")
                                    for i in range(k)]  # fmt: skip
                res["aridity_index"] = [
                    M.value(pm[i] / em[i], "1", "ratio_of_means",
                            method="P/PET отношение средних по площади")
                    if swe[i] > 0 and sw[i] > 0 and em[i] > 0
                    else M.not_applicable("1", "PET = 0 или нет данных")
                    for i in range(k)
                ]  # fmt: skip
            if land and self.RO is not None:
                R = self.RO.sum(0)
                rm, swr = M.grouped_mean(g, R, w, k)
                res["runoff_mm_yr"] = [M.value(rm[i] if swr[i] > 0 else None, "mm/yr",
                                               "weighted_mean_of_annual_sum",
                                               coverage=swr[i] / area[i] if area[i] else None)
                                       for i in range(k)]  # fmt: skip
                res["runoff_volume_km3_yr"] = [
                    M.value(M.depth_volume_km3(rm[i], swr[i]) if swr[i] > 0 else None,
                            "km3/yr", "depth_x_area",
                            note="местный сток территории, без транзитного притока")
                    for i in range(k)
                ]  # fmt: skip
        else:
            res["precip_mm_yr"] = [
                M.value(None, "mm/yr", reason=self.missing.get("precip_monthly_mm"))
                for _ in range(k)
            ]

    def _soils(self, res, g, k, area):
        A = self.A
        soil = self.soil if self.soil is not None else np.ones(self.n, bool)
        ws = np.where(soil, A * self.f_dry, 0.0)
        if self.fert is not None:
            m, sw = M.grouped_mean(g, self.fert.ravel(), ws, k)
            res["soil_fertility"] = [
                M.value(m[i] if sw[i] > 0 else None, "1", "weighted_mean_soil_support",
                        coverage=sw[i] / area[i] if area[i] > 0 else None, valid_area_km2=sw[i])
                for i in range(k)
            ]  # fmt: skip
            fx = self.fert.ravel().astype(np.float64)
            hi = M.grouped_sum(g, np.where(np.isfinite(fx) & (fx >= 0.6), ws, 0.0), k)
            res["soil_fertility_ge_0_6_share"] = [
                M.value(hi[i] / sw[i] if sw[i] > 0 else None, "share", "area_share_above",
                        threshold=0.6, coverage=sw[i] / area[i] if area[i] > 0 else None,
                        method="доля площади почв с плодородием >= 0,6 от площади почв")
                for i in range(k)
            ]  # fmt: skip
        if self.ph is not None:
            q = M.grouped_quantiles(g, self.ph.ravel(), ws, k, (0.1, 0.5, 0.9))
            _, sw = M.grouped_mean(g, self.ph.ravel(), ws, k)
            res["soil_ph"] = [
                M.value(q[i, 1] if sw[i] > 0 else None, "pH", "weighted_median",
                        p10=M.finite(q[i, 0]), p90=M.finite(q[i, 2]),
                        coverage=sw[i] / area[i] if area[i] > 0 else None,
                        method="распределение pH; арифметическое среднее pH не считается")
                for i in range(k)
            ]  # fmt: skip
        if self.soc is not None:
            x = np.nan_to_num(self.soc.ravel(), nan=np.nan)
            ok = np.isfinite(x)
            st = M.grouped_sum(g, np.where(ok, x, 0.0) * ws * 1e6 / 1e9, k)
            sw = M.grouped_sum(g, np.where(ok, ws, 0.0), k)
            res["soc_stock_mt"] = [
                M.value(st[i] if sw[i] > 0 else None, "Mt C", "sum",
                        coverage=sw[i] / area[i] if area[i] > 0 else None,
                        method="кг/м² x площадь почв; общий профиль, слои не прибавляются")
                for i in range(k)
            ]  # fmt: skip

    def _categories(self, res, g, k, area):
        A = self.A
        if self.biome is not None:
            from ..biomes.registry import BIOMES

            n_cat = len(BIOMES)
            cat = self.biome.ravel().astype(np.int64)
            # the land biome of a hex: dominant_land_biome over the dry support
            cat = np.where(self.land, cat, -1)
            ca = M.grouped_categories(g, cat, np.full(self.n, A) * self.f_dry, k, n_cat)
            names = [b.ru for b in BIOMES]
            out, div = [], []
            for i in range(k):
                tot = ca[i].sum()
                if tot <= 0:
                    out.append(M.value(None, "share"))
                    div.append(M.value(None, "nat"))
                    continue
                sh = ca[i] / tot
                order = np.argsort(-sh, kind="stable")
                comp = {names[j]: round(float(sh[j]), 4) for j in order if sh[j] > 0}
                h, eff = M.shannon(sh)
                out.append(M.value(round(float(sh[order[0]]), 4), "share", "dominant_share",
                                   coverage=tot / area[i] if area[i] > 0 else None,
                                   dominant=names[order[0]], composition=comp))  # fmt: skip
                div.append(M.value(h, "nat", "shannon_H", effective_count=M.finite(eff),
                                   note="разнообразие классов биомов, не число видов"))  # fmt: skip
            res["biome_composition"] = out
            res["diversity_h"] = div
        if self.koppen is not None:
            cat = self.koppen.ravel().astype(np.int64)
            cat = np.where(self.land, cat, -1)
            n_cat = int(cat.max(initial=0)) + 1
            ca = M.grouped_categories(g, cat, np.full(self.n, A), k, max(n_cat, 1))
            try:
                from ..pipeline_v50 import KOPPEN as KC
            except Exception:  # noqa: BLE001
                KC = None
            out = []
            for i in range(k):
                tot = ca[i].sum()
                if tot <= 0:
                    out.append(M.value(None, "share"))
                    continue
                sh = ca[i] / tot
                order = np.argsort(-sh, kind="stable")

                def nm(j):
                    try:
                        return str(KC[j]) if KC is not None else str(j)
                    except Exception:  # noqa: BLE001
                        return str(j)

                comp = {nm(j): round(float(sh[j]), 4) for j in order if sh[j] > 0}
                out.append(M.value(round(float(sh[order[0]]), 4), "share", "dominant_share",
                                   dominant=nm(order[0]), composition=comp))  # fmt: skip
            res["koppen_composition"] = out

    # -- relations -----------------------------------------------------------------------------
    def adjacency(self):
        """``adjacent_to`` inside every scheme (shared hex edges, length km; a vertex contact
        is no edge, A18) and the coast between landmasses and seas."""
        t = time.perf_counter()
        nb = self.nb
        half = [0, 1, 2]  # three directions: every undirected edge once
        a_all, b_all = [], []
        for d in half:
            j = nb[:, d]
            ok = j >= 0
            a_all.append(np.flatnonzero(ok))
            b_all.append(j[ok].astype(np.int64))
        ea = np.concatenate(a_all)
        eb = np.concatenate(b_all)
        self.edges = (ea, eb)
        nf = len(self.features)
        for sname, lab in self.schemes.items():
            la, lb = lab[ea].astype(np.int64), lab[eb].astype(np.int64)
            m = (la >= 0) & (lb >= 0) & (la != lb)
            self._pairs(la[m], lb[m], nf, "adjacent_to", f"scheme:{sname}", directed=False)
        # coast: landmass <-> sea and lake <-> landmass
        for s1, s2, scope in (("landmass", "sea", "coast"), ("lake", "landmass", "lake_shore")):
            l1, l2 = self.schemes.get(s1), self.schemes.get(s2)
            if l1 is None or l2 is None:
                continue
            aa, bb = [], []
            for x, y in ((ea, eb), (eb, ea)):
                a, b = l1[x].astype(np.int64), l2[y].astype(np.int64)
                m = (a >= 0) & (b >= 0)
                aa.append(a[m])
                bb.append(b[m])
            self._pairs(np.concatenate(aa), np.concatenate(bb), nf, "adjacent_to", scope,
                        directed=False, canonical=False)  # fmt: skip
        self.timings["adjacency"] = round(time.perf_counter() - t, 3)

    def _pairs(self, a, b, nf, rel, scope, directed=False, canonical=True):
        if a.size == 0:
            return
        if canonical:
            lo, hi = np.minimum(a, b), np.maximum(a, b)
        else:
            lo, hi = a, b
        key, cnt = np.unique(lo * nf + hi, return_counts=True)
        for kk, c in zip(key.tolist(), cnt.tolist(), strict=True):
            i, j = divmod(kk, nf)
            self.rel(i, rel, j, directed=directed, scope=scope, source="atlas",
                     quality="exact_hex_edges", border_km=c * self.side, edges=c)  # fmt: skip

    def crosswalks(self):
        """``overlaps`` of scheme pairs with the area of intersection and both fractions
        (one sparse pass per pair, no N x N matrix)."""
        t = time.perf_counter()
        nf = len(self.features)
        A = self.A
        pairs = (("landmass", "g1"), ("landmass", "g2"), ("g2", "basin"), ("g2", "mountain"),
                 ("landmass", "basin"), ("landscape", "g2"), ("g2", "glacier"),
                 ("landmass", "glacier"), ("landmass", "mountain"))  # fmt: skip
        tot = np.bincount(np.concatenate([lab[lab >= 0] for lab in self.schemes.values()]),
                          minlength=nf).astype(np.float64) * A  # fmt: skip
        self.cell_area = tot
        for s1, s2 in pairs:
            l1, l2 = self.schemes.get(s1), self.schemes.get(s2)
            if l1 is None or l2 is None:
                continue
            m = (l1 >= 0) & (l2 >= 0)
            if not m.any():
                continue
            a, b = l1[m].astype(np.int64), l2[m].astype(np.int64)
            key, cnt = np.unique(a * nf + b, return_counts=True)
            for kk, c in zip(key.tolist(), cnt.tolist(), strict=True):
                i, j = divmod(kk, nf)
                ai = c * A
                self.rel(i, "overlaps", j, directed=False, scope=f"{s1}x{s2}", source="atlas",
                         quality="exact_hex_membership", area_km2=ai,
                         fraction_of_a=ai / tot[i] if tot[i] else None,
                         fraction_of_b=ai / tot[j] if tot[j] else None,
                         denominator="площадь гексов принадлежности каждого объекта")  # fmt: skip
        # the parent context of a G1 region: the landmass holding most of it
        lo, hi = self.ranges.get("g1", (0, 0))
        best: dict = {}
        for r in self.relations:
            if r["rel"] == "overlaps" and r["scope"] == "landmassxg1":
                fa = r["metrics"].get("fraction_of_b") or 0.0
                if fa > best.get(r["b"], (0.0, None))[0]:
                    best[r["b"]] = (fa, r["a"])
        for g1, (fa, lm) in best.items():
            self.features[g1].info["landmass"] = lm
            self.features[g1].info["landmass_fraction"] = round(fa, 4)
        self.timings["crosswalks"] = round(time.perf_counter() - t, 3)

    def hydro_links(self):
        hg = getattr(self, "hg", None)
        if hg is None:
            return
        sea, lake = self.schemes["sea"], self.schemes["lake"]
        g2, mtn, lmass = self.schemes["g2"], self.schemes["mountain"], self.schemes["landmass"]
        basin = self.schemes["basin"]
        mouth_of: dict = {}
        for k, fi in self.river_fmap.items():
            r = hg.rivers[k]
            f = self.features[fi]
            if r.get("parent", -1) is not None and r.get("parent", -1) >= 0:
                pf = self.river_fmap.get(int(r["parent"]))
                if pf is not None:
                    self.rel(fi, "flows_to", pf, scope="confluence", source="hydrography",
                             quality="authoritative_routing")  # fmt: skip
            tgt = int(r.get("mouth_target_cell", -1))
            if r.get("mouth_kind") in ("sea", "lake_mouth", "terminal_lake") and tgt >= 0:
                b = int(sea[tgt]) if sea[tgt] >= 0 else int(lake[tgt])
                if b >= 0:
                    mouth_of[fi] = b
                    self.rel(fi, "mouth_in", b, scope=r.get("mouth_kind"), source="hydrography")
                    if r.get("parent", -1) in (-1, None):
                        self.rel(fi, "drains_to", b, scope="outlet", source="hydrography")
            head = int(r["head_cell"])
            for lab, sc in ((g2, "g2"), (mtn, "mountain"), (lmass, "landmass")):
                if lab[head] >= 0:
                    self.rel(fi, "originates_in", int(lab[head]), scope=sc,
                             source="hydrography+atlas", quality="hex_of_head")  # fmt: skip
            sysf = int(basin[head]) if basin[head] >= 0 else -1
            if sysf >= 0:
                self.rel(fi, "member_of", sysf, scope="basin", source="hydrography")
            cells = np.asarray(f.info.get("cells", []), np.int64)
            if cells.size:
                regs = g2[cells]
                regs = regs[regs >= 0]
                if regs.size:
                    u, c = np.unique(regs, return_counts=True)
                    for rg, cc in zip(u.tolist(), c.tolist(), strict=True):
                        self.rel(fi, "overlaps", rg, directed=False, scope="riverxg2",
                                 source="atlas", length_km=cc * self.sp,
                                 fraction_of_a=cc / cells.size,
                                 note="длина по числу гексов главного русла")  # fmt: skip
        # a basin drains to the sea / lake of its trunk mouth
        lo, hi = self.ranges.get("basin", (0, 0))
        for f in self.features[lo:hi]:
            tr = f.info.get("trunk_river")
            if tr is None or tr < 0:
                continue
            rf = self.river_fmap.get(int(tr))
            if rf is None:
                continue
            if rf in mouth_of:
                self.rel(f.idx, "drains_to", mouth_of[rf], scope="trunk_mouth",
                         source="hydrography")  # fmt: skip

    def points_located(self, start: int = 0):
        """``located_in`` of every point feature in the polygons of the schemes at its hex."""
        order = ("landmass", "g2", "mountain", "basin", "sea", "lake", "glacier", "landscape")
        for f in self.features[start:]:
            if f.geometry not in ("point", "polygon_cells") or f.anchor is None:
                continue
            i = f.anchor[1] * self.w + f.anchor[0]
            for s in order:
                lab = self.schemes.get(s)
                if lab is not None and lab[i] >= 0:
                    self.rel(f.idx, "located_in", int(lab[i]), scope=s, source="atlas",
                             quality="hex_of_point")  # fmt: skip

    def lakes_located(self):
        """Lakes lie on landmasses (by the majority of shore edges)."""
        best: dict = {}
        for r in self.relations:
            if r["rel"] == "adjacent_to" and r["scope"] == "lake_shore":
                e = r["metrics"].get("edges") or 0
                if e > best.get(r["a"], (0, None))[0]:
                    best[r["a"]] = (e, r["b"])
        for lk, (_e, lm) in best.items():
            self.rel(lk, "located_in", lm, scope="landmass", source="atlas",
                     quality="majority_of_shore")  # fmt: skip

    # -- final -------------------------------------------------------------------------------
    def landmass_composition(self):
        """Per landmass: counts of rivers, lakes, volcanoes, mineral systems via relations
        (unique canonical IDs, never parent + child sums)."""
        cnt: dict = {}
        for r in self.relations:
            if r["rel"] in ("located_in", "originates_in") and r["scope"] == "landmass":
                kind = self.features[r["a"]].kind
                cnt.setdefault(r["b"], {}).setdefault(kind, set()).add(r["a"])
        for lm, d in cnt.items():
            self.features[lm].info["contains"] = {k: len(v) for k, v in sorted(d.items())}


_VOLC_RU = {
    "stratovolcano": "стратовулкан",
    "shield": "щитовой",
    "fissure_field": "трещинное поле",
    "caldera": "кальдера",
    "cinder_field": "поле шлаковых конусов",
    "lava_dome": "лавовый купол",
    "seamount": "подводный вулкан",
}


def _indices(feats, relations):
    by_fid: dict = {}
    dup = []
    for f in feats:
        if f.fid in by_fid:
            dup.append(f.fid)
        by_fid[f.fid] = f
    rel_index: dict = {}
    for i, r in enumerate(relations):
        rel_index.setdefault(r["a"], []).append(i)
        if r["b"] != r["a"]:
            rel_index.setdefault(r["b"], []).append(i)
    return by_fid, dup, rel_index


def refresh_minerals(atlas, project) -> None:
    """Replace only the mineral features and their relations (A54): no GM resegmentation,
    no rebuild of terrain or hydrology objects."""
    start = atlas.ranges["mineral"][0]
    b = _Builder.__new__(_Builder)
    b.p = project
    b.w, b.h = atlas.shape[1], atlas.shape[0]
    b.n = b.w * b.h
    b.features = atlas.features[:start]
    b.relations = [r for r in atlas.relations if r["a"] < start and r["b"] < start]
    b.schemes = atlas.schemes
    b.ranges = dict(atlas.ranges)
    b.missing = {}
    b.minerals()
    b.points_located(start)
    for f in b.features[:start]:
        f.info.pop("contains", None)
    b.landmass_composition()
    atlas.features = b.features
    atlas.relations = b.relations
    atlas.ranges = b.ranges
    atlas.by_fid, dup, atlas.rel_index = _indices(atlas.features, atlas.relations)
    atlas.manifest["duplicate_ids"] = dup
    atlas.manifest["minerals_refreshed"] = True
    atlas._search = None
    atlas.__dict__.pop("_summary", None)
    atlas.__dict__.pop("_issues", None)


def _apply_v2_names(project, feats) -> None:
    """Toponymy 2.0 names (when active) on the features it named, by stable feature id.

    The name before is kept in ``info["legacy_name"]`` and in the aliases."""
    try:
        from ..toponymy.v2.api import record_for_feature
    except ImportError:  # pragma: no cover
        return
    for f in feats:
        rec = record_for_feature(project, f.fid)
        if not rec or rec.get("fallback_unresolved"):
            continue
        new = rec["display_names"]["ru"]
        if new and new != f.name:
            f.info = dict(f.info or {}, legacy_name=f.name)
            if f.name and f.name not in f.aliases:
                f.aliases = list(f.aliases) + [f.name]
            f.name = new
            f.named = True


def build_atlas(project, report=None, landscape="cached", wonders: bool = True) -> NaturalAtlas:
    """Build the natural atlas of the project's current snapshot (read-only)."""
    if project is None or getattr(project, "hydro", None) is None:
        raise ValueError("the world has no hydrology stage: the atlas needs a finished world")
    t0 = time.perf_counter()
    before = primary_hashes(project)
    b = _Builder(project, report=report, landscape=landscape, wonders=wonders)
    b.step(0.02, "атлас: исходные поля")
    b.inputs()
    b.step(0.08, "атлас: геоморфология G1-G3")
    b.geomorph()
    b.step(0.30, "атлас: материки, острова, архипелаги")
    b.landmasses()
    b.archipelagos()
    b.step(0.38, "атлас: моря и океаны")
    b.seas()
    b.step(0.45, "атлас: озёра, водосборы, ледники, горы")
    b.lakes()
    b.basins()
    b.glaciers()
    b.mountains()
    b.step(0.55, "атлас: ландшафтные страны")
    b.landscape()
    b.step(0.65, "атлас: реки, вулканы, минералы, природные объекты")
    b.rivers()
    b.volcanoes()
    b.wonders()
    b.minerals()  # last: a new mineral revision replaces only this tail (A54)
    b.step(0.75, "атлас: показатели объектов")
    b.polygon_metrics()
    b.step(0.88, "атлас: связи")
    b.adjacency()
    b.crosswalks()
    b.hydro_links()
    b.points_located()
    b.lakes_located()
    b.landmass_composition()
    _apply_v2_names(project, b.features)
    after = primary_hashes(project)
    lay = project.layout
    feats = b.features
    by_fid, dup, rel_index = _indices(feats, b.relations)
    from .. import version as V

    world = {
        "world_id": getattr(project, "world_id", None),
        "seed": getattr(project.config, "seed", None),
        "mode": getattr(project.config, "mode", None),
        "snapshot_id": hashlib.sha256(
            "|".join(f"{k}:{v}" for k, v in sorted(before.items())).encode()
        ).hexdigest()[:16],
    }
    manifest = {
        "schema_version": SCHEMA_VERSION,
        "atlas_version": ATLAS_VERSION,
        "product_version": getattr(V, "PRODUCT_VERSION", None),
        "generator_version": getattr(V, "GENERATOR_VERSION", None),
        "grid": {
            "topology": "hex flat-top odd-q",
            "width": int(lay.width),
            "height": int(lay.height),
            "hex_spacing_km": float(lay.spacing_km),
            "hex_area_km2": float(lay.hex_area_km2),
            "hex_edge_km": float(lay.spacing_km) / float(np.sqrt(3.0)),
            "wrap_x": bool(b.graph.wrap_x),
            "domain": "whole planet (periodic east-west)"
            if b.graph.wrap_x
            else "regional window: edges are not closed, edge-touching objects are truncated",
        },
        "crs": {
            "id": "local-planar-km",
            "axes": "x east, y south, km",
            "note": "локальная планарная инженерная система; не WGS84, не EPSG:4326; "
            "экспорт в GeoJSON (RFC 7946) не выполняется",
        },
        "datum": {"elevation": "над уровнем моря (м, вверх)", "depth": "м, положительно вниз"},
        "calendar": "12 месяцев модели (env.monthly), год 365 сут для объёмов стока",
        "area_rule": "площади: sum A_i f_i по долям гекса (" + b.fraction_source + "); "
        "средние: взвешены площадью гексов своей области определения",
        "fraction_source": b.fraction_source,
        "missing_sources": b.missing,
        "discovery_view": "world_truth",
        "timings_s": dict(b.timings, total=round(time.perf_counter() - t0, 3)),
        "primary_hashes_before": before,
        "primary_hashes_after": after,
        "read_only_ok": before == after,
        "duplicate_ids": dup,
    }
    atlas = NaturalAtlas(
        shape=(b.h, b.w),
        spacing_km=b.sp,
        hex_area_km2=b.A,
        features=feats,
        schemes=b.schemes,
        relations=b.relations,
        manifest=manifest,
        world=world,
        input_hashes=before,
        timings=manifest["timings_s"],
        by_fid=by_fid,
        rel_index=rel_index,
    )
    atlas._nb = b.nb
    atlas._cx, atlas._cy = b.cx, b.cy
    atlas._lines = getattr(b, "_lines", {})
    atlas.gm = b.gm
    atlas.hg = getattr(b, "hg", None)
    atlas.fractions = (b.f_dry, b.f_lake, b.f_ocean, b.f_ice)
    atlas.land_mask = b.land
    atlas.ocean_mask = b.ocean
    atlas.wonder_status = getattr(b, "wonder_status", {})
    atlas.ranges = b.ranges
    # the boundary-edge index of every scheme up front (~10 ms each): the first hover /
    # passport of a scheme never pays for it (ATL-12)
    t0 = time.perf_counter()
    for sch in atlas.schemes:
        atlas._boundary(sch)
    atlas.timings["boundary_index"] = round(time.perf_counter() - t0, 3)
    # the name index too: the first search is as fast as the next ones (ATL-12)
    from .search import _index

    t0 = time.perf_counter()
    _index(atlas)
    atlas.timings["search_index"] = round(time.perf_counter() - t0, 3)
    b.step(1.0, "атлас готов")
    return atlas
