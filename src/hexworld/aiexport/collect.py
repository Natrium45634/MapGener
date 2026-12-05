"""Read-only snapshot of a finished world and the selection behind the AI passport (TZ 6.1.4
§1, §6, §7). Everything comes from the existing owners: hydrology and terrain, the 6.1.2
hydrography, the 6.1 landscape atlas, the 5.5.1 mineral plan and the 6.0.1 civilization
analysis. Nothing is recomputed here except summaries (area-weighted means, counts,
clusters of deposits for the district table); an owner that is missing or stale is
reported, never replaced by zeros."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from ..wonders.catalog import title as wtitle
from . import core
from .core import UNKNOWN, Section, fmt_mass_t, fmt_num, fmt_share


class Cancelled(Exception):
    """The user cancelled the export (nothing is published)."""


class ExportBlocked(RuntimeError):
    """A mandatory input (geometry, terrain and water) is missing."""


@dataclass
class ExportRequest:
    """What to export (§8). Defaults give the standard package of the whole world."""

    profile: str = "standard"
    era_a: str = "classical_iron"
    era_b: str = "early_industrial"
    month: int | None = None  # navigation month of 6.0.1; None = the analysis month
    locale: str = "ru"
    scope: dict | None = None  # None = world; {"kind": "landmass"|"region"|"bbox"|"hexes", ...}
    maps: list | None = None  # None = the maps of the profile
    include_seed: bool = False
    include_zip: bool = False
    include_json: bool = False
    prompt: str | None = None
    compute_missing: bool = True  # run the existing 6.0.1 / 6.1 modules first if not cached
    folder_name: str | None = None
    selected_ids: tuple = ()  # source ids the user asked for (protected rows)


@dataclass
class Obj:
    """An object that has a short id in the package (and maybe a marker on the maps)."""

    kind: str  # R V L M G W O S C
    source_id: str
    name: str
    x_km: float
    y_km: float
    sector: str
    short_id: str = ""
    group: str = ""  # symbol group on maps (resource group, gateway type, …)
    status: str = ""
    hexes: np.ndarray | None = None
    data: dict = field(default_factory=dict)


@dataclass
class Bundle:
    request: ExportRequest
    prof: dict
    meta: dict
    grid: core.SectorGrid
    map_bbox: tuple
    scope_mask: np.ndarray
    scope_kind: str
    scope_title: str
    objects: dict  # kind -> list[Obj] (selected, with short ids)
    sections: list
    summary: list
    warnings: list
    inputs: dict  # E01..E12 -> (status, note)
    digests: dict
    counts: dict
    relations: list
    eras: dict
    project: object = None
    extra: dict = field(default_factory=dict)
    ana: object = None
    atlas: object = None
    hydrography: object = None


# -- helpers -----------------------------------------------------------------------------------

PROMPT_RU = (
    "Это процедурно созданный мир без цивилизаций. Используй паспорт как источник чисел и "
    "карты для взаимного расположения. Выдели вероятные центры освоения в двух заданных "
    "эпохах, ключевые речные системы, ресурсные районы, транспортные коридоры, естественные "
    "барьеры и геополитические арены; объясни причины, укажи альтернативы и "
    "неопределённость. Не выдумывай государства, население или недостающие данные. "
    "Ссылайся на R/V/M/G IDs. Если нужно, запроси точечное уточнение по ID."
)
#: resource groups of the CONFIG -> catalogue categories of 5.5.1
GROUP_OF_CATEGORY = {
    "ferrous": "ferrous",
    "nonferrous": "base_metals",
    "precious": "precious",
    "rare": "critical",
    "radioactive": "critical",
    "fuel": "fuels",
    "chemical_agro": "chem_agro",
    "gem": "gems",
    "ornamental": "gems",
    "industrial": "industrial_building",
    "construction": "industrial_building",
}
#: commodities whose single occurrence is protected under the cap (A15)
KEY_COMMODITIES = {
    "Fe",
    "Cu",
    "Sn",
    "Pb",
    "Zn",
    "Ni",
    "Au",
    "Ag",
    "PGE",
    "Pt",
    "REE",
    "U",
    "Li",
    "Co",
    "W",
    "Mo",
    "Nb",
    "Ta",
    "Hg",
    "bituminous_coal",
    "anthracite",
    "lignite",
    "oil",
    "natural_gas",
    "phosphate",
    "potash",
    "salt",
    "diamond",
    "Al",
    "bauxite",
    "Mn",
    "Cr",
    "graphite",
    "S",
}
GATEWAY_RU = {
    "strait": "пролив",
    "isthmus": "перешеек",
    "pass": "перевал",
    "mouth": "устье реки",
    "portage": "волок (гипотеза)",
    "river_reach": "участок реки",
}


def _era_labels() -> dict:
    from ..civ.profiles import load

    return {e["id"]: e.get("label_ru", e["id"]) for e in load("era_profiles")["profiles"]}


def _check(cancel):
    if cancel is not None and cancel():
        raise Cancelled()


def _short(s: str, n: int = 8) -> str:
    return str(s)[:n]


# -- snapshot --------------------------------------------------------------------------------


def freeze(project, req: ExportRequest, report=None, cancel=None, nat=None) -> dict:
    """Owners of the snapshot and their revisions; missing / stale inputs are recorded."""
    from ..civ import available, cached_analysis
    from ..civ.adapter import natural_hash

    if getattr(project, "hydro", None) is None or getattr(project, "layout", None) is None:
        raise ExportBlocked("нет геометрии и гидрологии мира (E01/E02): экспорт невозможен")
    rep = report or (lambda stage, frac: None)
    inputs: dict = {}
    warnings: list = []
    nat = nat or natural_hash(project)
    inputs["E01"] = ("ok", "геометрия и сетка владельца")
    inputs["E02"] = ("ok", "рельеф, вода, массивы суши")
    inputs["E03"] = (
        ("ok", "климатические нормы и почвы 4.5/4.7")
        if getattr(project, "env", None) is not None
        else ("missing", "нет климата/почв 4.5")
    )
    # hydrography 6.1.2
    from ..hydrography.model import get_hydrography

    rep("hydrography", 0.05)
    hg = get_hydrography(project)
    inputs["E04"] = ("ok", f"гидрография {hg.version}") if hg is not None else ("missing", "")
    _check(cancel)
    # landscape atlas 6.1
    atlas = None
    from ..landscape import cached_atlas, get_atlas

    if getattr(project, "biomes", None) is not None and getattr(project, "topo", None):
        atlas = cached_atlas(project, "actual")
        if atlas is None and req.compute_missing:
            rep("atlas", 0.1)
            atlas = get_atlas(project, "actual")
    inputs["E05"] = (
        ("ok", "атлас ландшафтов 6.1 и биомы 5.0")
        if atlas is not None
        else ("missing", "нет атласа 6.1: природные районы не выделены, используются массивы")
    )
    _check(cancel)
    m = getattr(project, "minerals", None)
    inputs["E06"] = (
        ("ok", "план недр 5.5.1") if m is not None else ("missing", "недра 5.5.1 не рассчитаны")
    )
    # civilization 6.0.1
    ana = None
    if available(project)[0]:
        ana = cached_analysis(project)
        if ana is None and req.compute_missing:
            from ..civ import get_analysis

            rep("civ", 0.15)
            ana = get_analysis(project)
        if ana is not None and ana.manifest.get("source_hash") not in (None, nat):
            warnings.append(
                "анализ 6.0.1 построен на другой ревизии природы: исключён (устаревший слой)"
            )
            inputs["E07"] = ("stale", "ревизия анализа не совпадает со снимком")
            ana = None
    if ana is not None:
        inputs["E07"] = ("ok", f"анализ 6.0.1 {ana.manifest.get('analysis_version', '')}")
    elif "E07" not in inputs:
        inputs["E07"] = ("missing", "цивилизационный анализ 6.0.1 не рассчитан")
    inputs["E08"] = (
        "missing",
        "каталог чудес 6.1.3 в этой версии отсутствует; ниже — физические рекорды из владельцев",
    )
    inputs["E09"] = ("ok", "реестр имён (подписи карты, гидронимы 6.1.2)")
    inputs["E10"] = (
        ("proxy", "опасности — прокси 6.0.1 (не оценка риска)")
        if ana is not None
        else ("missing", "нет данных об опасностях")
    )
    inputs["E11"] = ("ok", "рендерер вкладок (тот же, что в окне и в PNG)")
    inputs["E12"] = ("ok", "атомарная публикация из временной папки")
    return {
        "nat": nat,
        "hg": hg,
        "atlas": atlas,
        "ana": ana,
        "minerals": m,
        "inputs": inputs,
        "warnings": warnings,
    }


def _scope(project, req, atlas, cx, cy, land):
    lay = project.layout
    n = lay.width * lay.height
    b = project.geometry.viewport_bounds
    sc = req.scope or {}
    kind = sc.get("kind", "world")
    if kind == "world":
        return np.ones(n, bool), (b.xmin, b.ymin, b.xmax, b.ymax), "world", "весь мир"
    if kind == "landmass":
        lid = np.asarray(project.layer("landmass_id")).ravel()
        core_m = lid == int(sc["id"])
        title = f"массив суши {sc.get('name', sc['id'])}"
    elif kind == "region":
        lev, idx = int(sc.get("level", 4)), int(sc["index"])
        lab = atlas.regions["labels"][sc.get("realm", "land")][lev]
        core_m = np.asarray(lab).ravel() == idx
        title = f"природный район L{lev} #{idx}"
    elif kind == "bbox":
        x0, y0, x1, y1 = map(float, sc["km"])
        core_m = (cx >= x0) & (cx <= x1) & (cy >= y0) & (cy <= y1)
        title = f"область {x0:.0f}–{x1:.0f} × {y0:.0f}–{y1:.0f} км"
    elif kind == "hexes":
        core_m = np.zeros(n, bool)
        core_m[np.asarray(sc["hexes"], dtype=np.int64)] = True
        title = sc.get("title", f"выбранные гексы ({int(core_m.sum())})")
    else:
        raise ValueError(f"unknown scope kind {kind!r}")
    if not core_m.any():
        raise ExportBlocked("выбранная область пуста")
    if kind in ("landmass", "region"):
        # the coastal water belt (4 hexes) belongs to the scope: seas, mouths and straits
        ocean = ~land
        nb = _neighbours(lay)
        grow = core_m.copy()
        for _ in range(4):
            ring = np.unique(nb[grow].ravel())
            ring = ring[ring >= 0]
            add = np.zeros_like(grow)
            add[ring] = True
            grow |= add & ocean
        core_m = grow
    sp = lay.spacing_km
    x0, x1 = float(cx[core_m].min()), float(cx[core_m].max())
    y0, y1 = float(cy[core_m].min()), float(cy[core_m].max())
    pad = max(3 * sp, 0.06 * max(x1 - x0, y1 - y0))
    bb = (
        max(b.xmin, x0 - pad),
        max(b.ymin, y0 - pad),
        min(b.xmax, x1 + pad),
        min(b.ymax, y1 + pad),
    )
    return core_m, bb, kind, title


# -- the collection --------------------------------------------------------------------------


def collect(project, req: ExportRequest, report=None, cancel=None, nat=None) -> Bundle:
    rep = report or (lambda stage, frac: None)
    prof = core.profile(req.profile)
    snap = freeze(project, req, report=rep, cancel=cancel, nat=nat)
    lay = project.layout
    cx, cy = lay.centers()
    cx, cy = np.asarray(cx, float).ravel(), np.asarray(cy, float).ravel()
    L = project.hydro.layers
    land = np.asarray(L["land_mask"], bool).ravel()
    ocean = np.asarray(L.get("ocean_mask", ~land), bool).ravel()
    elev = np.asarray(L["elevation_m"], float).ravel()
    A = float(lay.hex_area_km2)
    b = project.geometry.viewport_bounds
    grid = core.SectorGrid(b.xmin, b.ymin, b.xmax, b.ymax, 8, 6, y_down=True)
    if req.profile == "extended" and not (req.maps or req.selected_ids or req.scope):
        raise ValueError("расширенный профиль требует явного выбора карт, объектов или области")
    scope, bbox, skind, stitle = _scope(project, req, snap["atlas"], cx, cy, land)
    ana, atlas, hg = snap["ana"], snap["atlas"], snap["hg"]
    labels = _era_labels()
    for e in (req.era_a, req.era_b):
        if e not in labels:
            raise ValueError(f"эпоха {e!r} отсутствует в реестре 6.0.1: {sorted(labels)}")
    eras = {"A": (req.era_a, labels[req.era_a]), "B": (req.era_b, labels[req.era_b])}
    _owner_labels()
    ctx = _Ctx(project, req, prof, snap, grid, scope, cx, cy, land, ocean, elev, A, eras)
    rep("objects", 0.25)
    ctx.landmasses()
    _check(cancel)
    ctx.waters()
    _check(cancel)
    ctx.rivers()
    _check(cancel)
    rep("resources", 0.32)
    ctx.minerals()
    _check(cancel)
    rep("regions", 0.38)
    ctx.regions()
    _check(cancel)
    rep("gateways", 0.45)
    ctx.gateways()
    _check(cancel)
    ctx.potential()
    ctx.features()
    ctx.counts.update({f"total_{k}": v for k, v in ctx.cand_total.items()})
    sections = ctx.sections()
    summary = ctx.summary_lines()
    meta = ctx.meta(skind, stitle, bbox)
    return Bundle(
        request=req,
        prof=prof,
        meta=meta,
        grid=grid,
        map_bbox=bbox,
        scope_mask=scope,
        scope_kind=skind,
        scope_title=stitle,
        objects=ctx.obj,
        sections=sections,
        summary=summary,
        warnings=snap["warnings"] + ctx.warnings,
        inputs=snap["inputs"],
        digests={"natural": snap["nat"]},
        counts=ctx.counts,
        relations=ctx.rel,
        eras=eras,
        project=project,
        extra={"M_all": getattr(ctx, "m_all", [])},
        ana=ana,
        atlas=atlas,
        hydrography=hg,
    )


class _Ctx:
    """Working state of one collection (kept small: selected rows only, no per-hex rows)."""

    def __init__(self, project, req, prof, snap, grid, scope, cx, cy, land, ocean, elev, A, eras):
        self.p, self.req, self.prof, self.snap = project, req, prof, snap
        self.grid, self.scope, self.cx, self.cy = grid, scope, cx, cy
        self.land, self.ocean, self.elev, self.A, self.eras = land, ocean, elev, A, eras
        self.ana, self.atlas, self.hg = snap["ana"], snap["atlas"], snap["hg"]
        self.lay = project.layout
        self.n = self.lay.width * self.lay.height
        self.obj: dict = {k: [] for k in "CSRVLMGOW"}
        self.rows: dict = {}
        self.counts: dict = {}
        self.warnings: list = []
        self.rel: list = []
        self.cand_total: dict = {}
        self._dev: dict = {}
        self.region_of_hex = None
        self.landmass_of_hex = np.asarray(project.layer("landmass_id")).ravel()
        from .. import names

        try:
            self.labels = names.place_labels(project)
        except Exception:  # noqa: BLE001
            self.labels = []
            self.warnings.append("реестр имён недоступен: объекты названы нейтральными ID")

    # -- small utilities --
    def sec(self, h) -> str:
        return self.grid.sector(float(self.cx[h]), float(self.cy[h]))

    def span(self, hexes) -> str:
        hexes = np.asarray(hexes)
        if hexes.size > 400:
            hexes = hexes[:: max(1, hexes.size // 400)]
        return self.grid.span(self.cx[hexes], self.cy[hexes])

    def dev(self, key: str):
        """Development index of an era (6.0.1), per hex; None without the analysis."""
        if self.ana is None:
            return None
        if key not in self._dev:
            era = self.eras[key][0]
            e = self.ana.era(era, month=self.req.month)
            self._dev[key] = (np.asarray(e["development"]["base"], float), e)
        return self._dev[key][0]

    def era_res(self, key: str):
        self.dev(key)
        return self._dev[key][1] if key in self._dev else None

    def name_of(self, kind: str, ref: int):
        for lab in self.labels:
            if lab.kind == kind and lab.ref == ref:
                return lab.title_ru
        return None

    def nearest(self, kind: str, h: int):
        """Short id of the nearest selected object of ``kind`` to hex ``h``."""
        best, bd = None, 1e18
        for o in self.obj[kind]:
            d = (o.x_km - self.cx[h]) ** 2 + (o.y_km - self.cy[h]) ** 2
            if d < bd:
                best, bd = o, d
        return best

    # -- C: land masses --
    def landmasses(self):
        lid = self.landmass_of_hex
        sel = self.land & self.scope & (lid >= 0)
        ids, cnt = np.unique(lid[sel], return_counts=True)
        recs = {}
        hist = getattr(self.p, "hist", None)
        for m in getattr(hist, "landmasses", []) or []:
            recs[int(m["id"])] = m
        cand = []
        for i, c in zip(ids.tolist(), cnt.tolist(), strict=True):
            area = c * self.A
            cand.append({"id": int(i), "area": area})
        self.cand_total["C"] = len(cand)
        cap = int(self.prof.get("landmass_rows", self.prof.get("region_rows", 8)))
        top, _info = core.select(cand, cap, [lambda c: c["area"]])
        top.sort(key=lambda c: -c["area"])
        land_total = float(sel.sum() * self.A)
        for c in top:
            m = lid == c["id"]
            hx = np.nonzero(m & self.scope & self.land)[0]
            rep = int(
                hx[
                    np.argmin(
                        (self.cx[hx] - self.cx[hx].mean()) ** 2
                        + (self.cy[hx] - self.cy[hx].mean()) ** 2
                    )
                ]
            )
            nm = recs.get(c["id"], {}).get("name")
            from ..names import ru

            o = Obj(
                "C",
                f"landmass:{c['id']}",
                ru(nm) if nm else f"массив {c['id']}",
                float(self.cx[rep]),
                float(self.cy[rep]),
                self.sec(rep),
                hexes=hx,
            )
            o.data = {
                "area": c["area"],
                "share": c["area"] / max(land_total, 1e-9),
                "z_mean": float(np.nanmean(self.elev[hx])),
                "high": float(np.mean(self.elev[hx] > 1500.0)),
                "span": self.span(hx),
            }
            self.obj["C"].append(o)
        self.counts["land_km2"] = land_total
        self.counts["landmasses"] = len(cand)
        small = [c for c in cand if c["area"] < 5 * self.A]
        self.counts["islets"] = len(small)

    # -- S: seas and oceans (zones of the nearest name label) --
    def waters(self):
        from scipy.spatial import cKDTree

        labs = [lb for lb in self.labels if lb.kind in ("ocean", "sea")]
        oc = np.nonzero(self.ocean)[0]
        if not labs or oc.size == 0:
            self.cand_total["S"] = 0
            return
        pts = np.array([[lb.x_km, lb.y_km] for lb in labs])
        _d, k = cKDTree(pts).query(np.c_[self.cx[oc], self.cy[oc]])
        depth = np.asarray(
            self.p.hydro.layers.get(
                "water_depth_m", -self.elev.reshape(self.lay.height, self.lay.width)
            ),
            float,
        ).ravel()
        cand = []
        for i, lb in enumerate(labs):
            hx = oc[k == i]
            hx_in = hx[self.scope[hx]]
            if hx_in.size == 0:
                continue
            cand.append({"id": i, "area": hx_in.size * self.A, "hx": hx_in, "lab": lb})
        self.cand_total["S"] = len(cand)
        cap = int(self.prof.get("water_rows", self.prof.get("region_rows", 8)))
        top, _ = core.select(cand, cap, [lambda c: c["area"]])
        top.sort(key=lambda c: (self.grid.col_row(c["lab"].x_km, c["lab"].y_km)[::-1], c["id"]))
        # neighbouring land masses: land hexes next to the zone
        nb = _neighbours(self.lay)
        for c in top:
            hx = c["hx"]
            ring = np.unique(nb[hx].ravel())
            ring = ring[(ring >= 0)]
            lm = np.unique(self.landmass_of_hex[ring[self.land[ring]]])
            lb = c["lab"]
            o = Obj(
                "S",
                f"water:{lb.kind}:{lb.ref}:{lb.name}",
                lb.title_ru,
                lb.x_km,
                lb.y_km,
                self.grid.sector(lb.x_km, lb.y_km),
                group=lb.kind,
                hexes=hx,
            )
            o.data = {
                "area": c["area"],
                "depth": float(np.nanmean(depth[hx])),
                "landmasses": [int(v) for v in lm if v >= 0],
                "span": self.span(hx),
            }
            self.obj["S"].append(o)
        self._water_zone = (oc, k, labs)

    def water_id_of(self, h: int) -> str:
        """Short id of the sea zone of an ocean hex ('' if not selected)."""
        if not hasattr(self, "_water_zone"):
            return ""
        oc, k, labs = self._water_zone
        j = np.searchsorted(oc, h)
        if j >= oc.size or oc[j] != h:
            return ""
        lb = labs[int(k[j])]
        sid = f"water:{lb.kind}:{lb.ref}:{lb.name}"
        for o in self.obj["S"]:
            if o.source_id == sid:
                return o.short_id or sid
        return ""

    # -- V, L: rivers and lakes --
    def rivers(self):
        hg = self.hg
        if hg is None:
            self.cand_total["V"] = 0
            return
        civ_sys = {}
        nav = {}
        if self.ana is not None:
            r = self.ana.rivers(self.eras["A"][0], month=self.req.month)
            civ_sys = {s["system_id"]: s for s in r["systems"]}
            nav = _connected_navigation(self.ana, hg, r)
            self._rivers_a = r
        cand = []
        for rv in hg.rivers:
            if rv.get("parent", -1) != -1 or not rv.get("name"):
                continue
            mo, he = int(rv["mouth_cell"]), int(rv["head_cell"])
            if not (self.scope[mo] or self.scope[he]):
                continue
            cs = civ_sys.get(rv["system"])
            imp = None if cs is None else cs["composite"]["base"]
            cand.append(
                {
                    "id": int(rv["id"]),
                    "q": float(rv["q_m3s"]),
                    "len": float(rv["length_m"]) / 1000.0,
                    "area": float(rv["area_km2"]),
                    "imp": imp,
                    "rv": rv,
                    "cs": cs,
                    "lm": int(self.landmass_of_hex[mo]) if self.land[mo] else -1,
                }
            )
        self.cand_total["V"] = len(cand)
        cap = int(self.prof["river_rows"])
        prot = set(self.req.selected_ids)
        top, info = core.select(
            cand,
            cap,
            [lambda c: c["q"], lambda c: c["len"], lambda c: c["imp"], lambda c: c["area"]],
            protect=lambda c: f"river:{c['rv']['key']}" in prot,
            stratum=lambda c: c["lm"],
        )
        if info["ties"]:
            self.warnings.append(f"реки: равенство на отсечке, не вошли {len(info['ties'])}")
        top.sort(key=lambda c: -c["q"])
        for c in top:
            rv = c["rv"]
            mo = int(rv["mouth_cell"])
            o = Obj(
                "V",
                f"river:{rv['key']}",
                _river_title(hg, rv),
                float(self.cx[mo]),
                float(self.cy[mo]),
                self.sec(mo),
            )
            o.data = {
                "rv": rv,
                "cs": c["cs"],
                "nav": nav.get(rv["system"]),
                "head_sec": self.sec(int(rv["head_cell"])),
                "mouth_in": bool(self.scope[mo]),
                "head_in": bool(self.scope[int(rv["head_cell"])]),
            }
            # marker at the middle of the trunk, label anchor; the mouth keeps the sector
            o.data["mid"] = _river_mid(hg, rv, self.cx, self.cy)
            self.obj["V"].append(o)
        # lakes
        lk_c = []
        for lk in getattr(hg, "lakes", []) or []:
            cells = np.nonzero(np.asarray(self.p.hydro.layers["lake_id"]).ravel() == lk["id"])[0]
            if cells.size == 0 or not self.scope[cells].any():
                continue
            lk_c.append(
                {"id": int(lk["id"]), "area": float(lk["area_km2"]), "lk": lk, "cells": cells}
            )
        self.cand_total["L"] = len(lk_c)
        top, _ = core.select(lk_c, max(3, cap // 3), [lambda c: c["area"]])
        top.sort(key=lambda c: -c["area"])
        for c in top:
            lk, cells = c["lk"], c["cells"]
            h = int(
                cells[
                    np.argmin(
                        (self.cx[cells] - self.cx[cells].mean()) ** 2
                        + (self.cy[cells] - self.cy[cells].mean()) ** 2
                    )
                ]
            )
            nm = self.name_of("lake", int(lk["id"])) or f"озеро {lk['id']}"
            o = Obj(
                "L",
                f"lake:{lk['id']}",
                nm,
                float(self.cx[h]),
                float(self.cy[h]),
                self.sec(h),
                hexes=cells,
            )
            o.data = {"lk": lk}
            self.obj["L"].append(o)

    # -- M: mineral districts --
    def minerals(self):
        m = self.snap["minerals"]
        if m is None:
            self.cand_total["M"] = 0
            return
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import connected_components
        from scipy.spatial import cKDTree

        from ..minerals.catalog import load

        cat = load()
        systems = [s for s in m.plan.systems if self.scope[int(s["hex"])]]
        self.counts["mineral_systems"] = len(systems)
        if not systems:
            self.cand_total["M"] = 0
            return
        xy = np.array([[s["x_m"] / 1000.0, s["y_m"] / 1000.0] for s in systems])
        radius = max(2.5 * self.lay.spacing_km, 120.0)
        pairs = cKDTree(xy).query_pairs(radius, output_type="ndarray")
        k = len(systems)
        g = (
            coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(k, k))
            if len(pairs)
            else coo_matrix((k, k))
        )
        _nc, lab = connected_components(g, directed=False)
        lots_by_sys: dict = {}
        for lot in m.plan.lots:
            lots_by_sys.setdefault(lot["system_id"], []).append(lot)
        tech: dict = {"A": {}, "B": {}}
        if self.ana is not None:
            for key in ("A", "B"):
                e = self.era_res(key)
                for lt in e["lots"]:
                    tech[key][lt["lot_id"]] = lt
        dists: dict = {}
        for i, s in enumerate(systems):
            dists.setdefault(int(lab[i]), []).append(s)
        cand = []
        com_where: dict = {}
        for ss in dists.values():
            lots = {}
            for s in ss:
                for lt in lots_by_sys.get(s["system_id"], []):
                    lots[lt["lot_id"]] = lt  # distinct lots (A21)
            mass: dict = {}
            for lt in lots.values():
                for com, v in (lt.get("contained") or {}).items():
                    if float(v) > 0:
                        mass[com] = mass.get(com, 0.0) + float(v)
            groups = set()
            for com in mass:
                c = cat.commodities.get(com)
                if c is not None and c.category in GROUP_OF_CATEGORY:
                    groups.add(GROUP_OF_CATEGORY[c.category])
            if not mass:
                continue
            src = min(s["system_id"] for s in ss)
            hexes = np.array(sorted({int(s["hex"]) for s in ss}))
            sea = int(sum(1 for s in ss if not self.land[int(s["hex"])]))
            for com in mass:
                com_where.setdefault(com, set()).add(src)
            ta = {}
            for key in ("A", "B"):
                per: dict = {}
                for lid in lots:
                    lt = tech[key].get(lid)
                    if lt is not None:
                        com = lt.get("commodity_id")
                        per[com] = per.get(com, 0.0) + float(lt.get("technical_t") or 0.0)
                ta[key] = per if self.ana is not None else None
            cand.append(
                {
                    "id": src,
                    "systems": ss,
                    "lots": lots,
                    "mass": mass,
                    "groups": groups,
                    "hexes": hexes,
                    "sea": sea,
                    "tech": ta,
                    "lm": int(self.landmass_of_hex[hexes[0]]),
                }
            )
        # world rank of every commodity mass among districts: the importance metric
        rank: dict = {}
        for com in com_where:
            vals = sorted((c["mass"].get(com, 0.0) for c in cand if com in c["mass"]), reverse=True)
            rank[com] = vals
        for c in cand:
            c["best"] = max(
                1.0 - rank[com].index(v) / max(len(rank[com]), 1) for com, v in c["mass"].items()
            )
            c["unique"] = sorted(
                com for com in c["mass"] if len(com_where[com]) == 1 and com in KEY_COMMODITIES
            )
        self.cand_total["M"] = len(cand)
        cap = int(self.prof["resource_rows"])
        top, info = core.select(
            cand,
            cap,
            [
                lambda c: c["best"],
                lambda c: float(len(c["groups"])),
                lambda c: float(len(c["systems"])),
            ],
            protect=lambda c: bool(c["unique"]),
            stratum=lambda c: tuple(sorted(c["groups"]))[:1],
        )
        if info["protected_overflow"]:
            self.warnings.append(
                f"сырьё: {info['protected']} районов с единственным в охвате ключевым сырьём, "
                f"в таблицу вошли {cap}; остальные — в строке редкого сырья"
            )
        self.com_where = com_where
        self.mineral_cand = cand
        top.sort(key=lambda c: (self.grid.col_row(*_centroid(c["systems"]))[::-1], c["id"]))
        for c in top:
            x, y = _centroid(c["systems"])
            main = max(c["mass"], key=lambda k: (_group_weight(cat, k) * c["mass"][k], k))
            grp = (
                GROUP_OF_CATEGORY.get(cat.commodities[main].category, "industrial_building")
                if main in cat.commodities
                else "industrial_building"
            )
            surf = any(s.get("surface_occurrence") for s in c["systems"])
            o = Obj(
                "M",
                f"district:{c['id']}",
                "",
                x,
                y,
                self.grid.sector(x, y),
                group=grp,
                status="outcrop" if surf else "concealed",
                hexes=c["hexes"],
            )
            o.data = c
            self.obj["M"].append(o)
        chosen = {c["id"] for c in top}
        self.m_all = []
        for c in cand:
            if c["id"] in chosen:
                continue
            x, y = _centroid(c["systems"])
            main = max(c["mass"], key=lambda k: (_group_weight(cat, k) * c["mass"][k], k))
            com = cat.commodities.get(main)
            g = (
                GROUP_OF_CATEGORY.get(com.category, "industrial_building")
                if com
                else "industrial_building"
            )
            self.m_all.append((x, y, g))
        groups_count: dict = {}
        for c in cand:
            for g in c["groups"]:
                groups_count[g] = groups_count.get(g, 0) + 1
        self.counts["mineral_groups"] = groups_count
        self.counts["mineral_districts"] = len(cand)
        self.counts["mineral_sea_systems"] = int(sum(c["sea"] for c in cand))

    # -- R: natural regions (exclusive land partition of the 6.1 atlas, level 4) --
    def regions(self):
        at = self.atlas
        if at is None:
            self.cand_total["R"] = 0
            self.warnings.append("природные районы недоступны (нет атласа 6.1)")
            return
        level = 4
        recs = at.regions["levels"][level]["records"]
        lab = np.asarray(at.regions["labels"]["land"][level]).ravel()
        self.region_of_hex = lab
        inside = lab[self.scope & (lab >= 0)]
        idx, cnt = np.unique(inside, return_counts=True)
        dev_a, dev_b = self.dev("A"), self.dev("B")
        crops = (
            None
            if self.ana is None
            else np.asarray(self.ana.base["crops"]["cultivable_km2"], float)
            * (np.asarray(self.ana.base["crops"]["best_rainfed_index"], float) > 0.3)
        )
        land_hexes = int((self.land & self.scope).sum())
        min_hex = max(6, int(0.0015 * land_hexes))
        order = np.argsort(lab, kind="stable")
        sl = lab[order]
        cand = []
        for i, c in zip(idx.tolist(), cnt.tolist(), strict=True):
            a, b2 = np.searchsorted(sl, i), np.searchsorted(sl, i, side="right")
            hx = order[a:b2]
            hx = hx[self.scope[hx]]
            area = c * self.A
            ea = None if dev_a is None else core.weighted_mean(dev_a[hx], np.full(hx.size, self.A))
            eb = None if dev_b is None else core.weighted_mean(dev_b[hx], np.full(hx.size, self.A))
            crop = None if crops is None else float(np.nansum(crops[hx]))
            small = hx.size < min_hex
            cand.append(
                {
                    "id": int(i),
                    "area": area,
                    "hx": hx,
                    "ea": ea,
                    "eb": eb,
                    "crop": crop,
                    "small": small,
                    "lm": int(np.bincount(np.maximum(self.landmass_of_hex[hx], 0)).argmax()),
                }
            )
        self.cand_total["R"] = len(cand)
        self.counts["region_partition_km2"] = float(sum(c["area"] for c in cand))
        cap = int(self.prof["region_rows"])
        prot = set(self.req.selected_ids)
        top, info = core.select(
            cand,
            cap,
            [
                lambda c: c["area"],
                lambda c: None if c["small"] else c["ea"],
                lambda c: None if c["small"] else c["eb"],
                lambda c: None if c["small"] else c["crop"],
            ],
            protect=lambda c: f"region:L{level}:{recs[c['id']]['id']}" in prot,
            stratum=lambda c: c["lm"],
        )
        if info["ties"]:
            self.warnings.append(f"районы: равенство на отсечке, не вошли {len(info['ties'])}")
        from ..landscape.passport import passport

        for c in sorted(
            top,
            key=lambda c: (
                self.grid.col_row(*_hex_xy(self, recs[c["id"]]["rep_hex"]))[::-1],
                c["id"],
            ),
        ):
            rec = recs[c["id"]]
            hx = c["hx"]
            h = _central_hex(hx, self.cx, self.cy)
            full = (
                at.class_label(rec["dominant_class"])
                if rec.get("dominant_class") is not None
                else "район"
            )
            title = full.split(" (")[0] + ("…" if " (" in full else "")
            o = Obj(
                "R",
                f"region:L{level}:{rec['id']}",
                title,
                float(self.cx[h]),
                float(self.cy[h]),
                self.sec(h),
                hexes=hx,
            )
            try:
                pp = passport(self.p, at, hx, "land", title=full, record=rec)
            except Exception:  # noqa: BLE001 - one region must not stop the export
                pp = None
            o.data = {**c, "pp": pp, "span": self.span(hx)}
            self.obj["R"].append(o)

    # -- G: gateways and relations --
    def gateways(self):
        cand = []
        crit_ids = {}
        if self.ana is not None:
            st = self.ana.strategy(self.eras["A"][0], month=self.req.month)
            self._strategy = st
            for f in st["criticality"]["features"]:
                crit_ids[f["feature_id"]] = f
            usage = np.asarray(st.get("usage_all", st["criticality"].get("usage_all", [])), float)
            for j, f in enumerate(st["features"]):
                if f["kind"] not in ("strait", "isthmus", "pass"):
                    continue
                hx = np.asarray(f["hexes"], dtype=np.int64)
                if hx.size == 0 or not self.scope[hx].any():
                    continue
                u = float(usage[j]) if j < usage.size else None
                cr = crit_ids.get(f["id"])
                cand.append(
                    {
                        "id": f["id"],
                        "kind": f["kind"],
                        "hx": hx,
                        "usage": u,
                        "crit": None if cr is None else float(cr["criticality"]),
                        "detour": None if cr is None else cr.get("detour_h_median"),
                        "width": f.get("width"),
                        "f": f,
                    }
                )
            r = getattr(self, "_rivers_a", None)
            sel_sys = {o.data["rv"]["system"] for o in self.obj["V"]}
            if r is not None:
                pts = sorted(r["portages"], key=lambda p: (p["land_km"], p["id"]))
                pts = [p for p in pts if set(p["systems"]) & sel_sys and self.scope[p["from_hex"]]]
                for p in pts[:3]:
                    cand.append(
                        {
                            "id": p["id"],
                            "kind": "portage",
                            "hx": np.array([p["from_hex"], p["to_hex"]]),
                            "usage": None,
                            "crit": None,
                            "detour": None,
                            "width": None,
                            "f": p,
                        }
                    )
        # river mouths of the largest selected rivers reaching the sea
        for o in sorted(self.obj["V"], key=lambda o: -o.data["rv"]["q_m3s"])[:3]:
            rv = o.data["rv"]
            if rv.get("mouth_kind") == "sea" and o.data["mouth_in"]:
                cand.append(
                    {
                        "id": f"mouth:{rv['key']}",
                        "kind": "mouth",
                        "hx": np.array([int(rv["mouth_cell"])]),
                        "usage": None,
                        "crit": 1.0,
                        "detour": None,
                        "width": None,
                        "f": {"v": o},
                    }
                )
        self.cand_total["G"] = len(cand)
        cap = int(self.prof["gateway_rows"])
        top, _info = core.select(
            cand,
            cap,
            [lambda c: c["crit"], lambda c: c["usage"]],
            protect=lambda c: c["crit"] is not None and c["kind"] != "mouth",
            stratum=lambda c: c["kind"],
        )
        top.sort(
            key=lambda c: (
                self.grid.col_row(float(self.cx[c["hx"][0]]), float(self.cy[c["hx"][0]]))[::-1],
                c["id"],
            )
        )
        nb = _neighbours(self.lay)
        for c in top:
            h = int(c["hx"][0])
            o = Obj(
                "G",
                f"gateway:{c['id']}",
                GATEWAY_RU.get(c["kind"], c["kind"]),
                float(self.cx[h]),
                float(self.cy[h]),
                self.sec(h),
                group=c["kind"],
                status="hypothetical_portage" if c["kind"] == "portage" else "natural",
            )
            o.data = c
            o.data["sides"] = self._sides(c, nb)
            self.obj["G"].append(o)

    def water_zone_src(self, h: int) -> str:
        if not hasattr(self, "_water_zone"):
            return ""
        oc, k, labs = self._water_zone
        j = np.searchsorted(oc, h)
        if j >= oc.size or oc[j] != h:
            return ""
        lb = labs[int(k[j])]
        return f"water:{lb.kind}:{lb.ref}:{lb.name}"

    # -- potential (§6.7), origin candidates --
    def potential(self):
        if self.ana is None:
            return
        o = self.ana.base["origin"]
        cand = [c for c in o["candidates"] if self.scope[int(c["marker_hex"])]]
        self.cand_total["O"] = len(cand)
        for c in cand[:3]:
            h = int(c["marker_hex"])
            ob = Obj(
                "O",
                f"origin:{c['region_id']}",
                "экологический кандидат",
                float(self.cx[h]),
                float(self.cy[h]),
                self.sec(h),
                hexes=c.get("hexes"),
            )
            ob.data = c
            self.obj["O"].append(ob)
        self.origin = o

    # -- W: physical records --
    def features(self):
        land_in = np.nonzero(self.land & self.scope)[0]
        oc_in = np.nonzero(self.ocean & self.scope)[0]
        recs = []
        if land_in.size:
            h = int(land_in[np.nanargmax(self.elev[land_in])])
            recs.append(
                (
                    "peak",
                    "наивысшая точка суши (среднее по гексу)",
                    h,
                    f"{self.elev[h]:,.0f} м".replace(",", " "),
                )
            )
            low = int(land_in[np.nanargmin(self.elev[land_in])])
            if self.elev[low] < 0:
                recs.append(
                    (
                        "low",
                        "суша ниже уровня моря",
                        low,
                        f"{self.elev[low]:,.0f} м".replace(",", " "),
                    )
                )
        if oc_in.size:
            h = int(oc_in[np.nanargmin(self.elev[oc_in])])
            recs.append(
                (
                    "deep",
                    "наибольшая глубина (среднее по гексу)",
                    h,
                    f"{self.elev[h]:,.0f} м".replace(",", " "),
                )
            )
        if self.obj["V"]:
            v = max(self.obj["V"], key=lambda o: o.data["rv"]["length_m"])
            recs.append(
                (
                    "long",
                    f"самая длинная из охваченных рек {v.short_id or v.name}",
                    int(v.data["rv"]["mouth_cell"]),
                    fmt_num(v.data["rv"]["length_m"] / 1000.0, 3, "км"),
                )
            )
            d = [o for o in self.obj["V"] if (o.data["rv"].get("delta") or {}).get("branches")]
            if d:
                v = max(d, key=lambda o: o.data["rv"]["delta"].get("union_area_km2") or 0.0)
                recs.append(
                    (
                        "delta",
                        "крупнейшая дельта (ветвей)",
                        int(v.data["rv"]["mouth_cell"]),
                        f"{len(v.data['rv']['delta']['branches']) + 1}",
                    )
                )
        cap = int(self.prof.get("wonder_rows", 6))
        for key, title, h, val in recs[:cap]:
            o = Obj(
                "W",
                f"record:{key}",
                title,
                float(self.cx[h]),
                float(self.cy[h]),
                self.sec(h),
                group=key,
            )
            o.data = {"value": val, "hex": h}
            self.obj["W"].append(o)
        wonders = self._catalogue_wonders()
        for f, val in wonders[: max(0, cap - len(self.obj["W"])) + cap // 2]:
            h = int(f["hex"])
            o = Obj(
                "W",
                "wonder:" + f["id"],
                wtitle(f),
                f["x_km"],
                f["y_km"],
                self.sec(h),
                group=f["type"],
            )
            o.data = {"value": val, "hex": h}
            self.obj["W"].append(o)
        self.cand_total["W"] = len(recs) + len(wonders)

    def _catalogue_wonders(self) -> list:
        """Outstanding actual features of the 6.1.3 catalogue inside the scope, best rank
        first (an empty list when the catalogue cannot be built for this world)."""
        try:
            from ..wonders.catalog import build

            cat = build(self.p)
        except Exception:  # noqa: BLE001 - a world without the owners has no catalogue
            self.wonder_scope = None
            return []
        self.wonder_scope = cat["scope"]
        out = []
        for f in cat["features"]:
            if f["status"] != "actual" or not f["display"] or not self.scope[int(f["hex"])]:
                continue
            k = min(f["ranks"], key=lambda k: (f["ranks"][k]["rank"], k), default=None)
            if k is None:
                continue
            r = f["ranks"][k]
            val = (
                f"{k} {fmt_num(f['metrics'][k], 3, f['units'].get(k, ''))}, "
                f"ранг {r['rank']}/{r['of']}"
            )
            out.append((r["rank"], -(r.get("percentile") or 0.0), f["id"], f, val))
        out.sort(key=lambda t: t[:3])
        return [(f, val) for *_k, f, val in out]

    # -- short ids --
    def assign_ids(self):
        prefixes = core.profiles()["short_id_prefixes"]
        pk = {
            "R": "region",
            "V": "river",
            "L": "lake",
            "M": "mineral_district",
            "G": "gateway",
            "W": "wonder",
            "O": "origin",
            "S": "sea",
            "C": "landmass",
        }
        for k, lst in self.obj.items():
            ids = core.assign_short_ids(prefixes[pk[k]], [o.source_id for o in lst])
            for o in lst:
                o.short_id = ids[o.source_id]
        sid = {o.source_id: o.short_id for lst in self.obj.values() for o in lst}
        self.sid = sid

    # -- rows of the sections --
    def sections(self) -> list:
        from ..minerals.catalog import load

        self.assign_ids()
        eA, eB = self.eras["A"][1], self.eras["B"][1]
        out = []
        sid = self.sid
        # §6.3 land masses and waters
        rows, ids = [], []
        for o in self.obj["C"]:
            d = o.data
            rows.append(
                [
                    f"{o.short_id} {o.name}",
                    d["span"],
                    fmt_num(d["area"], 3),
                    fmt_share(d["share"]),
                    f"{d['z_mean']:.0f} / {fmt_share(d['high'])}",
                ]
            )
            ids.append(f"{o.short_id} {o.sector}")
        out.append(
            Section(
                "landmasses",
                "Материки и острова",
                head=[
                    f"Массивов суши в охвате: {self.counts.get('landmasses', 0)}, из них малых "
                    f"(< 5 гексов): {self.counts.get('islets', 0)}. Доля — от суши охвата."
                ],
                header=[
                    "ID и имя",
                    "Сектора",
                    "Площадь суши, км²",
                    "Доля суши",
                    "Высота средн., м / доля > 1500 м",
                ],
                rows=rows,
                row_ids=ids,
                min_rows=min(2, len(rows)),
                total=self.cand_total.get("C"),
                priority=6,
            )
        )
        rows, ids = [], []
        for o in self.obj["S"]:
            d = o.data
            lm = (
                ", ".join(
                    sid.get(f"landmass:{i}", "")
                    for i in d["landmasses"]
                    if sid.get(f"landmass:{i}")
                )
                or "—"
            )
            rows.append(
                [
                    f"{o.short_id} {o.name}",
                    d["span"],
                    "~" + fmt_num(d["area"], 2),
                    fmt_num(d["depth"], 2),
                    lm,
                ]
            )
            ids.append(f"{o.short_id} {o.sector}")
        out.append(
            Section(
                "waters",
                "Моря и океаны",
                head=[
                    "Зона моря — океанские гексы, ближайшие к его подписи (условное деление "
                    "для ориентира, не граница); площадь приблизительна."
                ],
                header=[
                    "ID и имя",
                    "Сектора",
                    "Площадь зоны, км²",
                    "Глубина средн., м",
                    "Берега (C)",
                ],
                rows=rows,
                row_ids=ids,
                min_rows=min(2, len(rows)),
                total=self.cand_total.get("S"),
                priority=4,
            )
        )
        # natural regions
        rows, ids = [], []
        for o in self.obj["R"]:
            rows.append(self._region_row(o))
            ids.append(f"{o.short_id} {o.sector}")
        head = [
            f"Районы — природные области уровня L4 атласа 6.1, взаимоисключающее разбиение "
            f"суши: сумма площадей всех {self.cand_total.get('R', 0)} районов охвата = "
            f"{fmt_num(self.counts.get('region_partition_km2'), 3)} км². "
            f"Колонки A/B — индекс освоения 6.0.1 (0–100) для «{eA}» и «{eB}»; это разные "
            "веса эпох на одной опорной шкале, разность не считается."
        ]
        out.append(
            Section(
                "regions",
                "Природные районы",
                head=head,
                header=[
                    "ID и класс",
                    "Сектора; площадь, км²",
                    "Рельеф и климат",
                    "Вода надёжна; пашня, км²; пастбища, усл. гол./км²",
                    "Сырьё (M)",
                    "A / B",
                ],
                rows=rows,
                row_ids=ids,
                min_rows=min(2, len(rows)),
                total=self.cand_total.get("R"),
                priority=8,
                prose=[
                    "Названия районов — класс преобладающего ландшафта (нейтральное имя "
                    "атласа), не топоним."
                ],
            )
        )
        # rivers and lakes
        rows, ids = [], []
        for o in self.obj["V"]:
            rows.append(self._river_row(o))
            ids.append(f"{o.short_id} {o.sector}")
        lake_lines = []
        for o in self.obj["L"]:
            lk = o.data["lk"]
            kind = "бессточное" if lk.get("closed") else "сточное"
            lake_lines.append(
                f"- {o.short_id} {o.name}, {o.sector}: {fmt_num(lk['area_km2'], 3)} км², "
                f"{kind}; приток {fmt_num(lk.get('inflow_m3_s'), 2)} м³/с, сток "
                f"{fmt_num(lk.get('outflow_m3_s'), 2)} м³/с; солёность {UNKNOWN}"
            )
        nav_note = (
            (
                f"Судоходность — по графу 6.0.1 для судов эпохи «{eA}» в месяце анализа: "
                "«связно с морем» — длина двусторонне судоходной сети, связанной с устьем "
                "(не сумма разрозненных участков); «только вниз» — участки, проходимые "
                "лишь по течению."
            )
            if self.ana is not None
            else "Судоходность неизвестна (нет анализа 6.0.1)."
        )
        out.append(
            Section(
                "rivers",
                "Реки и озёра",
                head=[
                    "Длина — главное русло от истока до устья (не вся сеть); Q — среднегодовой "
                    "расход в устье (для дельты — в вершине, рукава не прибавляются); бассейн "
                    "вложенных систем не суммируется.",
                    nav_note,
                ],
                header=[
                    "ID и имя",
                    "Исток → устье",
                    "Длина, км / Q, м³/с / бассейн, км²",
                    "Судоходство A, км: с моря / крупнейший связный участок / только вниз; "
                    "месяцев открыто",
                    "Режим, устье, роль",
                ],
                rows=rows,
                row_ids=ids,
                min_rows=min(2, len(rows)),
                total=self.cand_total.get("V"),
                tail=(["Озёра:"] + lake_lines) if lake_lines else [],
                priority=7,
            )
        )
        # resources
        cat = load()
        rows, ids = [], []
        for o in self.obj["M"]:
            rows.append(self._mineral_row(o, cat))
            ids.append(f"{o.short_id} {o.sector}")
        head, tail = self._mineral_head(cat)
        out.append(
            Section(
                "resources",
                "Ресурсы и сырьё",
                head=head,
                header=[
                    "ID",
                    "Где",
                    "Главное сырьё",
                    "Форма; кровля, м",
                    "Количество двух первых (компонент in situ)",
                    "Первое сырьё: технически доступно A / B",
                ],
                rows=rows,
                row_ids=ids,
                min_rows=min(2, len(rows)),
                total=self.cand_total.get("M"),
                tail=tail,
                priority=7,
                prose=[
                    "Количества — модельный геологический запас компонента (in situ), не "
                    "извлекаемые запасы и не добыча; разные виды сырья не суммируются. "
                    "«Технически доступно» — оценка 6.0.1 для первого сырья строки; 0 — "
                    "недоступно технике эпохи (глубина, роль сырья)."
                ],
            )
        )
        # gateways and relations
        rows, ids = [], []
        for o in self.obj["G"]:
            rows.append(self._gateway_row(o))
            ids.append(f"{o.short_id} {o.sector}")
        out.append(
            Section(
                "gateways",
                "Географические узлы",
                head=[
                    "Узлы — сужения графа 6.0.1 (проливы, перешейки, перевалы), устья крупных "
                    "рек и гипотетические волоки. Ширина < 1 гекса не разрешена сеткой; "
                    "критичность — расчёт графа (B — использование путями, D — обход), не "
                    "реальный трафик."
                ],
                header=[
                    "ID / тип",
                    "Соединяет",
                    "Сектор",
                    "Размер",
                    "Проходимость (природная)",
                    "Значение (эпоха A)",
                    "Альтернатива",
                ],
                rows=rows,
                row_ids=ids,
                min_rows=min(2, len(rows)),
                total=self.cand_total.get("G"),
                priority=9,
            )
        )
        rel_rows = self._relations()
        out.append(
            Section(
                "relations",
                "Связи",
                head=[
                    "Неполная выборка рёбер: непоказанная связь не значит отсутствующую. "
                    "Расстояние по прямой — нижняя граница пути; время не выводится без модели "
                    "движения."
                ],
                header=["Откуда → куда", "Способ", "Статус", "Расстояние", "Ограничение", "Через"],
                rows=rel_rows,
                row_ids=[r[0] for r in rel_rows],
                min_rows=min(2, len(rel_rows)),
                total=len(rel_rows),
                priority=8,
            )
        )
        out.append(self._potential_section())
        out.append(self._features_section())
        return out

    # -- row builders --
    def _region_row(self, o) -> list:
        d, pp = o.data, o.data.get("pp") or {}
        rel = pp.get("relief") or {}
        terr = rel.get("terrain") or {}
        tk = next(iter(terr), None)
        cl = pp.get("climate") or {}
        t = cl.get("t_annual_c")
        pmm = cl.get("p_annual_mm")
        moist = next(iter(cl.get("moisture") or {}), None)
        relief = (
            f"{_TERRAIN_RU.get(tk, tk or UNKNOWN)} {fmt_share(terr.get(tk))}; "
            f"{fmt_num(t, 2, '°C') if t is not None else '? °C'}, "
            f"{fmt_num(pmm, 2, 'мм') if pmm is not None else '? мм'}"
            + (f", {_MOIST_RU.get(moist, moist)}" if moist else "")
        )
        wat = UNKNOWN
        past = UNKNOWN
        if self.ana is not None:
            hx = d["hx"]
            w = np.asarray(self.ana.base["water"]["reliability_lower"], float)[hx]
            wm = core.weighted_mean(w, np.full(hx.size, self.A))
            wat = fmt_share(wm) if wm is not None else UNKNOWN
            pa = np.asarray(self.ana.base["pasture"]["au_best_per_km2"], float)[hx]
            pm = core.weighted_mean(pa, np.full(hx.size, self.A))
            if pm is None:
                past = UNKNOWN
            elif 0 < pm < 0.01:
                past = "<0,01"
            else:
                past = fmt_num(pm, 2)
        crop = fmt_num(d["crop"], 2) if d.get("crop") is not None else UNKNOWN
        ms = [
            m.short_id
            for m in self.obj["M"]
            if m.hexes is not None
            and self.region_of_hex is not None
            and (self.region_of_hex[m.hexes] == d["id"]).any()
        ]
        ea = "?" if d.get("ea") is None else f"{d['ea']:.0f}"
        eb = "?" if d.get("eb") is None else f"{d['eb']:.0f}"
        return [
            f"{o.short_id} {o.name}",
            f"{d['span']}; {fmt_num(d['area'], 3)}",
            relief,
            f"{wat}; {crop}; {past}",
            ", ".join(ms) or "—",
            f"{ea} / {eb}",
        ]

    def _river_row(self, o) -> list:
        rv, cs, nav = o.data["rv"], o.data["cs"], o.data["nav"]
        mouth = {
            "sea": "море",
            "lake": "озеро",
            "inland": "бессточная впадина",
            "edge": "край карты",
        }.get(rv.get("mouth_kind"), rv.get("mouth_kind") or "?")
        mo = int(rv["mouth_cell"])
        tgt = ""
        if rv.get("mouth_kind") == "sea":
            tgt = self.sid.get(self.water_zone_src(int(rv.get("mouth_target_cell", mo))), "")
        elif rv.get("mouth_kind") == "lake" and rv.get("lake_id") is not None:
            tgt = self.sid.get(f"lake:{rv['lake_id']}", "")
        dest = f"{o.sector} {mouth}{(' ' + tgt) if tgt else ''}"
        if not o.data["mouth_in"]:
            dest += " (вне охвата)"
        src = o.data["head_sec"] + ("" if o.data["head_in"] else " (вне охвата)")
        q = rv["q_m3s"]
        if (rv.get("delta") or {}).get("q_apex_m3s") is not None:
            q = core.outlet_discharge([rv["delta"]["q_apex_m3s"]])
        if nav is None:
            navs = UNKNOWN
        else:
            months = "?" if cs is None else f"{12 * cs['open_fraction']:.0f}"
            navs = (
                f"{fmt_num(nav['sea_km'], 2)} / {fmt_num(nav['inner_km'], 2)} / "
                f"{fmt_num(nav['down_km'], 2)} км; {months}"
            )
        regime = {
            "perennial": "постоянная",
            "seasonal": "сезонная",
            "intermittent": "пересыхающая",
            "ephemeral": "эфемерная",
        }.get(rv.get("regime"), rv.get("regime") or "?")
        roles = "" if cs is None else ", ".join(_ROLE_RU.get(r, r) for r in cs["roles"][:1])
        mt = _MOUTH_RU.get(rv.get("mouth_type"), rv.get("mouth_type") or "")
        return [
            f"{o.short_id} {o.name}",
            f"{src} → {dest}",
            f"{fmt_num(rv['length_m'] / 1000.0, 3)} / {fmt_num(q, 3)} / "
            f"{fmt_num(rv['area_km2'], 3)}",
            navs,
            "; ".join(x for x in (regime, mt, roles) if x),
        ]

    def _mineral_row(self, o, cat) -> list:
        c = o.data
        coms = sorted(c["mass"], key=lambda k: (-_group_weight(cat, k) * c["mass"][k], k))[:3]
        names = ", ".join(cat.commodities[k].label_ru if k in cat.commodities else k for k in coms)
        if c["unique"]:
            names += " (единств.: " + ", ".join(_short_com(cat, k) for k in c["unique"][:3]) + ")"
        morph = sorted({s["morphology"] for s in c["systems"]})
        depth = [float(s.get("depth_top_m") or 0.0) for s in c["systems"]]
        forms = ", ".join(_MORPH_RU.get(m, m) for m in morph[:2])
        form = f"{forms}; {min(depth):.0f}–{max(depth):.0f}"
        qty = []
        for k in coms[:2]:
            unit = cat.commodities[k].amount_unit if k in cat.commodities else "t"
            qty.append(_fmt_amount(c["mass"][k], unit))
        where = f"{o.sector}" + (f", море {c['sea']}/{len(c['systems'])} сист." if c["sea"] else "")
        if self.region_of_hex is not None:
            r = self.region_of_hex[c["hexes"]]
            rs = sorted(
                {self.sid.get(rr.source_id) for rr in self.obj["R"] if (r == rr.data["id"]).any()}
                - {None}
            )
            if rs:
                where += " / " + ",".join(rs[:2])
        ta = c["tech"]
        k0 = coms[0]
        if ta["A"] is None:
            tech = UNKNOWN
        else:
            tech = f"{fmt_mass_t(ta['A'].get(k0, 0.0))} / {fmt_mass_t(ta['B'].get(k0, 0.0))}"
        return [o.short_id, where, names, form, "; ".join(qty), tech]

    def _mineral_head(self, cat):
        gl = {g["id"]: g["label"] for g in core.profiles()["resource_groups"]}
        gc = self.counts.get("mineral_groups", {})
        tot = self.counts.get("mineral_districts", 0)
        if not tot:
            return (["Минеральные данные 5.5.1 отсутствуют или в охвате нет месторождений."], [])
        parts = [f"{gl[g]} {gc.get(g, 0)}" for g in gl]
        head = [
            f"Районов (скоплений систем в радиусе ~{max(2.5 * self.lay.spacing_km, 120):.0f} "
            f"км): {tot}; систем {self.counts.get('mineral_systems', 0)}, из них в море "
            f"{self.counts.get('mineral_sea_systems', 0)}. По группам (районов): "
            + "; ".join(parts)
            + "."
        ]
        rare = []
        for com, where in sorted(self.com_where.items()):
            if len(where) == 1 and com in KEY_COMMODITIES:
                src = next(iter(where))
                rid = self.sid.get(f"district:{src}", f"район {src} (вне таблицы)")
                nm = cat.commodities[com].label_ru if com in cat.commodities else com
                rare.append(f"{nm} — только {rid}")
        tail = (
            ["Единственные среди охваченных объектов: " + "; ".join(rare[:14]) + "."]
            if rare
            else []
        )
        return head, tail

    def _sides(self, c, nb) -> dict:
        """What a gateway touches: land masses and sea zones around a strait, sea zones and
        land regions around an isthmus, land regions around a pass."""
        hx = c["hx"]
        ring = np.unique(nb[hx].ravel())
        ring = ring[ring >= 0]
        wet = ring[self.ocean[ring]]
        dry = ring[self.land[ring]]
        water = sorted({w for w in (self.water_zone_src(int(h)) for h in wet) if w})
        lands = sorted({int(v) for v in self.landmass_of_hex[dry] if v >= 0})
        regs = []
        if self.region_of_hex is not None:
            regs = sorted({int(r) for r in self.region_of_hex[dry] if r >= 0})
        return {"water": water, "lands": lands, "regions": regs}

    def _ref_land(self, i: int) -> str:
        return self.sid.get(f"landmass:{i}", "массив вне таблицы")

    def _ref_region(self, i: int) -> str:
        for r in self.obj["R"]:
            if r.data["id"] == i:
                return r.short_id
        return "район вне таблицы"

    def _ref_water(self, src: str) -> str:
        return self.sid.get(src, "зона вне таблицы")

    def _gateway_row(self, o) -> list:
        c = o.data
        f = c["f"]
        sd = c.get("sides") or {"water": [], "lands": [], "regions": []}
        if c["kind"] == "strait":
            lands = [self._ref_land(i) for i in sd["lands"]]
            conn = (
                "между " + " и ".join(lands[:2])
                if len(lands) >= 2
                else (f"у {lands[0]} (одна суша)" if lands else UNKNOWN)
            )
            if sd["water"]:
                conn += "; воды " + ", ".join(self._ref_water(w) for w in sd["water"][:2])
        elif c["kind"] == "isthmus":
            ws = [self._ref_water(w) for w in sd["water"]]
            conn = (
                ("разделяет " + " и ".join(ws[:2]))
                if len(ws) >= 2
                else ("между водами одной зоны " + (ws[0] if ws else UNKNOWN))
            )
            if sd["regions"]:
                conn += "; суша " + ", ".join(self._ref_region(r) for r in sd["regions"][:2])
        elif c["kind"] == "pass":
            rs = [self._ref_region(r) for r in sd["regions"]]
            conn = " ↔ ".join(rs[:2]) if len(rs) >= 2 else (rs[0] if rs else UNKNOWN)
        elif c["kind"] == "portage":
            vs = {o2.data["rv"]["system"]: o2.short_id for o2 in self.obj["V"]}
            conn = " ↔ ".join(vs.get(s, f"сист. {s}") for s in f["systems"])
        else:
            v = f["v"]
            rvd = v.data["rv"]
            sea = self.water_zone_src(int(rvd.get("mouth_target_cell", rvd["mouth_cell"])))
            conn = f"{v.short_id} → {self.sid.get(sea, 'море')}"
        h = int(c["hx"][0])
        if c["kind"] == "pass":
            size = f"{self.elev[h]:,.0f} м".replace(",", " ")
        elif c["kind"] == "portage":
            size = f"суша {f['land_km']:.0f} км, подъём {f['lift_m']:.0f} м"
        elif c.get("width") and "unresolved" in str(c["width"]):
            size = "< 1 гекса"
        else:
            size = str(c.get("width") or UNKNOWN)
        mode = {
            "strait": "море",
            "isthmus": "суша; разрыв моря",
            "pass": "суша",
            "portage": "волок (не вода)",
            "mouth": "река ↔ море",
        }[c["kind"]]
        if c["crit"] is not None and c["kind"] != "mouth":
            val = f"критичность {c['crit']:.2f}"
        elif c["usage"] is not None:
            val = "не на путях выборки" if c["usage"] <= 0 else f"использование {c['usage']:.2f}"
        else:
            val = UNKNOWN if c["kind"] != "mouth" else "крупнейший сток"
        d = c.get("detour")
        if d is None:
            alt = "альтернативы не проверены"
        elif d < 0.05:
            alt = "равноценный обход есть"
        else:
            alt = f"обход +{d:.1f} ч (медиана)"
        return [f"{o.short_id} {o.name}", conn, o.sector, size, mode, val, alt]

    def _relations(self) -> list:
        rows = []
        cap = int(self.prof["relation_rows"])
        for o in self.obj["G"]:
            c = o.data
            sd = c.get("sides") or {"water": [], "lands": [], "regions": []}
            used = (c["usage"] or 0) > 0
            if c["kind"] == "strait" and len(sd["lands"]) >= 2:
                a, b = (self._ref_land(i) for i in sd["lands"][:2])
                rows.append(
                    (
                        f"{a} ⇄ {b}",
                        "переправа через пролив",
                        "natural_passable" if used else "unknown",
                        "ширина < 1 гекса",
                        "суда эпохи A",
                        o.short_id,
                    )
                )
            elif c["kind"] == "isthmus":
                if len(sd["water"]) >= 2:
                    a, b = (self._ref_water(w) for w in sd["water"][:2])
                    rows.append(
                        (
                            f"{a} ⇄ {b}",
                            "море напрямую",
                            "natural_blocked",
                            "—",
                            "перешеек: только обход морем",
                            o.short_id,
                        )
                    )
                rs = [self._ref_region(r) for r in sd["regions"]]
                rs = [r for r in rs if not r.startswith("район вне")]
                if len(rs) >= 2:
                    rows.append(
                        (
                            f"{rs[0]} ⇄ {rs[1]}",
                            "суша через перешеек",
                            "natural_passable" if used else "unknown",
                            "< 1 гекса",
                            "узкое место пути по суше",
                            o.short_id,
                        )
                    )
            elif c["kind"] == "pass" and len(sd["regions"]) >= 2:
                a, b = (self._ref_region(r) for r in sd["regions"][:2])
                rows.append(
                    (
                        f"{a} ⇄ {b}",
                        "суша через перевал",
                        "natural_passable" if used else "unknown",
                        "—",
                        f"высота {self.elev[int(c['hx'][0])]:.0f} м",
                        o.short_id,
                    )
                )
            elif c["kind"] == "portage":
                f = c["f"]
                vs = {o2.data["rv"]["system"]: o2.short_id for o2 in self.obj["V"]}
                a, b = (vs.get(s, f"сист.{s}") for s in f["systems"][:2])
                rows.append(
                    (
                        f"{a} ⇄ {b}",
                        "волок",
                        "hypothetical_portage",
                        f"суша {f['land_km']:.0f} км",
                        "не водная связь; сценарий",
                        o.short_id,
                    )
                )
        river_rows = []
        for o in self.obj["V"]:
            nav = o.data["nav"]
            rv = o.data["rv"]
            if rv.get("mouth_kind") != "sea":
                continue
            tgt = self.sid.get(
                self.water_zone_src(int(rv.get("mouth_target_cell", rv["mouth_cell"]))), "море"
            )
            if nav is None:
                river_rows.append(
                    (
                        1,
                        (
                            f"{tgt} → {o.short_id}",
                            "река вверх",
                            "unknown",
                            "?",
                            "нет анализа судоходства",
                            o.short_id,
                        ),
                    )
                )
                continue
            if nav["sea_km"] > 0:
                river_rows.append(
                    (
                        0,
                        (
                            f"{tgt} → {o.short_id} (вверх)",
                            "река",
                            "natural_passable",
                            f"по графу {fmt_num(nav['sea_km'], 2)} км",
                            "суда эпохи A, месяц анализа",
                            o.short_id,
                        ),
                    )
                )
            else:
                lim = (
                    f"внутренний участок {fmt_num(nav['inner_km'], 2)} км не связан с морем"
                    if nav["inner_km"] > 0
                    else "нет судоходного участка"
                )
                river_rows.append(
                    (
                        2,
                        (
                            f"{tgt} → {o.short_id} (вверх)",
                            "река",
                            "natural_blocked",
                            "—",
                            lim,
                            o.short_id,
                        ),
                    )
                )
            if nav["down_km"] > 0:
                river_rows.append(
                    (
                        1,
                        (
                            f"{o.short_id} → {tgt} (вниз)",
                            "река",
                            "natural_passable",
                            f"ещё {fmt_num(nav['down_km'], 2)} км только вниз",
                            "асимметрия: вверх не пройти",
                            o.short_id,
                        ),
                    )
                )
        river_rows.sort(key=lambda t: t[0])
        rows += [r for _k, r in river_rows[: max(4, cap // 3)]]
        if self.req.scope:
            for o in self.obj["V"]:
                if not o.data["mouth_in"] or not o.data["head_in"]:
                    rows.append(
                        (
                            f"{o.short_id} ↔ вне охвата",
                            "река",
                            "outside_scope",
                            "?",
                            "исток или устье за границей области",
                            o.short_id,
                        )
                    )
        out = []
        seen = set()
        for r in rows:
            if r[0] in seen:
                continue
            seen.add(r[0])
            out.append(list(r))
        self.rel = out[:cap]
        return self.rel

    def _potential_section(self) -> Section:
        eA, eB = self.eras["A"][1], self.eras["B"][1]
        if self.ana is None:
            return Section(
                "potential",
                "Цивилизационный потенциал",
                head=[
                    "Анализ 6.0.1 не рассчитан: индексы освоения, судоходство и узлы неизвестны "
                    "(не ноль). Рассчитайте «Цивилизационный потенциал» и повторите экспорт."
                ],
                priority=9,
            )
        lines = []
        dev_a, dev_b = self.dev("A"), self.dev("B")
        land = self.land & self.scope
        for key, dv, nm in (("A", dev_a, eA), ("B", dev_b, eB)):
            known = land & np.isfinite(dv)
            hi = known & (dv >= 60)
            s = core.area_share(known.sum() * self.A, land.sum() * self.A, hi.sum() * self.A)
            lines.append(
                f"- {key} «{nm}»: индекс ≥ 60 у {fmt_share(s['share_of_known'])} "
                f"известной суши ({fmt_num(s['qualifying_km2'], 3)} км²); покрытие "
                f"данными {fmt_share(s['coverage'])}."
            )
        R = [r for r in self.obj["R"] if r.data.get("ea") is not None]
        if R:
            ra = sorted(R, key=lambda r: (-r.data["ea"], r.short_id))
            rb = sorted(R, key=lambda r: (-r.data["eb"], r.short_id))
            lines.append(
                "- Лидеры A (по индексу района): "
                + ", ".join(f"{r.short_id} {r.data['ea']:.0f}" for r in ra[:5])
                + "."
            )
            lines.append(
                "- Лидеры B: " + ", ".join(f"{r.short_id} {r.data['eb']:.0f}" for r in rb[:5]) + "."
            )
            pos_a = {r.short_id: i for i, r in enumerate(ra)}
            moves = sorted(
                ((pos_a[r.short_id] - i, r.short_id) for i, r in enumerate(rb)), reverse=True
            )
            up = [f"{s} (место {pos_a[s] + 1} → {pos_a[s] + 1 - d})" for d, s in moves if d >= 3][
                :3
            ]
            if up:
                lines.append(
                    "- Поднимаются в B (сравнение мест, не разность индексов): "
                    + "; ".join(up)
                    + "."
                )
        o = self.origin
        if self.obj["O"]:
            cs = "; ".join(
                f"{ob.short_id} {ob.sector}, {fmt_num(ob.data['area_km2'], 2)} км², "
                f"среда {ob.data['habitat_score']:.0f}/100, ограничитель "
                f"{_LIMIT_RU.get(ob.data['limiting'], ob.data['limiting'])}"
                for ob in self.obj["O"]
            )
            lines.append(
                f"- Происхождение разумного вида: линия предков "
                f"{_LINEAGE_RU.get(o['lineage_status'], o['lineage_status'])} — экологические "
                f"кандидаты, происхождение не установлено (нет истории предков): {cs}."
            )
        else:
            lines.append("- Происхождение: кандидатов в охвате нет; история предков неизвестна.")
        return Section(
            "potential",
            "Цивилизационный потенциал (эпохи A и B)",
            head=[
                "Индекс 0–100 — сценарный потенциал освоения 6.0.1 на единой опорной шкале, не "
                "население, не вероятность; городов, дорог и государств в мире нет."
            ]
            + lines,
            priority=9,
        )

    def _features_section(self) -> Section:
        rows = [[o.short_id, o.name, o.sector, o.data["value"]] for o in self.obj["W"]]
        tail = []
        if self.ana is not None:
            hz = np.asarray(self.ana.base["habitat"]["hazards"]["joint_lower"], float)
            land = self.land & self.scope
            known = land & np.isfinite(hz)
            cov = known.sum() / max(land.sum(), 1)
            med = float(np.median(hz[known])) if known.any() else None
            layers = self.ana.base["habitat"]["hazards"]["layers"]
            names = list(layers)
            stack = np.stack([np.asarray(layers[k], float)[known] for k in names])
            top = np.bincount(stack.argmax(axis=0), minlength=len(names)) if known.any() else []
            dom = (
                ", ".join(
                    f"{_HAZ_RU.get(names[i], names[i])} {fmt_share(top[i] / known.sum())}"
                    for i in np.argsort(-np.asarray(top))[:2]
                )
                if len(top)
                else UNKNOWN
            )
            tail.append(
                f"Опасности: прокси 6.0.1 (нижняя оценка совокупной опасности, 0–1), медиана по "
                f"суше {fmt_num(med, 2)}, покрытие {fmt_share(cov)}; преобладает (доля суши, где "
                f"вид — главный): {dom}; это не оценка риска, "
                "отсутствие данных — не безопасность."
            )
        line = _subbiome_line(self.p)
        if line:
            tail.append(line)
        return Section(
            "features",
            "Особенности",
            head=[
                "Физические рекорды охвата из владельцев (значения по гексу, не по точке)"
                + (
                    "; затем выдающиеся объекты каталога чудес 6.1.3 (ранг ≤ 3 по типу, "
                    + (
                        "охват рангов — весь мир"
                        if self.wonder_scope == "world"
                        else "охват рангов — окно карты, не мир"
                    )
                    + ")."
                    if getattr(self, "wonder_scope", None)
                    else "; каталог чудес 6.1.3 для этого мира недоступен."
                )
            ],
            header=["ID", "Что", "Сектор", "Значение"],
            rows=rows,
            row_ids=[r[0] for r in rows],
            min_rows=min(2, len(rows)),
            total=self.cand_total.get("W"),
            tail=tail,
            priority=3,
        )

    # -- §6.2 summary --
    def summary_lines(self) -> list:
        out = []
        lt = self.counts.get("land_km2", 0.0)
        total = float(self.scope.sum() * self.A)
        C = self.obj["C"]
        if C:
            c = C[0]
            out.append(
                f"Суша — {fmt_share(lt / max(total, 1e-9))} охвата "
                f"({fmt_num(lt, 3)} км²), массивов {self.counts.get('landmasses', 0)}; "
                f"крупнейший {c.short_id} {c.name} — {fmt_share(c.data['share'])} суши."
            )
        bio = getattr(self.p, "biomes", None)
        if bio is not None:
            from ..biomes.registry import BIOMES

            fam = np.array([bb.family for bb in BIOMES])
            dom = np.asarray(bio.layers["dominant_land_biome"]).ravel()
            land = self.land & self.scope
            f = fam[dom[land]]
            fams, cnts = np.unique(f, return_counts=True)
            share = {str(k): c / max(f.size, 1) for k, c in zip(fams, cnts, strict=True)}
            top = sorted(share.items(), key=lambda kv: -kv[1])[:4]
            out.append(
                "Природа суши (доля площади): "
                + ", ".join(f"{_FAM_RU.get(k, k)} {fmt_share(v)}" for k, v in top)
                + "."
            )
        V = self.obj["V"]
        if V:
            v = V[0]
            big = sum(1 for o in V if o.data["rv"]["q_m3s"] > 1000)
            out.append(
                f"Крупнейшая река {v.short_id} {v.name}: Q {fmt_num(v.data['rv']['q_m3s'], 3)}"
                f" м³/с; рек с Q > 1000 м³/с среди показанных: {big}."
            )
        R = self.obj["R"]
        if R and R[0].data.get("crop") is not None:
            r = max(R, key=lambda r: r.data["crop"] or 0)
            tot = sum(r.data["crop"] or 0 for r in R)
            out.append(
                f"Пахотнопригодно (индекс 6.0.1) в показанных районах ~{fmt_num(tot, 2)} км²; "
                f"больше всего в {r.short_id} ({fmt_num(r.data['crop'], 2)} км²)."
            )
        if self.counts.get("mineral_districts"):
            gc = self.counts.get("mineral_groups", {})
            out.append(
                f"Минеральных районов {self.counts['mineral_districts']} (систем "
                f"{self.counts.get('mineral_systems', 0)}, в море "
                f"{self.counts.get('mineral_sea_systems', 0)}); топливо в {gc.get('fuels', 0)},"
                f" металлы в {gc.get('ferrous', 0) + gc.get('base_metals', 0)} районах."
            )
        G = self.obj["G"]
        if G:
            kinds = {}
            for g in G:
                kinds[g.group] = kinds.get(g.group, 0) + 1
            crit = [g for g in G if g.data.get("crit") is not None and g.group != "mouth"]
            s = ", ".join(f"{GATEWAY_RU.get(k, k)} {v}" for k, v in sorted(kinds.items()))
            line = f"Узлы в таблице: {s}."
            if crit:
                g = max(crit, key=lambda g: g.data["crit"])
                line += f" Наиболее критичный по графу — {g.short_id} ({g.name}, {g.sector})."
            out.append(line)
        if self.ana is not None and R:
            ra = max(R, key=lambda r: r.data["ea"] or -1)
            rb = max(R, key=lambda r: r.data["eb"] or -1)
            out.append(
                f"Лидер эпохи A — {ra.short_id}, эпохи B — {rb.short_id} (ранг по индексу "
                "района; веса эпох разные)."
            )
            ex = [
                r
                for r in R
                if r.data.get("eb") is not None
                and r.data.get("ea") is not None
                and r.data["eb"] >= 50
                and r.data["ea"] < 35
            ]
            if ex:
                r = ex[0]
                out.append(
                    f"Исключение: {r.short_id} — слабый в A ({r.data['ea']:.0f}), "
                    f"сильный в B ({r.data['eb']:.0f}): сырьё и энергия важнее пищевой базы."
                )
        miss = [k for k, (st, _n) in self.snap["inputs"].items() if st in ("missing", "stale")]
        if miss:
            out.append("Пробелы данных: " + ", ".join(miss) + " (см. «Охват и качество»).")
        return out[:12]

    def meta(self, skind, stitle, bbox) -> dict:
        b = self.p.geometry.viewport_bounds
        lat = None
        L = self.p.hydro.layers
        if "latitude_deg" in L:
            la = np.asarray(L["latitude_deg"], float)
            lat = (
                float(np.nanmin(la)),
                float(np.nanmax(la)),
                float(la[0].mean()),
                float(la[-1].mean()),
            )
        from .. import version

        total = float(self.scope.sum() * self.A)
        land = float((self.land & self.scope).sum() * self.A)
        ocean = float((self.ocean & self.scope).sum() * self.A)
        ice = None
        bio = getattr(self.p, "biomes", None)
        if bio is not None:
            from ..biomes.registry import BIOMES

            fam = np.array([bb.family for bb in BIOMES])
            dom = np.asarray(bio.layers["dominant_land_biome"]).ravel()
            ice = float(((fam[dom] == "ice") & self.land & self.scope).sum() * self.A)
        return {
            "world_id": str(getattr(self.p, "world_id", "")),
            "generator": version.GENERATOR_VERSION,
            "product": version.PRODUCT_VERSION,
            "seed": self.p.config.seed if self.req.include_seed else None,
            "grid": (self.lay.width, self.lay.height),
            "spacing_km": float(self.lay.spacing_km),
            "hex_area_km2": self.A,
            "extent_km": (b.xmin, b.ymin, b.xmax, b.ymax),
            "map_bbox_km": bbox,
            "scope_kind": skind,
            "scope_title": stitle,
            "area_km2": total,
            "land_km2": land,
            "ocean_km2": ocean,
            "ice_km2": ice,
            "lat": lat,
            "geometry_mode": getattr(self.p.geometry, "mode", ""),
        }


# -- module helpers ------------------------------------------------------------------------------

_TERRAIN_RU = {
    "plain": "равнина",
    "basin_floor": "дно котловины",
    "mountains": "горы",
    "foothills": "предгорья",
    "hills": "холмы",
    "valley_floor": "дно долин",
    "plateau": "плато",
    "unknown": "?",
}
_MOIST_RU = {
    "arid": "аридно",
    "hyperarid": "гипераридно",
    "semiarid": "полуаридно",
    "subhumid": "полувлажно",
    "humid": "влажно",
    "perhumid": "очень влажно",
}
_FAM_RU = {
    "special": "особые",
    "barren": "безжизненные",
    "forest_tropical": "тропические леса",
    "forest_subtropical": "субтропические леса",
    "woodland": "редколесья",
    "forest_temperate": "умеренные леса",
    "forest_boreal": "тайга",
    "savanna": "саванны",
    "mountain": "горные",
    "polar": "полярные",
    "freshwater": "пресные воды",
    "marine": "море",
    "desert": "пустыни",
    "ice": "лёд",
    "forest": "леса",
    "grassland": "травяные",
    "tundra": "тундра",
    "wetland": "болота",
    "shrubland": "кустарники",
}
_ROLE_RU = {
    "fish_lake_centre": "рыбно-озёрный центр",
    "oasis_artery": "оазисная артерия",
    "sea_outlet": "выход к морю",
    "seasonally_isolated": "сезонно изолирован",
    "shallow_braided": "мелкий, разветвлённый",
    "mineral_corridor": "минеральный коридор",
    "agrarian_valley": "аграрная долина",
    "inland_transport": "внутренний путь",
    "energy_cascade": "энергокаскад",
    "water_barrier": "водный рубеж",
    "maritime_gateway": "выход к морю",
    "oasis_lifeline": "жизнь оазиса",
}
_MOUTH_RU = {
    "delta": "дельта",
    "estuary": "эстуарий",
    "simple": "простое устье",
    "lake": "в озеро",
    "terminal_fan": "конус выноса",
}
_MORPH_RU = {
    "vein": "жила",
    "vein_network": "жильная сеть",
    "stockwork": "штокверк",
    "reservoir": "залежь флюида",
    "placer": "россыпь",
    "seam": "пласт",
    "tabular": "пластовое тело",
    "mantle_pipe": "трубка",
    "lens": "линза",
    "brine": "рассол",
    "nodule_field": "конкреции",
    "dome": "купол",
}
_HAZ_RU = {
    "flood": "паводки",
    "drought": "засуха",
    "cold": "холод",
    "heat": "жара",
    "landslide": "оползни",
    "volcanic": "вулканизм",
    "storm": "штормы",
    "surge": "нагоны",
    "wildfire": "пожары",
    "permafrost": "мерзлота",
    "salinity": "засоление",
    "avalanche": "лавины",
}
_LINEAGE_RU = {"unknown": "неизвестна", "absent": "отсутствует", "known": "задана"}
_LIMIT_RU = {"forage_water": "вода и корм", "area_support": "площадь", "shelter_mosaic": "укрытия"}


def _subbiome_line(project) -> str | None:
    """TZ 6.1.5 §11: one protected line - polar barrens vs grounded ice and the largest
    cold / geothermal sub-types (no patches, no per-hex rows)."""
    if getattr(project, "biomes", None) is None:
        return None
    try:
        from ..subbiomes import registry as SR
        from ..subbiomes.catalog import build
        from ..subbiomes.classify import REALM_CODE

        cat = build(project)
    except Exception:  # noqa: BLE001 - the atlas never fails on a derived summary
        return None
    s = cat["summary"]
    U = cat["unit"]
    w = np.asarray(project.biomes.units["unit_weight_hex"], float)
    A = float(project.layout.hex_area_km2)
    ice_km2 = float(w[U["realm"] == REALM_CODE["grounded_ice"]].sum()) * A
    names = {t["id"]: t["name_ru"] for t in SR.types()}
    top = sorted(
        ((v["actual_area_km2"] or 0.0, t) for t, v in s["types"].items() if v["actual_hexes"]),
        reverse=True,
    )[:4]
    geo = sum(
        v["actual_hexes"]
        for t, v in s["types"].items()
        if t.startswith("GEO_") and v["actual_hexes"]
    )
    tops = "; ".join(f"{names[t]} {fmt_num(a)} км²" for a, t in top) or "нет"
    sub_share = fmt_share(s["polar_barren_with_subtype_share"])
    return (
        f"Холодные пустыни и лёд (6.1.5, производные подтипы): полярные пустоши "
        f"{fmt_num(s['polar_barren_area_km2'])} км² (с подтипом {sub_share}), "
        f"лёд на суше {fmt_num(ice_km2)} км²; крупнейшие подтипы: {tops}; гексов с "
        f"геотермальными местообитаниями {geo}; нет моделей для: "
        f"{', '.join(s['blocked_inputs'][:4])}."
    )  # fmt: skip


def _owner_labels():
    """Russian labels of the owners themselves (rivers, mouths, terrain) where they exist."""
    from ..civ.rivers import ROLE_RU
    from ..hydrography.model import MOUTH_RU
    from ..landscape.atlas import TOKEN_RU

    for k, v in ROLE_RU.items():
        _ROLE_RU.setdefault(k, v)
    _MOUTH_RU.update(MOUTH_RU)
    _TERRAIN_RU.update(TOKEN_RU["terrain"])


_MORPH_RU.update(
    {
        "disseminated": "вкрапленность",
        "stratabound": "стратиформное тело",
        "replacement": "метасоматическое тело",
        "breccia": "брекчия",
        "pod": "линза",
        "laterite": "латерит",
        "paleoplacer": "древняя россыпь",
        "quarry_unit": "карьерный пласт",
        "nodules": "конкреции",
        "crust": "корка",
        "cavity_fill": "выполнение полостей",
    }
)


def _short_com(cat, k) -> str:
    c = cat.commodities.get(k)
    return c.label_ru if c is not None else k


def _fmt_amount(v, unit: str) -> str:
    """Contained amount in its own unit (kg shown as tonnes, m³ as м³, ct as кар)."""
    if unit == "kg":
        return fmt_mass_t(float(v) / 1000.0)
    if unit == "t":
        return fmt_mass_t(v)
    u = {"m3": "м³", "ct": "кар", "m3_per_day": "м³/сут"}.get(unit, unit)
    v = float(v)
    for div, pre in ((1e9, "млрд "), (1e6, "млн "), (1e3, "тыс. ")):
        if abs(v) >= div:
            return fmt_num(v / div, 2, pre + u)
    return fmt_num(v, 2, u)


def _group_weight(cat, com) -> float:
    """Ordering weight of commodities inside a district: metals and fuels before bulk."""
    c = cat.commodities.get(com)
    g = GROUP_OF_CATEGORY.get(c.category) if c is not None else None
    return {
        "critical": 1e6,
        "precious": 1e5,
        "base_metals": 1e3,
        "ferrous": 10.0,
        "fuels": 1.0,
        "chem_agro": 1.0,
        "gems": 1e3,
    }.get(g, 1e-3)


def _central_hex(hx, cx, cy) -> int:
    """The member hex nearest the centroid (a label point inside the footprint)."""
    hx = np.asarray(hx)
    mx, my = cx[hx].mean(), cy[hx].mean()
    return int(hx[np.argmin((cx[hx] - mx) ** 2 + (cy[hx] - my) ** 2)])


def _centroid(systems) -> tuple:
    x = float(np.mean([s["x_m"] for s in systems])) / 1000.0
    y = float(np.mean([s["y_m"] for s in systems])) / 1000.0
    return x, y


def _hex_xy(ctx, h) -> tuple:
    return float(ctx.cx[int(h)]), float(ctx.cy[int(h)])


def _dist(x0, y0, x1, y1) -> str:
    return f"≥ {math.hypot(x1 - x0, y1 - y0):,.0f} км (прямая)".replace(",", " ")


def _straight(ctx, a_src, b_src) -> str:
    oa = next((o for o in ctx.obj["S"] if o.source_id == a_src), None)
    ob = next((o for o in ctx.obj["S"] if o.source_id == b_src), None)
    if oa is None or ob is None:
        return UNKNOWN
    return _dist(oa.x_km, oa.y_km, ob.x_km, ob.y_km)


def _river_title(hg, rv) -> str:
    from ..names import ru

    nm = rv.get("name")
    return f"р. {ru(nm)}" if nm else f"река {rv['id']}"


def _river_mid(hg, rv, cx, cy):
    try:
        cells = hg.reach_cells_of(int(rv["trunk"][len(rv["trunk"]) // 2]))
        h = int(np.asarray(cells)[len(cells) // 2])
        return float(cx[h]), float(cy[h])
    except Exception:  # noqa: BLE001
        h = int(rv["mouth_cell"])
        return float(cx[h]), float(cy[h])


def _neighbours(lay) -> np.ndarray:
    """(n, 6) neighbour indices of every hex (-1 outside), flat-top odd-q."""
    w, h = lay.width, lay.height
    col, row = np.meshgrid(np.arange(w), np.arange(h))
    col, row = col.ravel(), row.ravel()
    odd = (col % 2) == 1
    out = np.full((w * h, 6), -1, dtype=np.int64)
    dirs_even = ((1, -1), (1, 0), (0, 1), (-1, 0), (-1, -1), (0, -1))
    dirs_odd = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (0, -1))
    for k in range(6):
        dc = np.where(odd, dirs_odd[k][0], dirs_even[k][0])
        dr = np.where(odd, dirs_odd[k][1], dirs_even[k][1])
        c2, r2 = col + dc, row + dr
        ok = (c2 >= 0) & (c2 < w) & (r2 >= 0) & (r2 < h)
        out[ok, k] = r2[ok] * w + c2[ok]
    return out


def _connected_navigation(ana, hg, r) -> dict:
    """Per river system: km of the two-way navigable network connected to the sea (one
    connected component per system, not a sum of isolated reaches; A25) and km passable
    only downstream (A26)."""
    links = ana.topo.links
    lon = r["longitudinal"]
    sys_of = np.asarray(hg.system_of_cell).ravel()
    sl = sys_of[np.asarray(links.src)]
    comp = np.asarray(lon["component_of_link"])
    sea = set(lon["components_with_sea"])
    ckm = np.asarray(lon["component_km"])
    down = np.asarray(lon["down_only"])
    L = np.asarray(links.length_m, float) / 1000.0
    out: dict = {}
    for s in np.unique(sl[sl >= 0]).tolist():
        m = sl == s
        cs = {int(c) for c in comp[m] if c >= 0 and int(c) in sea}
        sea_km = float(max((ckm[c] for c in cs), default=0.0))
        inner = {int(c) for c in comp[m] if c >= 0}
        inner_km = float(max((ckm[c] for c in inner), default=0.0))
        out[int(s)] = {"sea_km": sea_km, "inner_km": inner_km, "down_km": float(L[m & down].sum())}
    return out
