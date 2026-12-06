"""Read-only detection of natural features from the owners of a finished world (TZ 6.1.3
§3). Every detector names the owner field it reads; a missing field makes the type
``unknown`` (never «none found»), a field that only shows the conditions makes it
``potential`` (never actual). Nothing is written to the project."""

from __future__ import annotations

import hashlib

import numpy as np

from . import geom

# statuses of a feature (TZ §2: actual / generated_local / potential / unknown / n/a)
ACTUAL, COARSE, POTENTIAL, LOCAL = "actual", "coarse_indicator", "potential", "generated_local"


def fid(type_id: str, *parts) -> str:
    return "NF-" + hashlib.sha256("|".join([type_id, *map(str, parts)]).encode()).hexdigest()[:12]


class World:
    """Flat read-only views of the owner fields the detectors use."""

    def __init__(self, project):
        self.p = project
        lay = project.layout
        self.w, self.h = lay.width, lay.height
        self.n = self.w * self.h
        self.A = float(lay.hex_area_km2)
        self.spacing = float(lay.spacing_km)
        cx, cy = lay.centers()
        self.cx, self.cy = np.asarray(cx, float).ravel(), np.asarray(cy, float).ravel()
        L = project.hydro.layers
        self.z = np.asarray(L["elevation_m"], float).ravel()
        self.land = np.asarray(L["land_mask"], bool).ravel()
        self.ocean = np.asarray(L.get("ocean_mask", ~L["land_mask"]), bool).ravel()
        self.lake_id = np.asarray(L["lake_id"]).ravel()
        self.nb = geom.neighbours(self.w, self.h)
        self.missing: set = set()

    def get(self, name):
        """A layer from whichever owner holds it (flat), or None."""
        for o in (
            "hydro",
            "terrain",
            "topo",
            "earth",
            "biomes",
            "volcanism",
            "hist",
            "env",
            "biosphere",
        ):
            v = getattr(self.p, o, None)
            L = getattr(v, "layers", None) if v is not None else None
            if L is not None and name in L:
                a = np.asarray(L[name])
                if a.size == self.n:
                    return a.ravel()
        self.missing.add(name)
        return None

    def anchor(self, hexes, weight=None):
        hexes = np.asarray(hexes)
        if weight is not None:
            h = int(hexes[int(np.nanargmax(weight))])
        else:
            mx, my = self.cx[hexes].mean(), self.cy[hexes].mean()
            h = int(hexes[np.argmin((self.cx[hexes] - mx) ** 2 + (self.cy[hexes] - my) ** 2)])
        return h

    def bbox(self, hexes):
        hexes = np.asarray(hexes)
        r = self.spacing / 2
        return (
            float(self.cx[hexes].min() - r),
            float(self.cy[hexes].min() - r),
            float(self.cx[hexes].max() + r),
            float(self.cy[hexes].max() + r),
        )


def feature(
    world,
    type_id,
    hexes,
    metrics,
    units,
    *,
    status=ACTUAL,
    sources=(),
    evidence=(),
    missing=(),
    name=None,
    anchor=None,
    support="polygon",
    parent=None,
    tags=(),
    key=None,
    quality="model",
):
    hexes = np.asarray(hexes, dtype=np.int64).ravel()
    h = int(anchor) if anchor is not None else world.anchor(hexes)
    return {
        "id": fid(type_id, key if key is not None else f"{int(hexes.min())}:{hexes.size}"),
        "type": type_id,
        "status": status,
        "support": support,
        "hexes": hexes,
        "hex": h,
        "x_km": float(world.cx[h]),
        "y_km": float(world.cy[h]),
        "bbox_km": world.bbox(hexes),
        "metrics": {
            k: (None if v is None or (isinstance(v, float) and not np.isfinite(v)) else float(v))
            for k, v in metrics.items()
        },
        "units": dict(units),
        "sources": [str(s) for s in sources],
        "evidence": list(evidence),
        "missing": list(missing),
        "name": name,
        "parent": parent,
        "tags": list(tags),
        "quality": quality,
    }


# -- relief ----------------------------------------------------------------------------------


def summit_peaks(world, min_prominence_m: float = 300.0):
    """Summits of the land surface with prominence, isolation and the subhex maximum."""
    z = world.z
    land = world.land
    peaks, prom, col = geom.prominence(z, land, world.nb)
    # unbounded peaks (highest of a land component): prominence above the sea-level datum
    # (the island convention), recorded with the policy
    unbounded = ~np.isfinite(prom)
    prom = np.where(unbounded, np.maximum(z[peaks], 0.0), prom)
    keep = prom >= min_prominence_m
    peaks, prom, col, unbounded = peaks[keep], prom[keep], col[keep], unbounded[keep]
    iso = geom.isolation_km(z, world.cx, world.cy, land, peaks)
    # subhex maximum of the 4.7 terrain units of the summit hex, where known
    zmax = np.full(peaks.size, np.nan)
    topo = getattr(world.p, "topo", None)
    units = getattr(topo, "units", None) if topo is not None else None
    if isinstance(units, dict) and "unit_hex" in units and "z_surface_m" in units:
        uh = np.asarray(units["unit_hex"]).ravel()
        uz = np.asarray(units["z_surface_m"], float).ravel()
        best = np.full(world.n, -np.inf)
        np.maximum.at(best, uh, uz)
        # the units describe the relief inside the hex at the time of stage 4.7; later
        # stages move the hex surface (TG2-17: a label of 7206 m on a hex whose mean is
        # 7259 m). The summit is the final hex mean plus the units' rise above their mean.
        cnt = np.bincount(uh, minlength=world.n)
        mean = np.bincount(uh, weights=uz, minlength=world.n) / np.maximum(cnt, 1)
        rise = np.maximum(best[peaks] - mean[peaks], 0.0)
        zmax = np.where(np.isfinite(best[peaks]), world.z[peaks] + rise, np.nan)
    return peaks, prom, col, unbounded, iso, zmax


def detect_relief(world, out, status):
    peaks, prom, col, unbounded, iso, zmax = summit_peaks(world)
    for i, p in enumerate(peaks.tolist()):
        tags = ["island_or_landmass_high_point"] if unbounded[i] else []
        out.append(
            feature(
                world,
                "summit",
                [p],
                {
                    "elevation_m": zmax[i] if np.isfinite(zmax[i]) else world.z[p],
                    "hex_mean_elevation_m": world.z[p],
                    "prominence_m": prom[i],
                    "isolation_km": iso[i],
                },
                {
                    "elevation_m": "м",
                    "hex_mean_elevation_m": "м",
                    "prominence_m": "м",
                    "isolation_km": "км",
                },
                support="point",
                key=f"peak:{p}",
                sources=[f"hex:{p}"] + ([f"col:{int(col[i])}"] if col[i] >= 0 else []),
                evidence=[
                    "локальный максимум DEM; выраженность — union-find по соседству N6"
                    + (
                        "; высота — максимум единиц рельефа 4.7"
                        if np.isfinite(zmax[i])
                        else "; высота — средняя по гексу"
                    )
                ],
                tags=tags,
            )
        )
    status["summit"] = ("detected", len(peaks), "вершины с выраженностью ≥ 300 м [К]")
    # mountain massifs: the mountain systems of the history plan
    hist = getattr(world.p, "hist", None)
    systems = list(((getattr(hist, "plan", None) or {}).get("systems")) or [])
    msid = world.get("mountain_system_id")
    if systems and msid is not None:
        grp = {}
        for i, s in enumerate(msid.tolist()):
            if s >= 0:
                grp.setdefault(int(s), []).append(i)
        for s in systems:
            hx = grp.get(int(s["id"]))
            if not hx:
                continue
            hx = np.array(hx)
            out.append(
                feature(
                    world,
                    "mountain_massif",
                    hx,
                    {
                        "area_km2": hx.size * world.A,
                        "max_elevation_m": float(np.nanmax(world.z[hx])),
                        "length_km": float(s.get("length_km") or np.nan),
                    },
                    {"area_km2": "км²", "max_elevation_m": "м", "length_km": "км"},
                    key=f"msys:{s['id']}",
                    sources=[f"mountain_system:{s['id']}"],
                    anchor=world.anchor(hx, world.z[hx]),
                    tags=[str(s.get("kind", ""))],
                    evidence=["горная система плана истории 3.0"],
                )
            )
        status["mountain_massif"] = ("detected", len(systems), "горные системы плана")
    else:
        status["mountain_massif"] = ("unknown", 0, "нет плана горных систем")
    # high plateaus: high, gentle, connected land
    slope = world.get("slope_m_per_km")
    if slope is not None:
        m = world.land & (world.z >= 1000.0) & (slope < 8.0)
        lab = geom.components(m, world.nb)
        k = 0
        for hx in geom.groups(lab):
            if hx.size < 6:
                continue
            k += 1
            out.append(
                feature(
                    world,
                    "plateau",
                    hx,
                    {"area_km2": hx.size * world.A, "mean_elevation_m": float(world.z[hx].mean())},
                    {"area_km2": "км²", "mean_elevation_m": "м"},
                    evidence=["суша выше 1000 м с уклоном < 8 м/км, ≥ 6 гексов [К]"],
                )
            )
        status["plateau"] = ("detected" if k else "none_found", k, "по DEM и уклону")
    else:
        status["plateau"] = ("unknown", 0, "нет уклона")
    # dry land below sea level, not connected to the ocean (W21)
    m = world.land & (world.z < 0.0) & ~world.ocean & (world.lake_id < 0)
    lab = geom.components(m, world.nb)
    k = 0
    for hx in geom.groups(lab):
        k += 1
        out.append(
            feature(
                world,
                "below_sea_basin",
                hx,
                {"min_elevation_m": float(world.z[hx].min()), "area_km2": hx.size * world.A},
                {"min_elevation_m": "м", "area_km2": "км²"},
                anchor=world.anchor(hx, -world.z[hx]),
                evidence=["суша ниже уровня моря без связи с океаном"],
            )
        )
    status["below_sea_basin"] = ("detected" if k else "none_found", k, "по DEM и маске океана")


# -- water -----------------------------------------------------------------------------------


def detect_water(world, out, status):
    from ..hydrography.model import get_hydrography

    hg = get_hydrography(world.p)
    if hg is None:
        for t in ("river_system", "delta", "lake"):
            status[t] = ("unknown", 0, "нет гидрографии")
        return
    k = 0
    for r in hg.rivers:
        if r.get("parent", -1) != -1 or not r.get("name") or (r.get("size_class") or 0) < 4:
            continue
        cells = np.unique(
            np.concatenate([np.asarray(hg.reach_cells_of(int(t))) for t in r["trunk"]])
        )
        k += 1
        out.append(
            feature(
                world,
                "river_system",
                cells,
                {
                    "mainstem_length_km": r["length_m"] / 1000.0,
                    "mean_discharge_m3_s": r["q_m3s"],
                    "basin_area_km2": r["area_km2"],
                },
                {
                    "mainstem_length_km": "км",
                    "mean_discharge_m3_s": "м³/с",
                    "basin_area_km2": "км²",
                },
                support="line",
                key=f"river:{r['key']}",
                sources=[f"river:{r['key']}", f"system:{r['system']}"],
                name=hg.display_name(r["id"]),
                anchor=int(r["mouth_cell"]),
                evidence=["главная река системы 6.1.2; длина — главное русло"],
            )
        )
        d = r.get("delta") or {}
        br = d.get("branches") or []
        if len(br) >= 2:
            dc = np.unique(np.concatenate([np.asarray(b["cells"]) for b in br]))
            q = sum(float(b.get("q_m3s") or 0.0) for b in br)
            out.append(
                feature(
                    world,
                    "delta",
                    dc,
                    {
                        "area_km2": d.get("union_area_km2"),
                        "branch_count": len(br) + 1,
                        "apex_discharge_m3_s": d.get("q_apex_m3s"),
                    },
                    {"area_km2": "км²", "branch_count": "", "apex_discharge_m3_s": "м³/с"},
                    key=f"delta:{r['key']}",
                    sources=[f"river:{r['key']}"],
                    anchor=int(d.get("apex_cell", r["mouth_cell"])),
                    parent=fid("river_system", f"river:{r['key']}"),
                    evidence=[
                        f"сеть рукавов 6.1.2 ({len(br) + 1}); рукава {q:,.0f} м³/с не "
                        "прибавляются к стволу".replace(",", " ")
                    ],
                )
            )
    status["river_system"] = ("detected" if k else "none_found", k, "главные реки 6.1.2")
    status["delta"] = ("detected", sum(1 for f in out if f["type"] == "delta"), "рукава 6.1.2")
    k = 0
    lakes = getattr(world.p.hydro, "lakes", None) or []
    for lk in lakes:
        cells = np.nonzero(world.lake_id == lk["id"])[0]
        if cells.size == 0:
            continue
        k += 1
        closed = bool(lk.get("closed"))
        out.append(
            feature(
                world,
                "lake",
                cells,
                {
                    "area_km2": lk["area_km2"],
                    "max_depth_m": lk.get("max_depth_m"),
                    "surface_elevation_m": lk.get("level_m"),
                    "volume_km3": None,
                },
                {
                    "area_km2": "км²",
                    "max_depth_m": "м",
                    "surface_elevation_m": "м",
                    "volume_km3": "км³",
                },
                key=f"lake:{lk['id']}",
                sources=[f"lake:{lk['id']}"],
                tags=["endorheic"] if closed else [],
                evidence=["озеро гидрологии; объём — нет поля глубин"],
            )
        )
        if closed:
            out.append(
                feature(
                    world,
                    "saline_lake",
                    cells,
                    {"area_km2": lk["area_km2"], "salinity_g_kg": None},
                    {"area_km2": "км²", "salinity_g_kg": "г/кг"},
                    status=POTENTIAL,
                    key=f"saline:{lk['id']}",
                    sources=[f"lake:{lk['id']}"],
                    missing=["salinity_model"],
                    evidence=["бессточное озеро: солёность вероятна, но не смоделирована"],
                )
            )
    status["lake"] = ("detected" if k else "none_found", k, "озёра гидрологии")
    status["saline_lake"] = ("potential", 0, "нет модели солёности")
    # salt pans: salt cover in land hexes outside the ocean
    salt = world.get("cover_salt")
    if salt is not None:
        m = world.land & (salt > 0.3)
        n0 = len(out)
        for hx in geom.groups(geom.components(m, world.nb)):
            out.append(
                feature(
                    world,
                    "salt_pan",
                    hx,
                    {"area_km2": hx.size * world.A, "seasonal_water_fraction": None},
                    {"area_km2": "км²", "seasonal_water_fraction": ""},
                    evidence=["соляной покров 5.0 на суше (доля > 0,3)"],
                )
            )
        status["salt_pan"] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "соляной покров 5.0",
        )
    else:
        status["salt_pan"] = ("unknown", 0, "нет соляного покрова")


# -- ice ---------------------------------------------------------------------------------------


def detect_ice(world, out, status):
    form = world.get("ice_form")
    thick = world.get("ice_thickness_m")
    if form is None:
        for t in ("glacier", "ice_sheet"):
            status[t] = ("unknown", 0, "нет поля форм льда")
    else:
        for t, codes in (("glacier", (1,)), ("ice_sheet", (2, 3))):
            m = np.isin(form, codes) & ~world.ocean
            n0 = len(out)
            for hx in geom.groups(geom.components(m, world.nb)):
                th = None if thick is None else float(np.nanmax(thick[hx]))
                out.append(
                    feature(
                        world,
                        t,
                        hx,
                        {
                            "area_km2": hx.size * world.A,
                            "max_thickness_m": th,
                            "volume_km3": None
                            if thick is None
                            else float(np.nansum(thick[hx]) * world.A / 1000.0),
                        },
                        {"area_km2": "км²", "max_thickness_m": "м", "volume_km3": "км³"},
                        evidence=["лёд на суше (форма льда 5.0, толщина)"],
                        tags=["grounded"],
                    )
                )
            status[t] = (
                "detected" if len(out) > n0 else "none_found",
                len(out) - n0,
                "лёд на грунте",
            )
    shelf = world.get("shelf_thickness_m")
    if shelf is None:
        status["ice_shelf"] = ("unknown", 0, "нет шельфовых ледников 5.3")
    else:
        m = shelf > 0
        n0 = len(out)
        for hx in geom.groups(geom.components(m, world.nb)):
            out.append(
                feature(
                    world,
                    "ice_shelf",
                    hx,
                    {"area_km2": hx.size * world.A},
                    {"area_km2": "км²"},
                    evidence=["плавучий лёд 5.3"],
                    tags=["floating"],
                )
            )
        status["ice_shelf"] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "шельфовые ледники 5.3",
        )


# -- sea floor ---------------------------------------------------------------------------------


def detect_marine(world, out, status):
    depth = -np.minimum(world.z, 0.0)
    ax = world.get("trench_axis_mask")
    if ax is None:
        status["trench"] = ("unknown", 0, "нет осей желобов")
    else:
        n0 = len(out)
        for hx in geom.groups(geom.components(ax.astype(bool) & world.ocean, world.nb)):
            if hx.size < 3:
                continue
            out.append(
                feature(
                    world,
                    "trench",
                    hx,
                    {"max_depth_m": float(depth[hx].max()), "length_km": hx.size * world.spacing},
                    {"max_depth_m": "м", "length_km": "км"},
                    support="line",
                    anchor=world.anchor(hx, depth[hx]),
                    evidence=["связная ось желоба 4.6, глубина ниже уровня моря"],
                    tags=["underwater"],
                )
            )
        status["trench"] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "оси желобов 4.6",
        )
    st = world.get("seamount_type")
    field = world.get("seamount_field_m")
    if st is None:
        status["seamount"] = ("unknown", 0, "нет поля подводных гор")
    else:
        n0 = len(out)
        for hx in geom.groups(geom.components(np.isin(st, (1, 2)) & world.ocean, world.nb)):
            top = int(hx[np.argmin(depth[hx])])
            rel = None if field is None else float(np.nanmax(field[hx]))
            out.append(
                feature(
                    world,
                    "seamount",
                    hx,
                    {"relative_height_m": rel, "summit_depth_m": float(depth[top])},
                    {"relative_height_m": "м", "summit_depth_m": "м"},
                    anchor=top,
                    tags=["underwater"],
                    evidence=["подводные горы и гайоты 4.6"],
                )
            )
        status["seamount"] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "подводные горы 4.6",
        )
    cm = world.get("submarine_canyon_mask")
    cd = world.get("canyon_depth_m")
    if cm is None:
        status["submarine_canyon"] = ("unknown", 0, "нет подводных каньонов")
    else:
        n0 = len(out)
        for hx in geom.groups(geom.components(cm.astype(bool), world.nb)):
            out.append(
                feature(
                    world,
                    "submarine_canyon",
                    hx,
                    {
                        "depth_m": None if cd is None else float(np.nanmax(cd[hx])),
                        "length_km": hx.size * world.spacing,
                    },
                    {"depth_m": "м", "length_km": "км"},
                    support="line",
                    tags=["underwater"],
                    evidence=["подводные каньоны 4.6"],
                )
            )
        status["submarine_canyon"] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "подводные каньоны 4.6",
        )


# -- volcanoes and heat --------------------------------------------------------------------------


def detect_volcanic(world, out, status):
    v = getattr(world.p, "volcanism", None)
    if v is None:
        for t in ("volcanic_cone", "caldera", "lava_lake", "geothermal_field", "vent_field"):
            status[t] = ("unknown", 0, "нет вулканизма 5.1")
        return
    k = {"volcanic_cone": 0, "caldera": 0, "lava_lake": 0}
    for s in v.systems:
        if s.get("hex_flat") is None or not s.get("in_window", True):
            continue  # outside the window: not on this map
        h = int(s["hex_flat"])
        if not 0 <= h < world.n:
            continue
        base = float(world.z[h])
        summit = float(s.get("summit_m") or base)
        sid = s["volcano_id"]
        status_v = s.get("magmatic_status", "")
        tags = [str(s.get("edifice_type")), str(status_v)]
        if world.ocean[h] and summit < 0:
            tags.append("underwater")
        is_caldera = s.get("edifice_type") == "caldera_complex"
        t = "caldera" if is_caldera else "volcanic_cone"
        k[t] += 1
        out.append(
            feature(
                world,
                t,
                [h],
                {
                    "elevation_m": summit,
                    "relative_height_m": None,
                    "diameter_km": 2.0 * float(s.get("radius_km") or np.nan)
                    if is_caldera
                    else None,
                    "depth_m": None,
                },
                {"elevation_m": "м", "relative_height_m": "м", "diameter_km": "км", "depth_m": "м"},
                support="point",
                key=f"volcano:{sid}",
                sources=[f"volcano:{sid}"],
                tags=tags,
                evidence=[f"вулканическая система 5.1: {s.get('edifice_type')}, {status_v}"],
            )
        )
        if s.get("lava_lake_state") in ("persistent_open_vent", "crusted", "transient"):
            k["lava_lake"] += 1
            out.append(
                feature(
                    world,
                    "lava_lake",
                    [h],
                    {"area_km2": None, "activity": None},
                    {"area_km2": "км²", "activity": ""},
                    support="point",
                    key=f"lavalake:{sid}",
                    sources=[f"volcano:{sid}"],
                    parent=fid(t, f"volcano:{sid}"),
                    tags=[s["lava_lake_state"]],
                    evidence=[f"лавовое озеро 5.1: {s['lava_lake_state']}"],
                )
            )
    for t, c in k.items():
        status[t] = ("detected" if c else "none_found", c, "системы 5.1")
    hk = world.get("hydrothermal_kind")
    if hk is None:
        status["geothermal_field"] = status["vent_field"] = ("unknown", 0, "нет гидротерм")
        return
    for t, codes, realm in (
        ("geothermal_field", (5,), world.land),
        ("vent_field", (1, 2, 3), world.ocean),
    ):
        n0 = len(out)
        for hx in geom.groups(geom.components(np.isin(hk, codes) & realm, world.nb)):
            out.append(
                feature(
                    world,
                    t,
                    hx,
                    {"area_km2": hx.size * world.A, "site_count": hx.size},
                    {"area_km2": "км²", "site_count": "гексов"},
                    tags=["underwater"] if t == "vent_field" else [],
                    evidence=["гидротермальные проявления 5.1"],
                )
            )
        status[t] = ("detected" if len(out) > n0 else "none_found", len(out) - n0, "5.1")


# -- surface, coast, bio -------------------------------------------------------------------------


def detect_surface(world, out, status):
    dune = world.get("dune_type")
    sand = world.get("sand_thickness_m")
    if dune is None:
        status["quartz_erg"] = ("unknown", 0, "нет поля дюн 5.3")
    else:
        n0 = len(out)
        for hx in geom.groups(geom.components(np.isin(dune, (1, 2, 3, 4)) & world.land, world.nb)):
            if hx.size < 8:
                continue
            out.append(
                feature(
                    world,
                    "quartz_erg",
                    hx,
                    {
                        "area_km2": hx.size * world.A,
                        "dune_height_m": None,
                        "sand_thickness_m": None if sand is None else float(np.nanmax(sand[hx])),
                    },
                    {"area_km2": "км²", "dune_height_m": "м", "sand_thickness_m": "м"},
                    evidence=["дюнное поле 5.3 (≥ 8 гексов); высота дюн не моделируется"],
                )
            )
        status["quartz_erg"] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "дюны 5.3",
        )
    bio = getattr(world.p, "biomes", None)
    if bio is not None and "dominant_land_biome" in bio.layers:
        from ..biomes.registry import BIOMES

        fam = np.array([b.family for b in BIOMES])
        wet = (fam[np.asarray(bio.layers["dominant_land_biome"]).ravel()] == "wetland") & world.land
        n0 = len(out)
        for hx in geom.groups(geom.components(wet, world.nb)):
            if hx.size < 4:
                continue
            out.append(
                feature(
                    world,
                    "wetland",
                    hx,
                    {"area_km2": hx.size * world.A},
                    {"area_km2": "км²"},
                    tags=["bio"],
                    evidence=["преобладающий биом — болото (5.0)"],
                )
            )
        status["wetland"] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "биомы 5.0",
        )
    else:
        status["wetland"] = ("unknown", 0, "нет биомов")
    ct = world.get("coast_type")
    if ct is None:
        for t in ("fjord", "sea_cliff", "reef"):
            status[t] = ("unknown", 0, "нет типов берега")
    else:
        from ..stages.coasts import COAST_TYPES

        code = {c: i for i, c in enumerate(COAST_TYPES)}
        for t, kinds in (
            ("fjord", ("fjord",)),
            ("sea_cliff", ("cliff", "fault_scarp")),
            ("reef", ("coral_reef",)),
        ):
            m = np.isin(ct, [code[c] for c in kinds])
            n0 = len(out)
            for hx in geom.groups(geom.components(m, world.nb)):
                if hx.size < 2:
                    continue
                met = {"length_km": hx.size * world.spacing}
                un = {"length_km": "км"}
                if t == "sea_cliff":
                    met["height_m"] = float(np.nanmax(np.maximum(world.z[hx], 0.0)))
                    un["height_m"] = "м (средняя высота прибрежного гекса, не высота стены)"
                out.append(
                    feature(
                        world,
                        t,
                        hx,
                        met,
                        un,
                        support="line",
                        evidence=[f"тип берега 4.6: {', '.join(kinds)}"],
                        tags=["coast"] + (["bio"] if t == "reef" else []),
                    )
                )
            status[t] = (
                "detected" if len(out) > n0 else "none_found",
                len(out) - n0,
                "типы берега 4.6",
            )
    b = getattr(world.p, "biosphere", None)
    L = getattr(b, "layers", {}) if b is not None else {}
    for t, key in (("species_richness", "flora_richness"), ("endemism", "weighted_endemism")):
        if key not in L:
            status[t] = ("unknown", 0, "нет биосферы 5.5")
            continue
        v = np.asarray(L[key], float).ravel()
        ok = np.isfinite(v) & world.land
        if ok.sum() < 20:
            status[t] = ("unknown", 0, "мало данных")
            continue
        thr = float(np.percentile(v[ok], 99.0))
        m = ok & (v >= thr) & (v > 0)
        n0 = len(out)
        for hx in geom.groups(geom.components(m, world.nb)):
            out.append(
                feature(
                    world,
                    t,
                    hx,
                    {"index": float(v[hx].max()), "reference_area_km2": hx.size * world.A},
                    {"index": "индекс 5.5", "reference_area_km2": "км²"},
                    anchor=world.anchor(hx, v[hx]),
                    tags=["bio"],
                    evidence=[f"верхний 1 % суши по {key} (5.5), охват — весь мир"],
                )
            )
        status[t] = (
            "detected" if len(out) > n0 else "none_found",
            len(out) - n0,
            "биосфера 5.5, P ≥ 0,99 [К]",
        )


def detect_all(world) -> tuple:
    out: list = []
    status: dict = {}
    for fn in (
        detect_relief,
        detect_water,
        detect_ice,
        detect_marine,
        detect_volcanic,
        detect_surface,
    ):
        fn(world, out, status)
    return out, status
