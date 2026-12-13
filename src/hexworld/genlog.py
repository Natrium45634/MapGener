"""Automatic generation log: one Markdown summary + one JSON file per created world.

The user chooses the folder once (preferences key ``generation_log_dir``); afterwards every
world that is generated in the GUI leaves ``<stamp>_<seed>_<W>x<H>.md`` and ``.json`` there.
The log is meant for analysing how the generator behaved: versions, world code and full
config, stage timings, memory, warnings and validation of every stage, and quantitative
summaries of every hex layer (relief, climate, water, biomes, cryosphere, polar regions,
volcanism, minerals, wonders and names).

Read-only: nothing in the project is changed except caches that the GUI would build anyway
(the wonder catalogue). Every section is computed under its own guard, so one failing
section only records its error and the rest of the log is still written.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import os
import platform
import sys
import time
import traceback
from pathlib import Path

import numpy as np

LOG_FORMAT = "hexworld_genlog_v1"
#: values used for the percentiles of one layer (strided sample; exact min / max / mean)
SAMPLE = 200_000
#: integer layers with at most this many distinct values are summarised as categories
MAX_CATEGORIES = 64
POLAR_LAT_DEG = 60.0

#: project attributes that hold stage containers (each with ``layers`` and diagnostics)
CONTAINERS = (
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


# -- process / machine ------------------------------------------------------------------------
def peak_rss_mb() -> float | None:
    """Peak resident memory of this process, MB (None where it cannot be read)."""
    try:
        if sys.platform == "win32":
            import ctypes
            from ctypes import wintypes

            class PMC(ctypes.Structure):
                _fields_ = [
                    ("cb", wintypes.DWORD),
                    ("PageFaultCount", wintypes.DWORD),
                    ("PeakWorkingSetSize", ctypes.c_size_t),
                    ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t),
                    ("PeakPagefileUsage", ctypes.c_size_t),
                ]

            pmc = PMC()
            pmc.cb = ctypes.sizeof(PMC)
            # the pseudo-handle (HANDLE)-1 is pointer sized: without these declarations
            # ctypes passes a 32-bit int and the call fails on 64-bit Windows
            k32 = ctypes.WinDLL("kernel32")
            psapi = ctypes.WinDLL("psapi")
            k32.GetCurrentProcess.restype = wintypes.HANDLE
            psapi.GetProcessMemoryInfo.argtypes = (
                wintypes.HANDLE,
                ctypes.POINTER(PMC),
                wintypes.DWORD,
            )
            psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
            h = k32.GetCurrentProcess()
            if psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
                return round(pmc.PeakWorkingSetSize / 2**20, 1)
            return None
        import resource

        kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        return round(kb / (2**20 if sys.platform == "darwin" else 2**10), 1)
    except Exception:  # noqa: BLE001 - diagnostics only
        return None


def total_ram_gb() -> float | None:
    try:
        if sys.platform == "win32":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            m = MS()
            m.dwLength = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return round(m.ullTotalPhys / 2**30, 1)
        return round(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES") / 2**30, 1)
    except Exception:  # noqa: BLE001
        return None


class Recorder:
    """Wraps a progress callback and remembers when every stage was first / last reported."""

    def __init__(self):
        self.t0 = time.perf_counter()
        self.started = _dt.datetime.now()
        self.events: list[tuple[float, str, float]] = []
        self.finished: float | None = None

    def wrap(self, progress):
        def report(stage, fraction=0.0, *a, **k):
            self.events.append((time.perf_counter() - self.t0, str(stage), float(fraction)))
            if progress is not None:
                return progress(stage, fraction, *a, **k)
            return None

        return report

    def finish(self):
        self.finished = time.perf_counter() - self.t0

    def spans(self) -> list[dict]:
        """Wall-clock span of every reported stage, in the order they started."""
        out: dict[str, list[float]] = {}
        for t, s, _f in self.events:
            key = s.partition("@")[0]
            span = out.setdefault(key, [t, t])
            span[1] = t
        rows = [
            {"stage": k, "start_s": round(a, 2), "end_s": round(b, 2)} for k, (a, b) in out.items()
        ]
        rows.sort(key=lambda r: r["start_s"])
        for i, r in enumerate(rows):
            nxt = rows[i + 1]["start_s"] if i + 1 < len(rows) else (self.finished or r["end_s"])
            r["duration_s"] = round(max(nxt - r["start_s"], 0.0), 2)
        return rows


# -- JSON helpers -----------------------------------------------------------------------------
def _jsonable(v, depth: int = 0, max_list: int = 40):
    """A JSON-safe, size-limited copy of ``v`` (numpy scalars / arrays / dataclasses)."""
    if depth > 6:
        return repr(v)[:200]
    if v is None or isinstance(v, bool | int | str):
        return v if not isinstance(v, str) else v[:600]
    if isinstance(v, float):
        return v if np.isfinite(v) else repr(v)
    if isinstance(v, np.generic):
        return _jsonable(v.item(), depth)
    if isinstance(v, np.ndarray):
        if v.size <= max_list:
            return _jsonable(v.tolist(), depth + 1)
        return f"<array {v.dtype} {tuple(v.shape)}>"
    if dataclasses.is_dataclass(v) and not isinstance(v, type):
        return _jsonable(dataclasses.asdict(v), depth + 1)
    if isinstance(v, dict):
        items = list(v.items())
        out = {str(k): _jsonable(x, depth + 1) for k, x in items[:200]}
        if len(items) > 200:
            out["…"] = f"{len(items) - 200} more keys"
        return out
    if isinstance(v, list | tuple | set | frozenset):
        seq = list(v)
        out = [_jsonable(x, depth + 1) for x in seq[:max_list]]
        if len(seq) > max_list:
            out.append(f"… {len(seq) - max_list} more")
        return out
    if isinstance(v, Path):
        return str(v)
    return repr(v)[:300]


def _r(x, nd: int = 4):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    if not np.isfinite(x):
        return None
    return round(x, nd) if abs(x) < 1e6 else float(f"{x:.6g}")


# -- layer statistics ---------------------------------------------------------------------------
def layer_stats(a: np.ndarray, land: np.ndarray | None = None) -> dict:
    """Compact distribution of one ``(H, W)`` layer."""
    out: dict = {"dtype": str(a.dtype)}
    flat = a.ravel()
    lm = land.ravel() if land is not None and land.shape == a.shape else None
    if a.dtype == bool:
        out["true_share"] = _r(flat.mean())
        if lm is not None and lm.any():
            out["true_share_land"] = _r(flat[lm].mean())
        return out
    if np.issubdtype(a.dtype, np.integer):
        u, c = np.unique(flat, return_counts=True)
        if u.size <= MAX_CATEGORIES:
            order = np.argsort(-c)
            out["categories"] = {str(int(u[i])): int(c[i]) for i in order[:24]}
            out["distinct"] = int(u.size)
            return out
        out["distinct"] = int(u.size)
    v = flat.astype(np.float64, copy=False)
    fin = np.isfinite(v)
    out["nonfinite_share"] = _r(1.0 - fin.mean())
    if not fin.any():
        return out
    vf = v[fin]
    step = max(1, vf.size // SAMPLE)
    q = np.percentile(vf[::step], [5, 50, 95])
    out.update(
        min=_r(vf.min()),
        p05=_r(q[0]),
        p50=_r(q[1]),
        p95=_r(q[2]),
        max=_r(vf.max()),
        mean=_r(vf.mean()),
        zero_share=_r((vf == 0).mean()),
    )
    if lm is not None:
        lf = lm & fin
        of = ~lm & fin
        if lf.any():
            out["mean_land"] = _r(v[lf].mean())
        if of.any():
            out["mean_ocean"] = _r(v[of].mean())
    return out


def _containers(project):
    yield "base", project
    for name in CONTAINERS:
        c = getattr(project, name, None)
        if c is not None:
            yield name, c


def _land(project):
    try:
        return np.asarray(project.layer("land_mask"), dtype=bool)
    except Exception:  # noqa: BLE001
        return None


def _layer(project, name):
    try:
        return np.asarray(project.layer(name))
    except Exception:  # noqa: BLE001
        for _n, c in _containers(project):
            lay = getattr(c, "layers", None)
            if isinstance(lay, dict) and name in lay:
                return np.asarray(lay[name])
    return None


# -- sections ---------------------------------------------------------------------------------
def _meta(project, recorder, through):
    from . import version as V

    return {
        "format": LOG_FORMAT,
        "written": _dt.datetime.now().isoformat(timespec="seconds"),
        "started": recorder.started.isoformat(timespec="seconds") if recorder else None,
        "wall_time_s": _r(recorder.finished, 2) if recorder and recorder.finished else None,
        "product_version": getattr(V, "PRODUCT_VERSION", None),
        "generator_version": getattr(V, "GENERATOR_VERSION", None),
        "through": through,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_total_gb": total_ram_gb(),
        "peak_rss_mb": peak_rss_mb(),
        "frozen_build": bool(getattr(sys, "frozen", False)),
    }


def _world(project, through):
    cfg = project.config
    out = {
        "seed": getattr(cfg, "seed", None),
        "width": getattr(cfg, "width", None),
        "height": getattr(cfg, "height", None),
        "world_id": project.world_id,
    }
    try:
        from .world_tools import world_code

        out["world_code"] = world_code(cfg, through or "v50")
    except Exception as exc:  # noqa: BLE001
        out["world_code"] = f"unavailable: {exc}"
    lay = project.layout
    out["hex_spacing_km"] = _r(lay.spacing_km, 3)
    area = lay.hex_area_km2
    out["hex_area_km2"] = _r(area() if callable(area) else area, 2)
    try:
        out["geometry"] = _jsonable(project.geometry.to_dict())
    except Exception:  # noqa: BLE001
        pass
    out["config"] = _jsonable(cfg)
    return out


def _diagnostics(project):
    out = {}
    for name, c in _containers(project):
        d = {}
        for key in ("warnings", "validation", "stage_keys", "summary", "stats", "provenance"):
            v = getattr(c, key, None)
            if v:
                d[key] = _jsonable(v)
        if d:
            out[name] = d
    return out


def _timings(project, recorder):
    t = {k: _r(v, 3) for k, v in (project.timings or {}).items() if _r(v) is not None}
    top = sorted(((k, v) for k, v in t.items() if k != "total"), key=lambda kv: -kv[1])
    return {
        "stage_timings_s": dict(top),
        "total_s": t.get("total"),
        "progress_spans": recorder.spans() if recorder else [],
    }


def _geography(project, land):
    out: dict = {}
    n = land.size
    out["hexes"] = int(n)
    out["land_share"] = _r(land.mean())
    out["sea_level_m"] = _r(project.current_sea_level_m, 1)
    z = _layer(project, "elevation_m")
    if z is not None:
        # heights and depths relative to the sea level of the epoch (elevation_m is absolute)
        z = z.astype(np.float64) - float(project.current_sea_level_m or 0.0)
        zl, zo = z[land], z[~land]
        if zl.size:
            out["land_elevation_m"] = {
                k: _r(v, 1)
                for k, v in zip(
                    ("p05", "p25", "p50", "p75", "p95", "p99", "max"),
                    np.percentile(zl, [5, 25, 50, 75, 95, 99, 100]),
                    strict=True,
                )
            }
            out["land_below_sea_level_share"] = _r((zl < 0).mean())
        if zo.size:
            out["ocean_depth_m"] = {
                k: _r(v, 1)
                for k, v in zip(
                    ("min", "p05", "p50", "p95"), np.percentile(zo, [0, 5, 50, 95]), strict=True
                )
            }
    lm = _layer(project, "landmass_id")
    if lm is not None:
        ids, cnt = np.unique(lm[lm >= 0], return_counts=True)
        cnt = np.sort(cnt)[::-1]
        out["landmasses"] = int(ids.size)
        out["largest_landmass_hexes"] = [int(c) for c in cnt[:8]]
        out["single_hex_islands"] = int((cnt == 1).sum())
        if cnt.size:
            out["largest_landmass_share_of_land"] = _r(cnt[0] / max(1, land.sum()))
    lat = _layer(project, "latitude_deg")
    if lat is not None:
        out["latitude_range_deg"] = [_r(lat.min(), 2), _r(lat.max(), 2)]
    return out


def _climate(project, land):
    out = {}
    for name in (
        "temperature_mean_c",
        "temperature_djf_c",
        "temperature_jja_c",
        "precipitation_mm_yr",
        "aridity_index",
        "moisture_index",
        "growing_months",
    ):
        a = _layer(project, name)
        if a is not None and a.shape == land.shape:
            out[name] = layer_stats(a, land)
    t = _layer(project, "temperature_mean_c")
    p = _layer(project, "precipitation_mm_yr")
    if t is not None and land.any():
        tl = t[land]
        out["land_temperature_bands_share"] = {
            "<-10": _r((tl < -10).mean()),
            "-10..0": _r(((tl >= -10) & (tl < 0)).mean()),
            "0..10": _r(((tl >= 0) & (tl < 10)).mean()),
            "10..20": _r(((tl >= 10) & (tl < 20)).mean()),
            ">=20": _r((tl >= 20).mean()),
        }
    if p is not None and land.any():
        pl = p[land]
        out["land_precip_bands_share"] = {
            "<250": _r((pl < 250).mean()),
            "250..500": _r(((pl >= 250) & (pl < 500)).mean()),
            "500..1000": _r(((pl >= 500) & (pl < 1000)).mean()),
            "1000..2000": _r(((pl >= 1000) & (pl < 2000)).mean()),
            ">=2000": _r((pl >= 2000).mean()),
        }
    return out


def _biome_table(codes: np.ndarray, mask: np.ndarray, top: int = 40) -> list:
    from .biomes.registry import BIOMES

    sel = codes[mask]
    if sel.size == 0:
        return []
    u, c = np.unique(sel, return_counts=True)
    order = np.argsort(-c)
    rows = []
    for i in order[:top]:
        k = int(u[i])
        b = BIOMES[k] if 0 <= k < len(BIOMES) else None
        rows.append(
            {
                "code": k,
                "id": b.id if b else f"#{k}",
                "ru": b.ru if b else "",
                "family": b.family if b else "",
                "hexes": int(c[i]),
                "share": _r(c[i] / sel.size),
            }
        )
    return rows


def _biomes(project, land):
    b = getattr(project, "biomes", None)
    if b is None:
        return {"status": "absent"}
    out: dict = {}
    dom = b.layers.get("dominant_biome")
    dl = b.layers.get("dominant_land_biome")
    if dl is not None and land.any():
        out["land_biomes"] = _biome_table(np.asarray(dl), land)
        fam: dict = {}
        for r in out["land_biomes"]:
            fam[r["family"]] = _r(fam.get(r["family"], 0.0) + r["share"])
        out["land_families"] = dict(sorted(fam.items(), key=lambda kv: -kv[1]))
        out["distinct_land_biomes"] = int(np.unique(np.asarray(dl)[land]).size)
    if dom is not None:
        out["marine_biomes"] = _biome_table(np.asarray(dom), ~land, top=15)
    return out


def _cryosphere(project, land):
    out: dict = {}
    for name in (
        "ice_thickness_m",
        "permafrost_potential",
        "permafrost_potential_mean",
        "perennial_snow_fraction",
        "sea_ice_potential_months",
        "ice_form",
    ):
        a = _layer(project, name)
        if a is not None and a.shape == land.shape:
            out[name] = layer_stats(a, land)
    th = _layer(project, "ice_thickness_m")
    if th is not None and land.any():
        out["land_ice_covered_share"] = _r((th[land] > 0).mean())
    return out


def _polar(project, land):
    """Cold land: what it is made of — the data the 6.1.5 polar diversity work needs."""
    out: dict = {}
    lat = _layer(project, "latitude_deg")
    t = _layer(project, "temperature_mean_c")
    b = getattr(project, "biomes", None)
    if b is None:
        return {"status": "biomes absent"}
    dl = b.layers.get("dominant_land_biome")
    if dl is None:
        return {"status": "no dominant_land_biome"}
    dl = np.asarray(dl)
    masks = {}
    if lat is not None:
        masks[f"land_abs_lat_ge_{int(POLAR_LAT_DEG)}"] = land & (np.abs(lat) >= POLAR_LAT_DEG)
    if t is not None:
        masks["land_tmean_lt_0"] = land & (t < 0)
        masks["land_tmean_lt_-10"] = land & (t < -10)
    for key, m in masks.items():
        n = int(m.sum())
        row: dict = {"hexes": n, "share_of_land": _r(n / max(1, int(land.sum())))}
        if n:
            row["biomes"] = _biome_table(dl, m, top=20)
            for lname in ("vegetation_fraction", "bare_fraction", "ice_thickness_m"):
                a = b.layers.get(lname)
                if a is not None:
                    row[f"mean_{lname}"] = _r(np.asarray(a)[m].mean())
            # diversity: how many distinct classes and how dominant the first one is
            shares = [r["share"] for r in row["biomes"]]
            row["distinct_biomes"] = int(np.unique(dl[m]).size)
            row["top1_share"] = shares[0] if shares else None
            p = np.asarray([s for s in shares if s], dtype=float)
            row["shannon_evenness"] = (
                _r(-(p * np.log(p)).sum() / np.log(len(p))) if len(p) > 1 else 0.0
            )
        out[key] = row
    if getattr(project, "biomes", None) is not None:
        try:
            from .subbiomes import catalog

            out["subbiomes"] = _jsonable(catalog.summary(project))
        except Exception as exc:  # noqa: BLE001 - the log must not fail on one section
            out["subbiomes_error"] = f"{type(exc).__name__}: {exc}"
    return out


def _water(project, land):
    out: dict = {}
    rm = _layer(project, "river_mask")
    if rm is not None:
        out["river_hex_share_of_land"] = _r(rm[land].mean()) if land.any() else None
    q = _layer(project, "discharge_m3_s")
    if q is not None and rm is not None and rm.any():
        out["river_discharge_m3_s"] = layer_stats(np.where(rm, q, np.nan).astype(np.float32))
    for name in ("lake_mask", "lake_id", "basin_id", "endorheic_mask"):
        a = _layer(project, name)
        if a is not None and a.shape == land.shape:
            if a.dtype == bool:
                out[name + "_share"] = _r(a.mean())
            else:
                out[name + "_distinct"] = int(np.unique(a[a >= 0]).size)
    return out


def _volcanism(project):
    v = getattr(project, "volcanism", None)
    if v is None:
        return {"status": "absent"}
    out = {}
    for key in ("systems", "eruptions", "provinces"):
        x = getattr(v, key, None)
        if x is not None:
            try:
                out[key] = len(x)
            except TypeError:
                pass
    return out


def _minerals(project):
    m = getattr(project, "minerals", None)
    if m is None:
        return {"status": "absent"}
    out: dict = {}
    plan = getattr(m, "plan", m)
    for key in ("systems", "lots", "bodies", "provinces", "occurrences"):
        x = getattr(plan, key, None)
        if x is not None:
            try:
                out[key] = len(x)
            except TypeError:
                pass
    for key in ("systems", "lots"):
        seq = getattr(plan, key, None)
        if isinstance(seq, list) and seq and isinstance(seq[0], dict):
            by: dict = {}
            for d in seq:
                k = d.get("model_id") or d.get("commodity") or d.get("type") or "?"
                by[k] = by.get(k, 0) + 1
            out[f"{key}_by_model"] = dict(sorted(by.items(), key=lambda kv: -kv[1])[:40])
    if getattr(m, "summary", None):
        out["summary"] = _jsonable(m.summary)
    return out


def _wonders(project):
    from .wonders.catalog import build

    t0 = time.perf_counter()
    cat = build(project)
    feats = cat.get("features", [])
    out: dict = {
        "build_s": _r(time.perf_counter() - t0, 2),
        "scope": cat.get("scope"),
        "features": len(feats),
        "actual": sum(1 for f in feats if f.get("status") == "actual"),
        "outstanding": sum(1 for f in feats if f.get("display")),
    }
    by: dict = {}
    for f in feats:
        if f.get("status") == "actual":
            by[f.get("type")] = by.get(f.get("type"), 0) + 1
    out["actual_by_type"] = dict(sorted(by.items(), key=lambda kv: -kv[1]))
    out["type_status"] = {k: t.get("status") for k, t in sorted((cat.get("types") or {}).items())}
    q = cat.get("names_quality")
    if q:
        out["names_quality"] = _jsonable(q)
    return out


def _layers(project, land):
    out: dict = {}
    shape = land.shape
    for cname, c in _containers(project):
        lay = getattr(c, "layers", None)
        if not isinstance(lay, dict):
            continue
        for k, a in lay.items():
            if not isinstance(a, np.ndarray) or a.shape != shape:
                continue
            key = f"{cname}/{k}"
            try:
                out[key] = layer_stats(a, land)
            except Exception as exc:  # noqa: BLE001
                out[key] = {"error": repr(exc)[:200]}
    return out


SECTIONS = (
    ("geography", _geography, True),
    ("climate", _climate, True),
    ("water", _water, True),
    ("biomes", _biomes, True),
    ("cryosphere", _cryosphere, True),
    ("polar", _polar, True),
    ("volcanism", _volcanism, False),
    ("minerals", _minerals, False),
    ("wonders", _wonders, False),
    ("diagnostics", _diagnostics, False),
    ("layers", _layers, True),
)


def collect(project, recorder: Recorder | None = None, through: str | None = None) -> dict:
    data: dict = {}
    errors: dict = {}
    t_all = time.perf_counter()
    for name in ("meta", "world", "timings"):
        try:
            if name == "meta":
                data[name] = _meta(project, recorder, through)
            elif name == "world":
                data[name] = _world(project, through)
            else:
                data[name] = _timings(project, recorder)
        except Exception:  # noqa: BLE001
            errors[name] = traceback.format_exc(limit=3)[-800:]
    land = _land(project)
    section_s = {}
    for name, fn, needs_land in SECTIONS:
        if needs_land and land is None:
            errors[name] = "no land_mask"
            continue
        t0 = time.perf_counter()
        try:
            data[name] = fn(project, land) if needs_land else fn(project)
        except Exception:  # noqa: BLE001
            errors[name] = traceback.format_exc(limit=3)[-800:]
        section_s[name] = _r(time.perf_counter() - t0, 3)
    data["warnings"] = list(project.warnings or [])[:200]
    data["log_errors"] = errors
    data["log_build_s"] = {"total": _r(time.perf_counter() - t_all, 3), **section_s}
    return data


# -- Markdown ---------------------------------------------------------------------------------
def _md_table(rows: list, cols: list) -> list[str]:
    if not rows:
        return ["_нет данных_", ""]
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for r in rows:
        cells = ("" if r.get(c) is None else str(r.get(c)) for c in cols)
        out.append("| " + " | ".join(cells) + " |")
    return out + [""]


def render_markdown(d: dict) -> str:
    m, w = d.get("meta", {}), d.get("world", {})
    L = [
        f"# HexWorld — лог генерации «{w.get('seed')}» {w.get('width')}×{w.get('height')}",
        "",
        f"- Записан: {m.get('written')}; начало генерации: {m.get('started')}; "
        f"время генерации (стена): {m.get('wall_time_s')} с",
        f"- HexWorld {m.get('product_version')}, генератор {m.get('generator_version')}, "
        f"стадии до {m.get('through')}",
        f"- Код мира: `{w.get('world_code')}`",
        f"- Гекс: {w.get('hex_spacing_km')} км, {w.get('hex_area_km2')} км²; "
        f"world_id {w.get('world_id')}",
        f"- Машина: {m.get('platform')}, CPU {m.get('cpu_count')}, RAM {m.get('ram_total_gb')} ГБ; "
        f"пик памяти процесса {m.get('peak_rss_mb')} МБ; Python {m.get('python')}, "
        f"numpy {m.get('numpy')}",
        "",
        "Полные данные (конфигурация, все слои, диагностика стадий) — в JSON рядом с этим файлом.",
        "",
    ]
    t = d.get("timings", {})
    st = list((t.get("stage_timings_s") or {}).items())[:15]
    L += ["## Самые долгие стадии", ""]
    L += _md_table([{"стадия": k, "с": v} for k, v in st], ["стадия", "с"])
    g = d.get("geography", {})
    L += [
        "## География",
        "",
        f"- Доля суши {g.get('land_share')}; уровень моря {g.get('sea_level_m')} м; "
        f"массивов суши {g.get('landmasses')} "
        f"(крупнейший — {g.get('largest_landmass_share_of_land')} "
        f"суши; одиночных островов-гексов {g.get('single_hex_islands')})",
        f"- Высоты суши над уровнем моря, м: {g.get('land_elevation_m')}",
        f"- Не-суша (океан, моря) относительно уровня моря, м: {g.get('ocean_depth_m')}",
        f"- Широты: {g.get('latitude_range_deg')}",
        "",
    ]
    c = d.get("climate", {})
    L += [
        "## Климат суши",
        "",
        f"- Температурные пояса (доля суши): {c.get('land_temperature_bands_share')}",
        f"- Осадки (доля суши): {c.get('land_precip_bands_share')}",
        "",
    ]
    b = d.get("biomes", {})
    L += ["## Биомы суши", "", f"Семейства: {b.get('land_families')}", ""]
    L += _md_table((b.get("land_biomes") or [])[:25], ["id", "ru", "family", "share"])
    p = d.get("polar", {})
    L += ["## Полярные и холодные районы", ""]
    for key, row in p.items():
        if not isinstance(row, dict) or "hexes" not in row:
            continue
        L += [
            f"**{key}**: гексов {row.get('hexes')} ({row.get('share_of_land')} суши), "
            f"разных биомов {row.get('distinct_biomes')}, доля первого {row.get('top1_share')}, "
            f"выравненность {row.get('shannon_evenness')}",
            "",
        ]
        L += _md_table((row.get("biomes") or [])[:10], ["id", "ru", "share"])
    if "subbiomes" in p:
        sub = json.dumps(p["subbiomes"], ensure_ascii=False)[:3000]
        L += ["Подбиомы 6.1.5:", "", "```", sub, "```", ""]
    if "subbiomes_error" in p:
        L += [f"Подбиомы 6.1.5: ошибка {p['subbiomes_error']}", ""]
    wd = d.get("wonders", {})
    if wd:
        L += [
            "## Чудеса и имена",
            "",
            f"- Объектов {wd.get('features')}, фактических {wd.get('actual')}, выдающихся "
            f"{wd.get('outstanding')}; сборка каталога {wd.get('build_s')} с",
            f"- По типам: {wd.get('actual_by_type')}",
            "",
        ]
    vo, mi = d.get("volcanism") or {}, d.get("minerals") or {}
    L += [
        "## Вулканизм и минералы",
        "",
        f"- Вулканизм: {json.dumps({k: v for k, v in vo.items()}, ensure_ascii=False)[:600]}",
        f"- Минералы: систем {mi.get('systems')}, лотов {mi.get('lots')}; "
        f"по моделям: {json.dumps(mi.get('systems_by_model'), ensure_ascii=False)[:900]}",
        "",
    ]
    warn = d.get("warnings") or []
    L += ["## Предупреждения генератора", ""] + ([f"- {x}" for x in warn[:60]] or ["- нет"]) + [""]
    stage_warn = []
    for cname, dd in (d.get("diagnostics") or {}).items():
        for x in dd.get("warnings") or []:
            stage_warn.append(f"- [{cname}] {x}")
        val = dd.get("validation")
        if isinstance(val, dict) and val.get("ok") is False:
            stage_warn.append(f"- [{cname}] validation failed: {str(val.get('errors'))[:400]}")
    L += ["## Предупреждения и проверки стадий", ""] + (stage_warn[:80] or ["- нет"]) + [""]
    err = d.get("log_errors") or {}
    if err:
        L += ["## Разделы лога, которые не удалось собрать", ""]
        L += [f"- {k}: `{v.strip().splitlines()[-1] if v else ''}`" for k, v in err.items()] + [""]
    L += [f"Сборка лога: {d.get('log_build_s', {}).get('total')} с.", ""]
    return "\n".join(L)


# -- writing ------------------------------------------------------------------------------------
def log_stem(seed, width, height, when=None) -> str:
    from .saved_worlds import safe_name

    stamp = (when or _dt.datetime.now()).strftime("%Y%m%d-%H%M%S")
    return safe_name(f"{stamp}_{seed}_{width}x{height}")


def write_log(project, folder, recorder: Recorder | None = None, through: str | None = None):
    """Write ``<stem>.md`` and ``<stem>.json`` into ``folder``; returns the two paths."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    data = collect(project, recorder, through)
    cfg = project.config
    stem = log_stem(getattr(cfg, "seed", "world"), cfg.width, cfg.height)
    jp, mp = folder / f"{stem}.json", folder / f"{stem}.md"
    tmp = jp.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(_jsonable(data), ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, jp)
    mp.write_text(render_markdown(data), encoding="utf-8")
    return mp, jp
