"""Reference world bank B01..B10 and synthetic maps (TSG Performance 2.0, P11).

Every bank world is a fixed seed + size + a few settings that favour its purpose. The
seeds and settings were chosen before any of these worlds was generated and are not
tuned afterwards: a world that does not show its purpose well is recorded as such in the
reference metrics (``docs/perf2/worldbank_reference.json``), not replaced.

Rules of the TZ: B08 (1000x800) only runs after the memory forecast says it fits, and
bank worlds are generated one at a time (never two in RAM).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

#: medium / large presets of the application (config.PRESETS)
_SPACING_KM = {(500, 300): 30.0, (360, 240): 30.0, (1000, 800): 25.0}


@dataclass(frozen=True)
class BankWorld:
    name: str
    purpose: str
    seed: str
    width: int
    height: int
    #: section -> {field: value}; everything else is the default of a new world
    settings: dict[str, dict[str, Any]] = field(default_factory=dict)
    #: the subsystems this world is mainly for (``hexworld dev run --system``)
    systems: tuple[str, ...] = ()
    #: known defects at the time the bank was made (ids of the audits)
    known_defects: tuple[str, ...] = ()
    #: the map of 1000x800 needs a memory forecast before it is run
    heavy: bool = False

    @property
    def size(self) -> str:
        return f"{self.width}x{self.height}"


WORLDS: dict[str, BankWorld] = {
    w.name: w
    for w in (
        BankWorld("B01", "balanced world", "TsgB01bal", 500, 300, {}, ("all",)),
        BankWorld(
            "B02",
            "highlands",
            "TsgB02high",
            500,
            300,
            {
                "history": {"intensity": "active", "uplift_scale": 1.3},
                "relief": {"relief_strength": 1.3},
                "mountains": {"complexity": 1.5},
            },
            ("terrain", "topoclimate", "cryosphere"),
        ),
        BankWorld(
            "B03",
            "strong glaciation",
            "TsgB03ice",
            500,
            300,
            {"climate": {"latitude_center_deg": 66.0, "temperature_offset_c": -3.0}},
            ("cryosphere", "hydrology"),
        ),
        BankWorld(
            "B04",
            "global drought",
            "TsgB04dry",
            500,
            300,
            {"climate": {"profile": "dry", "precipitation_scale": 0.7}},
            ("hydrology", "environment", "biomes"),
        ),
        BankWorld(
            "B05",
            "archipelagos and coasts",
            "TsgB05arch",
            360,
            240,
            {
                "continents": {"continent_profile": "fragmented"},
                "sea": {"target_land_fraction": 0.2},
                "terrain": {"island_amount": 3.0},
            },
            ("terrain", "hydrology", "biomes"),
        ),
        BankWorld(
            "B06",
            "large river systems",
            "TsgB06river",
            500,
            300,
            {
                "continents": {"continent_profile": "supercontinent"},
                "sea": {"target_land_fraction": 0.45},
                "climate": {"profile": "wet"},
            },
            ("hydrology",),
        ),
        BankWorld(
            "B07",
            "supercontinent",
            "TsgB07super",
            500,
            300,
            {
                "continents": {"continent_profile": "supercontinent"},
                "sea": {"target_land_fraction": 0.4},
            },
            ("all",),
        ),
        BankWorld(
            "B08",
            "scaling control (five-worlds audit world 4)",
            "HexWorld1",
            1000,
            800,
            {},
            ("all",),
            ("TG-01 inland deep depression (audit 01, world 4)",),
            heavy=True,
        ),
        BankWorld(
            "B09",
            "isolated volcanoes",
            "TsgB09volc",
            360,
            240,
            {
                "sea": {"target_land_fraction": 0.15},
                "history": {"hotspot_density": 2.5},
                "terrain": {"intraplate_groups": 3.0},
                "volcanism": {"hotspot_activity": 3.0},
            },
            ("volcanism", "terrain"),
        ),
        BankWorld(
            "B10",
            "problem mountain lakes (seed of audit 01 world 2 on a smaller map)",
            "F6ZV8Kmi",
            500,
            300,
            {"history": {"intensity": "active"}},
            ("hydrology", "cryosphere"),
            ("HY-01 lakes with beds above 4-6 km (audit 01, world 2 at 1000x800)",),
        ),
    )
}


def world(name: str) -> BankWorld:
    key = name.upper()
    if key not in WORLDS:
        raise ValueError(f"unknown bank world {name!r}; known: {', '.join(WORLDS)}")
    return WORLDS[key]


def world_config(name: str):
    """The :class:`~hexworld.config.Config` of a bank world (new-world defaults + its
    settings)."""
    from .. import config as cfg

    w = world(name)
    sections = {f.name for f in cfg.fields(cfg.Config)}
    kwargs: dict[str, Any] = {
        "seed": w.seed,
        "width": w.width,
        "height": w.height,
        "hex_spacing_km": _SPACING_KM[(w.width, w.height)],
    }
    base = cfg.Config()
    for section, values in w.settings.items():
        if section not in sections:
            raise ValueError(f"{w.name}: unknown config section {section!r}")
        kwargs[section] = cfg.replace(getattr(base, section), **values)
    return cfg.Config(**kwargs)


def forecast_gb(width: int, height: int, threads: int = 1) -> float:
    """Rough peak RSS of a full generation, GB.

    3.0 GB up to 500x300 (measured single-thread peaks 2.2-2.7 GB), 12 kB per further hex
    (B08, 1000x800: 10.1 GB measured with 4 threads), plus 0.6 GB per extra factorisation
    thread (:mod:`hexworld.perf.parallel`). Conservative by construction; a forecast, not
    a measurement.
    """
    from .parallel import EXTRA_GB

    base = 3.0 + max(0, int(width) * int(height) - 150_000) * 12e-6
    return base + EXTRA_GB * (max(1, int(threads)) - 1)


def memory_forecast_gb(name: str) -> float:
    w = world(name)
    return forecast_gb(w.width, w.height)


def available_gb() -> float | None:
    """Memory the system can give a new process now, GB (None if unknown)."""
    try:
        with open("/proc/meminfo", encoding="ascii") as fh:
            for line in fh:
                if line.startswith("MemAvailable:"):
                    return int(line.split()[1]) * 1024 / 1e9
    except OSError:
        pass
    try:
        import ctypes

        class _MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]  # fmt: skip

        ms = _MS()
        ms.dwLength = ctypes.sizeof(_MS)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(ms)):  # type: ignore[attr-defined]
            return ms.ullAvailPhys / 1e9
    except (AttributeError, OSError):
        pass
    return None


def describe() -> list[dict[str, Any]]:
    return [
        {
            "name": w.name,
            "purpose": w.purpose,
            "seed": w.seed,
            "size": w.size,
            "hex_spacing_km": _SPACING_KM[(w.width, w.height)],
            "settings": w.settings,
            "systems": list(w.systems),
            "known_defects": list(w.known_defects),
            "heavy": w.heavy,
            "memory_forecast_gb": round(memory_forecast_gb(w.name), 1),
        }
        for w in WORLDS.values()
    ]


# --- synthetic maps -------------------------------------------------------------------
# Small hex windows in physical units for kernel and chunk tests (P4/P5). Each returns a
# :class:`hexworld.tg2.fixtures.Fixture` (layout, graph, surface, sea mask, ...).


def _grid(extent_km, spacing_km):
    from ..tg2.fixtures import _grid as grid

    return grid(extent_km[0], extent_km[1], spacing_km)


def _make(name, lay, z, **kw):
    from ..tg2.fixtures import _make as make

    return make(name, lay, z, **kw)


def synthetic_ridge(spacing_km=25.0, extent_km=(800.0, 600.0)):
    """A 3 km ridge across the window, sea strip on the left."""
    lay, x, y = _grid(extent_km, spacing_km)
    z = 300.0 + 3000.0 * np.exp(-(((x - x.mean()) / 90.0) ** 2))
    z = np.where(x < 0.1 * x.max(), -300.0, z)
    return _make("ridge", lay, z)


def synthetic_depression(spacing_km=25.0, extent_km=(800.0, 600.0)):
    """A closed basin whose floor lies 150 m below sea level, inside a 600 m plain."""
    lay, x, y = _grid(extent_km, spacing_km)
    r = np.hypot(x - x.mean(), y - y.mean())
    z = 600.0 - 750.0 * np.exp(-((r / 120.0) ** 2))
    return _make("depression", lay, z, sea_level=-1e9)


def synthetic_coastal_glacier(spacing_km=25.0, extent_km=(800.0, 600.0)):
    """A 2.5 km coastal range falling into the sea on the right (for cold settings)."""
    lay, x, y = _grid(extent_km, spacing_km)
    z = 2500.0 * np.clip(1.0 - x / (0.8 * x.max()), 0.0, 1.0) - 100.0
    z = np.where(x > 0.85 * x.max(), -500.0, z)
    return _make("coastal_glacier", lay, z, runoff=1200.0)


def synthetic_chunk_river(spacing_km=25.0, extent_km=(1200.0, 400.0), chunk_cols=16):
    """A valley sloping from right to left that crosses the column ``chunk_cols`` (a chunk
    boundary for tiled kernels)."""
    lay, x, y = _grid(extent_km, spacing_km)
    valley = np.abs(y - y.mean()) / 60.0
    z = 50.0 + 0.6 * x + 400.0 * np.minimum(valley, 3.0)
    z = np.where(x < 0.05 * x.max(), -200.0, z)
    fx = _make("chunk_river", lay, z)
    fx.chunk_cols = int(chunk_cols)  # type: ignore[attr-defined]
    return fx


def synthetic_strait(spacing_km=25.0, extent_km=(800.0, 600.0), width_km=50.0):
    """Two land masses separated by a strait about ``width_km`` wide."""
    lay, x, y = _grid(extent_km, spacing_km)
    z = np.where(np.abs(x - x.mean()) < 0.5 * width_km, -120.0, 400.0)
    z = np.where((y < 0.1 * y.max()) | (y > 0.9 * y.max()), -2000.0, z)
    return _make("strait", lay, z)


def synthetic_shelf(spacing_km=25.0, extent_km=(800.0, 400.0)):
    """Land on the left, a 200 km shelf at -50..-180 m, then the slope to -3500 m."""
    lay, x, y = _grid(extent_km, spacing_km)
    x0 = 0.3 * x.max()
    z = np.where(x < x0, 200.0 - 0.5 * x, 0.0)
    shelf = (x >= x0) & (x < x0 + 200.0)
    z = np.where(shelf, -50.0 - 0.65 * (x - x0), z)
    z = np.where(x >= x0 + 200.0, -180.0 - 3300.0 * np.tanh((x - x0 - 200.0) / 120.0), z)
    return _make("shelf", lay, z)


def synthetic_volcano(spacing_km=25.0, extent_km=(600.0, 600.0)):
    """A 3.5 km cone with a summit crater on an oceanic floor (an isolated island)."""
    lay, x, y = _grid(extent_km, spacing_km)
    r = np.hypot(x - x.mean(), y - y.mean())
    z = -4000.0 + 7500.0 * np.exp(-((r / 70.0) ** 1.6)) - 300.0 * np.exp(-((r / 12.0) ** 2))
    return _make("volcano", lay, z)


SYNTHETIC = {
    "ridge": synthetic_ridge,
    "depression": synthetic_depression,
    "coastal_glacier": synthetic_coastal_glacier,
    "chunk_river": synthetic_chunk_river,
    "strait": synthetic_strait,
    "shelf": synthetic_shelf,
    "volcano": synthetic_volcano,
}


def synthetic(name: str, **kw):
    if name not in SYNTHETIC:
        raise ValueError(f"unknown synthetic map {name!r}; known: {', '.join(SYNTHETIC)}")
    return SYNTHETIC[name](**kw)


__all__ = [
    "BankWorld",
    "SYNTHETIC",
    "WORLDS",
    "describe",
    "memory_forecast_gb",
    "synthetic",
    "world",
    "world_config",
]


# --- reference metrics ----------------------------------------------------------------


def _num(v):
    try:
        return round(float(v), 6)
    except (TypeError, ValueError):
        return None


def reference_metrics(project) -> dict[str, Any]:
    """Small purpose-oriented indicators of a generated world (what the bank world is
    for), stored as its reference; never used to tune anything."""
    out: dict[str, Any] = {}
    geo = getattr(project, "geo", None)
    if geo is not None:
        s = geo.summary or {}
        out["land_fraction"] = _num(s.get("land_fraction_viewport"))
        out["landmasses"] = s.get("landmasses_in_window")
        out["major_landmasses"] = s.get("major_landmasses_in_window")
    hydro = getattr(project, "hydro", None)
    if hydro is not None:
        lay, s = hydro.layers, hydro.summary or {}
        z = lay.get("elevation_m")
        land = lay.get("land_mask")
        if z is not None:
            out["max_elevation_m"] = _num(np.max(z))
            if land is not None and land.any():
                out["land_mean_elevation_m"] = _num(np.mean(z[land]))
                out["land_share_above_2km"] = _num(np.mean(z[land] > 2000.0))
        # resolved lake bodies only: ``lake_fraction_total`` also holds the statistical
        # sub-hex lakes, which are above zero on almost all ice-free land
        body = lay.get("lake_body_id")
        lake = None if body is None else np.asarray(body) >= 0
        if lake is None and lay.get("lake_fraction") is not None:
            lake = np.asarray(lay["lake_fraction"]) > 0
        if lake is not None and z is not None:
            out["lake_hexes"] = int(np.count_nonzero(lake))
            out["lake_hexes_above_4km"] = int(np.count_nonzero(lake & (z > 4000.0)))
        for k in ("max_discharge_m3_s", "max_strahler", "endorheic_share_of_land",
                  "glaciated_share_of_land", "lake_share_of_land",
                  "land_mean_precipitation_mm_yr", "land_mean_temperature_c",
                  "runoff_ratio"):  # fmt: skip
            out[k] = _num(s.get(k))
        q = lay.get("discharge_m3_s")
        if q is not None:
            out["hexes_discharge_over_1000_m3_s"] = int(np.count_nonzero(q > 1000.0))
    env = getattr(project, "env", None)
    if env is not None:
        s = env.summary or {}
        out["permanent_ice_share"] = _num(s.get("permanent_ice_share"))
        out["permafrost_potential_share"] = _num(s.get("permafrost_potential_share"))
    earth = getattr(project, "earth", None)
    if earth is not None:
        m = earth.layers.get("cryo_ice_mass_kg")
        if m is not None:
            out["ice_mass_gt"] = _num(np.sum(m) / 1e12)
    vol = getattr(project, "volcanism", None)
    if vol is not None:
        s = vol.summary or {}
        out["volcanic_systems"] = s.get("systems_in_window")
        out["emergent_islands"] = (len(s["emergent_islands"])
                                   if isinstance(s.get("emergent_islands"), list)
                                   else s.get("emergent_islands"))  # fmt: skip
    biomes = getattr(project, "biomes", None)
    if biomes is not None:
        s = biomes.summary or {}
        cp = s.get("classes_present_land")
        out["land_biome_classes"] = len(cp) if isinstance(cp, list | dict) else cp
        out["vegetation_free_land_share"] = _num(s.get("vegetation_free_land_share"))
        out["ice_bodies"] = s.get("ice_body_count")
    return out
