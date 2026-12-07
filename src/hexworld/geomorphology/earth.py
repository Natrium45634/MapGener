"""Earth reference for the zoning (GM-12): the same analysis on ETOPO windows.

ETOPO samples of a window are area-averaged into plane hexes of the same physical spacing
as a world (``tg2.earthref.resample_to_hexes``, sinusoidal equal-area projection), land =
mean height above 0 m, then ``analyse_arrays`` runs unchanged. The crosswalk below says
which morphology families are *compatible* with the named physiographic window; it is a
plan of calibration windows, not a pixel ground truth (the boxes include context plains,
seas and neighbouring provinces). Source data are not stored in the repository (manifest:
URL, stride, sha256 of the raw download)."""

from __future__ import annotations

import collections

import numpy as np

from .analysis import analyse_arrays
from .classify import FAMILIES

#: earthref window family -> compatible morphology families (legend crosswalk)
CROSSWALK = {
    "young_orogen": {"MOUNTAIN", "FOOTHILL", "VALLEY", "TABLELAND", "ICE_SURFACE_COMPLEX"},
    "fold_belt": {"MOUNTAIN", "FOOTHILL", "UPLAND_HILLS", "VALLEY"},
    "ancient_orogen": {"MOUNTAIN", "UPLAND_HILLS", "FOOTHILL"},
    "plateau": {"TABLELAND", "MOUNTAIN", "BASIN_DEPRESSION"},
    "platform": {"TABLELAND", "UPLAND_HILLS", "PLAIN"},
    "lowland": {"PLAIN", "COASTAL_COMPLEX", "BASIN_DEPRESSION"},
    "rift": {"BASIN_DEPRESSION", "ESCARPMENT_BREAKS", "MOUNTAIN", "UPLAND_HILLS", "TABLELAND"},
    "volcanic_plateau": {"TABLELAND", "UPLAND_HILLS"},
    "basin": {"BASIN_DEPRESSION", "PLAIN"},
}

#: extra windows of the TZ table (cut from the global ETOPO tiles)
EXTRA_WINDOWS = (
    ("tarim", "basin", "Таримская котловина", (36.5, 42.5), (76.0, 90.0)),
    ("altiplano", "plateau", "Альтиплано", (-22.0, -14.0), (-71.0, -65.0)),
)


def analyse_window(lat, lon, z, spacing_km: float, seed: str = "earth0"):
    from ..tg2.earthref import resample_to_hexes

    lay, zh, _cnt = resample_to_hexes(lat, lon, z, spacing_km)
    land = np.isfinite(zh) & (zh > 0.0)
    res = analyse_arrays({"layout": lay, "z": zh, "land": land, "seed": seed})
    return res, lay, zh, land


def window_row(key, family, name_ru, res, spacing_km) -> dict:
    land = res.region_id[2] > 0
    fam = res.family[land]
    n = max(int(land.sum()), 1)
    share = collections.Counter(FAMILIES[f] for f in fam)
    ok = CROSSWALK.get(family, set())
    comp = sum(v for k, v in share.items() if k in ok) / n
    g2 = [r for r in res.records[1:] if r["level"] == 2]
    big = max(g2, key=lambda r: r["area_land_km2"]) if g2 else None
    m = res.metrics
    return {
        "window": key,
        "name_ru": name_ru,
        "earth_family": family,
        "spacing_km": spacing_km,
        "land_hexes": int(land.sum()),
        "g1": sum(1 for r in res.records[1:] if r["level"] == 1),
        "g2": len(g2),
        "g3": sum(1 for r in res.records[1:] if r["level"] == 3),
        "largest_g2_kind": big["kind"] if big else "",
        "largest_g2_share": round(big["area_land_km2"] / (n * res.hex_area_km2), 3) if big else 0,
        "compatible_share": round(comp, 3),
        "top_families": "; ".join(f"{k} {v / n:.2f}" for k, v in share.most_common(4)),
        "relief_meso_p50_m": round(float(np.nanmedian(m["relief_meso"][land])), 0),
        "slope_p50_deg": round(float(np.nanmedian(m["grad_deg"][land])), 3),
        "tpi_macro_p10_p90_m": "{:.0f}/{:.0f}".format(
            *np.nanpercentile(m["tpi_macro"][land], [10, 90])
        ),
        "ambiguous_share": round(float(((res.quality[land] & 2) > 0).mean()), 3),
        "validation_ok": bool(res.validation.get("ok")),
    }
