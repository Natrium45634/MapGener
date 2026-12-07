"""Landform evidence and the family of every land hex (GM-04, GM-05 §5.2).

Interpretable rule scores in [0, 1] - suitability / strength of evidence, **not**
probabilities. Every score is a product of monotone ramps of documented metrics. The
thresholds are engineering values for coarse hex DEMs (25-75 km spacing) set on synthetic
fixtures and generated worlds, then compared with ETOPO windows resampled to the same
spacing (``earth.py``); they are not Earth norms and not copied from 250 m products.

Absolute height is a qualifier, never the family: a 2800 m flat plateau is TABLELAND, a
600 m rugged range is MOUNTAIN, a 1700 m enclosed floor is BASIN (T02, T03, T05).
Scores are smoothed over the local disc before the arg-max, so a family is a property of
an area, not of a single hex; the top-2 margin is kept for the quality flags.
"""

from __future__ import annotations

import numpy as np

FAMILIES = (
    "PLAIN",
    "UPLAND_HILLS",
    "TABLELAND",
    "HIGHLAND",
    "MOUNTAIN",
    "FOOTHILL",
    "BASIN_DEPRESSION",
    "VALLEY",
    "ESCARPMENT_BREAKS",
    "COASTAL_COMPLEX",
    "ICE_SURFACE_COMPLEX",
    "MIXED",
    "UNRESOLVED",
)
FAM = {f: i for i, f in enumerate(FAMILIES)}
FAMILY_RU = {
    "PLAIN": "равнина",
    "UPLAND_HILLS": "возвышенность, холмистая страна",
    "TABLELAND": "плато, столовая страна",
    "HIGHLAND": "нагорье",
    "MOUNTAIN": "горы",
    "FOOTHILL": "предгорья",
    "BASIN_DEPRESSION": "котловина, впадина",
    "VALLEY": "долина",
    "ESCARPMENT_BREAKS": "уступ, расчленённый склон",
    "COASTAL_COMPLEX": "приморская низменность",
    "ICE_SURFACE_COMPLEX": "ледниковая поверхность",
    "MIXED": "смешанный рельеф",
    "UNRESOLVED": "не определено",
}
FAMILY_COLORS = {
    "PLAIN": (163, 204, 120),
    "UPLAND_HILLS": (222, 200, 120),
    "TABLELAND": (205, 150, 95),
    "HIGHLAND": (170, 120, 150),
    "MOUNTAIN": (150, 70, 50),
    "FOOTHILL": (215, 160, 125),
    "BASIN_DEPRESSION": (120, 175, 185),
    "VALLEY": (80, 140, 200),
    "ESCARPMENT_BREAKS": (110, 90, 80),
    "COASTAL_COMPLEX": (190, 225, 190),
    "ICE_SURFACE_COMPLEX": (235, 245, 252),
    "MIXED": (185, 185, 160),
    "UNRESOLVED": (140, 140, 140),
}
#: families scored per hex (HIGHLAND and MIXED arise for regions, UNRESOLVED from data)
SCORED = (
    "PLAIN",
    "UPLAND_HILLS",
    "TABLELAND",
    "MOUNTAIN",
    "FOOTHILL",
    "BASIN_DEPRESSION",
    "VALLEY",
    "ESCARPMENT_BREAKS",
    "COASTAL_COMPLEX",
    "ICE_SURFACE_COMPLEX",
)

#: thresholds (m, deg, km, shares); see module docstring - engineering, documented
P = {
    "mtn_relief": (500.0, 1200.0),  # meso P90-P10
    "hill_relief": (200.0, 450.0),
    "hill_top": (700.0, 1200.0),
    "plain_relief": (150.0, 400.0),
    "plateau_loc_relief": (300.0, 900.0),
    "plateau_high_z": (2500.0, 3500.0),  # a high surface is raised even with TPI ~ 0
    "plateau_tpi": (200.0, 600.0),
    "plateau_upper_flat": (0.4, 0.7),
    "plateau_height": (400.0, 1000.0),
    "basin_tpi": (150.0, 500.0),
    "basin_enclosure": (3.5, 5.5),
    "foothill_relief": (250.0, 600.0),
    "foothill_dist_km": (60.0, 180.0),
    "valley_tpi": (100.0, 400.0),
    "valley_relief": (600.0, 1200.0),
    "escarp_grade": (0.025, 0.05),
    "coast_dist_km": (40.0, 110.0),
    "coast_height": (100.0, 300.0),
    "ice_fraction": (0.4, 0.7),
    "mixed_margin": 0.08,
}


def ramp(x, lo, hi):
    x = np.asarray(x, dtype=np.float64)
    return np.clip((np.nan_to_num(x, nan=lo) - lo) / (hi - lo), 0.0, 1.0)


def scores(m: dict, f: dict, z, shore_km, ice_frac, mountain_dist_km) -> dict:
    """Raw per-hex evidence of every scored family (dict of float32 arrays)."""
    r = m["relief_meso"]
    rl = m["relief_loc"]
    s = {}
    s["MOUNTAIN"] = ramp(r, *P["mtn_relief"]) * (0.6 + 0.4 * ramp(m["rugged_m"], 80.0, 300.0))
    s["UPLAND_HILLS"] = ramp(r, *P["hill_relief"]) * (1.0 - ramp(r, *P["hill_top"]))
    s["PLAIN"] = 1.0 - ramp(r, *P["plain_relief"])
    s["TABLELAND"] = (
        (1.0 - ramp(rl, *P["plateau_loc_relief"]))
        * np.maximum(ramp(m["tpi_macro"], *P["plateau_tpi"]), ramp(z, *P["plateau_high_z"]))
        * ramp(m["upper_flat_frac_meso"], *P["plateau_upper_flat"])
        * ramp(z, *P["plateau_height"])
    )
    s["BASIN_DEPRESSION"] = (
        ramp(-m["tpi_macro"], *P["basin_tpi"])
        * ramp(f["enclosure"], *P["basin_enclosure"])
        * (1.0 - ramp(rl, 300.0, 800.0))
    )
    s["FOOTHILL"] = (
        ramp(r, *P["foothill_relief"])
        * (1.0 - s["MOUNTAIN"])
        * (1.0 - ramp(mountain_dist_km, *P["foothill_dist_km"]))
    )
    s["VALLEY"] = (
        f["corridor"].astype(np.float64)
        * ramp(-m["tpi_meso"], *P["valley_tpi"])
        * ramp(r, *P["valley_relief"])
    )
    s["ESCARPMENT_BREAKS"] = ramp(m["edge_grade"], *P["escarp_grade"]) * (
        1.0 - ramp(m["rugged_m"], 300.0, 600.0)
    )
    s["COASTAL_COMPLEX"] = (
        (1.0 - ramp(shore_km, *P["coast_dist_km"]))
        * (1.0 - ramp(z, *P["coast_height"]))
        * s["PLAIN"]
    )
    s["ICE_SURFACE_COMPLEX"] = ramp(ice_frac, *P["ice_fraction"])
    # specialisations win over the generic family of the same surface: a plain that is a
    # strong plateau / basin floor / coastal lowland takes that name; hills next to a
    # mountain front are foothills
    special = np.maximum.reduce([s["TABLELAND"], s["BASIN_DEPRESSION"], s["COASTAL_COMPLEX"]])
    s["PLAIN"] = s["PLAIN"] * (1.0 - special)
    s["UPLAND_HILLS"] = s["UPLAND_HILLS"] * (1.0 - np.maximum(s["FOOTHILL"], s["TABLELAND"]))
    return {k: v.astype(np.float32) for k, v in s.items()}


def family_map(sc: dict, valid, smooth) -> dict:
    """Family code per hex from smoothed scores; top-2 margin; UNRESOLVED where invalid.

    ``smooth(v)`` is the disc mean over valid land (same support for every family)."""
    names = list(SCORED)
    st = np.stack([np.nan_to_num(smooth(sc[k])) for k in names])
    order = np.argsort(-st, axis=0)
    top = np.take_along_axis(st, order[:1], 0)[0]
    second = np.take_along_axis(st, order[1:2], 0)[0]
    fam = np.array([FAM[k] for k in names], dtype=np.uint8)[order[0]]
    ice = st[names.index("ICE_SURFACE_COMPLEX")] >= 0.5
    fam = np.where(ice, FAM["ICE_SURFACE_COMPLEX"], fam)
    fam = np.where(valid, fam, FAM["UNRESOLVED"]).astype(np.uint8)
    return {
        "family": fam,
        "top": top.astype(np.float32),
        "margin": (top - second).astype(np.float32),
        "smoothed": {k: st[i].astype(np.float32) for i, k in enumerate(names)},
    }
