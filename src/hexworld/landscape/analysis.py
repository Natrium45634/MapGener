"""Boundaries, ecotones, lineage and invalidation of the atlas (TZ 6.1 §§7.2, 8.3, 14).

* :func:`edge_contrast` — total variation ``TV = 0.5 Σ|f_i,k - f_j,k|`` between the class
  compositions of two hexes on their full comparable areas; with unknown mass the result
  is an interval, never a value that treats "unknown" as a class (T45, N10).
* :func:`ecotones` — a transition needs evidence: a mixed hex (no class ≥ 60 %) between
  neighbours dominated by *different* classes it contains, with a gradient of a continuous
  climate feature across it. A sharp shore (other domain) or an isolated patch is not an
  ecotone, and no fixed-width band is drawn along class borders (T46).
* :func:`lineage` — region identity across two atlases: same members -> same id; otherwise
  the new region records its predecessors with the overlap area (split / merge, T60).
* :func:`invalidation_plan` — which parts of the atlas a change of an input family
  invalidates (T72): geometry / masks -> everything; climate -> axes, classes, regions;
  weather / season -> the seasonal overlay only; resources -> passports only; labels ->
  legend only; zoom / language -> nothing analytic.
"""

from __future__ import annotations

import numpy as np

from .atlas import UNKNOWN_CLASS


def _comp(atlas, h):
    return dict(atlas.hex_composition(int(h)))


def edge_contrast(atlas, a: int, b: int) -> dict:
    ca, cb = _comp(atlas, a), _comp(atlas, b)
    ta, tb = sum(ca.values()), sum(cb.values())
    if ta <= 0 or tb <= 0:
        return {"tv": None, "interval": None, "status": "no_data"}
    ua, ub = ca.pop(UNKNOWN_CLASS, 0.0) / ta, cb.pop(UNKNOWN_CLASS, 0.0) / tb
    keys = set(ca) | set(cb)
    tv_known = 0.5 * sum(abs(ca.get(k, 0.0) / ta - cb.get(k, 0.0) / tb) for k in keys)
    if ua == 0 and ub == 0:
        return {"tv": tv_known, "interval": (tv_known, tv_known), "status": "complete"}
    # the unknown parts can be anything: bound the TV
    lo = max(0.0, tv_known - 0.5 * (ua + ub))
    hi = min(1.0, tv_known + 0.5 * (ua + ub))
    return {"tv": None, "interval": (lo, hi), "status": "interval_unknown_mass"}


def ecotones(project, atlas) -> np.ndarray:
    """Boolean hex mask of evidenced transition hexes (land realm)."""
    from ..hydrography.geometry import _nbr_table

    lay = project.layout
    n = lay.width * lay.height
    hs = atlas.hex
    dom, share = hs["dominant"], hs["dominant_share"]
    land = np.asarray(project.hydro.layers["land_mask"]).ravel()
    mixed = land & (share > 0) & (share < atlas.profile["mosaic"]["min_dominant_fraction"])
    nbr = _nbr_table(lay)
    tm = np.asarray(project.env.monthly["temperature_monthly_c"]).reshape(12, n).mean(axis=0)
    p = np.asarray(project.hydro.layers["precipitation_mm_yr"]).ravel()
    out = np.zeros(n, dtype=bool)
    cand = np.nonzero(mixed)[0]
    for h in cand.tolist():
        comp = {c for c, v in atlas.hex_composition(h) if c != UNKNOWN_CLASS and v > 0}
        nb = [j for j in nbr[h].tolist() if j >= 0 and land[j] and not mixed[j]]
        doms = {int(dom[j]) for j in nb}
        sides = doms & comp
        if len(sides) < 2:
            continue
        # a continuous gradient across the hex (not just a class border)
        grad_t = max(tm[j] for j in nb) - min(tm[j] for j in nb)
        grad_p = max(p[j] for j in nb) - min(p[j] for j in nb)
        if grad_t >= 0.5 or grad_p >= 50.0:
            out[h] = True
    return out


def lineage(old, new, level: int, realm: str = "land") -> list[dict]:
    lo = old.regions["labels"][realm][level]
    ln = new.regions["labels"][realm][level]
    ro = old.regions["levels"][level]["records"]
    rn = new.regions["levels"][level]["records"]
    out = []
    ok = ln >= 0
    for k in np.unique(ln[ok]).tolist():
        m = ln == k
        prev = lo[m]
        prev = prev[prev >= 0]
        ids, cnt = np.unique(prev, return_counts=True)
        rec = rn[int(k)]
        same = (
            ids.size == 1 and (lo == ids[0]).sum() == m.sum() and ro[int(ids[0])]["id"] == rec["id"]
        )
        out.append(
            {
                "id": rec["id"],
                "status": "same" if same else ("new" if ids.size == 0 else "split_or_merge"),
                "predecessors": [
                    {"id": ro[int(i)]["id"], "overlap_hexes": int(c)}
                    for i, c in zip(ids.tolist(), cnt.tolist(), strict=True)
                ],
            }
        )
    return out


#: input family -> atlas parts that become stale (dependency manifest, no hidden flags)
INVALIDATION = {
    "geometry": (
        "supports",
        "morphometry",
        "axes",
        "classes",
        "composition",
        "regions",
        "thematic",
        "passports",
        "legend",
    ),
    "masks": (
        "supports",
        "morphometry",
        "axes",
        "classes",
        "composition",
        "regions",
        "thematic",
        "passports",
        "legend",
    ),
    "relief": ("morphometry", "axes", "classes", "composition", "regions", "passports"),
    "geology": ("axes", "classes", "composition", "regions", "passports"),
    "climate_normals": ("axes", "classes", "composition", "regions", "passports"),
    "ecosystem_actual": ("axes:actual", "classes:actual", "composition:actual", "passports"),
    "weather_or_season": ("seasonal_overlay",),
    "resources": ("passports",),
    "profile": ("classes", "composition", "regions", "passports", "legend"),
    "catalog_labels": ("legend",),
    "zoom_or_language": (),
    "era_6_0": (),
}


def invalidation_plan(changed) -> set:
    out: set = set()
    for c in changed:
        if c not in INVALIDATION:
            raise KeyError(f"unknown input family {c!r}")
        out.update(INVALIDATION[c])
    return out


def cross_section(project, atlas, p0_km, p1_km, step_km: float | None = None) -> list:
    """P1 (T76): a section through the atlas along a straight line in world km. Each sample
    reports the hex it falls in and that hex's known values (height, domain, dominant
    class, terrain class, L3 region); nothing is interpolated between hexes and no
    sub-hex micro-geometry is invented (resolution: one hex)."""
    lay = project.layout
    step_km = step_km or 0.5 * lay.spacing_km
    x0, y0 = map(float, p0_km)
    x1, y1 = map(float, p1_km)
    length = float(np.hypot(x1 - x0, y1 - y0))
    k = max(int(length // step_km) + 1, 2)
    t = np.linspace(0.0, 1.0, k)
    xs, ys = x0 + t * (x1 - x0), y0 + t * (y1 - y0)
    col, row = lay.world_to_offset(xs, ys)
    col, row = np.asarray(col), np.asarray(row)
    ok = (col >= 0) & (col < lay.width) & (row >= 0) & (row < lay.height)
    z = np.asarray(project.hydro.layers["elevation_m"], dtype=np.float64).ravel()
    terr = atlas.morph["terrain"].ravel()
    lab = atlas.regions.get("labels", {}).get("land", {}).get(3)
    recs = atlas.regions.get("levels", {}).get(3, {}).get("records", [])
    out = []
    for i in range(k):
        if not ok[i]:
            out.append(
                {"distance_km": float(t[i] * length), "hex": None, "status": "outside window"}
            )
            continue
        h = int(row[i]) * lay.width + int(col[i])
        reg = None
        if lab is not None and lab[h] >= 0:
            reg = recs[int(lab[h])]["id"]
        out.append(
            {
                "distance_km": float(t[i] * length),
                "hex": h,
                "z_m": float(z[h]),
                "dominant_class": int(atlas.hex["dominant"][h]),
                "label": atlas.class_label(int(atlas.hex["dominant"][h])),
                "terrain_class": int(terr[h]),
                "region_L3": reg,
                "status": "hex_value",
            }
        )
    return out
