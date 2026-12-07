"""Typed internal API of the natural atlas (ATL-10): no server, deterministic order,
pagination, schema version on every response. Future modules (civilization, accessibility,
energy) read the atlas through these functions."""

from __future__ import annotations

import numpy as np

from . import ensure_atlas, get_atlas
from . import metrics as M
from .build import SCHEMA_VERSION


def _atlas(project):
    a = get_atlas(project)
    return a if a is not None else ensure_atlas(project)


def get_feature(project, feature_id: str) -> dict | None:
    from .export import feature_record

    a = _atlas(project)
    f = a.get(feature_id)
    if f is None:
        return None
    return dict(feature_record(a, f), metrics=f.metrics)


def get_context(project, col: int, row: int, schemes=None) -> dict:
    a = _atlas(project)
    ctx = a.context(col, row, schemes)
    return {"schema_version": SCHEMA_VERSION, "hex": [col, row],
            "context": {s: (None if f is None else {"feature_id": f.fid, "name": f.name,
                                                     "kind": f.kind})
                        for s, f in ctx.items()}}  # fmt: skip


def search(project, query="", filters=(), page=0, page_size=50, **kw) -> dict:
    from .search import search as _s

    return dict(_s(_atlas(project), query, filters=filters, page=page, page_size=page_size,
                   **kw), schema_version=SCHEMA_VERSION)  # fmt: skip


def get_geometry(project, feature_id: str, lod: int = 0) -> dict:
    from .export import geometry_record

    a = _atlas(project)
    return geometry_record(a, a.get(feature_id))


def get_passport(project, feature_id: str, sections=None) -> dict:
    from .passport import get_passport as _p

    return _p(_atlas(project), feature_id, sections, project=project)


def get_relations(project, feature_id: str, kind=None, direction="any") -> list:
    a = _atlas(project)
    f = a.get(feature_id)
    return [{"a": a.features[r["a"]].fid, "relation": r["rel"], "b": a.features[r["b"]].fid,
             "scope": r["scope"], "metrics": r["metrics"]}
            for r in a.relations_of(f.idx, kind, direction)]  # fmt: skip


def intersections(project, feature_id: str, scheme: str) -> list:
    """Crosswalk of one feature with every feature of a scheme (computed on demand from the
    membership arrays: the area of intersection and both fractions)."""
    a = _atlas(project)
    f = a.get(feature_id)
    m = a.mask(f.idx).ravel()
    lab = a.schemes[scheme]
    sub = lab[m]
    sub = sub[sub >= 0]
    out = []
    if sub.size == 0:
        return out
    u, c = np.unique(sub, return_counts=True)
    A = a.hex_area_km2
    tot_a = float(m.sum()) * A
    for j, cc in zip(u.tolist(), c.tolist(), strict=True):
        tot_b = float((lab == j).sum()) * A
        ai = cc * A
        out.append(
            {
                "feature_id": a.features[j].fid,
                "name": a.features[j].name,
                "area_km2": ai,
                "fraction_of_a": ai / tot_a,
                "fraction_of_b": ai / tot_b,
            }
        )
    out.sort(key=lambda r: (-r["area_km2"], r["feature_id"]))
    return out


def query_mask(project, mask) -> dict:
    """Aggregate a user selection (hex mask: brush / polygon / radius, clipped to the world)
    with the same metric rules; an ephemeral object, not a new natural region (A49)."""
    a = _atlas(project)
    m = np.asarray(mask, bool).reshape(a.shape).ravel()
    A = a.hex_area_km2
    f_dry, f_lake, f_ocean, f_ice = a.fractions
    out = {"schema_version": SCHEMA_VERSION, "selection": "ephemeral",
           "cell_count": int(m.sum()),
           "area_km2": M.value(float(m.sum() * A), "km2", "sum"),
           "dry_land_area_km2": M.value(float((f_dry * m).sum() * A), "km2", "sum"),
           "inland_water_area_km2": M.value(float((f_lake * m).sum() * A), "km2", "sum"),
           "ocean_area_km2": M.value(float((f_ocean * m).sum() * A), "km2", "sum")}  # fmt: skip
    from .build import _layer, _monthly

    z = _layer(project, "elevation_m")
    land = a.land_mask & m
    if z is not None and land.any():
        zz = np.asarray(z, np.float64).ravel()[land]
        out["elevation_m"] = M.value(
            float(zz.mean()),
            "m",
            "weighted_mean",
            coverage=float(land.sum() / max(m.sum(), 1)),
            min=float(zz.min()),
            max=float(zz.max()),
            median=M.weighted_quantile(zz, np.ones_like(zz), 0.5),
        )
    T = _monthly(project, "temperature_monthly_c")
    if T is not None and m.any():
        t = T.reshape(12, -1)[:, m].astype(np.float64).mean(0)
        out["temperature_c"] = M.value(M.weighted_mean(t, np.ones_like(t)), "degC")
    for s in ("landmass", "g2", "basin", "sea"):
        sub = a.schemes[s][m]
        sub = sub[sub >= 0]
        if sub.size:
            u, c = np.unique(sub, return_counts=True)
            out[f"intersects_{s}"] = [{"feature_id": a.features[j].fid,
                                       "area_km2": cc * A} for j, cc in
                                      sorted(zip(u.tolist(), c.tolist(), strict=True),
                                             key=lambda t: -t[1])[:20]]  # fmt: skip
    return out


def compare(project, ids, metrics=None) -> dict:
    from .search import compare as _c

    return dict(_c(_atlas(project), ids, metrics), schema_version=SCHEMA_VERSION)


def get_world_summary(project, profile: str = "brief") -> dict:
    from .summary import world_summary

    return world_summary(_atlas(project), profile, project=project)


def validate(project) -> list:
    from .validate import validate as _v

    return _v(_atlas(project), project)


def export(project, folder, scope=None, profile: str = "brief", **kw) -> dict:
    from .export import export as _e

    return _e(_atlas(project), folder, profile=profile, scope=scope, project=project, **kw)
