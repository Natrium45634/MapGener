"""World validator of the natural atlas (ATL-11).

Severities: ``HARD_ERROR`` (a violated invariant: the affected metric is invalid),
``WARNING`` (unusual / uncalibrated data), ``INFO`` (an expected limitation), ``UNKNOWN`` (a
dependency is unavailable). There is no summary score: a mass-balance or identity error is
never compensated by other checks. Every issue names the affected features / hexes, the value
and the threshold, the reason and a reproducible query. Source issues (GM validation, TG2 log
fixtures: identical flat cells, zero-depth lakes, soil P above the soil mass) are inherited
without changing the source.
"""

from __future__ import annotations

import math

import numpy as np

SEVERITIES = ("HARD_ERROR", "WARNING", "INFO", "UNKNOWN")


def _issue(iid, severity, title, reason="", features=(), cells=(), value=None, threshold=None,
           query="", expected=None, actual=None, source="atlas"):  # fmt: skip
    feats = list(features)
    cl = [int(c) for c in list(cells)[:200]]
    return {
        "id": iid,
        "severity": severity,
        "title": title,
        "reason": reason,
        "features": feats[:200],
        "features_total": len(feats),
        "cells": cl,
        "cells_total": len(cells) if hasattr(cells, "__len__") else len(cl),
        "value": value,
        "threshold": threshold,
        "expected": expected,
        "actual": actual,
        "query": query,
        "source": source,
    }


def _walk_numbers(d, path=""):
    if isinstance(d, dict):
        for k, v in d.items():
            yield from _walk_numbers(v, f"{path}.{k}" if path else str(k))
    elif isinstance(d, (list, tuple)):
        for i, v in enumerate(d):
            yield from _walk_numbers(v, f"{path}[{i}]")
    elif isinstance(d, float):
        yield path, d


def validate(atlas, project=None) -> list:
    """All issues (cached on the atlas per project identity)."""
    key = id(project)
    hit = atlas.__dict__.get("_issues")
    if hit is not None and hit[0] == key:
        return hit[1]
    out = []
    feats = atlas.features
    nf = len(feats)
    # -- identity and references ------------------------------------------------------------
    dup = atlas.manifest.get("duplicate_ids") or []
    if dup:
        out.append(_issue("ATL-ID-DUP", "HARD_ERROR", "Повторяющиеся идентификаторы объектов",
                          "стабильный ID обязан быть уникальным", features=dup,
                          query="atlas.by_fid"))  # fmt: skip
    bad = [r for r in atlas.relations if not (0 <= r["a"] < nf and 0 <= r["b"] < nf)]
    if bad:
        out.append(
            _issue(
                "ATL-REF-MISSING",
                "HARD_ERROR",
                "Связь ссылается на отсутствующий объект",
                f"{len(bad)} связей",
                value=len(bad),
            )
        )
    badp = [f.fid for f in feats if f.parent is not None and not (0 <= f.parent < nf)]
    if badp:
        out.append(_issue("ATL-PARENT-MISSING", "HARD_ERROR", "Нет родителя объекта",
                          features=badp))  # fmt: skip
    cyc = _cycles(atlas)
    if cyc:
        out.append(_issue("ATL-CYCLE", "HARD_ERROR", "Цикл в иерархии parent_of",
                          "родитель не может быть потомком", features=cyc))  # fmt: skip
    # -- areas and partitions ------------------------------------------------------------------
    A = atlas.hex_area_km2
    f_dry, f_lake, f_ocean, f_ice = atlas.fractions
    tot = f_dry.size * A
    clos = float((f_dry + f_lake + f_ocean).sum() * A - tot)
    if abs(clos) > 1e-6 * tot:
        out.append(_issue("ATL-AREA-CLOSURE", "HARD_ERROR",
                          "Суша + внутренние воды + океан ≠ площадь окна", value=clos,
                          threshold=1e-6 * tot, expected=tot, actual=tot + clos))  # fmt: skip
    for nm, fr in (("f_dry", f_dry), ("f_lake", f_lake), ("f_ocean", f_ocean), ("f_ice", f_ice)):
        if fr is None:
            continue
        o = np.flatnonzero(~np.isfinite(fr) | (fr < -1e-6) | (fr > 1 + 1e-6))
        if o.size:
            out.append(_issue(f"ATL-FRACTION-{nm}", "HARD_ERROR", f"Доли {nm} вне [0, 1]",
                              cells=o, value=int(o.size)))  # fmt: skip
    for s, lab in atlas.schemes.items():
        lo, hi = atlas.ranges.get(s, (0, 0))
        cnt = sum(int((f.metrics.get("cell_count") or {}).get("value") or 0)
                  for f in feats[lo:hi])  # fmt: skip
        # G3 is a level projection: hexes of a G2 that is not subdivided keep the G2 feature
        n_lab = int(((lab >= lo) & (lab < hi)).sum())
        if cnt != n_lab:
            out.append(_issue(f"ATL-PARTITION-{s}", "HARD_ERROR",
                              f"Сумма гексов объектов схемы {s} ≠ маске схемы",
                              expected=n_lab, actual=cnt))  # fmt: skip
    gmv = getattr(atlas.gm, "validation", {}) or {}
    for k, v in (gmv.get("hard") or {}).items():
        ok = v.get("ok", True) if isinstance(v, dict) else not v
        if not ok:
            out.append(_issue(f"GM-{k}", "HARD_ERROR", f"Геоморфология: {k}", value=v,
                              source="geomorphology.validate"))  # fmt: skip
    for w in gmv.get("warnings") or []:
        n = w.get("cells", 0) if isinstance(w, dict) else 1
        if n:
            kind = w.get("kind") if isinstance(w, dict) else str(w)
            out.append(_issue(f"GM-{kind}", "WARNING", f"Геоморфология: {kind}", value=n,
                              source="geomorphology.validate"))  # fmt: skip
    # -- numbers -----------------------------------------------------------------------------
    nonfin, order = [], []
    for f in feats:
        for mid, m in f.metrics.items():
            for path, x in _walk_numbers(m):
                if not math.isfinite(x):
                    nonfin.append(f"{f.fid}:{mid}.{path}")
            v = m.get("value")
            if isinstance(v, float):
                lo_, hi_ = m.get("min"), m.get("max")
                if lo_ is not None and hi_ is not None and not (lo_ - 1e-6 <= v <= hi_ + 1e-6):
                    order.append(f"{f.fid}:{mid} min/mean/max")
            q = [m.get("p10"), m.get("median"), m.get("p90")]
            if all(isinstance(x, float) for x in q) and not (q[0] <= q[1] + 1e-9 <= q[2] + 2e-9):
                order.append(f"{f.fid}:{mid} quantiles")
            c = m.get("coverage")
            if c is not None and not (-1e-9 <= c <= 1 + 1e-6):
                order.append(f"{f.fid}:{mid} coverage={c}")
    if nonfin:
        out.append(
            _issue(
                "ATL-NONFINITE",
                "HARD_ERROR",
                "Нечисловые значения (NaN/Inf) в показателях",
                features=nonfin,
            )
        )
    if order:
        out.append(_issue("ATL-ORDER", "HARD_ERROR",
                          "Нарушен порядок min ≤ mean ≤ max / квантилей / доля покрытия вне [0,1]",
                          features=order))  # fmt: skip
    # -- source data issues (TG2 log fixtures, A58) ------------------------------------------
    land = atlas.land_mask
    ocean = atlas.ocean_mask
    lm = np.flatnonzero(land & (f_dry < 0.5) & (f_lake < 0.5))
    om = np.flatnonzero(ocean & (f_dry > 0.5))
    if lm.size or om.size:
        out.append(_issue("SRC-MASK-FRACTION", "WARNING",
                          "Маска суши/моря не согласована с долями гекса",
                          f"{lm.size} гексов суши с долей суши < 0,5 и {om.size} морских гексов "
                          f"с долей суши > 0,5; площади считаются по долям, принадлежность — по "
                          f"маскам", cells=np.concatenate([lm, om]), value=int(lm.size + om.size),
                          source="hydro.land_mask vs topo fractions"))  # fmt: skip
    if project is not None:
        out += _source_checks(atlas, project)
    # -- dependencies and expected limitations ----------------------------------------------
    for k, why in (atlas.manifest.get("missing_sources") or {}).items():
        out.append(_issue(f"DEP-{k}", "UNKNOWN", f"Нет данных: {k}", why))
    if not atlas.manifest.get("read_only_ok", True):
        out.append(_issue("ATL-READONLY", "HARD_ERROR",
                          "Первичные массивы мира изменились во время построения атласа",
                          expected=atlas.manifest["primary_hashes_before"],
                          actual=atlas.manifest["primary_hashes_after"]))  # fmt: skip
    trunc = [f.fid for f in feats if "boundary_truncated" in f.quality
             or "partial_window_edge" in f.quality]  # fmt: skip
    if trunc:
        out.append(_issue("ATL-TRUNCATED", "INFO",
                          "Объекты обрезаны краем окна (не считаются замкнутыми)",
                          features=trunc))  # fmt: skip
    mu = [f.fid for f in feats if f.kind == "marine_unit"]
    if mu:
        out.append(_issue("ATL-MARINE-UNIT", "INFO",
                          "Акватории без подписи моря — технические морские единицы",
                          "ни одна подпись моря/океана не достигает воды по водным путям",
                          features=mu))  # fmt: skip
    noname = [f.fid for f in feats if f.kind == "river" and not f.named]
    out.append(
        _issue(
            "ATL-UNNAMED-RIVERS",
            "INFO",
            "Реки без названия (технические идентичности 6.1.2)",
            f"названы {sum(1 for f in feats if f.kind == 'river' and f.named)} рек из "
            f"{sum(1 for f in feats if f.kind == 'river')}",
            features=noname,
        )
    )
    out.append(_issue("ATL-RESOLUTION", "INFO", "Объекты меньше гекса не разрешаются",
                      f"шаг сетки {atlas.spacing_km:g} км, площадь гекса "
                      f"{atlas.hex_area_km2:.3f} км²; острова и озёра в один гекс помечены "
                      f"single_hex", value=atlas.spacing_km))  # fmt: skip
    rank = {s: i for i, s in enumerate(SEVERITIES)}
    out.sort(key=lambda i: (rank[i["severity"]], i["id"]))
    atlas.__dict__["_issues"] = (key, out)
    return out


def _cycles(atlas) -> list:
    nxt: dict = {}
    for r in atlas.relations:
        if r["rel"] == "parent_of":
            nxt.setdefault(r["a"], []).append(r["b"])
    # the parent field of every feature too (the relation list and the field can diverge)
    nf = len(atlas.features)
    for f in atlas.features:
        if f.parent is not None and 0 <= f.parent < nf:
            nxt.setdefault(f.parent, []).append(f.idx)
    color: dict = {}
    bad = []
    for s in sorted(nxt):
        if color.get(s):
            continue
        stack = [(s, iter(nxt.get(s, ())))]
        color[s] = 1
        while stack:
            node, it = stack[-1]
            child = next(it, None)
            if child is None:
                color[node] = 2
                stack.pop()
                continue
            c = color.get(child, 0)
            if c == 1:
                bad.append(atlas.features[child].fid)
            elif c == 0:
                color[child] = 1
                stack.append((child, iter(nxt.get(child, ()))))
    return sorted(set(bad))


def _source_checks(atlas, project) -> list:
    from .build import _layer

    out = []
    # TG2-12: many land hexes with one identical height (a flat artefact plateau)
    z = _layer(project, "elevation_m")
    if z is not None:
        zl = np.asarray(z, np.float64).ravel()[atlas.land_mask]
        if zl.size:
            u, c = np.unique(zl, return_counts=True)
            j = int(np.argmax(c))
            if c[j] >= 100:
                cells = np.flatnonzero(atlas.land_mask & (np.asarray(z).ravel() == u[j]))
                out.append(
                    _issue(
                        "SRC-TG2-12",
                        "WARNING",
                        "Много гексов суши с одинаковой высотой (плоский артефакт?)",
                        f"{int(c[j])} гексов с высотой {u[j]:.4f} м; не скрывается "
                        f"классификацией как обычная равнина",
                        cells=cells,
                        value=int(c[j]),
                        threshold=100,
                        source="hydro.elevation_m",
                    )
                )
    # TG2-13: lakes with zero or null depth
    hyd = project.hydro
    zero = [b for b in (getattr(hyd, "lake_bodies", None) or [])
            if not (b.get("max_depth_m") or 0) > 0]  # fmt: skip
    if zero:
        out.append(_issue("SRC-TG2-13", "WARNING", "Озёра с нулевой или неизвестной глубиной",
                          features=[f"lake:L-{b.get('lake_id', b.get('id'))}" for b in zero],
                          value=len(zero), source="hydro.lake_bodies"))  # fmt: skip
    wd = hyd.layers.get("water_depth_m")
    lake = np.asarray(hyd.layers.get("lake_id", np.full(atlas.shape, -1))).ravel() >= 0
    if wd is not None:
        zc = np.flatnonzero(lake & ~(np.asarray(wd).ravel() > 0))
        if zc.size:
            out.append(_issue("SRC-LAKE-ZERO-DEPTH-CELLS", "WARNING",
                              "Озёрные гексы с нулевой глубиной воды", cells=zc,
                              value=int(zc.size), source="hydro.water_depth_m"))  # fmt: skip
    # SOIL-01: phosphorus stock above the soil mass of the profile
    res = getattr(getattr(project, "resources", None), "layers", None) or {}
    pk = [k for k in ("soil_P_primary_kg_m2", "soil_P_labile_kg_m2", "soil_P_sorbed_kg_m2",
                      "soil_P_organic_kg_m2", "soil_P_occluded_kg_m2") if k in res]  # fmt: skip
    if pk and "soil_bulk_density_kg_m3" in res and "soil_layer_bottom_m" in res:
        P = sum(np.asarray(res[k], np.float64) for k in pk).ravel()
        bd = np.asarray(res["soil_bulk_density_kg_m3"], np.float64)
        bot = np.asarray(res["soil_layer_bottom_m"], np.float64)
        top = np.concatenate([np.zeros_like(bot[:1]), bot[:-1]], 0)
        mass = np.nansum(bd * np.clip(bot - top, 0, None), 0).ravel()
        badc = np.flatnonzero(np.isfinite(P) & (mass > 0) & (P > mass))
        if badc.size:
            out.append(_issue("SRC-SOIL-01", "HARD_ERROR",
                              "Запас фосфора почвы больше массы почвенного профиля",
                              "показатели фосфора в этих гексах недостоверны", cells=badc,
                              value=int(badc.size), source="resources.soil_P_*"))  # fmt: skip
    return out
