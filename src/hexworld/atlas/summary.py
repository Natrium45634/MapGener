"""World overview, geographic records and deterministic highlights (ATL-09).

Every number is a metric record or a sum over disjoint features; every highlight clause
carries the feature id, the metric id, the value with its unit and the threshold. Records
are top-K with ties (equal values share a rank, the tie-breaker is the stable feature id),
minimum coverage and the definition of the metric; the same feature is never counted at
several hierarchy levels (one record set per kind).
"""

from __future__ import annotations

import numpy as np

from . import metrics as M


def _v(f, mid):
    m = f.metrics.get(mid)
    return None if m is None else m.get("value")


def _num(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def top_k(features, key, k=5, min_coverage=None, cov_metric=None, reverse=True):
    """Top ``k`` by ``key(f)`` (None = no value) with ties: equal values share a rank and are
    all listed when they straddle the cut. Deterministic order (value, feature id)."""
    rows = []
    for f in features:
        v = key(f)
        if not _num(v):
            continue
        if min_coverage is not None and cov_metric:
            c = (f.metrics.get(cov_metric) or {}).get("coverage")
            if c is not None and c < min_coverage:
                continue
        rows.append((float(v), f))
    rows.sort(key=lambda t: ((-t[0] if reverse else t[0]), t[1].fid))
    out, rank, last = [], 0, None
    for i, (v, f) in enumerate(rows):
        if last is None or v != last:
            rank = i + 1
            last = v
        if i >= k and v != out[-1]["value"]:  # ties at the cut are all listed
            break
        out.append({"rank": rank, "feature_id": f.fid, "name": f.name, "value": v})
    return {"total": len(rows), "listed": len(out), "omitted": len(rows) - len(out),
            "rows": out}  # fmt: skip


def of_kind(atlas, *kinds):
    ks = set(kinds)
    return [f for f in atlas.features if f.kind in ks]


def domains(atlas) -> dict:
    """Area by domains: dry land, inland water, ocean (disjoint fractions summing to the
    window), grounded ice as a subset of dry land, the land mask area and the continental
    area including inland water as separately defined numbers."""
    A = atlas.hex_area_km2
    f_dry, f_lake, f_ocean, f_ice = atlas.fractions
    n = f_dry.size
    total = n * A
    dry = float(f_dry.sum() * A)
    lake = float(f_lake.sum() * A)
    oce = float(f_ocean.sum() * A)
    out = {
        "window_total_km2": M.value(total, "km2", "sum", method="число гексов x площадь гекса"),
        "dry_land_km2": M.value(dry, "km2", "sum", method="sum A_i f_dry"),
        "inland_water_km2": M.value(lake, "km2", "sum", method="sum A_i f_lake"),
        "ocean_km2": M.value(oce, "km2", "sum", method="sum A_i f_ocean"),
        "closure_km2": M.value(dry + lake + oce - total, "km2", "check",
                               method="суша + внутренние воды + океан − вся площадь (ожидается 0)"),
        "land_mask_km2": M.value(float(atlas.land_mask.sum() * A), "km2", "sum",
                                 method="гексы маски суши целиком (включая озёрные гексы)"),
    }  # fmt: skip
    if f_ice is not None:
        out["grounded_ice_km2"] = M.value(
            float((f_dry * f_ice).sum() * A),
            "km2",
            "sum",
            method="подмножество суши: sum A f_dry f_ice",
        )
    lm = atlas.schemes.get("landmass")
    if lm is not None:
        m = lm >= 0
        out["continental_incl_inland_water_km2"] = M.value(
            float(((f_dry + f_lake) * m).sum() * A), "km2", "sum",
            method="суша + внутренние воды на гексах материков и островов (не путать с сушей)",
        )  # fmt: skip
        out["dry_land_outside_landmasses_km2"] = M.value(
            float((f_dry * ~m).sum() * A),
            "km2",
            "sum",
            method="доли суши в гексах, отнесённых к морю (дробный берег)",
        )
    return out


def counts(atlas) -> dict:
    out: dict = {}
    for f in atlas.features:
        d = out.setdefault(f.kind, {"total": 0, "named": 0})
        d["total"] += 1
        d["named"] += int(bool(f.named))
    return dict(sorted(out.items()))


def records(atlas, k: int = 5) -> list:
    """Natural records (ATL-09). Definitions are part of each record."""
    feats = atlas.features
    land = [f for f in feats if f.kind in ("continent", "island")]
    out = []

    def rec(rid, title, items, key, unit, definition, reverse=True, **kw):
        t = top_k(items, key, k=k, reverse=reverse, **kw)
        out.append({"id": rid, "title": title, "unit": unit, "definition": definition, **t})

    # highest / lowest coarse land point: the hex maxima of G2 regions (one record per hex,
    # not repeated at G1 / G3 levels)
    g2 = [f for f in feats if f.kind == "gm_g2"]
    rec("highest_land_coarse", "Высшая точка суши (грубая, максимум гекса)", g2,
        lambda f: (f.metrics.get("elevation_m") or {}).get("max"), "m",
        "максимум средней высоты гекса в G2-регионе; не высота пика")  # fmt: skip
    rec("lowest_land_coarse", "Низшая точка суши (грубая)", g2,
        lambda f: (f.metrics.get("elevation_m") or {}).get("min"), "m",
        "минимум средней высоты гекса суши в G2-регионе", reverse=False)  # fmt: skip
    peaks = [f for f in feats if f.kind == "natural_feature" and "summit" in f.tags]
    rec(
        "highest_summit",
        "Высочайшие вершины (оценка пика)",
        peaks,
        lambda f: _v(f, "elevation_m"),
        "m",
        "высота вершины реестра природных объектов (оценка пика, отдельно от средней гекса)",
    )
    rec("largest_continent", "Крупнейшие материки", [f for f in land if f.kind == "continent"],
        lambda f: _v(f, "dry_land_area_km2"), "km2", "площадь суши (доли гексов)")  # fmt: skip
    rec(
        "largest_island",
        "Крупнейшие острова",
        [f for f in land if f.kind == "island"],
        lambda f: _v(f, "dry_land_area_km2"),
        "km2",
        "площадь суши по площади, не по bbox",
    )
    rec(
        "largest_lake",
        "Крупнейшие озёра (водная поверхность)",
        of_kind(atlas, "lake"),
        lambda f: _v(f, "inland_water_area_km2"),
        "km2",
        "sum A f_lake по гексам озера",
    )
    rec(
        "deepest_lake",
        "Глубочайшие озёра",
        of_kind(atlas, "lake"),
        lambda f: f.info.get("max_depth_m") if (f.info.get("max_depth_m") or 0) > 0 else None,
        "m",
        "максимальная глубина реестра озёр; нулевая глубина исключена (TG2-13)",
    )
    rec(
        "longest_river",
        "Длиннейшие реки (главное русло)",
        of_kind(atlas, "river"),
        lambda f: _v(f, "length_km"),
        "km",
        "длина пути по главному руслу (6.1.2)",
    )
    rec("largest_discharge", "Самые многоводные реки (расход в устье)", of_kind(atlas, "river"),
        lambda f: _v(f, "discharge_m3s"), "m3/s", "расход в устьевом сечении")  # fmt: skip
    rec(
        "largest_basin",
        "Крупнейшие водосборы",
        of_kind(atlas, "basin"),
        lambda f: _v(f, "area_km2"),
        "km2",
        "площадь гексов системы водосбора",
    )
    for fam, title in (("PLAIN", "Крупнейшие равнины (G2)"), ("TABLELAND", "Крупнейшие плато (G2)"),
                       ("MOUNTAIN", "Крупнейшие горные регионы (G2)")):  # fmt: skip
        rec(
            f"largest_g2_{fam.lower()}",
            title,
            [f for f in g2 if f.info.get("relief_kind") == fam],
            lambda f: _v(f, "dry_land_area_km2"),
            "km2",
            f"площадь суши G2-региона типа {fam}",
        )
    rec("largest_volcano", "Крупнейшие вулканические системы (извергнутый объём)",
        of_kind(atlas, "volcano"), lambda f: _v(f, "erupted_dre_km3"), "km3",
        "накопленный извергнутый объём DRE модели 5.1")  # fmt: skip
    rec("most_diverse_g2", "Самые разнообразные регионы по биомам (G2, exp H)",
        [f for f in g2 if (_v(f, "cell_count") or 0) >= 10],
        lambda f: (f.metrics.get("diversity_h") or {}).get("effective_count"), "1",
        "эффективное число классов биомов exp(H); регионы от 10 гексов; не число видов",
        min_coverage=0.8, cov_metric="biome_composition")  # fmt: skip
    # largest deposit by contained mass of every commodity (one record per commodity)
    by_c: dict = {}
    for f in of_kind(atlas, "mineral_system"):
        for c, v in (f.info.get("inventory") or {}).items():
            if v.get("contained_t"):
                by_c.setdefault(c, []).append((v["contained_t"], f))
    dep = []
    for c in sorted(by_c):
        v, f = max(by_c[c], key=lambda t: (t[0], t[1].fid))
        dep.append({"commodity": c, "feature_id": f.fid, "name": f.name, "value": v,
                    "unit": "t", "environment": f.info.get("environment")})  # fmt: skip
    out.append({"id": "largest_deposit_by_commodity",
                "title": "Крупнейшие рудные системы по содержанию компонента",
                "unit": "t", "definition": "минерализованная масса in situ без бортового "
                "содержания (не запасы); один рекорд на компонент",
                "total": len(dep), "listed": len(dep), "omitted": 0, "rows": dep})  # fmt: skip
    return out


def _n(x) -> str:
    return f"{x:,.0f}".replace(",", " ") if _num(x) else "—"


def highlights(atlas) -> list:
    """Deterministic template facts with evidence (feature id, metric id, value, unit)."""
    out = []
    dm = domains(atlas)
    dry = dm["dry_land_km2"]["value"] or 0.0
    conts = sorted(of_kind(atlas, "continent"), key=lambda f: (-(_v(f, "dry_land_area_km2") or 0),
                                                              f.fid))  # fmt: skip
    if conts:
        c = conts[0]
        a = _v(c, "dry_land_area_km2") or 0.0
        out.append({
            "text": f"Крупнейший материк — {c.name}: суша {_n(a)} км² "
                    f"({100 * a / dry:.1f}% всей суши окна).",
            "evidence": [{"feature_id": c.fid, "metric_id": "dry_land_area_km2", "value": a,
                          "unit": "km2", "status": "known"}],
        })  # fmt: skip
        fs = c.metrics.get("soil_fertility_ge_0_6_share") or {}
        if fs.get("value") is not None:
            out.append({
                "text": f"На материке {c.name.split(' ', 1)[-1]} {100 * fs['value']:.0f}% "
                        f"смоделированных почв имеют плодородие ≥ 0,6 "
                        f"(покрытие {100 * (fs.get('coverage') or 0):.0f}%).",
                "evidence": [{"feature_id": c.fid, "metric_id": "soil_fertility_ge_0_6_share",
                              "value": fs["value"], "unit": "share", "threshold": 0.6,
                              "coverage": fs.get("coverage"), "status": fs.get("status")}],
            })  # fmt: skip
    rivers = sorted(of_kind(atlas, "river"),
                    key=lambda f: (-(_v(f, "discharge_m3s") or 0), f.fid))  # fmt: skip
    if rivers:
        r = rivers[0]
        regs = [x for x in atlas.relations_of(r.idx, "overlaps") if x["scope"] == "riverxg2"]
        out.append({
            "text": f"Самая многоводная река — {r.name}: {_n(_v(r, 'discharge_m3s'))} м³/с в "
                    f"устье, длина {_n(_v(r, 'length_km'))} км; главное русло пересекает "
                    f"G2-регионов: {len(regs)}.",
            "evidence": [{"feature_id": r.fid, "metric_id": "discharge_m3s",
                          "value": _v(r, "discharge_m3s"), "unit": "m3/s"},
                         {"feature_id": r.fid, "relation": "overlaps riverxg2",
                          "value": len(regs), "unit": "1"}],
        })  # fmt: skip
    # the environment of the five largest systems of the most abundant commodity
    by_c: dict = {}
    for f in of_kind(atlas, "mineral_system"):
        for c, v in (f.info.get("inventory") or {}).items():
            if v.get("contained_t"):
                by_c.setdefault(c, []).append((v["contained_t"], f))
    if by_c:
        c = max(sorted(by_c), key=lambda k: len(by_c[k]))
        top = sorted(by_c[c], key=lambda t: (-t[0], t[1].fid))[:5]
        env: dict = {}
        for _, f in top:
            env[f.info.get("environment") or "?"] = env.get(f.info.get("environment") or "?", 0) + 1
        envs = ", ".join(f"{n} — {_ENV_RU.get(e, e)}" for e, n in sorted(env.items()))
        out.append({
            "text": f"Из {len(top)} крупнейших систем с {c} (по содержанию in situ): {envs}.",
            "evidence": [{"feature_id": f.fid, "metric_id": f"contained_t:{c}", "value": v,
                          "unit": "t", "environment": f.info.get("environment")}
                         for v, f in top],
        })  # fmt: skip
    g2 = [f for f in atlas.features if f.kind == "gm_g2"]
    hi = top_k(g2, lambda f: (f.metrics.get("elevation_m") or {}).get("max"), k=1)
    if hi["rows"]:
        row = hi["rows"][0]
        out.append({
            "text": f"Высшая (грубая, средняя по гексу) точка суши {_n(row['value'])} м — "
                    f"в регионе «{row['name']}».",
            "evidence": [{"feature_id": row["feature_id"], "metric_id": "elevation_m.max",
                          "value": row["value"], "unit": "m",
                          "note": "средняя высота гекса, не высота пика"}],
        })  # fmt: skip
    return out


_ENV_RU = {
    "land": "на суше",
    "shelf_seabed": "на шельфе",
    "deep_seabed": "на глубоководном дне",
    "subglacial": "подо льдом",
    "lake": "в озере",
}


def world_summary(atlas, profile: str = "brief", k: int = 5, project=None) -> dict:
    """The world passport shown when no object is selected (and the core of the brief
    export). Cached on the atlas."""
    key = ("_summary", profile, k)
    hit = atlas.__dict__.get("_summary")
    if hit is not None and hit[0] == key:
        return hit[1]
    feats = atlas.features
    dm = domains(atlas)
    land = of_kind(atlas, "continent", "island")
    g2 = [f for f in feats if f.kind == "gm_g2"]
    fam_area: dict = {}
    for f in g2:
        a = _v(f, "dry_land_area_km2") or 0.0
        fam_area[f.info.get("relief_kind")] = fam_area.get(f.info.get("relief_kind"), 0.0) + a
    tot = sum(fam_area.values()) or 1.0
    gmv = getattr(atlas.gm, "validation", {}) or {}
    # land climate and biome composition from the landmass features (disjoint support)
    t_w = [(_v(f, "temperature_c"), (f.metrics.get("temperature_c") or {}).get("valid_area_km2"))
           for f in land]  # fmt: skip
    p_w = [(_v(f, "precip_mm_yr"), (f.metrics.get("precip_mm_yr") or {}).get("valid_area_km2"))
           for f in land]  # fmt: skip
    tm, tc = M.parent_mean([a for a, _ in t_w], [b or 0 for _, b in t_w]) if t_w else (None, None)
    pm, pc = M.parent_mean([a for a, _ in p_w], [b or 0 for _, b in p_w]) if p_w else (None, None)
    biome: dict = {}
    for f in land:
        b = f.metrics.get("biome_composition") or {}
        area = (f.metrics.get("dry_land_area_km2") or {}).get("value") or 0.0
        for nm, sh in (b.get("composition") or {}).items():
            biome[nm] = biome.get(nm, 0.0) + sh * area * (b.get("coverage") or 1.0)
    btot = sum(biome.values()) or 1.0
    commodities: dict = {}
    env_count: dict = {}
    for f in of_kind(atlas, "mineral_system"):
        env_count[f.info.get("environment") or "?"] = env_count.get(
            f.info.get("environment") or "?", 0) + 1  # fmt: skip
        for c, v in (f.info.get("inventory") or {}).items():
            if v.get("contained_t"):
                commodities[c] = commodities.get(c, 0.0) + float(v["contained_t"])
    from .validate import validate

    issues = validate(atlas, project)
    sev: dict = {}
    for i in issues:
        sev[i["severity"]] = sev.get(i["severity"], 0) + 1
    out = {
        "schema_version": atlas.manifest["schema_version"],
        "world": atlas.world,
        "versions": {
            k_: atlas.manifest.get(k_)
            for k_ in ("atlas_version", "product_version", "generator_version")
        },  # fmt: skip
        "scope": "regional window" if not atlas.manifest["grid"]["wrap_x"] else "whole planet",
        "scope_note": atlas.manifest["grid"]["domain"],
        "area_km2": dm,
        "features": counts(atlas),
        "landmasses": top_k(land, lambda f: _v(f, "dry_land_area_km2"), k=k),
        "islands_by_size": _size_classes([f for f in land if f.kind == "island"]),
        "geomorphology": {
            "g2_family_area_share": {
                kk: round(v / tot, 4) for kk, v in sorted(fam_area.items(), key=lambda t: -t[1])
            },
            "coverage_land": gmv.get("counts", {}).get("coverage_g2"),
            "hard_errors": gmv.get("hard", {}),
        },  # fmt: skip
        "marine": top_k(
            of_kind(atlas, "ocean", "sea", "marine_unit"), lambda f: _v(f, "ocean_area_km2"), k=k
        ),  # fmt: skip
        "rivers": top_k(of_kind(atlas, "river"), lambda f: _v(f, "length_km"), k=k),
        "basins": top_k(of_kind(atlas, "basin"), lambda f: _v(f, "area_km2"), k=k),
        "lakes": top_k(of_kind(atlas, "lake"), lambda f: _v(f, "inland_water_area_km2"), k=k),
        "climate_land": {
            "temperature_c": M.value(tm, "degC", "area_weighted_mean_of_landmasses", coverage=tc),
            "precip_mm_yr": M.value(pm, "mm/yr", "area_weighted_mean_of_landmasses", coverage=pc),
        },  # fmt: skip
        "biomes_land_share": {
            kk: round(v / btot, 4) for kk, v in sorted(biome.items(), key=lambda t: -t[1])[:10]
        },
        "minerals": {
            "systems_by_environment": dict(sorted(env_count.items())),
            "top_commodities_t": {
                c: M.finite(v) for c, v in sorted(commodities.items(), key=lambda t: -t[1])[:10]
            },
            "semantics": "in situ, без бортового содержания, не запасы; суммы внутри одного "
            "компонента, между компонентами не складываются",
        },  # fmt: skip
        "hazards": _hazard_status(project),
        "records": records(atlas, k=k),
        "highlights": highlights(atlas),
        "diagnostics": {
            "by_severity": sev,
            "missing_sources": atlas.manifest["missing_sources"],
            "read_only_ok": atlas.manifest["read_only_ok"],
        },  # fmt: skip
    }
    atlas.__dict__["_summary"] = (key, out)
    return out


def _size_classes(islands) -> dict:
    keys = ("< 1 000 км²", "1 000–10 000 км²", "10 000–100 000 км²", "≥ 100 000 км²")
    out = dict.fromkeys(keys, 0)
    for f in islands:
        a = _v(f, "dry_land_area_km2") or 0.0
        out[keys[int(np.searchsorted((1e3, 1e4, 1e5), a, side="right"))]] += 1
    return out


def _hazard_status(p) -> dict:
    try:
        from ..hazards.atlas import PARTS, cached

        if p is None:
            return {"status": "unknown", "reason": "проект недоступен"}
        done = [part for part in PARTS if cached(p, part) is not None]
        return {
            "computed_parts": done,
            "status": "partial" if done else "unknown",
            "reason": None if done else "атлас опасностей не рассчитан (вкладка «Опасности»)",
        }
    except Exception:  # noqa: BLE001
        return {"status": "unknown", "reason": "модуль опасностей недоступен"}
