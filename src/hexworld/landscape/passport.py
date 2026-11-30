"""Passports of natural regions and of arbitrary hex selections (TZ 6.1 §11).

Aggregation follows the physical kind of every quantity: *intensive* values (temperature,
precipitation, relief) are means weighted by the known area of the realm; *extensive*
values (areas, lengths) are sums over disjoint supports; *non-additive* values (river
outlets, unique ids) are listed, never summed along a river or across regions. Missing
inputs are reported as missing (``None``), never as zero. The summary text uses only facts
present in the data.
"""

from __future__ import annotations

import math

import numpy as np

from . import axes as ax
from .atlas import FACET_BASE, UNKNOWN_CLASS

MONTHS = "янв фев мар апр май июн июл авг сен окт ноя дек".split()


def _wmean(v, w):
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    ok = np.isfinite(v) & (w > 0)
    if not ok.any():
        return None
    return float((v[ok] * w[ok]).sum() / w[ok].sum())


def _wquant(v, w, qs):
    """Weighted step-CDF quantiles (the first value whose cumulative weight reaches q)."""
    v = np.asarray(v, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    ok = np.isfinite(v) & (w > 0)
    if not ok.any():
        return {q: None for q in qs}
    o = np.argsort(v[ok], kind="stable")
    vv, ww = v[ok][o], w[ok][o]
    c = np.cumsum(ww)
    out = {}
    for q in qs:
        i = int(np.searchsorted(c, q * c[-1] - 1e-12 * c[-1], side="left"))
        out[q] = float(vv[min(i, vv.size - 1)])
    return out


def selection(atlas, hexes) -> np.ndarray:
    """A selection of hexes as a sorted unique array: overlapping parts count once (T75)."""
    return np.unique(np.asarray(hexes, dtype=np.int64))


def composition_of(atlas, hexes, realm="land"):
    """Area of every class over the selected hexes (realm parts only) and the unknown mass."""
    sup = atlas.supports
    sel = np.zeros(sup["n_hex"], dtype=bool)
    sel[hexes] = True
    dom = sup["domain"]
    if realm == "land":
        rs = dom == ax.D["land"]
    elif realm == "inland_water":
        rs = dom == ax.D["inland_water"]
    elif realm == "marine":
        rs = (dom == ax.D["marine_water"]) | (dom == ax.D["estuary_water"])
    else:
        rs = np.ones(dom.size, dtype=bool)
    m = sel[sup["hex"]] & rs
    cls = sup["cls"][m]
    a = sup["area_km2"][m]
    out: dict[int, float] = {}
    for c, v in zip(cls.tolist(), a.tolist(), strict=True):
        out[c] = out.get(c, 0.0) + v
    return out, m


def diversity(comp: dict) -> dict:
    tot = sum(comp.values())
    unk = comp.get(UNKNOWN_CLASS, 0.0)
    known = {k: v for k, v in comp.items() if k != UNKNOWN_CLASS and v > 0}
    if tot <= 0:
        return {
            "types": 0,
            "shannon_h": None,
            "effective_types": None,
            "simpson": None,
            "known_coverage": None,
        }
    p = np.array([v / tot for v in known.values()])
    h = float(-(p * np.log(p)).sum()) if p.size else 0.0
    kt = tot - unk
    pk = np.array([v / kt for v in known.values()]) if kt > 0 else np.zeros(0)
    hk = float(-(pk * np.log(pk)).sum()) if pk.size else 0.0
    return {
        "types": len(known),
        "shannon_h": h,
        "shannon_h_known_conditional": hk,
        "effective_types": math.exp(hk),
        "simpson": float(1.0 - (p * p).sum()),
        "known_coverage": kt / tot,
    }


def passport(
    project, atlas, hexes, realm="land", title=None, record=None, hydrography=None
) -> dict:
    hexes = selection(atlas, hexes)
    lay = project.layout
    n = lay.width * lay.height
    L = project.hydro.layers
    comp, msk = composition_of(atlas, hexes, realm)
    sup = atlas.supports
    area_realm = float(sum(comp.values()))
    hx_all = sup["hex"]
    a_sup = sup["area_km2"]
    sel = np.zeros(n, dtype=bool)
    sel[hexes] = True
    land_area = float(a_sup[sel[hx_all] & (sup["domain"] == ax.D["land"])].sum())
    water_area = float(a_sup[sel[hx_all] & (sup["domain"] == ax.D["inland_water"])].sum())
    sea_area = float(
        a_sup[
            sel[hx_all]
            & ((sup["domain"] == ax.D["marine_water"]) | (sup["domain"] == ax.D["estuary_water"]))
        ].sum()
    )
    unknown_area = float(comp.get(UNKNOWN_CLASS, 0.0))
    top = sorted(((c, v) for c, v in comp.items() if c != UNKNOWN_CLASS), key=lambda t: -t[1])
    hxa, hya = lay.centers()
    hxr, hyr = hxa.ravel(), hya.ravel()
    w_hex = np.bincount(hx_all[msk], weights=a_sup[msk], minlength=n)[hexes]
    cx = _wmean(hxr[hexes], w_hex)
    cy = _wmean(hyr[hexes], w_hex)
    rep = (
        int(hexes[np.argmin(np.hypot(hxr[hexes] - (cx or 0), hyr[hexes] - (cy or 0)))])
        if hexes.size
        else None
    )
    from ..hydrography.geometry import _nbr_table

    nbr = _nbr_table(lay)
    nb = nbr[hexes]
    outside = (nb >= 0) & ~sel[np.maximum(nb, 0)]
    border_len = float(outside.sum() * lay.spacing_km / math.sqrt(3.0))
    col, row = hexes % lay.width, hexes // lay.width
    clipped = bool(
        ((col == 0) | (row == 0) | (col == lay.width - 1) | (row == lay.height - 1)).any()
    )
    # relief: land TU heights (joint, area weighted) where known, else hex heights
    # heights above the world's own sea level (the model datum is not the shoreline)
    z_hex = np.asarray(L["elevation_m"]).ravel() - float(project.current_sea_level_m or 0.0)
    land_m = msk & (sup["domain"] == ax.D["land"])
    zq = _wquant(z_hex[hx_all[land_m]], a_sup[land_m], (0.05, 0.25, 0.5, 0.75, 0.95))
    terr = {}
    cat = atlas.catalog
    for code, v in zip(
        sup["codes"]["terrain"][land_m].tolist(), a_sup[land_m].tolist(), strict=True
    ):
        name = cat.value("terrain", code)
        terr[name] = terr.get(name, 0.0) + v
    meso = _wmean(atlas.morph["meso_relief_m"].ravel()[hexes], w_hex)
    gentle = _wmean(atlas.morph["gentle_fraction"].ravel()[hexes], w_hex)

    def shares(axis, m=land_m):
        d = {}
        for code, v in zip(sup["codes"][axis][m].tolist(), a_sup[m].tolist(), strict=True):
            nm = cat.value(axis, code)
            d[nm] = d.get(nm, 0.0) + v
        t = sum(d.values())
        return {k: v / t for k, v in sorted(d.items(), key=lambda kv: -kv[1])} if t > 0 else {}

    # climate (area weighted monthly means of the land part)
    tm = np.asarray(project.env.monthly["temperature_monthly_c"]).reshape(12, n)[:, hexes]
    pm = np.asarray(project.env.monthly["precip_monthly_mm"]).reshape(12, n)[:, hexes]
    t_month = [_wmean(tm[m_], w_hex) for m_ in range(12)]
    p_month = [_wmean(pm[m_], w_hex) for m_ in range(12)]
    ai = _wmean(atlas.supports["aridity"][land_m], a_sup[land_m])
    # hydrology: channel length, lakes, outlets (never summed along a river)
    rivers = {}
    if hydrography is not None:
        ch = hydrography.channel & sel
        rivers["channel_length_km"] = float(ch.sum() * lay.spacing_km)
        rc = hydrography.receiver
        q = hydrography.q if hydrography.q is not None else np.zeros(n)
        out_cells = np.nonzero(ch & ~sel[rc])[0]
        outl = sorted(((float(q[c]), int(c)) for c in out_cells.tolist()), reverse=True)[:5]
        rivers["outflows_m3s"] = [
            {
                "cell": c,
                "q_m3s": v,
                "river": hydrography.display_name(
                    int(hydrography.reaches[int(hydrography.reach_of_cell[c])]["river"])
                )
                if hydrography.reach_of_cell[c] >= 0
                else None,
            }
            for v, c in outl
        ]
        systems = np.unique(hydrography.system_of_cell[hexes])
        rivers["river_systems"] = int((systems >= 0).sum())
        if land_area > 0:
            rivers["river_density_km_per_km2"] = rivers["channel_length_km"] / land_area
    lake_ids = np.unique(np.asarray(L["lake_id"]).ravel()[hexes])
    lakes = [int(x) for x in lake_ids.tolist() if x >= 0]
    # cryosphere and ecology
    ice = shares("ice")
    cover = shares("cover")
    B = project.biomes.layers
    npp = _wmean(np.asarray(B.get("productivity_index", np.full(n, np.nan))).ravel()[hexes], w_hex)
    bio_a = _wmean(
        np.asarray(B.get("actual_biomass_kg_c_m2", np.full(n, np.nan))).ravel()[hexes], w_hex
    )
    bio_p = _wmean(
        np.asarray(B.get("potential_biomass_kg_c_m2", np.full(n, np.nan))).ravel()[hexes], w_hex
    )
    # coast
    sh = atlas.shoreline
    in_sel = sel[sh["land_hex"]]
    coast = {}
    for c_, ln in zip(
        sh["primary"][in_sel].tolist(), sh["length_km"][in_sel].tolist(), strict=True
    ):
        name = cat.rules[c_].label_ru if c_ >= 0 else "тип берега не определён"
        coast[name] = coast.get(name, 0.0) + ln
    # resources: unique ids of bodies in the region (no tonnage invented, T64)
    deposits = []
    R = getattr(project, "resources", None)
    if R is not None and "hex_offsets" in R.catalog:
        off = R.catalog["hex_offsets"]
        idx = (
            np.concatenate([R.catalog["hex_bodies"][int(off[h]) : int(off[h + 1])] for h in hexes])
            if hexes.size
            else []
        )
        for i in sorted(set(np.asarray(idx, dtype=np.int64).tolist()))[:50]:
            b = R.catalog["bodies"][int(i)]
            deposits.append(b.get("body_id") or b.get("deposit_id") or str(i))
    div = diversity(comp)
    rec = record or {}
    out = {
        "identification": {
            "id": rec.get("id"),
            "level": rec.get("level"),
            "realm": realm,
            "parent": rec.get("parent"),
            "children": len(rec.get("children", [])),
            "title": title,
            "snapshot": atlas.source_hash[:16],
            "profile": atlas.profile_hash,
            "area_km2": area_realm,
            "land_km2": land_area,
            "inland_water_km2": water_area,
            "sea_km2": sea_area,
            "unknown_km2": unknown_area,
            "hexes": int(hexes.size),
            "dominant": atlas.class_id(top[0][0]) if top else None,
            "dominant_label": atlas.class_label(top[0][0]) if top else None,
            "dominant_share": (top[0][1] / area_realm) if top and area_realm > 0 else None,
            "mosaic": bool(
                top
                and (
                    top[0][1] / max(area_realm, 1e-9)
                    < atlas.profile["mosaic"]["min_dominant_fraction"]
                )
            ),
        },
        "geometry": {
            "centroid_km": (cx, cy),
            "representative_hex": rep,
            "boundary_km": border_len,
            "envelope_km": (
                float(hxr[hexes].min()),
                float(hyr[hexes].min()),
                float(hxr[hexes].max()),
                float(hyr[hexes].max()),
            )
            if hexes.size
            else None,
            "clipped": clipped,
            "geometry": "hex edges (coarse)",
        },
        "relief": {
            "z_quantiles_m": zq,
            "meso_relief_m": meso,
            "gentle_share": gentle,
            "terrain": {
                k: v / max(land_area, 1e-9) for k, v in sorted(terr.items(), key=lambda kv: -kv[1])
            },
        },
        "geology": {
            "bedrock": shares("bedrock"),
            "substrate": shares("substrate"),
            "genesis": shares("genesis"),
        },
        "hydrology": {**rivers, "lakes": lakes, "hydro_regime": shares("hydro")},
        "climate": {
            "t_monthly_c": t_month,
            "p_monthly_mm": p_month,
            "t_annual_c": _wmean(np.nanmean(tm, axis=0), w_hex) if hexes.size else None,
            "p_annual_mm": sum(v for v in p_month if v is not None)
            if any(v is not None for v in p_month)
            else None,
            "aridity_p_over_pet": ai,
            "climate": shares("climate"),
            "moisture": shares("moisture"),
        },
        "ecology": {
            "cover": cover,
            "productivity_index": npp,
            "biomass_actual_kg_c_m2": bio_a,
            "biomass_potential_kg_c_m2": bio_p,
            "basis": "5.0 potential classes; 5.3 actual state",
        },
        "cryosphere": {"ice": ice},
        "coast": {
            "length_km_by_type": coast,
            "support": sh["support"],
            "measurement_scale_km": sh["measurement_scale_km"],
        },
        "resources": {
            "bodies": deposits,
            "note": "ids of bodies in the hexes; masses are not allocated to regions",
        },
        "integral": {
            **div,
            "classes": [
                {
                    "id": atlas.class_id(c),
                    "label": atlas.class_label(c),
                    "area_km2": v,
                    "share": v / max(area_realm, 1e-9),
                }
                for c, v in top[:8]
            ],
        },
    }
    out["summary"] = summary_text(out, atlas)
    return out


def summary_text(p: dict, atlas) -> str:
    """Deterministic template from supported facts only (no invented history or names)."""
    idn, rel, cl, eco = p["identification"], p["relief"], p["climate"], p["ecology"]
    parts = []
    if idn["dominant_label"]:
        lab = idn["dominant_label"]
        parts.append(
            f"{lab}: {100 * (idn['dominant_share'] or 0):.0f} % площади"
            + (" (мозаика)" if idn["mosaic"] else "")
        )
    for c in p["integral"]["classes"][1:4]:
        parts.append(f"{c['label'].lower()} {100 * c['share']:.0f} %")
    if idn["unknown_km2"] > 0 and idn["area_km2"] > 0:
        parts.append(f"неизвестно {100 * idn['unknown_km2'] / idn['area_km2']:.0f} %")
    s = "; ".join(parts) + "."
    if rel["meso_relief_m"] is not None:
        s += f" Перепад высот на 100 км ≈ {rel['meso_relief_m']:.0f} м."
    if cl["t_annual_c"] is not None:
        s += f" Средняя температура {cl['t_annual_c']:.1f} °C"
        if cl["p_annual_mm"] is not None:
            s += f", осадки {cl['p_annual_mm']:.0f} мм/год"
        s += "."
    gen = p["geology"]["genesis"]
    known_gen = {k: v for k, v in gen.items() if k not in ("unknown", "not_applicable")}
    if known_gen:
        k, v = next(iter(sorted(known_gen.items(), key=lambda kv: -kv[1])))
        from .atlas import TOKEN_RU

        s += (
            f" Происхождение «{TOKEN_RU['genesis'].get(k, k)}» подтверждено для "
            f"{100 * v:.0f} % площади."
        )
    s += (
        " Положение участков внутри гекса не разрешено (доли терраин-юнитов)."
        if atlas.supports["tu"].max() >= 0
        else ""
    )
    del eco
    return s


def region_passport(project, atlas, level: int, index: int, hydrography=None) -> dict:
    rec = atlas.regions["levels"][level]["records"][index]
    realm = rec["realm"]
    labels = atlas.regions["labels"][realm][level]
    hexes = np.nonzero(labels == index)[0]
    title = region_title(atlas, rec)
    return passport(project, atlas, hexes, realm, title=title, record=rec, hydrography=hydrography)


LEVEL_RU = {
    1: "ландшафтная единица",
    2: "природный район",
    3: "природная провинция",
    4: "природная область",
    5: "природная страна",
}


def region_title(atlas, rec) -> str:
    """Neutral deterministic name: dominant class + level + anchor coordinates of the
    representative hex (no invented toponym)."""
    c = rec.get("dominant_class")
    lab = atlas.class_label(c) if c is not None else "без данных"
    if c is not None and c >= FACET_BASE:
        lab = atlas.class_label(c)
    w = atlas.shape[1]
    h = rec["rep_hex"]
    return f"{lab} — {LEVEL_RU.get(rec['level'], 'район')} у гекса {h % w},{h // w}"
