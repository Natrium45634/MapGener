"""FeatureAdapter of Toponymy 2.0 (TZ §4): normalised inputs from existing TSG objects.

The object set is exactly what TSG already names (legacy ``named`` objects and map labels):
landmasses, oceans and seas, named lakes and rivers (tributaries by the ``flows_to``
relation), mountain systems, map-label deserts and glaciers, named G1/G2 landform regions,
archipelagos and named river basins. Nothing new is created; nothing is read from more than
the finished geography. Metrics are flattened from the atlas registry; a missing value stays
``None`` (never zero)."""

from __future__ import annotations

import math

import numpy as np

from .evidence import biome_shares

TYPE_ORDER = {"continent": 0, "ocean": 1, "island": 2, "sea": 3, "mountain_system": 4,
              "river": 5, "lake": 6, "tributary": 7, "glacier": 8, "desert": 9, "region": 10,
              "archipelago": 11, "basin": 12}  # fmt: skip


def _region_terms() -> dict:
    from .data import load

    return load()["generics"]["region_terms"]


def _v(metrics, key, field="value"):
    m = metrics.get(key)
    if isinstance(m, dict):
        x = m.get(field)
    else:
        x = m
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _flat(f) -> dict:
    m = f.metrics or {}
    info = f.info if isinstance(f.info, dict) else {}
    out = {
        "area_km2": _v(m, "area_km2")
        or (float(info["area_km2"]) if info.get("area_km2") else None),
        "length_km": _v(m, "length_km")
        or (float(info["length_km"]) if info.get("length_km") else None),
        "elev_mean": _v(m, "elevation_m"),
        "temp_mean": _v(m, "temperature_c"),
        "aridity": _v(m, "aridity_index"),
        "precip_mm_yr": _v(m, "precip_mm_yr"),
        "depth_m": _v(m, "water_depth_m"),
        "sea_ice_months": _v(m, "sea_ice_months"),
        "discharge_m3s": _v(m, "discharge_m3s"),
        "max_depth_m": float(info["max_depth_m"]) if info.get("max_depth_m") is not None else None,
    }
    dry = _v(m, "dry_land_area_km2")
    ice = _v(m, "ice_covered_land_km2")
    out["ice_frac"] = ice / dry if (ice is not None and dry) else None
    drop, ln = _v(m, "drop_m"), out["length_km"]
    out["gradient"] = drop / ln if (drop is not None and ln) else None
    bc = m.get("biome_composition")
    out["biomes"] = biome_shares(bc.get("composition") if isinstance(bc, dict) else None)
    if f.kind == "volcano":
        out["last_eruption_bp"] = _v(m, "last_eruption_years_bp")
    return out


def _bearing_ev(dx, dy, referent, rule):
    return {
        "predicate": "relation:bearing",
        "field": "anchor offset km",
        "value": [round(dx), round(dy)],
        "referent": referent,
        "rule": rule,
        "rule_version": "evidence/1",
    }


def _bearing_sem(dx: float, dy: float):
    """Cardinal direction of an offset in map km (y grows southwards on the map)."""
    if abs(dx) >= abs(dy):
        return "east" if dx > 0 else "west"
    return "south" if dy > 0 else "north"


def collect(project, atlas=None) -> list[dict]:
    """Naming contexts of the objects TSG names, in no particular order (the engine sorts)."""
    if atlas is None:
        from ...atlas.build import build_atlas

        atlas = build_atlas(project)
    a = atlas
    lay = project.layout
    W = int(lay.width)
    cx, cy = lay.centers()
    cx = np.asarray(cx, np.float64).ravel()
    cy = np.asarray(cy, np.float64).ravel()
    feats = a.features
    out: list[dict] = []
    by_idx: dict = {}

    def xy(f):
        if f.anchor is None:
            return None
        c, r = f.anchor
        k = int(r) * W + int(c)
        return float(cx[k]), float(cy[k])

    def base(f, ftype, label=None):
        ctx = {
            "feature_id": f.fid,
            "feature_type": ftype,
            "atlas_idx": f.idx,
            "scheme": f.scheme,
            "anchor_hex": tuple(int(x) for x in f.anchor) if f.anchor else None,
            "xy_km": xy(f),
            "legacy_name": (f.info or {}).get("legacy_name") or f.name,
            "label": label,
            "metrics": _flat(f),
        }
        by_idx[f.idx] = ctx
        return ctx

    rel = a.relations
    # volcano counts per containing feature (for «вулканический» evidence)
    volc: dict = {}
    for r in rel:
        if r["rel"] == "located_in" and feats[r["a"]].kind == "volcano":
            volc[r["b"]] = volc.get(r["b"], 0) + 1
    landmass_of_idx = {}
    for f in feats:
        k = f.kind
        src = f.source or {}
        if k in ("continent", "island"):
            ctx = base(f, k, ("landmass", int(src.get("id"))))
            landmass_of_idx[int(src.get("id"))] = f.idx
            out.append(ctx)
        elif k in ("ocean", "sea") and f.named:
            ref = int(str(src.get("id")).split(":")[1])
            out.append(base(f, k, (k, ref)))
        elif k == "lake" and f.named:
            out.append(base(f, "lake", ("lake", int(src.get("id")))))
        elif k == "mountain_system" and f.named:
            out.append(base(f, "mountain_system", ("mountains", int(src.get("id")))))
        elif k == "river" and f.named:
            rid = (f.info or {}).get("river_id")
            ctx = base(f, "river", ("river", int(rid)) if rid is not None else None)
            ctx["river_id"] = rid
            out.append(ctx)
        elif k in ("gm_g1", "gm_g2") and f.named:
            ctx = base(f, "region")
            info = f.info or {}
            term = str(info.get("term") or f.name.split(" ")[0]).lower()
            meta = _region_terms().get(term, {"gender": "m", "en": "Region", "compound": True})
            ctx["term"] = term
            ctx["term_gender"] = meta["gender"]
            ctx["term_en"] = meta["en"]
            ctx["term_compound"] = bool(meta.get("compound")) or " " in term
            ctx["gm_id"] = info.get("gm_id")
            out.append(ctx)
        elif k == "archipelago":
            ctx = base(f, "archipelago")
            out.append(ctx)
        elif k == "basin" and f.named:
            out.append(base(f, "basin"))
    for c in out:
        c["metrics"]["volcanoes"] = volc.get(c["atlas_idx"])
    # tributaries, inflow rivers, basins' trunks, archipelago members
    for r in rel:
        ra, rb = by_idx.get(r["a"]), by_idx.get(r["b"])
        if r["rel"] == "flows_to" and ra and rb and ra["feature_type"] in ("river", "tributary"):
            ra["feature_type"] = "tributary"
            qa, qb = ra["metrics"].get("discharge_m3s"), rb["metrics"].get("discharge_m3s")
            ra["anchor_feature"] = rb["feature_id"]
            ra["anchor_relation"] = "tributary_of"
            if qa is not None and qb and qa < 0.5 * qb:
                ev = {
                    "predicate": "relation:smaller_than",
                    "field": "discharge_m3s",
                    "value": [round(qa, 1), round(qb, 1)],
                    "rule": "discharge < 0.5 of the main river",
                    "rule_version": "evidence/1",
                }
                ra["pair"] = ("small", ev)
        elif r["rel"] == "mouth_in" and ra and rb and rb["feature_type"] == "lake":
            q = ra["metrics"].get("discharge_m3s") or 0.0
            if q > rb.get("_inflow_q", -1.0):
                rb["_inflow_q"] = q
                rb["anchor_feature"] = ra["feature_id"]
                rb["anchor_relation"] = "inflow_river"
        elif r["rel"] == "member_of" and ra and rb and rb["feature_type"] == "archipelago":
            rb["metrics"]["n_members"] = (rb["metrics"].get("n_members") or 0) + 1
            ar = ra["metrics"].get("area_km2") or 0.0
            if ar > rb.get("_big", -1.0):
                rb["_big"] = ar
                rb["anchor_feature"] = ra["feature_id"]
                rb["anchor_relation"] = "main_island"
    river_by_id = {c["river_id"]: c for c in out if c.get("river_id") is not None}
    for c in out:
        c.pop("_inflow_q", None)
        c.pop("_big", None)
        f = feats[c["atlas_idx"]]
        if c["feature_type"] == "basin":
            trunk = (f.info or {}).get("trunk_river")
            g = river_by_id.get(trunk)
            if g is not None:
                c["anchor_feature"] = g["feature_id"]
                c["anchor_relation"] = "basin_of"
    # landmass of objects by their anchor hex (deserts, glaciers, mountains, regions, seas)
    lm_lab = a.schemes.get("landmass")
    lm_feat = {}
    for c in out:
        if c["feature_type"] in ("continent", "island"):
            lm_feat[c["atlas_idx"]] = c
    for c in out:
        if (
            c["feature_type"] in ("mountain_system", "region")
            and c.get("anchor_hex")
            and lm_lab is not None
        ):
            col, row = c["anchor_hex"]
            li = int(lm_lab[row * W + col])
            lc = lm_feat.get(li)
            if lc is not None:
                c.setdefault("anchor_feature", lc["feature_id"])
                c.setdefault("anchor_relation", "located_in_landmass")
                if c["feature_type"] == "region" and lc.get("xy_km") and c.get("xy_km"):
                    dx = c["xy_km"][0] - lc["xy_km"][0]
                    dy = c["xy_km"][1] - lc["xy_km"][1]
                    size = (lc["metrics"].get("area_km2") or 0.0) ** 0.5
                    if size and math.hypot(dx, dy) > 0.3 * size:
                        sem = _bearing_sem(dx, dy)
                        rule = "offset > 0.3 sqrt(area) of the landmass, cardinal sector"
                        c["pair"] = (sem, _bearing_ev(dx, dy, lc["feature_id"], rule))
    # islands near a much larger landmass: directional pair («Южный Скель»)
    lms = [c for c in out if c["feature_type"] in ("continent", "island") and c.get("xy_km")]
    for c in lms:
        if c["feature_type"] != "island":
            continue
        ar = c["metrics"].get("area_km2") or 0.0
        best = None
        for d in lms:
            ad = d["metrics"].get("area_km2") or 0.0
            if d is c or ad < 8.0 * max(ar, 1.0):
                continue
            dist = math.hypot(c["xy_km"][0] - d["xy_km"][0], c["xy_km"][1] - d["xy_km"][1])
            if dist < 1.2 * ad**0.5 and (best is None or dist < best[0]):
                best = (dist, d)
        if best:
            d = best[1]
            dx, dy = c["xy_km"][0] - d["xy_km"][0], c["xy_km"][1] - d["xy_km"][1]
            c["anchor_feature"] = d["feature_id"]
            c["anchor_relation"] = "near_landmass"
            rule = "island near a landmass >= 8x larger, cardinal sector"
            c["pair"] = (_bearing_sem(dx, dy), _bearing_ev(dx, dy, d["feature_id"], rule))
    # seas: the landmass with the most adjacent coast (nearest anchor among landmasses)
    for c in out:
        if c["feature_type"] == "sea" and c.get("xy_km") and lms:
            d = min(lms, key=lambda d: (math.hypot(c["xy_km"][0] - d["xy_km"][0],
                                                   c["xy_km"][1] - d["xy_km"][1])
                                        / max((d["metrics"].get("area_km2") or 1.0) ** 0.5, 1.0),
                                        d["feature_id"]))  # fmt: skip
            c["anchor_feature"] = d["feature_id"]
            c["anchor_relation"] = "nearest_landmass"
    # map-label deserts and glaciers (no atlas object; the label is the object)
    try:
        from ...names import place_labels

        labels = [
            lab for lab in place_labels(project, legacy=True) if lab.kind in ("desert", "ice")
        ]
    except Exception:  # noqa: BLE001 - labels need biomes; a world without them has none
        labels = []
    mt_lab = a.schemes.get("mountain")
    mt_feat = {c["atlas_idx"]: c for c in out if c["feature_type"] == "mountain_system"}
    for lab in labels:
        k = int(np.argmin((cx - lab.x_km) ** 2 + (cy - lab.y_km) ** 2))
        row, col = divmod(k, W)
        ftype = "desert" if lab.kind == "desert" else "glacier"
        ctx = {
            "feature_id": f"label:{lab.kind}:{lab.ref}",
            "feature_type": ftype,
            "atlas_idx": None,
            "scheme": None,
            "anchor_hex": (col, row),
            "xy_km": (float(lab.x_km), float(lab.y_km)),
            "legacy_name": lab.title_ru,
            "label": (lab.kind, int(lab.ref)),
            "metrics": {"area_km2": float(lab.size_km) ** 2},
        }
        anchor = None
        if ftype == "glacier" and mt_lab is not None:
            anchor = mt_feat.get(int(mt_lab[k]))
        if anchor is None and lm_lab is not None:
            anchor = lm_feat.get(int(lm_lab[k]))
        if anchor is not None:
            ctx["anchor_feature"] = anchor["feature_id"]
            ctx["anchor_relation"] = "located_in"
        out.append(ctx)
    _representations(a, by_idx)
    _tephra(project, a, out)
    for c in out:
        m = c["metrics"]
        size = m.get("area_km2") or m.get("discharge_m3s") or m.get("length_km") or 0.0
        c["stable_priority"] = (
            TYPE_ORDER.get(c["feature_type"], 99),
            -round(float(size), 3),
            c["feature_id"],
        )
    return out


#: Jaccard of hexes above which a G2 region and its G1 parent are one physical area
REPRESENTATION_JACCARD = 0.9


def _representations(atlas, by_idx) -> None:
    """A G2 landform region that covers the same hexes as its G1 parent (``parent_of``,
    Jaccard >= 0.9) is one physical object on two levels: ``representation_of`` (TZ 2.1
    §3.1). Overlap alone, or the same name, never links two objects."""
    g1, g2 = atlas.schemes.get("g1"), atlas.schemes.get("g2")
    links = [(r["a"], r["b"]) for r in atlas.relations if r["rel"] == "parent_of"]
    if g1 is None or g2 is None or not links:
        return
    g1 = np.asarray(g1).ravel().astype(np.int64)
    g2 = np.asarray(g2).ravel().astype(np.int64)
    n1 = np.bincount(g1[g1 >= 0]) if (g1 >= 0).any() else np.zeros(0, np.int64)
    n2 = np.bincount(g2[g2 >= 0]) if (g2 >= 0).any() else np.zeros(0, np.int64)
    ok = (g1 >= 0) & (g2 >= 0)
    M = int(g2.max()) + 1 if g2.size else 1
    keys, cnt = np.unique(g1[ok] * M + g2[ok], return_counts=True)
    inter = dict(zip(keys.tolist(), cnt.tolist(), strict=True))
    for pa, ch in links:
        cp, cc = by_idx.get(pa), by_idx.get(ch)
        if not (cp and cc and cp["feature_type"] == "region" and cc["feature_type"] == "region"):
            continue
        if cp.get("scheme") != "g1" or cc.get("scheme") != "g2":
            continue
        if pa >= n1.size or ch >= n2.size:
            continue
        i = inter.get(pa * M + ch, 0)
        u = int(n1[pa]) + int(n2[ch]) - i
        if u > 0 and i / u >= REPRESENTATION_JACCARD:
            cc["representation_of"] = cp["feature_id"]
            cc["representation_jaccard"] = round(i / u, 4)


def _tephra(project, atlas, out) -> None:
    """Share of each object's hexes under >= 1 cm of tephra (``tephra_frac``) and the hex
    count it is taken over; ``None`` when the world has no tephra layer (unknown, not 0)."""
    from .evidence import TEPHRA_MIN_M

    try:
        from ...data_export import _layer

        t = _layer(project, "tephra_thickness_m")
    except Exception:  # noqa: BLE001 - a world without volcanism has no layer
        t = None
    if t is None:
        return
    hit_mask = np.nan_to_num(np.asarray(t, np.float64).ravel(), nan=0.0) >= TEPHRA_MIN_M
    by_scheme: dict = {}
    for c in out:
        if c.get("scheme") and c.get("atlas_idx") is not None:
            by_scheme.setdefault(c["scheme"], []).append(c)
    for scheme, cs in by_scheme.items():
        lab = atlas.schemes.get(scheme)
        if lab is None:
            continue
        lab = np.asarray(lab).ravel().astype(np.int64)
        if lab.size != hit_mask.size:
            continue
        v = lab >= 0
        if not v.any():
            continue
        n = int(lab.max()) + 1
        tot = np.bincount(lab[v], minlength=n)
        hit = np.bincount(lab[v & hit_mask], minlength=n)
        for c in cs:
            i = c["atlas_idx"]
            if 0 <= i < n and tot[i] > 0:
                c["metrics"]["tephra_frac"] = float(hit[i] / tot[i])
                c["metrics"]["tephra_cells"] = int(tot[i])
