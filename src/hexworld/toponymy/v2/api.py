"""Project-level operations of Toponymy 2.0 (TZ §12, §13): run over a saved world, preview,
regenerate, rename, lock, unlock, restore an alias.

The v2 registry lives in ``project.toponymy["v2"]`` and is saved with ``toponymy.json``. The
physical layers are only read. Every operation that changes names works on a copy and
swaps it in at the end (an error leaves the previous registry intact); preview never
writes."""

from __future__ import annotations

import copy
import time
from dataclasses import dataclass, field

import numpy as np

from .adapter import collect
from .engine import Engine, NamingExhausted, config_hash, normalise_config
from .provinces import build as build_provinces
from .rng import ALGORITHM_VERSION, derive_name_seed

SCHEMA = "toponymy-v2-registry/1"
PRESERVED_SOURCES = ("user_supplied", "manual")
#: registry slot of each engine in ``project.toponymy`` (Toponymy 2.1 keeps its own snapshot;
#: the v2 snapshot of an old world is never rewritten by a 2.1 run)
SLOTS = {"v2": "v2", "v2.1": "v2_1"}


def registry(project, engine: str | None = None) -> dict | None:
    """Registry of ``engine`` (``"v2"``/``"v2.1"``), or the displayed one: the active
    snapshot (``active_engine`` first), else the v2 snapshot, else the 2.1 one."""
    reg = getattr(project, "toponymy", None)
    if not isinstance(reg, dict):
        return None
    if engine is not None:
        r = reg.get(SLOTS[engine])
        return r if isinstance(r, dict) else None
    ae = reg.get("active_engine")
    order = ([ae] if ae in SLOTS else []) + ["v2", "v2.1"]
    for e in order:
        r = reg.get(SLOTS[e])
        if isinstance(r, dict) and r.get("active"):
            return r
    for e in ("v2", "v2.1"):
        r = reg.get(SLOTS[e])
        if isinstance(r, dict):
            return r
    return None


def engine_of(reg: dict | None) -> str:
    return (reg or {}).get("engine") or "v2"


def is_active(project) -> bool:
    r = registry(project)
    return bool(r and r.get("active") and r.get("records"))


def _layer(project, name):
    try:
        from ...data_export import _layer as get

        return get(project, name)
    except Exception:  # noqa: BLE001 - elevation is optional for provinces
        return None


def _terrain_classes(project, land, elev) -> np.ndarray:
    """Terrain class of every hex for the soft affinity of a mixed style (index into
    :data:`styles.TERRAIN_CLASSES`): mountain (>= 1500 m), foothill (600-1500 m), forest
    (tree canopy >= 0.4), steppe (grass >= 0.4 with little tree cover), else other."""
    n = land.size
    cls = np.zeros(n, np.int8)
    bio = getattr(project, "biomes", None)
    layers = getattr(bio, "layers", None) or {}

    def get(name):
        v = layers.get(name)
        return None if v is None else np.asarray(v, np.float64).ravel()[:n]

    tree = get("tree_canopy_fraction")
    c3, c4 = get("pft_grass_c3"), get("pft_grass_c4")
    if tree is not None:
        cls[np.nan_to_num(tree) >= 0.4] = 3
        if c3 is not None and c4 is not None:
            grass = np.nan_to_num(c3) + np.nan_to_num(c4)
            cls[(grass >= 0.4) & (np.nan_to_num(tree) < 0.2)] = 4
    if elev is not None:
        e = np.nan_to_num(elev)
        cls[(e >= 600.0) & (e < 1500.0) & (cls == 0)] = 2
        cls[e >= 1500.0] = 1
    cls[~land] = 0
    return cls


def _provinces_fn(project, atlas, contexts):
    lay = project.layout
    W, H = int(lay.width), int(lay.height)
    land = np.asarray(atlas.land_mask, bool).ravel()
    elev = _layer(project, "elevation_m")
    elev = None if elev is None else np.asarray(elev, np.float64).ravel()
    wrap = getattr(getattr(project, "config", None), "mode", "") == "planet"
    lm = atlas.schemes.get("landmass")

    def fn(profiles, seed, cfg):
        aff = cfg.get("_affinity")
        terrain = _terrain_classes(project, land, elev) if aff else None
        prov = build_provinces(land, elev, W, H, profiles, seed, cfg["naming_mode"],
                               cfg["regionality"], wrap, lm, terrain=terrain,
                               affinity=aff)  # fmt: skip
        coarse = prov.coarse_index()
        prim = prov.primary[coarse]
        cell_of = {}
        # majority coarse cell of each object over its own hexes (one pass per scheme)
        by_scheme: dict = {}
        for c in contexts:
            if c.get("scheme") and c.get("atlas_idx") is not None:
                by_scheme.setdefault(c["scheme"], []).append(c)
        for scheme, cs in by_scheme.items():
            lab = atlas.schemes.get(scheme)
            if lab is None:
                continue
            lab = np.asarray(lab).ravel()
            ok = (lab >= 0) & (prim >= 0)
            if not ok.any():
                continue
            P = max(len(prov.centre_profile), 1)
            pair = lab[ok].astype(np.int64) * P + prim[ok]
            cnt = np.bincount(pair)
            want = {c["atlas_idx"] for c in cs}
            best: dict = {}
            for v in np.flatnonzero(cnt):
                f, p = divmod(int(v), P)
                if f in want and (f not in best or cnt[v] > best[f][0]):
                    best[f] = (int(cnt[v]), p)
            for c in cs:
                if c["atlas_idx"] in best:
                    p = best[c["atlas_idx"]][1]
                    cell_of[c["feature_id"]] = int(prov.centre_cell[p])
        for c in contexts:
            if c["feature_id"] in cell_of:
                continue
            col, row = c.get("anchor_hex") or (0, 0)
            cell_of[c["feature_id"]] = prov.coarse_of(col, row)
        return prov, cell_of

    return fn


def _preserved(project, old: dict | None) -> dict:
    """Records that a run must keep: locked or user-supplied v2 names, and manual names of
    the 6.1.3 registry (keyed ``label:<kind>:<ref>``)."""
    keep = {}
    for fid, r in ((old or {}).get("records") or {}).items():
        if r.get("locked") or r.get("source") in PRESERVED_SOURCES:
            keep[fid] = r
    return keep


def generate(project, cfg: dict | None = None, *, scope: str = "missing", ids=None,
             types=None, preview: bool = False, atlas=None, report=None) -> dict:  # fmt: skip
    """Name the world's objects with v2.

    ``scope``: ``missing`` (only objects without a v2 record), ``all_unlocked`` (every
    unlocked generated record is regenerated), ``selected`` (``ids`` and/or ``types``).
    Returns ``{"registry", "diff", "engine"}``; with ``preview`` the project is unchanged."""
    t0 = time.perf_counter()
    engine = (cfg or {}).get("naming_engine")
    if engine not in SLOTS:  # a v2 call stays v2 (old callers pass no engine)
        engine = "v2"
    old = registry(project, engine)
    base_cfg = dict((old or {}).get("config") or {})
    base_cfg.update(cfg or {})
    base_cfg["naming_engine"] = engine
    c = normalise_config(base_cfg)
    contexts = collect(project, atlas)
    if atlas is None:
        from ...atlas.build import build_atlas

        atlas = build_atlas(project)
    keep = _preserved(project, old)
    if engine == "v2.1" and old is None:  # user names of the v2 snapshot carry over
        keep = _preserved(project, registry(project, "v2"))
    records_old = dict((old or {}).get("records") or {})
    if old and old.get("name_seed") and not c["name_seed"] and not (cfg or {}).get("name_seed"):
        c["name_seed"] = old["name_seed"]
    select = None
    if scope == "missing":
        keep_all = {fid: r for fid, r in records_old.items() if fid not in keep}
        occupied = {**keep_all, **keep}
    elif scope == "all_unlocked":
        occupied = dict(keep)
    elif scope == "selected":
        want = set(ids or ())
        if types:
            want |= {x["feature_id"] for x in contexts if x["feature_type"] in set(types)}
        select = want - set(keep)
        occupied = {fid: r for fid, r in records_old.items() if fid not in select}
    else:
        raise ValueError(f"unknown scope {scope!r}")
    eng = Engine(
        contexts, project.config.seed, c, _provinces_fn(project, atlas, contexts), occupied
    )
    eng.run(only=select)
    if eng.unresolved:  # Toponymy 2.1: explicit refusal, nothing is committed (TZ 2.1 §11)
        raise NamingExhausted(eng.unresolved)
    new_records = {**occupied, **eng.records}
    for fid, r in new_records.items():  # previous names of regenerated objects become aliases
        o = records_old.get(fid)
        if o and fid in eng.records and o.get("display_names") != r.get("display_names"):
            r["aliases"] = list(
                dict.fromkeys((o.get("aliases") or []) + [o["display_names"]["ru"]])
            )
    reg = {
        "schema": SCHEMA,
        "engine": engine,
        "active": True,
        "algorithm_version": ALGORITHM_VERSION,
        "name_seed": eng.seed,
        "name_seed_derived": c["name_seed"] is None
        and eng.seed == derive_name_seed(project.config.seed),
        "config": {k: v for k, v in c.items()},
        "config_hash": config_hash(c),
        "records": new_records,
        "profiles": eng.profiles_summary(),
        "provinces": _province_summary(eng),
        "history": list((old or {}).get("history") or [])[-50:],
        "diagnostics": {
            "timings": eng.timings | {"total_s": time.perf_counter() - t0},
            "stats": dict(eng.stats),
            "rejections": eng.log[-500:],
            "objects": len(contexts),
        },  # fmt: skip
    }
    if engine == "v2.1":
        from .engine import ENGINE_VERSION_21

        reg["engine_version"] = ENGINE_VERSION_21
        reg["language_seed"] = eng.lang_seed
        reg["style_id"] = c["style_id"]
        reg["style_pack_version"] = eng.pack["version"]
    diff = []
    for fid in sorted(new_records):
        o = records_old.get(fid)
        n = new_records[fid]
        before = (o or {}).get("display_names", {}).get("ru") or _legacy_name(contexts, fid)
        if not o or o.get("display_names") != n.get("display_names"):
            diff.append((fid, before, n["display_names"]["ru"]))
    if not preview:
        if old is not None:
            reg["history"].append({"op": f"generate:{scope}", "changed": len(diff),
                                   "config_hash": reg["config_hash"]})  # fmt: skip
        tp = getattr(project, "toponymy", None)
        if not isinstance(tp, dict):
            tp = {"version": "toponymy/v6.1.3", "name_seed": "", "entries": {}}
        tp = dict(tp)
        tp[SLOTS[engine]] = reg
        for e, slot in SLOTS.items():  # one displayed snapshot
            if e != engine and isinstance(tp.get(slot), dict):
                tp[slot] = dict(tp[slot], active=False)
        tp["active_engine"] = engine
        project.toponymy = tp
        _invalidate(project)
    return {"registry": reg, "diff": diff, "engine": eng}


def _legacy_name(contexts, fid):
    for c in contexts:
        if c["feature_id"] == fid:
            return c.get("legacy_name")
    return None


def _province_summary(eng) -> dict:
    p = eng.prov
    if p is None:
        return {"mode": eng.cfg["naming_mode"], "provinces": 0}
    return {
        "mode": eng.cfg["naming_mode"],
        "provinces": len(p.centre_profile),
        "block_hexes": p.block,
        "coarse_grid": [p.cw, p.ch],
        "centre_profiles": list(p.centre_profile),
        "unreached_land_cells": p.unreached,
        "simplified": p.simplified,
    }


def _invalidate(project):
    for attr in ("_place_labels", "_place_labels_legacy", "_wonder_catalog", "_place_cache",
                 "_atlas_cache", "_basin_river_names", "_toponymy_v2_index"):  # fmt: skip
        if hasattr(project, attr):
            try:
                delattr(project, attr)
            except AttributeError:
                pass


def _edit(project, fid, fn):
    reg = registry(project)
    if reg is None or fid not in reg["records"]:
        raise KeyError(fid)
    new = copy.deepcopy(reg)
    fn(new["records"][fid], new)
    project.toponymy = dict(project.toponymy)
    project.toponymy[SLOTS[engine_of(reg)]] = new
    _invalidate(project)
    return new["records"][fid]


def rename(project, fid: str, text: str, en: str | None = None) -> dict:
    """User name: locked, ``user_supplied``, the previous name kept as an alias; derived
    names of this object are not changed (TZ §10.1)."""
    text = (text or "").strip()
    if not text:
        raise ValueError("empty name")

    def f(r, reg):
        old = r["display_names"]["ru"]
        r["aliases"] = list(dict.fromkeys((r.get("aliases") or []) + [old]))
        r["display_names"] = {"ru": text, "en": en or text}
        r["label_ru"] = text
        r["short_name"] = text
        r["proper_ru"] = text
        r["proper_display_ru"] = text
        r["phrase_ru"] = None
        r["source"] = "user_supplied"
        r["locked"] = True
        r["origin_model"] = None
        r["origin_status"] = "user_supplied"
        reg["history"].append({"op": "rename", "feature_id": fid, "old": old, "new": text})

    return _edit(project, fid, f)


def lock(project, fid: str, value: bool = True) -> dict:
    def f(r, reg):
        r["locked"] = bool(value)
        reg["history"].append({"op": "lock" if value else "unlock", "feature_id": fid})

    return _edit(project, fid, f)


def unlock(project, fid: str) -> dict:
    """Explicit operation: the object may be renamed by the next regeneration."""
    return lock(project, fid, False)


def restore_alias(project, fid: str, i: int = -1) -> dict:
    def f(r, reg):
        al = r.get("aliases") or []
        if not al:
            raise ValueError("no alias to restore")
        name = al[i]
        old = r["display_names"]["ru"]
        r["aliases"] = [a for a in al if a != name] + [old]
        r["display_names"] = {"ru": name, "en": r["display_names"].get("en", name)}
        r["label_ru"] = name
        r["short_name"] = name
        r["proper_display_ru"] = name
        r["source"] = "user_supplied"
        r["locked"] = True
        reg["history"].append({"op": "restore_alias", "feature_id": fid, "old": old, "new": name})

    return _edit(project, fid, f)


def set_active(project, active: bool, engine: str | None = None) -> None:
    """Switch the displayed strategy (legacy / v2 / v2.1 snapshot) without renaming
    anything. ``engine`` picks the snapshot (default: the displayed one); activating one
    deactivates the other."""
    reg = registry(project, engine)
    if reg is None:
        return
    e = engine or engine_of(reg)
    tp = dict(project.toponymy)
    tp[SLOTS[e]] = dict(reg, active=bool(active))
    if active:
        for e2, slot in SLOTS.items():
            if e2 != e and isinstance(tp.get(slot), dict):
                tp[slot] = dict(tp[slot], active=False)
        tp["active_engine"] = e
    project.toponymy = tp
    _invalidate(project)


def _index(project, reg) -> dict:
    """``{"label": {(kind, ref): record}, "river": {river id: record}}``, cached on the
    project (never in the registry: it is saved as JSON)."""
    key = id(reg.get("records"))
    cached = getattr(project, "_toponymy_v2_index", None)
    if cached is not None and cached[0] == key:
        return cached[1]
    lab_idx, riv_idx = {}, {}
    for r in reg["records"].values():
        lab = r.get("label")
        if lab:
            lab_idx[(lab[0], int(lab[1]))] = r
        if r.get("river_id") is not None:
            riv_idx[int(r["river_id"])] = r
    out = {"label": lab_idx, "river": riv_idx}
    try:
        project._toponymy_v2_index = (key, out)
    except AttributeError:
        pass
    return out


def record_for_label(project, kind: str, ref: int) -> dict | None:
    """v2 record of a legacy map label (``place_labels`` kind and ref), if v2 is active."""
    reg = registry(project)
    if not reg or not reg.get("active"):
        return None
    return _index(project, reg)["label"].get((kind, int(ref)))


def river_names(project) -> dict:
    """``{hydrography river id: name}`` of the active registry (empty when v2 is off)."""
    reg = registry(project)
    if not reg or not reg.get("active"):
        return {}
    out = {}
    for rid, r in _index(project, reg)["river"].items():
        if not r.get("fallback_unresolved"):
            out[rid] = r.get("proper_display_ru") or r["display_names"]["ru"]
    return out


def record_for_feature(project, fid: str) -> dict | None:
    reg = registry(project)
    if not reg or not reg.get("active"):
        return None
    return reg["records"].get(fid)


# -- Toponymy 2.1 interface (TZ 2.1 §10.4) ------------------------------------------------------
def list_styles() -> list[dict]:
    """The shipped style packs: id, version, RU/EN titles and descriptions, kind."""
    from . import styles

    return styles.list_styles()


def get_style_metadata(style_id: str) -> dict:
    """Metadata of one style pack (``StyleError`` for an unknown id)."""
    from . import styles

    return styles.metadata(style_id)


def validate_config(cfg: dict) -> list[str]:
    """Problems of a naming config (empty: valid). Nothing is generated."""
    try:
        normalise_config(dict(cfg or {}))
    except Exception as exc:  # noqa: BLE001 - reported to the caller
        return [str(exc)]
    return []


#: one object of every common type for the settings preview (no world is needed)
_DEMO_TYPES = (
    ("ocean", None), ("sea", None), ("continent", None), ("mountain_system", None),
    ("region", "возвышенность"), ("river", None), ("tributary", None), ("lake", None),
    ("island", None), ("desert", None), ("glacier", None), ("archipelago", None),
)  # fmt: skip


def preview_style(cfg: dict | None = None, demo_seed: str = "demo") -> list[dict]:
    """Example names of a style on a fixed synthetic set of objects (the settings dialog).

    These are demonstration names of ``demo_seed``, not the names of any world: the real
    ones depend on the geography (sizes, relations, evidence)."""
    from .engine import Engine

    c = dict(cfg or {})
    c.setdefault("naming_engine", "v2.1")
    c = normalise_config(c)
    ctxs = []
    for i, (ft, term) in enumerate(_DEMO_TYPES):
        ctx = {"feature_id": f"demo:{i:02d}", "feature_type": ft,
               "stable_priority": (6, -i, f"demo:{i:02d}"),
               "metrics": {"area_km2": 50_000.0, "length_km": 400.0}}  # fmt: skip
        if term:
            ctx["term"] = term
        ctxs.append(ctx)
    eng = Engine(ctxs, str(demo_seed), c)
    eng.run()
    out = []
    for ctx in ctxs:
        r = eng.records.get(ctx["feature_id"])
        if r:
            out.append({"feature_type": ctx["feature_type"], "ru": r["display_names"]["ru"],
                        "en": r["display_names"]["en"]})  # fmt: skip
    return out


def regenerate_region(project, cells=None, bbox=None, cfg: dict | None = None,
                      preview: bool = False) -> dict:  # fmt: skip
    """New names for the unlocked objects anchored inside a set of hexes (``cells``: (col,
    row) pairs) or a box ``bbox = (col0, row0, col1, row1)``; locked and user names stay."""
    contexts = collect(project, None)
    want = set(map(tuple, cells or ()))
    ids = []
    for x in contexts:
        a = x.get("anchor_hex")
        if a is None:
            continue
        a = tuple(a)
        inside = a in want
        if bbox is not None:
            c0, r0, c1, r1 = bbox
            inside = inside or (c0 <= a[0] <= c1 and r0 <= a[1] <= r1)
        if inside:
            ids.append(x["feature_id"])
    if not ids:
        return {"registry": registry(project), "diff": [], "engine": None}
    return generate(project, cfg, scope="selected", ids=ids, preview=preview)


def export(project, out) -> list[str]:
    """Catalogue, quality and evidence files of the active snapshot (see :mod:`.export`)."""
    from .export import export as _export

    return _export(project, out)


def apply_world_naming(project) -> dict | None:
    """Names of a freshly generated world from ``project.config.naming`` (TZ 2.1 §10.1).

    ``legacy`` changes nothing. A failure never loses the world: the names stay legacy and
    the reason is returned (``{"error": ...}``)."""
    nm = getattr(project.config, "naming", None)
    cfg = nm.engine_config() if nm is not None else None
    if cfg is None or getattr(project, "hydro", None) is None:
        return None
    try:
        res = generate(project, cfg, scope="missing")
    except Exception as exc:  # noqa: BLE001 - names must not break a generated world
        return {"error": f"{type(exc).__name__}: {exc}", "engine": cfg["naming_engine"]}
    return {"engine": res["registry"]["engine"], "objects": len(res["registry"]["records"])}


@dataclass(frozen=True)
class NamingContext:
    """An object to name, as an external consumer passes it (TZ 2.1 §10.4).

    The culture/language/epoch fields are for the later Chronist layer: nullable and never
    simulated here."""

    feature_id: str
    feature_type: str
    scale: dict = field(default_factory=dict)  # area_km2, length_km, ...
    geometry_refs: tuple = ()  # hex cells or ids of the geometry owner
    term: str | None = None  # relief term of a region
    culture_id: str | None = None
    language_id: str | None = None
    epoch: str | None = None
    event_refs: tuple = ()


@dataclass(frozen=True)
class NamingResult:
    """A named object: canonical tokens, localized forms, evidence, lineage, metadata."""

    feature_id: str
    canonical: str
    display: dict  # ru, en, label_ru
    evidence: tuple
    lineage: dict  # derived_from, root, depth, relation
    metadata: dict  # engine, style, versions, seeds, stable id

    @classmethod
    def from_record(cls, rec: dict, reg: dict | None = None) -> NamingResult:
        reg = reg or {}
        return cls(
            feature_id=rec["feature_id"],
            canonical=rec.get("canonical_name") or "",
            display={**(rec.get("display_names") or {}), "label_ru": rec.get("label_ru")},
            evidence=tuple(rec.get("evidence_records") or ()),
            lineage={
                "derived_from": rec.get("derived_from_feature_id"),
                "root": rec.get("derived_root_feature_id"),
                "depth": rec.get("lineage_depth"),
                "relation": rec.get("relation_type"),
                "representation_of": rec.get("representation_of"),
            },
            metadata={
                "engine": reg.get("engine"),
                "engine_version": rec.get("engine_version") or reg.get("engine_version"),
                "style_id": rec.get("style_id") or reg.get("style_id"),
                "style_pack_version": rec.get("style_pack_version"),
                "name_seed": reg.get("name_seed"),
                "name_id": rec.get("name_id"),
                "tokens": rec.get("phoneme_tokens"),
                "language_seed": rec.get("language_seed") or reg.get("language_seed"),
                "source": rec.get("source"),
                "stable_id": rec["feature_id"],
            },
        )


def name_contexts(contexts, seed: str, cfg: dict | None = None) -> list[NamingResult]:
    """Name objects that are not in a HexWorld project (external consumers)."""
    from .engine import Engine

    c = normalise_config(dict(cfg or {}, naming_engine=(cfg or {}).get("naming_engine", "v2.1")))
    ctxs = []
    for i, nc in enumerate(contexts):
        x = {"feature_id": nc.feature_id, "feature_type": nc.feature_type,
             "stable_priority": (6, -i, nc.feature_id), "metrics": dict(nc.scale)}  # fmt: skip
        if nc.term:
            x["term"] = nc.term
        ctxs.append(x)
    eng = Engine(ctxs, str(seed), c)
    eng.run()
    if eng.unresolved:
        raise NamingExhausted(eng.unresolved)
    reg = {"engine": c["naming_engine"], "name_seed": eng.seed,
           "language_seed": getattr(eng, "lang_seed", None)}  # fmt: skip
    return [NamingResult.from_record(eng.records[x["feature_id"]], reg) for x in ctxs
            if x["feature_id"] in eng.records]  # fmt: skip


__all__ = ["generate", "rename", "lock", "unlock", "restore_alias", "set_active",
           "registry", "is_active", "record_for_label", "record_for_feature",
           "river_names", "engine_of", "SLOTS", "NamingExhausted", "list_styles",
           "get_style_metadata", "validate_config", "preview_style", "regenerate_region",
           "export", "apply_world_naming", "NamingContext", "NamingResult",
           "name_contexts"]  # fmt: skip
