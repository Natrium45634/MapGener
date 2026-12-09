"""Project-level operations of Toponymy 2.0 (TZ §12, §13): run over a saved world, preview,
regenerate, rename, lock, unlock, restore an alias.

The v2 registry lives in ``project.toponymy["v2"]`` and is saved with ``toponymy.json``. The
physical layers are only read. Every operation that changes names works on a copy and
swaps it in at the end (an error leaves the previous registry intact); preview never
writes."""

from __future__ import annotations

import copy
import time

import numpy as np

from .adapter import collect
from .engine import Engine, config_hash, normalise_config
from .provinces import build as build_provinces
from .rng import ALGORITHM_VERSION, derive_name_seed

SCHEMA = "toponymy-v2-registry/1"
PRESERVED_SOURCES = ("user_supplied", "manual")


def registry(project) -> dict | None:
    reg = getattr(project, "toponymy", None)
    if isinstance(reg, dict) and isinstance(reg.get("v2"), dict):
        return reg["v2"]
    return None


def is_active(project) -> bool:
    r = registry(project)
    return bool(r and r.get("active") and r.get("records"))


def _layer(project, name):
    try:
        from ...data_export import _layer as get

        return get(project, name)
    except Exception:  # noqa: BLE001 - elevation is optional for provinces
        return None


def _provinces_fn(project, atlas, contexts):
    lay = project.layout
    W, H = int(lay.width), int(lay.height)
    land = np.asarray(atlas.land_mask, bool).ravel()
    elev = _layer(project, "elevation_m")
    elev = None if elev is None else np.asarray(elev, np.float64).ravel()
    wrap = getattr(getattr(project, "config", None), "mode", "") == "planet"
    lm = atlas.schemes.get("landmass")

    def fn(profiles, seed, cfg):
        prov = build_provinces(land, elev, W, H, profiles, seed, cfg["naming_mode"],
                               cfg["regionality"], wrap, lm)  # fmt: skip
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
    old = registry(project)
    base_cfg = dict((old or {}).get("config") or {})
    base_cfg.update(cfg or {})
    base_cfg["naming_engine"] = "v2"
    c = normalise_config(base_cfg)
    contexts = collect(project, atlas)
    if atlas is None:
        from ...atlas.build import build_atlas

        atlas = build_atlas(project)
    keep = _preserved(project, old)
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
    new_records = {**occupied, **eng.records}
    for fid, r in new_records.items():  # previous names of regenerated objects become aliases
        o = records_old.get(fid)
        if o and fid in eng.records and o.get("display_names") != r.get("display_names"):
            r["aliases"] = list(
                dict.fromkeys((o.get("aliases") or []) + [o["display_names"]["ru"]])
            )
    reg = {
        "schema": SCHEMA,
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
        tp["v2"] = reg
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
    project.toponymy["v2"] = new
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


def set_active(project, active: bool) -> None:
    """Switch the displayed strategy (legacy/v2) without renaming anything."""
    reg = registry(project)
    if reg is None:
        return
    project.toponymy = dict(project.toponymy)
    project.toponymy["v2"] = dict(reg, active=bool(active))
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


__all__ = ["generate", "rename", "lock", "unlock", "restore_alias", "set_active",
           "registry", "is_active", "record_for_label", "record_for_feature",
           "river_names"]  # fmt: skip
