"""The name registry of a project (TZ 6.1.3 §6): persisted names, manual locks, aliases,
name-only regeneration with a preview and undo. Names are never data keys: entries are
keyed by stable object ids. Saved as ``toponymy.json`` next to the project files; a world
without the file keeps every legacy name (nothing is migrated in place)."""

from __future__ import annotations

import copy
import json
from pathlib import Path

from .service import GENERATOR_VERSION, NameService, norm

FILE = "toponymy.json"
UNDO_DEPTH = 20


def get(project) -> dict:
    reg = getattr(project, "toponymy", None)
    if not isinstance(reg, dict):
        reg = {"version": GENERATOR_VERSION, "name_seed": "", "entries": {}}
        try:
            project.toponymy = reg
        except AttributeError:
            pass
    reg.setdefault("entries", {})
    reg.setdefault("name_seed", "")
    return reg


def _undo_stack(project) -> list:
    st = getattr(project, "_toponymy_undo", None)
    if st is None:
        st = []
        try:
            project._toponymy_undo = st
        except AttributeError:
            pass
    return st


def _push(project):
    st = _undo_stack(project)
    st.append(copy.deepcopy(get(project)))
    del st[:-UNDO_DEPTH]
    _invalidate(project)


def _invalidate(project):
    for attr in ("_place_labels", "_wonder_catalog", "_place_cache"):
        if hasattr(project, attr):
            try:
                delattr(project, attr)
            except AttributeError:
                pass


def undo(project) -> bool:
    """Restore the registry (names and manual locks) as it was before the last change."""
    st = _undo_stack(project)
    if not st:
        return False
    project.toponymy = st.pop()
    _invalidate(project)
    return True


def conflicts_of(project, name: str, object_id: str) -> list:
    """Other objects whose normalised name equals ``name`` (shown, never silently fixed)."""
    k = norm(name)
    return [
        oid
        for oid, e in get(project)["entries"].items()
        if oid != object_id and norm(e["name"]) == k
    ]


def rename(
    project, object_id: str, name: str, base: dict | None = None, current: str | None = None
) -> list:
    """Manual name: locked, the previous name (``current`` for an object that is not in the
    registry yet, e.g. a legacy label) kept as an alias; other objects unchanged (W44).
    Returns the ids of objects with a conflicting name (allowed, made visible)."""
    _push(project)
    reg = get(project)
    e = reg["entries"].get(object_id) or dict(base or {"object_id": object_id})
    old = e.get("name") or current
    if old and old != name:
        e.setdefault("aliases", [])
        if old not in e["aliases"]:
            e["aliases"].append(old)
    e.update({"name": name, "manual": True, "source": "manual"})
    reg["entries"][object_id] = e
    return conflicts_of(project, name, object_id)


def reset(project, object_id: str) -> None:
    """Drop the manual name (the object falls back to its generated or legacy name)."""
    _push(project)
    get(project)["entries"].pop(object_id, None)


def preview(project, requests: list, name_seed: str, current: dict | None = None) -> list:
    """Name-only regeneration preview: ``[(object_id, old, new)]`` for the unlocked objects
    of ``requests``; manual names are kept. Nothing is changed."""
    reg = get(project)
    locked = {oid: e for oid, e in reg["entries"].items() if e.get("manual")}
    svc = NameService(project.config.seed, name_seed)
    new = svc.allocate([r for r in requests if r["object_id"] not in locked], locked)
    out = []
    for r in sorted(requests, key=lambda r: str(r["object_id"])):
        oid = str(r["object_id"])
        if oid in new:
            out.append((oid, (current or {}).get(oid, r.get("current")), new[oid]["name"]))
    return out


def apply(project, requests: list, name_seed: str, keep_old_as_alias: bool = True) -> int:
    """Apply a name-only regeneration (undoable). Relief, climate, ids: untouched."""
    reg = get(project)
    locked = {oid: e for oid, e in reg["entries"].items() if e.get("manual")}
    svc = NameService(project.config.seed, name_seed)
    new = svc.allocate([r for r in requests if r["object_id"] not in locked], locked)
    _push(project)
    reg = get(project)
    for oid, e in new.items():
        old = reg["entries"].get(oid, {}).get("name") or next(
            (r.get("current") for r in requests if r["object_id"] == oid), None
        )
        if keep_old_as_alias and old and old != e["name"]:
            e["aliases"] = [old]
        reg["entries"][oid] = e
    reg["name_seed"] = name_seed
    return len(new)


def save(project, path) -> Path | None:
    reg = getattr(project, "toponymy", None)
    p = Path(path) / FILE
    # a world named only by 2.1 has no legacy entries and no V2 slot: it is saved as well
    if not isinstance(reg, dict) or not (reg.get("entries") or reg.get("v2") or reg.get("v2_1")):
        return None
    p.write_text(json.dumps(reg, ensure_ascii=False, indent=1, sort_keys=True), encoding="utf-8")
    return p


def load(project, path) -> None:
    p = Path(path) / FILE
    if not p.exists():
        return
    try:
        reg = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return
    if isinstance(reg, dict) and isinstance(reg.get("entries"), dict):
        project.toponymy = reg


def label_override(project, kind: str, ref: int) -> str | None:
    """Registry name of a legacy map label (``label:<kind>:<ref>``), if any."""
    reg = getattr(project, "toponymy", None)
    if not isinstance(reg, dict):
        return None
    e = reg.get("entries", {}).get(f"label:{kind}:{int(ref)}")
    return e["name"] if e else None
