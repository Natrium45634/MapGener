"""TSG Performance 2.0, P2: persistent checkpoints of the stage groups.

A checkpoint is the whole project as it was the moment a stage group of
:data:`hexworld.pipeline.GROUPS` finished (taken through ``generate(checkpoint=...)``, so a
later stage that changes an earlier result in place cannot leak into it). It is stored on
disk and handed back to ``generate(reuse=...)``: the pipeline's own stage keys then decide
which stages are taken as they are, exactly as for a regeneration in the program.

The key of a checkpoint:

* the world: the v1 stage keys (seed, size, geometry, tectonic parameters, versions);
* the code: a hash of every ``hexworld`` source file executed by the groups up to and
  including this one (the per-stage file lists traced from a real run,
  ``stage_code.json``), of the version constants and of the native mountain library in use
  - a change in hydrology code keeps the checkpoints of tectonics, history and terrain;
* the configuration: a hash of the complete settings (several configurations of one world
  are kept side by side; one with other settings is still usable: the stage keys decide).

Files: ``ROOT/<world>/<group>.<code>.<config>.pkl`` - the project pickled with protocol 5,
every numpy buffer of 64 KiB or more taken out of band - and its ``.json`` manifest (SHA-256
of the pickle, the list of buffers, size, times, stage timings, versions). The buffers are
stored once by content in ``ROOT/blobs/<sha256>``: the checkpoints of successive groups of
one world share the arrays they have in common (the world climate raster of hundreds of MB
is written once, not once per group). Writes are atomic (temporary file + ``os.replace``),
a directory lock serialises writers, a checkpoint whose pickle or any buffer does not match
its SHA-256 is deleted and reported as a miss, the least recently used checkpoints go first
when the quota is exceeded and buffers no checkpoint refers to any more are then removed.
"""

from __future__ import annotations

import hashlib
import json
import os
import pickle
import time
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

SRC = Path(__file__).resolve().parents[1]  # .../src/hexworld
STAGE_CODE = Path(__file__).with_name("stage_code.json")
SCHEMA = "hexworld-checkpoint/2"
OOB_MIN = 64 * 1024  # buffers at least this large are stored by content
DEFAULT_QUOTA_GB = 20.0
#: files every group depends on whatever the trace says (keys, containers, versions)
ALWAYS = ("version.py", "config.py", "project.py", "pipeline.py", "geometry.py")


def default_root() -> Path:
    env = os.environ.get("HEXWORLD_CHECKPOINTS")
    if env:
        return Path(env)
    base = os.environ.get("LOCALAPPDATA") or os.environ.get("XDG_CACHE_HOME")
    return Path(base or Path.home() / ".cache") / "hexworld" / "checkpoints"


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _file_sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def group_names() -> tuple[str, ...]:
    from ..pipeline import GROUP_NAMES

    return GROUP_NAMES


def load_stage_code() -> dict[str, list[str]]:
    """Group -> source files (relative to ``src/hexworld``) executed by that group."""
    try:
        return json.loads(STAGE_CODE.read_text(encoding="utf-8"))["groups"]
    except (OSError, ValueError, KeyError):
        return {}


def native_library() -> str | None:
    try:
        from ..mountains.pmge_binding import find_library

        path = find_library()
    except Exception:  # noqa: BLE001 - no library is a valid state (Python engine)
        return None
    return path if path and os.path.isfile(path) else None


class CodeHasher:
    """Per-group code hashes (cumulative over the groups before it), cached per process."""

    def __init__(self, stage_code: dict[str, list[str]] | None = None):
        self.stage_code = load_stage_code() if stage_code is None else stage_code
        self._files: dict[str, str] = {}

    def file_hash(self, rel: str) -> str:
        if rel not in self._files:
            p = SRC / rel
            self._files[rel] = _file_sha(p) if p.is_file() else "missing"
        return self._files[rel]

    def files_for(self, group: str) -> list[str]:
        names = group_names()
        upto = names[: names.index(group) + 1]
        files = set(ALWAYS)
        for g in upto:
            files.update(self.stage_code.get(g, ()))
        if not self.stage_code:
            # no trace: every source file counts (correct, only less reuse)
            files.update(str(p.relative_to(SRC)).replace("\\", "/") for p in SRC.rglob("*.py"))
        return sorted(files)

    def file_hashes(self, group: str) -> dict[str, str]:
        out = {f: self.file_hash(f) for f in self.files_for(group)}
        lib = native_library()
        out["<native:pmge>"] = _file_sha(Path(lib)) if lib else "none"
        return out

    def code_hash(self, group: str) -> str:
        return _sha(json.dumps(self.file_hashes(group), sort_keys=True).encode())


def world_hash(config) -> str:
    from ..geometry import resolve_geometry
    from ..pipeline import _pad_hexes, stage_keys

    keys = stage_keys(config, resolve_geometry(config), _pad_hexes(config))
    return _sha(json.dumps(keys, sort_keys=True).encode())[:20]


def config_hash(config) -> str:
    return _sha(json.dumps(config.to_dict(), sort_keys=True, default=str).encode())[:16]


@dataclass
class Entry:
    path: Path
    meta: dict

    @property
    def group(self) -> str:
        return self.meta["group"]

    @property
    def data_path(self) -> Path:
        return self.path.with_suffix(".pkl")


@dataclass
class Decision:
    """What a run would do with the checkpoints (the dry-run answer)."""

    group: str | None  # the checkpoint taken (None: from scratch)
    entry: Entry | None
    groups: list[dict] = field(default_factory=list)  # per group: action, reason, est_s


class _Lock:
    """A lock directory next to the store (portable, stale after ``stale_s``)."""

    def __init__(self, folder: Path, stale_s: float = 600.0, wait_s: float = 120.0):
        self.path = folder / ".lock"
        self.stale_s, self.wait_s = stale_s, wait_s

    def __enter__(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        while True:
            try:
                os.mkdir(self.path)
                return self
            except FileExistsError:
                try:
                    if time.time() - self.path.stat().st_mtime > self.stale_s:
                        os.rmdir(self.path)
                        continue
                except OSError:
                    continue
                if time.time() - t0 > self.wait_s:
                    raise TimeoutError(f"checkpoint store locked: {self.path}") from None
                time.sleep(0.05)

    def __exit__(self, *exc):
        try:
            os.rmdir(self.path)
        except OSError:
            pass


def _atomic_write(path: Path, data: bytes) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with open(tmp, "wb") as fh:
        fh.write(data)
        fh.flush()
        os.fsync(fh.fileno())
    os.replace(tmp, path)


def _contiguous(a):
    return a


class _Pickler(pickle.Pickler):
    """Pickles a strided numpy view as a contiguous copy, so its data goes out of band too
    (plain pickle copies a view anyway: the loaded array is the same either way)."""

    def reducer_override(self, obj):
        np = _np()
        if (
            type(obj) is np.ndarray
            and obj.dtype != object
            and obj.nbytes >= OOB_MIN
            and not (obj.flags.c_contiguous or obj.flags.f_contiguous)
        ):
            return _contiguous, (np.ascontiguousarray(obj),)
        return NotImplemented


def _np():
    import numpy

    return numpy


def _dumps(obj, buffer_callback) -> bytes:
    import io

    out = io.BytesIO()
    _Pickler(out, protocol=5, buffer_callback=buffer_callback).dump(obj)
    return out.getvalue()


class CheckpointStore:
    def __init__(self, root: Path | str | None = None, quota_gb: float | None = None):
        self.root = Path(root) if root is not None else default_root()
        env_q = os.environ.get("HEXWORLD_CHECKPOINT_QUOTA_GB")
        self.quota = int(
            1e9 * (quota_gb if quota_gb is not None else float(env_q or DEFAULT_QUOTA_GB))
        )
        self.code = CodeHasher()
        self.stats = {"saved": [], "skipped": [], "loaded": None, "evicted": [], "corrupt": []}

    # -- listing ---------------------------------------------------------------
    def entries(self, world: str | None = None) -> list[Entry]:
        if not self.root.is_dir():
            return []
        dirs = [self.root / world] if world else [d for d in self.root.iterdir() if d.is_dir()]
        out = []
        for d in dirs:
            if not d.is_dir():
                continue
            for mf in d.glob("*.json"):
                try:
                    meta = json.loads(mf.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                if meta.get("schema") == SCHEMA:
                    out.append(Entry(mf, meta))
        return out

    def blob_path(self, sha: str) -> Path:
        return self.root / "blobs" / sha[:2] / sha

    def total_bytes(self) -> int:
        n = sum(e.data_path.stat().st_size for e in self.entries() if e.data_path.is_file())
        blobs = self.root / "blobs"
        if blobs.is_dir():
            n += sum(p.stat().st_size for p in blobs.rglob("*") if p.is_file())
        return n

    # -- decision --------------------------------------------------------------
    def decide(self, config, from_group: str | None = None, until: str | None = None,
               estimates: dict | None = None) -> Decision:  # fmt: skip
        """The deepest valid checkpoint for ``config`` (strictly before ``from_group``)."""
        names = group_names()
        world, cfg = world_hash(config), config_hash(config)
        limit = names.index(from_group) if from_group else len(names)
        if until is not None:  # a SYSTEM run needs nothing after its system
            limit = min(limit, names.index(until) + 1)
        best: Entry | None = None
        by_group: dict[str, list[Entry]] = {}
        for e in self.entries(world):
            by_group.setdefault(e.group, []).append(e)
        reasons: dict[str, str] = {}
        for g in names[:limit]:
            cands = by_group.get(g, [])
            if not cands:
                reasons[g] = "no checkpoint"
                continue
            code = self.code.code_hash(g)
            ok = [e for e in cands if e.meta["code_hash"] == code and e.data_path.is_file()]
            if not ok:
                cur = self.code.file_hashes(g)
                old = cands[0].meta.get("files", {})
                changed = sorted(f for f in set(cur) | set(old) if cur.get(f) != old.get(f))
                reasons[g] = "code changed: " + ", ".join(changed[:6]) + (
                    " ..." if len(changed) > 6 else "")  # fmt: skip
                continue
            exact = [e for e in ok if e.meta["config_hash"] == cfg]
            pick = (exact or sorted(ok, key=lambda e: -e.meta.get("last_used", 0)))[0]
            reasons[g] = "checkpoint" + ("" if exact else " (other settings: stage keys decide)")
            best = pick
        if from_group:
            for g in names[limit:]:
                reasons[g] = f"rebuild from {from_group}"
        taken = best.group if best else None
        # time of each group on this world, from any checkpoint of it (also outdated ones)
        seen: dict[str, float] = {}
        for e in sorted(self.entries(world), key=lambda e: e.meta.get("created", 0)):
            seen.update(e.meta.get("group_seconds", {}))
        estimates = {**seen, **(estimates or {})}
        rows = []
        stop = names.index(until) + 1 if until else len(names)
        for i, g in enumerate(names[:stop]):
            from_ck = taken is not None and i <= names.index(taken)
            est = estimates.get(g)
            rows.append({
                "group": g,
                "action": "load" if from_ck else "compute",
                "reason": "inside the loaded checkpoint" if from_ck else reasons.get(g, ""),
                "est_s": 0.0 if from_ck else est,
            })  # fmt: skip
        return Decision(taken, best, rows)

    # -- load / save -----------------------------------------------------------
    def load(self, entry: Entry):
        data = entry.data_path.read_bytes()
        buffers = []
        ok = _sha(data) == entry.meta["sha256"]
        for sha in entry.meta.get("blobs", []) if ok else []:
            try:
                buf = bytearray(self.blob_path(sha).read_bytes())  # writable: stages edit
            except OSError:
                ok = False
                break
            if _sha(buf) != sha:
                ok = False
                break
            buffers.append(buf)
        if not ok:
            self.stats["corrupt"].append(entry.data_path.name)
            self._remove(entry)
            return None
        entry.meta["last_used"] = time.time()
        try:
            _atomic_write(entry.path, json.dumps(entry.meta, indent=1, default=str).encode())
        except OSError:
            pass
        self.stats["loaded"] = entry.group
        return pickle.loads(data, buffers=buffers)

    def saver(self, config, groups: Iterable[str] | None = None, timings_ref=None):
        """A ``generate(checkpoint=...)`` callback storing the chosen groups."""
        wanted = set(groups) if groups is not None else None
        world, cfg = world_hash(config), config_hash(config)
        t_last = [time.perf_counter()]
        seconds: dict[str, float] = {}

        def hook(group: str, project) -> None:
            now = time.perf_counter()
            seconds[group] = round(now - t_last[0], 3)
            if wanted is not None and group not in wanted:
                t_last[0] = time.perf_counter()
                return
            self.save(project, group, world, cfg, dict(seconds))
            t_last[0] = time.perf_counter()  # the time spent saving is not a stage's

        return hook

    def save(self, project, group: str, world: str, cfg: str, seconds: dict) -> Path | None:
        code = self.code.code_hash(group)
        folder = self.root / world
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{group}.{code[:16]}.{cfg}"
        mf = folder / f"{stem}.json"
        if mf.is_file() and (folder / f"{stem}.pkl").is_file():
            try:
                meta = json.loads(mf.read_text(encoding="utf-8"))
                meta["last_used"] = time.time()
                meta.setdefault("group_seconds", {}).update(
                    {k: v for k, v in seconds.items() if v > 0.5}
                )
                _atomic_write(mf, json.dumps(meta, indent=1).encode())
            except (OSError, ValueError):
                pass
            self.stats["skipped"].append(group)
            return None
        t0 = time.perf_counter()
        raws: list[memoryview] = []

        def out_of_band(buf) -> bool:
            raw = buf.raw()
            if raw.nbytes < OOB_MIN:
                return True  # in the pickle stream
            raws.append(raw)
            return False

        data = _dumps(project, out_of_band)
        shas = [_sha(r) for r in raws]
        from .. import __version__

        meta = {
            "schema": SCHEMA,
            "group": group,
            "world": world,
            "config_hash": cfg,
            "code_hash": code,
            "files": self.code.file_hashes(group),
            "sha256": _sha(data),
            "blobs": shas,
            "bytes": len(data) + sum(r.nbytes for r in raws),
            "created": time.time(),
            "last_used": time.time(),
            "group_seconds": seconds,
            "version": __version__,
            "config": project.config.to_dict(),
        }
        new_bytes = len(data)
        with _Lock(self.root):
            for sha, raw in zip(shas, raws, strict=True):
                bp = self.blob_path(sha)
                if not bp.is_file():
                    bp.parent.mkdir(parents=True, exist_ok=True)
                    _atomic_write(bp, raw)
                    new_bytes += raw.nbytes
            _atomic_write(folder / f"{stem}.pkl", data)
            meta["new_bytes"] = new_bytes
            meta["save_s"] = round(time.perf_counter() - t0, 3)
            _atomic_write(mf, json.dumps(meta, indent=1, default=str).encode())
            self.stats["saved"].append(
                {"group": group, "bytes": meta["bytes"], "new_bytes": new_bytes,
                 "save_s": meta["save_s"]}
            )  # fmt: skip
            self._evict()
        return folder / f"{stem}.pkl"

    # -- quota -----------------------------------------------------------------
    def _remove(self, entry: Entry) -> None:
        for p in (entry.data_path, entry.path):
            try:
                p.unlink()
            except OSError:
                pass

    def _evict(self) -> None:
        ents = sorted(self.entries(), key=lambda e: e.meta.get("last_used", 0))
        total = self.total_bytes()
        while ents and total > self.quota:
            e = ents.pop(0)
            self._remove(e)
            self.stats["evicted"].append(e.data_path.name)
            self._gc_blobs()
            total = self.total_bytes()

    def _gc_blobs(self) -> int:
        """Remove the buffers no checkpoint refers to; returns how many were removed."""
        keep = {sha for e in self.entries() for sha in e.meta.get("blobs", [])}
        blobs = self.root / "blobs"
        n = 0
        if blobs.is_dir():
            for p in blobs.rglob("*"):
                if p.is_file() and p.name not in keep and not p.name.startswith("."):
                    p.unlink()
                    n += 1
        return n

    def clear(self, world: str | None = None) -> int:
        n = 0
        with _Lock(self.root):
            for e in self.entries(world):
                self._remove(e)
                n += 1
            self._gc_blobs()
        return n

    def verify(self) -> list[str]:
        """Names of checkpoints whose pickle or buffers do not match their SHA-256 (removed)."""
        bad = []
        for e in self.entries():
            ok = e.data_path.is_file() and _file_sha(e.data_path) == e.meta.get("sha256")
            for sha in e.meta.get("blobs", []) if ok else []:
                bp = self.blob_path(sha)
                if not bp.is_file() or _file_sha(bp) != sha:
                    ok = False
                    break
            if not ok:
                bad.append(e.data_path.name)
                self._remove(e)
        return bad


def run_with_checkpoints(config, store: CheckpointStore, *, from_group=None, until=None,
                         progress=None, save_groups=None, through="v50"):  # fmt: skip
    """Generate ``config`` starting from the best checkpoint; store new ones on the way."""
    from ..pipeline import generate

    dec = store.decide(config, from_group=from_group, until=until)
    base = store.load(dec.entry) if dec.entry is not None else None
    if dec.entry is not None and base is None:  # corrupt: decide again without it
        dec = store.decide(config, from_group=from_group, until=until)
        base = store.load(dec.entry) if dec.entry is not None else None
    if base is not None:
        names = group_names()
        cut = names.index(from_group) if from_group else len(names)
        if until is not None:
            cut = min(cut, names.index(until) + 1)
        if cut < len(names):
            base = truncate(base, names[cut])
    project = generate(config, progress=progress, reuse=base, through=through,
                       checkpoint=store.saver(config, save_groups), until=until)  # fmt: skip
    return project, dec


def truncate(project, from_group: str):
    """A copy of ``project`` without ``from_group`` and everything after it."""
    from dataclasses import replace

    from ..pipeline import GROUPS

    names = [g for g, _ in GROUPS]
    drop = {attr: None for g, attr in GROUPS[names.index(from_group) :]}
    return replace(project, **drop)
