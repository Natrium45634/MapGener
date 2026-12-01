"""One-button export for AI analysis (TZ 6.1.4 §9): snapshot → selection → maps → passport →
validation → atomic publish. The package is written into a hidden staging folder next to
the target and renamed into place only when complete; a cancel or an error removes the
staging folder and leaves any earlier export untouched. No network, no LLM, no wall
clock in the content, no private paths."""

from __future__ import annotations

import json
import os
import re
import shutil
import time
import zipfile
from pathlib import Path

from . import core
from .collect import Cancelled, ExportRequest, collect
from .maps import ensure_qt, make_frame, plan_maps, render_map, save_png
from .passport import render as render_passport

ID_RE = re.compile(r"\b([CSRVLMGOW])(\d{2,3})\b")


def default_folder_name(project, req: ExportRequest) -> str:
    wid = str(getattr(project, "world_id", "") or "world")
    base = f"hexworld_ai_{wid}_{req.profile}"
    return sanitize(req.folder_name or base)


def sanitize(name: str) -> str:
    """A safe single path component (no separators, no traversal, no reserved chars)."""
    s = re.sub(r"[^\w.\-]+", "_", str(name), flags=re.UNICODE).strip("._")
    return (s or "hexworld_ai")[:80]


def _free_target(parent: Path, name: str) -> Path:
    p = parent / name
    k = 2
    while p.exists() or p.with_suffix(".zip").exists():
        p = parent / f"{name}_{k}"
        k += 1
    return p


def run_export(project, req: ExportRequest, output_dir, report=None, cancel=None) -> dict:
    """Write the package; returns the export summary (§8 ExportSummary)."""
    from ..civ.adapter import natural_hash

    rep = report or (lambda stage, frac: None)
    t0 = time.perf_counter()
    before = natural_hash(project)
    b = collect(project, req, report=rep, cancel=cancel, nat=before)
    for k, v in b.counts.copy().items():
        b.counts[k] = v
    specs, skipped = plan_maps(b)
    frame = make_frame(b.map_bbox, b.prof)
    total_px = frame.width * frame.height * len(specs)
    if total_px > int(b.prof["max_total_pixels"]):
        raise core.BudgetOverflow(
            f"карты {len(specs)}×{frame.width}×{frame.height} больше предела пикселей профиля"
        )
    parent = Path(output_dir)
    parent.mkdir(parents=True, exist_ok=True)
    target = _free_target(parent, default_folder_name(project, req))
    staging = parent / f".{target.name}.staging-{os.getpid()}"
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir()
    files = []
    try:
        ensure_qt()
        hidden_all: list = []
        maps_meta = []
        for i, sp in enumerate(specs):
            if cancel is not None and cancel():
                raise Cancelled()
            rep("maps", 0.5 + 0.4 * i / max(len(specs), 1))
            img, hidden = render_map(b, sp, frame, cancel)
            if img is None:
                raise Cancelled()
            save_png(img, staging / sp.file)
            hidden_all += [h for h in hidden if h not in hidden_all]
            maps_meta.append({"file": sp.file, "meaning": sp.meaning, "hidden": hidden})
        for nm, why in skipped:
            b.warnings.append(f"карта {nm} не создана: {why}")
        rep("passport", 0.92)
        text, budget = render_passport(b, maps_meta, sorted(hidden_all))
        (staging / "00_WORLD.md").write_bytes(text.encode("utf-8"))
        if req.include_json:
            (staging / "99_DATA.json").write_text(
                json.dumps(data_json(b, maps_meta), ensure_ascii=False, indent=1, allow_nan=False),
                encoding="utf-8",
            )
        issues = validate_folder(staging, b.prof, maps_meta)
        if issues:
            raise RuntimeError("проверка пакета не прошла: " + "; ".join(issues))
        after = natural_hash(project)
        if after != before:
            raise RuntimeError("слои мира изменились во время экспорта: пакет не опубликован")
        if cancel is not None and cancel():
            raise Cancelled()
        os.replace(staging, target)  # atomic publish of the whole folder
        files = sorted(p.name for p in target.iterdir())
        zip_path = None
        if req.include_zip:
            zip_path = write_zip(target, files)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    sizes = {f: (target / f).stat().st_size for f in files}
    return {
        "folder": str(target),
        "folder_name": target.name,
        "zip": None if zip_path is None else str(zip_path),
        "files": files,
        "bytes": sizes,
        "total_bytes": int(sum(sizes.values())),
        "chars": budget["chars"],
        "utf8_bytes": budget["bytes"],
        "budget": budget,
        "maps": len(specs),
        "pixels": total_px,
        "frame": (frame.width, frame.height),
        "skipped_maps": skipped,
        "hidden_markers": sorted(hidden_all),
        "warnings": list(b.warnings),
        "inputs": dict(b.inputs),
        "hash_before": before,
        "hash_after": after,
        "seconds": time.perf_counter() - t0,
        "partial": any(st in ("missing", "stale") for st, _n in b.inputs.values() if st != "ok")
        or bool(skipped),
        "passport": text,
    }


def write_zip(folder: Path, files: list) -> Path:
    """The same files in a deterministic ZIP next to the folder (fixed timestamps)."""
    out = folder.with_suffix(".zip")
    tmp = folder.parent / f".{out.name}.tmp"
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for f in sorted(files):
            zi = zipfile.ZipInfo(sanitize(f) if f != "00_WORLD.md" else f, (1980, 1, 1, 0, 0, 0))
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            z.writestr(zi, (folder / f).read_bytes())
    os.replace(tmp, out)
    return out


def validate_folder(folder: Path, prof: dict, maps_meta: list) -> list:
    """Package checks (A09–A13, A36, A40, A43, A50)."""
    issues = []
    md = folder / "00_WORLD.md"
    if not md.exists():
        return ["нет 00_WORLD.md"]
    raw = md.read_bytes()
    text = raw.decode("utf-8")
    if "\r" in text:
        issues.append("CRLF в паспорте")
    if len(text) > int(prof["text_cap_chars"]):
        issues.append(f"паспорт {len(text)} знаков > {prof['text_cap_chars']}")
    pngs = sorted(p.name for p in folder.glob("*.png"))
    named = sorted(m["file"] for m in maps_meta)
    if pngs != named:
        issues.append(f"карты на диске {pngs} ≠ манифест {named}")
    for f in named:
        if f"`{f}`" not in text:
            issues.append(f"карта {f} не упомянута в паспорте")
    if len(pngs) > int(prof["max_maps"]):
        issues.append("карт больше, чем разрешает профиль")
    extra = [
        p.name
        for p in folder.iterdir()
        if p.name not in set(pngs) | {"00_WORLD.md", "99_DATA.json"}
    ]
    if extra:
        issues.append(f"лишние файлы: {extra}")
    home = str(Path.home())
    if home and len(home) > 3 and home in text:
        issues.append("в паспорте путь домашней папки")
    if "base64," in text:
        issues.append("base64 в паспорте")
    # every short id used in the text is defined (a table row, a list line or the registry)
    used = {m.group(0) for m in ID_RE.finditer(text)}
    reg = re.search(r"Реестр исходных ID[^\n]*", text)
    defined = set(ID_RE.findall(reg.group(0))) if reg else set()
    defined = {a + b for a, b in defined}
    missing = sorted(used - defined)
    if missing:
        issues.append(f"ID без определения: {missing[:8]}")
    return issues


def data_json(b, maps_meta) -> dict:
    """Optional compact structured twin of the passport (P1; off by default)."""
    objs = []
    for k in "CSRVLMGOW":
        for o in b.objects.get(k, []):
            objs.append(
                {
                    "id": o.short_id,
                    "source_id": o.source_id,
                    "kind": k,
                    "name": o.name,
                    "sector": o.sector,
                    "x_km": round(o.x_km, 3),
                    "y_km": round(o.y_km, 3),
                    "group": o.group or None,
                    "status": o.status or None,
                }
            )
    rel = [
        {
            "from_to": r[0],
            "mode": r[1],
            "status": r[2],
            "distance": r[3],
            "limit": r[4],
            "via": r[5],
        }
        for r in b.relations
    ]
    return {
        "schema": "hexworld-ai-export-1",
        "coordinates": "HexWorld planar km, x east, y down; not WGS84",
        "meta": {k: v for k, v in b.meta.items() if k != "seed" or v is not None},
        "objects": objs,
        "relations": rel,
        "maps": [{"file": m["file"], "meaning": m["meaning"]} for m in maps_meta],
        "inputs": {k: {"status": s, "note": n} for k, (s, n) in b.inputs.items()},
    }
