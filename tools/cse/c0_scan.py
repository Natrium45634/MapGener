"""CSE C0: static scan of the cryosphere-related layer names in the repository.

Every string literal that names a layer about land ice, firn, snow or the cryosphere is
collected with its ``file:line`` and classified as a write (``x["name"] = ...``,
``setdefault``) or a read (anything else). Dynamic accesses (f-strings and prefix scans) are
listed separately: a static scan cannot prove that a field is unused, it only finds the
places to check by hand (TZ CSE section 3).

    python tools/cse/c0_scan.py OUT.json
"""

from __future__ import annotations

import json
import re
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
NAME = re.compile(r"[\"']([a-z][a-z0-9_]*(?:ice|glacier|snow|firn|cryo|nival)[a-z0-9_]*)[\"']")
WRITE = re.compile(r"\[\s*[\"'][a-z0-9_]+[\"']\s*\]\s*=[^=]|setdefault\(\s*[\"']")
DYN = re.compile(r"f[\"'](?:cryo_|land_ice|snow_|firn_)\{|startswith\(\s*[\"'](?:cryo_|snow|firn|ice)")
SKIP_PARTS = {"__pycache__", ".git"}


def area(p: Path) -> str:
    s = p.relative_to(ROOT).as_posix()
    if s.startswith("tests/"):
        return "test"
    if s.startswith("tools/"):
        return "tool"
    if "/cryo/" in s:
        return "cryo"
    if "/gui" in s or "/ui/" in s or "panel" in s or "render" in s:
        return "gui"
    if "export" in s or "persist" in s or "save" in s or "io" in Path(s).stem:
        return "io"
    return "src"


def main(argv=None) -> int:
    out = Path((argv or sys.argv[1:])[0])
    hits = defaultdict(lambda: {"write": [], "read": []})
    dyn = []
    for p in sorted(ROOT.glob("**/*.py")):
        if SKIP_PARTS & set(p.parts) or p.is_relative_to(ROOT / "tools" / "cse"):
            continue
        rel = p.relative_to(ROOT).as_posix()
        for i, ln in enumerate(p.read_text(errors="replace").splitlines(), 1):
            if DYN.search(ln):
                dyn.append({"at": f"{rel}:{i}", "area": area(p), "line": ln.strip()[:160]})
            for m in NAME.finditer(ln):
                name = m.group(1)
                tail = ln[m.end() :]
                is_w = bool(re.match(r"\s*\]\s*=[^=]", tail)) or "setdefault(" in ln[: m.start()]
                hits[name]["write" if is_w else "read"].append(
                    {"at": f"{rel}:{i}", "area": area(p)}
                )
    rows = {}
    for name, h in sorted(hits.items()):
        by = lambda kind: sorted({e["area"] for e in h[kind]})  # noqa: E731
        rows[name] = {
            "writers": h["write"],
            "readers": h["read"],
            "writer_areas": by("write"),
            "reader_areas": by("read"),
            "n_src_readers_outside_cryo": sum(
                e["area"] in ("src", "gui", "io") for e in h["read"]
            ),
        }
    out.write_text(json.dumps({"names": rows, "dynamic": dyn}, indent=1))
    print(len(rows), "names,", len(dyn), "dynamic accesses")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
