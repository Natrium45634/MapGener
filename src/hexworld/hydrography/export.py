"""Export of the hydrography (TZ 6.1.2 §11.3): the whole graph, not what the view shows.

Format ``hexworld_hydrography``: world coordinates in km (x east, y south) of a fictional
world — no EPSG code and no fake longitude / latitude. Every reach, river and system is
included (hidden by LOD or not), with ids, units, quality and the version."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from ..names import ru
from .model import HYDROGRAPHY_VERSION


def to_dict(project, hg) -> dict:
    lay = project.layout
    reaches = []
    for r in hg.reaches:
        d = {k: v for k, v in r.items() if k not in ("xs", "ys")}
        d["line_km"] = [[round(float(a), 3), round(float(b), 3)]
                        for a, b in zip(r.get("xs", []), r.get("ys", []), strict=True)]  # fmt: skip
        d["cells"] = [int(c) for c in hg.reach_cells_of(r["id"]).tolist()]
        reaches.append(d)
    rivers = []
    for r in hg.rivers:
        d = dict(r)
        name = hg.display_name(r["id"])
        d["name_latin"] = name
        d["name_ru"] = ru(name) if name else None
        if d.get("delta"):
            dd = dict(d["delta"])
            dd["branches"] = [{k: (np.asarray(v).round(3).tolist() if k in ("xs", "ys") else v)
                               for k, v in b.items()} for b in dd["branches"]]  # fmt: skip
            d["delta"] = dd
        rivers.append(d)
    return {
        "schema": "hexworld_hydrography",
        "version": HYDROGRAPHY_VERSION,
        "seed": project.config.seed,
        "crs": {
            "kind": "hexworld_world_km",
            "x": "east, km",
            "y": "south, km",
            "note": "fictional world; not EPSG:4326",
        },  # fmt: skip
        "grid": {
            "width": lay.width,
            "height": lay.height,
            "spacing_km": lay.spacing_km,
            "layout": "flat-top odd-q",
            "cell_id": "row * width + col",
        },  # fmt: skip
        "units": {
            "discharge": "m3/s",
            "area": "km2",
            "length": "m",
            "height": "m",
            "width": "m",
            "sediment": "kg/yr",
        },  # fmt: skip
        "quality": hg.quality,
        "ledger": hg.ledger,
        "reaches": reaches,
        "rivers": rivers,
        "systems": hg.systems,
        "overrides": hg.overrides,
    }


def _default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


def export(project, hg, folder) -> list[Path]:
    """Write ``hydrography.json`` and ``rivers.csv`` into ``folder``."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    p1 = folder / "hydrography.json"
    p1.write_text(json.dumps(to_dict(project, hg), default=_default, ensure_ascii=False),
                  encoding="utf-8")  # fmt: skip
    p2 = folder / "rivers.csv"
    with p2.open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["id", "key", "name_ru", "parent", "system", "q_m3s", "length_km", "area_km2",
                    "size_class", "mouth_type", "regime", "rank_q", "partial"])  # fmt: skip
        for r in hg.rivers:
            name = hg.display_name(r["id"])
            w.writerow([r["id"], r["key"], ru(name) if name else "", r["parent"], r["system"],
                        round(r["q_m3s"], 3), round(r["length_m"] / 1000, 2),
                        round(r["area_km2"], 1),
                        r["size_label"], r["mouth_type"], r["regime"], r["rank_q"] or "",
                        int(r["partial"])])  # fmt: skip
    return [p1, p2]
