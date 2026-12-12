"""Maps of one world under every naming strategy (TZ 2.1 §12.3): same physics, same scale.

Usage::

    QT_QPA_PLATFORM=offscreen python tools/toponymy/maps21.py WORLD_DIR OUT_DIR
        [--view relief] [--quality medium] [--styles a,b,...] [--crop x0,y0,x1,y1]

Writes ``<world>_<strategy>.png`` for legacy, Toponymy 2.0 and every 2.1 style, rendered by
the application's own snapshot code with geographic names on, plus
``<world>_styles_mixed.png``: the land of the mixed style coloured by the component that names
each place (anchors of named objects; a picture of the provinces). The world on disk is not
changed: every strategy is applied to the project in memory only.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

STYLES = ("realistic", "fantasy_classic", "elven", "dwarven", "orcish", "fantasy_mixed",
          "ancient_mythic", "dark_fantasy")  # fmt: skip
COMPONENT_COLOURS = {"fantasy_classic": "#3b6fb6", "elven": "#2e9e5b", "dwarven": "#a0522d",
                     "orcish": "#c8302f"}  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("out")
    ap.add_argument("--view", default="relief")
    ap.add_argument("--quality", default="medium")
    ap.add_argument("--styles", default=",".join(STYLES))
    ap.add_argument("--crop", help="x0,y0,x1,y1 in pixels of the rendered image")
    a = ap.parse_args(argv)
    from PySide6.QtWidgets import QApplication

    from hexworld.atlas.build import build_atlas
    from hexworld.gui import snapshot as snap
    from hexworld.io import load_project
    from hexworld.toponymy.v2 import api

    QApplication.instance() or QApplication([])
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    p = load_project(a.world)
    name = Path(a.world).name
    atlas = build_atlas(p)
    crop = tuple(int(v) for v in a.crop.split(",")) if a.crop else None

    def shot(tag):
        img = snap.compose(p, a.view, None, None, a.quality, names=True, legend=False)
        if crop:
            img = img.copy(crop[0], crop[1], crop[2] - crop[0], crop[3] - crop[1])
        path = out / f"{name}_{tag}.png"
        img.save(str(path), "PNG")
        print(path, flush=True)

    from hexworld.toponymy.v2.adapter import collect

    anchors = {c["feature_id"]: c.get("anchor_hex") for c in collect(p, atlas)}
    # legacy: the names the world had before any 2.x engine
    for e in ("v2", "v2.1"):
        api.set_active(p, False, engine=e)
    shot("legacy")
    api.generate(p, {"naming_engine": "v2"}, scope="all_unlocked", atlas=atlas)
    api.set_active(p, True, engine="v2")
    shot("v2")
    styles = [s for s in a.styles.split(",") if s]
    for st in styles:
        cfg = {"naming_engine": "v2.1", "style_id": st}
        res = api.generate(p, cfg, scope="all_unlocked", atlas=atlas)
        api.set_active(p, True, engine="v2.1")
        shot(f"v21_{st}")
        if st == "fantasy_mixed":
            recs = res["registry"]["records"]
            mixed_map(p, atlas, recs, anchors, out / f"{name}_styles_mixed.png")
    return 0


def mixed_map(p, atlas, recs, anchors, path):
    """Land in grey, every named object's anchor hex coloured by its component style."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np

    x, y = p.geometry.layout.centers()
    land = np.asarray(atlas.land_mask, bool).reshape(x.shape)
    fig, ax = plt.subplots(figsize=(10, 7.5), dpi=120)
    ax.scatter(x[land], y[land], s=1, c="#d9d6cf", linewidths=0)
    for st, col in COMPONENT_COLOURS.items():
        pts = [anchors.get(f) for f, r in recs.items() if r.get("style_id") == st]
        pts = [(x[rw, cl], y[rw, cl]) for cl, rw in (q for q in pts if q is not None)]
        if pts:
            pts = np.asarray(pts)
            ax.scatter(pts[:, 0], pts[:, 1], s=14, c=col, label=f"{st} ({len(pts)})")
    ax.set_aspect("equal")
    ax.invert_yaxis()
    ax.set_xticks([])
    ax.set_yticks([])
    ax.legend(loc="lower left", fontsize=8)
    ax.set_title("Смешанное фэнтези: стиль, назвавший объект (якорные гексы)")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)
    print(path, flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
