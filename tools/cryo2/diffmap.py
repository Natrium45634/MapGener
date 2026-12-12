"""Difference map of a cryo spin-up against a reference (same world, same time).

Three panels: ice thickness of the reference, thickness difference candidate − reference,
and the ice-body cover of both (only in the reference, only in the candidate, in both).

    python tools/cryo2/diffmap.py CAND_DIR REF_DIR --out map.png [--time 5000]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import ListedColormap, TwoSlopeNorm  # noqa: E402

RHO_I = 917.0


def _final(folder: Path, time: float | None):
    run = json.loads((folder / "run.json").read_text())
    snaps = run["snapshots"]
    s = snaps[-1] if time is None else next(x for x in snaps if abs(x["t"] - time) < 1e-6)
    return run, s["t"], dict(np.load(folder / s["file"]))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("cand", type=Path)
    ap.add_argument("ref", type=Path)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--time", type=float, default=None)
    a = ap.parse_args()
    g = dict(np.load(a.ref / "grid.npz"))
    w, hgt = int(g["width"]), int(g["height"])
    _, t, r = _final(a.ref, a.time)
    _, tc, c = _final(a.cand, t)
    area = g["A"]
    h_r = r["ice_kg"] / (RHO_I * area)
    h_c = c["ice_kg"] / (RHO_I * area)
    d = h_c - h_r
    body_r = r["f"] > 0
    body_c = c["f"] > 0

    def img(v):
        return v.reshape(hgt, w)

    land = img(g["land"].astype(float))
    fig, ax = plt.subplots(1, 3, figsize=(18, 18 * hgt / w / 3 + 1.2), constrained_layout=True)
    base = np.where(land > 0, 0.88, 0.97)

    ax[0].imshow(img(base), cmap="gray", vmin=0, vmax=1, origin="upper")
    hr = np.ma.masked_where(~img(body_r), img(h_r))
    im0 = ax[0].imshow(hr, cmap="Blues", origin="upper")
    fig.colorbar(im0, ax=ax[0], shrink=0.7, label="толщина льда эталона, м")
    ax[0].set_title(f"{a.ref.name}: толщина, t = {t:g} лет")

    ax[1].imshow(img(base), cmap="gray", vmin=0, vmax=1, origin="upper")
    lim = float(np.nanpercentile(np.abs(d[body_r | body_c]), 99)) if (body_r | body_c).any() else 1
    lim = max(lim, 1.0)
    dm = np.ma.masked_where(~img(body_r | body_c), img(d))
    im1 = ax[1].imshow(
        dm, cmap="RdBu_r", norm=TwoSlopeNorm(0, -lim, lim), origin="upper", interpolation="none"
    )
    fig.colorbar(im1, ax=ax[1], shrink=0.7, label="кандидат − эталон, м (99-й процентиль)")
    ax[1].set_title(f"{a.cand.name} − {a.ref.name}: толщина")

    cover = np.where(g["land"], 1, 0)
    cover[body_r & body_c] = 2
    cover[body_r & ~body_c] = 3
    cover[~body_r & body_c] = 4
    cm = ListedColormap(["#f7f7f7", "#dddddd", "#8fa9c0", "#d0453a", "#2b6fd6"])
    ax[2].imshow(img(cover), cmap=cm, vmin=0, vmax=4, origin="upper", interpolation="none")
    ax[2].set_title(
        f"тело ледника: серо-синее — у обоих,\nкрасное — только эталон ({int((cover == 3).sum())}"
        f" гексов), синее — только кандидат ({int((cover == 4).sum())})",
        fontsize=9,
    )
    for x in ax:
        x.set_xticks([])
        x.set_yticks([])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(a.out, dpi=90)
    print(a.out)


if __name__ == "__main__":
    main()
