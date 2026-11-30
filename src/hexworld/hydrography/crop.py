"""A crop of a parent hydrography (TZ 6.1.2 T15, contract C07).

A crop is a *view* of the parent network, not a new world: every reach piece, river and
system keeps the parent's id, key and name, discharge comes from the parent, and where a
channel crosses the crop edge it gets a **port** (``crop_inlet`` / ``crop_exit``) that
refers to the parent river and its real mouth. The crop edge is never a new mouth, a new
source or a terminal.
"""

from __future__ import annotations

import numpy as np


def crop_hydrography(hg, width: int, col0: int, row0: int, cols: int, rows: int) -> dict:
    """Pieces of ``hg`` inside the window ``cols`` x ``rows`` at (``col0``, ``row0``)."""
    n = hg.receiver.size
    cell = np.arange(n)
    c, r = cell % width, cell // width
    inside = (c >= col0) & (c < col0 + cols) & (r >= row0) & (r < row0 + rows)
    q = hg.q if hg.q is not None else np.zeros(n)
    pieces, ports = [], []
    rivers: dict[int, dict] = {}
    for rid, rec in enumerate(hg.reaches):
        cells = hg.reach_cells_of(rid)
        ins = inside[cells]
        if not ins.any():
            continue
        # contiguous runs of the reach inside the crop
        edges = np.flatnonzero(np.diff(np.r_[0, ins.astype(np.int8), 0]))
        for a, b in zip(edges[0::2].tolist(), edges[1::2].tolist(), strict=True):
            run = cells[a:b]
            first, last = int(run[0]), int(run[-1])
            up_out = a > 0 or any(not inside[hg.reach_cells_of(u)[-1]] for u in rec["upstream"])
            nxt = rec["next_reach"]
            down_out = b < cells.size or (nxt >= 0 and not inside[int(hg.reach_cells_of(nxt)[0])])
            if rec["next_reach"] < 0 and b == cells.size:
                down_out = False  # the real mouth of the parent lies inside the crop
            pieces.append({"parent_reach": rid, "river": rec["river"], "cells": run.tolist(),
                           "q_m3s": float(q[last]),
                           "clipped": bool(up_out or down_out)})  # fmt: skip
            river = hg.rivers[rec["river"]]
            if up_out:
                if a > 0:
                    q_in = float(q[int(cells[a - 1])])
                else:  # tributaries joining just outside the crop
                    q_in = float(sum(q[int(hg.reach_cells_of(u)[-1])] for u in rec["upstream"]
                                     if not inside[hg.reach_cells_of(u)[-1]]))  # fmt: skip
                ports.append({"kind": "crop_inlet", "cell": first, "parent_reach": rid,
                              "river": rec["river"], "river_key": river["key"],
                              "q_in_m3s": q_in})  # fmt: skip
            if down_out:
                ports.append({"kind": "crop_exit", "cell": last, "parent_reach": rid,
                              "river": rec["river"], "river_key": river["key"],
                              "parent_mouth_type": river.get("mouth_type"),
                              "q_out_m3s": float(q[last])})  # fmt: skip
            entry = rivers.setdefault(rec["river"], {
                "id": rec["river"], "key": river["key"], "name": hg.display_name(rec["river"]),
                "mouth_type": river.get("mouth_type"), "system": river["system"],
                "clipped": False, "mouth_inside": bool(inside[river["mouth_cell"]]),
            })  # fmt: skip
            entry["clipped"] = entry["clipped"] or bool(up_out or down_out)
    return {
        "window": {"col0": col0, "row0": row0, "cols": cols, "rows": rows},
        "pieces": pieces,
        "ports": ports,
        "rivers": sorted(rivers.values(), key=lambda d: d["id"]),
        "note": "view of the parent network: ids, Q and mouths from the parent; the crop edge "
        "is a port, never a mouth or source",
    }
