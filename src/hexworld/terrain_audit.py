"""Quantitative terrain audit of a generated world (TG2 issue log v1.1 §5, §10.9; TZ Mineral
6.0 / Archipelagos ARC-04). Measures, never edits:

* ``neighbor_steps`` — height differences between neighbouring land hexes (TG2-04): the
  quantiles of ``|dz|`` and of the gradient ``|dz| / d`` (m/km, so the numbers compare across
  hex sizes), the share of edges above 250 / 500 / 1000 / 2000 m and the connected fronts of
  the steepest edges with their length in km;
* ``edge_rim`` — the land along the window edge against the land one ring inside (a fixed
  boundary shows as a rim);
* ``lake_stats`` — lake count by size, single-hex lakes, the share of land under lakes, the
  largest lakes (TG2-02);
* ``island_stats`` — land components that are not the large landmasses: count per area bin,
  share made of 1-2 hexes, elongation of the larger ones (TG2-01, ARC-04);
* ``audit`` — all of it as one JSON-ready dict.

All lengths in km, heights in m relative to the sea surface of the hydrology stage.
"""

from __future__ import annotations

import numpy as np
from scipy import ndimage

from .stages.hydrology import hex_graph

STEP_THRESHOLDS_M = (250.0, 500.0, 1000.0, 2000.0)
ISLAND_BINS_KM2 = (0.0, 1e3, 1e4, 1e5, 1e6)
MAJOR_LANDMASS_KM2 = 1e6


def _layers(project):
    L = project.hydro.layers
    sea = float(project.hydro.sea_level_m)
    z = np.asarray(L["elevation_m"], dtype=np.float64) - sea
    land = np.asarray(L["land_mask"], bool)
    return L, z, land


def _land_edges(project, land):
    g = hex_graph(project.layout)
    n = land.size
    a = np.repeat(np.arange(n), 6)
    b = g.nbr.ravel()
    ok = (b >= 0) & (a < np.maximum(b, 0))  # each undirected edge once
    a, b = a[ok], b[ok]
    lf = land.ravel()
    keep = lf[a] & lf[b]
    return a[keep], b[keep]


def neighbor_steps(project, front_m: float = 1000.0) -> dict:
    """Height steps between neighbouring land hexes and the fronts of the steep ones."""
    _L, z, land = _layers(project)
    a, b = _land_edges(project, land)
    zf = z.ravel()
    dz = np.abs(zf[a] - zf[b])
    d_km = float(project.layout.spacing_km)
    out = {"edges": int(dz.size), "spacing_km": d_km}
    if not dz.size:
        return out
    q = np.percentile(dz, [50, 90, 95, 99, 99.9])
    out["dz_m"] = dict(zip(("p50", "p90", "p95", "p99", "p999"), np.round(q, 1).tolist(),
                           strict=True))  # fmt: skip
    out["dz_max_m"] = round(float(dz.max()), 1)
    out["gradient_m_per_km"] = {k: round(v / d_km, 2) for k, v in out["dz_m"].items()}
    out["share_above_m"] = {str(int(t)): round(float((dz > t).mean()), 5)
                            for t in STEP_THRESHOLDS_M}  # fmt: skip
    # fronts: hexes on a steep edge, grouped by adjacency; length ~ hexes x spacing
    steep = dz > front_m
    on = np.zeros(land.size, bool)
    on[a[steep]] = True
    on[b[steep]] = True
    lab, k = ndimage.label(on.reshape(land.shape), structure=np.ones((3, 3), bool))
    sizes = np.bincount(lab.ravel())[1:] if k else np.zeros(0, int)
    out["fronts_over_m"] = front_m
    out["fronts"] = int(k)
    out["front_length_km"] = {
        "max": round(float(sizes.max() * d_km), 1) if k else 0.0,
        "p90": round(float(np.percentile(sizes, 90) * d_km), 1) if k else 0.0,
        "over_250km": int((sizes * d_km > 250.0).sum()) if k else 0,
    }
    return out


def edge_rim(project, ring: int = 3) -> dict:
    """Land on the window edge against the land ``ring`` hexes inside (mean heights and the
    mean change over the erosion stage)."""
    L, z, land = _layers(project)
    pre = L.get("pre_erosion_elevation_m")
    dz = None if pre is None else np.asarray(L["elevation_m"], float) - np.asarray(pre, float)
    h, w = land.shape
    rim = np.zeros_like(land)
    rim[0, :] = rim[-1, :] = rim[:, 0] = rim[:, -1] = True
    inner = np.zeros_like(land)
    inner[ring, ring : w - ring] = inner[h - 1 - ring, ring : w - ring] = True
    inner[ring : h - ring, ring] = inner[ring : h - ring, w - 1 - ring] = True
    out = {}
    for name, m in (("edge", rim & land), ("inside", inner & land)):
        if not m.any():
            continue
        rec = {"hexes": int(m.sum()), "mean_height_m": round(float(z[m].mean()), 1)}
        if dz is not None:
            rec["mean_erosion_change_m"] = round(float(dz[m].mean()), 1)
        out[name] = rec
    if "edge" in out and "inside" in out:
        out["rim_m"] = round(out["edge"]["mean_height_m"] - out["inside"]["mean_height_m"], 1)
    return out


def lake_stats(project) -> dict:
    L, _z, land = _layers(project)
    lake = np.asarray(L.get("lake_id", np.full(land.shape, -1)), dtype=np.int64)
    ids, cnt = np.unique(lake[lake >= 0], return_counts=True)
    area = float(project.layout.hex_area_km2)
    land_or_lake = land | (lake >= 0)
    out = {"lakes": int(ids.size),
           "lake_share_of_land": round(float((lake >= 0).sum() / max(land_or_lake.sum(), 1)), 5),
           "single_hex": int((cnt == 1).sum()),
           "two_three_hex": int(((cnt >= 2) & (cnt <= 3)).sum()),
           "largest_hexes": sorted((int(c) for c in cnt), reverse=True)[:5],
           "hex_area_km2": round(area, 1)}  # fmt: skip
    if ids.size:
        rows = np.nonzero(lake >= 0)[0]
        h = lake.shape[0]
        thirds = np.bincount(np.minimum(rows * 3 // h, 2), minlength=3)
        out["lake_hexes_by_row_third"] = thirds.tolist()
    return out


def island_stats(project) -> dict:
    """Land components below ``MAJOR_LANDMASS_KM2``: count per area bin and their shape."""
    _L, _z, land = _layers(project)
    area = float(project.layout.hex_area_km2)
    lab, k = ndimage.label(land, structure=np.array([[1, 1, 0], [1, 1, 1], [0, 1, 1]], bool))
    if not k:
        return {"islands": 0}
    sizes = np.bincount(lab.ravel())[1:]
    km2 = sizes * area
    isl = np.flatnonzero(km2 < MAJOR_LANDMASS_KM2) + 1
    bins = np.histogram(km2[isl - 1], bins=list(ISLAND_BINS_KM2) + [MAJOR_LANDMASS_KM2])[0]
    cx, cy = project.layout.centers()
    elong = []
    for comp in isl[sizes[isl - 1] >= 6]:
        m = lab == comp
        xs, ys = cx[m], cy[m]
        c = np.cov(np.vstack([xs, ys]))
        ev = np.sort(np.linalg.eigvalsh(c))
        elong.append(float(np.sqrt(ev[1] / max(ev[0], 1e-9))))
    out = {"landmasses": int(k), "islands": int(isl.size),
           "islands_by_area_km2": {f"<{int(hi)}": int(v) for hi, v in
                                   zip(list(ISLAND_BINS_KM2[1:]) + [MAJOR_LANDMASS_KM2], bins,
                                       strict=True)},
           "one_two_hex_share": round(float((sizes[isl - 1] <= 2).mean()), 3)}  # fmt: skip
    genesis = island_genesis(project, lab, isl)
    if genesis:
        out["genesis"] = genesis
    if elong:
        e = np.asarray(elong)
        out["elongation_of_6plus_hex"] = {"p50": round(float(np.median(e)), 2),
                                          "p90": round(float(np.percentile(e, 90)), 2),
                                          "over_6": int((e > 6.0).sum()),
                                          "n": int(e.size)}  # fmt: skip
    return out


#: Island genesis classes of :func:`island_genesis`, in the order they are tested.
GENESIS = ("hotspot", "intraplate_group", "arc_trench", "seamount", "shelf", "continental", "other")


def _opt(store, name):
    layers = getattr(store, "layers", None) if store is not None else None
    if not layers or name not in layers:
        return None
    return np.asarray(layers[name])


def island_genesis(project, lab, islands) -> dict:
    """Islands by what made them (ARC-01 / ARC-04: genesis shares), from the stored layers:

    * ``hotspot`` - a hotspot volcano of the history stands on the island;
    * ``intraplate_group`` - an intraplate volcanic group (``volcanic_group_m`` > 1 km);
    * ``arc_trench`` - half of it within 450 km of a trench on the overriding plate, or on
      an island-arc platform;
    * ``seamount`` - an intraplate seamount-field edifice; ``shelf`` - a shelf high;
    * ``continental`` - continental crust (fraction > 0.5) away from a trench;
    * ``other``.

    Returns ``{class: {"islands": n, "hexes": n}}``; empty when the layers are missing.
    """
    hist = getattr(project, "hist", None)
    if hist is None or not len(islands):
        return {}
    side = _opt(hist, "trench_side")
    td = _opt(hist, "trench_distance_km")
    cf = _opt(hist, "continental_fraction")
    vid = _opt(hist, "volcano_id")
    terrain = getattr(project, "terrain", None)
    arcp = _opt(terrain, "arc_platform_m")
    smf = _opt(terrain, "seamount_field_m")
    vgrp = _opt(terrain, "volcanic_group_m")
    shelf = _opt(terrain, "shelf_highs_m")
    hot_ids = {int(v["id"]) for v in (hist.volcanoes or []) if v.get("kind") == "hotspot"}
    out = {g: {"islands": 0, "hexes": 0} for g in GENESIS}
    for comp in islands:
        m = lab == comp
        if vid is not None and hot_ids and any(int(i) in hot_ids for i in np.unique(vid[m])):
            g = "hotspot"
        elif vgrp is not None and (vgrp[m] > 1000.0).mean() >= 0.3:
            g = "intraplate_group"
        elif (side is not None and td is not None and ((side[m] == -1) & (td[m] < 450.0)).mean()
              >= 0.5) or (arcp is not None and (arcp[m] > 50.0).mean() >= 0.3):  # fmt: skip
            g = "arc_trench"
        elif smf is not None and (smf[m] > 100.0).mean() >= 0.3:
            g = "seamount"
        elif shelf is not None and (shelf[m] > 1.0).mean() >= 0.3:
            g = "shelf"
        elif cf is not None and float(cf[m].mean()) > 0.5:
            g = "continental"
        else:
            g = "other"
        out[g]["islands"] += 1
        out[g]["hexes"] += int(m.sum())
    return out


def audit(project) -> dict:
    return {"neighbor_steps": neighbor_steps(project), "edge_rim": edge_rim(project),
            "lakes": lake_stats(project), "islands": island_stats(project)}  # fmt: skip
