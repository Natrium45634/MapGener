"""Intraplate seamount field and island arcs of the sea floor (4.6 realism update).

Seamounts [Ф/А]
---------------
Most of the ~10^5 seamounts higher than 1 km of the real ocean floor are not on hotspot
chains: they are scattered volcanoes built near the ridges or later on the plate (Wessel et
al. 2010, Kim & Wessel 2011: about one >1 km seamount per 10-15 thousand km^2, heights with
a heavy tail). Here they are a Poisson field in the **plate frame** (material coordinates),
so they ride with the plate and every window / resolution sees the same edifices:

* cells of ``CELL_KM`` hold 0-4 seamounts (Poisson, mean 0.45; a seeded integer hash of
  the cell, no RNG state);
* height ``h = 800 u^-0.42`` m, capped at 5.5 km; basal radius ``5-9 h`` (flanks 6-11 deg);
* each formed ``e`` Ma ago (exponential, mean 25 Ma, never before its crust); it subsided
  with the crust since then: ``top_now = top_then - (PS(age) - PS(age - e))``;
* a top that reached the sea surface when built was planed at the wave base (-40 m) and
  sank as a **guyot**; a young one still above the sea is a **volcanic island**.

Island arcs [Ф/А]
-----------------
Where oceanic crust subducts under oceanic crust, the overriding plate carries a volcanic
arc platform 120-200 km from the trench axis (Mariana, Tonga, Aleutian, Lesser Antilles):
thick arc crust standing 1-2 km below the sea, with the arc cones of v3 on top. The platform
is a broad ridge (``ARC_PLATFORM``) whose top varies along strike; with the cones it makes
chains of islands - archipelagos, not one continuous strip of land.
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from ..rng import Stream
from .ocean_age import parsons_sclater_depth

CELL_KM = 110.0
MEAN_PER_CELL = 0.45
WAVE_BASE_M = -40.0
#: distance of the arc axis from the trench, its half-width and the depth of its crest, km / m
ARC_DISTANCE_KM = 165.0
ARC_SIGMA_KM = 48.0
ARC_CREST_M = -1000.0

_M1 = np.uint64(0x9E3779B97F4A7C15)
_M2 = np.uint64(0xBF58476D1CE4E5B9)
_M3 = np.uint64(0x94D049BB133111EB)


def _mix(x):
    with np.errstate(over="ignore"):
        x = x + _M1
        x = (x ^ (x >> np.uint64(30))) * _M2
        x = (x ^ (x >> np.uint64(27))) * _M3
        return x ^ (x >> np.uint64(31))


def _uniform(base: np.uint64, i, j, k, field: int):
    """Uniform [0, 1) per (cell i, cell j, slot k, field): pure function of the seed."""
    with np.errstate(over="ignore"):
        h = _mix(base ^ np.uint64(field * 0x632BE59BD9B4E019 & 0xFFFFFFFFFFFFFFFF))
        h = _mix(
            h ^ (np.asarray(i, dtype=np.int64).astype(np.uint64) * np.uint64(0x8CB92BA72F3D8DD7))
        )
        h = _mix(
            h ^ (np.asarray(j, dtype=np.int64).astype(np.uint64) * np.uint64(0xD6E8FEB86659FD93))
        )
        h = _mix(h ^ np.asarray(k, dtype=np.int64).astype(np.uint64))
    return (h >> np.uint64(11)).astype(np.float64) / float(2**53)


def seamount_catalogue(seed: str, x0, y0, x1, y1, mean_per_cell: float = MEAN_PER_CELL):
    """Seamounts (plate-frame km) of every cell touching the rectangle, as arrays."""
    base = np.uint64(int(Stream(seed, "geomorph/seamount_field").integer(2**62)))
    i0, i1 = int(np.floor(x0 / CELL_KM)) - 1, int(np.floor(x1 / CELL_KM)) + 1
    j0, j1 = int(np.floor(y0 / CELL_KM)) - 1, int(np.floor(y1 / CELL_KM)) + 1
    ii, jj = np.meshgrid(np.arange(i0, i1 + 1), np.arange(j0, j1 + 1), indexing="ij")
    ii, jj = ii.ravel(), jj.ravel()
    # Poisson count by inversion of the cumulative distribution (at most 4 per cell)
    u = _uniform(base, ii, jj, 0, 1)
    lam = mean_per_cell
    p = np.exp(-lam)
    cdf = p
    count = np.zeros(ii.size, dtype=np.int64)
    for k in range(1, 5):
        count += u > cdf
        p *= lam / k
        cdf += p
    rows = []
    for k in range(4):
        sel = count > k
        if not sel.any():
            continue
        ci, cj = ii[sel], jj[sel]
        fx = _uniform(base, ci, cj, k, 2)
        fy = _uniform(base, ci, cj, k, 3)
        fh = _uniform(base, ci, cj, k, 4)
        fr = _uniform(base, ci, cj, k, 5)
        fe = _uniform(base, ci, cj, k, 6)
        h = np.minimum(800.0 * np.maximum(fh, 1e-4) ** -0.42, 5500.0)
        rows.append(
            np.column_stack(
                [
                    (ci + fx) * CELL_KM,
                    (cj + fy) * CELL_KM,
                    h,
                    h / 1000.0 * (5.0 + 4.0 * fr),
                    -25.0 * np.log(np.maximum(1.0 - fe, 1e-9)),  # eruption age, Ma
                ]
            )
        )
    if not rows:
        return np.zeros((0, 5))
    return np.concatenate(rows, axis=0)


def seamount_field(seed, mx, my, age_ma, marine, spacing_km, ridge_depth_m, blend, amount=1.0):
    """Relief (m) the seamount field adds to marine hexes, and its classes.

    Returns ``relief``, ``summit_now`` (m vs the datum, NaN off seamounts), ``kind``
    (0 none, 1 seamount, 2 guyot, 3 island), and a summary. Heights are the mean over the
    hex footprint (``r_eff = sqrt(r^2 + (0.6 s)^2)``, volume kept); the summit is reported
    separately like the v3 volcanoes.
    """
    n = mx.size
    relief = np.zeros(n)
    summit = np.full(n, np.nan)
    kind = np.zeros(n, dtype=np.uint8)
    m = np.nonzero(marine)[0]
    summary = {"field_seamounts": 0, "field_guyots": 0, "field_islands": 0}
    if m.size == 0:
        return relief, summit, kind, summary
    pad = 2.5 * float(np.sqrt((5.5 * 9.0) ** 2 + (0.6 * spacing_km) ** 2)) + 10.0
    cat = seamount_catalogue(
        seed,
        mx[m].min() - pad,
        my[m].min() - pad,
        mx[m].max() + pad,
        my[m].max() + pad,
        mean_per_cell=MEAN_PER_CELL * max(float(amount), 0.0),
    )
    if cat.shape[0] == 0:
        return relief, summit, kind, summary
    sx, sy, h, r, erupt = cat.T
    r_eff = np.sqrt(r * r + (0.6 * spacing_km) ** 2)
    h_eff = h * (r / r_eff) ** 2
    tree = cKDTree(np.column_stack([sx, sy]))
    # a fixed reach (the largest possible edifice), not the largest of this catalogue: the
    # catalogue depends on the window, the reach must not (window-independent relief)
    r_max = 5.5 * 9.0
    reach = 2.5 * float(np.sqrt(r_max * r_max + (0.6 * spacing_km) ** 2))
    k = min(6, sx.size)
    d, idx = tree.query(np.column_stack([mx[m], my[m]]), k=k, distance_upper_bound=reach)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    ok = np.isfinite(d)
    idx_c = np.where(ok, idx, 0)
    age_here = np.nan_to_num(age_ma[m], nan=100.0)
    # every seamount sits on crust it erupted through: subsidence since the eruption
    e = np.minimum(erupt[idx_c], age_here[:, None])
    a_then = np.clip(age_here[:, None] - e, 0.0, None)
    ps_now = parsons_sclater_depth(age_here, ridge_depth_m, blend_ma=blend)[:, None]
    ps_then = parsons_sclater_depth(a_then, ridge_depth_m, blend_ma=blend)
    sink = ps_now - ps_then
    top_then = -ps_then + h[idx_c]
    planed = top_then > WAVE_BASE_M
    # a planed top lost the part above the wave base: lower the cone by that much
    cut = np.where(planed & (e > 1.5), top_then - WAVE_BASE_M, 0.0)
    shape = np.exp(-0.5 * (d / r_eff[idx_c]) ** 2)
    shape = np.where(ok, shape, 0.0)
    contrib = (h_eff[idx_c] - cut * (r[idx_c] / r_eff[idx_c]) ** 2) * shape
    relief[m] = np.clip(contrib, 0.0, None).sum(axis=1)
    near = np.argmax(np.where(ok, shape, -1.0), axis=1)
    rows = np.arange(m.size)
    on = shape[rows, near] > 0.6
    top_now = top_then[rows, near] - cut[rows, near] - sink[rows, near]
    summit[m[on]] = top_now[on]
    guy = on & planed[rows, near] & (e[rows, near] > 1.5) & (top_now < -150.0)
    isl = on & (top_now > 0.0)
    kind[m[on]] = 1
    kind[m[guy]] = 2
    kind[m[isl]] = 3
    summary = {
        "field_seamounts": int(np.unique(idx[ok & (shape > 0.6)]).size),
        "field_guyots": int(guy.sum()),
        "field_islands": int(isl.sum()),
        "catalogue_per_10k_km2": round(
            float(
                cat.shape[0]
                * 1e4
                / max((mx[m].max() - mx[m].min() + 120) * (my[m].max() - my[m].min() + 120), 1.0)
            ),
            3,
        ),
    }
    return relief, summit, kind, summary


#: intraplate volcanic island groups (Canaries, Azores, Cape Verde, Comoros, Madeira) [Ф/А]
CLUSTER_CELL_KM = 2000.0
#: chance that a cluster cell holds a group: one group per ~3e7 km^2 of floor, about the
#: number of intraplate island groups off the hotspot chains on Earth (~12 in 3.6e8 km^2)
CLUSTER_CHANCE = 0.13
#: subaerial erosion of an island above the sea, m per Ma (shields lose 1-3 km in 10-20 Ma)
ISLAND_EROSION_M_PER_MA = 90.0
#: largest flank scale (Gaussian sigma) of a cluster edifice: a cone of basal radius R and
#: height H has the volume of a Gaussian of sigma = R / sqrt(6) ~ 0.41 R; R = 5.5-8 H, km
_CLUSTER_R_MAX = 0.45 * 7.5 * 8.0


def cluster_catalogue(seed: str, x0, y0, x1, y1, density: float = 1.0):
    """Intraplate volcanic groups of every cluster cell touching the rectangle.

    Returns ``(groups, edifices)``: ``groups`` rows ``cx, cy, swell_radius_km, swell_m,
    gid``; ``edifices`` rows ``x, y, height_m, radius_km, age_ma, gid, summit_cap_m``
    (plate frame).
    A pure function of the seed and the cell indices: every window sees the same groups.
    """
    base = np.uint64(int(Stream(seed, "geomorph/volcanic_clusters").integer(2**62)))
    i0, i1 = int(np.floor(x0 / CLUSTER_CELL_KM)) - 1, int(np.floor(x1 / CLUSTER_CELL_KM)) + 1
    j0, j1 = int(np.floor(y0 / CLUSTER_CELL_KM)) - 1, int(np.floor(y1 / CLUSTER_CELL_KM)) + 1
    groups, edifices = [], []
    chance = min(CLUSTER_CHANCE * max(float(density), 0.0), 0.9)
    for i in range(i0, i1 + 1):
        for j in range(j0, j1 + 1):
            u = np.array([_uniform(base, i, j, 0, f) for f in range(1, 12)])
            if u[0] >= chance:
                continue
            gid = len(groups)
            cx, cy = (
                (i + 0.15 + 0.7 * u[1]) * CLUSTER_CELL_KM,
                (j + 0.15 + 0.7 * u[2]) * CLUSTER_CELL_KM,
            )
            theta = np.pi * u[3]
            aspect = 1.0 + 2.0 * u[4]  # round groups (Azores) to strings (Canaries)
            sigma = 50.0 + 170.0 * u[5]  # spread of the vents along the long axis, km
            swell_r = 1.6 * sigma + 150.0
            swell_h = 500.0 + 1300.0 * u[6]  # the thermal swell (Hawaii ~1.2 km, Cape Verde ~2)
            young = 3.0 * u[7]  # age of the youngest vent, Ma
            span = 2.0 + 23.0 * u[8]  # the group's age progression, Ma
            # number of edifices: 1 (St Helena) to ~12 (Canaries + seamounts)
            lam = 4.0
            k, p_, cdf = 0, np.exp(-lam), np.exp(-lam)
            while u[9] > cdf and k < 11:
                k += 1
                p_ *= lam / k
                cdf += p_
            count = k + 1
            groups.append([cx, cy, swell_r, swell_h, gid])
            slots = np.arange(1, count + 1)
            e = np.column_stack([_uniform(base, i, j, slots, f) for f in range(20, 26)])
            # Gaussian offsets along / across the group axis (Box-Muller)
            g1 = np.sqrt(-2.0 * np.log(np.maximum(e[:, 0], 1e-12))) * np.cos(2 * np.pi * e[:, 1])
            g2 = np.sqrt(-2.0 * np.log(np.maximum(e[:, 0], 1e-12))) * np.sin(2 * np.pi * e[:, 1])
            a_off, c_off = g1 * sigma, g2 * sigma / aspect
            ex = cx + a_off * np.cos(theta) - c_off * np.sin(theta)
            ey = cy + a_off * np.sin(theta) + c_off * np.cos(theta)
            h = 3800.0 + 4500.0 * e[:, 2] ** 1.5  # Tenerife ~7 km above its floor
            # basal radius 5.5-8 x the height (Tenerife: ~50 km for 7 km), as a Gaussian sigma
            r = 0.45 * h / 1000.0 * (5.5 + 2.5 * e[:, 3])
            # the age grows along the axis (the Canaries: 20 Ma in the east, <1 Ma in the
            # west), with scatter
            rank = np.clip(0.5 + g1 / 4.0, 0.0, 1.0)
            scatter = 0.25 * (e[:, 4] - 0.5)
            age = young + span * np.clip(rank + scatter, 0.0, 1.0)
            # the flanks of a tall island fail and its load bends the plate: summits stand
            # at most 2-4.2 km above the sea (Teide 3.7, Fogo 2.8, Pico 2.4 km)
            cap = 2000.0 + 2200.0 * e[:, 5]
            ids = np.full(count, gid, dtype=np.float64)
            r = np.minimum(r, _CLUSTER_R_MAX)
            edifices.append(np.column_stack([ex, ey, h, r, age, ids, cap]))
    g = np.asarray(groups, dtype=np.float64).reshape(-1, 5)
    ed = np.concatenate(edifices, axis=0) if edifices else np.zeros((0, 7))
    return g, ed


def volcanic_clusters(seed, mx, my, age_ma, marine, spacing_km, ridge_depth_m, blend,
                      density=1.0, amount=1.0, weight=None):  # fmt: skip
    """Relief (m) of intraplate volcanic island groups away from plate boundaries [Ф/А].

    Groups of 1-12 large shields on a thermal swell, with an age progression along the
    group (Canaries, Madeira, Azores, Cape Verde, Comoros; Codex 86 / 176-177 / 184 / 276):
    not on a line from a fixed source and not tied to a trench. Each edifice was built
    ``age`` Ma ago on the crust of its time, subsided with it, and the part above the sea
    was eroded (``ISLAND_EROSION_M_PER_MA``); a top that sank below the wave base after
    standing above it is a guyot. Heights are averaged over the hex footprint like the
    seamount field (``r_eff = sqrt(r^2 + (0.6 s)^2)``, volume kept).

    ``weight`` (0..1 per point, default 1) fades the swell and the shields towards masked
    floor (trenches, continental margins), so a group near them has no cliff at the mask.

    Returns ``relief``, ``summit`` (m vs the datum, NaN off edifices), ``kind`` (0 none,
    1 seamount, 2 guyot, 3 island), ``group`` (id or -1), ``rows`` (group catalogue) and a
    summary.
    """
    n = mx.size
    relief = np.zeros(n)
    summit = np.full(n, np.nan)
    kind = np.zeros(n, dtype=np.uint8)
    group = np.full(n, -1, dtype=np.int32)
    summary = {"cluster_groups": 0, "cluster_edifices": 0, "cluster_summit_island_hexes": 0}
    m = np.nonzero(marine)[0]
    if m.size == 0 or density <= 0.0:
        return relief, summit, kind, group, [], summary
    pad = 3.0 * (220.0 * 1.6 + 150.0)
    groups, ed = cluster_catalogue(
        seed, mx[m].min() - pad, my[m].min() - pad, mx[m].max() + pad, my[m].max() + pad, density
    )
    if ed.shape[0] == 0:
        return relief, summit, kind, group, [], summary
    lift = max(float(amount), 0.0) ** 0.25  # the island setting: taller or lower shields
    ex, ey, h, r, erupt, gid, cap = ed.T
    h = h * lift
    px, py = mx[m], my[m]
    age_here = np.nan_to_num(age_ma[m], nan=100.0)
    wt = np.ones(m.size) if weight is None else np.clip(np.asarray(weight, float)[m], 0.0, 1.0)
    # the swell: a broad flat dome under the group, fixed in the plate frame
    swell = np.zeros(m.size)
    for cx, cy, sr, sh, _g in groups:
        d2 = ((px - cx) ** 2 + (py - cy) ** 2) / (sr * sr)
        swell = np.maximum(swell, sh * lift * np.exp(-0.5 * d2 * d2))
    swell = swell * wt
    # every edifice stands on the crust of the hex it covers (a local value: no search for
    # the vent's own hex, which would make the relief depend on the window)
    tree = cKDTree(np.column_stack([ex, ey]))
    reach = 2.5 * float(np.sqrt(_CLUSTER_R_MAX**2 + (0.6 * spacing_km) ** 2))
    k = min(8, ex.size)
    d, idx = tree.query(np.column_stack([px, py]), k=k, distance_upper_bound=reach)
    if k == 1:
        d, idx = d[:, None], idx[:, None]
    ok = np.isfinite(d)
    idx_c = np.where(ok, idx, 0)
    e_age = np.minimum(erupt[idx_c], age_here[:, None])
    a_then = np.clip(age_here[:, None] - e_age, 0.0, None)
    ps_then = parsons_sclater_depth(a_then, ridge_depth_m, blend_ma=blend)
    ps_now = parsons_sclater_depth(age_here, ridge_depth_m, blend_ma=blend)[:, None]
    floor_then = -ps_then + swell[:, None]
    h_pair = np.clip(np.minimum(h[idx_c] * wt[:, None], cap[idx_c] - floor_then), 0.0, None)
    top_then = floor_then + h_pair
    # erosion of the part above the sea; a top worn to the wave base is planed (guyot)
    above = np.clip(top_then - WAVE_BASE_M, 0.0, None)
    worn = np.minimum(above, ISLAND_EROSION_M_PER_MA * e_age)
    planed = (top_then > 0.0) & (worn >= above - 1e-6) & (e_age > 1.5)
    top_now = top_then - worn - (ps_now - ps_then)
    r_eff = np.sqrt(r * r + (0.6 * spacing_km) ** 2)
    h_eff = np.clip(h_pair - worn, 0.0, None) * (r[idx_c] / r_eff[idx_c]) ** 2
    shape = np.where(ok, np.exp(-0.5 * (np.where(ok, d, 0.0) / r_eff[idx_c]) ** 2), 0.0)
    # neighbouring shields merge (Hawaii, Tenerife + Anaga), but a saddle between two cones
    # is not their summed height: the tallest one plus half of the others
    parts = h_eff * shape
    top_part = parts.max(axis=1)
    relief[m] = swell + top_part + 0.5 * (parts.sum(axis=1) - top_part)
    near = np.argmax(np.where(ok, shape, -1.0), axis=1)
    rows = np.arange(m.size)
    on = shape[rows, near] > 0.6
    t_near = top_now[rows, near]
    summit[m[on]] = t_near[on]
    kind[m[on]] = 1
    kind[m[on & planed[rows, near] & (t_near < -150.0)]] = 2
    kind[m[on & (t_near > 0.0)]] = 3
    in_group = swell > 100.0
    if in_group.any():
        d2g = (px[in_group, None] - groups[None, :, 0]) ** 2 + (
            py[in_group, None] - groups[None, :, 1]
        ) ** 2
        group[m[in_group]] = groups[np.argmin(d2g, axis=1), 4].astype(np.int32)
    seen = np.unique(group[group >= 0])
    rows_out = [
        {
            "id": f"volcanic_group:{int(g[4])}",
            "x_km": round(float(g[0]), 2),
            "y_km": round(float(g[1]), 2),
            "swell_radius_km": round(float(g[2]), 1),
            "swell_m": round(float(g[3] * lift), 1),
            "edifices": int((gid == g[4]).sum()),
            "island_hexes": int(((group == g[4]) & (kind == 3)).sum()),
            "age_ma": [
                round(float(erupt[gid == g[4]].min()), 2),
                round(float(erupt[gid == g[4]].max()), 2),
            ],
            "provenance": "intraplate volcanic group on a thermal swell [А]",
        }
        for g in groups
        if int(g[4]) in set(seen.tolist())
    ]
    summary = {
        "cluster_groups": len(rows_out),
        "cluster_edifices": int(sum(r_["edifices"] for r_ in rows_out)),
        "cluster_summit_island_hexes": int((kind == 3).sum()),
    }
    return relief, summit, kind, group, rows_out, summary


def arc_platform(z_floor, tdist, side, rate, marine, oceanic_over, along_var, amount=1.0):
    """Raise the overriding oceanic plate to the arc crest along the volcanic arc axis.

    ``along_var`` in [-1, 1] (world noise along the arc) moves the crest between -1.9 and
    -0.1 km: gaps and high segments, so the cones on top make island
    chains. Returns the added relief (>= 0).
    """
    active = np.clip(np.asarray(rate, dtype=np.float64) / 25.0, 0.0, 1.0)
    here = marine & (side == -1) & oceanic_over & np.isfinite(tdist)
    # ``amount`` (the world's island setting) raises or lowers the arc crest: more or fewer
    # cones break the sea surface
    crest = (
        ARC_CREST_M
        + 500.0 * (float(amount) - 1.0)
        + 900.0 * np.asarray(along_var, dtype=np.float64)
    )
    shape = np.exp(
        -0.5 * ((np.asarray(tdist, dtype=np.float64) - ARC_DISTANCE_KM) / ARC_SIGMA_KM) ** 2
    )
    weight = np.where(here, shape * active, 0.0)
    lift = np.clip(crest - z_floor, 0.0, None) * weight
    return lift, weight


def shelf_highs(mx, my, z, shelf, seed, amount=1.0):
    """Island highs on shallow continental shelves (drowned hills, horsts, moraines) [А].

    Archipelagos cluster: a regional modulator (1500 km) makes some coasts island-rich
    (Aegean, Dalmatia, the Canadian archipelago) and leaves others plain; the islands
    themselves are 30-180 km hills of the drowned relief. Plate-frame world noise: the same
    in every window. Returns the added relief (>= 0, m).
    """
    from ..noise import FractalNoise

    st = Stream(seed, "geomorph/shelf_highs")
    region = FractalNoise(st.child("region"), [1500.0, 700.0], [1.0, 0.4])
    hills = FractalNoise(st.child("hills"), [180.0, 70.0, 30.0], [1.0, 0.6, 0.35])
    out = np.zeros(np.shape(z))
    idx = np.nonzero(shelf)[0]
    if idx.size == 0:
        return out
    mod = np.clip(region(mx[idx], my[idx]) * 1.3 + 0.15, 0.0, 1.0)
    a = max(float(amount), 0.0)
    if a == 0.0:
        return out
    thr = 0.25 + 0.2 * (1.0 - min(a, 2.0)) / 1.0  # more islands: lower threshold
    h = np.clip((hills(mx[idx], my[idx]) - thr) / 0.45, 0.0, 1.0) ** 1.5
    out[idx] = 420.0 * np.sqrt(a) * np.clip(mod + 0.25 * (a - 1.0), 0.0, 1.0) * h
    return out
