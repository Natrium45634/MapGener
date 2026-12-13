"""Cryo 4.0 H3: computational classification of ice systems and per-system seed choice.

Research prototype, not imported by the pipeline. Definition and gates:
``docs/cryo4/BENCHMARK_PLAN.md`` section 11 (written before this code).

Classes (computational, for the seed only; the morphological class is metadata):

- ``NO_ICE``: no initial ice and the operator source at zero thickness is <= 0 on all land.
  Then ``h = 0`` is a steady state of the same operator; nothing is built.
- ``BED_DOMINATED``: A′ + operator check per system, fallback to D0.
- ``MIXED``: as BED, plus the A′ iteration of the system must not oscillate (<= 5 %).
- ``ICE_DOMINATED`` / ``UNCERTAIN``: D0 (A′ is not built).

Systems are connected components of the reach of the balance flux on the filled bed, grown
by 2 cells, so glaciers that may merge stay one system (no artificial barrier). A′ is built
once on the union of the BED/MIXED systems; flux leaving that region other than at the
window edge marks the system ``REACH_UNDERESTIMATED`` and it is seeded with D0.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from hexworld.cryo import seed_plus as SP

NO_ICE = "NO_ICE"
BED = "BED_DOMINATED"
MIXED = "MIXED"
ICE = "ICE_DOMINATED"
UNCERTAIN = "UNCERTAIN"

REACH_MARGIN_CELLS = 2
REGROW_MAX = 2  # log 024: the region grows where A′ flux leaks out, at most twice
OSC_MAX = 0.05  # MIXED: (max - min) / mean of the system volume over the last 4 A′ iterations
LEAK_REL = 1e-6
THIN_M = 1.0
SHEET_AREA_KM2 = 5.0e4  # morphology metadata only (GLIMS/NSIDC label, unverified threshold)


@dataclass
class Thresholds:
    """Thresholds of the primary feature, from the calibration rule of section 11.4."""

    feature: str = "rho"  # "rho" or "pi"
    ice_max: float = float("nan")  # F <= ice_max -> ICE_DOMINATED
    bed_min: float = float("nan")  # F >= bed_min -> BED_DOMINATED; between -> MIXED

    def classify(self, f: float) -> str:
        if not np.isfinite(f):
            return UNCERTAIN
        if f <= self.ice_max:
            return ICE
        if f >= self.bed_min:
            return BED
        return MIXED


@dataclass
class H3Result:
    h: np.ndarray
    status: str  # NO_ICE or SEEDED
    systems: list = field(default_factory=list)
    timing: dict = field(default_factory=dict)
    labels: np.ndarray | None = None
    a2_budget: dict = field(default_factory=dict)
    unknown: dict = field(default_factory=dict)


# -- exact no-new-ice test (section 11.2) --------------------------------------------------
def no_new_ice(op: SP.OperatorView, n: int, h_init=None) -> bool:
    """True when no ice exists and none can start: ``src(0) <= 0`` on all land. Never true
    when there is initial ice (transient scenarios keep their ice)."""
    if h_init is not None and (np.asarray(h_init, float) > 0).any():
        return False
    land = np.ones(n, bool) if op.land is None else np.asarray(op.land, bool)
    src0 = np.asarray(op.source_of(np.zeros(n)), float)
    return bool((src0[land] <= 0.0).all())


# -- systems -------------------------------------------------------------------------------
def slope_rms(z, indptr, nbr, length):
    """RMS of the neighbour slopes |z_j - z_i| / l_ij of each cell."""
    n = z.size
    d = (z[nbr] - np.repeat(z, np.diff(indptr))) / length
    s2 = np.add.reduceat(d**2, indptr[:-1]) if d.size else np.zeros(n)
    deg = np.maximum(np.diff(indptr), 1)
    return np.sqrt(s2 / deg)


def reach_mask(bed, b_bed, area, seeds, indptr, nbr, outlet, land):
    """Cells the balance flux reaches on the filled bed (single flow, steepest descent)."""
    n = bed.size
    filled = SP.priority_fill(bed, indptr, nbr, outlet, 1e-3)
    order = np.lexsort((np.arange(n), -filled))
    q_in = np.zeros(n)
    for c in order:
        if not land[c]:
            continue
        qo = max(0.0, q_in[c] + b_bed[c] * area[c])
        if qo <= 0.0 or outlet[c]:
            continue
        lo, hi = indptr[c], indptr[c + 1]
        nb = nbr[lo:hi]
        down = nb[filled[nb] < filled[c]]
        if down.size:
            q_in[down[np.argmin(filled[down])]] += qo
    return land & (seeds | (b_bed > 0) | (q_in > 0))


def grow(mask, indptr, nbr, k):
    out = mask.copy()
    for _ in range(k):
        nxt = out.copy()
        for c in np.nonzero(out)[0]:
            nxt[nbr[indptr[c] : indptr[c + 1]]] = True
        out = nxt
    return out


def find_systems(geom, bed, b_bed, op, h_d0, h_init=None, edge=None, extra_seeds=None):
    """System labels (-1: outside every system) from the grown reach (section 11.3).
    ``extra_seeds``: cells where A′ flux left the region (log 024), reach regrown from them."""
    n = int(geom.n)
    indptr, nbr, _face, _length, deg = SP.adjacency(geom)
    land = np.ones(n, bool) if op.land is None else np.asarray(op.land, bool)
    edge = deg < deg.max() if edge is None else np.asarray(edge, bool)
    outlet = edge | ~land
    seeds = np.asarray(h_d0, float) > THIN_M
    if h_init is not None:
        seeds |= np.asarray(h_init, float) > 0
    if extra_seeds is not None:
        seeds |= np.asarray(extra_seeds, bool)
    area = np.asarray(geom.area_m2, float)
    r = reach_mask(np.asarray(bed, float), b_bed, area, seeds, indptr, nbr, outlet, land)
    r = grow(r, indptr, nbr, REACH_MARGIN_CELLS) & land
    lab = SP.components(r, indptr, nbr)
    return np.where(r, lab, -1)


# -- features (section 11.4) ---------------------------------------------------------------
def features(geom, bed, b_bed, h_d0, labels):
    indptr, nbr, _face, length, _deg = SP.adjacency(geom)
    bed = np.asarray(bed, float)
    h_d0 = np.asarray(h_d0, float)
    area = np.asarray(geom.area_m2, float)
    g_bed = slope_rms(bed, indptr, nbr, length)
    g_srf = slope_rms(bed + h_d0, indptr, nbr, length)
    out = []
    for k in range(int(labels.max()) + 1 if (labels >= 0).any() else 0):
        m = labels == k
        d0 = m & (h_d0 > THIN_M)
        acc = m & (b_bed > 0)
        f = dict(
            system=k,
            cells=int(m.sum()),
            area_km2=float(area[m].sum() / 1e6),
            accumulation_cells=int(acc.sum()),
            accumulation_km2=float(area[acc].sum() / 1e6),
            d0_cells=int(d0.sum()),
            d0_share=float(d0.sum() / max(m.sum(), 1)),
            aar_bed=float(acc.sum() / max(m.sum(), 1)),
            bed_relief_m=float(np.percentile(bed[m], 90) - np.percentile(bed[m], 10)),
        )
        lab_acc = SP.components(acc, indptr, nbr)
        f["accumulation_components"] = int(lab_acc[acc].max() + 1) if acc.any() else 0
        if d0.any():
            ratio = g_bed[d0] / np.maximum(g_srf[d0], 1e-12)
            f["rho"] = float(np.median(ratio)) if np.isfinite(ratio).all() else float("nan")
            hp = float(np.percentile(h_d0[d0], 90))
            f["pi"] = f["bed_relief_m"] / hp if hp > 0 else float("nan")
            f["d0_h_p90_m"] = hp
        else:
            f["rho"] = f["pi"] = float("nan")
            f["d0_h_p90_m"] = 0.0
        out.append(f)
    return out


def morphology(f, cls):
    """Metadata only (not used for the seed): sheet / cap / mountain glaciers."""
    if f["area_km2"] >= SHEET_AREA_KM2 and cls == ICE:
        return "ice_sheet"
    if cls == ICE:
        return "ice_cap"
    return "mountain_glacier_complex"


def computational_class(f, thr: Thresholds) -> str:
    if f["d0_cells"] == 0:
        return BED  # D0 does not seed it (small glacier): A′ with the operator check
    return thr.classify(f.get(thr.feature, float("nan")))


# -- per-system operator check --------------------------------------------------------------
def system_j(tend, src, h, m):
    ice = m & (h > 0)
    if not ice.any():
        return 0.0
    mb = float(np.mean(np.abs(src[ice])))
    return float(np.sqrt(np.mean(tend[ice] ** 2)) / max(mb, 1e-12))


def oscillation(hist, k, last=4):
    v = [rec["volume_by_label_m3"][k] for rec in hist[-last:] if "volume_by_label_m3" in rec]
    if len(v) < 2 or max(v) <= 0:
        return 0.0
    return float((max(v) - min(v)) / max(np.mean(v), 1e-30))


def seed_h3(geom, bed, balance_at, op, d0_fn, thr: Thresholds, params=None, h_init=None):
    """H3 seed (section 11): NO_ICE test, systems, classes, A′ on BED/MIXED, checks."""
    n = int(geom.n)
    tm = {}
    t0 = time.perf_counter()
    if no_new_ice(op, n, h_init):
        tm["classify_s"] = time.perf_counter() - t0
        tm["total_s"] = tm["classify_s"]
        return H3Result(
            h=np.zeros(n),
            status=NO_ICE,
            timing=tm,
            unknown={k: np.full(n, np.nan) for k in SP.UNKNOWN_FIELDS},
        )
    t1 = time.perf_counter()
    h_d0 = np.maximum(np.asarray(d0_fn(), float), 0.0)
    tm["d0_s"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    bed = np.asarray(bed, float)
    b_bed = np.asarray(balance_at(bed), float)
    init = None if h_init is None else np.maximum(np.asarray(h_init, float), 0.0)

    def choose(feats):
        for f in feats:
            f["class"] = computational_class(f, thr)
            f["morphology"] = morphology(f, f["class"])
            m_init = init is not None and bool((init[labels_box[0] == f["system"]] > 0).any())
            if m_init:  # existing ice is never re-seeded or removed (transient scenarios)
                f["class_seed"] = "INITIAL_ICE"
        return [f["system"] for f in feats if f["class"] in (BED, MIXED) and "class_seed" not in f]

    labels_box = [None]
    labels, feats, want, r, regrows, _t_cls, t_a2 = resolve_systems(
        geom, bed, b_bed, op, h_d0, init, balance_at, params, choose, labels_box
    )
    tm["classify_s"] = (t1 - t0) + (time.perf_counter() - t2) - t_a2
    tm["regrows"] = regrows
    h = np.where(labels >= 0, h_d0, 0.0)
    if init is not None:
        h = np.where(labels >= 0, h, init)
    for f in feats:
        f["seed"] = "D0"
        if "class_seed" in f:
            m = labels == f["system"]
            h[m] = init[m]
            f["seed"] = "INITIAL"
    a2_budget = {}
    if r is not None:
        tm["a2_s"] = t_a2
        a2_budget = {k: v for k, v in r.budget.items() if k != "history"}
        a2_budget["history_len"] = len(r.budget["history"])
        t4 = time.perf_counter()
        checks = per_system_checks(geom, op, labels, want, r, h)
        for f in feats:
            c = checks.get(f["system"])
            if c is None:
                continue
            f.update(c)
            ok = c["J_a2"] <= c["J_d0"] or (c["a2_any"] and not c["d0_any"])
            if f["class"] == MIXED:
                ok = ok and c["osc_a2"] <= OSC_MAX
            if c["leak_flag"]:
                f["flag"] = "REACH_UNDERESTIMATED"
                ok = False
            if ok:
                m = labels == f["system"]
                h[m] = r.h[m]
                f["seed"] = "A2"
        tm["check_s"] = time.perf_counter() - t4
    tm["total_s"] = time.perf_counter() - t0
    return H3Result(
        h=h,
        status="SEEDED",
        systems=feats,
        timing=tm,
        labels=labels,
        a2_budget=a2_budget,
        unknown={k: np.full(n, np.nan) for k in SP.UNKNOWN_FIELDS},
    )


def resolve_systems(geom, bed, b_bed, op, h_d0, h_init, balance_at, params, choose, box):
    """Systems, features, choice and A′ on the chosen region; where A′ flux leaks out of the
    region, the reach is regrown from the leak cells and everything is redone (log 024)."""
    n = int(geom.n)
    extra = np.zeros(n, bool)
    t_a2 = 0.0
    tc = time.perf_counter()
    for attempt in range(REGROW_MAX + 1):
        labels = find_systems(geom, bed, b_bed, op, h_d0, h_init, extra_seeds=extra)
        box[0] = labels
        feats = features(geom, bed, b_bed, h_d0, labels)
        want = choose(feats)
        if not want:
            return labels, feats, want, None, attempt, time.perf_counter() - tc, t_a2
        ta = time.perf_counter()
        region = np.isin(labels, want)
        r = SP.balance_flux_seed_v2(
            geom, bed, balance_at, op, h_d0=h_d0, params=params, region=region, labels=labels
        )
        t_a2 += time.perf_counter() - ta
        leak = r.extra.get("region_leak", np.zeros(n))
        tol = LEAK_REL * max(r.budget["accumulation_m3"], 1.0)
        if leak.sum() <= tol or attempt == REGROW_MAX:
            return labels, feats, want, r, attempt, time.perf_counter() - tc - t_a2, t_a2
        extra |= leak > 0
    raise AssertionError("unreachable")


def per_system_checks(geom, op, labels, want, r, h_d):
    """Operator check of A′ against D0 on each chosen system (section 10.2 per system)."""
    n = int(geom.n)
    region = np.isin(labels, want)
    h_a = np.where(region, r.h, h_d)
    _qa, tend_a = SP.operator_check(geom, h_a, op)
    _qd, tend_d = SP.operator_check(geom, h_d, op)
    src_a = np.asarray(op.source_of(h_a), float)
    src_d = np.asarray(op.source_of(h_d), float)
    leak = r.extra.get("region_leak", np.zeros(n))
    area = np.asarray(geom.area_m2, float)
    ip, nb, *_ = SP.adjacency(geom)
    out = {}
    for k in want:
        m = labels == k
        acc_k = float((np.maximum(src_a, 0.0) * area)[m & (h_a > 0)].sum())
        lk = float(leak[grow(m, ip, nb, 1) & ~m].sum())
        out[k] = dict(
            J_a2=system_j(tend_a, src_a, h_a, m),
            J_d0=system_j(tend_d, src_d, h_d, m),
            osc_a2=oscillation(r.budget["history"], k),
            leak_m3=lk,
            leak_flag=lk > LEAK_REL * max(acc_k, 1.0),
            a2_any=bool((r.h[m] > 0).any()),
            d0_any=bool((h_d[m] > 0).any()),
            a2_status=r.budget["status"],
        )
    return out


# -- evaluation label (section 11.4; not part of the timed seed) ---------------------------
def label_systems(geom, bed, balance_at, op, h_d0, params=None, h_init=None):
    """Systems and label U per system: A′ built on the systems (independent, so together is
    the same as alone) has J_sys(A′) <= J_sys(D0) (or D0 is empty and A′ is not), its volume
    oscillates <= 5 % over the last 4 iterations and it does not leak out of the region."""
    bed = np.asarray(bed, float)
    h_d0 = np.asarray(h_d0, float)
    b_bed = np.asarray(balance_at(bed), float)
    box = [None]
    labels, feats, want, r, regrows, _tc, _ta = resolve_systems(
        geom, bed, b_bed, op, h_d0, h_init, balance_at, params,
        lambda fs: [f["system"] for f in fs], box,
    )  # fmt: skip
    base = np.where(labels >= 0, h_d0, 0.0)
    checks = per_system_checks(geom, op, labels, want, r, base) if r is not None else {}
    for f in feats:
        c = checks.get(f["system"], {})
        f.update(c)
        ok = c and (c["J_a2"] <= c["J_d0"] or (c["a2_any"] and not c["d0_any"]))
        f["usable"] = bool(ok and c["osc_a2"] <= OSC_MAX and not c["leak_flag"])
        f["regrows"] = regrows
    return labels, feats, (None if r is None else r.h)


# -- H3.1 GROWTH_COMPATIBLE (docs/cryo4/BENCHMARK_PLAN.md section 12.2) --------------------
@dataclass(frozen=True)
class GCParams:
    k: int = 1  # margin rings trimmed
    s: float = 0.5  # thickness factor in the trimmed rings
    u_max: float = 1.0  # share of the system's A′ volume in the rings above which D0 is used


def margin_rings(geom, h, src, f, mask, k):
    """Ring index (1..k) of the ablating margin of the ice in ``mask``, 0 elsewhere.

    Ring 1: ice cells (h > 0) with a negative source and a bare neighbour or a partial body
    fraction f < 1; ring j + 1: ice cells with a negative source next to ring j.
    """
    ip, nb, *_ = SP.adjacency(geom)
    n = int(geom.n)
    ice = mask & (h > 0.0)
    abl = ice & (src < 0.0)
    owner = np.repeat(np.arange(n), np.diff(ip))
    bare_nb = np.bincount(owner, weights=(~(h[nb] > 0.0)).astype(float), minlength=n) > 0
    ring = np.zeros(n, int)
    cur = abl & (bare_nb | (f < 1.0))
    ring[cur] = 1
    for j in range(2, k + 1):
        nxt = np.bincount(owner, weights=cur[nb].astype(float), minlength=n) > 0
        nxt = nxt & abl & (ring == 0)
        ring[nxt] = j
        cur = nxt
    return ring


def seed_gc(geom, bed, balance_at, op, d0_fn, thr, params=None, gc=GCParams(), h_init=None):
    """GROWTH_COMPATIBLE seed: H3, then on each A′ system the ablating margin rings are
    thinned (factor ``s``, ``k`` rings), so that the system approaches its steady state from
    below at the margin; the interior and the accumulation zone are untouched. A system whose
    A′ volume sits mostly in those rings (share > ``u_max``) or whose corrected seed fails the
    operator check against D0 takes D0. Experimental, not wired into the generator."""
    t0 = time.perf_counter()
    r = seed_h3(geom, bed, balance_at, op, d0_fn, thr, params, h_init)
    if r.status != "SEEDED" or r.labels is None:
        return r
    a2 = [f["system"] for f in r.systems if f.get("seed") == "A2"]
    if not a2:
        r.timing["gc_s"] = time.perf_counter() - t0 - r.timing["total_s"]
        return r
    h = r.h.copy()
    h_d = np.where(r.labels >= 0, np.maximum(np.asarray(d0_fn(), float), 0.0), 0.0)
    area = np.asarray(geom.area_m2, float)
    src = np.asarray(op.source_of(h), float)
    f_b = np.asarray(op.f_of(h), float)
    h_c = h.copy()
    for f in r.systems:
        if f.get("seed") != "A2":
            continue
        m = r.labels == f["system"]
        ring = margin_rings(geom, h, src, f_b, m, gc.k)
        vol = float((area * h)[m].sum())
        share = float((area * h)[ring > 0].sum()) / max(vol, 1e-30)
        f["gc_ring_cells"] = int((ring > 0).sum())
        f["gc_ring_share"] = share
        if share > gc.u_max:
            h_c[m] = h_d[m]
            f["seed"] = "D0"
            f["gc"] = "UNCERTAIN_TO_D0"
            continue
        h_c[ring > 0] *= gc.s
        f["gc"] = "TRIMMED"
    # operator check of the corrected seed per system against D0 (as section 10.2)
    _qa, tend_c = SP.operator_check(geom, h_c, op)
    _qd, tend_d = SP.operator_check(geom, h_d, op)
    src_c = np.asarray(op.source_of(h_c), float)
    src_d = np.asarray(op.source_of(h_d), float)
    for f in r.systems:
        if f.get("gc") != "TRIMMED":
            continue
        m = r.labels == f["system"]
        jc, jd = system_j(tend_c, src_c, h_c, m), system_j(tend_d, src_d, h_d, m)
        f["J_gc"], f["J_d0_gc"] = jc, jd
        if jc > jd and (h_d[m] > 0).any():
            h_c[m] = h_d[m]
            f["seed"] = "D0"
            f["gc"] = "CHECK_TO_D0"
    r.h = h_c
    r.timing["gc_s"] = time.perf_counter() - t0 - r.timing["total_s"]
    r.timing["total_s"] = time.perf_counter() - t0
    return r
