"""Exact definitions of the TZ 6.0 / 6.0.1 numerics ([Ф] / [А]) used by the analysis.

Every function here is a small, unit-explicit formula with a reference case in
``ACCEPTANCE/TEST_MATRIX.md`` (N01-N40). The analysis modules call these functions; the
tests call them directly with the reference inputs, so a number on the map and a number
in the test come from the same code. Nothing here reads a world.
"""

from __future__ import annotations

import math

import numpy as np

G_EARTH = 9.81  # m/s² (planet profile default; callers pass g of the planet when known)
RHO_WATER = 1000.0  # kg/m³
MONTH_DAYS_NONLEAP = (31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31)


# -- §2: aggregation, normalisation, combination --------------------------------------------


def area_weighted(values, areas) -> float | None:
    """N01: area-weighted mean over disjoint supports (never the unweighted mean)."""
    v = np.asarray(values, dtype=np.float64)
    a = np.asarray(areas, dtype=np.float64)
    ok = np.isfinite(v) & (a > 0)
    if not ok.any():
        return None
    return float((v[ok] * a[ok]).sum() / a[ok].sum())


def norm(x, lower: float, upper: float, benefit: bool = True):
    """N02: ``clip((x-l)/(u-l), 0, 1)`` against a fixed versioned reference (never the
    viewport min/max); ``1 - norm`` for a cost."""
    if not upper > lower:
        raise ValueError("reference needs upper > lower")
    v = np.clip((np.asarray(x, dtype=np.float64) - lower) / (upper - lower), 0.0, 1.0)
    return v if benefit else 1.0 - v


def norm_log(x, x0: float, x_ref: float):
    """Heavy-tail stock: ``clip(log1p(x/x0)/log1p(x_ref/x0), 0, 1)`` with x0, x_ref > 0."""
    if not (x0 > 0 and x_ref > 0):
        raise ValueError("x0 and x_ref must be positive")
    return np.clip(np.log1p(np.asarray(x, dtype=np.float64) / x0) / math.log1p(x_ref / x0), 0, 1)


def combine(weights: dict, factors: dict, lam: float, gate=True) -> dict:
    """§2 combination ``S = 100 G U`` with ``U = (1-λ) Σ w f + λ Π f^w``.

    ``factors`` values are numbers in [0, 1] or ``None`` (unknown). Unknown factors are
    propagated as bounds [0, 1] (no renormalisation of the weights); ``base`` is ``None``
    when any weighted factor is unknown. Zero weights are skipped (0^0 never evaluated).
    ``gate``: True / False / None (unknown -> interval [0, upper], no definitive value).
    Returns ``{"base", "lower", "upper", "coverage"}`` in score points 0-100 (N05, N40).
    """
    if not 0.0 <= lam <= 1.0:
        raise ValueError("lambda must be in [0, 1]")
    w = {k: float(v) for k, v in weights.items() if float(v) > 0}
    tot = sum(w.values())
    if tot <= 0:
        raise ValueError("weights must have a positive sum")
    if abs(tot - 1.0) > 1e-9:
        raise ValueError(f"weights must sum to 1 (got {tot})")
    if gate is False:
        return {"base": 0.0, "lower": 0.0, "upper": 0.0, "coverage": 1.0, "gate": False}

    def u_of(fs):
        ar = sum(w[k] * fs[k] for k in w)
        geo = 1.0
        for k in w:
            geo *= fs[k] ** w[k] if fs[k] > 0 else 0.0
        return (1.0 - lam) * ar + lam * geo

    known = {k: factors.get(k) for k in w}
    unk = [k for k, v in known.items() if v is None]
    cov = sum(w[k] for k in w if known[k] is not None)
    lo = u_of({k: (0.0 if v is None else float(v)) for k, v in known.items()})
    hi = u_of({k: (1.0 if v is None else float(v)) for k, v in known.items()})
    base = None if unk else lo
    if gate is None:
        return {"base": None, "lower": 0.0, "upper": 100.0 * hi, "coverage": cov, "gate": None}
    return {
        "base": None if base is None else 100.0 * base,
        "lower": 100.0 * lo,
        "upper": 100.0 * hi,
        "coverage": cov,
        "gate": True,
    }


def explain_combination(weights: dict, factors: dict, lam: float, gate=True) -> dict:
    """T12: an explanation that reconstructs the score exactly: arithmetic and geometric
    parts separately, the limiting factor (largest score gain when raised to 1) and the
    one-at-a-time sensitivity. No additive decomposition of the geometric mean."""
    res = combine(weights, factors, lam, gate)
    w = {k: float(v) for k, v in weights.items() if float(v) > 0}
    known = {k: factors.get(k) for k in w}
    out = {"score": res, "gate": gate, "weights": w, "lambda": lam, "factors": known}
    if res["base"] is None or gate is not True:
        out["limiting"] = None
        out["one_at_a_time"] = {}
        return out
    ar = sum(w[k] * known[k] for k in w)
    geo = 1.0
    for k in w:
        geo *= known[k] ** w[k] if known[k] > 0 else 0.0
    out["arithmetic_part"] = 100.0 * (1.0 - lam) * ar
    out["geometric_part"] = 100.0 * lam * geo
    gains = {}
    for k in w:
        f2 = dict(known)
        f2[k] = 1.0
        gains[k] = combine(weights, f2, lam, gate)["base"] - res["base"]
    out["one_at_a_time"] = gains
    out["limiting"] = max(sorted(gains), key=lambda k: gains[k])
    return out


def midrank_percentile(values) -> np.ndarray:
    """Percentile in [0, 1] with mid-ranks for ties (constant field -> 0.5 everywhere);
    NaN stays NaN; an empty sample gives an empty array (T10)."""
    v = np.asarray(values, dtype=np.float64)
    out = np.full(v.shape, np.nan)
    ok = np.isfinite(v)
    if not ok.any():
        return out
    x = v[ok]
    order = np.argsort(x, kind="stable")
    s = x[order]
    ranks = np.empty(s.size)
    i = 0
    while i < s.size:
        j = i
        while j + 1 < s.size and s[j + 1] == s[i]:
            j += 1
        ranks[i : j + 1] = 0.5 * (i + j)
        i = j + 1
    r = np.empty(s.size)
    r[order] = ranks
    out[ok] = (r + 0.5) / s.size
    return out


# -- §4: origin ---------------------------------------------------------------------------


def conditional_prior(areas, scores, gamma: float):
    """N03 / N04: ``raw_r = A_r O_r^γ``, ``p_r = raw_r / Σ raw`` over *disjoint eligible*
    regions; all-zero support -> ``None`` (never a uniform fallback)."""
    a = np.asarray(areas, dtype=np.float64)
    o = np.asarray(scores, dtype=np.float64)
    if gamma <= 0:
        raise ValueError("gamma must be positive")
    raw = a * np.power(np.clip(o, 0.0, None), gamma)
    s = raw.sum()
    if not s > 0:
        return None
    return raw / s


def persistence(intervals) -> dict:
    """N06: intervals ``(duration, state)`` with state True / False / None (unknown).
    ``persistence = Σ Δt [H>=h] / Σ Δt_valid``; ``coverage = Σ Δt_valid / Σ Δt``;
    ``long_gap`` = the longest run of known-unfavourable time (unknown breaks a run)."""
    tot = sum(float(d) for d, _ in intervals)
    valid = sum(float(d) for d, s in intervals if s is not None)
    good = sum(float(d) for d, s in intervals if s is True)
    gap = run = 0.0
    for d, s in intervals:
        if s is False:
            run += float(d)
            gap = max(gap, run)
        else:
            run = 0.0
    return {
        "persistence": good / valid if valid > 0 else None,
        "coverage": valid / tot if tot > 0 else 0.0,
        "long_gap": gap,
    }


# -- §3 / §24: water ------------------------------------------------------------------------


def interval_volume_m3(q_m3s: float, days: float) -> float:
    """N07: ``V = Q_avail × seconds`` of the interval."""
    return float(q_m3s) * float(days) * 86400.0


def downstream_after_use(q_in: float, withdrawal: float, ret: float) -> dict:
    """N24 / N38: water after a withdrawal with a physically returned share (counted once)."""
    if withdrawal > q_in + 1e-12 or ret > withdrawal + 1e-12 or min(withdrawal, ret) < 0:
        raise ValueError("withdrawal must not exceed supply; return must not exceed withdrawal")
    return {"out": q_in - withdrawal + ret, "consumptive": withdrawal - ret}


def irrigation_area(
    supply_m3: float,
    need_m3_per_ha: float | None = None,
    eff: float = 1.0,
    deficit_mm: float | None = None,
) -> dict:
    """N11 / N37: area that a volume can irrigate. ``gross = net / η``; with a deficit in
    mm: ``A = V η / (deficit/1000)`` m². Zero deficit -> irrigation not required (never an
    infinite area)."""
    if not 0 < eff <= 1:
        raise ValueError("efficiency must be in (0, 1]")
    if deficit_mm is not None:
        if deficit_mm <= 0:
            return {"status": "not_required", "area_m2": None, "area_ha": None}
        a = supply_m3 * eff / (deficit_mm / 1000.0)
        return {"status": "ok", "area_m2": a, "area_ha": a / 1e4}
    gross = need_m3_per_ha / eff
    return {"status": "ok", "gross_m3_per_ha": gross, "area_ha": supply_m3 / gross}


# -- §5 / §6: food ----------------------------------------------------------------------------


def food_energy_kcal(flow_dry_kg, access, edible, capture, processing, loss, kcal_per_kg):
    """N08: ``E = flow f_access f_edible f_capture f_processing (1-f_loss) e``."""
    for f in (access, edible, capture, processing, loss):
        if not 0 <= f <= 1:
            raise ValueError("factors must be in [0, 1]")
    return flow_dry_kg * access * edible * capture * processing * (1 - loss) * kcal_per_kg


def storage_step(stock, capacity, loss, inflow, demand) -> dict:
    """N09: ``B' = min(cap, B (1-loss) + food - use)`` with use limited by availability;
    stocks never negative, unmet demand explicit."""
    avail = stock * (1.0 - loss) + inflow
    use = min(demand, avail)
    end = min(capacity, avail - use)
    return {"end": end, "use": use, "unmet": demand - use, "spill": max(0.0, avail - use - end)}


def gdd_monthly(temps_c, base_c, cap_c, days=MONTH_DAYS_NONLEAP) -> float:
    """N10: monthly approximation ``Σ days max(0, min(T, Tcap) - Tbase)``."""
    t = np.minimum(np.asarray(temps_c, dtype=np.float64), cap_c)
    return float((np.asarray(days, dtype=np.float64) * np.maximum(0.0, t - base_c)).sum())


def pasture_au(forage_kg: dict, demand_kg_per_au: dict, water_au: float | None = None) -> dict:
    """N13: animal-unit equivalents per season (no stock transfer between seasons); the
    worst season and each season separately, limited by water."""
    per = {}
    for s, f in forage_kg.items():
        au = f / demand_kg_per_au[s]
        if water_au is not None:
            au = min(au, water_au)
        per[s] = au
    return {"per_season": per, "worst": min(per.values()), "worst_season": min(per, key=per.get)}


def alternatives_ok(eligible: float, options) -> dict:
    """N23: concurrent options on one patch: each alone is valid, the joint use may not
    exceed the eligible area (never the sum of alternatives)."""
    opts = [float(x) for x in options]
    return {
        "each_valid": all(x <= eligible + 1e-12 for x in opts),
        "joint_valid": sum(opts) <= eligible + 1e-12,
        "max_joint": eligible,
    }


# -- §8: resources and energy -----------------------------------------------------------------


def technical_stock(ore_t, grade, eligible_fraction, recovery) -> dict:
    """N12: contained = ore × grade; technical = contained × eligible geometry × recovery."""
    contained = ore_t * grade
    return {"contained": contained, "technical": contained * eligible_fraction * recovery}


def union_stock(pieces) -> float:
    """N15: pieces ``(lot_id, quantity_of_the_whole_lot)``: one physical lot is counted once
    however many regions or categories intersect it."""
    seen = {}
    for lot, q in pieces:
        seen[lot] = max(seen.get(lot, 0.0), float(q))
    return float(sum(seen.values()))


def hydropower_w(q_m3s, head_m, eta, rho=RHO_WATER, g=G_EARTH) -> float:
    """N14 / N39: ``P = ρ g Q H η`` (W); zero head -> zero."""
    if not 0 <= eta <= 1:
        raise ValueError("efficiency must be in [0, 1]")
    return float(rho * g * q_m3s * max(head_m, 0.0) * eta)


def energy_kwh(power_w: float, hours: float) -> float:
    return float(power_w) * float(hours) / 1000.0


def wind_power_density(speeds, rho=1.2, weights=None) -> dict:
    """N16: ``0.5 ρ E[v³]`` (the mean of the cube, not the cube of the mean)."""
    v = np.asarray(speeds, dtype=np.float64)
    w = np.ones_like(v) if weights is None else np.asarray(weights, dtype=np.float64)
    ev3 = float((w * v**3).sum() / w.sum())
    vm = float((w * v).sum() / w.sum())
    return {"E_v3": ev3, "W_m2": 0.5 * rho * ev3, "W_m2_from_mean_cubed": 0.5 * rho * vm**3}


def hhi(shares) -> float:
    """N20: Herfindahl index over disjoint basins."""
    s = np.asarray(shares, dtype=np.float64)
    return float((s**2).sum())


def lock_lifts(summit_m: float, end_a_m: float, end_b_m: float, max_lift_m: float) -> dict:
    """N21: lifts on the ascending and the descending side separately (never the net
    elevation difference)."""
    up = max(summit_m - end_a_m, 0.0)
    down = max(summit_m - end_b_m, 0.0)
    a = math.ceil(up / max_lift_m - 1e-12) if up > 0 else 0
    b = math.ceil(down / max_lift_m - 1e-12) if down > 0 else 0
    return {"ascending": a, "descending": b, "total": a + b, "head_sum_m": up + down}


# -- §21: hydraulics ----------------------------------------------------------------------------


def manning_rect_q(width_m, depth_m, n, slope) -> float:
    """N25: rectangular section, ``Q = (1/n) A R^(2/3) S^(1/2)``."""
    a = width_m * depth_m
    p = width_m + 2.0 * depth_m
    return float(a * (a / p) ** (2.0 / 3.0) * math.sqrt(slope) / n)


def manning_rect_depth(q, width_m, n, slope, h_max=1e3, tol=1e-10) -> dict:
    """Inverse of :func:`manning_rect_q` by bracket + bisection on the valid domain; needs a
    positive energy slope (no epsilon slope is fabricated, R05)."""
    if not slope > 0:
        return {"status": "invalid", "reason": "no positive energy slope"}
    if q <= 0:
        return {"status": "dry", "depth_m": 0.0}
    lo, hi = 0.0, 1e-3
    while manning_rect_q(width_m, hi, n, slope) < q:
        hi *= 2.0
        if hi > h_max:
            return {"status": "invalid", "reason": "outside the valid profile"}
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if manning_rect_q(width_m, mid, n, slope) < q:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    h = 0.5 * (lo + hi)
    return {"status": "ok", "depth_m": h, "residual_m3s": manning_rect_q(width_m, h, n, slope) - q}


def hydraulic_continuity(q, width, depth, k_shape) -> dict:
    """N26: ``A = k W D``, ``U = Q / A``."""
    if not 0 < k_shape <= 1:
        raise ValueError("k_shape must be in (0, 1]")
    a = k_shape * width * depth
    return {"area_m2": a, "velocity_ms": q / a}


def gate_interval(lo, hi, need, kind: str = "min") -> str:
    """N29: a known interval against a requirement: ``feasible`` / ``blocked`` /
    ``conditional``. ``min``: the value must be ≥ need; ``max``: ≤ need."""
    if lo is None or hi is None:
        return "unknown"
    if kind == "min":
        if lo >= need:
            return "feasible"
        if hi < need:
            return "blocked"
        return "conditional"
    if hi <= need:
        return "feasible"
    if lo > need:
        return "blocked"
    return "conditional"


def directional_times_h(length_km, v_kmh, current_kmh) -> dict:
    """N30 / N31: downstream ``L/(v+u)``, upstream ``L/(v-u)``; non-positive ground speed
    closes the direction (never an epsilon speed)."""
    down = v_kmh + current_kmh
    up = v_kmh - current_kmh
    return {
        "down_h": length_km / down if down > 0 else None,
        "up_h": length_km / up if up > 0 else None,
    }


def open_fraction(states, days=MONTH_DAYS_NONLEAP) -> dict:
    """N32: monthly states ``True`` (open) / ``False`` / ``None`` (unknown) -> lower and
    upper open fraction of modelled days (not observed days)."""
    d = np.asarray(days, dtype=np.float64)
    tot = d.sum()
    lo = sum(d[i] for i, s in enumerate(states) if s is True)
    hi = sum(d[i] for i, s in enumerate(states) if s is not False)
    return {"lower": lo / tot, "upper": hi / tot}


def joint_open(*edge_states):
    """N33: a route is open in a month only if every edge is open in that month."""
    out = []
    for m in range(len(edge_states[0])):
        ss = [e[m] for e in edge_states]
        if any(s is False for s in ss):
            out.append(False)
        elif all(s is True for s in ss):
            out.append(True)
        else:
            out.append(None)
    return out


def longest_open_season(states, days=MONTH_DAYS_NONLEAP) -> float:
    """N34: longest contiguous run of open months in days, wrapping December -> January."""
    s = [x is True for x in states]
    if all(s):
        return float(sum(days))
    best = 0.0
    k = len(s)
    for start in range(k):
        if not s[start] or s[(start - 1) % k]:
            continue
        run, i = 0.0, start
        while s[i % k] and i < start + k:
            run += days[i % k]
            i += 1
        best = max(best, run)
    return float(best)


def cost_saving(c_land, c_multi) -> dict:
    """N35: ``(C_land - C_multi)/C_land`` only when both are finite and C_land > 0; an
    unreachable land-only path with a reachable multimodal one is ``new_access``."""
    if c_multi is None or not np.isfinite(c_multi):
        return {"status": "no_access", "saving": None}
    if c_land is None or not np.isfinite(c_land):
        return {"status": "new_access", "saving": None}
    if c_land <= 0:
        return {"status": "undefined", "saving": None}
    return {"status": "ok", "saving": (c_land - c_multi) / c_land}


def unique_length(edges) -> float:
    """N36: edges ``(a, b, length)``; both directions of one physical reach count once."""
    seen = {}
    for a, b, length in edges:
        seen[(min(a, b), max(a, b))] = float(length)
    return float(sum(seen.values()))


# -- §11: criticality on small exact graphs ---------------------------------------------------


def _dijkstra_counts(nodes, adj, src):
    import heapq

    dist = {v: math.inf for v in nodes}
    sigma = {v: 0.0 for v in nodes}
    dist[src] = 0.0
    sigma[src] = 1.0
    heap = [(0.0, str(src), src)]
    done = set()
    while heap:
        d, _k, u = heapq.heappop(heap)
        if u in done:
            continue
        done.add(u)
        for v, w in adj.get(u, ()):
            nd = d + w
            if nd < dist[v] - 1e-12:
                dist[v] = nd
                sigma[v] = sigma[u]
                heapq.heappush(heap, (nd, str(v), v))
            elif abs(nd - dist[v]) <= 1e-12:
                sigma[v] += sigma[u]
    return dist, sigma


def criticality_exact(edges, cut, od, reference_h: float) -> dict:
    """N17-N19, N22: exact usage B, disconnection D and detour R of one feature (a set of
    directed edges) on a small directed graph. A path that crosses any edge of the feature
    counts once (union, never a per-edge sum); tied shortest paths share the weight."""
    nodes = sorted({e[0] for e in edges} | {e[1] for e in edges}, key=str)
    cutset = {(a, b) for a, b in cut}
    adj: dict = {}
    for a, b, w in edges:
        if w < 0:
            raise ValueError("negative edge cost")
        adj.setdefault(a, []).append((b, float(w)))
    adj_cut: dict = {}
    for a, b, w in edges:
        if (a, b) not in cutset:
            adj_cut.setdefault(a, []).append((b, float(w)))
    wsum = used = disc = det = 0.0
    pairs = []
    for o, d, w in od:
        dist, sig = _dijkstra_counts(nodes, adj, o)
        if not np.isfinite(dist[d]):
            pairs.append({"od": (o, d), "base": None, "status": "unreachable_baseline"})
            continue
        # paths through the feature: shortest-path count from o to d avoiding the feature
        dist_c, sig_c = _dijkstra_counts(nodes, adj_cut, o)
        same_len_avoid = sig_c[d] if abs(dist_c[d] - dist[d]) <= 1e-12 else 0.0
        frac = 1.0 - same_len_avoid / sig[d]
        wsum += w
        used += w * frac
        alt = dist_c[d]
        if not np.isfinite(alt):
            disc += w
        else:
            det += w * min(1.0, (alt - dist[d]) / reference_h)
        pairs.append({"od": (o, d), "base": dist[d], "alt": alt if np.isfinite(alt) else None})
    if wsum <= 0:
        return {"B": None, "D": None, "R": None, "pairs": pairs, "status": "no_eligible_pairs"}
    return {"B": used / wsum, "D": disc / wsum, "R": det / wsum, "pairs": pairs, "status": "ok"}


#: grade units that convert to a mass fraction without extra data
GRADE_TO_FRACTION = {
    "mass_fraction": 1.0,
    "fraction": 1.0,
    "percent": 1e-2,
    "ppm": 1e-6,
    "g_per_t": 1e-6,
    "mg_per_kg": 1e-6,
}


class UnitError(ValueError):
    """Incompatible or ambiguous units (T13)."""


def grade_to_fraction(grade) -> float:
    """A typed grade ``{"value", "unit"}`` -> mass fraction. Carats, volumetric grades
    (g/m³) and untyped numbers are rejected: no silent conversion and never twice."""
    if not isinstance(grade, dict) or "unit" not in grade or "value" not in grade:
        raise UnitError("grade must be typed: {'value': ..., 'unit': ...}")
    if grade.get("converted"):
        raise UnitError("grade already converted (no double conversion)")
    u = grade["unit"]
    if u not in GRADE_TO_FRACTION:
        raise UnitError(f"unit {u!r} is not a mass fraction (needs density or a gem basis)")
    return float(grade["value"]) * GRADE_TO_FRACTION[u]


def fairway_min(depths) -> float:
    """N27: a reach is limited by its shallowest section, never by the mean."""
    return float(np.min(np.asarray(depths, dtype=np.float64)))
