"""Exact definitions of the TZ 6.1 numerics ([Ф]) used by the atlas and its tests."""

from __future__ import annotations

import math

import numpy as np


def joint_bounds(*fractions) -> tuple[float, float]:
    """Fréchet bounds of the joint share of events on one support (§2.2, N03 / N04):
    ``max(0, Σf - (n - 1)) <= f_joint <= min f``. Never the product (independence)."""
    f = [float(x) for x in fractions]
    return max(0.0, sum(f) - (len(f) - 1)), min(f)


class PartitionError(ValueError):
    """Area shares of one support exceed its area (no silent renormalisation, T09)."""


def check_partition(areas: dict, total: float, rel_tol: float = 1e-6) -> dict:
    """Disjoint domain areas of one support: all >= 0 and their sum (incl. unknown) equals
    the support area within ``rel_tol``. Returns the coverage report or raises."""
    if any(v < 0 for v in areas.values()):
        raise PartitionError(f"negative area in {areas}")
    s = sum(areas.values())
    if s > total * (1.0 + rel_tol):
        raise PartitionError(f"areas sum to {s} > support area {total}")
    if s < total * (1.0 - rel_tol):
        raise PartitionError(f"areas sum to {s} < support area {total}: missing unknown part")
    known = s - areas.get("unknown", 0.0)
    return {"total": s, "coverage": known / total if total else 0.0}


def plane_fit(x_m, y_m, z_m, min_points: int = 3, max_cond: float = 1e8):
    """Weighted-least-squares plane ``z = a + p dx + q dy`` in metric coordinates (§3.1).

    Returns ``{slope_deg, slope_percent, aspect_deg, residual_m, status}``. Fewer than three
    points or (near-)collinear points give ``status = invalid`` (never slope 0, T19); a flat
    plane has an undefined aspect (``None``)."""
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    if x.size < min_points:
        return {"status": "invalid", "reason": "fewer than 3 points"}
    xc, yc = x - x.mean(), y - y.mean()
    scale = max(np.abs(xc).max(), np.abs(yc).max(), 1e-12)
    A = np.column_stack([np.ones_like(xc), xc / scale, yc / scale])
    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > max_cond:
        return {"status": "invalid", "reason": "collinear points"}
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    p, q = coef[1] / scale, coef[2] / scale
    g = math.hypot(p, q)
    res = float(np.sqrt(np.mean((A @ coef - z) ** 2)))
    if g < 1e-12:
        return {
            "status": "flat",
            "slope_deg": 0.0,
            "slope_percent": 0.0,
            "aspect_deg": None,
            "residual_m": res,
        }
    # aspect: direction of steepest descent, degrees clockwise from north (y south -> north = -y)
    east, north = -p, q  # descent vector (x east, y south)
    aspect = (math.degrees(math.atan2(east, north)) + 360.0) % 360.0
    return {
        "status": "ok",
        "slope_deg": math.degrees(math.atan(g)),
        "slope_percent": 100.0 * g,
        "aspect_deg": aspect,
        "residual_m": res,
    }


def delta_sse(a1: float, a2: float, m1, m2) -> float:
    """Ward merge increment ``A1 A2 / (A1 + A2) ||m1 - m2||²`` (N12)."""
    d = np.asarray(m1, dtype=np.float64) - np.asarray(m2, dtype=np.float64)
    return float(a1 * a2 / (a1 + a2) * np.dot(d.ravel(), d.ravel()))


def boundary_mean(lengths, contrasts) -> float:
    """Length-weighted mean contrast of shared edges (N13)."""
    w = np.asarray(lengths, dtype=np.float64)
    c = np.asarray(contrasts, dtype=np.float64)
    return float((w * c).sum() / max(w.sum(), 1e-12))


def thematic_shares(intersection: float, region_area: float, theme_area: float) -> tuple:
    """Shares of an intersection in the target region and in the theme (N14)."""
    return intersection / region_area, intersection / theme_area


def total_variation(p, q) -> float:
    """``0.5 Σ|p_k - q_k|`` of two complete compositions (N10)."""
    return 0.5 * float(np.abs(np.asarray(p, float) - np.asarray(q, float)).sum())


def crop_atlas_hexes(atlas, width: int, col0: int, row0: int, cols: int, rows: int) -> dict:
    """A crop of an atlas computed on the full domain: the same per-hex values and region
    ids, every region that continues outside flagged ``clipped`` (T16, T17); nothing is
    invented outside the parent."""
    n = atlas.supports["n_hex"]
    h = np.arange(n)
    c, r = h % width, h // width
    inside = (c >= col0) & (c < col0 + cols) & (r >= row0) & (r < row0 + rows)
    out = {
        "hexes": h[inside],
        "dominant": atlas.hex["dominant"][inside],
        "known_coverage": atlas.hex["known_coverage"][inside],
        "regions": {},
    }
    for lv, lab in atlas.regions.get("labels", {}).get("land", {}).items():
        sub = lab[inside]
        ids = np.unique(sub[sub >= 0])
        clipped = {int(k): bool((lab[~inside] == k).any()) for k in ids.tolist()}
        out["regions"][lv] = {"labels": sub, "clipped": clipped}
    return out


def quadratic_curvature(x_m, y_m, z_m, min_points: int = 6, max_cond: float = 1e8):
    """Second-order surface ``z = a + b x + c y + d x² + e x y + f y²`` fitted in metric
    coordinates (P1, T23): Hessian ``[[2d, e], [e, 2f]]`` in 1/m, its invariants (trace =
    Laplacian, determinant), the mean curvature sign (positive = bowl / concave up) and the
    profile / plan curvature along the fitted gradient. Fewer than six points or a
    degenerate design gives ``status = invalid`` (never a zero curvature)."""
    x = np.asarray(x_m, dtype=np.float64)
    y = np.asarray(y_m, dtype=np.float64)
    z = np.asarray(z_m, dtype=np.float64)
    if x.size < min_points:
        return {"status": "invalid", "reason": "fewer than 6 points"}
    xc, yc = x - x.mean(), y - y.mean()
    s = max(np.abs(xc).max(), np.abs(yc).max(), 1e-12)
    u, v = xc / s, yc / s
    A = np.column_stack([np.ones_like(u), u, v, u * u, u * v, v * v])
    cond = np.linalg.cond(A)
    if not np.isfinite(cond) or cond > max_cond:
        return {"status": "invalid", "reason": "degenerate point layout"}
    coef, *_ = np.linalg.lstsq(A, z, rcond=None)
    b, c = coef[1] / s, coef[2] / s
    d, e, f = coef[3] / s**2, coef[4] / s**2, coef[5] / s**2
    H = np.array([[2 * d, e], [e, 2 * f]])
    g = math.hypot(b, c)
    out = {
        "status": "ok",
        "hessian_per_m": H,
        "laplacian_per_m": float(np.trace(H)),
        "det_per_m2": float(np.linalg.det(H)),
        "eigen_per_m": np.linalg.eigvalsh(H),
        "gradient": (float(b), float(c)),
    }
    if g > 1e-12:
        t = np.array([b, c]) / g  # along the gradient
        nrm = np.array([-c, b]) / g  # across it
        out["profile_curvature_per_m"] = float(t @ H @ t)
        out["plan_curvature_per_m"] = float(nrm @ H @ nrm)
    else:
        out["profile_curvature_per_m"] = None  # undefined direction on a flat point
        out["plan_curvature_per_m"] = None
    return out
