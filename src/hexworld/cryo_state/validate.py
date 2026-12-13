"""Checks of a CryosphereState v1 by role (CSE C1, Accuracy by Purpose).

HARD invariants (no profile relaxes them), FUNCTIONAL consistency with the published core
and DIAGNOSTIC counts are reported separately. A check whose inputs are not VALID is
INDETERMINATE, never PASS. Float32 storage of the published core sets the FUNCTIONAL
tolerance of a derived field against its published copy (``F32_REL``).
"""

from __future__ import annotations

import numpy as np

from . import contract as C
from . import derive as D
from .ledger import from_handoff

HARD = "HARD"
FUNCTIONAL = "FUNCTIONAL"
DIAGNOSTIC = "DIAGNOSTIC"

F32_REL = 2e-6  # float32 storage of a published copy (24-bit mantissa, two roundings)
PARTITION_TOL = 1e-6  # cover shares stored as float32
IDENTITY_REL = 1e-12  # V = A f H in float64


def _r(role, name, status, detail=""):
    return {"role": role, "check": name, "status": status, "detail": detail}


def _have(state, *names):
    return all(state.field_status(n) == C.VALID for n in names)


def check(state, project=None, summary=None, ledger=None) -> list:
    """Checks by role; ``ledger`` (a STATE path's own period ledger) replaces the handoff one."""
    out = []
    g = state.get
    # -- HARD -------------------------------------------------------------------------------
    # H1: statuses are known; only VALID fields hold data; NaN only under the NA mask
    bad = [n for n, s in state.status.items() if s not in C.STATUSES]
    held = [n for n in state.values if state.status.get(n) != C.VALID]
    out.append(_r(HARD, "H1_status_semantics", "FAIL" if bad or held else "PASS",
                  f"unknown statuses {bad}; data held by non-VALID {held}"))  # fmt: skip
    nan_out = []
    for n, a in state.values.items():
        if a.dtype.kind != "f":
            continue
        m = state.na_mask.get(n)
        nan = ~np.isfinite(a) if a.ndim == 1 else ~np.isfinite(a).all(axis=0)
        if m is not None:
            nan = nan & ~m
        if nan.any():
            nan_out.append(f"{n}:{int(nan.sum())}")
    out.append(_r(HARD, "H2_no_nan_outside_na_mask", "FAIL" if nan_out else "PASS",
                  ", ".join(nan_out)))  # fmt: skip
    if _have(state, "ice_fraction", "standalone_firn_fraction", "perennial_snow_fraction"):
        f = g("ice_fraction")
        tot = f + g("standalone_firn_fraction") + g("perennial_snow_fraction")
        ok = bool(((f >= 0) & (f <= 1)).all() and (tot <= 1 + PARTITION_TOL).all())
        out.append(_r(HARD, "H3_cover_partition", "PASS" if ok else "FAIL",
                      f"max f {float(f.max()):.6g}, max sum {float(tot.max()):.6g}"))  # fmt: skip
    else:
        out.append(_r(HARD, "H3_cover_partition", "INDETERMINATE", "cover not VALID"))
    if _have(state, "ice_mass_kg", "firn_on_ice_kg", "firn_off_ice_kg"):
        neg = {n: int((~(g(n) >= 0)).sum()) for n in
               ("ice_mass_kg", "firn_on_ice_kg", "firn_off_ice_kg")}  # fmt: skip
        out.append(_r(HARD, "H4_masses_nonnegative_finite",
                      "PASS" if not any(neg.values()) else "FAIL", str(neg)))  # fmt: skip
    else:
        out.append(_r(HARD, "H4_masses_nonnegative_finite", "INDETERMINATE", ""))
    if _have(state, "ice_fraction", "cell_area_m2", "ice_mass_kg", "firn_on_ice_kg"):
        f = g("ice_fraction")
        m = g("ice_mass_kg")
        body = D.body_mask(state)
        unsupported = float(np.where(body, 0.0, m + g("firn_on_ice_kg")).sum())
        h = g("ice_thickness_covered_m")
        nonpos = int((body & ~(h > 0)).sum())
        ice_no_body = int(((m > 0) & ~body).sum())
        out.append(_r(HARD, "H5_support",
                      "PASS" if unsupported == 0.0 and nonpos == 0 else "FAIL",
                      f"body mass without support {unsupported:.6g} kg in {ice_no_body} cells; "
                      f"covered cells with H <= 0: {nonpos}"))  # fmt: skip
        V = g("ice_volume_m3")
        A = g("cell_area_m2")
        lhs = A * f * h
        err = np.abs(lhs - V) / np.maximum(np.abs(V), 1e-30)
        e = float(err[body].max()) if body.any() else 0.0
        Heq = g("ice_thickness_cell_equiv_m")
        e2 = float((np.abs(Heq - f * h) / np.maximum(Heq, 1e-30))[body].max()) if body.any() \
            else 0.0  # fmt: skip
        out.append(_r(HARD, "H6_volume_identity",
                      "PASS" if max(e, e2) <= IDENTITY_REL else "FAIL",
                      f"max rel |A f H - V| {e:.3g}; |H_eq - f H| {e2:.3g}"))  # fmt: skip
    else:
        out.append(_r(HARD, "H5_support", "INDETERMINATE", ""))
        out.append(_r(HARD, "H6_volume_identity", "INDETERMINATE", ""))
    led = (
        ledger
        if ledger is not None
        else from_handoff(summary if summary is not None else _summary(project))
    )
    cl = led.closure()
    out.append(_r(HARD, "H7_ledger_closure_1yr", cl["status"],
                  f"relative {cl['relative']}" if cl["status"] != "INDETERMINATE"
                  else f"missing {cl['missing']} (handoff {state.provenance.get('handoff_status')})"))  # fmt: skip # noqa: E501
    # -- FUNCTIONAL -------------------------------------------------------------------------
    if project is not None:
        from .adapter import published_copy

        worst = []
        indet = []
        for f in C.FIELDS:
            if f.kind != C.DERIVED or f.source is None:
                continue
            pub = published_copy(project, f.name)
            if pub is None or state.field_status(f.name) != C.VALID:
                indet.append(f.name)
                continue
            mine = g(f.name)
            m = state.na_mask.get(f.name)
            ok_cells = np.ones(mine.shape, bool) if m is None else ~m
            a, b = mine[ok_cells], pub[ok_cells]
            fin = np.isfinite(a) & np.isfinite(b)
            nan_mismatch = int((np.isfinite(a) != np.isfinite(b)).sum())
            rel = np.abs(a[fin] - b[fin]) / np.maximum(np.abs(a[fin]), 1.0)
            r = float(rel.max()) if rel.size else 0.0
            worst.append((f.name, r, nan_mismatch))
        fails = [w for w in worst if w[1] > F32_REL or w[2]]
        out.append(_r(FUNCTIONAL, "F1_derived_equals_published",
                      "FAIL" if fails else ("PASS" if worst else "INDETERMINATE"),
                      "; ".join(f"{n} rel {r:.2g} nanmis {k}" for n, r, k in
                                sorted(worst, key=lambda w: -w[1])[:6])
                      + (f"; not checked: {indet}" if indet else "")))  # fmt: skip
    if _have(state, "ice_fraction", "glacier_system_id"):
        f = g("ice_fraction")
        ids = g("glacier_system_id")
        mism = int(((ids >= 0) != (f > 0)).sum())
        out.append(_r(FUNCTIONAL, "F2_system_id_on_body", "PASS" if mism == 0 else "FAIL",
                      f"cells with id/body mismatch {mism}"))  # fmt: skip
    if _have(state, "ice_fraction") and state.land is not None:
        sea_body = int((~state.land & (g("ice_fraction") > 0)).sum())
        out.append(_r(FUNCTIONAL, "F3_no_grounded_body_on_ocean",
                      "PASS" if sea_body == 0 else "FAIL", f"ocean cells with f > 0: {sea_body}"))  # fmt: skip # noqa: E501
    # -- DIAGNOSTIC -------------------------------------------------------------------------
    counts = state.counts()
    out.append(_r(DIAGNOSTIC, "D1_field_counts", "INFO",
                  "; ".join(f"{k}/{s}={v}" for (k, s), v in sorted(counts.items()))))  # fmt: skip
    return out


def _summary(project):
    if project is None:
        return None
    from ..cryo import stage as CS

    return CS.canonical(project)[1]


def verdict(results) -> str:
    """FAIL if any HARD or FUNCTIONAL check fails; INDETERMINATE if one is indeterminate."""
    roles = [r for r in results if r["role"] in (HARD, FUNCTIONAL)]
    if any(r["status"] == "FAIL" for r in roles):
        return "FAIL"
    if any(r["status"] == "INDETERMINATE" for r in roles):
        return "INDETERMINATE"
    return "PASS"
