"""Accuracy policies (registry), metric verdicts, readiness decisions (Accuracy by Purpose 1.0).

The policy file is the source of truth (``data/<id>.json``). Verdicts are separate from the
physical status of a state and from the execution status (TZ section 9.3):

* verdicts: PASS, FAIL, INCONCLUSIVE, NOT_EVALUATED, NOT_APPLICABLE;
* reference status: REFERENCE_VALID, REFERENCE_PROVISIONAL, UNRESOLVED_REFERENCE,
  REFERENCE_MISSING;
* physical status: QUASI_STEADY, EQUILIBRIUM_VERIFIED, HORIZON_REACHED, BUDGET_STOP,
  STAGNATED, FAILED, UNKNOWN (and CONTINUE while a run goes on).

Nothing is ever turned into PASS for lack of data: a missing value, a missing or unresolved
reference or an unregistered threshold gives NOT_EVALUATED.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

PROFILES = ("PREVIEW", "STANDARD", "HIGH_FIDELITY", "REFERENCE")
ROLES = ("HARD", "FUNCTIONAL", "ACCEPTANCE", "DIAGNOSTIC")
KINDS = ("max_rel", "max_abs", "max_value", "min_value", "flag_false", "report")
TASKS = ("INITIALIZED_STANDARD", "EQUILIBRIUM", "TRANSIENT", "HISTORICAL")
REF_OK = ("REFERENCE_VALID", "REFERENCE_PROVISIONAL")
REF_STATUSES = REF_OK + ("UNRESOLVED_REFERENCE", "REFERENCE_MISSING")
PASS, FAIL, INCONCLUSIVE = "PASS", "FAIL", "INCONCLUSIVE"
NOT_EVALUATED, NOT_APPLICABLE = "NOT_EVALUATED", "NOT_APPLICABLE"
DATA_DIR = Path(__file__).resolve().parent / "data"


class PolicyError(ValueError):
    """Invalid policy, unit mismatch or a forbidden operation (never a silent pass)."""


@dataclass(frozen=True)
class MetricPolicy:
    id: str
    quantity: str
    unit: str
    formula_id: str
    scope: str
    role: str
    kind: str
    tolerances: dict
    reference_requirement: str = "valid_or_provisional"
    near_zero: dict | None = None
    allow_combined: bool = False

    def tol(self, profile: str):
        return self.tolerances.get(profile)


@dataclass(frozen=True)
class Policy:
    id: str
    version: str
    metrics: tuple

    def metric(self, mid: str) -> MetricPolicy:
        for m in self.metrics:
            if m.id == mid:
                return m
        raise PolicyError(f"unknown metric {mid!r} in policy {self.id}")

    def required(self, profile: str) -> list:
        """Metrics that decide the verdict in ``profile``: not DIAGNOSTIC and with a threshold
        in this profile (a None threshold means "not required for this profile", e.g. the
        sea-level equivalent outside REFERENCE)."""
        return [m for m in self.metrics if m.role != "DIAGNOSTIC" and m.tol(profile) is not None]


@dataclass
class MetricResult:
    metric: str
    role: str
    verdict: str
    value: object = None
    reference: object = None
    error: float | None = None
    tolerance: float | None = None
    reason: str = ""
    system: object = None


@dataclass
class AccuracyAssessment:
    case_id: str
    policy: str
    profile: str
    results: list = field(default_factory=list)
    verdict: str = NOT_EVALUATED
    hard_failures: list = field(default_factory=list)
    functional_failures: list = field(default_factory=list)
    not_evaluated: list = field(default_factory=list)
    coverage: float = 0.0

    def by_metric(self, mid):
        return [r for r in self.results if r.metric == mid]


# -- loading and validation ---------------------------------------------------------------
def _validate_metric(m: MetricPolicy):
    if not m.id or not isinstance(m.unit, str) or not m.unit:
        raise PolicyError(f"metric {m.id!r}: id and unit are required")
    if m.role not in ROLES:
        raise PolicyError(f"metric {m.id}: role {m.role!r} not in {ROLES}")
    if m.kind not in KINDS:
        raise PolicyError(f"metric {m.id}: kind {m.kind!r} not in {KINDS}")
    bad = set(m.tolerances) - set(PROFILES)
    if bad:
        raise PolicyError(f"metric {m.id}: unknown profiles {sorted(bad)}")
    if m.kind == "report":
        if m.role != "DIAGNOSTIC":
            raise PolicyError(f"metric {m.id}: a report-only metric must be DIAGNOSTIC")
        return
    vals = [(p, m.tolerances.get(p)) for p in PROFILES if m.tolerances.get(p) is not None]
    for p, v in vals:
        if not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0:
            raise PolicyError(f"metric {m.id}: threshold {p}={v!r} is not a finite number >= 0")
    if m.role == "HARD":
        if len({v for _p, v in vals}) > 1 or len(vals) != len(PROFILES):
            raise PolicyError(f"metric {m.id}: a HARD invariant has one threshold in every profile")
    seq = [v for _p, v in vals]
    if m.kind == "min_value":
        ok = all(a <= b for a, b in zip(seq, seq[1:], strict=False))
    else:
        ok = all(a >= b for a, b in zip(seq, seq[1:], strict=False))
    if not ok:
        raise PolicyError(f"metric {m.id}: thresholds conflict with the profile order {PROFILES}")


def policy_from_dict(d: dict) -> Policy:
    ms = []
    seen = set()
    for x in d.get("metrics", []):
        keys = MetricPolicy.__dataclass_fields__
        m = MetricPolicy(**{k: v for k, v in x.items() if k in keys})
        _validate_metric(m)
        if m.id in seen:
            raise PolicyError(f"duplicate metric id {m.id!r}")
        seen.add(m.id)
        ms.append(m)
    if not ms:
        raise PolicyError("policy without metrics")
    return Policy(str(d["id"]), str(d["version"]), tuple(ms))


def load_policy(name_or_path="cryo_accuracy_v1") -> Policy:
    p = Path(name_or_path)
    if not p.suffix:
        p = DATA_DIR / f"{name_or_path}.json"
    return policy_from_dict(json.loads(p.read_text(encoding="utf-8")))


# -- metric verdicts ----------------------------------------------------------------------
def _finite(x):
    return isinstance(x, (int, float)) and math.isfinite(float(x))


def assess_metric(
    m: MetricPolicy,
    profile: str,
    value,
    ref=None,
    *,
    unit=None,
    ref_status="REFERENCE_VALID",
    uncertainty=0.0,
    system=None,
) -> MetricResult:
    """Verdict of one value. ``uncertainty`` (same scale as the error) turns a result
    within ``uncertainty`` of the threshold into INCONCLUSIVE (TZ section 8)."""
    if profile not in PROFILES:
        raise PolicyError(f"unknown profile {profile!r}")
    if unit is not None and unit != m.unit:
        raise PolicyError(f"metric {m.id}: unit {unit!r} given, policy has {m.unit!r}")
    r = MetricResult(m.id, m.role, NOT_EVALUATED, value, ref, system=system)
    if m.kind == "report":
        r.verdict, r.reason = NOT_APPLICABLE, "diagnostic, reported only"
        return r
    tol = m.tol(profile)
    r.tolerance = tol
    if tol is None:
        r.verdict, r.reason = NOT_APPLICABLE, f"not required for {profile}"
        return r
    if m.kind == "flag_false":
        if value is None:
            r.reason = "no value"
            return r
        r.verdict = PASS if not bool(value) else FAIL
        return r
    if m.reference_requirement != "none":
        if ref_status not in REF_STATUSES:
            raise PolicyError(f"unknown reference status {ref_status!r}")
        if ref_status not in REF_OK:
            r.reason = ref_status
            return r
    if value is None or not _finite(value):
        r.reason = "value missing or not finite (UNKNOWN is not zero)"
        return r
    v = float(value)
    if m.kind in ("max_value", "min_value"):
        err = v
        ok = v <= tol if m.kind == "max_value" else v >= tol
        margin = abs(v - tol)
    elif m.kind == "max_abs":
        err = abs(v - float(ref)) if ref is not None else abs(v)
        ok, margin = err <= tol, abs(err - tol)
    else:  # max_rel
        if ref is None or not _finite(ref):
            r.reason = "reference value missing"
            return r
        rf = float(ref)
        nz = m.near_zero or {}
        abs_tol = nz.get("abs_tol")
        diff = abs(v - rf)
        if rf == 0.0 or (abs_tol is not None and abs(rf) <= abs_tol):
            if v == 0.0 and rf == 0.0:
                r.verdict, r.error, r.reason = PASS, 0.0, "empty/empty"
                return r
            if abs_tol is None:
                r.reason = "near-zero reference without a registered absolute tolerance"
                return r
            err, ok = diff, diff <= abs_tol
            margin = abs(diff - abs_tol)
        elif m.allow_combined and abs_tol is not None:
            lim = max(abs_tol, tol * abs(rf))
            err, ok, margin = diff, diff <= lim, abs(diff - lim)
        else:
            err = diff / abs(rf)
            ok, margin = err <= tol, abs(err - tol)
    r.error = err
    if uncertainty and margin <= uncertainty:
        r.verdict, r.reason = INCONCLUSIVE, "within the reference uncertainty of the threshold"
    else:
        r.verdict = PASS if ok else FAIL
    if ref_status == "REFERENCE_PROVISIONAL" and r.verdict == PASS:
        r.reason = (r.reason + "; " if r.reason else "") + "provisional reference"
    return r


def assess(
    policy: Policy, profile: str, measurements: dict, case_id: str = ""
) -> AccuracyAssessment:
    """``measurements``: metric id -> dict(value, ref, unit, ref_status, uncertainty) or a
    list of such dicts with ``system`` for per-system/per-basin metrics. A required metric
    without a measurement is NOT_EVALUATED; the case is then at best INCONCLUSIVE."""
    known = {m.id for m in policy.metrics}
    extra = set(measurements) - known
    if extra:
        raise PolicyError(f"measurements for metrics not in policy {policy.id}: {sorted(extra)}")
    a = AccuracyAssessment(case_id, f"{policy.id}@{policy.version}", profile)
    req = policy.required(profile)
    for m in policy.metrics:
        meas = measurements.get(m.id)
        rows = meas if isinstance(meas, list) else [meas]
        for x in rows:
            if x is None:
                a.results.append(MetricResult(m.id, m.role, NOT_EVALUATED, reason="not measured"))
                continue
            a.results.append(
                assess_metric(
                    m,
                    profile,
                    x.get("value"),
                    x.get("ref"),
                    unit=x.get("unit"),
                    ref_status=x.get("ref_status", "REFERENCE_VALID"),
                    uncertainty=x.get("uncertainty", 0.0),
                    system=x.get("system"),
                )
            )
    req_ids = {m.id for m in req}
    decisive = [r for r in a.results if r.metric in req_ids]
    a.hard_failures = [r for r in decisive if r.role == "HARD" and r.verdict == FAIL]
    a.functional_failures = [r for r in decisive if r.role == "FUNCTIONAL" and r.verdict == FAIL]
    a.not_evaluated = [r for r in decisive if r.verdict in (NOT_EVALUATED, INCONCLUSIVE)]
    done = [r for r in decisive if r.verdict in (PASS, FAIL)]
    a.coverage = len(done) / max(len(decisive), 1)
    if any(r.verdict == FAIL for r in decisive):
        a.verdict = FAIL
    elif a.not_evaluated:
        a.verdict = INCONCLUSIVE
    else:
        a.verdict = PASS
    return a


# -- regional matching and drift ----------------------------------------------------------
def match_systems(labels_a, labels_b, area):
    """Match systems of two labelings by overlapping area (never by index). Returns a dict
    with ``pairs`` (a, b, overlap), ``merged`` (b fed by several a) and ``split``."""
    import numpy as np

    la, lb, A = np.asarray(labels_a), np.asarray(labels_b), np.asarray(area, float)
    both = (la >= 0) & (lb >= 0)
    ov = {}
    for x, y, w in zip(la[both], lb[both], A[both], strict=True):
        ov[(int(x), int(y))] = ov.get((int(x), int(y)), 0.0) + float(w)
    best_a, best_b = {}, {}
    for (x, y), w in ov.items():
        if w > best_a.get(x, (None, -1))[1]:
            best_a[x] = (y, w)
        if w > best_b.get(y, (None, -1))[1]:
            best_b[y] = (x, w)
    pairs = [(x, y, w) for x, (y, w) in sorted(best_a.items())]
    fed = {}
    for x, y, _w in pairs:
        fed.setdefault(y, []).append(x)
    merged = {y: xs for y, xs in fed.items() if len(xs) > 1}
    feeds = {}
    for x, y in ov:
        feeds.setdefault(x, set()).add(y)
    split = {x: sorted(ys) for x, ys in feeds.items() if len(ys) > 1}
    unmatched_a = sorted(set(np.unique(la[la >= 0]).tolist()) - set(best_a))
    unmatched_b = sorted(set(np.unique(lb[lb >= 0]).tolist()) - set(best_b))
    return dict(
        pairs=pairs, merged=merged, split=split, missing_in_b=unmatched_a, new_in_b=unmatched_b
    )


def regional_drift(labels, mass_t0, mass_t1, rel_tol):
    """Per-system relative mass change; flags the systems above ``rel_tol`` even when the
    global change is small (TZ AP16)."""
    import numpy as np

    lab = np.asarray(labels)
    out = []
    for k in np.unique(lab[lab >= 0]):
        m = lab == k
        m0, m1 = float(np.sum(mass_t0[m])), float(np.sum(mass_t1[m]))
        rel = abs(m1 - m0) / max(abs(m0), 1e-30) if m0 else (math.inf if m1 else 0.0)
        out.append(dict(system=int(k), rel=rel, flag=rel > rel_tol))
    g0, g1 = float(np.sum(mass_t0)), float(np.sum(mass_t1))
    return dict(
        global_rel=abs(g1 - g0) / max(abs(g0), 1e-30),
        systems=out,
        flagged=[s["system"] for s in out if s["flag"]],
    )


# -- readiness controller (TZ section 9.2) ------------------------------------------------
def readiness_decision(
    task,
    *,
    model_time,
    horizon=None,
    invariants_ok=True,
    required_checks_ok=False,
    estimator_validated=False,
    equilibrium_verified=False,
    work_units_left=True,
    wallclock_exceeded=False,
    profile_change=False,
    profile_change_approved=False,
) -> dict:
    """One deterministic decision of the readiness controller. Inputs are registered
    quantities only (never the machine load); a wall-clock watchdog gives BUDGET_STOP, not
    readiness, and a profile change during a run needs explicit approval."""
    if task not in TASKS:
        raise PolicyError(f"unknown physical task {task!r}")
    if profile_change and not profile_change_approved:
        raise PolicyError("the accuracy profile cannot change during a run without approval")

    def out(status, decision, publish, checkpoint=False):
        return dict(
            physical_status=status,
            decision=decision,
            publish_as_valid=publish,
            save_checkpoint=checkpoint,
            verdict=PASS if publish else NOT_EVALUATED,
        )

    if not invariants_ok:
        return out("FAILED", "FAIL_SAFE", False, True) | {"verdict": FAIL}
    if task in ("TRANSIENT", "HISTORICAL"):
        if horizon is None:
            raise PolicyError("a TRANSIENT/HISTORICAL task needs its physical horizon")
        if model_time >= horizon - 1e-9:
            return out("HORIZON_REACHED", "STOP", True)
        if wallclock_exceeded or not work_units_left:
            return out("BUDGET_STOP", "STOP_INCOMPLETE", False, True)
        return out("UNKNOWN", "CONTINUE", False)
    if estimator_validated and required_checks_ok:
        if task == "EQUILIBRIUM":
            if equilibrium_verified:
                return out("EQUILIBRIUM_VERIFIED", "STOP", True)
        else:
            return out("QUASI_STEADY", "STOP_ACCEPTED_FOR_PURPOSE", True)
    if wallclock_exceeded or not work_units_left:
        return out("BUDGET_STOP", "STOP_INCOMPLETE", False, True)
    return out("UNKNOWN", "CONTINUE", False)


# -- cache keys and performance -----------------------------------------------------------
def cache_key(
    *,
    physical_task,
    input_version,
    geometry_version,
    operator_version,
    profile,
    boundary_conditions,
    overrides=None,
) -> str:
    """Key of a cached state: changes with the task, inputs, geometry, operator, profile,
    boundary conditions or any local override (TZ section 10, AP12)."""
    if profile not in PROFILES:
        raise PolicyError(f"unknown profile {profile!r}")
    blob = json.dumps(
        dict(
            task=physical_task,
            inp=input_version,
            geo=geometry_version,
            op=operator_version,
            profile=profile,
            bc=boundary_conditions,
            ov=overrides or {},
        ),
        sort_keys=True,
        default=str,
    )
    return hashlib.sha256(blob.encode()).hexdigest()[:24]


def perf_regression(
    t_old,
    t_new,
    *,
    status_new="REACHED",
    spread=0.0,
    short_s=0.01,
    rel=0.10,
    abs_s=0.20,
    short_abs_s=0.010,
) -> dict:
    """New performance rule (TZ section 11.2, AP09/AP20/AP21): regression allowed up to
    ``max(rel*T_old, abs_s)``; tasks up to ``short_s`` use the absolute ``short_abs_s``.
    A run that did not reach its target is never dropped: it fails the comparison."""
    if status_new != "REACHED":
        return dict(verdict=FAIL, reason=f"run status {status_new}: not comparable, counted")
    if t_old is None or t_new is None:
        return dict(verdict=NOT_EVALUATED, reason="time missing")
    lim = short_abs_s if t_old <= short_s else max(rel * t_old, abs_s)
    d = t_new - t_old
    if abs(d - lim) <= spread:
        return dict(verdict=INCONCLUSIVE, limit_s=lim, delta_s=d, reason="within spread")
    return dict(verdict=PASS if d <= lim else FAIL, limit_s=lim, delta_s=d)


def matrix_markdown(policy: Policy) -> str:
    """The table of ``docs/engineering/ACCURACY_MATRIX.md`` (generated from the registry)."""

    def fmt(m, p):
        v = m.tol(p)
        if m.kind == "report":
            return "—"
        if v is None:
            return "не требуется"
        if m.kind == "flag_false":
            return "нет"
        if m.kind == "max_rel" or (m.kind == "max_value" and m.unit == "1"):
            return f"≤ {v * 100:g} %"
        if m.kind == "min_value":
            return f"≥ {v:g}"
        return f"≤ {v:g}" if m.unit == "1" else f"≤ {v:g} {m.unit}"

    head = "| Метрика | Роль | Единица | " + " | ".join(PROFILES) + " |"
    sep = "|---|---|---|" + "---:|" * len(PROFILES)
    rows = [
        f"| `{m.id}` | {m.role} | {m.unit} | " + " | ".join(fmt(m, p) for p in PROFILES) + " |"
        for m in policy.metrics
    ]
    return "\n".join([head, sep, *rows])
