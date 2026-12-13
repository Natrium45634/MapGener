"""Accuracy by Purpose: machine-readable accuracy policies, metric assessment, readiness.

Regulation: ``docs/engineering/ACCURACY_BY_PURPOSE.md``. The registry files in ``data/`` are
the source of truth; ``docs/engineering/ACCURACY_MATRIX.md`` mirrors them (a test checks it).
Nothing here changes a physical model or a default: the module only evaluates results.
"""

from .policy import (  # noqa: F401
    PROFILES,
    AccuracyAssessment,
    MetricPolicy,
    MetricResult,
    Policy,
    PolicyError,
    assess,
    assess_metric,
    cache_key,
    load_policy,
    match_systems,
    perf_regression,
    readiness_decision,
)
