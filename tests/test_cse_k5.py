"""CSE K5: the cryosphere flux handoff is computed on request, identically to the eager stage
(class E: the world is bitwise the same; docs/cryo_state/DECISION_LOG.md, K5)."""

from __future__ import annotations

import copy
import json
import pickle

import numpy as np

from hexworld.cryo import handoff as HO
from hexworld.cryo import stage as CS


def _eager_and_lazy(project):
    cfg = project.config
    L1, s1, _cr1, _r1 = CS.run(cfg, project, "earth_v53")
    L2, s2, _cr2, r2 = CS.run(cfg, project, "earth_v53", lazy_handoff=True)
    return L1, s1, L2, s2, r2.handoff_pending


def test_lazy_stage_defers_only_the_handoff(hist_project):
    L1, s1, L2, s2, pend = _eager_and_lazy(hist_project)
    assert set(L1) - set(L2) == set(HO.HANDOFF_LAYERS)
    for k in L2:
        assert L1[k].dtype == L2[k].dtype and np.array_equal(L1[k], L2[k], equal_nan=True), k
    rest = lambda s: {k: v for k, v in s.items() if k not in ("flux_handoff", "runtime_s")}  # noqa: E731
    assert json.dumps(rest(s1), default=str) == json.dumps(rest(s2), default=str)
    rec = s2["flux_handoff"]
    assert rec["status"] == "NOT_GENERATED" and "windows" not in rec
    # the gate is known without the windows and equals the eager one
    assert rec["gate_reasons"] == s1["flux_handoff"]["gate_reasons"]
    assert rec["ready_for_water_coupling"] == s1["flux_handoff"]["ready_for_water_coupling"]
    assert HO.materialize(L2, s2, pend) == "COMPUTED"
    for k in HO.HANDOFF_LAYERS:
        assert L1[k].dtype == L2[k].dtype and np.array_equal(L1[k], L2[k], equal_nan=True), k
    assert json.dumps(s1["flux_handoff"]) == json.dumps(s2["flux_handoff"])  # incl. key order


def test_stale_and_lost_pending_are_not_computed(hist_project):
    _L1, _s1, L2, s2, pend = _eager_and_lazy(hist_project)
    other = dict(s2, revision="another-revision", flux_handoff=dict(s2["flux_handoff"]))
    assert HO.materialize(L2, other, pend) == "STALE"
    assert other["flux_handoff"]["status"] == "STALE"
    assert not set(HO.HANDOFF_LAYERS) & set(L2)
    lost = pickle.loads(pickle.dumps(pend))
    assert isinstance(lost, HO.LostHandoff)
    s3 = dict(s2, flux_handoff=dict(s2["flux_handoff"]))
    assert HO.materialize(L2, s3, lost) == "LOST"
    assert s3["flux_handoff"]["status"] == "NOT_GENERATED"
    assert not set(HO.HANDOFF_LAYERS) & set(L2)
    assert copy.deepcopy(pend) is pend  # a copy shares the (read-only) kernel


def test_ensure_on_a_generated_world(hist_project):
    e = hist_project.earth
    HO.ensure(hist_project)  # whatever an earlier test left: now computed
    assert getattr(e, HO.PENDING_ATTR, None) is None
    C, s = CS.canonical(hist_project)
    assert set(HO.HANDOFF_LAYERS) <= set(C)
    assert s["flux_handoff"].get("windows")
    assert HO.ensure(hist_project) == {}  # idempotent
