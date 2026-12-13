"""Gate script of Cryo 4.0 H3 (tools/cryo4/h3_analyze.py): distinct task statuses.

Regulation of the user decision on H3 (item 8): an unreached tolerance, a missing reference,
a failed run and a skipped task must not be confused, and none of them may pass silently.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("h3_analyze", ROOT / "tools/cryo4/h3_analyze.py")
HA = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(HA)


def run(case, res, seed, *, ref="equilibrium", t=1.0, final=True, empty=None, h3_status=None):
    r = dict(
        case=case,
        res_km=res,
        seed=seed,
        reference=dict(status=ref, path=None),
        target=dict(status="REACHED" if t is not None else "BUDGET_STOP", years=0.0, time_s=t),
        initialized_standard=dict(status="QUASI_STEADY", years=100.0, time_s=t),
        final_vs_ref_pass=final,
        is_state_vs_ref_pass=final,
        seed_quality=dict(wall_s=0.001, operator={"J": 0.1}),
        seed_info=dict(status=h3_status or "SEEDED", systems=[], timing={}),
        unconverged=0,
        peak_rss_mb=100.0,
    )
    if empty is not None:
        r["empty_case"] = dict(max_volume_m3=empty, final_volume_m3=empty)
    return r


def runs_of(*rs):
    out = {}
    for r in rs:
        out.setdefault((r["case"], float(r["res_km"]), r["seed"]), []).append(r)
    return out


def test_statuses_are_distinct():
    vals = [
        HA.REACHED,
        HA.NOT_REACHED,
        HA.OUT_OF_TOLERANCE,
        HA.NO_REFERENCE,
        HA.RUN_FAILED,
        HA.MISSING_TASK,
        HA.EMPTY_OK,
        HA.PHANTOM_ICE,
    ]
    assert len(set(vals)) == len(vals)


def test_reached_and_not_reached():
    rs = runs_of(run("T", 4.0, "h3"), run("U", 4.0, "h3", t=None, final=False))
    assert HA.task_status(rs, "T", 4.0, "h3") == HA.REACHED
    assert HA.task_status(rs, "U", 4.0, "h3") == HA.NOT_REACHED


def test_not_reached_in_any_repeat_is_not_reached():
    rs = runs_of(run("T", 4.0, "h3"), run("T", 4.0, "h3", t=None))
    assert HA.task_status(rs, "T", 4.0, "h3") == HA.NOT_REACHED


def test_left_tolerance_after_reaching_it():
    rs = runs_of(run("T", 4.0, "h3", final=False))
    assert HA.task_status(rs, "T", 4.0, "h3") == HA.OUT_OF_TOLERANCE


def test_missing_or_unconverged_reference():
    rs = runs_of(run("T", 4.0, "h3", ref="not_reached", t=None), run("U", 4.0, "h3", ref=None))
    assert HA.task_status(rs, "T", 4.0, "h3") == HA.NO_REFERENCE
    assert HA.task_status(rs, "U", 4.0, "h3") == HA.NO_REFERENCE


def test_failed_run_vs_missing_task():
    rs = runs_of(run("T", 4.0, "d0"), dict(run("U", 4.0, "h3"), error="Traceback"))
    assert HA.task_status(rs, "T", 4.0, "h3") == HA.RUN_FAILED  # task ran, h3 run missing
    assert HA.task_status(rs, "U", 4.0, "h3") == HA.RUN_FAILED  # run reports an error
    assert HA.task_status(rs, "V", 4.0, "h3") == HA.MISSING_TASK  # nothing ran


def test_empty_tasks():
    rs = runs_of(run("E", 4.0, "h3", empty=0.0), run("F", 4.0, "h3", empty=1.0))
    assert HA.task_status(rs, "E", 4.0, "h3", empty=True) == HA.EMPTY_OK
    assert HA.task_status(rs, "F", 4.0, "h3", empty=True) == HA.PHANTOM_ICE


def _write(tmp_path, rs, name="runs"):
    d = tmp_path / name
    d.mkdir()
    for i, r in enumerate(rs):
        (d / f"{i}.json").write_text(json.dumps(r))
    return d


def test_gates_fail_on_failed_or_missing_runs(tmp_path, monkeypatch):
    monkeypatch.setattr(HA, "EXPECTED", [("T", 4.0), ("M", 4.0)])
    monkeypatch.setattr(HA, "W_TASKS", [("T", 4.0)])
    rs = [run("T", 4.0, "d0", t=2.0), run("T", 4.0, "h3", t=1.0)]
    d = _write(tmp_path, rs)
    labels = tmp_path / "labels"
    labels.mkdir()
    out = tmp_path / "g.json"
    HA.main([str(out), "--labels", str(labels), "--runs", str(d)])
    g = json.loads(out.read_text())["gates"]
    assert any("MISSING_TASK" in x for x in g["g3_failures"])  # planned task M never ran
    assert not g["g3_pass"]
    assert any("MISSING_TASK" in x for x in g["g4_slower_by_10pct"])
    assert not g["g4_pass"]


def test_gates_pass_only_with_complete_results(tmp_path, monkeypatch):
    monkeypatch.setattr(HA, "EXPECTED", [("T", 4.0)])
    monkeypatch.setattr(HA, "W_TASKS", [("T", 4.0)])
    rs = [run("T", 4.0, "d0", t=2.0), run("T", 4.0, "h3", t=1.0)]
    d = _write(tmp_path, rs)
    labels = tmp_path / "labels"
    labels.mkdir()
    out = tmp_path / "g.json"
    HA.main([str(out), "--labels", str(labels), "--runs", str(d)])
    g = json.loads(out.read_text())["gates"]
    assert g["g3_pass"] and g["g4_pass"]
    assert g["status_counts"]["h3"] == {"REACHED": 1}


def test_h3_results_reproduce_recorded_gates():
    """The committed H3 gate file was produced by this script (statuses added later)."""
    g = json.loads((ROOT / "docs/cryo4/h3/h3_gates.json").read_text())["gates"]
    assert g["g3_pass"] is False and g["g4_pass"] is False
    assert g["g1_pass"] and g["g5_pass"]
