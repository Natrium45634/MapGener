"""Accuracy by Purpose A0: retrospective reassessment of saved H2/A'/H3/H3.1 results.

No new runs. Every saved matrix run is assessed by the registry ``cryo_accuracy_v1`` in all
four profiles, for the final state and for the state at the automatic INITIALIZED_STANDARD
stop. Metrics the old runs did not record (thickness RMS, runoff, per-system mass, mass
ledger, UNKNOWN flags, system disappearance) are NOT_EVALUATED, so no case can be PASS: the
report lists what is missing instead of rerunning matrices (TZ section 0, item 5). Old gate
verdicts are copied unchanged.

    PYTHONPATH=src python tools/cryo4/reassess.py docs/cryo4/reassess
"""

from __future__ import annotations

import csv
import glob
import json
import sys
from collections import Counter
from pathlib import Path

from hexworld.accuracy import policy as AP

ROOT = Path(__file__).resolve().parents[2]
STAGES = ("h2", "a2", "h3")
REF_MAP = {
    "equilibrium": "REFERENCE_VALID",
    "not_reached": "UNRESOLVED_REFERENCE",
    "empty_by_definition": "REFERENCE_VALID",
}
MEASURED = ("global_ice_mass", "global_body_area", "contour_iou")


def _measure(state: dict | None, ref_status: str) -> dict:
    if state is None:
        return {}
    return dict(
        global_ice_mass=dict(value=1.0 + state["volume_rel"], ref=1.0, ref_status=ref_status),
        global_body_area=dict(value=1.0 + state["area_rel"], ref=1.0, ref_status=ref_status),
        contour_iou=dict(value=state["iou"], ref_status=ref_status),
    )


def _row(stage, f, d, which, pol):
    ref_raw = (d.get("reference") or {}).get("status")
    ref = REF_MAP.get(ref_raw, "REFERENCE_MISSING")
    state = d.get("final_vs_ref" if which == "final" else "is_state_vs_ref")
    old = d.get("final_vs_ref_pass" if which == "final" else "is_state_vs_ref_pass")
    if ref_raw == "empty_by_definition":
        note = "empty task: checked by the empty-case gate, not by these metrics"
    elif state is None and ref == "REFERENCE_VALID":
        note = "run did not reach the state (budget stop): NOT_EVALUATED"
    else:
        note = ""
    out = dict(
        stage=stage,
        case=d["case"],
        res_km=d["res_km"],
        seed=d.get("seed"),
        state=which,
        reference=ref,
        old_pass=old,
        volume_rel=None if state is None else state["volume_rel"],
        area_rel=None if state is None else state["area_rel"],
        iou=None if state is None else state["iou"],
        note=note,
        file=str(Path(f).relative_to(ROOT)),
    )
    meas = _measure(state, ref)
    for p in AP.PROFILES:
        a = AP.assess(pol, p, meas if meas else {}, case_id=f"{stage}:{d['case']}")
        measured = [r for r in a.results if r.metric in MEASURED]
        if not meas:
            part = AP.NOT_EVALUATED
        elif any(r.verdict == AP.FAIL for r in measured):
            part = AP.FAIL
        elif all(r.verdict == AP.PASS for r in measured):
            part = AP.PASS
        else:
            part = AP.NOT_EVALUATED
        out[f"{p}_measured"] = part  # verdict on the three recorded metrics only
        out[f"{p}_case"] = a.verdict  # verdict of the whole policy (missing -> INCONCLUSIVE)
    return out


def _w1_75(pol):
    """H3.1: the from-H3 equilibrium of W1@75 vs the accepted growth-branch reference."""
    ref = json.loads((ROOT / "docs/cryo4/h31/diag/W1_r75_dt10_zero_sf.json").read_text())
    h3 = json.loads((ROOT / "docs/cryo4/h31/diag/W1_r75_dt10_h3_sf.json").read_text())
    rel = h3["volume_m3"] / ref["volume_m3"] - 1.0
    m = pol.metric("global_ice_mass")
    return dict(
        volume_rel=rel,
        ice_cells=h3["ice_cells"],
        ref_ice_cells=ref["ice_cells"],
        statuses=(ref["status"], h3["status"]),
        verdicts={p: AP.assess_metric(m, p, 1.0 + rel, 1.0).verdict for p in AP.PROFILES},
    )


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    out = Path(argv[0] if argv else ROOT / "docs/cryo4/reassess")
    out.mkdir(parents=True, exist_ok=True)
    pol = AP.load_policy("cryo_accuracy_v1")
    rows = []
    for st in STAGES:
        for f in sorted(glob.glob(str(ROOT / f"docs/cryo4/{st}/matrix/*.json"))):
            d = json.loads(Path(f).read_text())
            for which in ("final", "is_state"):
                rows.append(_row(st, f, d, which, pol))
    with (out / "reassessment.csv").open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    summary = {}
    for st in STAGES:
        for which in ("final", "is_state"):
            sel = [r for r in rows if r["stage"] == st and r["state"] == which]
            summary[f"{st}/{which}"] = dict(
                runs=len(sel),
                old_pass=Counter(str(r["old_pass"]) for r in sel),
                **{p: Counter(r[f"{p}_measured"] for r in sel) for p in AP.PROFILES},
                case_verdicts=Counter(r["STANDARD_case"] for r in sel),
            )
    rec = dict(
        policy=f"{pol.id}@{pol.version}",
        measured_metrics=list(MEASURED),
        not_recorded=[m.id for m in pol.metrics if m.id not in MEASURED and m.role != "DIAGNOSTIC"],
        summary=summary,
        w1_75_h31=_w1_75(pol),
    )
    (out / "reassessment.json").write_text(json.dumps(rec, indent=1, default=dict))
    print(json.dumps(rec, indent=1, default=dict))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
