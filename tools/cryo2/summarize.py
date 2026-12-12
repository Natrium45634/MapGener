"""Summary tables of the Cryo 2.0 accuracy study (docs/cryo2/CR_PLAN.md section 6).

    python tools/cryo2/summarize.py ROOT --out DIR

``ROOT`` holds the run folders of ``ref_run.py`` in ``ref/``, ``cand/``, ``strang/`` and
``full/``. For every world the finest reference is first checked against the next coarser
one with the thresholds divided by three (self-convergence); every candidate is then compared
with the finest reference by the unchanged thresholds. Writes ``summary.json`` and
``summary.md`` into ``DIR``. A metric whose reference did not converge is marked; the
pre-registered verdict still needs every metric.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare as C  # noqa: E402

#: world -> (coarser reference, finest reference, candidates)
FAST = {
    "B01": ("ref/B01_ref16", "ref/B01_ref32",
            ["ref/B01_legacy", "cand/B01_v2", "strang/B01_strang", "ref/B01_ref2",
             "ref/B01_ref4", "ref/B01_ref8", "tail/B01_t250", "tail/B01_t500",
             "tail/B01_t1000"]),
    "B05": ("ref/B05_ref4", "ref/B05_ref8",
            ["ref/B05_legacy", "cand/B05_v2", "strang/B05_strang", "strang/B05_strang_v2",
             "tail/B05_t250", "tail/B05_v2_t250", "tail/B05_t500", "tail/B05_v2_t500",
             "ref/B05_ref2"]),
    "B03": ("ref/B03_ref2", "ref/B03_ref4",
            ["ref/B03_legacy", "cand/B03_v2", "cand/B03_v2c62", "tail/B03_v2_t250",
             "tail/B03_t250"]),
}  # fmt: skip
FULL = {
    "B01": ("full/B01_full_ref8", "full/B01_full_ref16", ["full/B01_full_legacy"]),
    "B05": (None, "full/B05_full_ref2", ["full/B05_full_legacy", "full/B05_full_v2"]),
}
KEY = ["mass_rel", "area_rel", "region_mass_rel_max", "runoff_rel", "iou_body", "sle_abs_m",
       "firn_mass_rel", "thickness_mae_rel", "margin_p95_hex", "traj_mass_rel_max"]  # fmt: skip


def _run_info(folder: Path) -> dict:
    d = json.loads((folder / "run.json").read_text())
    return {"status": d["status"], "time_yr": d["time_yr"], "steps": d["steps"],
            "wall_spinup_s": d.get("wall_spinup_s"), "peak_rss_gb": d.get("peak_rss_gb"),
            "step_years": d["params"].get("step_years"),
            "dt_controller": d["params"].get("dt_controller", "legacy"),
            "smb_split": d["params"].get("smb_split", "lie"),
            "tail": d["phases"].get("tail")}  # fmt: skip


def table(root: Path, spec: dict) -> dict:
    out = {}
    for world, (coarse, fine, cands) in spec.items():
        if not (root / fine / "run.json").exists():
            out[world] = {"missing": fine}
            continue
        conv = None
        unconverged = set()
        if coarse and (root / coarse / "run.json").exists():
            conv = C.run_compare(root / coarse, root / fine, scale=3.0)
            unconverged = {r["metric"] for r in conv["rows"] if not r["pass"]}
        rows = []
        for c in cands:
            if not (root / c / "run.json").exists():
                continue
            res = C.run_compare(root / c, root / fine)
            failed = [r["metric"] for r in res["rows"] if not r["pass"]]
            rows.append({
                "run": c, "info": _run_info(root / c), "pass": res["pass"], "failed": failed,
                "failed_where_ref_converged": [m for m in failed if m not in unconverged],
                "values": {k: res["metrics"].get(k) for k in KEY},
            })  # fmt: skip
        out[world] = {
            "reference": fine, "reference_info": _run_info(root / fine),
            "self_convergence": None if conv is None else {
                "against": coarse, "pass": conv["pass"], "unconverged": sorted(unconverged)},
            "candidates": rows,
        }  # fmt: skip
    return out


def _fmt(v):
    if v is None:
        return "—"
    if isinstance(v, float):
        return f"{v:.3g}"
    return str(v)


def _cap(i: dict) -> str:
    t = i.get("tail")
    base = _fmt(i["step_years"])
    if not t:
        return base
    return f"{base}, then {_fmt(t['step_years'])} (last {_fmt(t['years'])} yr)"


def markdown(title: str, res: dict) -> str:
    lines = [f"## {title}", ""]
    for world, w in res.items():
        if "missing" in w:
            lines += [f"### {world}: no reference ({w['missing']})", ""]
            continue
        sc = w["self_convergence"]
        ri = w["reference_info"]
        lines.append(f"### {world}: reference `{w['reference']}` (dt {ri['step_years']} yr)")
        if sc is None:
            lines.append("Self-convergence: not checked (one reference only).")
        else:
            lines.append(f"Self-convergence against `{sc['against']}` (thresholds / 3): "
                         f"{'PASS' if sc['pass'] else 'FAIL'}; reference not converged in: "
                         f"{', '.join(sc['unconverged']) or '—'}")  # fmt: skip
        lines += ["", "| run | dt cap | controller | split | spin-up s | steps acc/rej | "
                  + " | ".join(KEY) + " | verdict | failed (ref converged) |",
                  "|" + "---|" * (len(KEY) + 8)]  # fmt: skip
        for r in w["candidates"]:
            i = r["info"]
            lines.append("| " + " | ".join([
                r["run"].split("/")[-1], _cap(i), i["dt_controller"],
                i["smb_split"], _fmt(i["wall_spinup_s"]),
                f"{i['steps']['accepted']}/{i['steps']['rejected']}",
                *[_fmt(r["values"][k]) for k in KEY],
                "PASS" if r["pass"] else "FAIL",
                ", ".join(r["failed_where_ref_converged"]) or "—"]) + " |")  # fmt: skip
        lines.append("")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("root")
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    root, out = Path(args.root), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    res = {"fast_5000yr": table(root, FAST), "full_equilibrium": table(root, FULL)}
    (out / "summary.json").write_text(json.dumps(res, indent=1, default=float))
    md = (
        markdown("Fast mode (5000 yr)", res["fast_5000yr"])
        + "\n"
        + markdown("Full mode (to the equilibrium of the legacy run)", res["full_equilibrium"])
    )
    (out / "summary.md").write_text(md)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
