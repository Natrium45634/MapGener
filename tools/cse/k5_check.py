"""CSE K5: the deferred flux handoff against the eager one on a stored bank world.

``reference`` (run with the PRIOR code on ``PYTHONPATH``, e.g. a worktree of the commit
before K5): the Earth stage as the eager code publishes it - array fingerprint, the
``flux_handoff`` record, the ice summary and the glacier export.

``check`` (run with the new code): the Earth stage regenerated with the deferred handoff
against that reference, in a separate process. Reports (1) the fingerprint before the
handoff is asked for (= reference minus the four handoff layers), (2) the glacier export
(which asks for it; byte-compared file by file, NPZ by its arrays), (3) the fingerprint,
the ``flux_handoff`` record and the ice summary after the request (= reference).

``bench``: the Earth ice step (``pipeline_v53._ice_sheets``) eager vs deferred, alternating,
``--repeats`` each, on the same loaded inputs; wall time and peak RSS.

    PYTHONPATH=<prior>/src python tools/cse/k5_check.py reference REF.json --world B01 --store S
    python tools/cse/k5_check.py check OUT.json --world B01 --store S --reference REF.json
    python tools/cse/k5_check.py bench OUT.json --world B05 --store STORE --repeats 3
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gwc_perf"))


def _rss_mb() -> float | None:
    try:
        import resource
    except ImportError:  # Windows
        return None
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024


def _export(project, out: Path) -> dict:
    import numpy as np

    from hexworld.data_export import export_cryosphere

    out.mkdir(parents=True, exist_ok=True)
    export_cryosphere(project, out)
    res = {}
    for f in sorted(out.iterdir()):
        if f.suffix == ".npz":
            with np.load(f) as z:
                h = hashlib.sha256()
                for k in sorted(z.files):
                    a = np.ascontiguousarray(z[k])
                    h.update(f"{k}{a.dtype}{a.shape}".encode())
                    h.update(a.view(np.uint8).tobytes() if a.size else b"")
                res[f.name] = "npz:" + h.hexdigest()[:16]
        else:
            res[f.name] = hashlib.sha256(f.read_bytes()).hexdigest()[:16]
    return res


def _ice_summary_json(project) -> str:
    s = dict((project.earth.summary or {}).get("ice") or {})
    s.pop("runtime_s", None)  # wall time of the run, not a result
    return json.dumps(s, sort_keys=False, default=str)


def reference(args) -> dict:
    """Run with the PRIOR (eager) code on PYTHONPATH: the Earth stage as it publishes it."""
    import fingerprint as FP

    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    t0 = time.perf_counter()
    project, _ = run_with_checkpoints(world_config(args.world), CheckpointStore(args.store),
                                      until="v53", save_groups=[])  # fmt: skip
    t_load = time.perf_counter() - t0
    fp = FP.arrays(project)
    with tempfile.TemporaryDirectory() as td:
        ex = _export(project, Path(td) / "ref")
    return {
        "world": args.world,
        "code": "reference (eager handoff)",
        "load_or_regenerate_s": round(t_load, 1),
        "fingerprint": fp,
        "digest": FP.digest(fp),
        "ice_summary_sha": hashlib.sha256(_ice_summary_json(project).encode()).hexdigest()[:16],
        "flux_handoff": project.earth.summary["ice"]["flux_handoff"],
        "export_files": ex,
    }


def check(args) -> dict:
    """Run with the NEW (deferred) code against ``--reference`` written by the prior code."""
    import fingerprint as FP

    from hexworld.cryo import handoff as HO
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    ref = json.loads(Path(args.reference).read_text())
    t0 = time.perf_counter()
    new, _ = run_with_checkpoints(world_config(args.world), CheckpointStore(args.store),
                                  until="v53", save_groups=[])  # fmt: skip
    t_new = time.perf_counter() - t0
    pending = getattr(new.earth, HO.PENDING_ATTR, None)
    fp_ref = ref["fingerprint"]
    fp_before = FP.arrays(new)
    ho_paths = {f"p.earth.layers[{k!r}]" for k in HO.HANDOFF_LAYERS}
    expect_before = {k: v for k, v in fp_ref.items() if k not in ho_paths}
    ho_before = dict(new.earth.summary["ice"]["flux_handoff"])
    with tempfile.TemporaryDirectory() as td:
        ex_new = _export(new, Path(td) / "new")  # the export asks for the handoff
    fp_after = FP.arrays(new)
    ex_ref = ref["export_files"]
    ex_diff = sorted(k for k in set(ex_ref) | set(ex_new) if ex_ref.get(k) != ex_new.get(k))
    ice_sha = hashlib.sha256(_ice_summary_json(new).encode()).hexdigest()[:16]
    return {
        "world": args.world,
        "earth_regenerated_s": round(t_new, 1),
        "lazy_path_exercised": type(pending).__name__ == "PendingHandoff",
        "handoff_status_before_request": ho_before.get("status"),
        "pending_after_export": type(getattr(new.earth, HO.PENDING_ATTR, None)).__name__,
        "before_request_equals_reference_minus_handoff": fp_before == expect_before,
        "before_request_diff": FP.diff(expect_before, fp_before),
        "after_request_equals_reference": fp_after == fp_ref,
        "after_request_diff": FP.diff(fp_ref, fp_after),
        "digest_reference": ref["digest"],
        "digest_after_request": FP.digest(fp_after),
        "flux_handoff_equal": json.dumps(new.earth.summary["ice"]["flux_handoff"])
        == json.dumps(ref["flux_handoff"]),
        "ice_summary_equal_except_runtime": ice_sha == ref["ice_summary_sha"],
        "export_files": ex_new,
        "export_files_differing": ex_diff,
    }


def bench(args) -> dict:
    import numpy as np

    from hexworld import pipeline_v53 as P53
    from hexworld.cryo import handoff as HO
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    cfg = world_config(args.world)
    project, _ = run_with_checkpoints(cfg, CheckpointStore(args.store), until="v45",
                                      save_groups=[])  # fmt: skip
    lay = project.layout
    shape = (lay.height, lay.width)
    ocean = np.asarray(project.hydro.layers["ocean_mask"]).astype(bool).reshape(shape)
    runs = []
    for r in range(args.repeats):
        for mode in ("eager", "deferred"):
            out: dict = {}
            holder = {} if mode == "deferred" else None
            t0 = time.perf_counter()
            P53._ice_sheets(cfg, project, out, ocean, shape, holder=holder)
            wall = time.perf_counter() - t0
            mat = None
            if holder is not None:  # the cost a consumer pays when it asks (not in ``wall``)
                csum = {"revision": holder["cryo_handoff_pending"].revision,
                        "flux_handoff": {"gate_reasons": []}}  # fmt: skip
                t1 = time.perf_counter()
                HO.materialize(dict(out), csum, holder["cryo_handoff_pending"])
                mat = round(time.perf_counter() - t1, 3)
            runs.append({"repeat": r, "mode": mode, "wall_s": round(wall, 3),
                         "materialize_s": mat, "peak_rss_mb": _rss_mb()})  # fmt: skip
            print(args.world, r, mode, runs[-1], flush=True)
    agg = {}
    for mode in ("eager", "deferred"):
        w = [x["wall_s"] for x in runs if x["mode"] == mode]
        agg[mode] = {"median_s": statistics.median(w), "min_s": min(w), "max_s": max(w)}
    m = [x["materialize_s"] for x in runs if x["materialize_s"] is not None]
    agg["materialize_on_request"] = {"median_s": statistics.median(m), "min_s": min(m),
                                     "max_s": max(m)}  # fmt: skip
    return {
        "world": args.world,
        "size": f"{lay.width}x{lay.height}",
        "runs": runs,
        "summary": agg,
        "rss_note": "process peak (loading included); not the stage's own allocation",
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("reference", "check", "bench"))
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--reference", help="JSON of ``reference`` run with the prior code")
    args = ap.parse_args(argv)
    res = {"reference": reference, "check": check, "bench": bench}[args.what](args)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    skip = ("runs", "export_files", "before_request_diff", "after_request_diff", "fingerprint",
            "flux_handoff")  # fmt: skip
    keys = [k for k in res if k not in skip]
    print(json.dumps({k: res[k] for k in keys}, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
