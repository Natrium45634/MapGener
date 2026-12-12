"""Export profiles of developer and test runs (TSG Performance 2.0, P8).

The physics never depends on the profile: a run computes the same world and then writes
only what its profile asks for. Checkpoints are separate (``perf.checkpoints``).

* ``none``    - nothing.
* ``minimal`` - ``performance_report.json`` + ``metrics.json`` (validation, warnings,
  groups computed / loaded, per-group seconds). Default of test runs.
* ``system``  - minimal + ``system_layers.npz`` with the layers of the groups this run
  computed (when everything came from checkpoints: of the last group).
* ``maps``    - minimal + one PNG per tab (its first mode).
* ``full``    - the saved project + every tab and mode as PNG + minimal.
* ``debug``   - full + the bitwise fingerprint and the checkpoint decision.

Compute time and I/O time are reported separately (``export_s`` per part).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np

PROFILES = ("none", "minimal", "system", "maps", "full", "debug")


def _ok(project) -> bool:
    v = getattr(project, "validation", {}) or {}
    return bool(v.get("ok", True))


def metrics(project, computed: list[str], loaded: list[str]) -> dict[str, Any]:
    from ..pipeline import GROUPS
    from .worldbank import reference_metrics

    groups = {}
    for g, attr in GROUPS:
        obj = getattr(project, attr, None)
        if obj is None:
            continue
        v = getattr(obj, "validation", None) or {}
        groups[g] = {
            "attr": attr,
            "source": "checkpoint" if g in loaded else "computed" if g in computed else "?",
            "ok": v.get("ok") if isinstance(v, dict) else None,
            "warnings": list(getattr(obj, "warnings", []) or [])[:50],
        }
    cfg = project.config
    return {
        "world": {"seed": cfg.seed, "size": f"{cfg.width}x{cfg.height}"},
        "ok": _ok(project),
        "warnings": list(getattr(project, "warnings", []) or [])[:200],
        "groups": groups,
        "computed": computed,
        "loaded": loaded,
        "indicators": reference_metrics(project),
    }


def _layers(obj) -> dict[str, np.ndarray]:
    lay = getattr(obj, "layers", None)
    if not isinstance(lay, dict):
        return {}
    return {k: v for k, v in lay.items() if isinstance(v, np.ndarray)}


def export(project, profile: str, out_dir, *, report: dict, computed: list[str],
           loaded: list[str], decision=None) -> dict[str, Any]:  # fmt: skip
    """Write what ``profile`` asks for into ``out_dir``; returns {part: seconds} and the
    files written."""
    if profile not in PROFILES:
        raise ValueError(f"export profile must be one of {PROFILES}")
    out: dict[str, Any] = {"profile": profile, "files": [], "export_s": {}}
    if profile == "none":
        return out
    d = Path(out_dir)
    d.mkdir(parents=True, exist_ok=True)

    def timed(part, fn):
        t0 = time.perf_counter()
        res = fn()
        out["export_s"][part] = round(time.perf_counter() - t0, 3)
        return res

    if profile in ("full", "debug"):
        from ..io import save_project

        timed("project", lambda: save_project(project, d / "project"))
        out["files"].append(str(d / "project"))
    if profile == "system":
        from ..pipeline import GROUPS

        wanted = computed or loaded[-1:]  # all loaded: the system that was asked for

        def write_npz():
            arrays = {}
            for g, attr in GROUPS:
                if g in wanted and getattr(project, attr, None) is not None:
                    for k, v in _layers(getattr(project, attr)).items():
                        arrays[f"{g}.{k}"] = v
            np.savez_compressed(d / "system_layers.npz", **arrays)
            return len(arrays)

        out["system_layers"] = timed("system_layers", write_npz)
        out["files"].append(str(d / "system_layers.npz"))
    if profile in ("maps", "full", "debug"):
        from .. import render, views

        def write_maps():
            n = 0
            for spec in views.VIEWS.values():
                if not spec.availability(project)[0]:
                    continue
                modes = spec.modes if profile != "maps" else spec.modes[:1]
                for mode in modes:
                    try:
                        img = views.render_view_image(project, spec.id, mode.id)
                    except LookupError:
                        continue
                    render.write_png(d / "maps" / f"view_{spec.id}_{mode.id}.png", img)
                    n += 1
            return n

        (d / "maps").mkdir(exist_ok=True)
        out["maps"] = timed("maps", write_maps)
        out["files"].append(str(d / "maps"))
    if profile == "debug":
        from . import fingerprint as FP

        def write_fp():
            arrays, _ = FP.everything(project)
            (d / "fingerprint.json").write_text(
                json.dumps({"digest": FP.digest(arrays), "arrays": arrays}, indent=1)
            )
            if decision is not None:
                (d / "checkpoint_decision.json").write_text(json.dumps(
                    {"group": decision.group, "groups": decision.groups}, indent=1,
                    default=str))  # fmt: skip
            return FP.digest(arrays)

        out["fingerprint"] = timed("fingerprint", write_fp)
        out["files"].append(str(d / "fingerprint.json"))
    # minimal part: always last, so it carries the export times of the other parts
    from .report import write_report

    def write_min():
        m = metrics(project, computed, loaded)
        m["export"] = {k: v for k, v in out.items() if k != "files"}
        (d / "metrics.json").write_text(json.dumps(m, indent=1, ensure_ascii=False,
                                                   default=str), encoding="utf-8")  # fmt: skip
        rep = dict(report)
        rep["export"] = {"profile": profile, "export_s": dict(out["export_s"])}
        return write_report(rep, d)

    timed("minimal", write_min)
    out["files"] += [str(d / "metrics.json"), str(d / "performance_report.json")]
    return out
