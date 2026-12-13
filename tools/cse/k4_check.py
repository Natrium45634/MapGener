"""CSE K4: effect of the Earth-layer lookup in ``Project.layer`` on a stored world.

Loads a bank world from its checkpoint store, regenerates every group from ``--from-group``
(default v54, the first group after the Earth stage) and records each ``Project.layer`` call
that is answered by the Earth stage (``project.earth.layers``) and by no other stage - the
calls that raised ``KeyError`` before the K4 fix. ``--old`` restores the old behaviour (those
calls raise ``KeyError`` again), so two runs give the bitwise effect of the fix:

    python tools/cse/k4_check.py OUT_new.json --world B01 --store STORE
    python tools/cse/k4_check.py OUT_old.json --world B01 --store STORE --old

Each output holds the world's array fingerprint (``tools/gwc_perf/fingerprint.py``), the
Earth-answered calls with their callers, and the geomorphology ice-surface probe.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gwc_perf"))

CALLS: dict = defaultdict(set)


def _site() -> str:
    f = sys._getframe(2)
    fn = f.f_code.co_filename
    i = fn.find("hexworld")
    return f"{fn[i:] if i >= 0 else fn}:{f.f_lineno} ({f.f_code.co_name})"


def install(old: bool) -> None:
    from hexworld.project import Project

    orig = Project.layer

    def layer(self, name):
        earth = getattr(self, "earth", None)
        only_earth = False
        if earth is not None and name in earth.layers:
            saved = self.earth
            self.earth = None
            try:
                orig(self, name)
            except KeyError:
                only_earth = True
            finally:
                self.earth = saved
        if only_earth:
            CALLS[name].add(_site())
            if old:
                raise KeyError(f"(K4 old behaviour) {name!r} is an Earth-stage layer")
        return orig(self, name)

    Project.layer = layer


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--from-group", default="v54")
    ap.add_argument("--old", action="store_true", help="restore the pre-K4 KeyError")
    args = ap.parse_args(argv)
    import fingerprint as FP
    import numpy as np

    from hexworld import geomorphology as GM
    from hexworld.geomorphology.analysis import ice_surface_m
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    install(args.old)
    t0 = time.perf_counter()
    project, dec = run_with_checkpoints(
        world_config(args.world), CheckpointStore(args.store), from_group=args.from_group,
        save_groups=[],
    )  # fmt: skip
    gen_s = time.perf_counter() - t0
    try:  # K5: a deferred flux handoff is computed first, as a save would (no-op before K5)
        from hexworld.cryo.handoff import ensure

        ensure(project)
    except ImportError:
        pass
    fp = FP.arrays(project)
    calls_pipeline = {k: sorted(v) for k, v in CALLS.items()}
    CALLS.clear()
    s = ice_surface_m(project)
    z = np.asarray(project.hydro.layers["elevation_m"], np.float64)
    land = np.asarray(project.hydro.layers["land_mask"], bool)
    above = land & np.isfinite(s) & (s > z + 1.0) if s is not None else np.zeros_like(land)
    probe = {
        "ice_surface_available": s is not None,
        "has_ice_surface": bool(GM.has_ice_surface(project)),
        "land_hexes_ice_above_ground_1m": int(above.sum()),
        "max_ice_above_ground_m": float(np.max(s[above] - z[above])) if above.any() else 0.0,
    }
    out = {
        "world": args.world,
        "mode": "old" if args.old else "new",
        "from_group": args.from_group,
        "base_group": getattr(dec, "group", None),
        "generate_s": round(gen_s, 1),
        "earth_only_calls_in_pipeline": calls_pipeline,
        "geomorphology_probe": probe,
        "digest": FP.digest(fp),
        "fingerprint": fp,
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(args.world, out["mode"], out["digest"], len(calls_pipeline), "names;", probe)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
