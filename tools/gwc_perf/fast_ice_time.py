"""Time a world with the fast ice spin-up and its completion (no fingerprints: for the
large worlds, where holding three projects does not fit in memory).

Usage: python tools/gwc_perf/fast_ice_time.py WxH OUT_DIR  (seed "gwcperf", default settings,
the world of GWC_PERF_REPORT.md)
"""

from __future__ import annotations

import json
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hexworld import Config, generate  # noqa: E402
from hexworld.world_tools import complete_ice  # noqa: E402


def _stage_s(p) -> dict:
    out = {}
    for name in ("hydro", "env", "earth", "topo", "volcanism", "biomes", "resources", "minerals",
                 "biosphere", "atmosphere"):  # fmt: skip
        t = getattr(getattr(p, name, None), "timings", None) or {}
        s = sum(v for v in t.values() if isinstance(v, (int, float)))
        if s:
            out[name] = round(s, 1)
    return out


def _ice(p) -> dict:
    s = (p.earth.summary or {}).get("ice", {})
    return {k: s.get(k) for k in ("status", "years", "spinup_mode", "body_area_km2",
                                  "ice_mass_kg", "runtime_s")}  # fmt: skip


def main(size: str, out: str):
    w, h = (int(v) for v in size.split("x"))
    cfg = Config(seed="gwcperf", width=w, height=h)
    res = {"size": size, "seed": cfg.seed}
    t0 = time.perf_counter()
    fast = generate(cfg)
    res["fast_generate_s"] = round(time.perf_counter() - t0, 1)
    res["fast_stage_s"] = _stage_s(fast)
    res["ice_fast"] = _ice(fast)
    res["rss_after_fast_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    t0 = time.perf_counter()
    done = complete_ice(fast)
    res["complete_ice_s"] = round(time.perf_counter() - t0, 1)
    res["complete_reused_stages"] = list(done.stats.get("reused_stages", []))
    res["ice_done"] = _ice(done)
    res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / f"w{size}.fast_ice_time.json", "w") as fh:
        json.dump(res, fh, indent=1, default=str)
    print(json.dumps(res, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
