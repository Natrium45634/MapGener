"""Toponymy 2.0 synthetic benchmark (TZ G05): 10k / 100k objects.

The contexts of a real saved world are replicated with new ids, sizes jittered and
anchors spread over a synthetic 1000x800 land mask; provinces are built on that mask.
Prints time, peak RSS and the §16 metrics (near pairs are counted with the similarity
index over all names and cross-checked by brute force on a fixed subset of 2000 names).

    python tools/toponymy/bench.py WORLD_DIR 10000 [100000 ...] [--out bench.json]
        [--engine v2.1 --style elven]
"""

from __future__ import annotations

import argparse
import copy
import json
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))


def synthetic_land(w: int, h: int, seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    y, x = np.mgrid[0:h, 0:w]
    f = np.zeros((h, w))
    for _ in range(14):
        cx, cy = rng.uniform(0, w), rng.uniform(0, h)
        r = rng.uniform(0.05, 0.22) * w
        f += np.exp(-((x - cx) ** 2 + (y - cy) ** 2) / (2 * r * r))
    return f > np.quantile(f, 0.7)


def contexts_like(base: list, n: int, land: np.ndarray, seed: int = 5) -> list:
    rnd = random.Random(seed)
    ys, xs = np.nonzero(land)
    named = [c for c in base if c["feature_type"] != "basin"]
    out = []
    for i in range(n):
        c = copy.deepcopy(rnd.choice(named))
        c["feature_id"] = f"synthetic:{i:06d}"
        c.pop("anchor_feature", None)
        c.pop("pair", None)
        c.pop("label", None)
        c.pop("river_id", None)
        c["scheme"] = None
        c["atlas_idx"] = None
        k = rnd.randrange(len(xs))
        c["anchor_hex"] = (int(xs[k]), int(ys[k]))
        for key, v in list((c.get("metrics") or {}).items()):
            if isinstance(v, int | float) and not isinstance(v, bool):
                c["metrics"][key] = float(v) * rnd.uniform(0.3, 3.0)
        pr = c.get("stable_priority") or (0, 0.0, "")
        c["stable_priority"] = (pr[0], -float(c["metrics"].get("area_km2") or 0.0), c["feature_id"])
        out.append(c)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("world")
    ap.add_argument("sizes", nargs="+", type=int)
    ap.add_argument("--out")
    ap.add_argument("--engine", default="v2", choices=("v2", "v2.1"))
    ap.add_argument("--style", default="realistic", help="2.1 style pack")
    a = ap.parse_args(argv)
    from hexworld.atlas.build import build_atlas
    from hexworld.io import load_project
    from hexworld.toponymy.v2 import diagnostics as D
    from hexworld.toponymy.v2.adapter import collect
    from hexworld.toponymy.v2.engine import DEFAULTS, Engine
    from hexworld.toponymy.v2.provinces import build as build_provinces

    p = load_project(a.world)
    base = collect(p, build_atlas(p))
    W, H = 1000, 800
    land = synthetic_land(W, H)
    results = []
    for n in a.sizes:
        ctx = contexts_like(base, n, land)

        def prov_fn(profiles, seed, cfg, ctx=ctx):
            prov = build_provinces(land.ravel(), None, W, H, profiles, seed,
                                   cfg["naming_mode"], cfg["regionality"], False, None)  # fmt: skip
            return prov, {c["feature_id"]: prov.coarse_of(*c["anchor_hex"]) for c in ctx}

        cfg = dict(DEFAULTS, naming_engine=a.engine)
        if a.engine == "v2.1":
            cfg["style_id"] = a.style
        t0 = time.perf_counter()
        eng = Engine(ctx, "bench", cfg, prov_fn, {})
        eng.run()
        dt = time.perf_counter() - t0
        rows = D.rows_from_v2(eng.records)
        t1 = time.perf_counter()
        m = D.metrics(rows)
        dt_metrics = time.perf_counter() - t1
        rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        r = {
            "engine": a.engine,
            "style": a.style if a.engine == "v2.1" else None,
            "unresolved_ladder": len(getattr(eng, "unresolved", []) or []),
            "objects": n,
            "seconds": round(dt, 2),
            "metrics_seconds": round(dt_metrics, 2),
            "ms_per_object": round(1000 * dt / n, 3),
            "peak_rss_mb": round(rss, 1),
            "timings": {k: round(v, 3) for k, v in eng.timings.items()},
            "families": len(eng.families),
            "profiles": len(eng.profiles),
            "verdict": D.verdict(m),
            "metrics": {
                k: m[k]
                for k in (
                    "exact_full_collisions",
                    "unresolved",
                    "fallback_share",
                    "models_active",
                    "model_top_share",
                    "model_entropy_norm",
                    "ending3_top_share",
                    "syllable_top_share",
                    "median_length",
                    "near_pair_objects_share",
                    "near_check_brute_n",
                    "near_check_index_misses",
                )
                if k in m
            },  # fmt: skip
        }
        results.append(r)
        print(json.dumps(r, ensure_ascii=False), flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(results, ensure_ascii=False, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
