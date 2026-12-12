"""FAST profile evaluation (docs/perf2/FAST_PROFILE_PLAN.md).

    python tools/perf2/fast_eval.py one --world B01 --profile fast --out DIR
    python tools/perf2/fast_eval.py one --seed gwcperf --size 100x100 --profile standard --out DIR
    python tools/perf2/fast_eval.py compare DIR_STANDARD DIR_FAST [--json OUT]

``one`` generates the full world in this (fresh) process and writes ``run.json`` (wall
time, peak RSS, stage times, world indicators) and ``layers.npz`` (the hex layers compared).
``compare`` prints the comparison of the plan.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

LAYERS = {
    "land_mask": ("hydro", "land_mask"),
    "elevation_m": ("hydro", "elevation_m"),
    "precipitation_mm_yr": ("hydro", "precipitation_mm_yr"),
    "temperature_mean_c": ("hydro", "temperature_mean_c"),
    "dominant_land_biome": ("biomes", "dominant_land_biome"),
}


def cmd_one(a) -> int:
    from hexworld.config import Config
    from hexworld.perf import profiles, worldbank
    from hexworld.pipeline import generate

    if a.world:
        cfg = worldbank.world_config(a.world)
    else:
        w, h = (int(v) for v in a.size.lower().split("x"))
        cfg = Config(seed=a.seed, width=w, height=h)
    cfg = profiles.apply(cfg, a.profile)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    stages: dict[str, float] = {}
    last = {"name": None, "t": time.perf_counter()}

    def progress(name, *_):
        now = time.perf_counter()
        if last["name"] is not None:
            stages[last["name"]] = stages.get(last["name"], 0.0) + now - last["t"]
        last.update(name=str(name), t=now)

    t0 = time.perf_counter()
    try:
        project = generate(cfg, progress=progress)
    except TypeError:
        project = generate(cfg)
    wall = time.perf_counter() - t0
    progress(None)
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024 / 1e9
    arrays = {}
    for key, (attr, layer) in LAYERS.items():
        grp = getattr(project, attr, None)
        if grp is not None and layer in grp.layers:
            arrays[key] = np.asarray(grp.layers[layer])
    np.savez_compressed(out / "layers.npz", **arrays)
    top = dict(sorted(stages.items(), key=lambda kv: -kv[1])[:12])
    rep = {
        "world": a.world or f"{a.seed} {a.size}",
        "profile": a.profile,
        "differences": profiles.differences(a.profile),
        "wall_s": round(wall, 2),
        "peak_rss_gb": round(peak, 3),
        "stages_top_s": {k: round(v, 2) for k, v in top.items()},
        "indicators": worldbank.reference_metrics(project),
    }
    (out / "run.json").write_text(json.dumps(rep, indent=1, default=str), encoding="utf-8")
    print(f"{rep['world']} {a.profile}: {wall:.1f} s, peak {peak:.2f} GB")
    return 0


def compare(dir_std, dir_fast) -> dict:
    s = np.load(Path(dir_std) / "layers.npz")
    f = np.load(Path(dir_fast) / "layers.npz")
    rs = json.loads((Path(dir_std) / "run.json").read_text(encoding="utf-8"))
    rf = json.loads((Path(dir_fast) / "run.json").read_text(encoding="utf-8"))
    land_s, land_f = s["land_mask"].astype(bool), f["land_mask"].astype(bool)
    both = land_s & land_f
    out = {
        "world": rs["world"],
        "profile": rf["profile"],
        "wall_s": {"standard": rs["wall_s"], "fast": rf["wall_s"]},
        "peak_rss_gb": {"standard": rs["peak_rss_gb"], "fast": rf["peak_rss_gb"]},
        "land_sea_agreement": float((land_s == land_f).mean()),
        "land_hexes_both": int(both.sum()),
    }
    if both.any():
        dz = f["elevation_m"][both].astype(float) - s["elevation_m"][both].astype(float)
        out["elevation_rmse_m"] = float(np.sqrt(np.mean(dz**2)))
        out["elevation_mean_diff_m"] = float(dz.mean())
        for key, name in (("precipitation_mm_yr", "precip_mad_mm_yr"),
                          ("temperature_mean_c", "temperature_mad_c")):  # fmt: skip
            if key in s and key in f:
                d = f[key][both].astype(float) - s[key][both].astype(float)
                out[name] = float(np.nanmean(np.abs(d)))
        if "dominant_land_biome" in s and "dominant_land_biome" in f:
            out["biome_agreement"] = float(
                (s["dominant_land_biome"][both] == f["dominant_land_biome"][both]).mean()
            )
    ind = {}
    for k, v in rs["indicators"].items():
        w = rf["indicators"].get(k)
        if isinstance(v, int | float) and isinstance(w, int | float) and not isinstance(v, bool):
            ind[k] = {"standard": v, "fast": w,
                      "rel": None if v == 0 else round((w - v) / abs(v), 4)}  # fmt: skip
    out["indicators"] = ind
    return out


def cmd_compare(a) -> int:
    res = compare(a.standard, a.fast)
    text = json.dumps(res, indent=1)
    if a.json:
        Path(a.json).write_text(text, encoding="utf-8")
    print(text)
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("one")
    p.add_argument("--world")
    p.add_argument("--seed", default="gwcperf")
    p.add_argument("--size", default="100x100")
    p.add_argument("--profile", required=True)
    p.add_argument("--out", required=True)
    p.set_defaults(func=cmd_one)
    p = sub.add_parser("compare")
    p.add_argument("standard")
    p.add_argument("fast")
    p.add_argument("--json")
    p.set_defaults(func=cmd_compare)
    a = ap.parse_args(argv)
    return a.func(a)


if __name__ == "__main__":
    sys.exit(main())
