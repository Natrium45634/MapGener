"""Fast ice spin-up (``earth.ice_spinup = "fast"``) and its later completion: timing,
exactness and how much the quick world differs from the full one.

Usage: python tools/gwc_perf/fast_ice_check.py WORLD OUT_DIR

WORLD: a name of tools/cryo_cal/worlds.py, or wWxH (default settings, seed "gwcfast").
Runs (one process, production code only):

1. ``fast``: the world with the fast spin-up (the new default);
2. ``done``: ``world_tools.complete_ice(fast)`` — the button "full glacier calculation";
3. ``full``: the same settings with ``ice_spinup = "full"`` generated from scratch.

Checks (fixed before the runs):

* ``done`` equals ``full`` bit for bit (every array and scalar of the project, wall clocks
  and the list of reused stages excepted);
* the heights (``hydro.elevation_m``) of ``fast`` equal ``full`` (the ice changes no relief);
* how much ``fast`` differs from ``full``: dominant biome (share of land hexes changed,
  biome shares), soil fertility, the mineral lots and their contained amounts, the ice.

Writes OUT_DIR/WORLD.fast_ice.json.
"""

from __future__ import annotations

import gc
import json
import re
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "cryo_cal"))
sys.path.insert(0, str(ROOT / "tools" / "gwc_perf"))

import fingerprint as FP  # noqa: E402

from hexworld import Config, generate  # noqa: E402
from hexworld.world_tools import complete_ice, full_ice_config  # noqa: E402

VOLATILE = re.compile(
    r"(seconds|runtime_s|elapsed_s|wall_s|cpu_s|build_s|load_s|stage_s|spinup_s|"
    r"timings|reused_stages|_s'\]$)"
)


def world_config(name: str) -> Config:
    if name.startswith("w") and "x" in name:
        w, h = (int(v) for v in name[1:].split("x"))
        return Config(seed="gwcfast", width=w, height=h)
    import worlds

    return replace(worlds.config(name), earth=replace(worlds.config(name).earth,
                                                      ice_spinup="fast"))  # fmt: skip


def _v53_s(p):
    t = getattr(p.earth, "timings", None) or {}
    return round(sum(v for v in t.values() if isinstance(v, (int, float))), 1) if t else None


def _ice(p) -> dict:
    s = (p.earth.summary or {}).get("ice", {}) if p.earth is not None else {}
    lay = p.earth.layers if p.earth is not None else {}
    m = np.asarray(lay.get("cryo_ice_mass_kg", np.zeros(1)), float)
    return {
        "status": s.get("status"),
        "years": s.get("years"),
        "spinup_mode": s.get("spinup_mode"),
        "ice_mass_Gt": float(m.sum()) / 1e12,
        "ice_hexes": int((m > 0).sum()),
        "body_area_km2": s.get("body_area_km2"),
        "spinup_runtime_s": s.get("runtime_s"),
    }


def _metrics(p) -> dict:
    land = np.asarray(p.hydro.layers["land_mask"], bool)
    out = {"land_hexes": int(land.sum()), "ice": _ice(p)}
    out["dominant_biome"] = np.asarray(p.biomes.layers["dominant_biome"])
    out["elevation_m"] = np.asarray(p.hydro.layers["elevation_m"])
    fert = (p.resources.layers or {}).get("soil_fertility_potential") if p.resources else None
    out["fertility"] = None if fert is None else np.asarray(fert, float)
    lots = {}
    if getattr(p, "minerals", None) is not None:
        for lot in p.minerals.plan.lots:
            for k, v in (lot.get("contained") or {}).items():
                lots[k] = lots.get(k, 0.0) + float(v)
        out["mineral_lots"] = len(p.minerals.plan.lots)
        top = (p.minerals.layers or {}).get("top_commodity")
        out["top_commodity"] = None if top is None else np.asarray(top)
    out["contained"] = lots
    out["land"] = land
    return out


def _compare(a: dict, b: dict) -> dict:
    land = a["land"] & b["land"]
    n = max(int(land.sum()), 1)
    ba, bb = a["dominant_biome"], b["dominant_biome"]
    ids = sorted(set(np.unique(ba[land]).tolist()) | set(np.unique(bb[land]).tolist()))
    shares = {
        str(i): [round(float((ba[land] == i).mean()) * 100, 3),
                 round(float((bb[land] == i).mean()) * 100, 3)]
        for i in ids
    }  # fmt: skip
    trans = {}
    ch = land & (ba != bb)
    for x, y in zip(ba[ch].tolist(), bb[ch].tolist(), strict=True):
        trans[f"{x}->{y}"] = trans.get(f"{x}->{y}", 0) + 1
    top = sorted(trans.items(), key=lambda kv: -kv[1])[:10]
    r = {
        "elevation_identical": bool(np.array_equal(a["elevation_m"], b["elevation_m"])),
        "biome_changed_share_land": round(float(ch.sum()) / n, 5),
        "biome_share_max_abs_diff_pp": round(
            max(abs(u - v) for u, v in shares.values()) if shares else 0.0, 3
        ),
        "biome_shares_pct_fast_full": shares,
        "biome_top_transitions": [(k, v, round(v / n, 5)) for k, v in top],
    }
    fa, fb = a["fertility"], b["fertility"]
    if fa is not None and fb is not None:
        ok = land & np.isfinite(fa) & np.isfinite(fb)
        d = np.abs(fa[ok] - fb[ok])
        r["fertility"] = {
            "mean_fast": round(float(fa[ok].mean()), 5),
            "mean_full": round(float(fb[ok].mean()), 5),
            "mean_abs_diff": round(float(d.mean()), 5),
            "share_changed": round(float((d > 0).mean()), 5),
            "share_changed_gt_0.05": round(float((d > 0.05).mean()), 5),
        }
    if "mineral_lots" in a:
        ca, cb = a["contained"], b["contained"]
        keys = sorted(set(ca) | set(cb), key=lambda k: -max(ca.get(k, 0), cb.get(k, 0)))
        rel = {
            k: round((ca.get(k, 0.0) - cb.get(k, 0.0)) / max(abs(cb.get(k, 0.0)), 1e-30) * 100, 4)
            for k in keys
        }
        r["minerals"] = {
            "lots_fast": a["mineral_lots"],
            "lots_full": b["mineral_lots"],
            "commodities_changed": sum(1 for v in rel.values() if v != 0),
            "commodities": len(rel),
            "contained_rel_diff_pct_top20": {k: rel[k] for k in keys[:20]},
            "max_abs_rel_diff_pct": round(max((abs(v) for v in rel.values()), default=0.0), 4),
        }
        ta, tb = a.get("top_commodity"), b.get("top_commodity")
        if ta is not None and tb is not None:
            r["minerals"]["top_commodity_changed_share_all"] = round(float((ta != tb).mean()), 5)
    return r


def _fp(p):
    arr, sc = FP.everything(p)
    sc = {k: v for k, v in sc.items() if not VOLATILE.search(k) and not k.startswith("p.warnings[")}
    # the same warnings, in stage order of the run (a reused stage adds its own earlier)
    sc["p.warnings (sorted)"] = json.dumps(sorted(map(str, p.warnings)))
    arr = {k: v for k, v in arr.items() if not VOLATILE.search(k)}
    return arr, sc


def main(world: str, out: str):
    cfg = world_config(world)
    res = {"world": world, "size": f"{cfg.width}x{cfg.height}", "seed": cfg.seed}

    t0 = time.perf_counter()
    fast = generate(cfg)
    res["fast_generate_s"] = round(time.perf_counter() - t0, 1)
    res["fast_v53_earth_s"] = _v53_s(fast)
    m_fast = _metrics(fast)

    t0 = time.perf_counter()
    done = complete_ice(fast)
    res["complete_ice_s"] = round(time.perf_counter() - t0, 1)
    res["complete_reused_stages"] = list(done.stats.get("reused_stages", []))
    fp_done = _fp(done)
    m_done = _metrics(done)
    del fast, done
    gc.collect()

    t0 = time.perf_counter()
    full = generate(full_ice_config(cfg))
    res["full_generate_s"] = round(time.perf_counter() - t0, 1)
    res["full_v53_earth_s"] = _v53_s(full)
    fp_full = _fp(full)
    m_full = _metrics(full)
    del full
    gc.collect()

    d = FP.diff(fp_done[0], fp_full[0])
    sc_keys = set(fp_done[1]) | set(fp_full[1])
    sc_diff = sorted(k for k in sc_keys if fp_done[1].get(k) != fp_full[1].get(k))
    res["done_equals_full"] = {
        "identical": not any(d.values()) and not sc_diff,
        "arrays": len(fp_full[0]),
        "scalars": len(sc_keys),
        "array_diff": {k: v[:20] for k, v in d.items()},
        "scalar_diff": {k: [fp_done[1].get(k), fp_full[1].get(k)] for k in sc_diff[:20]},
        "scalar_diff_n": len(sc_diff),
    }
    res["ice_fast"] = m_fast["ice"]
    res["ice_full"] = m_full["ice"]
    res["ice_done"] = m_done["ice"]
    res["fast_vs_full"] = _compare(m_fast, m_full)
    res["peak_rss_mb"] = round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024)
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / f"{world}.fast_ice.json", "w") as fh:
        json.dump(res, fh, indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res.items() if k != "fast_vs_full"}, default=str)[:3000])
    print(json.dumps(res["fast_vs_full"], default=str)[:3000])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
