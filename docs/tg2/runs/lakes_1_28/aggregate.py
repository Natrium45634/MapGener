"""Ensemble summary vs HydroLAKES. argv: res_dir out.json"""

import glob
import json
import sys
from collections import defaultdict

import numpy as np

EARTH = {  # HydroLAKES, natural lakes, % of land; D per 1e6 km2 (>= 270 km2)
    "0-27": {"F_all": 0.61, "F_ge270": 0.43, "D_ge270": 1.44, "F_small": 0.129},
    "27-50": {"F_all": 2.50, "F_ge270": 1.96, "D_ge270": 3.88, "F_small": 0.379},
    "50-66": {"F_all": 4.02, "F_ge270": 1.36, "D_ge270": 9.11, "F_small": 2.13},
    "66-90": {"F_all": 3.96, "F_ge270": 0.38, "D_ge270": 5.84, "F_small": 3.12},
}
runs = [json.load(open(f)) for f in sorted(glob.glob(sys.argv[1] + "/*.json"))]
groups = defaultdict(list)
for r in runs:
    groups[("new" if r["new_model"] else "old", f"{r['w']}x{r['h']}")].append(r)


def _band(r, band):
    return (
        r["all"]
        if band == "all"
        else (r.get(band) if band in ("mountain", "lowland") else r["bands"].get(band))
    )


def _idx(r):
    return int(r["seed"][-2:]) if r["seed"][-2:].isdigit() else int(r["seed"][-1])


def pooled(rs, band, split=None):
    if split == "cal":
        rs = [r for r in rs if _idx(r) % 2 == 0]
    if split == "hold":
        rs = [r for r in rs if _idx(r) % 2 == 1]
    per = [b for b in (_band(r, band) for r in rs) if b and b["land_km2"] > 0]
    if not per:
        return None
    la = np.array([b["land_km2"] for b in per], float)

    def get(key):
        return np.array([b[key] for b in per], float)

    fr, fs, f270, d270 = (
        get("F_resolved_pct"),
        get("F_small_pct"),
        get("F_ge270_pct"),
        get("D_ge270_per1e6"),
    )

    def w(x, idx=slice(None)):
        return float((x[idx] * la[idx]).sum() / la[idx].sum())

    rng = np.random.default_rng(0)
    boot = [w(fr + fs, rng.integers(0, len(per), len(per))) for _ in range(2000)]
    big = la > 2e5

    def med(x):
        return round(float(np.median(x[big])), 3) if big.any() else None

    return {
        "worlds": len(per),
        "land_Mkm2": round(la.sum() / 1e6, 2),
        "F_resolved": round(w(fr), 3),
        "F_small": round(w(fs), 3),
        "F_all": round(w(fr + fs), 3),
        "F_all_ci90": [
            round(float(np.percentile(boot, 5)), 3),
            round(float(np.percentile(boot, 95)), 3),
        ],
        "F_ge270": round(w(f270), 3),
        "D_ge270": round(w(d270), 2),
        "med_F_resolved": med(fr),
        "med_F_ge270": med(f270),
        "med_D_ge270": med(d270),
        "share_worlds_without_lakes": round(float(np.mean(fr[big] == 0)), 2) if big.any() else None,
    }


out = {"earth": EARTH, "groups": {}}
for (src, size), rs in sorted(groups.items()):
    g = {
        "n": len(rs),
        "gen_s_mean": round(float(np.mean([r["gen_s"] for r in rs])), 1),
        "peak_rss_gb_max": max(r["peak_rss_gb"] for r in rs),
        "bands": {},
        "cal": {},
        "hold": {},
    }
    for band in ["all", *EARTH, "mountain", "lowland"]:
        g["bands"][band] = pooled(rs, band)
        if src == "new":
            g["cal"][band] = pooled(rs, band, "cal")
            g["hold"][band] = pooled(rs, band, "hold")
    if src == "new":
        art = defaultdict(int)
        for r in rs:
            for k, v in r["artifacts"].items():
                art[k] += int(v or 0)
        g["artifacts"] = dict(art)
        cls = np.sum([r["all"]["classes"] for r in rs if r["all"]], axis=0).tolist()
        g["body_classes_<1,1-10,10-100,100-270,270-1e3,1e3-1e4,>1e4"] = cls
        org = defaultdict(int)
        for r in rs:
            for k, v in (r.get("origins") or {}).items():
                org[k] += v
        g["origins"] = dict(org)
    out["groups"][f"{src} {size}"] = g
# paired timing new/old
pairs = defaultdict(list)
for r in runs:
    pairs[(r["seed"], r["w"])].append(r)
ratio = [
    max(p, key=lambda r: r["new_model"])["gen_s"] / min(p, key=lambda r: r["new_model"])["gen_s"]
    for p in pairs.values()
    if len(p) == 2
]
out["time_ratio_new_over_old"] = {
    "pairs": len(ratio),
    "median": round(float(np.median(ratio)), 3) if ratio else None,
    "max": round(float(np.max(ratio)), 3) if ratio else None,
}
json.dump(out, open(sys.argv[2], "w"), indent=1)
for k, g in out["groups"].items():
    print(k, "n", g["n"], "t", g["gen_s_mean"], "rss", g["peak_rss_gb_max"])
    for band, b in g["bands"].items():
        e = EARTH.get(band, {})
        print(f"   {band:6s}", b, "| Earth", e)
    if "artifacts" in g:
        print(
            "   artifacts",
            g["artifacts"],
            "\n   classes",
            g["body_classes_<1,1-10,10-100,100-270,270-1e3,1e3-1e4,>1e4"],
            "\n   origins",
            g["origins"],
        )
print("time ratio", out["time_ratio_new_over_old"])
