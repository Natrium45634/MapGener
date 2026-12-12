"""Toponymy 2.1 study (TZ 2.1 §12): every style on saved worlds, one physical world each.

Usage::

    python tools/toponymy/study21.py OUT_DIR WORLD_DIR [WORLD_DIR ...] [--styles a,b,...]
        [--no-legacy] [--evidence-style realistic]

For every world the atlas is built once; then legacy, Toponymy 2.0 and each 2.1 style
name the same objects (preview: nothing is saved). Writes into OUT_DIR:

* ``catalogue.csv`` - every name of every strategy (world, seed, id, type, RU/EN/label,
  style, family, profile, province, model, roots, derivation, evidence status, fallback);
* ``quality.json`` / ``quality.csv`` - metrics with numerators and denominators;
* ``collisions.csv`` - every pair of objects sharing a normalised RU/EN/label name;
* ``evidence.jsonl`` - evidence records of the verified meanings (one style);
* ``benchmarks.json`` - naming time per world and strategy (atlas time separately);
* ``physics_hashes.json`` - hashes of the physical arrays before naming, after all
  previews and after a committed 2.1 run (they must not change).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import statistics
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

STYLES = ("realistic", "fantasy_classic", "elven", "dwarven", "orcish", "fantasy_mixed",
          "ancient_mythic", "dark_fantasy")  # fmt: skip
LARGE = ("continent", "ocean", "sea", "mountain_system", "region", "river", "lake", "island")


def _arrays(obj, prefix, out):
    if obj is None:
        return
    items = obj.items() if isinstance(obj, dict) else vars(obj).items()
    for k, v in sorted(items, key=lambda kv: str(kv[0])):
        if isinstance(v, np.ndarray) and v.dtype != object:
            out.append((f"{prefix}.{k}", v))


def physics_hash(p) -> dict:
    """Hash of every physical array the project holds (layers, v2 geo, history, hydrology,
    biomes); names live in ``project.toponymy`` and are not part of it."""
    arrs: list = []
    _arrays(getattr(p, "layers", None), "layers", arrs)
    for part in ("geo", "hist", "hydro", "topo", "terrain"):
        _arrays(getattr(p, part, None), part, arrs)
    bio = getattr(p, "biomes", None)
    _arrays(getattr(bio, "layers", None), "biomes", arrs)
    h = hashlib.sha256()
    for name, a in arrs:
        h.update(name.encode())
        h.update(str(a.dtype).encode() + str(a.shape).encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return {"sha256_16": h.hexdigest()[:16], "arrays": len(arrs)}


def syllables(words) -> int:
    from hexworld.toponymy.v2.phonology import is_vowel

    return sum(1 for w in words for t in w if is_vowel(t))


def run_metrics(recs: dict, out: dict) -> dict:
    """Length, model, symbolic, fallback metrics with numerators/denominators."""
    own = {f: x for f, x in recs.items() if x.get("source") != "representation"}
    indep = [x for x in own.values() if not x.get("derived_from_feature_id")]
    large = [x for x in indep if x["feature_type"] in LARGE and x.get("words")]
    syl = [syllables(x["words"]) for x in large]
    sym = sum(1 for x in indep if x.get("origin_model") == "symbolic_descriptor")
    fb = sum(1 for x in own.values() if (x.get("fallback_level") or 0) > 0)
    models = Counter(x.get("origin_model") for x in indep)
    endings = Counter((x.get("proper_ru") or "")[-3:] for x in indep if x.get("proper_ru"))
    n = max(len(indep), 1)
    return {
        "records": len(own),
        "independent": len(indep),
        "symbolic": sym,
        "symbolic_share": round(sym / n, 4),
        "fallback": fb,
        "large_with_proper": len(large),
        "large_syllables_median": statistics.median(syl) if syl else None,
        "models_active": len(models),
        "model_top": models.most_common(1)[0] if models else None,
        "model_top_share": round(models.most_common(1)[0][1] / n, 4) if models else None,
        "ending3_top_share": round(endings.most_common(1)[0][1] / n, 4) if endings else None,
        "collisions_ru_extra": out["collisions_ru_extra"],
        "collisions_en_extra": out["collisions_en_extra"],
        "collisions_label_ru_extra": out["collisions_label_ru_extra"],
        "representations_ru": out["representations_ru"],
        "tautologies": len(out["tautologies"]),
        "region_generic_en": len(out["region_generic_en"]),
        "tributaries": out["tributaries"],
        "tributaries_independent": sum(
            v
            for k, v in out["tributaries_by_model"].items()
            if k not in ("directional_pair", "related_derivative")
        ),  # fmt: skip
        "tributaries_maly": out["tributaries_maly"],
        "hydronyms_independent": out["hydronyms_independent"],
        "hydronyms_two_letters": out["hydronyms_two_letters"],
        "derived_non_basin": out["derived_non_basin"],
        "non_basin": len(own) - out["basins"],
        "verified_ash": sum(
            n for k, n in out["verified_by_semantic"].items() if k.startswith("ash|")
        ),  # fmt: skip
        "verified_volcanic_on_water": sum(
            n
            for k, n in out["verified_by_semantic"].items()
            if k.split("|")[0] in ("ash", "volcano") and k.split("|")[1] in ("sea", "ocean", "lake")
        ),  # fmt: skip
    }


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("worlds", nargs="+")
    ap.add_argument("--styles", default=",".join(STYLES))
    ap.add_argument("--no-legacy", action="store_true")
    ap.add_argument("--evidence-style", default="realistic")
    ap.add_argument("--no-v2", action="store_true")
    ap.add_argument(
        "--name-seed",
        help="name and language seed of every run (calibration samples); the world column "
        "then reads WORLD@SEED",
    )
    a = ap.parse_args(argv)
    from diag21 import analyse

    from hexworld.atlas.build import build_atlas
    from hexworld.io import load_project
    from hexworld.toponymy.v2 import api
    from hexworld.toponymy.v2 import diagnostics as D
    from hexworld.toponymy.v2.adapter import collect

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    styles = [s for s in a.styles.split(",") if s]
    cat_f = (out / "catalogue.csv").open("w", newline="", encoding="utf-8")
    cat = csv.writer(cat_f)
    cat.writerow(["world", "size", "seed", "strategy", "feature_id", "type", "legacy_ru", "ru",
                  "en", "label_ru", "style_id", "style_pack_version", "family_id", "profile_id",
                  "province_index", "origin_model", "root_ids", "derived_from", "origin_status",
                  "fallback_level", "representation_of", "proper_ru"])  # fmt: skip
    coll_rows, quality, bench, hashes = [], [], [], {}
    ev_f = (out / "evidence.jsonl").open("w", encoding="utf-8")
    for w in a.worlds:
        p = load_project(w)
        name = Path(w).name + (f"@{a.name_seed}" if a.name_seed else "")
        size = f"{p.config.width}x{p.config.height}"
        h0 = physics_hash(p)
        t = time.perf_counter()
        atlas = build_atlas(p)
        t_atlas = time.perf_counter() - t
        ctx = collect(p, atlas)
        legacy = {c["feature_id"]: c.get("legacy_name") for c in ctx}
        extra = {"name_seed": a.name_seed, "language_seed": a.name_seed} if a.name_seed else {}
        runs = [] if a.no_v2 else [("v2", dict(extra))]
        runs += [(f"v2.1:{s}", {"naming_engine": "v2.1", "style_id": s, **extra}) for s in styles]
        if not a.no_legacy:
            lrows = D.rows_from_legacy(ctx)
            for r in lrows:
                cat.writerow([name, size, p.config.seed, "legacy", r.get("feature_id"),
                              r.get("feature_type"), r.get("full_ru"), r.get("full_ru"), "",
                              "", "", "", "", "", "", "", "", "", "", "", "", ""])  # fmt: skip
        for strat, cfg in runs:
            t = time.perf_counter()
            res = api.generate(p, cfg, atlas=atlas, preview=True)
            dt = time.perf_counter() - t
            reg = res["registry"]
            recs = reg["records"]
            o, rows = analyse(name, atlas, recs)
            for r in rows:
                coll_rows.append({"strategy": strat, **r})
            m = run_metrics(recs, o)
            quality.append({"world": name, "size": size, "strategy": strat, **m})
            bench.append({"world": name, "size": size, "strategy": strat,
                          "objects": len(recs), "seconds": round(dt, 3),
                          "atlas_seconds": round(t_atlas, 3),
                          "timings": {k: round(v, 3) for k, v in
                                      reg["diagnostics"]["timings"].items()}})  # fmt: skip
            for fid, x in sorted(recs.items()):
                d = x["display_names"]
                cat.writerow([name, size, p.config.seed, strat, fid, x["feature_type"],
                              legacy.get(fid), d["ru"], d["en"], x.get("label_ru"),
                              x.get("style_id"), x.get("style_pack_version"), x.get("family_id"),
                              x.get("profile_id"), x.get("province_index"),
                              x.get("origin_model"), "|".join(x.get("root_ids") or []),
                              x.get("derived_from_feature_id"), x.get("origin_status"),
                              x.get("fallback_level"), x.get("representation_of"),
                              x.get("proper_ru")])  # fmt: skip
                if strat == f"v2.1:{a.evidence_style}":
                    for e in x.get("evidence_records") or []:
                        ev_f.write(json.dumps({"world": name, **e}, ensure_ascii=False) + "\n")
            print(f"{name} {size} {strat:22s} {len(recs):5d} objects {dt:6.2f} s "
                  f"coll={m['collisions_ru_extra']}/{m['collisions_en_extra']}"
                  f"/{m['collisions_label_ru_extra']}", flush=True)  # fmt: skip
        h1 = physics_hash(p)
        # a committed 2.1 run (the project in memory only; nothing is saved)
        api.generate(p, {"naming_engine": "v2.1", "style_id": styles[0], **extra}, atlas=atlas)
        h2 = physics_hash(p)
        hashes[name] = {"before": h0, "after_previews": h1, "after_commit_2_1": h2,
                        "unchanged": h0 == h1 == h2}  # fmt: skip
    cat_f.close()
    ev_f.close()
    with (out / "collisions.csv").open("w", newline="", encoding="utf-8") as f:
        keys = ["strategy", "world", "field", "key", "a", "b", "representation", "a_type",
                "b_type", "a_kind", "b_kind", "a_ru", "b_ru", "a_en", "b_en", "spatial",
                "jaccard", "parent_of"]  # fmt: skip
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        for r in coll_rows:
            wr.writerow(r)
    (out / "quality.json").write_text(json.dumps(quality, ensure_ascii=False, indent=1,
                                                 default=str), "utf-8")  # fmt: skip
    with (out / "quality.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(quality[0].keys()))
        wr.writeheader()
        for r in quality:
            wr.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, list | tuple)
                             else v) for k, v in r.items()})  # fmt: skip
    env = {"python": platform.python_version(), "platform": platform.platform(),
           "cpu_count": __import__("os").cpu_count(), "threads": 1}  # fmt: skip
    (out / "benchmarks.json").write_text(json.dumps({"environment": env, "runs": bench},
                                                    indent=1), "utf-8")  # fmt: skip
    (out / "physics_hashes.json").write_text(json.dumps(hashes, indent=1), "utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
