"""Toponymy census: legacy vs v2 names on saved worlds (TZ Toponymy 2.0 §1, §16, G06).

Usage::

    python tools/toponymy/census.py OUT_DIR WORLD_DIR [WORLD_DIR ...] [--seed-change]

For each world: legacy names of the objects TSG names (TOPONYMY_AUDIT baseline), v2 names
with the default settings, the §16 metrics of both, the share of changed names under
another ``name_seed`` (``--seed-change``) and the timings. Writes ``census.json``,
``census.csv`` (one row per world and strategy) and ``catalogue.csv`` (every name). The
physical world is only read; nothing is saved back."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

from hexworld.io import load_project  # noqa: E402
from hexworld.toponymy import v2  # noqa: E402
from hexworld.toponymy.v2 import diagnostics as D  # noqa: E402
from hexworld.toponymy.v2.adapter import collect  # noqa: E402


def physics_hash(p) -> str:
    """Hash of the layers a naming run must not change (A03)."""
    h = hashlib.sha256()
    for name in ("elevation_m",):
        from hexworld.data_export import _layer

        a = _layer(p, name)
        if a is not None:
            h.update(a.tobytes())
    return h.hexdigest()[:16]


def main(argv):
    out = Path(argv[0])
    worlds = [a for a in argv[1:] if not a.startswith("--")]
    seed_change = "--seed-change" in argv
    out.mkdir(parents=True, exist_ok=True)
    rows, cat, res = [], [], {}
    for w in worlds:
        p = load_project(w)
        name = Path(w).name
        t = time.perf_counter()
        from hexworld.atlas.build import build_atlas

        atlas = build_atlas(p)
        t_atlas = time.perf_counter() - t
        ctx = collect(p, atlas)
        h0 = physics_hash(p)
        L = D.metrics(D.rows_from_legacy(ctx))
        times = []
        r = None
        for _ in range(3):
            t = time.perf_counter()
            r = v2.generate(p, {}, atlas=atlas, preview=True)
            times.append(time.perf_counter() - t)
        recs = r["registry"]["records"]
        V = D.metrics(D.rows_from_v2(recs))
        V["verdict"] = D.verdict(V)
        V["timing_s"] = {"median": sorted(times)[1], "min": min(times), "max": max(times),
                         "atlas_s": t_atlas, **r["registry"]["diagnostics"]["timings"]}  # fmt: skip
        V["profiles"] = len(r["registry"]["profiles"])
        V["families"] = len({x["family_id"] for x in r["registry"]["profiles"]})
        V["provinces"] = r["registry"]["provinces"]
        V["physics_unchanged"] = physics_hash(p) == h0
        if seed_change:
            r2 = v2.generate(p, {"name_seed": "census-other-seed"}, atlas=atlas, preview=True)
            ind = [f for f, x in recs.items() if not x.get("derived_from_feature_id")]
            ch = sum(1 for f in ind if r2["registry"]["records"][f]["display_names"]["ru"]
                     != recs[f]["display_names"]["ru"])  # fmt: skip
            V["seed_change_share"] = round(ch / max(len(ind), 1), 4)
            V["seed_change_sample"] = len(ind)
        res[name] = {"legacy": L, "v2": V, "objects": len(ctx)}
        for strat, m in (("legacy", L), ("v2", V)):
            rows.append({"world": name, "strategy": strat, **{k: v for k, v in m.items()
                         if not isinstance(v, dict | list)}})  # fmt: skip
        for c in ctx:
            x = recs.get(c["feature_id"], {})
            cat.append({"world": name, "feature_id": c["feature_id"],
                        "feature_type": c["feature_type"], "legacy": c.get("legacy_name"),
                        "v2_ru": x.get("display_names", {}).get("ru"),
                        "v2_en": x.get("display_names", {}).get("en"),
                        "v2_label": x.get("label_ru"), "origin_model": x.get("origin_model"),
                        "profile": x.get("profile_id"), "family": x.get("family_id"),
                        "province": x.get("region_id"), "zone": x.get("province_zone"),
                        "origin_status": x.get("origin_status"),
                        "semantic_ids": " ".join(x.get("semantic_ids") or []),
                        "derived_from": x.get("derived_from_feature_id")})  # fmt: skip
        print(
            name, "objects", len(ctx), "v2 median s", round(V["timing_s"]["median"], 2), flush=True
        )
    env = {"python": sys.version.split()[0], "platform": platform.platform(),
           "processor": platform.processor() or platform.machine()}  # fmt: skip
    (out / "census.json").write_text(json.dumps({"environment": env, "worlds": res},
                                                ensure_ascii=False, indent=1, default=str),
                                     encoding="utf-8")  # fmt: skip
    keys = sorted({k for r in rows for k in r})
    with open(out / "census.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)
    with open(out / "catalogue.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(cat[0]) if cat else ["world"])
        wr.writeheader()
        wr.writerows(cat)


if __name__ == "__main__":
    main(sys.argv[1:])
