"""Pooled TZ 2.1 §5/§6 metrics per study and strategy (TOPONYMY_2_1_SECTION5_6_METRICS.json).

    python tools/toponymy/agg21.py OUT.json STUDY_DIR [STUDY_DIR ...]

A study dir is the output of study21.py (catalogue.csv + quality.json). Lengths are counted
in Cyrillic letters of the proper name of independent, non-representation, non-basin records
(§5 soft ranges); the rest are sums of the per-world numerators and denominators. Global
diversity limits are taken only on worlds with >= 200 independent names (§5)."""

from __future__ import annotations

import collections
import csv
import json
import re
import sys

RANGE = {"continent": (5, 12), "ocean": (5, 12), "sea": (4, 10), "mountain_system": (5, 12),
         "river": (4, 9), "tributary": (2, 8), "lake": (3, 10), "island": (3, 10),
         "archipelago": (4, 12), "region": (4, 12), "glacier": (4, 12),
         "desert": (4, 12)}  # fmt: skip
LARGE = {"continent", "ocean", "sea", "mountain_system", "archipelago", "desert", "glacier"}
DERIVED = {"related_derivative", "directional_pair"}
SUMS = ("records", "independent", "hydronyms_independent", "hydronyms_two_letters",
        "tributaries", "tributaries_independent", "tributaries_maly", "derived_non_basin",
        "non_basin", "verified_ash", "verified_volcanic_on_water", "collisions_ru_extra",
        "collisions_en_extra", "collisions_label_ru_extra", "tautologies",
        "region_generic_en", "fallback")  # fmt: skip


def _ratio(a: collections.Counter, num: str, den: str):
    return round(a[num] / a[den], 3) if a[den] else None


def collect(dirs: list[str]) -> list[dict]:
    out: dict = {}
    for d in dirs:
        study = d.rstrip("/").split("/")[-1]
        for r in csv.DictReader(open(f"{d}/catalogue.csv", encoding="utf-8")):
            if r["strategy"] == "legacy" or r["type"] == "basin" or r["type"] not in RANGE:
                continue
            if r["derived_from"] or r["representation_of"] or r["origin_model"] in DERIVED:
                continue
            proper = r["proper_ru"].strip()
            if not proper:
                continue
            n = len(re.sub(r"[^А-Яа-яЁё]", "", proper))
            lo, hi = RANGE[r["type"]]
            a = out.setdefault((study, r["strategy"]), collections.Counter())
            a["len_n"] += 1
            a["len_in"] += lo <= n <= hi
            if r["type"] in LARGE:
                a["large_n"] += 1
                a["large_2"] += n <= 2
        for e in json.load(open(f"{d}/quality.json", encoding="utf-8")):
            if e["strategy"] == "legacy":
                continue
            a = out.setdefault((study, e["strategy"]), collections.Counter())
            for k in SUMS:
                a[k] += e.get(k) or 0
            a["worlds"] += 1
            if e["independent"] >= 200:
                a["n200_worlds"] += 1
                a["models_min"] = min(a.get("models_min", 99), e["models_active"])
                a["top_share_max"] = max(a.get("top_share_max", 0), e["model_top_share"])
                a["ending_max"] = max(a.get("ending_max", 0), e["ending3_top_share"])
    res = []
    for (study, st), a in out.items():
        coll = "/".join(str(a[k]) for k in ("collisions_ru_extra", "collisions_en_extra",
                                            "collisions_label_ru_extra"))  # fmt: skip
        res.append({
            "study": study, "strategy": st, "worlds": a["worlds"], "records": a["records"],
            "independent": a["independent"], "len_n": a["len_n"],
            "len_in_range": _ratio(a, "len_in", "len_n"),
            "hydro_two_letters": _ratio(a, "hydronyms_two_letters", "hydronyms_independent"),
            "large_two_letters": _ratio(a, "large_2", "large_n"),
            "derived_share": _ratio(a, "derived_non_basin", "non_basin"),
            "tributaries": a["tributaries"],
            "trib_independent": _ratio(a, "tributaries_independent", "tributaries"),
            "trib_maly": _ratio(a, "tributaries_maly", "tributaries"),
            "verified_ash": a["verified_ash"],
            "verified_volc_water": a["verified_volcanic_on_water"],
            "coll_ru_en_label": coll, "tautologies": a["tautologies"],
            "region_generic_en": a["region_generic_en"], "fallback": a["fallback"],
            "n200_worlds": a["n200_worlds"],
            "models_min_n200": a.get("models_min") if a["n200_worlds"] else None,
            "model_top_share_max_n200": a.get("top_share_max"),
            "ending3_max_n200": a.get("ending_max"),
        })  # fmt: skip
    return res


def main(argv: list[str]) -> None:
    res = collect(argv[1:])
    with open(argv[0], "w", encoding="utf-8") as fh:
        json.dump(res, fh, ensure_ascii=False, indent=1)
    for r in res:
        print(r)


if __name__ == "__main__":
    main(sys.argv[1:])
