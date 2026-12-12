"""Deliverable files of Toponymy 2.1 (TZ 2.1 §12.3) from ``study21.py`` runs.

Usage::

    python tools/toponymy/collect21.py OUT_DIR STUDY_DIR [STUDY_DIR ...]
        [--synthetic BENCH.json ...] [--distinguishability DIST.json]

Merges the study directories into ``TOPONYMY_2_1_CATALOGUE.csv`` / ``.jsonl``,
``TOPONYMY_2_1_QUALITY.json`` / ``.csv``, ``TOPONYMY_2_1_COLLISIONS.csv``,
``TOPONYMY_2_1_EVIDENCE.jsonl``, ``TOPONYMY_2_1_BENCHMARKS.json`` (real worlds plus the
synthetic runs, marked as such) and ``TOPONYMY_2_1_PHYSICS_HASHES.json``.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("studies", nargs="+")
    ap.add_argument("--synthetic", nargs="*", default=[])
    ap.add_argument("--distinguishability")
    a = ap.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    dirs = [Path(d) for d in a.studies]
    # catalogue
    header = None
    with (
        (out / "TOPONYMY_2_1_CATALOGUE.csv").open("w", newline="", encoding="utf-8") as fc,
        (out / "TOPONYMY_2_1_CATALOGUE.jsonl").open("w", encoding="utf-8") as fj,
    ):
        wr = csv.writer(fc)
        for d in dirs:
            with (d / "catalogue.csv").open(encoding="utf-8") as f:
                rd = csv.reader(f)
                h = next(rd)
                if header is None:
                    header = h
                    wr.writerow(h)
                for row in rd:
                    wr.writerow(row)
                    fj.write(json.dumps(dict(zip(h, row, strict=True)), ensure_ascii=False) + "\n")
    # quality
    quality = []
    for d in dirs:
        quality += json.loads((d / "quality.json").read_text("utf-8"))
    (out / "TOPONYMY_2_1_QUALITY.json").write_text(
        json.dumps({"runs": quality, "notes": NOTES}, ensure_ascii=False, indent=1, default=str),
        "utf-8",
    )
    keys = list(quality[0].keys())
    with (out / "TOPONYMY_2_1_QUALITY.csv").open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        for r in quality:
            wr.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, list | tuple | dict)
                         else v for k, v in r.items()})  # fmt: skip
    # collisions / evidence
    with (out / "TOPONYMY_2_1_COLLISIONS.csv").open("w", newline="", encoding="utf-8") as fo:
        first = True
        for d in dirs:
            lines = (d / "collisions.csv").read_text("utf-8").splitlines(keepends=True)
            fo.writelines(lines if first else lines[1:])
            first = False
    with (out / "TOPONYMY_2_1_EVIDENCE.jsonl").open("w", encoding="utf-8") as fo:
        for d in dirs:
            fo.write((d / "evidence.jsonl").read_text("utf-8"))
    # benchmarks and hashes
    bench = {"real_worlds": [], "synthetic": [], "environment": None}
    hashes = {}
    for d in dirs:
        b = json.loads((d / "benchmarks.json").read_text("utf-8"))
        bench["environment"] = b["environment"]
        bench["real_worlds"] += b["runs"]
        hashes.update(json.loads((d / "physics_hashes.json").read_text("utf-8")))
    for s in a.synthetic:
        for r in json.loads(Path(s).read_text("utf-8")):
            bench["synthetic"].append({"synthetic": True, "source": Path(s).name, **r})
    bench["g05_target"] = {"10k_s": 5, "100k_s": 30, "extra_memory_mib": [128, 256]}
    (out / "TOPONYMY_2_1_BENCHMARKS.json").write_text(json.dumps(bench, indent=1), "utf-8")
    (out / "TOPONYMY_2_1_PHYSICS_HASHES.json").write_text(
        json.dumps({"all_unchanged": all(v["unchanged"] for v in hashes.values()),
                    "worlds": hashes}, indent=1), "utf-8")  # fmt: skip
    if a.distinguishability:
        (out / "TOPONYMY_2_1_DISTINGUISHABILITY.json").write_text(
            Path(a.distinguishability).read_text("utf-8"), "utf-8"
        )
    print(f"{len(quality)} quality rows, {len(hashes)} worlds hashed")
    return 0


NOTES = {
    "records": "own records (representations excluded)",
    "independent": "own records without derived_from (denominator of shares)",
    "symbolic_share": "symbolic / independent",
    "large_syllables_median": "vowel tokens of the proper name; types continent, ocean, sea, "
    "mountain_system, region, river, lake, island; independent only",
    "collisions_*_extra": "extra occurrences of a normalised RU / EN / label among different "
    "objects that are not representations of one another",
    "hydronyms_two_letters": "independent hydronyms with a proper name of <= 2 letters",
    "verified_volcanic_on_water": "verified ash/volcano meanings on seas, oceans and lakes",
}


if __name__ == "__main__":
    raise SystemExit(main())
