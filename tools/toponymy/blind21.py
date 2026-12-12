"""Blind review sets of the Toponymy 2.1 style packs (TZ 2.1 §9.4, G08).

Usage::

    python tools/toponymy/blind21.py STUDY_DIR [STUDY_DIR ...] --out-md REVIEW.md
        --out-key KEY.json [--per-set 25] [--seed blind21]

Each pure pack and the mixed pack give one set of ``--per-set`` full names (RU and EN) drawn
from independent names of several worlds and types. The sets are shuffled and labelled
«Набор A…H»; which pack a set came from is written only to the key file. The owner's
rating is not part of the run: the review sheet carries «не проверено».
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

TYPES_ORDER = ("continent", "ocean", "sea", "mountain_system", "region", "river", "lake",
               "island", "desert", "glacier", "tributary", "archipelago")  # fmt: skip


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("studies", nargs="+")
    ap.add_argument("--out-md", required=True)
    ap.add_argument("--out-key", required=True)
    ap.add_argument("--per-set", type=int, default=25)
    ap.add_argument("--seed", default="blind21")
    a = ap.parse_args(argv)
    pool = defaultdict(list)
    for d in a.studies:
        with (Path(d) / "catalogue.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                st = r["strategy"]
                if not st.startswith("v2.1:") or r["representation_of"] or r["derived_from"]:
                    continue
                pool[st.split(":", 1)[1]].append(r)
    rnd = random.Random(int(hashlib.sha256(a.seed.encode()).hexdigest()[:16], 16))
    sets = []
    for pack in sorted(pool):
        rows = pool[pack]
        by_type = defaultdict(list)
        for r in rows:
            by_type[r["type"]].append(r)
        pick, seen = [], set()
        # round-robin over types so a set is not 20 rivers
        types = [t for t in TYPES_ORDER if by_type.get(t)]
        for t in types:
            rnd.shuffle(by_type[t])
        i = 0
        while len(pick) < a.per_set and any(by_type[t] for t in types):
            t = types[i % len(types)]
            i += 1
            while by_type[t]:
                r = by_type[t].pop()
                if r["ru"] not in seen:
                    seen.add(r["ru"])
                    pick.append(r)
                    break
        rnd.shuffle(pick)
        sets.append((pack, pick))
    rnd.shuffle(sets)
    labels = "ABCDEFGHIJ"
    key = {}
    lines = [
        "# Toponymy 2.1 — слепая оценка стилей",
        "",
        "Наборы по одному пакету стиля, порядок и буквы случайные. Ключ (какой набор из какого",
        "пакета) лежит в отдельном файле `TOPONYMY_2_1_BLIND_REVIEW_KEY.json`; откройте его только",
        "после оценки.",
        "",
        "Для каждого набора оцените по шкале 1–5: благозвучие, цельность (звучит как один",
        "язык/мир), читаемость, и угадайте стиль (реалистичный, классическое фэнтези, эльфийский,",
        "дворфский, орочий, смешанный, древний мифологический, тёмное фэнтези).",
        "",
        "**Оценка владельца: не проверено.**",
        "",
    ]
    for lab, (pack, pick) in zip(labels, sets, strict=False):
        key[f"Набор {lab}"] = pack
        lines += [f"## Набор {lab}", "", "| # | Русский | English |", "|---|---|---|"]
        for j, r in enumerate(pick, 1):
            lines.append(f"| {j} | {r['ru']} | {r['en']} |")
        lines += ["", "Благозвучие: _ / 5 · Цельность: _ / 5 · Читаемость: _ / 5 · Стиль: ____", ""]
    Path(a.out_md).write_text("\n".join(lines), "utf-8")
    Path(a.out_key).write_text(json.dumps(key, ensure_ascii=False, indent=1), "utf-8")
    print(f"{len(sets)} sets, {sum(len(p) for _, p in sets)} names")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
