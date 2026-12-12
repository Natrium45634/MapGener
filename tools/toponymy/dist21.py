"""Distinguishability of the Toponymy 2.1 style packs (TZ 2.1 §9.2, §9.4).

Usage::

    python tools/toponymy/dist21.py STUDY_DIR [STUDY_DIR ...] --out OUT.json

Reads ``catalogue.csv`` written by ``study21.py`` and measures, on the proper names only
(geographic terms are not part of ``proper_ru``):

* Jensen-Shannon distances between the pure packs on character 2-3-gram distributions,
  and between the families inside one pack (they must be closer than the packs);
* a multinomial naive Bayes classifier on character 2-3-grams, trained and tested
  leave-one-world-out (a world's names are never in its own training set); per-class F1,
  macro-F1 and the confusion matrix; the chance level is 1/K;
* the mixed pack per component: its names are classified by the classifier trained on
  the pure packs and compared with the component that named them;
* symbolic share and the median syllable count of large objects against the §9.2 table.

Only independent native names count: not derived, not symbolic, not a representation,
one sample per distinct name per world and pack.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

PURE = ("realistic", "fantasy_classic", "elven", "dwarven", "orcish", "ancient_mythic",
        "dark_fantasy")  # fmt: skip
FANTASY3 = ("elven", "dwarven", "orcish")
LARGE = ("continent", "ocean", "sea", "mountain_system", "region", "river", "lake", "island")
# §9.2: symbolic share (min, max) and median syllables of large names (min, max)
TARGETS = {
    "realistic": ((0.0, 0.05), (2, 3)),
    "fantasy_classic": ((0.10, 0.20), (3, 4)),
    "elven": ((0.10, 0.20), (3, 4)),
    "dwarven": ((0.05, 0.15), (2, 3)),
    "orcish": ((0.05, 0.15), (2, 3)),
    "ancient_mythic": ((0.15, 0.25), (3, 4)),
    "dark_fantasy": ((0.15, 0.25), (2, 4)),
}
VOWELS = set("аеёиоуыэюяaeiouy")


def grams(name: str) -> Counter:
    s = f"^{name.lower().replace(' ', '_')}$"
    c = Counter()
    for n in (2, 3):
        for i in range(len(s) - n + 1):
            c[s[i : i + n]] += 1
    return c


def js(p: Counter, q: Counter) -> float:
    """Jensen-Shannon distance (sqrt of the divergence, log base 2; 0..1)."""
    sp, sq = sum(p.values()), sum(q.values())
    d = 0.0
    for k in set(p) | set(q):
        a, b = p.get(k, 0) / sp, q.get(k, 0) / sq
        m = (a + b) / 2
        if a:
            d += 0.5 * a * math.log2(a / m)
        if b:
            d += 0.5 * b * math.log2(b / m)
    return math.sqrt(max(d, 0.0))


def syllables(name: str) -> int:
    return sum(1 for ch in name.lower() if ch in VOWELS)


class NB:
    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def fit(self, xs, ys):
        self.classes = sorted(set(ys))
        self.cnt = {c: Counter() for c in self.classes}
        prior = Counter(ys)
        for x, y in zip(xs, ys, strict=True):
            self.cnt[y].update(grams(x))
        vocab = set().union(*self.cnt.values())
        self.v = len(vocab) + 1
        self.tot = {c: sum(self.cnt[c].values()) for c in self.classes}
        n = len(ys)
        self.lp = {c: math.log(prior[c] / n) for c in self.classes}
        return self

    def predict(self, x):
        g = grams(x)
        best, arg = -1e300, None
        for c in self.classes:
            den = math.log(self.tot[c] + self.alpha * self.v)
            s = self.lp[c] + sum(k * (math.log(self.cnt[c].get(t, 0) + self.alpha) - den)
                                 for t, k in g.items())  # fmt: skip
            if s > best:
                best, arg = s, c
        return arg


def f1_table(pairs, classes):
    conf = {a: Counter() for a in classes}
    for t, p in pairs:
        conf[t][p] += 1
    f1 = {}
    for c in classes:
        tp = conf[c][c]
        fp = sum(conf[o][c] for o in classes if o != c)
        fn = sum(conf[c].values()) - tp
        pr = tp / (tp + fp) if tp + fp else 0.0
        rc = tp / (tp + fn) if tp + fn else 0.0
        f1[c] = round(2 * pr * rc / (pr + rc), 4) if pr + rc else 0.0
    return f1, {a: dict(conf[a]) for a in classes}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("studies", nargs="+")
    ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    names = defaultdict(set)  # (pack, world) -> names
    fam = defaultdict(Counter)  # (pack, family) -> grams
    mixed = []  # (world, component, name)
    seen_mixed = set()
    sym = Counter()
    indep = Counter()
    syl = defaultdict(list)
    for d in a.studies:
        with (Path(d) / "catalogue.csv").open(encoding="utf-8") as f:
            for r in csv.DictReader(f):
                st = r["strategy"]
                if not st.startswith("v2.1:") or r["representation_of"] or r["derived_from"]:
                    continue
                pack = st.split(":", 1)[1]
                world = r["world"]
                indep[pack] += 1
                if r["origin_model"] == "symbolic_descriptor":
                    sym[pack] += 1
                    continue
                if r["origin_model"] == "translated_descriptor":
                    continue  # Russian words («Малая»): not part of the phonetic analysis
                nm = (r["proper_ru"] or "").strip()
                if not nm:
                    continue
                if r["type"] in LARGE:
                    syl[pack].append(syllables(nm))
                if pack == "fantasy_mixed":
                    if (world, nm) not in seen_mixed:
                        seen_mixed.add((world, nm))
                        mixed.append((world, r["style_id"], nm))
                    continue
                if nm not in names[(pack, world)]:
                    names[(pack, world)].add(nm)
                    fam[(pack, r["family_id"])].update(grams(nm))
    packs = [p for p in PURE if any(k[0] == p for k in names)]
    worlds = sorted({w for _, w in names})
    per_pack = {p: Counter() for p in packs}
    n_names = {}
    for p in packs:
        n_names[p] = sum(len(names[(p, w)]) for w in worlds)
        for w in worlds:
            for nm in names[(p, w)]:
                per_pack[p].update(grams(nm))
    between = {f"{p}|{q}": round(js(per_pack[p], per_pack[q]), 4)
               for i, p in enumerate(packs) for q in packs[i + 1 :]}  # fmt: skip
    # families against families: the same sample size on both sides of the comparison
    fs = sorted(k for k in fam if k[0] in packs and sum(fam[k].values()) >= 300)
    fd = {(x, y): js(fam[x], fam[y]) for i, x in enumerate(fs) for y in fs[i + 1 :]}
    within = {}
    for p in packs:
        win = [d for (x, y), d in fd.items() if x[0] == p and y[0] == p]
        acr = [d for (x, y), d in fd.items() if (x[0] == p) != (y[0] == p)]
        within[p] = {
            "families": sum(1 for f in fs if f[0] == p),
            "within_mean": round(statistics.mean(win), 4) if win else None,
            "across_mean": round(statistics.mean(acr), 4) if acr else None,
            "within_lt_across": bool(win and acr and statistics.mean(win) < statistics.mean(acr)),
        }
    # leave-one-world-out classifier
    pairs = []
    for w in worlds:
        xs, ys = [], []
        for p in packs:
            for w2 in worlds:
                if w2 != w:
                    xs += sorted(names[(p, w2)])
                    ys += [p] * len(names[(p, w2)])
        nb = NB().fit(xs, ys)
        for p in packs:
            for nm in sorted(names[(p, w)]):
                pairs.append((p, nb.predict(nm)))
    f1, conf = f1_table(pairs, packs)
    macro = round(statistics.mean(f1.values()), 4)
    # 3-class: elven / dwarven / orcish only
    pairs3 = []
    for w in worlds:
        xs, ys = [], []
        for p in FANTASY3:
            for w2 in worlds:
                if w2 != w:
                    xs += sorted(names[(p, w2)])
                    ys += [p] * len(names[(p, w2)])
        nb = NB().fit(xs, ys)
        for p in FANTASY3:
            for nm in sorted(names[(p, w)]):
                pairs3.append((p, nb.predict(nm)))
    f13, conf3 = f1_table(pairs3, list(FANTASY3))
    # mixed per component: classifier on the pure packs of the other worlds
    comp = Counter()
    comp_ok = Counter()
    mixed_conf = defaultdict(Counter)
    for w in worlds:
        xs, ys = [], []
        for p in ("fantasy_classic", *FANTASY3):
            for w2 in worlds:
                if w2 != w:
                    xs += sorted(names[(p, w2)])
                    ys += [p] * len(names[(p, w2)])
        if not xs:
            continue
        nb = NB().fit(xs, ys)
        for w2, c, nm in mixed:
            if w2 == w:
                pr = nb.predict(nm)
                comp[c] += 1
                comp_ok[c] += pr == c
                mixed_conf[c][pr] += 1
    style_targets = {}
    for p in PURE:
        if p not in indep:
            continue
        (s0, s1), (m0, m1) = TARGETS[p]
        share = sym[p] / indep[p]
        med = statistics.median(syl[p]) if syl[p] else None
        style_targets[p] = {
            "symbolic": sym[p], "independent": indep[p], "symbolic_share": round(share, 4),
            "symbolic_target": [s0, s1], "symbolic_ok": s0 <= share <= s1,
            "large_names": len(syl[p]), "large_syllables_median": med,
            "syllables_target": [m0, m1], "syllables_ok": med is not None and m0 <= med <= m1,
        }  # fmt: skip
    res = {
        "studies": a.studies,
        "worlds": worlds,
        "packs": packs,
        "native_names_per_pack": n_names,
        "native_names_ok": {p: n >= 200 for p, n in n_names.items()},
        "js_between_packs": between,
        "js_between_mean": round(statistics.mean(between.values()), 4) if between else None,
        "js_between_min": min(between.items(), key=lambda kv: kv[1]) if between else None,
        "js_families_within_vs_across": within,
        "classifier": {
            "method": "multinomial naive Bayes, char 2-3-grams, alpha 0.5, leave-one-world-out",
            "classes": len(packs),
            "chance": round(1 / len(packs), 4) if packs else None,
            "test_names": len(pairs),
            "f1": f1,
            "macro_f1": macro,
            "macro_f1_target": 0.50,
            "macro_f1_ok": macro >= 0.50,
            "f1_fantasy3_target": 0.70,
            "f1_fantasy3_ok_in_all_packs": all(f1.get(p, 0) >= 0.70 for p in FANTASY3),
            "confusion": conf,
        },
        "classifier_fantasy3": {
            "test_names": len(pairs3),
            "f1": f13,
            "macro_f1": round(statistics.mean(f13.values()), 4),
            "ok": all(v >= 0.70 for v in f13.values()),
            "confusion": conf3,
        },
        "mixed_components": {
            "names": sum(comp.values()),
            "per_component": {
                c: {
                    "names": comp[c],
                    "recognised": comp_ok[c],
                    "share": round(comp_ok[c] / comp[c], 4),
                }
                for c in comp
            },
            "confusion": {c: dict(v) for c, v in mixed_conf.items()},
        },  # fmt: skip
        "style_targets": style_targets,
    }
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=1), "utf-8")
    print(json.dumps({k: res[k] for k in ("native_names_per_pack", "js_between_mean",
                                          "js_between_min")}, ensure_ascii=False))  # fmt: skip
    print("F1", res["classifier"]["f1"], "macro", macro)
    print("F1-3", res["classifier_fantasy3"]["f1"])
    print("mixed", res["mixed_components"]["per_component"])
    for p, t in style_targets.items():
        print(p, t["symbolic_share"], t["symbolic_ok"], t["large_syllables_median"],
              t["syllables_ok"])  # fmt: skip
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
