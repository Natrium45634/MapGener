"""Stage 0 diagnostics of Toponymy 2.1 (TZ 2.1 §14): causes of the Audit-5 findings.

Usage::

    python tools/toponymy/diag21.py OUT_DIR WORLD_DIR [WORLD_DIR ...] [--config JSON]

Per world it names the objects with the given v2 configuration (preview, nothing saved)
and reports:

* EN/RU collisions of full names, with the spatial relation of the objects (cells of the
  atlas schemes ``g1``/``g2``/``mountain``): ``same_area`` (Jaccard >= 0.9), ``nested``,
  ``overlap``, ``disjoint`` and whether the atlas has a ``parent_of`` link;
* every verified meaning with its evidence (``ash`` and the other physical meanings);
* the independent-name counts under both filters (no ``derived_from`` / with an invented
  proper name), tributary models, two-letter hydronyms, generic EN heads of regions and
  tautologies of an adjective and the type term.

Writes ``diag21.json`` and ``diag21_collisions.csv``."""

from __future__ import annotations

import csv
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))

import numpy as np  # noqa: E402

from hexworld.atlas.build import build_atlas  # noqa: E402
from hexworld.io import load_project  # noqa: E402
from hexworld.toponymy import v2  # noqa: E402
from hexworld.toponymy.v2.quality import loose  # noqa: E402

#: an adjective meaning and the type terms it repeats («Низкая низменность», «Low Lowland»)
# a meaning repeated by the type term («Ледниковый ледник»); the EN marker is the type
# term, not the bare adjective: «Ice Mountains» is no tautology (it was counted before 2.1.1)
TAUTOLOGY = {"low": ("низменность", "lowland"), "high": ("возвышенность", "нагорье", "upland"),
             "mountain": ("горы", "mountains"),
             "ice": ("ледник", "ледниковое", "glacier", "ice sheet"),
             "sand": ("пустыня",), "dry": ("пустыня",)}  # fmt: skip


def cells_of(atlas) -> dict:
    out: dict = defaultdict(set)
    for s in ("g1", "g2", "mountain"):
        lab = atlas.schemes.get(s)
        if lab is None:
            continue
        lab = np.asarray(lab).ravel()
        for i in np.unique(lab):
            if i >= 0:
                out[int(i)] = set(np.flatnonzero(lab == i).tolist())
    return out


def relation(a: set, b: set) -> tuple[str, float]:
    if not a or not b:
        return "no_cells", 0.0
    inter = len(a & b)
    j = inter / len(a | b)
    if j >= 0.9:
        return "same_area", j
    if inter >= 0.9 * min(len(a), len(b)):
        return "nested", j
    if inter:
        return "overlap", j
    return "disjoint", 0.0


def world(path: str, cfg: dict) -> tuple[dict, list]:
    p = load_project(path)
    atlas = build_atlas(p)
    r = v2.generate(p, cfg, atlas=atlas, preview=True)
    return analyse(Path(path).name, atlas, r["registry"]["records"])


def analyse(name: str, atlas, recs: dict) -> tuple[dict, list]:
    """Collision, relation, evidence and length metrics of one naming run."""
    feats = atlas.features
    by_fid = {f.fid: f for f in feats}
    parent = {(r["a"], r["b"]) for r in atlas.relations if r["rel"] == "parent_of"}
    cells = cells_of(atlas)
    rows = []
    out: dict = {"world": name, "records": len(recs)}
    for lang, fld in (("ru", lambda x: x["display_names"]["ru"]),
                      ("en", lambda x: x["display_names"]["en"]),
                      ("label_ru", lambda x: x.get("label_ru") or "")):  # fmt: skip
        groups: dict = defaultdict(list)
        for fid, x in recs.items():
            groups[loose(fld(x))].append(fid)
        n_extra = 0
        n_rep = 0
        for k, fids in sorted(groups.items()):
            if len(fids) < 2 or not k:
                continue
            reps_k = sum(1 for f in fids if recs[f].get("representation_of") in fids)
            n_rep += reps_k
            n_extra += len(fids) - 1 - reps_k
            for i in range(len(fids)):
                for j in range(i + 1, len(fids)):
                    a, b = fids[i], fids[j]
                    fa, fb = by_fid.get(a), by_fid.get(b)
                    rel, jac = ("no_atlas_feature", 0.0)
                    linked = False
                    if fa is not None and fb is not None:
                        rel, jac = relation(cells.get(fa.idx, set()), cells.get(fb.idx, set()))
                        linked = (fa.idx, fb.idx) in parent or (fb.idx, fa.idx) in parent
                    rep = (
                        recs[a].get("representation_of") == b
                        or recs[b].get("representation_of") == a
                    )
                    rows.append({"world": name, "field": lang, "key": k, "a": a, "b": b,
                                 "representation": rep,
                                 "a_type": recs[a]["feature_type"],
                                 "b_type": recs[b]["feature_type"],
                                 "a_kind": fa.kind if fa else None,
                                 "b_kind": fb.kind if fb else None,
                                 "a_ru": recs[a]["display_names"]["ru"],
                                 "b_ru": recs[b]["display_names"]["ru"],
                                 "a_en": recs[a]["display_names"]["en"],
                                 "b_en": recs[b]["display_names"]["en"],
                                 "spatial": rel, "jaccard": round(jac, 3),
                                 "parent_of": linked})  # fmt: skip
        out[f"collisions_{lang}_extra"] = n_extra  # different objects, one name
        out[f"representations_{lang}"] = n_rep  # one object on two layers (explicit alias)
    # same-area representations among all geomorph/mountain objects (not only colliding)
    reps = Counter()
    gm = [f for f in feats if f.kind in ("gm_g1", "gm_g2", "mountain_system") and f.fid in recs]
    for i in range(len(gm)):
        for j in range(i + 1, len(gm)):
            rel, _ = relation(cells.get(gm[i].idx, set()), cells.get(gm[j].idx, set()))
            if rel in ("same_area", "nested"):
                reps[f"{gm[i].kind}~{gm[j].kind}:{rel}"] += 1
    out["geomorph_pairs"] = dict(reps)
    # verified meanings and their evidence
    ver = []
    for fid, x in sorted(recs.items()):
        if x.get("origin_status") != "verified_feature":
            continue
        for sid in x.get("semantic_ids") or []:
            evs = [e for e in x.get("evidence") or [] if isinstance(e, dict)]
            ver.append({"feature_id": fid, "type": x["feature_type"], "semantic": sid,
                        "ru": x["display_names"]["ru"],
                        "evidence": [{k: e.get(k) for k in ("predicate", "field", "value", "rule")}
                                     for e in evs],
                        "area_km2": None})  # fmt: skip
    out["verified"] = ver
    out["verified_by_semantic"] = dict(Counter((v["semantic"], v["type"]) for v in ver)
                                       .most_common())  # fmt: skip
    out["verified_by_semantic"] = {f"{k[0]}|{k[1]}": n for k, n in out["verified_by_semantic"]
                                   .items()}  # fmt: skip
    # independent counts under both filters
    # representations (one physical object on two geomorph levels) are not names of their own
    recs = {f: x for f, x in recs.items() if x.get("source") != "representation"}
    out["records_without_representations"] = len(recs)
    indep = [x for x in recs.values() if not x.get("derived_from_feature_id")]
    phrases = [x for x in indep if not x.get("words") and x.get("phrase_ru")]
    adj_only = [x for x in indep if not x.get("words") and not x.get("phrase_ru")]
    out["independent_no_derived_from"] = len(indep)
    out["independent_pure_phrase"] = len(phrases)
    out["independent_adjective_name"] = len(adj_only)
    out["independent_with_proper"] = len(indep) - len(phrases)
    out["basins"] = sum(1 for x in recs.values() if x["feature_type"] == "basin")
    out["derived_non_basin"] = sum(1 for x in recs.values() if x.get("derived_from_feature_id")
                                   and x["feature_type"] != "basin")  # fmt: skip
    # tributaries
    tr = [x for x in recs.values() if x["feature_type"] == "tributary"]
    out["tributaries"] = len(tr)
    out["tributaries_by_model"] = dict(Counter(x.get("origin_model") for x in tr))
    out["tributaries_maly"] = sum(1 for x in tr if str(x["display_names"]["ru"]).split()[1:2]
                                  and x["display_names"]["ru"].split()[1] in
                                  ("Малый", "Малая", "Малое"))  # fmt: skip
    # short hydronyms (two letters of the invented proper name)
    hyd = [x for x in recs.values() if x["feature_type"] in ("river", "tributary")
           and x.get("words") and not x.get("derived_from_feature_id")]  # fmt: skip
    out["hydronyms_independent"] = len(hyd)
    out["hydronyms_two_letters"] = sum(1 for x in hyd if len(loose(x["proper_ru"] or "")) <= 2)
    # generic EN heads of regions and tautologies
    # «Land» is the dictionary head of a MIXED relief region (край), not a generic fallback
    generic_heads = ("Region", "District")
    out["region_generic_en"] = [
        x["display_names"]["ru"] + " | " + x["display_names"]["en"]
        for x in recs.values()
        if x["feature_type"] == "region"
        and x["display_names"]["en"].split()[-1:]
        and x["display_names"]["en"].split()[-1] in generic_heads
    ]
    taut = []
    for x in recs.values():
        low = x["display_names"]["ru"].lower() + " " + x["display_names"]["en"].lower()
        for sid in x.get("semantic_ids") or []:
            if any(t in low for t in TAUTOLOGY.get(sid, ())):
                if x.get("origin_model") in ("translated_descriptor", "mixed_descriptor"):
                    taut.append(x["display_names"]["ru"] + " | " + x["display_names"]["en"])
    out["tautologies"] = taut
    return out, rows


def main(argv):
    out = Path(argv[0])
    cfg = {}
    if "--config" in argv:
        cfg = json.loads(argv[argv.index("--config") + 1])
        argv = argv[: argv.index("--config")] + argv[argv.index("--config") + 2 :]
    out.mkdir(parents=True, exist_ok=True)
    res, rows = [], []
    for w in argv[1:]:
        o, rr = world(w, cfg)
        res.append(o)
        rows += rr
        print(o["world"], "ru", o["collisions_ru_extra"], "en", o["collisions_en_extra"],
              "verified", len(o["verified"]), flush=True)  # fmt: skip
    (out / "diag21.json").write_text(json.dumps(res, ensure_ascii=False, indent=1, default=str),
                                     encoding="utf-8")  # fmt: skip
    with open(out / "diag21_collisions.csv", "w", newline="", encoding="utf-8") as f:
        keys = list(rows[0]) if rows else ["world"]
        wr = csv.DictWriter(f, keys)
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1:])
