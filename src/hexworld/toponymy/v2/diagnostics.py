"""Diagnostics of names (TZ §11.3, §16): the same metrics for legacy and v2 names.

Metrics are computed on proper names without generic terms, separately for independent and
derived names; groups below the sample size of a threshold are reported as
``insufficient_sample`` instead of a number that could be tuned."""

from __future__ import annotations

import math
import statistics
from collections import Counter

from .families import MODELS
from .quality import dl, loose, near, safe_text

#: origin models counted for independent names (relational ones are derived by definition)
INDEPENDENT_MODELS = [m for m, g in MODELS.items() if g != "relational"]
_VOW = set("аеёиоуыэюяaeiouy")
_GENERIC = {"материк", "остров", "море", "оз.", "озеро", "р.", "река", "океан", "горы",
            "пустыня", "ледник", "бассейн", "архипелаг", "у", "острова", "равнина",
            "низменность", "возвышенность", "плато", "нагорье", "предгорья", "котловина",
            "долина", "уступ", "край", "приморская", "возвышенная", "ледниковое", "горная",
            "система", "неопределённый", "район", "—", "неразделённый", "регион"}  # fmt: skip
MACRO = ("continent", "ocean", "sea", "island")


def syllables(word: str) -> int:
    w = word.lower()
    n, prev = 0, False
    for ch in w:
        v = ch in _VOW
        if v and not prev:
            n += 1
        prev = v
    return max(n, 1) if any(c.isalpha() for c in w) else 0


def legacy_proper(name: str) -> str:
    words = [w for w in str(name).replace(",", " ").split() if w.lower() not in _GENERIC]
    return " ".join(words)


def _evidence_ok(r):
    return all(isinstance(e, dict) and e.get("rule") for e in r.get("evidence", []))


def _nsyl(proper):
    if not proper:
        return None
    return sum(syllables(w) for w in proper.replace("-", " ").split())


def rows_from_v2(records: dict) -> list:
    out = []
    for fid, r in sorted(records.items()):
        proper = r.get("proper_ru") or ""
        if not r.get("words") and r.get("phrase_ru") and not r.get("derived_from_feature_id"):
            proper = ""  # pure description: no invented proper name
        out.append({
            "feature_id": fid,
            "feature_type": r["feature_type"],
            "proper": proper,
            "full": r["display_names"]["ru"],
            "model": r.get("origin_model"),
            "profile": r.get("profile_id"),
            "zone": r.get("province_zone"),
            "province": r.get("province_index", -1),
            "derived": bool(r.get("derived_from_feature_id")),
            "fallback": int(r.get("fallback_level", 0)),
            "unresolved": bool(r.get("fallback_unresolved")),
            "nsyl": _nsyl(proper),
            "evidence_ok": _evidence_ok(r),
            "origin_status": r.get("origin_status"),
        })  # fmt: skip
    return out


def rows_from_legacy(contexts: list) -> list:
    out = []
    for c in sorted(contexts, key=lambda c: c["feature_id"]):
        full = c.get("legacy_name") or ""
        derived = c["feature_type"] in ("basin", "archipelago")
        proper = "" if derived else legacy_proper(full)
        out.append({
            "feature_id": c["feature_id"], "feature_type": c["feature_type"], "proper": proper,
            "full": full, "model": None, "profile": None, "zone": None, "province": -1,
            "derived": derived, "fallback": 0, "unresolved": False,
            "nsyl": sum(syllables(w) for w in proper.split()) if proper else None,
            "evidence_ok": True, "origin_status": None,
        })  # fmt: skip
    return out


def _share(counter: Counter, n: int):
    return (counter.most_common(1)[0][1] / n) if n and counter else 0.0


def metrics(rows: list, brute_limit: int = 6000) -> dict:
    """§16 metrics of a name set (rows of :func:`rows_from_v2` / :func:`rows_from_legacy`)."""
    n = len(rows)
    indep = [r for r in rows if not r["derived"]]
    named = [r for r in indep if r["proper"]]
    m: dict = {"objects": n, "independent": len(indep), "derived": n - len(indep),
               "independent_with_proper": len(named)}  # fmt: skip
    m["empty_or_invalid"] = sum(1 for r in rows if not r["full"] or not safe_text(r["full"]))
    fk = Counter(loose(r["full"]) for r in rows if r["full"])
    m["exact_full_collisions"] = sum(v - 1 for v in fk.values() if v > 1)
    pk = Counter(loose(r["proper"]) for r in named)
    m["exact_proper_collisions"] = sum(v - 1 for v in pk.values() if v > 1)
    # models (v2 only)
    mc = Counter(r["model"] for r in indep if r["model"])
    if mc:
        tot = sum(mc.values())
        m["models_active"] = len(mc)
        m["model_top"] = mc.most_common(1)[0][0]
        m["model_top_share"] = round(mc.most_common(1)[0][1] / tot, 4)
        h = -sum(v / tot * math.log2(v / tot) for v in mc.values())
        m["model_entropy_norm"] = round(h / math.log2(len(INDEPENDENT_MODELS)), 4)
        m["effective_models"] = round(2**h, 2)
        m["model_counts"] = dict(mc.most_common())
        m["sample_ok_models"] = tot >= 200
    keys = [loose(r["proper"].split()[-1]) for r in named]
    long_keys = [k for k in keys if len(k) >= 4]
    ends = Counter(k[-3:] for k in long_keys)
    m["ending3_top"] = ends.most_common(1)[0][0] if ends else None
    m["ending3_top_share"] = round(_share(ends, len(long_keys)), 4)
    m["ending3_unique"] = len(ends)
    starts = Counter(k[:3] for k in long_keys)
    m["start3_unique"] = len(starts)
    m["start3_top_share"] = round(_share(starts, len(long_keys)), 4)
    m["start2_unique"] = len(Counter(k[:2] for k in keys if len(k) >= 2))
    m["ending2_unique"] = len(Counter(k[-2:] for k in keys if len(k) >= 2))
    # near pairs among independent proper names (brute force: an independent check)
    pk_list = [(loose(r["proper"]), r) for r in named]
    risky = set()
    if len(pk_list) <= brute_limit:
        for i in range(len(pk_list)):
            a = pk_list[i][0]
            for j in range(i + 1, len(pk_list)):
                b = pk_list[j][0]
                if abs(len(a) - len(b)) > 2:
                    continue
                if a == b or near(a, b) or (
                    min(len(a), len(b)) < 5
                    and pk_list[i][1]["feature_type"] == pk_list[j][1]["feature_type"]
                    and pk_list[i][1]["province"] == pk_list[j][1]["province"] >= 0
                    and dl(a, b, 2) <= 1
                ):  # fmt: skip
                    risky.add(i)
                    risky.add(j)
        m["near_pair_objects_share"] = round(len(risky) / max(len(pk_list), 1), 4)
    else:
        m["near_pair_objects_share"] = "not_computed_large_sample"
    # lengths
    syl = Counter(min(r["nsyl"], 5) for r in named if r["nsyl"])
    m["syllable_bins"] = {str(k): v for k, v in sorted(syl.items())}
    m["syllable_bins_nonempty"] = len(syl)
    m["syllable_top_share"] = round(_share(syl, sum(syl.values())), 4)
    lens = [len(loose(r["proper"])) for r in named]
    m["median_length"] = statistics.median(lens) if lens else None
    # profile in province cores (local objects only)
    core = [r for r in indep if r["zone"] == "core" and r["feature_type"] not in MACRO]
    if core:
        by_prov = Counter((r["province"], r["profile"]) for r in core)
        prov_tot = Counter(r["province"] for r in core)
        prim = {}
        for (pv, pf), v in by_prov.items():
            if v > prim.get(pv, (0, None))[0]:
                prim[pv] = (v, pf)
        ok = [pv for pv, t in prov_tot.items() if t >= 10]
        if ok:
            m["core_primary_share"] = round(
                sum(prim[pv][0] for pv in ok) / sum(prov_tot[pv] for pv in ok), 4
            )
        else:
            m["core_primary_share"] = "insufficient_sample"
    m["fallback_share"] = round(sum(1 for r in rows if r["fallback"] > 0) / max(n, 1), 4)
    m["unresolved"] = sum(1 for r in rows if r["unresolved"])
    m["descriptor_share"] = round(
        sum(1 for r in indep if r["model"] and MODELS.get(r["model"]) == "descriptor")
        / max(len(indep), 1),
        4,
    )
    m["related_share"] = round(sum(1 for r in rows if r["derived"]) / max(n, 1), 4)
    m["evidence_records_ok"] = all(r["evidence_ok"] for r in rows)
    return m


THRESHOLDS = {
    "empty_or_invalid": ("==", 0),
    "exact_full_collisions": ("==", 0),
    "models_active": (">=", 8),
    "model_top_share": ("<=", 0.45),
    "model_entropy_norm": (">=", 0.60),
    "ending3_top_share": ("<=", 0.12),
    "near_pair_objects_share": ("<=", 0.02),
    "syllable_bins_nonempty": (">=", 3),
    "syllable_top_share": ("<=", 0.75),
    "core_primary_share": (">=", 0.75),
    "unresolved": ("==", 0),
    "fallback_share": ("<=", 0.01),
}


def verdict(m: dict) -> dict:
    """Pass/fail per §16 threshold, ``insufficient_sample`` below the stated sample sizes."""
    out = {}
    big = m.get("independent_with_proper", 0) >= 200
    for k, (op, thr) in THRESHOLDS.items():
        v = m.get(k)
        if v is None or isinstance(v, str):
            out[k] = v or "n/a"
            continue
        if k in ("models_active", "model_top_share", "model_entropy_norm", "ending3_top_share",
                 "syllable_bins_nonempty", "syllable_top_share") and not big:  # fmt: skip
            out[k] = f"insufficient_sample ({v})"
            continue
        ok = {"==": v == thr, ">=": v >= thr, "<=": v <= thr}[op]
        out[k] = ("pass" if ok else "FAIL") + f" ({v} {op} {thr})"
    return out
