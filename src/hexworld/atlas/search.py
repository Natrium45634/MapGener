"""Search, property filters and comparison (ATL-08).

The name index is built once per atlas (normalised tokens of names, aliases, IDs and kind
words); a query never scans the hex grid. Exact matches rank before prefixes, prefixes before
substrings and substrings before fuzzy matches; ties are broken by named-first, larger area,
then the stable feature id. Cyrillic and Latin are normalised (case, ё -> е) and a Latin query
is also tried in its Cyrillic transliteration (names are stored in both scripts). Property
filters use the metric records: a missing value is excluded unless ``include_unknown`` is set
(never treated as zero).
"""

from __future__ import annotations

import bisect
import difflib
import re

from . import metrics as M
from .build import KIND_RU

_PUNCT = re.compile(r"[^\w\s-]+", re.UNICODE)

KIND_WORDS = {
    "материк": ("continent",),
    "континент": ("continent",),
    "остров": ("island",),
    "архипелаг": ("archipelago",),
    "река": ("river",),
    "р": ("river",),
    "бассейн": ("basin",),
    "водосбор": ("basin",),
    "озеро": ("lake",),
    "оз": ("lake",),
    "море": ("sea",),
    "океан": ("ocean",),
    "горы": ("mountain_system", "gm_g1", "gm_g2"),
    "ледник": ("glacier",),
    "вулкан": ("volcano",),
    "равнина": ("gm_g1", "gm_g2", "gm_g3"),
    "плато": ("gm_g1", "gm_g2", "gm_g3"),
}


def norm(s: str) -> str:
    s = str(s or "").casefold().replace("ё", "е")
    s = _PUNCT.sub(" ", s)
    return " ".join(s.split())


def _to_cyr(q: str) -> str | None:
    if not re.search(r"[a-z]", q) or re.search(r"[а-я]", q):
        return None
    try:
        from ..names import ru

        return norm(ru(q))
    except Exception:  # noqa: BLE001
        return None


class SearchIndex:
    def __init__(self, atlas):
        self.atlas = atlas
        self.texts = []  # per feature: list of normalised strings (name, aliases, id)
        tok = []
        for f in atlas.features:
            strings = [norm(f.name)] + [norm(a) for a in f.aliases if a] + [f.fid.casefold()]
            if f.source.get("id") is not None:
                strings.append(str(f.source["id"]).casefold())
            self.texts.append(strings)
            for s in strings[:-1]:
                for t in s.split():
                    tok.append((t, f.idx))
        tok.sort()
        self.tokens = [t for t, _ in tok]
        self.tok_idx = [i for _, i in tok]
        self.vocab = sorted(set(self.tokens))
        # substrings: one text with every feature's strings, searched with str.find
        # (C speed) and mapped back to the feature by its start offset
        parts, self.starts, pos = [], [], 0
        for strings in self.texts:
            self.starts.append(pos)
            chunk = "\x00".join(strings) + "\x01"
            parts.append(chunk)
            pos += len(chunk)
        self.blob = "".join(parts)
        # fuzzy candidates by first letter (a typo rarely hits the first letter)
        self.by_first: dict = {}
        for v in self.vocab:
            self.by_first.setdefault(v[:1], []).append(v)
        self.rank = [(0 if f.named else 1, -(f.area() or 0.0), f.fid) for f in atlas.features]

    def prefix(self, t: str) -> set:
        lo = bisect.bisect_left(self.tokens, t)
        hi = bisect.bisect_left(self.tokens, t + "￿")
        return set(self.tok_idx[lo:hi])

    def score(self, q: str) -> dict:
        """{feature index: score} for one normalised query."""
        out: dict = {}
        if not q:
            return out
        qt = q.split()
        # token prefixes: every query token must prefix some name token
        cand = None
        for t in qt:
            s = self.prefix(t)
            cand = s if cand is None else cand & s
        for i in cand or ():
            strings = self.texts[i]
            if q in (strings[0],):
                sc = 100
            elif q in strings[1:]:
                sc = 95
            elif strings[0].startswith(q):
                sc = 80
            else:
                sc = 70
            out[i] = max(out.get(i, 0), sc)
        # ids and substrings (one pass over the joined text, no Python loop per feature)
        start = self.blob.find(q)
        while start >= 0:
            i = bisect.bisect_right(self.starts, start) - 1
            if i not in out:
                strings = self.texts[i]
                exact = q == strings[-1] or q == (strings[-2] if len(strings) > 1 else None)
                out[i] = 100 if exact else 50
            nxt = self.starts[i + 1] if i + 1 < len(self.starts) else len(self.blob)
            start = self.blob.find(q, nxt)
        # fuzzy: close vocabulary tokens (typos), only when nothing better was found
        if not out:
            for t in qt:
                pool = [v for v in self.by_first.get(t[:1], ()) if abs(len(v) - len(t)) <= 2]
                for v in difflib.get_close_matches(t, pool, n=8, cutoff=0.78):
                    for i in self.prefix(v):
                        out[i] = max(out.get(i, 0), 30)
        return out


def _index(atlas) -> SearchIndex:
    if atlas._search is None:
        atlas._search = SearchIndex(atlas)
    return atlas._search


def _metric_value(f, mid):
    if "." in mid:
        base, key = mid.split(".", 1)
        m = f.metrics.get(base)
        return None if m is None else m.get(key)
    m = f.metrics.get(mid)
    return None if m is None else m.get("value")


def _passes(f, flt, include_unknown) -> tuple[bool, dict]:
    """``flt``: list of (metric_id, op, value) combined with AND; returns the matched values."""
    got = {}
    for mid, op, val in flt:
        v = _metric_value(f, mid)
        if isinstance(v, list) or v is None or isinstance(v, str):
            if include_unknown:
                got[mid] = None
                continue
            return False, got
        ok = {
            ">=": v >= val,
            "<=": v <= val,
            ">": v > val,
            "<": v < val,
            "==": v == val,
        }.get(op)
        if ok is None:
            raise ValueError(f"unknown operator {op!r}")
        if not ok:
            return False, got
        got[mid] = v
    return True, got


def search(atlas, query: str = "", kinds=None, filters=(), include_unknown: bool = False,
           page: int = 0, page_size: int = 50, parent=None) -> dict:  # fmt: skip
    """Paginated, deterministic search. ``filters``: (metric_id, op, value) with AND; the
    matched metric values are returned with every hit."""
    idx = _index(atlas)
    q = norm(query)
    kinds = set(kinds or ())
    # a kind word in the query narrows the kinds (``река Севанва``)
    if q:
        words = q.split()
        if words[0] in KIND_WORDS and len(words) > 1:
            kinds |= set(KIND_WORDS[words[0]])
            q = " ".join(words[1:])
    if q:
        scores = idx.score(q)
        alt = _to_cyr(q)
        if alt and alt != q:
            for i, s in idx.score(alt).items():
                scores[i] = max(scores.get(i, 0), s)
    else:
        scores = {f.idx: 1 for f in atlas.features}
    direct = atlas.by_fid.get(str(query).strip()) if query else None
    if direct is not None:  # an exact feature id (``hydro:river-…``) always ranks first
        scores[direct.idx] = 100
    par = atlas.get(parent) if parent is not None else None
    hits = []
    for i, sc in scores.items():
        f = atlas.features[i]
        if kinds and f.kind not in kinds:
            continue
        if par is not None and not _inside(atlas, f, par):
            continue
        ok, got = _passes(f, filters, include_unknown)
        if not ok:
            continue
        hits.append((-sc, idx.rank[i], i, got))
    hits.sort()
    total = len(hits)
    lo = max(0, page) * page_size
    rows = []
    for neg, _r, i, got in hits[lo : lo + page_size]:
        f = atlas.features[i]
        rows.append({
            "feature_id": f.fid,
            "name": f.name,
            "kind": f.kind,
            "kind_ru": KIND_RU.get(f.kind, f.kind),
            "score": -neg,
            "context": _context_line(atlas, f),
            "area_km2": f.area(),
            "matched": got,
        })  # fmt: skip
    return {"query": query, "total": total, "page": page, "page_size": page_size,
            "results": rows, "include_unknown": include_unknown,
            "filters": [list(x) for x in filters]}  # fmt: skip


def _inside(atlas, f, par) -> bool:
    p = f.parent
    while p is not None:
        if p == par.idx:
            return True
        p = atlas.features[p].parent
    if f.info.get("landmass") == par.idx:
        return True
    return any(r["b"] == par.idx for r in atlas.relations_of(f.idx, "located_in", "out"))


def _context_line(atlas, f) -> str:
    parts = []
    if f.anchor is not None:
        lm = atlas.at(f.anchor[0], f.anchor[1], "landmass")
        if lm is not None and lm.idx != f.idx:
            parts.append(lm.name)
        elif lm is None and f.kind not in ("ocean", "sea", "marine_unit"):
            s = atlas.at(f.anchor[0], f.anchor[1], "sea")
            if s is not None and s.idx != f.idx:
                parts.append(s.name)
    a = f.area()
    if a:
        parts.append(f"{a:,.0f} км²".replace(",", " "))
    ln = (f.metrics.get("length_km") or {}).get("value")
    if ln:
        parts.append(f"{ln:,.0f} км".replace(",", " "))
    parts.append(f.fid)
    return " · ".join(parts)


# -- comparison (ATL-08 §8.3) --------------------------------------------------------------
COMPARE_METRICS = (
    "dry_land_area_km2",
    "inland_water_area_km2",
    "ocean_area_km2",
    "elevation_m",
    "water_depth_m",
    "temperature_c",
    "precip_mm_yr",
    "aridity_index",
    "runoff_mm_yr",
    "soil_fertility",
    "soil_fertility_ge_0_6_share",
    "soc_stock_mt",
    "biome_composition",
    "diversity_h",
    "length_km",
    "discharge_m3s",
    "catchment_area_km2",
)
#: extensive quantities that also get a density per km² of the feature
EXTENSIVE = {"soc_stock_mt": "Mt C/km2", "precip_volume_km3_yr": "km3/yr/km2"}


def compare(atlas, keys, metrics=None) -> dict:
    """2-4 features side by side: the same definition and unit per row; absolute and per-area
    values separately; warnings for incompatible kinds / domains / coverage."""
    feats = [atlas.get(k) for k in keys]
    if any(f is None for f in feats):
        raise KeyError([k for k, f in zip(keys, feats, strict=True) if f is None])
    if not 2 <= len(feats) <= 4:
        raise ValueError("сравнение: от 2 до 4 объектов")
    mids = list(metrics or COMPARE_METRICS)
    rows, warn = [], []
    geoms = {f.geometry for f in feats}
    if len(geoms) > 1:
        warn.append("разные типы геометрии: площадные показатели несопоставимы с линейными")
    doms = {f.scheme for f in feats}
    if len(doms) > 1:
        warn.append("объекты из разных схем районирования: границы и домены различаются")
    for mid in mids:
        vals = [f.metrics.get(mid) for f in feats]
        if all(v is None for v in vals):
            continue
        units = {v.get("unit") for v in vals if v is not None}
        if len(units) > 1:
            warn.append(f"{mid}: разные единицы {sorted(units)} — сравнение отключено")
            continue
        unit = units.pop() if units else ""
        cat = M.CATALOG_BY_ID.get(mid, {})
        cells = []
        for v in vals:
            if v is None:
                cells.append({"value": None, "status": "not_applicable"})
            else:
                c = {"value": v.get("value"), "status": v.get("status"),
                     "coverage": v.get("coverage")}  # fmt: skip
                if mid == "biome_composition":
                    c["value"] = v.get("dominant")
                    c["share"] = v.get("value")
                if mid == "diversity_h":
                    c["effective_count"] = v.get("effective_count")
                cells.append(c)
        covs = [c.get("coverage") for c in cells if c.get("coverage") is not None]
        if covs and max(covs) - min(covs) > 0.2:
            warn.append(f"{mid}: покрытие данными различается ({min(covs):.0%}–{max(covs):.0%})")
        rows.append({"metric_id": mid, "label": cat.get("label_ru", mid), "unit": unit,
                     "values": cells})  # fmt: skip
        if mid in EXTENSIVE:
            dens = []
            for f, v in zip(feats, vals, strict=True):
                a = (f.metrics.get("area_km2") or {}).get("value")
                x = None if v is None else v.get("value")
                dens.append({"value": (x / a) if (x is not None and a) else None,
                             "status": "estimated"})  # fmt: skip
            rows.append({"metric_id": mid + "_per_km2", "label": cat.get("label_ru", mid)
                         + " на км²", "unit": EXTENSIVE[mid], "values": dens})  # fmt: skip
    return {"features": [{"feature_id": f.fid, "name": f.name, "kind": f.kind} for f in feats],
            "rows": rows, "warnings": sorted(set(warn)),
            "note": "абсолютные и удельные величины — отдельными строками; рентабельность "
                    "добычи не оценивается"}  # fmt: skip
