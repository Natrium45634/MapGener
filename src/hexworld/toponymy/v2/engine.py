"""Toponymy Engine 2.0 (TZ §3, §11.2, §12): the naming run over a finished world.

``run(contexts, ...)`` names objects in a deterministic dependency order (type priority →
size → id), commits each name to the registry and updates the indexes. The physical world
is only read. A record keeps its stable ``name_id`` and never uses the name as a key."""

from __future__ import annotations

import hashlib
import json
import time
from collections import Counter, defaultdict

from . import render
from .data import load
from .evidence import Percentiles, check
from .families import MODELS, all_profiles
from .families import build as build_families
from .generator import Candidate, Job, model_weights, score
from .lexicon import Lexicon
from .phonology import is_vowel, lat, ru_word
from .provinces import choose_profile
from .quality import SimilarityIndex, blocked, dl, key, loose, safe_text
from .rng import ALGORITHM_VERSION, PRNG_VERSION, Rand, derive_name_seed

DEFAULTS = {
    "naming_engine": "legacy",
    "name_seed": None,
    "naming_mode": "regional_hybrid",
    "regionality": 0.65,
    "profile_diversity": 0.75,
    "structural_diversity": 0.75,
    "semantic_weight": 0.50,
    "related_name_weight": 0.35,
    "short_name_bias": 0.40,
    "archaic_layer": False,
    "borrowing": False,
    "exonyms": False,
    "synthetic_lore": False,
    "allow_remote_homonyms": False,
    "preserve_existing_names": True,
    "preserve_locked_names": True,
    "max_candidate_attempts": 32,
    "candidates_per_object": 10,
    "manual_profiles": {},
}
MODES = ("regional_hybrid", "global_mixed", "continental", "single_family", "manual")
_UNIT = ("regionality", "profile_diversity", "structural_diversity", "semantic_weight",
         "related_name_weight", "short_name_bias")  # fmt: skip
FALLBACK_ATTEMPTS = 8


#: Russian words that already name the type of a feature inside a display («Пепельный
#: океан», «Хребет Ошара», «Три острова»); the generic of the type always counts too.
_TERMS_RU = {
    "continent": ("материк",),
    "island": ("остров", "о."),
    "archipelago": ("архипелаг", "острова", "островов"),
    "ocean": ("океан",),
    "sea": ("море",),
    "lake": ("озеро", "оз."),
    "river": ("река", "р.", "реки"),
    "tributary": ("река", "р.", "реки"),
    "basin": ("бассейн",),
    "mountain_system": ("горы", "хребет", "нагорье", "горная система"),
    "desert": ("пустыня",),
    "region": ("край",),
    "glacier": ("ледник",),
}


class ConfigError(ValueError):
    pass


def normalise_config(cfg: dict | None) -> dict:
    """Defaults + validation (TZ §14, F09): unit sliders in [0, 1], known mode, bounded
    attempts; ``preserve_locked_names`` cannot be switched off by a plain run."""
    out = dict(DEFAULTS)
    for k, v in (cfg or {}).items():
        if k not in DEFAULTS:
            raise ConfigError(f"unknown naming setting {k!r}")
        out[k] = v
    if out["naming_engine"] not in ("legacy", "v2"):
        raise ConfigError("naming_engine must be 'legacy' or 'v2'")
    if out["naming_mode"] not in MODES:
        raise ConfigError(f"naming_mode must be one of {MODES}")
    for k in _UNIT:
        v = out[k]
        if not isinstance(v, int | float) or isinstance(v, bool) or not 0.0 <= float(v) <= 1.0:
            raise ConfigError(f"{k} must be a number in [0, 1]")
        out[k] = float(v)
    for k in ("max_candidate_attempts", "candidates_per_object"):
        v = out[k]
        if not isinstance(v, int) or isinstance(v, bool) or not 1 <= v <= 256:
            raise ConfigError(f"{k} must be an integer in [1, 256]")
    out["candidates_per_object"] = min(out["candidates_per_object"], out["max_candidate_attempts"])
    if out["name_seed"] is not None and not isinstance(out["name_seed"], str):
        raise ConfigError("name_seed must be a string or null")
    if not out["preserve_locked_names"]:
        raise ConfigError("preserve_locked_names=false is only allowed in an explicit, "
                          "confirmed operation (registry.unlock), not in a naming run")  # fmt: skip
    if out["borrowing"] or out["exonyms"] or out["synthetic_lore"] or out["archaic_layer"]:
        raise ConfigError("P2 extensions (archaic_layer, borrowing, exonyms, synthetic_lore) "
                          "are not implemented in this release")  # fmt: skip
    return out


def config_hash(cfg: dict) -> str:
    s = json.dumps({k: cfg[k] for k in sorted(cfg) if k != "naming_engine"}, sort_keys=True,
                   ensure_ascii=True, default=str)  # fmt: skip
    return hashlib.sha256(s.encode()).hexdigest()[:16]


class Engine:
    def __init__(self, contexts: list, world_seed: str, cfg: dict, provinces_fn=None,
                 occupied: dict | None = None):  # fmt: skip
        self.cfg = normalise_config(cfg)
        self.data = load()
        self.world_seed = world_seed
        self.seed = self.cfg["name_seed"] or derive_name_seed(world_seed)
        self.contexts = sorted(contexts, key=lambda c: c["stable_priority"])
        self.ctx_by_id = {c["feature_id"]: c for c in self.contexts}
        self.timings: dict = {}
        t = time.perf_counter()
        n_named = sum(1 for c in contexts if c["feature_type"] not in ("basin",))
        self.families = build_families(self.seed, n_named, self.cfg["naming_mode"],
                                       self.cfg["profile_diversity"])  # fmt: skip
        self.profiles = {p.id: p for p in all_profiles(self.families)}
        self.fam_by_id = {f.id: f for f in self.families}
        self.lexicons = {pid: Lexicon(self.seed, self.fam_by_id[p.family_id], p)
                         for pid, p in self.profiles.items()}  # fmt: skip
        self.timings["profiles_s"] = time.perf_counter() - t
        t = time.perf_counter()
        self.prov = None
        self.cell_of: dict = {}
        if provinces_fn is not None and self.cfg["naming_mode"] != "global_mixed":
            self.prov, self.cell_of = provinces_fn(
                [(p.id, p.family_id) for p in self.profiles.values()], self.seed, self.cfg
            )
        self.timings["provinces_s"] = time.perf_counter() - t
        self.pct = Percentiles(self.contexts)
        self.records: dict = {}
        self.occupied = occupied or {}  # feature_id -> preserved record (locked/manual/legacy)
        self.idx = SimilarityIndex()
        self.full_keys: dict = {}
        self.local: dict = defaultdict(list)
        self.model_counts: Counter = Counter()
        self.end_counts: Counter = Counter()
        self.pre_counts: Counter = Counter()
        self.n_indep = 0
        self.derived_count: Counter = Counter()
        self.related_n: Counter = Counter(
            c.get("anchor_feature") for c in self.contexts if c.get("anchor_feature")
        )
        self.log: list = []
        self.stats = Counter()
        self._ev_cache: dict = {}
        for fid, rec in self.occupied.items():
            self._index(fid, rec, preserved=True)

    # -- statistics used by the generator ---------------------------------------------------
    def model_share(self, m):
        if self.n_indep < 20:
            return None
        return self.model_counts[m] / self.n_indep

    def ending_key(self, c: Candidate):
        s = loose(c.proper_ru) if c.words and c.derived_from is None else ""
        return s[-3:] if len(s) >= 4 else None

    def ending_share(self, k):
        if not k or self.n_indep < 10:
            return 0.0
        return self.end_counts[k] / self.n_indep

    def dissimilarity(self, c: Candidate, job: Job) -> float:
        if not c.words or c.derived_from:
            return 1.0
        k = loose(c.proper_ru)
        if len(k) < 3 or self.n_indep < 10:
            return 1.0
        crowd = self.pre_counts[k[:3]] + self.end_counts[k[-3:]]
        return max(0.0, 1.0 - crowd / (0.06 * self.n_indep + 3.0))

    def max_derived(self, aid) -> int:
        return max(2, round(self.related_n.get(aid, 0) * 0.6))

    def evidence(self, ctx, pred):
        k = (ctx["feature_id"], pred)
        if k not in self._ev_cache:
            self._ev_cache[k] = check(pred, ctx, self.pct)
        return self._ev_cache[k]

    # -- display ---------------------------------------------------------------------------
    def display(self, c: Candidate, ctx: dict) -> dict:
        ft = ctx["feature_type"]
        g = self.data["generics"]["types"][ft]
        term = ctx.get("term")
        if c.phrase_ru is not None:
            full_ru = label_ru = render.cap(c.phrase_ru) if ft != "basin" else c.phrase_ru
            full_en = c.phrase_en or c.proper_en
            short = c.phrase_ru
        else:
            p = c.proper_ru
            if ft == "ocean":
                adj = render.adjective_ru(p, "m")
                label_ru = full_ru = f"{adj} океан" if adj else f"океан {p}"
            elif ft == "region":
                label_ru = full_ru = f"{render.cap(term or 'край')} {p}"
            elif ft in ("continent", "island"):
                label_ru = p
                full_ru = f"{g['ru']} {p}"
            else:
                full_ru = f"{g['ru']} {p}"
                label_ru = f"{g.get('short', g['ru'])} {p}"
            if ft == "region":
                full_en = f"{c.proper_en} {ctx.get('term_en', '')}".strip()
            elif c.parts.get("adjective_name"):
                full_en = c.proper_en
            else:
                full_en = render.full_en(c.proper_en, g)
            short = p
        full_ru, label_ru, full_en = self._with_term(ft, g, ctx, full_ru, label_ru, full_en)
        return {"ru": full_ru, "en": full_en, "label_ru": label_ru, "short": short}

    def _with_term(self, ft, g, ctx, full_ru, label_ru, full_en):
        """Every display carries a geographic term of the feature type, so a reader knows an
        ocean from a sea or a lake («Воды Рунгу» alone says nothing). A name that already has
        one keeps its form; otherwise the term goes before it: «река Малая Улая» (label
        «р. Малая Улая»), «материк Вералет»."""
        terms = set(_TERMS_RU.get(ft, ()))
        if ft == "region":
            terms.update(w for w in str(ctx.get("term") or "").split() if len(w) > 3)
        else:
            terms.add(g["ru"])
        if not terms:
            return full_ru, label_ru, full_en

        def has(text):
            words = [w.strip(",").lower() for w in text.replace("-", " ").split()]
            return any(t in words or (" " in t and t in text.lower()) for t in terms)

        head = (ctx.get("term") if ft == "region" else g["ru"]) or g["ru"]
        if not has(full_ru):
            full_ru = f"{head} {full_ru}"
            if ft == "region":
                full_ru = render.cap(full_ru)
        if not has(label_ru):
            short = g.get("short", head) if ft != "region" else render.cap(head)
            label_ru = f"{short} {label_ru}"
        en = g.get("en") or (ctx.get("term_en") if ft == "region" else "")
        if en and en.lower() not in full_en.lower():
            full_en = f"{en} {full_en}" if g.get("en_pos") == "before" else f"{full_en} {en}"
        return full_ru, label_ru, full_en

    # -- hard checks -----------------------------------------------------------------------
    def hard_reason(self, c: Candidate, ctx: dict, prov_idx: int) -> str | None:
        if c.words:
            for w in c.words:
                n = len(lat(w))
                if not w or n < 2 or n > 24:
                    return "length"
                if n == 2 and not (is_vowel(w[0]) and not is_vowel(w[-1])):
                    return "length"  # two letters only as vowel + consonant («Ур», «Эр»)
            if len(c.canonical) > 40:
                return "length"
        d = self.display(c, ctx)
        for s in (d["ru"], d["en"], c.proper_ru or "", c.canonical):
            if s and not safe_text(s):
                return "unsafe_text"
        if not d["ru"] or not (c.proper_ru or c.phrase_ru):
            return "empty"
        if len(d["ru"]) > 80:
            return "length"
        for s in (c.proper_ru, c.canonical, d["ru"]):
            if s and blocked(s):
                return "blocklist"
        fk = loose(d["ru"])
        if fk in self.full_keys:
            return "exact_full"
        if c.proper_ru and c.derived_from is None:
            k = loose(c.proper_ru)
            if self.idx.has(k):
                return "exact_proper"
            if len(k) >= 5 and self.idx.near_items(k):
                return "near"
            for k2 in self.local[(ctx["feature_type"], prov_idx)]:
                if min(len(k), len(k2)) < 5 and dl(k, k2, 2) <= 1:
                    return "near_local"  # short names: absolute distance, local area only
        if c.phrase_ru and not c.words and c.derived_from is None:
            k = loose(c.phrase_ru)
            if k in self.full_keys:
                return "exact_full"
        return None

    def _index(self, fid, rec, preserved=False):
        full = rec.get("display_names", {}).get("ru") or rec.get("name") or ""
        if full:
            self.full_keys.setdefault(loose(full), fid)
        p = rec.get("proper_ru") or (rec.get("name") if preserved else None)
        if p and not rec.get("derived_from_feature_id"):
            k = loose(p)
            self.idx.add(k, fid)
            if not preserved:
                self.local[(rec.get("feature_type"), rec.get("province_index", -1))].append(k)

    # -- naming ----------------------------------------------------------------------------
    def profile_for(self, ctx):
        allp = sorted(self.profiles)
        fam_of = {p: self.profiles[p].family_id for p in allp}
        r = Rand(self.seed, ctx["feature_id"], "profile")
        manual = self.cfg.get("manual_profiles") or {}
        if self.cfg["naming_mode"] == "manual" and manual:
            lm = ctx.get("landmass_key")
            if lm is not None and str(lm) in manual and manual[str(lm)] in self.profiles:
                return manual[str(lm)], -1, "manual"
        if self.cfg["naming_mode"] == "global_mixed" or self.prov is None:
            return r.pick(allp), -1, "global"
        cell = self.cell_of.get(ctx["feature_id"], -1)
        return choose_profile(self.prov, cell, r, self.cfg["regionality"], allp, fam_of)

    def name_one(self, ctx) -> dict:
        fid = ctx["feature_id"]
        pid, prov_idx, zone = self.profile_for(ctx)
        prof = self.profiles[pid]
        gen = self.data["generics"]["types"][ctx["feature_type"]]
        att_max = self.cfg["max_candidate_attempts"]
        kmax = self.cfg["candidates_per_object"]
        valid: list = []
        rejects: Counter = Counter()
        weights = None
        for att in range(att_max):
            rnd = Rand(self.seed, fid, "cand", att)
            job = Job(ctx, prof, self.lexicons[pid], gen, self, rnd)
            if weights is None:
                weights = model_weights(job)
            model = rnd.weighted(weights)
            c = job.compose(model)
            if c is None:
                rejects["model_unavailable"] += 1
                continue
            why = self.hard_reason(c, ctx, prov_idx)
            if why:
                rejects[why] += 1
                continue
            c.attempt = att
            c.score = score(c, job)
            valid.append(c)
            if len(valid) >= kmax:
                break
        level = 0
        if not valid:  # documented fallback: another profile of the family, longer forms
            level = 1
            fam = self.fam_by_id[prof.family_id]
            alts = [p.id for p in fam.profiles if p.id != pid] + [pid]
            for att in range(FALLBACK_ATTEMPTS):
                rnd = Rand(self.seed, fid, "fallback", att)
                p2 = alts[att % len(alts)]
                job = Job(ctx, self.profiles[p2], self.lexicons[p2], gen, self, rnd)
                model = ("polysyllabic_root", "root_suffix", "opaque_ancient", "bare_root")[att % 4]
                c = job.compose(model)
                if c is None or self.hard_reason(c, ctx, prov_idx):
                    continue
                c.attempt = att_max + att
                c.score = score(c, job)
                valid.append(c)
                pid, prof = p2, self.profiles[p2]
                break
        if not valid:
            return self._unresolved(ctx, pid, prov_idx, zone, rejects)
        best = max(valid, key=lambda c: (c.score, -c.attempt))
        self.stats["candidates"] += len(valid)
        self.stats["rejected"] += sum(rejects.values())
        if level:
            self.stats["fallback"] += 1
        return self._commit(ctx, best, prof, prov_idx, zone, level, rejects)

    def _record(self, ctx, c: Candidate, prof, prov_idx, zone, level) -> dict:
        d = self.display(c, ctx)
        fid = ctx["feature_id"]
        anchor = self.records.get(c.derived_from) if c.derived_from else None
        rec = {
            "feature_id": fid,
            "feature_type": ctx["feature_type"],
            "name_id": f"name:{fid}",
            "canonical_name": c.canonical
            if c.words and not c.derived_from
            else (c.phrase_en or c.proper_en),
            "phoneme_tokens": [list(w) for w in c.words] if not c.derived_from else [],
            "words": [list(w) for w in c.words],
            "sep": c.sep,
            "proper_ru": c.proper_ru,
            "proper_en": c.proper_en,
            "phrase_ru": c.phrase_ru,
            "proper_display_ru": render.cap(c.phrase_ru) if c.phrase_ru else c.proper_ru,
            "display_names": {"ru": d["ru"], "en": d["en"]},
            "label_ru": d["label_ru"],
            "short_name": d["short"],
            "family_id": prof.family_id,
            "profile_id": prof.id,
            "region_id": f"province_{prov_idx + 1:02d}" if prov_idx >= 0 else None,
            "province_index": prov_idx,
            "province_zone": zone,
            "origin_model": c.model,
            "model_group": MODELS[c.model],
            "surface_structure": c.surface,
            "lexeme_ids": [lx.lexeme_id for lx in c.lexemes],
            "root_ids": [lx.root_id for lx in c.lexemes],
            "semantic_ids": list(c.semantic_ids),
            "origin_status": {
                "verified": "verified_feature",
                "relational": "relational",
                "generic": "generic",
                "opaque": "opaque",
            }[c.sem_status],  # fmt: skip
            "evidence": list(c.evidence),
            "derived_from_feature_id": c.derived_from,
            "derivation_depth": (anchor.get("derivation_depth", 0) + 1) if anchor else 0,
            "aliases": [],
            "locked": False,
            "source": "generated_v2",
            "algorithm_version": ALGORITHM_VERSION,
            "prng_version": PRNG_VERSION,
            "config_hash": config_hash(self.cfg),
            "fallback_level": level,
            "label": list(ctx["label"]) if ctx.get("label") else None,
            "river_id": ctx.get("river_id"),
            "legacy_name": ctx.get("legacy_name"),
            "attempt": c.attempt,
            "score": c.score,
        }
        return rec

    def _commit(self, ctx, c, prof, prov_idx, zone, level, rejects) -> dict:
        rec = self._record(ctx, c, prof, prov_idx, zone, level)
        fid = ctx["feature_id"]
        self.records[fid] = rec
        self._index(fid, rec)
        if c.derived_from:
            self.derived_count[c.derived_from] += 1
        else:
            self.n_indep += 1
            self.model_counts[c.model] += 1
            if c.words:
                k = loose(c.proper_ru)
                if len(k) >= 4:
                    self.end_counts[k[-3:]] += 1
                    self.pre_counts[k[:3]] += 1
        if rejects:
            self.log.append({"feature_id": fid, "rejected": dict(rejects), "fallback_level": level})
        return rec

    def _unresolved(self, ctx, pid, prov_idx, zone, rejects) -> dict:
        fid = ctx["feature_id"]
        g = self.data["generics"]["types"][ctx["feature_type"]]
        tech = f"{g['ru']} [{fid}]"
        prof = self.profiles[pid]
        rec = {
            "feature_id": fid, "feature_type": ctx["feature_type"], "name_id": f"name:{fid}",
            "canonical_name": "", "phoneme_tokens": [], "words": [], "sep": "",
            "proper_ru": "", "proper_en": "", "phrase_ru": None,
            "display_names": {"ru": tech, "en": f"{ctx['feature_type']} [{fid}]"},
            "label_ru": tech, "short_name": tech, "family_id": prof.family_id,
            "profile_id": pid, "region_id": None, "province_index": prov_idx,
            "province_zone": zone, "origin_model": None, "model_group": None,
            "surface_structure": "technical", "lexeme_ids": [], "root_ids": [],
            "semantic_ids": [], "origin_status": "opaque", "evidence": [],
            "derived_from_feature_id": None, "derivation_depth": 0, "aliases": [],
            "locked": False, "source": "generated_v2", "algorithm_version": ALGORITHM_VERSION,
            "prng_version": PRNG_VERSION, "config_hash": config_hash(self.cfg),
            "fallback_level": 2, "fallback_unresolved": True,
            "label": list(ctx["label"]) if ctx.get("label") else None,
            "river_id": ctx.get("river_id"),
            "legacy_name": ctx.get("legacy_name"), "attempt": -1, "score": 0.0,
        }  # fmt: skip
        self.records[fid] = rec
        self.stats["unresolved"] += 1
        self.log.append({"feature_id": fid, "rejected": dict(rejects), "fallback_level": 2})
        return rec

    def run(self, only: set | None = None) -> dict:
        t = time.perf_counter()
        for ctx in self.contexts:
            fid = ctx["feature_id"]
            if fid in self.occupied:
                continue
            if only is not None and fid not in only:
                continue
            self.name_one(ctx)
        self.timings["naming_s"] = time.perf_counter() - t
        return self.records

    def profiles_summary(self) -> list:
        return [p.summary() | {"archetype_family": self.fam_by_id[p.family_id].archetype}
                for p in self.profiles.values()]  # fmt: skip


def ru_of_tokens(words, sep="") -> str:
    return sep.join(ru_word(w) for w in words)


__all__ = ["DEFAULTS", "Engine", "ConfigError", "normalise_config", "config_hash", "key", "lat"]
