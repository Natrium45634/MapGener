"""Toponymy Engine 2.0 (TZ §3, §11.2, §12): the naming run over a finished world.

``run(contexts, ...)`` names objects in a deterministic dependency order (type priority →
size → id), commits each name to the registry and updates the indexes. The physical world
is only read. A record keeps its stable ``name_id`` and never uses the name as a key."""

from __future__ import annotations

import functools
import hashlib
import json
import time
from collections import Counter, defaultdict

from . import render
from .data import load
from .data import terms as load_terms
from .evidence import Percentiles, check
from .families import MODELS, all_profiles
from .families import build as build_families
from .generator import Candidate, Job, model_weights, score
from .lexicon import Lexicon
from .phonology import is_vowel, lat, ru_word
from .provinces import choose_profile
from .quality import SimilarityIndex, blocked, dl, key, loose, safe_text
from .rng import ALGORITHM_VERSION, PRNG_VERSION, Rand, derive_name_seed, digest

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
#: settings of Toponymy 2.1 only (TZ 2.1 §2); a v2 run keeps them at these defaults
V21_DEFAULTS = {
    "style_id": "realistic",
    "style_pack_version": None,
    "language_seed": None,
    "style_intensity": 0.65,
    "relation_density": "balanced",
    "mixture_weights": None,
    "allow_symbolic": True,
    # mixed styles: components lean to their terrain (dwarven near mountains...); soft
    "terrain_affinity": True,
}
DEFAULTS.update(V21_DEFAULTS)
ENGINES = ("legacy", "v2", "v2.1")
#: 2.1.1: calibrated packs 1.1.0, symbolic share of all names, a single short term in labels
ENGINE_VERSION_21 = "2.1.1"
RELATION_DENSITY = ("sparse", "balanced", "rich")
MODES = ("regional_hybrid", "global_mixed", "continental", "single_family", "manual")
_UNIT = ("regionality", "profile_diversity", "structural_diversity", "semantic_weight",
         "related_name_weight", "short_name_bias")  # fmt: skip
FALLBACK_ATTEMPTS = 8
#: Toponymy 2.1 derived-name budgets per relation density (TZ 2.1 §6): optional derivatives
#: per transitive root and province, per root in the world, share of all non-basin objects
DENSITY = {"sparse": (1, 3, 0.12), "balanced": (2, 4, 0.20), "rich": (3, 6, 0.25)}
#: relations whose derived name is a group/inheritance contract, not an optional derivative
GROUP_RELATIONS = ("basin_of", "main_island")
#: feature types that are "large": a two-letter proper name is not used for them (§5)
LARGE_TYPES = ("continent", "ocean", "sea", "mountain_system", "archipelago", "river")
HYDRO_TYPES = ("river", "tributary", "lake")


@functools.cache
def _term_heads() -> tuple:
    """Russian geographic terms that may open a name, longest first."""
    t = load_terms()
    heads = {v["ru"] for v in t["types"].values()} | set(t["region_terms"])
    for forms in load()["generics"]["mixed_heads"].values():
        heads |= {f["ru"].lower() for f in forms}
    return tuple(sorted(heads, key=len, reverse=True))


def _lower_term(text: str) -> str:
    """A leading geographic term in lower case, as on Russian maps («хребет Чамы»,
    «возвышенность Шажи», «озеро Лоот»); a proper name or an adjective keeps its capital."""
    if not text or not text[0].isupper():
        return text
    low = text.lower()
    for h in _term_heads():
        if low.startswith(h + " "):
            return text[0].lower() + text[1:]
    return text


def _letters(words) -> int:
    """Length of a proper name as the reader sees it: Cyrillic letters (TZ 2.1 §5);
    «Аш» is two letters although its Latin form "Ash" has three."""
    return min(sum(len(ru_word(w)) for w in words), sum(len(lat(w)) for w in words))


def _hydro_group(ft: str) -> str:
    return "lake" if ft == "lake" else "watercourse"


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


#: English heads that already name the type (Toponymy 2.1 display)
_EN_SYNONYMS = {"mountain_system": {"mountains", "range", "ridge", "heights"}}


class ConfigError(ValueError):
    pass


class NamingExhausted(RuntimeError):
    """Toponymy 2.1: the fallback ladder found no valid name for some objects; nothing is
    committed (TZ 2.1 §11: an explicit diagnostic refusal, never a technical name)."""

    def __init__(self, unresolved: list):
        self.unresolved = unresolved
        ids = ", ".join(u["feature_id"] for u in unresolved[:8])
        super().__init__(f"no valid name for {len(unresolved)} object(s): {ids}")


def derive_language_seed(world_seed: str) -> str:
    """Default ``language_seed`` (families, phonologies and provinces of Toponymy 2.1)."""
    return digest("toponymy-v2.1/language_seed", world_seed).hex()[:16]


def normalise_config(cfg: dict | None) -> dict:
    """Defaults + validation (TZ §14, F09): unit sliders in [0, 1], known mode, bounded
    attempts; ``preserve_locked_names`` cannot be switched off by a plain run."""
    out = dict(DEFAULTS)
    for k, v in (cfg or {}).items():
        if k == "distribution":  # TZ 2.1 name of the spatial mode
            k = "naming_mode"
        if k not in DEFAULTS:
            raise ConfigError(f"unknown naming setting {k!r}")
        out[k] = v
    if out["naming_engine"] not in ENGINES:
        raise ConfigError(f"naming_engine must be one of {ENGINES}")
    if out["naming_engine"] != "v2.1":
        for k, d in V21_DEFAULTS.items():
            if out[k] != d:
                raise ConfigError(f"{k} applies only to naming_engine 'v2.1' (style packs are "
                                  f"not part of Toponymy 2.0)")  # fmt: skip
    else:
        _check_v21(out)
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


def _check_v21(out: dict) -> None:
    from .styles import StyleError, get, mixture

    try:
        pack = get(out["style_id"])
    except StyleError as e:
        raise ConfigError(str(e)) from e
    v = out["style_pack_version"]
    if v is not None and v != pack["version"]:
        raise ConfigError(f"style pack {out['style_id']!r} version {v!r} is not installed "
                          f"(installed {pack['version']!r})")  # fmt: skip
    x = out["style_intensity"]
    if not isinstance(x, int | float) or isinstance(x, bool) or not 0.0 <= float(x) <= 1.0:
        raise ConfigError("style_intensity must be a number in [0, 1]")
    out["style_intensity"] = float(x)
    if out["relation_density"] not in RELATION_DENSITY:
        raise ConfigError(f"relation_density must be one of {RELATION_DENSITY}")
    if not isinstance(out["allow_symbolic"], bool):
        raise ConfigError("allow_symbolic must be true or false")
    if not isinstance(out["terrain_affinity"], bool):
        raise ConfigError("terrain_affinity must be true or false")
    if out["language_seed"] is not None and not isinstance(out["language_seed"], str):
        raise ConfigError("language_seed must be a string or null")
    mw = out["mixture_weights"]
    if pack["kind"] != "mixed":
        if mw:
            raise ConfigError(f"mixture_weights apply only to a mixed style, not to "
                              f"{out['style_id']!r}")  # fmt: skip
    else:
        if mw is not None and not isinstance(mw, dict):
            raise ConfigError("mixture_weights must be an object {component: weight}")
        try:
            w = mixture(pack, mw)
        except StyleError as e:
            raise ConfigError(str(e)) from e
        if out["naming_mode"] == "single_family" and len(w) != 1:
            raise ConfigError("single_family with a mixed style needs exactly one component "
                              "with a weight > 0 (mixture_weights)")  # fmt: skip


def config_hash(cfg: dict) -> str:
    keys = [k for k in sorted(cfg) if k != "naming_engine"]
    if cfg.get("naming_engine") != "v2.1":  # v2 hashes stay those of Toponymy 2.0
        keys = [k for k in keys if k not in V21_DEFAULTS]
    s = json.dumps({k: cfg[k] for k in keys}, sort_keys=True, ensure_ascii=True,
                   default=str)  # fmt: skip
    return hashlib.sha256(s.encode()).hexdigest()[:16]


class Engine:
    def __init__(self, contexts: list, world_seed: str, cfg: dict, provinces_fn=None,
                 occupied: dict | None = None):  # fmt: skip
        self.cfg = normalise_config(cfg)
        self.data = load()
        self.world_seed = world_seed
        self.seed = self.cfg["name_seed"] or derive_name_seed(world_seed)
        self.v21 = self.cfg["naming_engine"] == "v2.1"
        self.lang_seed = self.seed
        if self.v21:
            self.lang_seed = self.cfg["language_seed"] or derive_language_seed(world_seed)
            contexts = [self._ctx21(c) for c in contexts]
        self.contexts = sorted(contexts, key=lambda c: c["stable_priority"])
        self.ctx_by_id = {c["feature_id"]: c for c in self.contexts}
        self.timings: dict = {}
        t = time.perf_counter()
        n_named = sum(1 for c in contexts if c["feature_type"] not in ("basin",))
        if self.v21:
            self.families = self._families21(n_named)
        else:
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
            pcfg = self.cfg
            aff = self.pack.get("terrain_affinity") if self.v21 else None
            if aff and self.pack["kind"] == "mixed" and self.cfg["terrain_affinity"]:
                pcfg = dict(self.cfg, _affinity={
                    p.id: dict(aff.get(p.style) or {}) for p in self.profiles.values()
                })  # fmt: skip
            self.prov, self.cell_of = provinces_fn(
                [(p.id, p.family_id) for p in self.profiles.values()], self.lang_seed, pcfg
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
        self.en_keys: dict = {}
        self.label_keys: dict = {}
        self.unresolved: list = []
        if self.v21:
            self._init21()
        for fid, rec in self.occupied.items():
            self._index(fid, rec, preserved=True)

    # -- Toponymy 2.1 set-up ---------------------------------------------------------------
    def _ctx21(self, c: dict) -> dict:
        """A copy of the context with the typed term of ``terms.json`` (the shared context
        list of a run is never mutated: a v2 run over the same list stays v2)."""
        c = dict(c)
        if c["feature_type"] == "region":
            t = load_terms()["region_terms"].get(c.get("term"))
            if t is None:  # a subtype the dictionary does not know: neutral term + diagnosis
                c["term_unknown"] = c.get("term")
                c["term"] = "неопределённый район"
                t = load_terms()["region_terms"][c["term"]]
            c["term_gender"] = t["gender"]
            c["term_en"] = t["en"]
            c["term_compound"] = bool(t.get("compound")) or " " in c["term"]
        return c

    def _families21(self, n_named: int) -> list:
        from . import styles

        pack = styles.get(self.cfg["style_id"])
        self.pack = pack
        mode, pd = self.cfg["naming_mode"], self.cfg["profile_diversity"]
        # TZ 2.1 §9.2: >= 3 distinguishable families of a pure pack on a large world
        mf = 3 if n_named >= 100 else 0
        if pack["kind"] == "mixed":
            w = styles.mixture(pack, self.cfg["mixture_weights"])
            comps = [(cid, styles.archetypes_of(styles.get(cid)), w[cid])
                     for cid in pack["components"] if cid in w]  # fmt: skip
            fams = build_families(self.lang_seed, n_named, mode, pd, components=comps,
                                  min_families=max(mf, len(comps)))  # fmt: skip
        else:
            arch = styles.archetypes_of(pack)
            fams = build_families(self.lang_seed, n_named, mode, pd, archetypes=arch,
                                  min_families=mf)  # fmt: skip
            for f in fams:
                f.style = pack["style_id"]
                for p in f.profiles:
                    p.style = pack["style_id"]
        self.pack_of_style = {sid: styles.get(sid) for sid in {f.style for f in fams}}
        return fams

    def _init21(self):
        n_trib = sum(1 for c in self.contexts if c["feature_type"] == "tributary")
        self.small_trib_cap = int(0.10 * n_trib)
        self.n_nonbasin = sum(1 for c in self.contexts if c["feature_type"] != "basin")
        self.derived_root_prov: Counter = Counter()
        self.derived_root: Counter = Counter()
        self.n_optional_derived = 0
        self.n_processed = 0
        self.n_small_trib = 0
        # two-letter hydronyms (TZ 2.1 §5): a fixed per-world allowance of 2% of the
        # watercourses (rivers + tributaries) and, separately, of the lakes
        n_of = Counter(
            _hydro_group(c["feature_type"])
            for c in self.contexts
            if c["feature_type"] in HYDRO_TYPES
        )
        self.hydro2_cap = {g: int(0.02 * n_of[g]) for g in ("watercourse", "lake")}
        self.n_hydro2: Counter = Counter()
        self.n_symbolic = 0
        self.sym_frac: dict = {}
        self.sym_noun: Counter = Counter()
        self.sym_adj: Counter = Counter()
        self.represented: dict = {}

    # -- Toponymy 2.1 helpers used by the generator -----------------------------------------
    def pack_for(self, prof):
        if not self.v21:
            return None
        return self.pack_of_style.get(prof.style) or self.pack

    def syl_range(self, prof, ft):
        from .generator import PREF_SYL

        pk = self.pack_for(prof)
        if pk is not None and ft in pk.get("syllables", {}):
            return tuple(pk["syllables"][ft])
        return PREF_SYL.get(ft, (2, 3))

    def len_range(self, prof, ft):
        pk = self.pack_for(prof)
        if pk is None:
            return None
        r = pk.get("length", {}).get(ft)
        return tuple(r) if r else None

    def term_of(self, ctx) -> dict:
        """Typed term entry of a feature (``terms.json``); regions by their G1/G2 term."""
        T = load_terms()
        if ctx["feature_type"] == "region":
            return T["region_terms"][ctx["term"]]
        return T["types"][ctx["feature_type"]]

    def blocked_sems(self, ctx) -> frozenset:
        """Meanings that repeat the type term or contradict it (TZ 2.1 §4): «Низкая
        низменность», «Сухая водная пустыня»."""
        if not self.v21:
            return frozenset()
        t = self.term_of(ctx)
        return frozenset(t.get("tautology", ())) | frozenset(t.get("conflict", ()))

    def root_of(self, aid, rec) -> str:
        return rec.get("derived_root_feature_id") or aid

    def derive_ok(self, aid, rec, ctx) -> bool:
        """Derived-name budget of Toponymy 2.1 (§6) on the transitive root."""
        if ctx.get("anchor_relation") in GROUP_RELATIONS:
            return True
        per_prov, per_world, share = DENSITY[self.cfg["relation_density"]]
        root = self.root_of(aid, rec)
        prov = self.cell_prov(ctx)
        if self.derived_root_prov[(root, prov)] >= per_prov:
            return False
        if self.derived_root[root] >= per_world:
            return False
        return self.n_optional_derived + 1 <= share * max(self.n_processed + 1, 20)

    def cell_prov(self, ctx) -> int:
        if self.prov is None:
            return -1
        cell = self.cell_of.get(ctx["feature_id"], -1)
        try:
            return int(self.prov.primary[cell]) if cell >= 0 else -1
        except (IndexError, TypeError):
            return -1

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

    def gen_of(self, ctx) -> dict:
        """Generic of the feature type; Toponymy 2.1 takes RU/EN heads from ``terms.json``
        (``Unu Ice Sheet``, not ``Unu Region``; ``Mountain System`` apart from
        ``Mountains``)."""
        ft = ctx["feature_type"]
        g = self.data["generics"]["types"][ft]
        if not self.v21:
            return g
        g = dict(g)
        if ft == "region":
            t = self.term_of(ctx)
            g.update(ru=ctx["term"], gender=t["gender"], en=t["en"], en_pos="after",
                     short=render.cap(ctx["term"]))  # fmt: skip
        else:
            t = load_terms()["types"][ft]
            g.update(ru=t["ru"], gender=t["gender"], en=t["en"], en_pos=t["en_pos"],
                     short=t["short"])  # fmt: skip
        return g

    def max_derived(self, aid) -> int:
        return max(2, round(self.related_n.get(aid, 0) * 0.6))

    def evidence(self, ctx, pred):
        k = (ctx["feature_id"], pred)
        if k not in self._ev_cache:
            if self.v21:
                ctx = dict(ctx, _v21=True)
            self._ev_cache[k] = check(pred, ctx, self.pct)
        return self._ev_cache[k]

    # -- display ---------------------------------------------------------------------------
    def display(self, c: Candidate, ctx: dict) -> dict:
        ft = ctx["feature_type"]
        g = self.gen_of(ctx)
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
                if self.v21:  # the map label keeps a distinguishable type (TZ 2.1 §3.2)
                    label_ru = f"{g['short']} {p}" if ft == "island" else p
            else:
                full_ru = f"{g['ru']} {p}"
                label_ru = f"{g.get('short', g['ru'])} {p}"
            if ft == "region":
                full_en = f"{c.proper_en} {ctx.get('term_en', '')}".strip()
            elif self.v21 and ft == "continent":
                full_en = f"{c.proper_en} {g['en']}"
            elif c.parts.get("adjective_name"):
                full_en = c.proper_en
            else:
                full_en = render.full_en(c.proper_en, g)
            short = p
        full_ru, label_ru, full_en = self._with_term(ft, g, ctx, full_ru, label_ru, full_en)
        # a symbolic phrase is a name only with its head («Долина Звёздной Росы» like
        # «Долина Гейзеров») and keeps the capital
        if self.v21 and c.model != "symbolic_descriptor":
            full_ru, label_ru = _lower_term(full_ru), _lower_term(label_ru)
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
        # 2.1: a leading term keeps its lower case like every other type («возвышенность
        # Шажи» beside «горы Рирен», «озеро Лоот»); 2.0 capitalised it
        cap_region = ft == "region" and not getattr(self, "v21", False)
        if not has(full_ru):
            full_ru = f"{head} {full_ru}"
            if cap_region:
                full_ru = render.cap(full_ru)
        # 2.1: a label that starts with the short term («пуст. Виярара») already has it
        short_ok = getattr(self, "v21", False) and g.get("short") and ft != "region"
        if not has(label_ru) and not (
            short_ok and label_ru.lower().startswith(g["short"].lower() + " ")
        ):
            short = g.get("short", head) if ft != "region" else head
            label_ru = f"{short} {label_ru}"
            if cap_region:
                label_ru = render.cap(label_ru)
        en = g.get("en") or (ctx.get("term_en") if ft == "region" else "")
        # «Kelar Range» already names a mountain system
        if getattr(self, "v21", False) and ft in _EN_SYNONYMS:
            if set(full_en.lower().split()) & _EN_SYNONYMS[ft]:
                en = ""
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
        if self.v21:
            why = self._hard21(c, ctx, d)
            if why:
                return why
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

    def _hard21(self, c, ctx, d) -> str | None:
        """Toponymy 2.1 checks: independent RU/EN/label indexes (TZ 2.1 §3.1), length
        classes of proper names (§5)."""
        if loose(d["en"]) in self.en_keys:
            return "exact_full_en"
        if d["label_ru"] and loose(d["label_ru"]) in self.label_keys:
            return "exact_label"
        ft = ctx["feature_type"]
        if c.words and c.derived_from is None:
            n = _letters(c.words)
            if n <= 2 and ft in LARGE_TYPES:
                return "length_large"
            if n <= 2 and ft in HYDRO_TYPES:
                g = _hydro_group(ft)
                if self.n_hydro2[g] + 1 > self.hydro2_cap[g]:
                    return "length_hydro2"
        return None

    def _index(self, fid, rec, preserved=False):
        full = rec.get("display_names", {}).get("ru") or rec.get("name") or ""
        if full:
            self.full_keys.setdefault(loose(full), fid)
        if self.v21:
            en = rec.get("display_names", {}).get("en") or (rec.get("name") if preserved else "")
            if en:
                self.en_keys.setdefault(loose(en), fid)
            lab = rec.get("label_ru")
            if lab:
                self.label_keys.setdefault(loose(lab), fid)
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
        r = Rand(self.lang_seed, ctx["feature_id"], "profile")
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
        gen = self.gen_of(ctx)
        att_max = self.cfg["max_candidate_attempts"]
        kmax = self.cfg["candidates_per_object"]
        valid: list = []
        rejects: Counter = Counter()
        weights = None
        if self.v21:
            c = self._symbolic(ctx, prof, gen, prov_idx, rejects)
            if c is not None:
                return self._commit(ctx, c, prof, prov_idx, zone, 0, rejects)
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
        if not valid and self.v21:
            r = self._ladder21(ctx, prof, gen, prov_idx)
            if r is not None:
                valid.append(r[0])
                pid, prof, level = r[1].id, r[1], r[2]
        if not valid:
            return self._unresolved(ctx, pid, prov_idx, zone, rejects)
        best = max(valid, key=lambda c: (c.score, -c.attempt))
        self.stats["candidates"] += len(valid)
        self.stats["rejected"] += sum(rejects.values())
        if level:
            self.stats["fallback"] += 1
        return self._commit(ctx, best, prof, prov_idx, zone, level, rejects)

    def _symbolic(self, ctx, prof, gen, prov_idx, rejects):
        """A symbolic descriptor of the style pack («Хребет Безмолвия») at the pack's share
        (TZ 2.1 §9.2); a recorded meaning, never a claim about the place."""
        from .generator import Job

        pk = self.pack_for(prof)
        sym = (pk or {}).get("symbolic") or {}
        lo, hi = sym.get("share", (0.0, 0.0))
        if (not self.cfg["allow_symbolic"] or hi <= 0 or not sym.get("nouns")
                or ctx["feature_type"] not in sym.get("types", ())):  # fmt: skip
            return None
        if self.n_symbolic + 1 > hi * max(self.n_indep + 1, 20):
            return None
        # the share is of all independent names (§9.2), but only the pack's types take a
        # symbolic phrase: the chance per eligible object is the share over their fraction
        types = tuple(sym.get("types", ()))
        frac = self.sym_frac.get(types)
        if frac is None:
            n = sum(1 for c in self.contexts if c["feature_type"] in types)
            frac = self.sym_frac[types] = n / max(self.n_nonbasin, 1)
        p = 0.5 * (lo + hi) * self.cfg["style_intensity"] / 0.65 / max(frac, 0.1)
        if self.n_indep >= 50 and self.n_symbolic < lo * self.n_indep:
            p *= 1.5
        rnd = Rand(self.seed, ctx["feature_id"], "symbolic")
        if not rnd.chance(min(p, 0.9)):
            return None
        for att in range(4):
            job = Job(ctx, prof, self.lexicons[prof.id], gen, self,
                      Rand(self.seed, ctx["feature_id"], "symbolic", att))  # fmt: skip
            c = job.m_symbolic_descriptor()
            if c is None:
                rejects["model_unavailable"] += 1
                continue
            why = self.hard_reason(c, ctx, prov_idx)
            if why:
                rejects[why] += 1
                continue
            c.attempt = att
            c.score = 0.0
            return c
        return None

    def _ladder21(self, ctx, prof, gen, prov_idx):
        """Fallback ladder of Toponymy 2.1 (TZ 2.1 §11): (1) other profiles of the family,
        (2) longer polysyllabic roots, (3) native compounds, (4) the reserve pool: every
        profile of the same style. Returns ``(candidate, profile, level)`` or ``None``."""
        from .generator import Job, score

        fam = self.fam_by_id[prof.family_id]
        same_family = [p.id for p in fam.profiles if p.id != prof.id] + [prof.id]
        reserve = [p for p in sorted(self.profiles) if self.profiles[p].style == prof.style
                   and p not in same_family] or same_family  # fmt: skip
        steps = (
            (1, same_family, ("polysyllabic_root", "root_suffix", "opaque_ancient",
                              "bare_root"), None),
            (2, same_family, ("polysyllabic_root",), 4),
            (3, same_family, ("fused_compound", "hyphen_compound", "spaced_compound"), None),
            (4, reserve, ("polysyllabic_root", "fused_compound", "root_suffix"), 4),
        )  # fmt: skip
        for level, pids, models, nsyl in steps:
            for att in range(FALLBACK_ATTEMPTS * (2 if level == 4 else 1)):
                rnd = Rand(self.seed, ctx["feature_id"], "fallback21", level, att)
                p2 = pids[att % len(pids)]
                job = Job(ctx, self.profiles[p2], self.lexicons[p2], gen, self, rnd)
                job.force_nsyl = None if nsyl is None else nsyl + att % 2
                c = job.compose(models[att % len(models)])
                if c is None or self.hard_reason(c, ctx, prov_idx):
                    continue
                c.attempt = 1000 * level + att
                c.score = score(c, job)
                return c, self.profiles[p2], level
        return None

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
            "model_group": MODELS.get(c.model, "symbolic"),
            "surface_structure": c.surface,
            "lexeme_ids": [lx.lexeme_id for lx in c.lexemes],
            "root_ids": [lx.root_id for lx in c.lexemes],
            "semantic_ids": list(c.semantic_ids),
            "origin_status": {
                "verified": "verified_feature",
                "relational": "relational",
                "generic": "generic",
                "opaque": "opaque",
                "symbolic": "symbolic",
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
        if self.v21:
            self._record21(rec, ctx, c, prof, anchor)
        return rec

    def _record21(self, rec, ctx, c, prof, anchor):
        from . import evidence as E

        rel = ctx.get("anchor_relation") if c.derived_from else None
        rec.update({
            "source": "generated_v2_1",
            "engine_version": ENGINE_VERSION_21,
            "style_id": prof.style,
            "style_pack_version": self.pack_of_style[prof.style]["version"],
            "language_seed": self.lang_seed,
            "relation_type": rel,
            "relation_class": None if not rel else ("group" if rel in GROUP_RELATIONS
                                                    else "optional"),
            "derived_root_feature_id": (self.root_of(c.derived_from, anchor)
                                        if c.derived_from and anchor else None),
            "lineage_depth": rec["derivation_depth"],
            "relation_evidence": list(c.evidence) if c.derived_from else [],
            "representation_of": None,
            "evidence_records": [E.record(ev, ctx) for ev in c.evidence
                                 if ev.get("semantic_id")],
            "term_unknown": ctx.get("term_unknown"),
        })  # fmt: skip

    def _commit(self, ctx, c, prof, prov_idx, zone, level, rejects) -> dict:
        rec = self._record(ctx, c, prof, prov_idx, zone, level)
        fid = ctx["feature_id"]
        self.records[fid] = rec
        self._index(fid, rec)
        if self.v21:
            self._count21(ctx, c, rec)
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

    def _count21(self, ctx, c, rec):
        ft = ctx["feature_type"]
        if ft != "basin":
            self.n_processed += 1
        if c.derived_from and rec["relation_class"] == "optional":
            root = rec["derived_root_feature_id"] or c.derived_from
            self.derived_root_prov[(root, self.cell_prov(ctx))] += 1
            self.derived_root[root] += 1
            self.n_optional_derived += 1
        if ft == "tributary" and c.model == "directional_pair" and "small" in c.semantic_ids:
            self.n_small_trib += 1
        if ft in HYDRO_TYPES and c.words and not c.derived_from:
            if _letters(c.words) <= 2:
                self.n_hydro2[_hydro_group(ft)] += 1
        if c.sem_status == "symbolic":
            self.n_symbolic += 1
            for k in c.parts.get("symbolic_ids", ()):
                (self.sym_noun if k[0] == "noun" else self.sym_adj)[k[1]] += 1

    def _represent(self, ctx, target: dict) -> dict:
        """The same physical area on another geomorph level: one toponym, two
        representations (TZ 2.1 §3.1). The record copies the display of the object it
        represents and is not a second name in the indexes."""
        fid = ctx["feature_id"]
        rec = {k: (list(v) if isinstance(v, list) else v) for k, v in target.items()}
        rec.update({
            "feature_id": fid, "feature_type": ctx["feature_type"], "name_id": target["name_id"],
            "representation_of": target["feature_id"], "source": "representation",
            "label": list(ctx["label"]) if ctx.get("label") else None,
            "river_id": ctx.get("river_id"), "legacy_name": ctx.get("legacy_name"),
            "aliases": [], "locked": False,
            "representation_jaccard": ctx.get("representation_jaccard"),
            "term_unknown": ctx.get("term_unknown"),
        })  # fmt: skip
        rec["display_names"] = dict(target["display_names"])
        self.records[fid] = rec
        self.stats["representations"] += 1
        return rec

    def _unresolved(self, ctx, pid, prov_idx, zone, rejects) -> dict:
        fid = ctx["feature_id"]
        if self.v21:  # an explicit refusal, never a technical name (TZ 2.1 §11)
            self.unresolved.append({"feature_id": fid, "feature_type": ctx["feature_type"],
                                    "rejected": dict(rejects)})  # fmt: skip
            self.stats["unresolved"] += 1
            return None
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
        later = []
        for ctx in self.contexts:
            fid = ctx["feature_id"]
            if fid in self.occupied:
                continue
            if only is not None and fid not in only:
                continue
            if self.v21 and ctx.get("representation_of"):
                later.append(ctx)
                continue
            self.name_one(ctx)
        for ctx in later:  # after the object they represent (stable order kept)
            tgt = ctx["representation_of"]
            rec = self.records.get(tgt) or self.occupied.get(tgt)
            if rec and rec.get("display_names") and not rec.get("fallback_unresolved"):
                self._represent(ctx, rec)
            else:
                self.name_one(ctx)
        self.timings["naming_s"] = time.perf_counter() - t
        return self.records

    def profiles_summary(self) -> list:
        return [p.summary() | {"archetype_family": self.fam_by_id[p.family_id].archetype}
                for p in self.profiles.values()]  # fmt: skip


def ru_of_tokens(words, sep="") -> str:
    return sep.join(ru_word(w) for w in words)


__all__ = [
    "DEFAULTS",
    "Engine",
    "ConfigError",
    "NamingExhausted",
    "normalise_config",
    "config_hash",
    "derive_language_seed",
    "key",
    "lat",
]
