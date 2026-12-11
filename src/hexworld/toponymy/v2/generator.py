"""Candidate names of Toponymy 2.0 (TZ §8, §9, §11.2): origin models and scoring.

``compose(model, job)`` builds one candidate of an origin model for a feature or returns
``None`` when the model does not apply (no prefix in the profile, no verified meaning, no
referent...). Origin model, surface structure and transformations are kept apart: a
spelling variant is never counted as another model."""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field

from . import render
from .data import terms as load_terms
from .families import MODELS
from .lexicon import semantics
from .phonology import is_vowel, junction, lat, ru_word

#: semantic ids of the generic noun of each feature type in the native language
TYPE_SEM = {"continent": "land", "island": "island", "archipelago": "island", "ocean": "ocean",
            "sea": "sea", "lake": "lake", "river": "river", "tributary": "river",
            "mountain_system": "mountain", "desert": "sand", "region": "land",
            "glacier": "glacier", "basin": "valley"}  # fmt: skip
#: preferred syllable counts of a proper name (soft, TZ §8 length classes)
PREF_SYL = {"continent": (2, 4), "ocean": (1, 3), "sea": (2, 3), "island": (1, 3),
            "river": (1, 3), "tributary": (1, 3), "lake": (1, 3), "mountain_system": (1, 3),
            "desert": (2, 3), "region": (2, 4), "glacier": (1, 3), "archipelago": (2, 3),
            "basin": (1, 3)}  # fmt: skip
#: types whose names may derive from a related feature (rivers use the size pair instead)
RELATED_TYPES = (
    "lake",
    "sea",
    "desert",
    "mountain_system",
    "glacier",
    "basin",
    "region",
    "island",
    "archipelago",
)
SCORE_W = {"phon": 0.20, "sem": 0.15, "type": 0.15, "profile": 0.15, "dissim": 0.20,
           "div": 0.10, "read": 0.05}  # fmt: skip
CAT_OF_TYPE = {"continent": ("landmass", "region"), "island": ("landmass", "island"),
               "archipelago": ("island", "landmass"), "ocean": ("ocean", "sea"),
               "sea": ("sea", "bay", "strait"), "lake": ("lake",), "river": ("river",),
               "tributary": ("river",), "mountain_system": ("mountains", "highland"),
               "desert": ("desert", "region", "plain"), "region": ("region", "plain", "highland"),
               "glacier": ("mountains", "region"), "basin": ("river", "region")}  # fmt: skip


@dataclass
class Candidate:
    model: str
    words: list  # list of token tuples of the proper name (canonical), [] for pure phrases
    sep: str = ""  # "" fused / one word, "-" hyphen, " " spaced
    proper_ru: str = ""
    proper_en: str = ""
    phrase_ru: str | None = None  # whole display when the generic is inside the phrase
    phrase_en: str | None = None
    lexemes: list = field(default_factory=list)
    semantic_ids: list = field(default_factory=list)
    sem_status: str = "opaque"  # verified | relational | generic | opaque
    evidence: list = field(default_factory=list)
    derived_from: str | None = None
    surface: str = "one_word"
    attempt: int = 0
    score: float = 0.0
    parts: dict = field(default_factory=dict)

    @property
    def canonical(self) -> str:
        if self.words:
            return self.sep.join(render.cap(lat(w)) for w in self.words)
        return self.phrase_en or ""

    @property
    def nsyl(self) -> int:
        return sum(1 for w in self.words for t in w if is_vowel(t))


@functools.lru_cache(maxsize=256)
def _semantics_for(feature_type: str, need_adj: bool) -> tuple:
    """Semantic entries usable for a feature type, in registry order (static data)."""
    cats = CAT_OF_TYPE.get(feature_type, ())
    out = []
    for sid, s in semantics().items():
        st = s["status"]
        if st in ("opaque", "relational"):
            continue
        if need_adj and "ru_adj" not in s:
            continue
        if s["cats"] == "*" or any(c in s["cats"] for c in cats):
            out.append((sid, st, s))
    return tuple(out)


class Job:
    """One feature being named: profile, lexicon, context, the shared engine state."""

    def __init__(self, ctx, profile, lexicon, generic, eng, rnd):
        self.ctx = ctx
        self.prof = profile
        self.lex = lexicon
        self.gen = generic
        self.eng = eng
        self.rnd = rnd
        self.v21 = getattr(eng, "v21", False)
        self.force_nsyl = None  # Toponymy 2.1 fallback: longer polysyllabic roots

    def syl(self):
        if self.v21:
            return self.eng.syl_range(self.prof, self.ctx["feature_type"])
        return PREF_SYL.get(self.ctx["feature_type"], (2, 3))

    # -- meanings -------------------------------------------------------------------------
    def meaning(self, allow_verified=True, need_adj=False):
        """A semantic id for the name and its status/evidence (or ``None`` for opaque)."""
        pools = self.__dict__.setdefault("_pools", {})
        pk = (allow_verified, need_adj)
        if pk not in pools:
            pools[pk] = self._meaning_pool(allow_verified, need_adj)
        pool = pools[pk]
        if not pool:
            return None
        return self.rnd.weighted(pool)

    def _meaning_pool(self, allow_verified, need_adj):
        """The weighted pool of meanings for this feature (fixed for the job)."""
        sw = self.eng.cfg["semantic_weight"]
        ft = self.ctx["feature_type"]
        pool = []
        banned = self.eng.blocked_sems(self.ctx) if self.v21 else ()
        for sid, st, s in _semantics_for(ft, need_adj):
            if sid in banned:
                continue
            if st == "verified":
                if not allow_verified or sw <= 0:
                    continue
                pred = V21_EVIDENCE.get(sid, s["evidence"]) if self.v21 else s["evidence"]
                ev = self.eng.evidence(self.ctx, pred)
                if not ev:
                    continue
                if self.v21:
                    ev = dict(ev, semantic_id=sid)
                pool.append(((sid, "verified", ev), 4.0 * sw))
            elif st == "generic":
                pool.append(((sid, "generic", None), 1.0))
            else:  # symbolic: a recorded meaning, never a claim about the place
                pool.append(((sid, "generic", None), 0.35))
        if not need_adj:
            pool.append(((None, "opaque", None), 2.0 * (1.0 - 0.5 * sw) * max(len(pool), 1) / 12))
        return pool

    def root_for(self, sem):
        if sem is None:
            i = self.rnd.below(4096)
            return self.lex.opaque(i, nsyl=None)
        return self.lex.root(sem, self.rnd.below(4))

    # -- models ---------------------------------------------------------------------------
    def _proper(self, model, words, sep, lexemes, sems, status, ev, surface):
        c = Candidate(model=model, words=[tuple(w) for w in words], sep=sep, lexemes=lexemes,
                      semantic_ids=[s for s in sems if s], sem_status=status,
                      evidence=[e for e in ev if e], surface=surface)  # fmt: skip
        c.proper_ru = sep.join(ru_word(w) for w in c.words)
        c.proper_en = c.canonical
        return c

    def _sem_root(self):
        m = self.meaning()
        if m is None:
            return None
        sid, st, ev = m
        lx = self.root_for(sid)
        if lx is None:
            return None
        return lx, sid, st, ev

    def compose(self, model: str):
        f = getattr(self, "m_" + model)
        return f()

    def m_bare_root(self):
        r = self._sem_root()
        if not r:
            return None
        lx, sid, st, ev = r
        return self._proper("bare_root", [lx.tokens], "", [lx], [sid], st, [ev], "one_word")

    def m_polysyllabic_root(self):
        lo, hi = self.syl()
        n = max(3, min(5, hi + self.rnd.below(2)))
        if self.force_nsyl:
            n = self.force_nsyl
        lx = self.lex.opaque(self.rnd.below(4096), nsyl=n)
        if lx is None:
            return None
        return self._proper(
            "polysyllabic_root", [lx.tokens], "", [lx], [], "opaque", [], "one_word"
        )

    def m_opaque_ancient(self):
        lx = self.lex.archaic(self.rnd.below(256))
        if lx is None:
            return None
        return self._proper("opaque_ancient", [lx.tokens], "", [lx], [], "opaque", [], "one_word")

    def m_prefix_root(self):
        if not self.prof.prefixes:
            return None
        r = self._sem_root()
        if not r:
            return None
        lx, sid, st, ev = r
        pre = self.rnd.pick(self.prof.prefixes)
        w = junction(pre, lx.tokens, self.prof.ph)
        return self._proper("prefix_root", [w], "", [lx], [sid], st, [ev], "one_word")

    def m_root_suffix(self):
        if not self.prof.suffixes:
            return None
        r = self._sem_root()
        if not r:
            return None
        lx, sid, st, ev = r
        suf = self.rnd.pick(self.prof.suffixes)
        w = junction(lx.tokens, suf, self.prof.ph)
        return self._proper("root_suffix", [w], "", [lx], [sid], st, [ev], "one_word")

    def m_root_pattern(self):
        if not self.prof.ph.templates:
            return None
        r = self._sem_root()
        if not r:
            return None
        lx, sid, st, ev = r
        skel = [t for t in lx.tokens if not is_vowel(t)][:3]
        while len(skel) < 3:
            skel.append(self.rnd.weighted(self.prof.ph.consonants))
        n = 2 + self.rnd.below(2)
        w = self.prof.ph.pattern_word(self.rnd, skel[:n] if n == 2 else skel)
        if not w:
            return None
        return self._proper("root_pattern", [w], "", [lx], [sid], st, [ev], "one_word")

    def _two_roots(self):
        a = self._sem_root()
        b = self._sem_root()
        if not a or not b or a[0].root_id == b[0].root_id:
            return None
        st = (
            "verified"
            if "verified" in (a[2], b[2])
            else ("generic" if "generic" in (a[2], b[2]) else "opaque")
        )
        return a, b, st

    def m_fused_compound(self):
        r = self._two_roots()
        if not r:
            return None
        a, b, st = r
        w = junction(a[0].tokens, b[0].tokens, self.prof.ph)
        return self._proper("fused_compound", [w], "", [a[0], b[0]], [a[1], b[1]], st,
                            [a[3], b[3]], "one_word")  # fmt: skip

    def m_hyphen_compound(self):
        r = self._two_roots()
        if not r:
            return None
        a, b, st = r
        return self._proper("hyphen_compound", [a[0].tokens, b[0].tokens], "-", [a[0], b[0]],
                            [a[1], b[1]], st, [a[3], b[3]], "hyphenated")  # fmt: skip

    def m_spaced_compound(self):
        r = self._two_roots()
        if not r:
            return None
        a, b, st = r
        return self._proper("spaced_compound", [a[0].tokens, b[0].tokens], " ", [a[0], b[0]],
                            [a[1], b[1]], st, [a[3], b[3]], "two_words")  # fmt: skip

    def m_native_descriptor(self):
        """Meaningful root + the native word of the feature type: «Шава-нор»-like, fused."""
        m = self.meaning()
        if m is None or m[0] is None:
            return None
        sid, st, ev = m
        lx = self.root_for(sid)
        tsem = TYPE_SEM.get(self.ctx["feature_type"])
        head = self.lex.root(tsem, 0) if tsem else None
        if lx is None or head is None or lx.root_id == head.root_id:
            return None
        w = junction(lx.tokens, head.tokens, self.prof.ph)
        return self._proper("native_descriptor", [w], "", [lx, head], [sid, tsem], st, [ev],
                            "one_word")  # fmt: skip

    def m_translated_descriptor(self):
        """Fully localised description from a verified property: «Белые горы»."""
        ft = self.ctx["feature_type"]
        if ft == "archipelago":
            n = self.ctx["metrics"].get("n_members")
            if n and 2 <= int(n) <= 12:
                nr, ne = render.numeral(int(n), "ru"), render.numeral(int(n), "en")
                c = Candidate(model="translated_descriptor", words=[], surface="phrase",
                              phrase_ru=f"{nr} {render.plural_islands_ru(int(n))}",
                              phrase_en=f"{ne} Islands", semantic_ids=["many"],
                              sem_status="verified",
                              evidence=[{"predicate": "count", "field": "n_members",
                                         "value": int(n), "rule": "exact count of member islands",
                                         "rule_version": "evidence/1"}])  # fmt: skip
                return c
            return None
        if self.eng.cfg["semantic_weight"] <= 0:
            return None
        m = self.meaning(need_adj=True)
        if m is None or m[1] != "verified":
            return None
        sid, st, ev = m
        s = semantics()[sid]
        g = self.gen
        if ft == "region" and self.ctx.get("term_compound"):
            return None
        gender = self.ctx.get("term_gender", g["gender"]) if ft == "region" else g["gender"]
        adj = s["ru_adj"][gender]
        en = s.get("en_adj") or render.cap(s["en"])
        if ft in ("river", "tributary", "lake"):  # the adjective is the name: «р. Быстрая»
            c = Candidate(model="translated_descriptor", words=[], surface="phrase",
                          proper_ru=adj, proper_en=f"{en} {g['en']}",
                          semantic_ids=[sid], sem_status="verified", evidence=[ev])  # fmt: skip
            c.parts["adjective_name"] = True
            return c
        noun = g["ru"] if ft != "region" else self.ctx.get("term", g["ru"])
        en_noun = g["en"] or self.ctx.get("term_en", "")
        c = Candidate(model="translated_descriptor", words=[], surface="phrase",
                      phrase_ru=f"{adj} {noun}", phrase_en=f"{en} {en_noun}".strip(),
                      semantic_ids=[sid], sem_status="verified", evidence=[ev])  # fmt: skip
        return c

    def m_mixed_descriptor(self):
        """Localised head + a native name: «Врата Ошара»."""
        cat = self.gen["category"]
        heads = self.eng.data["generics"]["mixed_heads"].get(cat)
        if not heads:
            return None
        h = self.rnd.pick(heads)
        r = self._sem_root()
        if not r:
            return None
        lx, sid, st, ev = r
        name = ru_word(lx.tokens)
        gen = render.genitive_ru(name)
        c = self._proper("mixed_descriptor", [lx.tokens], "", [lx], [h["sem"], sid], st, [ev],
                         "phrase")  # fmt: skip
        c.phrase_ru = f"{h['ru']} {gen or name}"
        c.phrase_en = f"{h['en']} {c.proper_en}"
        if self.v21 and h.get("en_v21"):  # «Хребет Ошара» = «Oshar Range», not «Spine of ...»
            c.phrase_en = h["en_v21"].format(name=c.proper_en)
        return c

    def _anchor(self, kinds=None):
        a = self.ctx.get("anchor_feature")
        if not a:
            return None
        rec = self.eng.records.get(a)
        if rec is None or not rec.get("proper_ru") or rec.get("fallback_level", 0) >= 2:
            return None
        if rec.get("derivation_depth", 0) >= 2:  # at most two hops from a root anchor
            return None
        if self.v21:
            if not self.eng.derive_ok(a, rec, self.ctx):
                return None
        elif self.eng.derived_count.get(a, 0) >= self.eng.max_derived(a):
            return None
        if kinds and rec["feature_type"] not in kinds:
            return None
        if not rec.get("words") and not (
            self.ctx["feature_type"] == "basin" and rec.get("proper_ru")
        ):
            return None  # a description («Белые горы») gives no derivable root
        return a, rec

    def m_related_derivative(self):
        """«Келарское озеро», «бассейн Келара»: from the proper name of a real related
        feature (``anchor_feature``)."""
        an = self._anchor()
        if not an:
            return None
        aid, rec = an
        name = rec["proper_ru"]
        g = self.gen
        ft = self.ctx["feature_type"]
        if ft == "region" and self.v21:
            t = self.eng.term_of(self.ctx)
            adj = render.adjective_ru(name, t["gender"]) if t.get("adj_ok") else None
            if adj is not None:  # «Релирская возвышенность», «Вералетское ледниковое плато»
                phrase = f"{adj} {self.ctx['term']}"
            else:
                gen = render.genitive_ru(name)
                if gen is None:
                    return None
                phrase = f"{render.cap(self.ctx['term'])} {gen}"
            en_noun = self.ctx.get("term_en", "")
        elif ft == "region":
            gen = render.genitive_ru(name)
            if gen is None:
                return None
            phrase = f"{render.cap(self.ctx.get('term', 'край'))} {gen}"
            en_noun = self.ctx.get("term_en", "")
        elif ft == "basin":
            gen = render.genitive_ru(name) if rec.get("words") else None
            phrase = f"бассейн {gen}" if gen else f"бассейн реки {name}"
            en_noun = g["en"]
        else:
            adj = render.adjective_ru(name, g["gender"])
            if adj is None:
                return None
            phrase = f"{adj} {g['ru']}"
            en_noun = g["en"]
        c = Candidate(model="related_derivative", words=[tuple(w) for w in rec.get("words", [])],
                      sep=rec.get("sep", ""), surface="phrase",
                      phrase_ru=phrase, phrase_en=f"{rec['proper_en']} {en_noun}".strip(),
                      semantic_ids=[], sem_status="relational", derived_from=aid)  # fmt: skip
        c.proper_ru, c.proper_en = name, rec["proper_en"]
        c.evidence = [{"predicate": "relation", "field": self.ctx.get("anchor_relation", "related"),
                       "value": aid, "rule": "name derived from a related feature",
                       "rule_version": "evidence/1"}]  # fmt: skip
        return c

    def m_directional_pair(self):
        """«Северный Тейр», «Малый Келар»: an adjective of a checked relation + the proper
        name of the referent."""
        an = self._anchor()
        if not an:
            return None
        aid, rec = an
        rel = self.ctx.get("pair")
        if not rel:
            return None
        sid, ev = rel
        s = semantics().get(sid)
        if not s or "ru_adj" not in s:
            return None
        name = rec["proper_ru"]
        if " " in name or "-" in name:
            return None
        if self.v21 and self.ctx["feature_type"] == "tributary" and sid == "small":
            if self.eng.n_small_trib >= self.eng.small_trib_cap:
                return None  # «Малый/Малая + родитель» <= 10 % of tributaries (TZ 2.1 §6)
        if self.v21 and self.ctx["feature_type"] == "region":
            return self._directional_region(an, sid, s, ev)
        gnd = render.gender_ru(name)
        if gnd is None:
            return None
        adj = s["ru_adj"][gnd]
        c = Candidate(model="directional_pair", words=[tuple(w) for w in rec.get("words", [])],
                      sep=rec.get("sep", ""), surface="phrase",
                      phrase_ru=f"{adj} {name}",
                      phrase_en=f"{s.get('en_adj') or render.cap(s['en'])} {rec['proper_en']}",
                      semantic_ids=[sid], sem_status="relational", evidence=[ev],
                      derived_from=aid)  # fmt: skip
        c.proper_ru, c.proper_en = name, rec["proper_en"]
        if self.ctx["feature_type"] in ("river", "tributary"):
            c.parts["adjective_name"] = True  # «р. Малый Келар»
        return c

    def _directional_region(self, an, sid, s, ev):
        """«Западно-Релирская возвышенность» / «Южная низменность Шово», EN «West Relir
        Upland»: the direction is the checked bearing from the parent landmass."""
        aid, rec = an
        name = rec["proper_ru"]
        term = self.ctx["term"]
        t = self.eng.term_of(self.ctx)
        d = load_terms()["directions"].get(sid)
        if d is None:
            return None
        adj = render.adjective_ru(name, t["gender"]) if t.get("adj_ok") else None
        if adj is not None:
            phrase = f"{d['prefix_ru']}-{adj} {term}"
        else:
            gen = render.genitive_ru(name)
            phrase = f"{d['adj_ru'][t['gender']]} {term} {gen or name}"
        c = Candidate(model="directional_pair", words=[tuple(w) for w in rec.get("words", [])],
                      sep=rec.get("sep", ""), surface="phrase", phrase_ru=phrase,
                      phrase_en=f"{d['en']} {rec['proper_en']} {t['en']}",
                      semantic_ids=[sid], sem_status="relational", evidence=[ev],
                      derived_from=aid)  # fmt: skip
        c.proper_ru, c.proper_en = name, rec["proper_en"]
        return c

    def m_symbolic_descriptor(self):
        """Symbolic phrase of the style pack (TZ 2.1 §9.2): «Хребет Безмолвия», «Море
        Вечной Зари», «Безмолвное море». Status ``symbolic``: no physical claim; a noun may
        require or avoid a checked property («Зимы» only for a cold object)."""
        pk = self.eng.pack_for(self.prof) or {}
        sym = pk.get("symbolic") or {}
        ft = self.ctx["feature_type"]
        g = self.gen
        heads = (pk.get("symbolic_heads") or {}).get(ft) or [
            {"ru": g["ru"], "gender": g["gender"], "en": g["en"]}
        ]
        head = self.rnd.pick(heads)

        def fits(x):
            if x.get("types") and ft not in x["types"]:
                return False
            if any(not self.eng.evidence(self.ctx, p) for p in x.get("require", ())):
                return False
            return not any(self.eng.evidence(self.ctx, p) for p in x.get("avoid", ()))

        nouns = [n for n in sym.get("nouns", []) if fits(n) and self.eng.sym_noun[n["id"]] < 2]
        adjs = [a for a in sym.get("adjectives", []) if fits(a) and self.eng.sym_adj[a["id"]] < 3]
        wa = 1.0 if adjs else 0.0
        form = self.rnd.weighted([(0, 0.45 * wa), (1, 0.35), (2, 0.20 * wa)])
        hru, hen = render.cap(head["ru"]), head["en"]
        ids = []
        if form in (0, 1):
            if not nouns:
                return None
            n = self.rnd.pick(nouns)
            ids.append(("noun", n["id"]))
            the = "the " if n.get("article") else ""
            if form == 0:
                a = self.rnd.pick(adjs)
                ids.append(("adj", a["id"]))
                ru = f"{hru} {a['gen'][n['gender']]} {n['gen']}"
                en = f"{hen} of {the}{a['en']} {n['en']}"
            else:
                ru = f"{hru} {n['gen']}"
                en = f"{hen} of {the}{n['en']}"
        else:
            a = self.rnd.pick(adjs)
            ids.append(("adj", a["id"]))
            ru = f"{a['nom'][head['gender']]} {head['ru']}"
            en = f"{a['en']} {hen}"
        c = Candidate(model="symbolic_descriptor", words=[], surface="phrase", phrase_ru=ru,
                      phrase_en=en, semantic_ids=[f"symbolic:{k}:{i}" for k, i in ids],
                      sem_status="symbolic")  # fmt: skip
        c.parts["symbolic_ids"] = ids
        return c


#: Toponymy 2.1 evidence of meanings whose v2 predicate was too weak: «Пепельный» needs real
#: tephra on the object, not one (often submarine) volcano (TZ 2.1 §7)
V21_EVIDENCE = {"ash": "tephra"}


def available(model: str, job: Job) -> bool:
    p = job.prof
    ft = job.ctx["feature_type"]
    if model == "prefix_root":
        return bool(p.prefixes)
    if model == "root_suffix":
        return bool(p.suffixes)
    if model == "root_pattern":
        return bool(p.ph.templates)
    if model == "related_derivative":
        ok = ft in RELATED_TYPES and bool(job.ctx.get("anchor_feature"))
        return ok and (not job.v21 or job._anchor() is not None)
    if model == "directional_pair":
        ok = bool(job.ctx.get("anchor_feature") and job.ctx.get("pair"))
        return ok and (not job.v21 or job._anchor() is not None)
    if model == "symbolic_descriptor":
        return False  # Toponymy 2.1 draws it apart, at the pack's share (engine._symbolic)
    if model == "mixed_descriptor":
        return job.gen["category"] in job.eng.data["generics"]["mixed_heads"]
    if model == "translated_descriptor":
        return ft != "continent"
    if model == "native_descriptor":
        return TYPE_SEM.get(ft) is not None
    return True


def model_weights(job: Job) -> list:
    """Start weights of models (TZ §9 group weights spread over applicable models), times the
    profile's bias and a soft penalty for constructions that already dominate the world."""
    g = job.eng.data["generics"]["category_weights"][job.gen["category"]]
    by_group: dict = {}
    for m, grp in MODELS.items():
        if available(m, job):
            by_group.setdefault(grp, []).append(m)
    tot = sum(g[k] for k in by_group)
    out = []
    sd = job.eng.cfg["structural_diversity"]
    for grp, ms in by_group.items():
        if g[grp] <= 0:
            continue
        for m in ms:
            w = g[grp] / tot / len(ms) * job.prof.model_bias.get(m, 1.0)
            if job.v21:
                pk = job.eng.pack_for(job.prof) or {}
                w *= pk.get("model_bias", {}).get(m, 1.0)
                w *= pk.get("type_model_bias", {}).get(job.ctx["feature_type"], {}).get(m, 1.0)
            share = job.eng.model_share(m)
            if share is not None:
                w /= 1.0 + 6.0 * sd * max(0.0, share - 0.22)
            if m == "related_derivative":
                w *= 0.4 + 1.6 * job.eng.cfg["related_name_weight"]
            if grp == "descriptor" and m != "native_descriptor":
                w *= 0.3 + 1.4 * job.eng.cfg["semantic_weight"]
            out.append((m, w))
    if not out:  # no applicable model of the category (e.g. a basin without its river)
        out = [("bare_root", 1.0), ("polysyllabic_root", 1.0)]
    return out


def score(c: Candidate, job: Job) -> float:
    eng = job.eng
    ft = job.ctx["feature_type"]
    # phonology: valid by construction; fewer consonant clusters read more natural
    clusters = 0
    for w in c.words:
        run = 0
        for t in w:
            run = 0 if is_vowel(t) else run + 1
            clusters += run >= 2
    phon = max(0.0, 1.0 - 0.12 * clusters)
    sem = {"verified": 1.0, "relational": 0.9, "generic": 0.8, "opaque": 0.65,
           "symbolic": 0.75}[c.sem_status]  # fmt: skip
    lo, hi = job.syl()
    sb = eng.cfg["short_name_bias"]
    n = c.nsyl if c.words else 2
    if c.phrase_ru is not None and not c.words:
        tfit = 0.8
    else:
        dev = max(0, lo - n, n - hi)
        tfit = max(0.0, 1.0 - 0.3 * dev - 0.08 * sb * max(0, n - lo))
        lr = job.eng.len_range(job.prof, ft) if job.v21 and c.words else None
        if lr:  # letters of the proper name without the geographic head (TZ 2.1 §5)
            nl = sum(len(lat(w)) for w in c.words)
            ldev = max(0, lr[0] - nl, nl - lr[1])
            tfit = 0.5 * tfit + 0.5 * max(0.0, 1.0 - 0.15 * ldev)
    prof = min(1.0, job.prof.model_bias.get(c.model, 1.0) / 2.0 + 0.4)
    key_end = eng.ending_key(c)
    end_share = eng.ending_share(key_end)
    div = 1.0 - min(1.0, end_share / 0.10)
    ms = eng.model_share(c.model) or 0.0
    div = 0.6 * div + 0.4 * (1.0 - min(1.0, ms / 0.45))
    dissim = eng.dissimilarity(c, job)
    longest = max((len(lat(w)) for w in c.words), default=6)
    read = max(0.0, 1.0 - 0.08 * max(0, longest - 9))
    s = (SCORE_W["phon"] * phon + SCORE_W["sem"] * sem + SCORE_W["type"] * tfit
         + SCORE_W["profile"] * prof + SCORE_W["dissim"] * dissim + SCORE_W["div"] * div
         + SCORE_W["read"] * read)  # fmt: skip
    return round(s, 6)


def entropy(counts: dict, m: int) -> float:
    tot = sum(counts.values())
    if tot <= 0 or m <= 1:
        return 0.0
    h = -sum(v / tot * math.log2(v / tot) for v in counts.values() if v)
    return h / math.log2(m)
