"""Language families and profiles of Toponymy 2.0 (TZ §5): Family -> Profile.

The world's name seed picks a subset of the 12 archetypes as family bases and derives
concrete parameters inside fixed ranges: reweighted and partly replaced sounds, shifted
syllable shapes, one or two family sound rules. Profiles inherit the family phonology and
add their own rules, jitter and, sometimes, a blend of a second archetype. Profiles are
internal styles of names, not peoples or real languages."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

from .data import load
from .phonology import RULES, Phonology, apply_rules, inventory
from .rng import Rand

#: ids of the 14 origin models (TZ §8) and their groups (TZ §9 table)
MODELS = {
    "bare_root": "independent",
    "polysyllabic_root": "independent",
    "opaque_ancient": "independent",
    "prefix_root": "morph",
    "root_suffix": "morph",
    "root_pattern": "morph",
    "fused_compound": "compound",
    "hyphen_compound": "compound",
    "spaced_compound": "compound",
    "native_descriptor": "descriptor",
    "translated_descriptor": "descriptor",
    "mixed_descriptor": "descriptor",
    "related_derivative": "relational",
    "directional_pair": "relational",
}
_FAMILY_RULES = ("final_devoicing", "intervocalic_voicing", "a_to_o", "e_to_i", "palatalisation",
                 "lenition", "final_vowel_drop", "h_drop", "nasal_assimilation", "w_to_v",
                 "o_to_u", "u_to_o")  # fmt: skip


def _pairs(d: dict, split=False) -> list:
    out = []
    for k in sorted(d):
        if d[k] > 0:
            out.append((tuple(k.split()) if split else k, float(d[k])))
    return out


@dataclass
class Profile:
    id: str
    family_id: str
    archetype: str
    blend: str | None
    ph: Phonology
    prefixes: list
    suffixes: list
    model_bias: dict
    params: dict = field(default_factory=dict)
    style: str | None = None  # style pack of the family (Toponymy 2.1); None in v2

    def summary(self) -> dict:
        return {
            "profile_id": self.id,
            "family_id": self.family_id,
            "archetype": self.archetype,
            "blend": self.blend,
            "rules": list(self.ph.rules),
            "consonants": [c for c, _ in self.ph.consonants],
            "vowels": [v for v, _ in self.ph.vowels],
            "patterns": dict(self.ph.patterns),
            "syllables": {str(k): w for k, w in self.ph.syllables},
            "prefixes": [" ".join(p) for p in self.prefixes],
            "suffixes": [" ".join(s) for s in self.suffixes],
            "model_bias": dict(self.model_bias),
            "style": self.style,
        }


@dataclass
class Family:
    id: str
    archetype: str
    ph: Phonology
    profiles: list = field(default_factory=list)
    style: str | None = None


def _jitter(rnd: Rand, pairs, lo=0.5, hi=1.6):
    return [(k, w * rnd.uniform(lo, hi)) for k, w in pairs]


def _phonology_from(ar: dict, rnd: Rand, strength: float) -> Phonology:
    C, V = inventory()
    cons = _jitter(rnd, _pairs(ar["consonants"]), 1 - 0.5 * strength, 1 + 0.6 * strength)
    # replace up to two consonants by others of the inventory (world-to-world variety)
    pool = [c for c in sorted(C) if c not in dict(cons)]
    for _ in range(rnd.below(3) if strength > 0.5 else 0):
        if pool and len(cons) > 8:
            i = rnd.below(len(cons))
            cons[i] = (pool.pop(rnd.below(len(pool))), cons[i][1])
    vow = _jitter(rnd, _pairs(ar["vowels"]), 0.6, 1.5)
    ons = [(k, w) for k, w in _pairs(ar["onsets"], split=True) if k]
    cod = _jitter(rnd, _pairs(ar["codas"], split=True), 0.6, 1.5)
    pats = _jitter(rnd, _pairs(ar["patterns"]), 0.6, 1.5)
    syl = [(int(k), w) for k, w in _jitter(rnd, _pairs(ar["syllables"]), 0.7, 1.4)]
    forbid = {tuple(x.split()) for x in ar.get("forbid", [])}
    ok_cons = {c for c, _ in cons}
    ons = [(k, w) for k, w in ons if all(t in ok_cons or t in C for t in k)]
    return Phonology(
        consonants=cons,
        vowels=vow,
        onsets=ons,
        codas=cod,
        patterns=pats,
        syllables=syl,
        harmony=ar.get("harmony"),
        forbid=forbid,
        max_cluster=max(1, int(ar.get("max_onset", 1)), int(ar.get("max_coda", 1))),
        templates=[list(t) for t in ar.get("vowel_templates", [])],
        link_vowel=max(vow, key=lambda x: x[1])[0] if vow else "a",
    )


def _morphemes(lst) -> list:
    return [tuple(m.split()) for m in lst]


def plan_sizes(n_named: int, mode: str, profile_diversity: float) -> tuple[int, int]:
    """Number of families and profiles: 2-4 / 3-8 for a small world, 4-9 / 10-28 for a large
    one (TZ §5.1 start values), scaled by the number of named objects."""
    pd = min(max(profile_diversity, 0.0), 1.0)
    if mode == "single_family":
        return 1, max(2, min(8, round(2 + pd * 4 + math.log2(1 + n_named / 60))))
    scale = math.log2(1 + n_named / 30.0)
    fam = round(1.5 + scale * (0.55 + 0.6 * pd))
    fam = max(2, min(9, fam))
    prof = round(fam * (1.4 + 1.6 * pd))
    prof = max(fam, min(28, prof, max(3, n_named // 10)))
    return fam, max(fam, prof)


def apportion(n: int, weights: dict) -> dict:
    """Largest-remainder split of ``n`` families over components; every component with a
    weight gets at least one family when ``n`` allows it (TZ 2.1 §9.3)."""
    comps = [c for c in weights if weights[c] > 0]
    tot = sum(weights[c] for c in comps) or 1.0
    exact = {c: n * weights[c] / tot for c in comps}
    out = {c: int(exact[c]) for c in comps}
    if n >= len(comps):
        for c in comps:
            out[c] = max(out[c], 1)
    while sum(out.values()) > n:
        c = max(comps, key=lambda c: (out[c] - exact[c], -comps.index(c)))
        out[c] -= 1
    while sum(out.values()) < n:
        c = max(comps, key=lambda c: (exact[c] - out[c], -comps.index(c)))
        out[c] += 1
    return out


def build(name_seed: str, n_named: int, mode: str = "regional_hybrid",
          profile_diversity: float = 0.75, archetypes: dict | None = None,
          components: list | None = None, min_families: int = 0) -> list[Family]:  # fmt: skip
    """Families with their profiles for a world (deterministic in ``name_seed``).

    v2: the 12 base archetypes. Toponymy 2.1: ``archetypes`` of a pure style pack, or
    ``components`` ``[(style_id, archetypes, weight)]`` of a mixed pack (each family belongs
    to one component; blends stay inside it)."""
    n_fam, n_prof = plan_sizes(n_named, mode, profile_diversity)
    if min_families and mode != "single_family":
        n_fam = max(n_fam, min_families)
        n_prof = max(n_prof, n_fam)
    rnd = Rand(name_seed, "world", "families")
    style_of: dict = {}
    if components:
        arch = {}
        pool_of = {}
        for sid, a, _w in components:
            arch.update(a)
            pool_of[sid] = sorted(a)
            for k in a:
                style_of[k] = sid
        quota = apportion(n_fam, {sid: w for sid, _a, w in components})
        bases = []
        for sid, _a, _w in components:
            order = Rand(name_seed, "world", "families", sid).shuffled(pool_of[sid])
            bases += [order[i % len(order)] for i in range(quota.get(sid, 0))]
        bases = rnd.shuffled(bases)
    else:
        arch = archetypes if archetypes is not None else load()["archetypes"]
        order = rnd.shuffled(sorted(arch))
        bases = [order[i % len(order)] for i in range(n_fam)]
    fams = []
    for i, a in enumerate(bases):
        fr = Rand(name_seed, "family", i)
        ph = _phonology_from(arch[a], fr, 0.4 + 0.6 * profile_diversity)
        ph.rules = [r for r in fr.shuffled(_FAMILY_RULES)[: 1 + fr.below(2)]]
        fams.append(Family(id=f"family_{i + 1:02d}", archetype=a, ph=ph, style=style_of.get(a)))
    # profiles: at least one per family, the rest spread by a deterministic draw
    counts = [1] * n_fam
    for _ in range(n_prof - n_fam):
        counts[rnd.below(n_fam)] += 1
    for fi, fam in enumerate(fams):
        others = pool_of[fam.style] if components else sorted(arch)
        for j in range(counts[fi]):
            pr = Rand(name_seed, "profile", fam.id, j)
            base = arch[fam.archetype]
            blend = None
            src = dict(base)
            if j > 0 and pr.chance(0.35 + 0.3 * profile_diversity):
                cand = [o for o in others if o != fam.archetype]
                if cand:
                    blend = pr.pick(cand)
                    src = _blend(base, arch[blend], pr.uniform(0.15, 0.35))
            ph = _phonology_from(src, pr, 0.3 + 0.5 * profile_diversity)
            # family sound rules are shared; a profile adds 0-2 of its own (branch identity)
            extra = [r for r in pr.shuffled(_FAMILY_RULES) if r not in fam.ph.rules]
            ph.rules = list(fam.ph.rules) + extra[: pr.below(3) if j > 0 else pr.below(2)]
            pre = _morphemes(
                base.get("prefixes", []) + (arch[blend].get("prefixes", []) if blend else [])
            )
            suf = _morphemes(
                base.get("suffixes", []) + (arch[blend].get("suffixes", []) if blend else [])
            )
            # every profile also gets 2-4 own short morphemes from its phonology
            for k in range(2 + pr.below(3)):
                m = _short_morpheme(ph, Rand(name_seed, "morph", fam.id, j, k))
                if m:
                    suf.append(m)
            if not pre and pr.chance(0.25):
                m = _short_morpheme(ph, Rand(name_seed, "prefix", fam.id, j))
                if m:
                    pre.append(m)
            bias = dict(base.get("model_bias", {}))
            if blend:
                for k, v in arch[blend].get("model_bias", {}).items():
                    bias[k] = bias.get(k, 1.0) * (1 + (v - 1) * 0.4)
            if not ph.templates and (blend == "root_pattern" or pr.chance(0.15)):
                ph.templates = [[ph.vowel(pr), ph.vowel(pr)] for _ in range(4)]
            fam.profiles.append(
                Profile(
                    id=f"{fam.id}{chr(ord('a') + j)}",
                    family_id=fam.id,
                    archetype=fam.archetype,
                    blend=blend,
                    ph=ph,
                    prefixes=[p for p in dict.fromkeys(pre)],
                    suffixes=[s for s in dict.fromkeys(suf)],
                    model_bias=bias,
                    style=fam.style,
                )
            )
    return fams


def _blend(a: dict, b: dict, share: float) -> dict:
    out = dict(a)
    for key in ("consonants", "vowels", "patterns", "codas", "onsets"):
        m = {k: v * (1 - share) for k, v in a[key].items()}
        sb = sum(b[key].values()) or 1.0
        sa = sum(a[key].values()) or 1.0
        for k, v in b[key].items():
            m[k] = m.get(k, 0.0) + v * share * sa / sb
        out[key] = m
    return out


def _short_morpheme(ph: Phonology, rnd: Rand) -> tuple:
    """A suffix-like morpheme: V, VC or CV from the profile sounds."""
    shape = rnd.pick(("VC", "VC", "V", "CV", "VCV"))
    out = []
    for s in shape:
        out.append(ph.vowel(rnd) if s == "V" else rnd.weighted(ph.consonants))
    return tuple(apply_rules(tuple(out), [r for r in ph.rules if r in RULES]))


def all_profiles(fams) -> list[Profile]:
    return [p for f in fams for p in f.profiles]
