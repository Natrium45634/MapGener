"""Place names: continents, mountains, rivers, lakes, seas, oceans, deserts, glaciers.

Names come from the seed (the same world always has the same names) and are built from
syllables in Latin script, like the names of plates and landmasses; :func:`ru` writes them
in Cyrillic for the Russian interface. Positions are world km; nothing is stored in the
project — the names are derived on demand and cached on the project object.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from .rng import Stream

_START = ("Ar", "Bal", "Cor", "Dar", "El", "Fen", "Gor", "Hal", "Is", "Kar", "Lor", "Mar",
          "Nar", "Or", "Pel", "Ran", "Sar", "Tor", "Ul", "Var", "Zel", "Ast", "Bor", "Kel",
          "Mir", "Ost", "Tal", "Vel", "Sev", "Dol")  # fmt: skip
_MID = ("a", "e", "i", "o", "u", "an", "en", "ar", "or", "el", "il", "ur", "a", "e")
_END = {
    "mountains": ("rat", "gar", "dun", "kar", "tor", "grim", "vash", "drak", "zan", "ket"),
    "river": ("na", "va", "ra", "la", "ya", "sa", "da", "ka", "ta", "ma"),
    "lake": ("ny", "ra", "via", "ja", "ka", "el", "in", "ol"),
    "sea": ("is", "ys", "ane", "ria", "ion", "ea", "os", "ara"),
    "ocean": ("ic", "ian", "ar", "ean", "is"),
    "desert": ("hab", "sur", "rak", "zid", "dum", "hal", "kesh", "tar"),
    "ice": ("heim", "vik", "fjel", "gard", "brek", "strand"),
    "plain": ("ovia", "esh", "ana", "eta", "ond", "avia", "il", "uta"),
}


@dataclass
class Label:
    kind: str  # ocean, sea, landmass, mountains, desert, ice, lake, river
    name: str  # Latin script
    x_km: float
    y_km: float
    #: Rough size of the feature, km (decides from which zoom the label is shown).
    size_km: float
    ref: int = -1  # id of the feature in its own table
    #: Text direction, degrees (rivers follow their line; kept within -90..90, readable).
    angle: float = 0.0
    #: Larger first among labels of one kind (rivers: mean discharge).
    priority: float = 0.0
    #: Map title of the Toponymy 2.0 registry (generic term included), when v2 is active.
    display_ru: str | None = None
    #: English / Latin form of a v2 name (exports), when v2 is active.
    name_en: str | None = None

    @property
    def title_ru(self) -> str:
        if self.display_ru:
            return self.display_ru
        return f"{_PREFIX_RU[self.kind]}{ru(self.name)}{_SUFFIX_RU[self.kind]}"


_PREFIX_RU = {"ocean": "", "sea": "море ", "landmass": "", "mountains": "горы ",
              "desert": "пустыня ", "ice": "ледник ", "lake": "оз. ", "river": "р. "}  # fmt: skip
_SUFFIX_RU = {"ocean": " океан", "sea": "", "landmass": "", "mountains": "", "desert": "",
              "ice": "", "lake": "", "river": ""}  # fmt: skip

_DIGRAPHS = (("sch", "ш"), ("th", "т"), ("sh", "ш"), ("ch", "ч"), ("ph", "ф"), ("qu", "кв"),
             ("ou", "у"), ("ia", "ия"), ("ja", "я"), ("ju", "ю"), ("ya", "я"), ("yu", "ю"),
             ("ye", "е"), ("ck", "к"), ("ea", "еа"), ("kh", "х"), ("zh", "ж"),
             ("ts", "ц"))  # fmt: skip
_LETTERS = dict(
    zip(
        "abcdefghijklmnopqrstuvwxyz",
        "а б к д е ф г х и дж к л м н о п к р с т у в в кс й з".split(),
        strict=True,
    )
)


_CYR = re.compile("[\u0400-\u04ff]")


def ru(name: str) -> str:
    """Latin fantasy name in Cyrillic: «Pelomund» → «Пеломунд».

    A name already in Cyrillic (a Toponymy 2.0 name, «бассейн реки Анир») is returned as is;
    legacy names are Latin only, so their transliteration is unchanged."""
    if _CYR.search(str(name)):
        return str(name)
    out = []
    for word in str(name).split(" "):
        if word.isdigit():
            out.append(word)
            continue
        low = word.lower()
        res, i = "", 0
        while i < len(low):
            for a, b in _DIGRAPHS:
                if low.startswith(a, i):
                    res += b
                    i += len(a)
                    break
            else:
                res += _LETTERS.get(low[i], low[i])
                i += 1
        out.append(res[:1].upper() + res[1:])
    return " ".join(out)


def make_names(seed: str, kind: str, count: int) -> list[str]:
    """``count`` distinct names of one kind (deterministic per seed)."""
    stream = Stream(seed, f"names/{kind}")
    ends = _END.get(kind, _END["sea"])
    out, used = [], set()
    for i in range(count):
        for _attempt in range(6):
            name = _START[stream.integer(len(_START))]
            if stream.integer(3) > 0:
                name += _MID[stream.integer(len(_MID))]
            name += ends[stream.integer(len(ends))]
            if name not in used:
                break
        else:
            name = f"{name} {i + 1}"
        used.add(name)
        out.append(name)
    return out


def place_labels(project, legacy: bool = False) -> list[Label]:
    """Every named feature of the window, cached on the project.

    With Toponymy 2.0 active the names and map titles come from its registry; ``legacy``
    gives the names of the legacy generator (the v2 adapter reads them as the old names)."""
    attr = "_place_labels_legacy" if legacy else "_place_labels"
    cached = getattr(project, attr, None)
    if cached is not None:
        return cached
    labels = _build(project, legacy)
    # names chosen in the name registry (6.1.3: manual renames, applied regenerations)
    from .toponymy.registry import label_override

    for lab in labels:
        if lab.kind != "river":  # river names belong to the 6.1.2 river identities
            name = label_override(project, lab.kind, lab.ref)
            if name:
                lab.name = name
    if not legacy:
        from .toponymy.v2.api import record_for_label

        for lab in labels:
            rec = record_for_label(project, lab.kind, lab.ref)
            if rec and not rec.get("fallback_unresolved"):
                lab.name = rec.get("proper_display_ru") or rec["display_names"]["ru"]
                lab.display_ru = rec.get("label_ru") or rec["display_names"]["ru"]
                lab.name_en = rec["display_names"].get("en")
    try:
        setattr(project, attr, labels)
    except AttributeError:
        pass
    return labels


def feature_names(project) -> dict:
    """``{kind: {ref: Latin name}}`` for the hex panel."""
    out: dict = {}
    for lab in place_labels(project):
        out.setdefault(lab.kind, {})[lab.ref] = lab.name
    return out


def _build(project, legacy: bool = False) -> list[Label]:
    p = project
    seed = p.config.seed
    lay = p.layout
    cx, cy = lay.centers()
    labels: list[Label] = []

    # -- land masses (names exist since v2); labels go on the visible part ------------------
    lands = p.hist.landmasses if p.hist is not None else (p.geo.landmasses if p.geo else [])
    land_id = p.layer("landmass_id") if (p.hist is not None or p.geo is not None) else None
    centre = _visible_centres(land_id, cx, cy) if land_id is not None else {}
    for m in lands:
        area = float(m.get("area_km2", 0.0))
        at = centre.get(int(m["id"]))
        if area <= 0 or at is None:
            continue
        labels.append(Label("landmass", m["name"], at[0], at[1], area**0.5, int(m["id"])))

    # -- mountain systems --------------------------------------------------------------------
    if p.hist is not None:
        systems = list((p.hist.plan or {}).get("systems", []))
        names = make_names(seed, "mountains", len(systems))
        centre = _visible_centres(p.hist.layers["mountain_system_id"], cx, cy)
        for s, name in zip(systems, names, strict=True):
            at = centre.get(int(s["id"]))
            if at is None:
                continue
            size = max(float(s.get("length_km", 0.0)), float(s.get("area_km2", 0.0)) ** 0.5)
            labels.append(Label("mountains", name, at[0], at[1], size, int(s["id"])))

    # -- oceans and seas: open water far from land ------------------------------------------------
    sea = None
    if p.hydro is not None and "ocean_mask" in p.hydro.layers:
        sea = p.hydro.layers["ocean_mask"]
    elif p.geo is not None:
        sea = ~p.geo.layers["land_mask"]
    if sea is not None and sea.any() and (~sea).any():
        dist = ndimage.distance_transform_edt(sea) * lay.spacing_km
        labels += _open_water(seed, dist, cx, cy, lay.spacing_km)

    # -- lakes ---------------------------------------------------------------------------------
    if p.hydro is not None:
        lake_id = p.hydro.layers["lake_id"]
        big = [lk for lk in p.hydro.lakes if lk["cells"] >= 3]
        names = make_names(seed, "lake", len(big))
        for lk, name in zip(big, names, strict=True):
            m = lake_id == lk["id"]
            if m.any():
                labels.append(Label("lake", name, float(cx[m].mean()), float(cy[m].mean()),
                                    float(lk["area_km2"]) ** 0.5, int(lk["id"])))  # fmt: skip
        labels += _rivers(seed, p, legacy)

    # -- deserts and glaciers (v5.0) --------------------------------------------------------------
    bio = getattr(p, "biomes", None)
    if bio is not None:
        from .biomes.registry import BIOMES

        fam = np.array([b.family for b in BIOMES])
        dom = bio.layers["dominant_land_biome"]
        for kind, family, min_hexes in (("desert", "desert", 40), ("ice", "ice", 25)):
            mask = fam[dom] == family
            labels += _regions(seed, kind, mask, cx, cy, lay, min_hexes)
    return labels


def _visible_centres(ids: np.ndarray, cx, cy) -> dict[int, tuple[float, float]]:
    """Label point of every id visible in the window: its member hex nearest the centroid."""
    ids = np.asarray(ids).ravel()
    ok = ids >= 0
    if not ok.any():
        return {}
    x, y, i = cx.ravel()[ok], cy.ravel()[ok], ids[ok].astype(np.int64)
    n = np.bincount(i)
    mx = np.bincount(i, x) / np.maximum(n, 1)
    my = np.bincount(i, y) / np.maximum(n, 1)
    d = (x - mx[i]) ** 2 + (y - my[i]) ** 2
    order = np.lexsort((d, i))
    first = order[np.r_[True, i[order][1:] != i[order][:-1]]]
    return {int(i[k]): (float(x[k]), float(y[k])) for k in first}


def _open_water(seed, dist, cx, cy, spacing_km) -> list[Label]:
    """Seas and oceans at the far-from-land points (non-maximum suppression)."""
    out = []
    # candidates: local maxima of the distance to land (centres of open water bodies)
    peak = (dist == ndimage.maximum_filter(dist, size=5)) & (dist > 0)
    cand = np.flatnonzero(peak)
    flat = cand[np.argsort(-dist.flat[cand])]
    taken: list[tuple[float, float, float]] = []
    names_ocean = make_names(seed, "ocean", 12)
    names_sea = make_names(seed, "sea", 40)
    for idx in flat[:20000]:
        d = float(dist.flat[idx])
        if d < max(250.0, 4 * spacing_km):
            break
        x, y = float(cx.flat[idx]), float(cy.flat[idx])
        # a new body of water must lie outside the circles of the larger ones already named
        if any((x - a) ** 2 + (y - b) ** 2 < max(1.1 * r, 2.0 * d) ** 2 for a, b, r in taken):
            continue
        taken.append((x, y, d))
        # keep the label inside the window (the far-from-land point may be on its edge)
        b_x0, b_x1 = float(cx.min()), float(cx.max())
        b_y0, b_y1 = float(cy.min()), float(cy.max())
        mx, my = 0.08 * (b_x1 - b_x0), 0.06 * (b_y1 - b_y0)
        x = min(max(x, b_x0 + mx), b_x1 - mx)
        y = min(max(y, b_y0 + my), b_y1 - my)
        ocean = d >= 900.0
        pool = names_ocean if ocean else names_sea
        k = sum(1 for lab in out if (lab.kind == "ocean") == ocean)
        if k >= len(pool):
            continue
        out.append(Label("ocean" if ocean else "sea", pool[k], x, y, 2.0 * d, k))
    return out


def _rivers(seed, p, legacy: bool = False) -> list[Label]:
    """Every named river of the hydrography (TZ 6.1.2 §7.2): the label lies along a smooth
    part of the main stem, readable left to right; long rivers repeat it at a fixed
    distance, shown only when that stretch is long enough on screen."""
    from .hydrography import get_hydrography

    hg = get_hydrography(p)
    if hg is None:
        return []
    out = []
    for r in hg.rivers:
        name = hg.display_name(r["id"], legacy=legacy)
        if not name:
            continue
        xs = np.concatenate([hg.reaches[k]["xs"] for k in r["trunk"]])
        ys = np.concatenate([hg.reaches[k]["ys"] for k in r["trunk"]])
        if xs.size < 2:
            continue
        seg = np.hypot(np.diff(xs), np.diff(ys))
        s_cum = np.concatenate(([0.0], np.cumsum(seg)))
        total = float(s_cum[-1])
        if total <= 0:
            continue
        step = max(600.0, total / 4.0)
        marks = [0.5 * total] if total < 2 * step else list(np.arange(0.5 * step, total, step))
        for i, at in enumerate(marks):
            j = int(np.clip(np.searchsorted(s_cum, at), 1, xs.size - 1))
            # direction over a window of the line around the label (smooth, not one segment)
            j0 = int(np.searchsorted(s_cum, max(at - 0.12 * min(total, step), 0.0)))
            j1 = int(np.clip(np.searchsorted(s_cum, min(at + 0.12 * min(total, step), total)),
                             0, xs.size - 1))  # fmt: skip
            dx, dy = xs[j1] - xs[j0], ys[j1] - ys[j0]
            ang = float(np.degrees(np.arctan2(dy, dx))) if (dx or dy) else 0.0
            if ang > 90.0:
                ang -= 180.0
            elif ang < -90.0:
                ang += 180.0
            t = (at - s_cum[j - 1]) / max(seg[j - 1], 1e-9)
            x = float(xs[j - 1] + t * (xs[j] - xs[j - 1]))
            y = float(ys[j - 1] + t * (ys[j] - ys[j - 1]))
            size = total if i == 0 else step
            out.append(Label("river", name, x, y, size, int(r["id"]), ang, float(r["q_m3s"])))
    return out


def _regions(seed, kind, mask, cx, cy, lay, min_hexes) -> list[Label]:
    lab, n = ndimage.label(mask)
    if n == 0:
        return []
    sizes = np.bincount(lab.ravel())[1:]
    order = [i + 1 for i in np.argsort(-sizes) if sizes[i] >= min_hexes][:20]
    names = make_names(seed, kind, len(order))
    out = []
    for comp, name in zip(order, names, strict=True):
        m = lab == comp
        area = float(m.sum()) * lay.hex_area_km2
        # the label goes on the member hex nearest the centroid (concave shapes)
        x0, y0 = cx[m].mean(), cy[m].mean()
        d = (cx[m] - x0) ** 2 + (cy[m] - y0) ** 2
        i = int(np.argmin(d))
        out.append(Label(kind, name, float(cx[m][i]), float(cy[m][i]), area**0.5, int(comp)))
    return out


def river_system_of_segment(project) -> dict[int, int]:
    """``{river segment id: river system id}`` of the legacy v4 table (kept for old code)."""
    cached = getattr(project, "_segment_system", None)
    if cached is not None:
        return cached
    up: dict[int, list[int]] = {}
    for s in project.hydro.rivers:
        if s["next_segment"] >= 0:
            up.setdefault(s["next_segment"], []).append(s["id"])
    out = {}
    for r in project.hydro.river_systems:
        stack = [r["mouth_segment"]]
        while stack:
            sid = stack.pop()
            out[sid] = r["id"]
            stack.extend(up.get(sid, []))
    try:
        project._segment_system = out
    except AttributeError:
        pass
    return out


def river_at(project, col: int, row: int) -> int | None:
    """Index of the river (hydrography 6.1.2) flowing through the hex, if any."""
    if project.hydro is None:
        return None
    from .hydrography import get_hydrography

    hg = get_hydrography(project)
    if hg is None:
        return None
    r = int(hg.reach_of_cell[row * project.layout.width + col])
    return None if r < 0 else int(hg.reaches[r]["river"])


def river_name_at(project, col: int, row: int) -> str | None:
    """Cyrillic name of the river flowing through the hex; an unnamed tributary gives the
    name of the nearest named river downstream («приток р. …»)."""
    k = river_at(project, col, row)
    if k is None:
        return None
    from .hydrography import get_hydrography

    hg = get_hydrography(project)
    name = hg.display_name(k)
    if name:
        return ru(name)
    j = hg.rivers[k]["parent"]
    while j >= 0:
        nm = hg.display_name(j)
        if nm:
            return f"приток р. {ru(nm)}"
        j = hg.rivers[j]["parent"]
    return None
