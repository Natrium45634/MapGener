"""Polar Systems & Cryolandscape 2.1 §4.4-4.6: regional organisation of the cold-barren
sub-types, the cartographic hierarchy and the fragmentation diagnostics.

Four things are kept apart (§4.4):

1. physical fractions and predicates (``classify``),
2. the ecological parent (the 5.0 biome; never changed here),
3. the confirmed sub-type of a patch with its area (``catalog`` records; exact areas),
4. the cartographic display id of a hex and its connected component (this module).

Only the first three carry physical meaning. The display stages are:

* ``raw`` - the per-hex dominant confirmed class (>= 55 % of the hex land, else mixed);
* ``regional`` - inside a causal region (one parent, one geological province, one land
  mass, connected through real hex neighbours) a *framework* class (bedrock, blocks, gravel,
  moraine, fine ground, sand, pavement) is shown by the region's area-dominant framework
  class, but only on hexes where that class is physically eligible; linear / basin facies
  (outwash, river gravel, lake silt, salt, talus) always keep their own hexes; nothing is
  dilated and an unknown hex stays unknown;
* ``detail`` - the raw labels (every confirmed dominant at any zoom).

Switching stages never reclassifies and never changes a physical field or an area.
"""

from __future__ import annotations

import numpy as np

from . import registry as R
from .catalog import MIXED, build
from .classify import ALPINE_COLD, CONT_COLD, POLAR_BARREN, neighbours

#: framework (regional) classes: large provinces of substrate (§4.4)
FRAMEWORK = (
    "POLAR_BEDROCK_DESERT",
    "POLAR_BLOCKFIELD",
    "POLAR_GRAVEL_DESERT",
    "POLAR_MORAINE_DESERT",
    "POLAR_SILT_CLAY_BARREN",
    "POLAR_SAND_DESERT",
    "POLAR_DEFLATION_PAVEMENT",
    "COLD_CONTINENTAL_BASIN_BARREN",
    "ALPINE_COLD_TALUS_DESERT",
)
#: linear / basin facies: their form is set by a valley, a basin or a slope (§4.4)
LINEAR = (
    "POLAR_OUTWASH_PLAIN",
    "POLAR_ALLUVIAL_GRAVEL",
    "POLAR_LACUSTRINE_SILT",
    "POLAR_SALT_DESERT",
    "POLAR_TALUS_DESERT",
)
#: the parent groups of §4.6 (one graph per parent and scope)
PARENT_GROUPS = {
    "polar_barren": POLAR_BARREN,
    "continental_cold_desert": CONT_COLD,
    "alpine_cold_barren": ALPINE_COLD,
}
#: 2.1 prototype grey of the swatches (§4.5): offsets are taken relative to it
DEMO_PARENT = "#92999E"
#: UI start thresholds of the hex diameter in screen px (§4.5) and their hysteresis
TIER_PX = (4.0, 12.0)
HYSTERESIS = 0.12
SMALL_COMPONENT_PX2 = 16.0
CACHE = "_subbiome_regions"


# -- colour -------------------------------------------------------------------------------------
def _hex_rgb(s: str) -> np.ndarray:
    s = s.lstrip("#")
    return np.array([int(s[i : i + 2], 16) for i in (0, 2, 4)], dtype=np.float64)


def _srgb_to_lin(c):
    c = np.asarray(c, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(c):
    c = np.clip(c, 0.0, 1.0)
    return 255.0 * np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(c, 1 / 2.4) - 0.055)


def rgb_to_oklab(rgb) -> np.ndarray:
    """sRGB 0..255 (..., 3) -> OKLab (..., 3) (Ottosson 2020)."""
    r, g, b = np.moveaxis(_srgb_to_lin(rgb), -1, 0)
    l_ = np.cbrt(0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b)
    m_ = np.cbrt(0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b)
    s_ = np.cbrt(0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b)
    return np.stack(
        [
            0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
            1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
            0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_,
        ],
        axis=-1,
    )


def oklab_to_rgb(lab) -> np.ndarray:
    L, a, b = np.moveaxis(np.asarray(lab, dtype=np.float64), -1, 0)
    l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
    m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
    s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
    lin = np.stack(
        [
            4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_,
            -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_,
            -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_,
        ],
        axis=-1,
    )
    return _lin_to_srgb(lin)


def _gamut_map(lab: np.ndarray) -> np.ndarray:
    """Reduce chroma (keep lightness and hue) until the colour is inside sRGB."""
    lab = np.array(lab, dtype=np.float64)
    for _ in range(24):
        rgb = oklab_to_rgb(lab)
        lin = _srgb_to_lin(np.clip(rgb, 0, 255))
        # out of gamut where the unclipped linear value left [0, 1]
        L, a, b = np.moveaxis(lab, -1, 0)
        l_ = (L + 0.3963377774 * a + 0.2158037573 * b) ** 3
        m_ = (L - 0.1055613458 * a - 0.0638541728 * b) ** 3
        s_ = (L - 0.0894841775 * a - 1.2914855480 * b) ** 3
        r = 4.0767416621 * l_ - 3.3077115913 * m_ + 0.2309699292 * s_
        g = -1.2684380046 * l_ + 2.6097574011 * m_ - 0.3413193965 * s_
        bb = -0.0041960863 * l_ - 0.7034186147 * m_ + 1.7076147010 * s_
        out = (np.minimum.reduce([r, g, bb]) < -1e-4) | (np.maximum.reduce([r, g, bb]) > 1 + 1e-4)
        if not out.any():
            break
        lab[..., 1:][out] *= 0.85
        del lin
    return lab


def swatch(type_id: str) -> np.ndarray:
    t = R.types()[R.index()[type_id] - 1]
    return _hex_rgb(t.get("color_v21") or t["color"])


def adapted_palette(parent_rgb) -> np.ndarray:
    """``(n_types + 1, 3)`` 2.1 swatches moved onto an actual parent colour: the OKLab offset
    of each swatch from the 2.1 prototype grey is added to the parent and gamut-mapped (no
    RGB addition with clipping). Row 0 is the parent itself."""
    parent = rgb_to_oklab(np.asarray(parent_rgb, dtype=np.float64))
    demo = rgb_to_oklab(_hex_rgb(DEMO_PARENT))
    out = np.zeros((len(R.types()) + 1, 3))
    out[0] = np.asarray(parent_rgb, dtype=np.float64)
    for i, t in enumerate(R.types(), start=1):
        off = rgb_to_oklab(swatch(t["id"])) - demo
        out[i] = oklab_to_rgb(_gamut_map(parent + off))
    return np.clip(out, 0, 255)


def ciede2000(lab1, lab2) -> np.ndarray:
    """CIEDE2000 colour difference of two sRGB colours (as an engineering metric only)."""

    def to_cielab(rgb):
        lin = _srgb_to_lin(rgb)
        M = np.array([[0.4124, 0.3576, 0.1805], [0.2126, 0.7152, 0.0722], [0.0193, 0.1192, 0.9505]])
        xyz = lin @ M.T / np.array([0.95047, 1.0, 1.08883])
        f = np.where(xyz > 216 / 24389, np.cbrt(xyz), (24389 / 27 * xyz + 16) / 116)
        return np.stack(
            [116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])],
            axis=-1,
        )

    L1, a1, b1 = np.moveaxis(to_cielab(lab1), -1, 0)
    L2, a2, b2 = np.moveaxis(to_cielab(lab2), -1, 0)
    C1, C2 = np.hypot(a1, b1), np.hypot(a2, b2)
    Cm = 0.5 * (C1 + C2)
    G = 0.5 * (1 - np.sqrt(Cm**7 / (Cm**7 + 25.0**7)))
    a1p, a2p = (1 + G) * a1, (1 + G) * a2
    C1p, C2p = np.hypot(a1p, b1), np.hypot(a2p, b2)
    h1p = np.degrees(np.arctan2(b1, a1p)) % 360
    h2p = np.degrees(np.arctan2(b2, a2p)) % 360
    dLp, dCp = L2 - L1, C2p - C1p
    dhp = h2p - h1p
    dhp = np.where(dhp > 180, dhp - 360, np.where(dhp < -180, dhp + 360, dhp))
    dhp = np.where(C1p * C2p == 0, 0.0, dhp)
    dHp = 2 * np.sqrt(C1p * C2p) * np.sin(np.radians(dhp / 2))
    Lpm, Cpm = 0.5 * (L1 + L2), 0.5 * (C1p + C2p)
    hsum = h1p + h2p
    hpm = np.where(
        C1p * C2p == 0,
        hsum,
        np.where(
            np.abs(h1p - h2p) <= 180, hsum / 2, np.where(hsum < 360, hsum / 2 + 180, hsum / 2 - 180)
        ),
    )
    T = (
        1
        - 0.17 * np.cos(np.radians(hpm - 30))
        + 0.24 * np.cos(np.radians(2 * hpm))
        + 0.32 * np.cos(np.radians(3 * hpm + 6))
        - 0.20 * np.cos(np.radians(4 * hpm - 63))
    )
    dtheta = 30 * np.exp(-(((hpm - 275) / 25) ** 2))
    Rc = 2 * np.sqrt(Cpm**7 / (Cpm**7 + 25.0**7))
    Sl = 1 + 0.015 * (Lpm - 50) ** 2 / np.sqrt(20 + (Lpm - 50) ** 2)
    Sc, Sh = 1 + 0.045 * Cpm, 1 + 0.015 * Cpm * T
    Rt = -np.sin(np.radians(2 * dtheta)) * Rc
    return np.sqrt(
        (dLp / Sl) ** 2 + (dCp / Sc) ** 2 + (dHp / Sh) ** 2 + Rt * (dCp / Sc) * (dHp / Sh)
    )


# -- regions ------------------------------------------------------------------------------------
def _grid(project):
    lay = project.layout
    wrap = getattr(getattr(project, "config", None), "mode", "") == "planet"
    return lay.width, lay.height, wrap


def _components(labels: np.ndarray, nb: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Connected components (id >= 0, -1 outside ``valid``) of equal ``labels`` on the hex
    graph ``nb``; deterministic (components numbered by their smallest hex index)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = labels.size
    src = np.repeat(np.arange(n), 6)
    dst = nb.ravel()
    ok = dst >= 0
    src, dst = src[ok], dst[ok]
    same = valid[src] & valid[dst] & (labels[src] == labels[dst])
    g = coo_matrix((np.ones(int(same.sum()), dtype=np.int8), (src[same], dst[same])), shape=(n, n))
    _k, comp = connected_components(g, directed=False)
    out = np.full(n, -1, dtype=np.int64)
    if valid.any():
        # renumber by the smallest member index (independent of the solver's order)
        first = np.full(_k, n, dtype=np.int64)
        idx = np.flatnonzero(valid)
        np.minimum.at(first, comp[idx], idx)
        order = np.argsort(first[np.unique(comp[idx])], kind="stable")
        uniq = np.unique(comp[idx])
        remap = np.full(_k, -1, dtype=np.int64)
        remap[uniq[order]] = np.arange(uniq.size)
        out[idx] = remap[comp[idx]]
    return out


def parent_group(project) -> np.ndarray:
    """(N,) index into PARENT_GROUPS of each hex's dominant land biome (-1 elsewhere)."""
    from ..biomes.registry import BIOMES

    bid = {b.id: i for i, b in enumerate(BIOMES)}
    dom = np.asarray(project.biomes.layers["dominant_land_biome"]).ravel().astype(int)
    out = np.full(dom.size, -1, dtype=np.int64)
    for gi, ids in enumerate(PARENT_GROUPS.values()):
        out[np.isin(dom, [bid[k] for k in ids if k in bid])] = gi
    return out


def _scope(project, n: int) -> np.ndarray:
    for name in ("landmass_id",):
        try:
            a = np.asarray(project.layer(name)).ravel().astype(np.int64)
            if a.size == n:
                return a
        except Exception:  # noqa: BLE001 - absent owner: one scope
            pass
    return np.zeros(n, dtype=np.int64)


def _province(project, n: int) -> np.ndarray:
    """Geological province of a hex (the v3 rock type; one province without the owner)."""
    try:
        a = np.asarray(project.layer("rock_type")).ravel().astype(np.int64)
        if a.size == n:
            return a
    except Exception:  # noqa: BLE001
        pass
    return np.zeros(n, dtype=np.int64)


def stages(project) -> dict:
    """The display stages (``raw``, ``regional``, ``detail``: (N,) type codes, 0 none,
    MIXED mixed), the causal regions and the reasons of every changed hex; cached."""
    cat = build(project)
    hit = getattr(project, CACHE, None)
    if hit is not None and hit[0] is cat:
        return hit[1]
    width, height, wrap = _grid(project)
    n = width * height
    nb = neighbours(width, height, wrap_x=wrap)
    raw = cat["display"].astype(np.int64)
    pg = parent_group(project)
    scope = _scope(project, n)
    prov = _province(project, n)
    code = R.index()
    fw_codes = np.array([code[t] for t in FRAMEWORK])
    lin_codes = np.array([code[t] for t in LINEAR])
    # causal regions: one parent group x one geological province x one land mass, connected
    key = (pg + 1) * 1_000_003 + prov * 1009 + (scope % 1009)
    region = _components(key, nb, pg >= 0)
    # area-dominant framework class of each region (on the hex land associated with labels)
    land = cat["land_area_m2"]
    lead = cat["lead"].astype(np.int64)
    fw_lab = np.where(
        np.isin(raw, fw_codes), raw, np.where((raw == MIXED) & np.isin(lead, fw_codes), lead, 0)
    )
    nreg = int(region.max()) + 1 if (region >= 0).any() else 0
    region_label = np.zeros(nreg, dtype=np.int64)
    region_share = np.zeros(nreg)
    if nreg:
        m = (region >= 0) & (fw_lab > 0)
        ntype = len(R.types()) + 1
        acc = np.zeros((nreg, ntype))
        np.add.at(acc, (region[m], fw_lab[m]), land[m])
        tot = acc.sum(axis=1)
        region_label = acc.argmax(axis=1)
        region_label[tot <= 0] = 0
        with np.errstate(invalid="ignore", divide="ignore"):
            region_share = np.where(tot > 0, acc.max(axis=1) / tot, 0.0)
    # physical admissibility of the region label in each hex (any eligible unit there)
    bits = cat["present_bits"]
    elig_bits = _eligible_bits(cat, n)
    regional = raw.copy()
    reason = np.zeros(n, dtype=np.int8)  # 0 kept, 1 regional label, 2 not eligible -> kept
    cand = (region >= 0) & (fw_lab > 0) & ~np.isin(raw, lin_codes)
    # a world without any region (a small map with no framework class) has an empty label
    # table: nothing to look up
    if nreg:
        rl = np.where(region >= 0, region_label[np.maximum(region, 0)], 0)
    else:
        rl = np.zeros(region.shape, dtype=np.int64)
    ok = (
        cand
        & (rl > 0)
        & (((elig_bits >> (rl.astype(np.uint64) - np.uint64(1))) & np.uint64(1)) == 1)
    )
    change = ok & (rl != raw)
    regional[change] = rl[change]
    reason[change] = 1
    reason[cand & (rl > 0) & ~ok & (rl != raw)] = 2
    out = {
        "raw": raw,
        "regional": regional,
        "detail": raw,
        "region": region,
        "region_label": region_label,
        "region_share": region_share,
        "parent_group": pg,
        "scope": scope,
        "province": prov,
        "reason": reason,
        "nb": nb,
        "wrap": wrap,
        "present_bits": bits,
    }
    try:
        setattr(project, CACHE, (cat, out))
    except AttributeError:
        pass
    return out


def _eligible_bits(cat, n: int) -> np.ndarray:
    """(N,) uint64 bit set of the types with an eligible unit in each hex."""
    u = cat["unit"]
    st = u["status"]
    h = u["hex"]
    out = np.zeros(n, dtype=np.uint64)
    for i in range(st.shape[0]):
        m = st[i] == R.ELIGIBLE
        if m.any():
            hx = np.unique(h[m])
            out[hx] |= np.uint64(1) << np.uint64(i)
    return out


def display_components(project, stage: str) -> np.ndarray:
    """(N,) component id of the display labels of a stage (-1: none / mixed / not a parent):
    one parent group and scope, real neighbours only."""
    s = stages(project)
    lab = s[stage]
    known = (lab > 0) & (lab != MIXED) & (s["parent_group"] >= 0)
    key = (s["parent_group"] + 1) * 10_000_019 + s["scope"] * 257 + lab
    return _components(key, s["nb"], known)


# -- zoom tiers ------------------------------------------------------------------------------
def tier_of(px_hex: float, previous: int | None = None) -> int:
    """0 parent, 1 regional, 2 detail from the hex diameter in device px, with a small
    hysteresis around the thresholds (display only)."""
    lo, hi = TIER_PX
    if previous is not None:
        if previous == 0 and px_hex < lo * (1 + HYSTERESIS):
            return 0
        if previous == 2 and px_hex >= hi * (1 - HYSTERESIS):
            return 2
        if previous == 1 and lo * (1 - HYSTERESIS) <= px_hex < hi * (1 + HYSTERESIS):
            return 1
    return 0 if px_hex < lo else (1 if px_hex < hi else 2)


def hidden_small(project, stage: str, px_hex: float) -> np.ndarray:
    """Hexes of display components smaller than ~16 px² on screen at this zoom: drawn in
    the parent colour on the regional tier (data and hover keep them)."""
    comp = display_components(project, stage)
    out = np.zeros(comp.size, dtype=bool)
    if px_hex <= 0 or not (comp >= 0).any():
        return out
    px2_per_hex = 0.6495 * px_hex * px_hex  # area of a flat hex of diameter px_hex
    sizes = np.bincount(comp[comp >= 0])
    small = sizes * px2_per_hex < SMALL_COMPONENT_PX2
    out[comp >= 0] = small[comp[comp >= 0]]
    return out


# -- fragmentation metrics (§4.6) ------------------------------------------------------------
def spatial_tables(project, stage: str) -> tuple[list[dict], list[dict]]:
    """Nodes (cold-barren hexes with land) and the complete edge list between them of the
    spatial_audit contract; the wrap edges of a planet are included."""
    s = stages(project)
    cat = build(project)
    lab = s[stage]
    area = cat["land_area_m2"] / 1e6
    pg, scope = s["parent_group"], s["scope"]
    names = list(PARENT_GROUPS)
    nodes = []
    for i in np.flatnonzero((pg >= 0) & (area > 0)):
        nodes.append(
            {
                "hex_id": str(int(i)),
                "parent_id": names[pg[i]],
                "scope_id": str(int(scope[i])),
                "area_km2": float(area[i]),
                "subbiome": _label_name(lab[i]),
            }
        )
    keep = {r["hex_id"] for r in nodes}
    edges = [e for e in graph_edges(project) if e["a"] in keep and e["b"] in keep]
    return nodes, edges


def metrics(project, stage: str) -> dict:
    """Fragmentation of the display labels of a stage per parent group and scope: the
    spatial_audit metrics on the hex graph (areas are associated parent areas, not exact
    sub-type areas)."""
    from .spatial_metrics import audit

    nodes, edges = spatial_tables(project, stage)
    return audit(nodes, edges, complete_graph=True)


def _label_name(code: int) -> str:
    if code == MIXED:
        return "mixed"
    if code <= 0:
        return "unresolved"
    return R.types()[code - 1]["id"]


def graph_edges(project) -> list[dict]:
    """Every undirected internal edge (one parent group and scope) once, with the hex side
    length in km; the seam of a whole planet is included."""
    s = stages(project)
    nb, pg, scope = s["nb"], s["parent_group"], s["scope"]
    side_km = float(project.layout.spacing_km) / np.sqrt(3.0)
    n = pg.size
    src = np.repeat(np.arange(n), 6)
    dst = nb.ravel()
    ok = (dst >= 0) & (src < dst)
    src, dst = src[ok], dst[ok]
    same = (pg[src] >= 0) & (pg[src] == pg[dst]) & (scope[src] == scope[dst])
    pairs = np.unique(np.stack([src[same], dst[same]], axis=1), axis=0)
    return [{"a": str(int(a)), "b": str(int(b)), "edge_km": side_km} for a, b in pairs.tolist()]


# -- hover helpers ---------------------------------------------------------------------------
GROUP_RU = {
    "polar_barren": "полярная пустыня",
    "continental_cold_desert": "холодная континентальная пустыня",
    "alpine_cold_barren": "высокогорная холодная пустошь",
}


def drivers(project, h: int) -> str:
    """Physical drivers of the cold-barren facies of hex ``h`` as one short line (summer
    warmth, precipitation, snow, permafrost, wind, ice); empty when no layer is present."""

    def val(name):
        try:
            v = float(np.asarray(project.layer(name)).ravel()[h])
        except (KeyError, AttributeError, IndexError):
            return None
        return None if not np.isfinite(v) else v

    parts = []
    t = val("warmest_month_c")
    if t is not None:
        parts.append(f"тёплый месяц {t:+.1f} °C")
    p = val("precipitation_mm_yr")
    if p is not None:
        parts.append(f"осадки {p:.0f} мм/год")
    s = val("annual_max_swe_mm")
    if s is not None:
        parts.append(f"снег до {s:.0f} мм в.э.")
    pf = val("permafrost_potential")
    if pf is not None:
        parts.append(f"мерзлота {pf:.2f}")
    u, v = val("wind_u_ms"), val("wind_v_ms")
    if u is not None and v is not None:
        parts.append(f"ветер (результ.) {np.hypot(u, v):.1f} м/с")
    ice = val("ice_thickness_m")
    if ice is not None and ice > 0:
        b = val("ice_mass_balance_mm")
        parts.append(f"лёд {ice:.0f} м" + (f", баланс {b:+.0f} мм/год" if b is not None else ""))
    return "; ".join(parts)


def component_mask(project, cid: int, stage: str = "detail") -> np.ndarray:
    """(H, W) bool of display component ``cid`` (click selection of a sub-type area)."""
    comp = display_components(project, stage)
    return (comp == cid).reshape(project.layout.height, project.layout.width)


def component_outline(project, cid: int, stage: str = "detail"):
    """Exact boundary of display component ``cid``: the hex sides between a member and a
    non-member (holes included), world km ``(starts, ends)``. Sides on the window edge stay
    open; across the planet seam the neighbour is taken one world width away."""
    comp = display_components(project, stage)
    s = stages(project)
    nb = s["nb"]
    lay = project.layout
    W = lay.width
    idx = np.flatnonzero(comp == cid)
    if idx.size == 0:
        return None
    cx, cy = lay.center(idx % W, idx // W)
    cx, cy = np.asarray(cx, float), np.asarray(cy, float)
    starts, ends = [], []
    side = lay.spacing_km / np.sqrt(3.0)
    world_w = W * 1.5 * side
    for d in range(6):
        j = nb[idx, d]
        out = (j >= 0) & (comp[np.maximum(j, 0)] != cid)
        if not out.any():
            continue
        jj = j[out]
        jx, jy = lay.center(jj % W, jj // W)
        dx = np.asarray(jx, float) - cx[out]
        dy = np.asarray(jy, float) - cy[out]
        dx = np.where(
            dx > 0.5 * world_w, dx - world_w, np.where(dx < -0.5 * world_w, dx + world_w, dx)
        )
        ln = np.hypot(dx, dy)
        ln[ln == 0] = 1.0
        mx, my = cx[out] + 0.5 * dx, cy[out] + 0.5 * dy
        px, py = -dy / ln * 0.5 * side, dx / ln * 0.5 * side
        starts.append(np.column_stack([mx - px, my - py]))
        ends.append(np.column_stack([mx + px, my + py]))
    if not starts:
        return np.zeros((0, 2)), np.zeros((0, 2))
    return np.vstack(starts), np.vstack(ends)
