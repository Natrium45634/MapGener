"""Crustal blocks, provinces, ancient structures and their relief (TZ 6.1.1 §§2-5).

Coordinates are the material (plate-frame) coordinates of the v3 baseline at t = 0, in km.
Ages are Ma before present. Heights are metres of *surface expression today* (the relief
the structure still has), signed. All parameters marked [К] in the TZ are provisional
engineering priors (CONFIG/relief_profiles.json ranges), not Earth statistics.

Building blocks
---------------
* **Crustal blocks** — connected continental crust of the baseline (fraction > 0.5).
  Pieces smaller than ``MIN_BLOCK_KM2`` get no provinces (a small island is not forced to
  have a geological catalogue, S15).
* **Provinces** — each block is split into ``N = max(1, Poisson(A / A_char))`` provinces
  (λ from the physical area, never from the hex count). A point belongs to the anchor with
  the smallest *anisotropic, domain-warped* distance (each anchor has its own structural
  fabric and elongation), so provinces are elongated and irregular, not Voronoi cells. The
  kind (shield, platform, accreted terrane, young mobile belt) follows the craton field of
  the baseline.
* **Sutures** — the seams between neighbouring provinces. A seam keeps an old orogenic
  belt with a probability that depends on the provinces it joins; its present relief is
  the residual-relief prior ``R(t) = R_res + (R0 - R_res) exp(-t / τ)`` (§5.1) at the age
  of its last orogeny. Under thick platform cover a belt is buried: the structure and its
  basement remain, the surface expression is zero (T15).
* **Reactivation events** — some belts (buried ones too) are uplifted again on one segment
  in the last tens of Ma at ``u`` m/Ma for ``Δt`` Ma (1 mm/yr = 1000 m/Ma, N01): the
  crust age, the age of the belt and the age of the uplift stay distinct (T17, T19).
* **Fault blocks** — tilted blocks with a scarp, a gentle back slope and a half-graben in
  front (block uplift, §3.3).
* **Platform arches** — broad compact domes on platforms and shields.
* **Province texture** — a band-limited anisotropic residual aligned with the province
  fabric, amplitude by province kind; it is the only "detail" term and is switched off by
  ``detail_strength = 0`` (the regional structure stays, T14 / S17).

Composition (§4.3): independent structures add (different causes); the belt profile is
one shape per seam (no sum of templates of one event, T32); province levels are blended
across seams with weights (partition of unity), not added. The total fades out within a
few hundred km of the continental edge (coasts and the sea floor are left to their owners)
and over the welds of v2 continents (their belts already come from the v2 relief and the
mountain plan, so they are not added twice).

Compact profile (§4.2, N04): ``B(u) = max(0, 1 - u^2)^2``.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import numpy as np
from scipy import ndimage

from ..noise import DomainWarp, FractalNoise
from ..rng import Stream

HERITAGE_VERSION = "heritage-6.1.1-1"

#: province kinds and their codes in the hex layers (0 = no province / oceanic crust)
KIND_CODES = {"none": 0, "shield": 1, "platform": 2, "terrane": 3, "mobile_belt": 4}
KIND_TITLES = {
    0: "нет (океаническая кора / малый остров)",
    1: "щит (древний фундамент без чехла)",
    2: "платформа (фундамент под осадочным чехлом)",
    3: "аккретированный террейн",
    4: "молодой подвижный пояс",
}
#: dominant structure of a hex (layer ``heritage_structure``)
STRUCTURE_CODES = {
    "none": 0,
    "suture_belt": 1,
    "reactivated_belt": 2,
    "fault_block": 3,
    "platform_arch": 4,
    "province_texture": 5,
    "buried_belt": 6,
}
STRUCTURE_TITLES = {
    0: "нет выраженной структуры",
    1: "реликтовый складчатый пояс по древнему шву",
    2: "реактивированный древний пояс",
    3: "блоковое поднятие (горст / наклонный блок)",
    4: "платформенное поднятие (антеклиза)",
    5: "унаследованный рельеф провинции (останцы, гряды фундамента)",
    6: "погребённый шов (под чехлом, на поверхности не выражен)",
}

MIN_BLOCK_KM2 = 4.0e5
#: width of the coastal plain left as it is, and the ramp over which the heritage emerges
COAST_PLAIN_KM = 100.0
COAST_RAMP_KM = 300.0
A_CHAR_KM2 = 2.5e6
REGIMES = {
    # density of inherited structures, rate of reactivation, broad uplift [К]
    "stable_platform": {"density": 0.6, "reactivation": 0.35, "broad": 0.5, "mobile": 0.5},
    "earthlike": {"density": 1.0, "reactivation": 1.0, "broad": 1.0, "mobile": 1.0},
    "tectonically_active": {"density": 1.2, "reactivation": 1.5, "broad": 1.3, "mobile": 1.6},
}
_CHUNK = 200_000


def compact_profile(u):
    """``B(u) = max(0, 1 - u^2)^2`` (C1, compact; N04)."""
    u = np.asarray(u, dtype=np.float64)
    return np.where(np.abs(u) < 1.0, (1.0 - u * u) ** 2, 0.0)


def residual_relief(r0, r_res, elapsed_ma, tau_ma):
    """Residual relief prior ``R = R_res + (R0 - R_res) exp(-t / τ)`` (N03)."""
    if tau_ma <= 0:
        raise ValueError("tau must be > 0")
    r_res = min(r_res, r0)
    return r_res + (r0 - r_res) * math.exp(-max(elapsed_ma, 0.0) / tau_ma)


def ridge_modulation(g_km, wavelength_km, depth, spacing_km):
    """Parallel ridges and longitudinal valleys of a fold belt across its axis (§4.2):
    ``1 - depth * r * (1 - cos(2 pi g / lambda)) / 2`` with the crest on the axis
    (``g = 0``); ``r`` fades the ridges out when they are narrower than ~2-4 hex spacings
    (no sub-resolution stripes)."""
    if depth <= 0 or wavelength_km <= 0:
        return np.ones_like(np.asarray(g_km, dtype=np.float64))
    res = float(np.clip((wavelength_km / max(spacing_km, 1e-6) - 2.0) / 2.0, 0.0, 1.0))
    return 1.0 - depth * res * 0.5 * (1.0 - np.cos(2 * np.pi * np.asarray(g_km) / wavelength_km))


def fault_block_profile(across_km, half_width_km, scarp_width_km, displacement_m, spacing_km):
    """Section of a tilted fault block (§4.2): a gentle back slope rising across the block,
    a steep tanh scarp on the faulted side and a half-graben in front of it; anti-aliased
    on coarse grids."""
    hw_eff, f = _antialias(half_width_km, spacing_km)
    across = np.asarray(across_km, dtype=np.float64)
    tilt = _smooth((across + hw_eff) / (2.0 * hw_eff))
    sw = max(scarp_width_km, 0.35 * spacing_km)
    scarp = 0.5 * (1.0 - np.tanh((across - hw_eff) / sw))
    graben = -0.35 * compact_profile((across - hw_eff - 0.6 * hw_eff) / (0.6 * hw_eff))
    return displacement_m * f * (tilt * scarp + graben)


def weighted_target(heights, weights):
    """Target height of several templates of one structure: ``Σ w h / Σ w`` (a blend, never
    a sum; N05). Raises when all weights are zero."""
    h = np.asarray(heights, dtype=np.float64)
    w = np.asarray(weights, dtype=np.float64)
    if np.any(w < 0) or w.sum() <= 0:
        raise ValueError("weights must be >= 0 with a positive sum")
    return float((w * h).sum() / w.sum())


def blend_background(background, target, a):
    """``(1 - a) background + a target`` with ``a`` in [0, 1] (N21)."""
    if not 0.0 <= a <= 1.0:
        raise ValueError("a must be within [0, 1]")
    return (1.0 - a) * background + a * target


def _smooth(t):
    t = np.clip(t, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _antialias(half_width_km, spacing_km):
    """Effective half width and amplitude factor of a profile on a grid of ``spacing``:
    narrower than ~1.5 spacings it is spread over the hex footprint with its cross-section
    kept (no sub-resolution walls, §4.1)."""
    if spacing_km <= 0:
        return half_width_km, 1.0
    eff = math.hypot(half_width_km, 0.6 * spacing_km)
    return eff, half_width_km / eff


# -- entities ------------------------------------------------------------------------------
@dataclass
class CrustalBlock:
    block_id: int
    area_km2: float
    n_provinces: int
    centroid_km: tuple
    provenance: str = "baseline continental crust (fraction > 0.5), connected component"


@dataclass
class GeologicalProvince:
    province_id: int
    block_id: int
    anchor_km: tuple
    kind: str
    basement_age_ma: float
    assembly_age_ma: float
    fabric_rad: float
    elongation: float
    weight: float
    cover_m: float
    level_m: float
    texture_m: float
    texture_wavelength_km: float
    resistance: float
    provenance: str = "generated_prior"


@dataclass
class GeoStructure:
    structure_id: int
    kind: str
    provinces: tuple
    age_ma: float
    half_width_km: float = 0.0
    asymmetry: float = 0.0
    r0_m: float = 0.0
    residual_m: float = 0.0
    tau_ma: float = 0.0
    relief_m: float = 0.0
    ridge_wavelength_km: float = 0.0
    ridge_depth: float = 0.0
    visible: bool = True
    reason: str = ""
    # fault blocks and arches
    centre_km: tuple = (0.0, 0.0)
    angle_rad: float = 0.0
    half_length_km: float = 0.0
    displacement_m: float = 0.0
    scarp_width_km: float = 0.0
    provenance: str = "generated_prehistory"


@dataclass
class ReliefEvent:
    event_id: int
    mechanism: str
    structure_id: int
    start_age_ma: float
    end_age_ma: float
    rate_m_per_ma: float
    displacement_m: float
    surface_m: float
    centre_km: tuple
    half_length_km: float
    half_width_km: float
    eligibility: str
    provenance: str = "generated_prehistory"


@dataclass
class HeritageModel:
    """Evaluable prior: ``evaluate(x, y, continentality, spacing_km)``."""

    seed: str
    regime: str
    detail: float
    grid: dict
    block_raster: np.ndarray
    blocks: list
    provinces: list
    structures: list
    events: list
    bridges: list
    world_age_ma: float
    warp: DomainWarp | None = None
    #: distance inland from the baseline coast (km, raster of the baseline grid); None = no
    #: coastal-plain cover
    coast_km: np.ndarray | None = None
    _pair_index: dict = field(default_factory=dict)
    _noises: dict = field(default_factory=dict)
    rejected: list = field(default_factory=list)

    # -- helpers ---------------------------------------------------------------------------
    def _block_of(self, x, y):
        g = self.grid
        c = np.rint((np.asarray(x) - g["x0_km"]) / g["cell_km"]).astype(np.int64)
        r = np.rint((np.asarray(y) - g["y0_km"]) / g["cell_km"]).astype(np.int64)
        ok = (r >= 0) & (r < g["ny"]) & (c >= 0) & (c < g["nx"])
        out = np.zeros(np.shape(x), dtype=np.int64)
        out[ok] = self.block_raster[r[ok], c[ok]]
        return out

    def _noise(self, key, wavelengths, amplitudes):
        if key not in self._noises:
            self._noises[key] = FractalNoise(Stream(self.seed, f"geoprovince/{key}"), wavelengths,
                                             amplitudes)  # fmt: skip
        return self._noises[key]

    def _weld_factor(self, x, y):
        if not self.bridges:
            return np.ones(np.shape(x))
        d = np.full(np.shape(x), np.inf)
        for x1, y1, x2, y2, _hw in self.bridges:
            vx, vy = x2 - x1, y2 - y1
            ll = max(vx * vx + vy * vy, 1e-9)
            t = np.clip(((x - x1) * vx + (y - y1) * vy) / ll, 0.0, 1.0)
            d = np.minimum(d, np.hypot(x - (x1 + t * vx), y - (y1 + t * vy)))
        return _smooth((d - 150.0) / 250.0)

    # -- evaluation ------------------------------------------------------------------------
    def evaluate(self, x, y, continentality, spacing_km: float) -> dict:
        """Surface expression of the heritage at material points ``(x, y)`` (km).

        Returns float64 arrays ``relief_m`` (signed, m), ``belt_m``, ``texture_m``, and the
        descriptive ``province_id`` (-1 = none), ``kind`` (code), ``structure`` (code),
        ``basement_age_ma`` and ``last_orogeny_ma`` (NaN = none)."""
        x = np.asarray(x, dtype=np.float64).ravel()
        y = np.asarray(y, dtype=np.float64).ravel()
        c = np.asarray(continentality, dtype=np.float64).ravel()
        n = x.size
        out = {
            "relief_m": np.zeros(n),
            "belt_m": np.zeros(n),
            "block_m": np.zeros(n),
            "texture_m": np.zeros(n),
            "province_id": np.full(n, -1, dtype=np.int32),
            "kind": np.zeros(n, dtype=np.uint8),
            "structure": np.zeros(n, dtype=np.uint8),
            "basement_age_ma": np.full(n, np.nan),
            "last_orogeny_ma": np.full(n, np.nan),
        }
        for start in range(0, n, _CHUNK):
            sl = slice(start, start + _CHUNK)
            part = self._evaluate(x[sl], y[sl], c[sl], spacing_km)
            for k, v in part.items():
                out[k][sl] = v
        return out

    def _evaluate(self, x, y, c, spacing_km):
        n = x.size
        relief = np.zeros(n)
        belt_total = np.zeros(n)
        block_total = np.zeros(n)
        texture_total = np.zeros(n)
        pid = np.full(n, -1, dtype=np.int32)
        kind = np.zeros(n, dtype=np.uint8)
        struct = np.zeros(n, dtype=np.uint8)
        strength = np.zeros(n)  # magnitude of the dominant structure (for ``struct``)
        bage = np.full(n, np.nan)
        lorog = np.full(n, np.nan)
        block = self._block_of(x, y)
        # the coastal zone (passive-margin plains, shelf) is left to its owners: the heritage
        # grows in over a few hundred km inland, so coastlines barely move
        taper = _smooth((c - 150.0) / 350.0) * (c > 0.0)
        if self.coast_km is not None:
            # coastal plains are young sediment wedges over the old structure (as a buried
            # belt, T15): the heritage emerges from under them over ~300 km inland, so the
            # coastline of the baseline is kept and no ragged drowned coast is made
            g = self.grid
            coords = np.vstack([(y - g["y0_km"]) / g["cell_km"], (x - g["x0_km"]) / g["cell_km"]])
            dk = ndimage.map_coordinates(self.coast_km, coords, order=1, mode="nearest")
            taper = taper * _smooth((dk - COAST_PLAIN_KM) / COAST_RAMP_KM)
        weld = self._weld_factor(x, y)
        if self.warp is not None:
            wx, wy = self.warp(x, y)
        else:
            wx, wy = x, y
        provs = self.provinces
        by_block: dict[int, list[int]] = {}
        for p in provs:
            by_block.setdefault(p.block_id, []).append(p.province_id)
        for b, ids in by_block.items():
            # the province continues under coastal plains and shelves (T11): its id and
            # ages are set on the whole block; only the surface expression is tapered
            sel = np.nonzero((block == b) & (c > 0.0))[0]
            if sel.size == 0:
                continue
            px, py = wx[sel], wy[sel]
            dist = np.empty((len(ids), sel.size))
            for k, i in enumerate(ids):
                p = provs[i]
                du, dv = px - p.anchor_km[0], py - p.anchor_km[1]
                ca, sa = math.cos(p.fabric_rad), math.sin(p.fabric_rad)
                a = du * ca + dv * sa
                bb = -du * sa + dv * ca
                dist[k] = np.sqrt(a * a / p.elongation + bb * bb * p.elongation) / p.weight
            order = np.argsort(dist, axis=0, kind="stable")
            ids_arr = np.asarray(ids)
            i1 = ids_arr[order[0]]
            col = np.arange(sel.size)
            d1 = dist[order[0], col]
            if len(ids) > 1:
                i2 = ids_arr[order[1]]
                d2 = dist[order[1], col]
            else:
                i2 = i1
                d2 = d1 + 1e6
            d3 = dist[order[2], col] if len(ids) > 2 else d2 + 1e6
            g = 0.5 * (d2 - d1)  # ~ km to the seam
            pid[sel] = i1
            kind[sel] = np.array([KIND_CODES[p.kind] for p in provs], dtype=np.uint8)[i1]
            bage[sel] = np.array([p.basement_age_ma for p in provs])[i1]
            # province level: blended across the seam (weights sum to one)
            w1 = 0.5 + 0.5 * _smooth(g / 180.0)
            lev = np.array([p.level_m for p in provs]) * REGIMES[self.regime]["broad"]
            level = w1 * lev[i1] + (1.0 - w1) * lev[i2]
            # province texture (band-limited, anisotropic along the fabric): the only detail
            tex = np.zeros(sel.size)
            if self.detail > 0.0:
                for i in np.unique(np.concatenate([i1, i2])):
                    p = provs[int(i)]
                    m = np.nonzero((i1 == i) | (i2 == i))[0]
                    wgt = np.where(i1[m] == i, w1[m], 1.0 - w1[m])
                    ca, sa = math.cos(p.fabric_rad), math.sin(p.fabric_rad)
                    a = (px[m] * ca + py[m] * sa) / 2.2  # stretched along the fabric
                    bb = -px[m] * sa + py[m] * ca
                    wl = p.texture_wavelength_km
                    wl_eff = max(wl, 3.0 * spacing_km)
                    amp = p.texture_m * min(1.0, wl / wl_eff)
                    nz = self._noise(f"texture/{p.province_id}", [wl_eff, 0.5 * wl_eff],
                                     [1.0, 0.45])(a, bb)  # fmt: skip
                    # resistant basement keeps ridges, weak rock is lowered (no mean shift)
                    tex[m] += wgt * amp * self.detail * nz
            # sutures: one belt per seam
            belt = np.zeros(sel.size)
            belt_age = np.full(sel.size, np.nan)
            belt_kind = np.zeros(sel.size, dtype=np.uint8)
            if len(ids) > 1:
                keys = np.minimum(i1, i2) * 100_000 + np.maximum(i1, i2)
                for key in np.unique(keys):
                    s_id = self._pair_index.get(int(key))
                    if s_id is None:
                        continue
                    s = self.structures[s_id]
                    m = np.nonzero(keys == key)[0]
                    on_a = i1[m] == s.provinces[0]
                    hw = s.half_width_km * np.where(on_a, 1.0 + s.asymmetry, 1.0 - s.asymmetry)
                    hw_eff = np.hypot(hw, 0.6 * spacing_km)
                    amp_f = hw / hw_eff
                    u = g[m] / hw_eff
                    prof = compact_profile(u)
                    # junction taper: no spike where three provinces meet (T25)
                    junction = _smooth((d3[m] - d2[m]) / np.maximum(hw_eff, 1.0))
                    seg = _smooth(
                        (
                            self._noise(f"segment/{s.structure_id}", [900.0, 450.0], [1.0, 0.5])(
                                px[m], py[m]
                            )
                            + 0.45
                        )
                        / 0.6
                    )
                    ridges = ridge_modulation(g[m], s.ridge_wavelength_km, s.ridge_depth,
                                              spacing_km)  # fmt: skip
                    shape_ = prof * junction * amp_f
                    if s.visible:
                        belt[m] += s.relief_m * seg * ridges * shape_
                        belt_age[m] = np.where(prof > 0.05, s.age_ma, belt_age[m])
                        belt_kind[m] = np.where(prof * seg > 0.15, STRUCTURE_CODES["suture_belt"],
                                                belt_kind[m])  # fmt: skip
                    else:
                        belt_age[m] = np.where(prof > 0.05, s.age_ma, belt_age[m])
                        belt_kind[m] = np.where(prof > 0.3, STRUCTURE_CODES["buried_belt"],
                                                belt_kind[m])  # fmt: skip
                    for ev in self.events:
                        if ev.structure_id != s.structure_id:
                            continue
                        ex, ey = ev.centre_km
                        along = compact_profile(
                            np.hypot(px[m] - ex, py[m] - ey) / ev.half_length_km
                        )
                        ehw = math.hypot(ev.half_width_km, 0.6 * spacing_km)
                        add = ev.surface_m * along * compact_profile(g[m] / ehw)
                        add = add * (ev.half_width_km / ehw) * junction * ridges
                        belt[m] += add
                        belt_kind[m] = np.where(add > 60.0, STRUCTURE_CODES["reactivated_belt"],
                                                belt_kind[m])  # fmt: skip
            # fault blocks and arches of the provinces of this block
            blocks_ = np.zeros(sel.size)
            arch = np.zeros(sel.size)
            for s in self.structures:
                if s.kind not in ("fault_block", "platform_arch"):
                    continue
                if provs[s.provinces[0]].block_id != b:
                    continue
                cx, cy = s.centre_km
                ca, sa = math.cos(s.angle_rad), math.sin(s.angle_rad)
                du, dv = x[sel] - cx, y[sel] - cy  # unwarped: a block is a rigid shape
                along = du * ca + dv * sa
                across = -du * sa + dv * ca
                if s.kind == "fault_block":
                    t_end = compact_profile(along / s.half_length_km)
                    z = t_end * fault_block_profile(across, s.half_width_km, s.scarp_width_km,
                                                    s.displacement_m, spacing_km)  # fmt: skip
                    blocks_ += z
                    hit = (np.abs(z) > 60.0) & (np.abs(z) > strength[sel])
                    struct[sel[hit]] = STRUCTURE_CODES["fault_block"]
                    strength[sel[hit]] = np.abs(z[hit])
                else:
                    # an arch is a broad, irregular swell: warped outline, one flank longer
                    # than the other, height varying over it (no identical elliptical lens)
                    du2, dv2 = px - cx, py - cy
                    al = du2 * ca + dv2 * sa
                    ac = -du2 * sa + dv2 * ca
                    al = np.where(al > 0, al / (1.0 + s.asymmetry), al / (1.0 - s.asymmetry))
                    rr = np.hypot(al / s.half_length_km, ac / max(s.half_width_km, 1.0))
                    mod = 0.7 + 0.3 * self._noise(f"arch/{s.structure_id}",
                                                  [0.6 * s.half_length_km, 0.3 * s.half_length_km],
                                                  [1.0, 0.5])(px, py)  # fmt: skip
                    z = s.displacement_m * compact_profile(rr) ** 0.75 * mod
                    arch += z
                    hit = (z > 60.0) & (z > strength[sel])
                    struct[sel[hit]] = STRUCTURE_CODES["platform_arch"]
                    strength[sel[hit]] = z[hit]
            f_all = taper[sel] * weld[sel]
            belt = belt * f_all
            # a belt dominates where it is strong
            hit = (belt_kind > 0) & (
                (np.abs(belt) > strength[sel]) | (belt_kind == STRUCTURE_CODES["buried_belt"])
            )
            hit &= (belt_kind != STRUCTURE_CODES["buried_belt"]) | (strength[sel] < 60.0)
            struct[sel[hit]] = belt_kind[hit]
            strength[sel[hit]] = np.maximum(strength[sel[hit]], np.abs(belt[hit]))
            tex_hit = (struct[sel] == 0) & (np.abs(tex) * taper[sel] > 60.0)
            struct[sel[tex_hit]] = STRUCTURE_CODES["province_texture"]
            lorog[sel] = belt_age
            total = (level + tex + blocks_ + arch) * taper[sel] + belt
            relief[sel] = total
            belt_total[sel] = belt
            block_total[sel] = blocks_ * taper[sel]
            texture_total[sel] = tex * taper[sel]
        return {
            "relief_m": relief,
            "belt_m": belt_total,
            "block_m": block_total,
            "texture_m": texture_total,
            "province_id": pid,
            "kind": kind,
            "structure": struct,
            "basement_age_ma": bage,
            "last_orogeny_ma": lorog,
        }

    # -- report ----------------------------------------------------------------------------
    def describe(self) -> dict:
        def row(o):
            d = asdict(o)
            return {k: (round(v, 3) if isinstance(v, float) else v) for k, v in d.items()}

        kinds = {}
        for p in self.provinces:
            kinds[p.kind] = kinds.get(p.kind, 0) + 1
        sk = {}
        for s in self.structures:
            key = s.kind if s.visible else f"{s.kind} (buried)"
            sk[key] = sk.get(key, 0) + 1
        return {
            "version": HERITAGE_VERSION,
            "status": "generated_prior (not a reconstruction of real past geography)",
            "regime": self.regime,
            "detail_strength": self.detail,
            "world_age_ma": self.world_age_ma,
            "blocks": [row(b) for b in self.blocks],
            "province_counts": kinds,
            "structure_counts": sk,
            "provinces": [row(p) for p in self.provinces],
            "structures": [row(s) for s in self.structures],
            "events": [row(e) for e in self.events],
            "rejected": self.rejected,
        }


# -- construction --------------------------------------------------------------------------
def _poisson(stream: Stream, lam: float) -> int:
    """Deterministic Poisson draw (inversion; λ is small)."""
    u = stream.random()
    k, p = 0, math.exp(-lam)
    s = p
    while u > s and k < 200:
        k += 1
        p *= lam / k
        s += p
    return k


def _loguniform(stream: Stream, lo: float, hi: float) -> float:
    return math.exp(stream.uniform(math.log(lo), math.log(hi)))


def build_heritage(seed: str, grid: dict, continental: np.ndarray, craton: np.ndarray,
                   bridges, regime: str = "earthlike", density: float = 1.0,
                   reactivation: float = 1.0, detail: float = 1.0,
                   world_age_ma: float = 4500.0, focus=None,
                   land0=None) -> HeritageModel:  # fmt: skip
    """Build the prior from the v3 baseline rasters (material coordinates at t = 0).

    ``land0``: land of the baseline surface (coastal plains, see ``COAST_PLAIN_KM``);
    ``grid``: ``{x0_km, y0_km, cell_km, nx, ny}`` of the baseline raster; ``continental``:
    continental crust fraction; ``craton``: 0..1 craton field; ``bridges``: weld segments of
    v2 continents ``(x1, y1, x2, y2, half_width)``. Every random choice comes from its own
    namespace of ``seed`` (``geoprovince/...``, ``prehistory/...``): the number of
    structures never changes plates, continents or any other stage."""
    if regime not in REGIMES:
        raise ValueError(f"unknown relief regime {regime!r}")
    rg = REGIMES[regime]
    root = Stream(seed, "geoprovince/v1")
    cell = float(grid["cell_km"])
    x0, y0 = float(grid["x0_km"]), float(grid["y0_km"])
    mask = np.asarray(continental) > 0.5
    if isinstance(focus, np.ndarray):
        mask &= focus.astype(bool)
    elif focus is not None:
        # the baseline raster reaches far beyond the simulated area: only crust that can
        # enter it gets provinces (no inflated blocks outside the world)
        fy, fx = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
        fxk = x0 + fx * cell
        fyk = y0 + fy * cell
        mask &= (fxk >= focus[0]) & (fxk <= focus[2]) & (fyk >= focus[1]) & (fyk <= focus[3])
    labels, nlab = ndimage.label(mask)
    # canonical block order: by first raster index (deterministic)
    blocks, provinces, structures, events, rejected = [], [], [], [], []
    block_raster = np.zeros(mask.shape, dtype=np.int64)
    if nlab:
        flat = labels.ravel()
        first = np.full(nlab + 1, flat.size, dtype=np.int64)
        np.minimum.at(first, flat, np.arange(flat.size))
        order = np.argsort(first[1:], kind="stable") + 1
        sizes = np.bincount(flat, minlength=nlab + 1)
    else:
        order, sizes = [], []
    ys, xs = np.mgrid[0 : mask.shape[0], 0 : mask.shape[1]]
    wx_all = x0 + xs * cell
    wy_all = y0 + ys * cell
    warp = DomainWarp(root.child("warp"), 1300.0, 3, 0.34)
    bid = 0
    for lab in order:
        area = float(sizes[lab]) * cell * cell
        if area < MIN_BLOCK_KM2:
            rejected.append(
                {"what": "block", "area_km2": round(area), "reason": "too small for provinces"}
            )
            continue
        bid += 1
        cells = labels == lab
        block_raster[cells] = bid
        bs = root.child(f"block/{bid}")
        lam = area / A_CHAR_KM2 * density * rg["density"]
        n_prov = max(1, _poisson(bs.child("count"), lam))
        cx, cy = wx_all[cells], wy_all[cells]
        crat = np.asarray(craton)[cells]
        # anchors: deterministic farthest-point sampling among the block cells
        idx = np.nonzero(cells.ravel())[0]
        pts = np.column_stack([wx_all.ravel()[idx], wy_all.ravel()[idx]])
        start = int(bs.child("start").random() * len(idx)) % len(idx)
        chosen = [start]
        dmin = np.hypot(pts[:, 0] - pts[start, 0], pts[:, 1] - pts[start, 1])
        jit = bs.child("jitter").random(len(idx))
        for _k in range(1, n_prov):
            score = dmin * (0.75 + 0.5 * jit)
            j = int(np.argmax(score))
            chosen.append(j)
            dmin = np.minimum(dmin, np.hypot(pts[:, 0] - pts[j, 0], pts[:, 1] - pts[j, 1]))
        blocks.append(
            CrustalBlock(
                bid,
                round(area, 1),
                n_prov,
                (round(float(cx.mean()), 2), round(float(cy.mean()), 2)),
            )
        )
        scale_km = math.sqrt(area / n_prov)
        for k, j in enumerate(chosen):
            ps = bs.child(f"province/{k}")
            ax, ay = warp(np.array([pts[j, 0]]), np.array([pts[j, 1]]))
            near = np.hypot(cx - pts[j, 0], cy - pts[j, 1]) < 0.6 * scale_km
            cr = float(np.mean(crat[near])) if near.any() else float(np.mean(crat))
            u = ps.random(12)
            if u[0] < _smooth((cr - 0.2) / 0.45) * 0.9:
                kind = "shield" if u[1] < 0.42 / rg["broad"] ** 0.3 else "platform"
                if regime == "stable_platform" and kind == "shield" and u[2] < 0.4:
                    kind = "platform"
            else:
                kind = "mobile_belt" if u[1] < 0.3 * rg["mobile"] else "terrane"
            if kind == "shield":
                age = 1800.0 + 1400.0 * u[3]
                assembly = 1000.0 + 900.0 * u[4]
                level = 250.0 * u[5]
                tex, wl = 50.0 + 140.0 * u[6], 200.0 + 160.0 * u[7]
                cover, res = 50.0 * u[8], 0.85
            elif kind == "platform":
                age = 1500.0 + 1500.0 * u[3]
                assembly = 900.0 + 900.0 * u[4]
                level = -180.0 + 240.0 * u[5]
                tex, wl = 12.0 + 35.0 * u[6], 320.0 + 220.0 * u[7]
                cover, res = 600.0 + 3400.0 * u[8], 0.45
            elif kind == "terrane":
                age = 500.0 + 900.0 * u[3]
                assembly = 280.0 + 700.0 * u[4]
                level = -80.0 + 300.0 * u[5]
                tex, wl = 90.0 + 190.0 * u[6], 130.0 + 140.0 * u[7]
                cover, res = 300.0 * u[8], 0.65
            else:  # mobile belt
                age = 200.0 + 500.0 * u[3]
                assembly = 120.0 + 330.0 * u[4]
                level = 320.0 * u[5]
                tex, wl = 160.0 + 240.0 * u[6], 100.0 + 110.0 * u[7]
                cover, res = 200.0 * u[8], 0.62
            age = min(age, world_age_ma)
            assembly = min(assembly, age)  # no event older than its substrate (T16)
            provinces.append(
                GeologicalProvince(
                    province_id=len(provinces),
                    block_id=bid,
                    anchor_km=(round(float(ax[0]), 3), round(float(ay[0]), 3)),
                    kind=kind,
                    basement_age_ma=round(age, 1),
                    assembly_age_ma=round(assembly, 1),
                    fabric_rad=float(math.pi * u[9]),
                    elongation=1.0 + 1.1 * u[10],
                    weight=0.8 + 0.45 * u[11],
                    cover_m=round(cover, 1),
                    level_m=round(level, 1),
                    texture_m=round(tex, 1),
                    texture_wavelength_km=round(wl, 1),
                    resistance=res,
                )
            )
    # the province levels are relative: each block keeps its mean height (the prior does
    # not lift whole continents, §7.2 p.5); belts, arches and blocks are the added relief
    for b in blocks:
        mine = [p for p in provinces if p.block_id == b.block_id]
        mean = sum(p.level_m for p in mine) / len(mine)
        for p in mine:
            p.level_m = round(p.level_m - mean, 1)
    model = HeritageModel(seed=seed, regime=regime, detail=float(detail), grid=dict(grid),
                          block_raster=block_raster, blocks=blocks, provinces=provinces,
                          structures=structures, events=events, bridges=list(bridges or []),
                          world_age_ma=world_age_ma, warp=warp, rejected=rejected)  # fmt: skip
    if land0 is not None:
        # the coast is the shore of the ocean: water below the baseline sea level that is
        # connected to oceanic crust. A depression inside a continent below that level is
        # not a coast (it is later filled or uplifted) and keeps its heritage
        below = ~np.asarray(land0, dtype=bool)
        lab_w, nw = ndimage.label(below)
        oceanic = np.asarray(continental) < 0.5
        ocean_ids = np.unique(lab_w[below & oceanic])
        ocean = np.isin(lab_w, ocean_ids[ocean_ids > 0])
        model.coast_km = (ndimage.distance_transform_edt(~ocean) * cell).astype(np.float32)
    _add_sutures(model, root, rg, reactivation)
    _add_blocks_and_arches(model, root, rg)
    return model


def _neighbour_pairs(model: HeritageModel):
    """Province pairs that share a seam: evaluated on the baseline raster (two nearest
    anchors of each continental cell)."""
    g = model.grid
    ny, nx = model.block_raster.shape
    ys, xs = np.mgrid[0:ny, 0:nx]
    x = g["x0_km"] + xs * g["cell_km"]
    y = g["y0_km"] + ys * g["cell_km"]
    pairs: dict[int, int] = {}
    on = model.block_raster > 0
    if not on.any():
        return pairs
    # evaluate ids on the raster cells with a far-from-coast continentality stand-in
    xs_, ys_ = x[on], y[on]
    probe = model._evaluate_ids(xs_, ys_)
    i1, i2, gap = probe
    near = gap < 1.5 * g["cell_km"]
    for a, b in zip(i1[near], i2[near], strict=True):
        if a == b:
            continue
        key = int(min(a, b)) * 100_000 + int(max(a, b))
        pairs[key] = pairs.get(key, 0) + 1
    return pairs


def _evaluate_ids(self, x, y):
    """Nearest and second-nearest province and the half gap (km) at points."""
    block = self._block_of(x, y)
    wx, wy = self.warp(x, y) if self.warp is not None else (x, y)
    n = x.size
    i1 = np.full(n, -1, dtype=np.int64)
    i2 = np.full(n, -1, dtype=np.int64)
    gap = np.full(n, np.inf)
    by_block: dict[int, list[int]] = {}
    for p in self.provinces:
        by_block.setdefault(p.block_id, []).append(p.province_id)
    for b, ids in by_block.items():
        sel = np.nonzero(block == b)[0]
        if sel.size == 0 or len(ids) < 2:
            if sel.size:
                i1[sel] = ids[0]
                i2[sel] = ids[0]
            continue
        dist = np.empty((len(ids), sel.size))
        for k, i in enumerate(ids):
            p = self.provinces[i]
            du, dv = wx[sel] - p.anchor_km[0], wy[sel] - p.anchor_km[1]
            ca, sa = math.cos(p.fabric_rad), math.sin(p.fabric_rad)
            a = du * ca + dv * sa
            bb = -du * sa + dv * ca
            dist[k] = np.sqrt(a * a / p.elongation + bb * bb * p.elongation) / p.weight
        order = np.argsort(dist, axis=0, kind="stable")
        col = np.arange(sel.size)
        ids_arr = np.asarray(ids)
        i1[sel] = ids_arr[order[0]]
        i2[sel] = ids_arr[order[1]]
        gap[sel] = 0.5 * (dist[order[1], col] - dist[order[0], col])
    return i1, i2, gap


HeritageModel._evaluate_ids = _evaluate_ids


def _add_sutures(model: HeritageModel, root: Stream, rg: dict, reactivation: float):
    provs = model.provinces
    pairs = _neighbour_pairs(model)
    for key in sorted(pairs):
        a, b = divmod(key, 100_000)
        pa, pb = provs[a], provs[b]
        ss = root.child(f"suture/{a}-{b}")
        u = ss.random(12)
        kinds = {pa.kind, pb.kind}
        cratonic = kinds <= {"shield", "platform"}
        if "mobile_belt" in kinds:
            p_keep, age = 0.85, min(pa.assembly_age_ma, pb.assembly_age_ma) * (0.7 + 0.3 * u[1])
        elif cratonic:
            p_keep, age = 0.4, max(pa.assembly_age_ma, pb.assembly_age_ma) * (0.8 + 0.2 * u[1])
        else:
            p_keep, age = 0.75, min(pa.assembly_age_ma, pb.assembly_age_ma) * (0.75 + 0.25 * u[1])
        age = min(age, pa.basement_age_ma, pb.basement_age_ma)  # not older than the substrate
        s_id = len(model.structures)
        if u[0] > p_keep * min(1.3, rg["density"]):
            model.rejected.append(
                {
                    "what": "suture belt",
                    "provinces": [a, b],
                    "reason": "seam without a preserved orogenic belt (draw)",
                }
            )
            continue
        r0 = 600.0 + 1000.0 * u[2]
        res = 0.5 * (pa.resistance + pb.resistance)
        r_res = min(400.0 * u[3] * (0.6 + 0.4 * res / 0.85), r0)
        tau = _loguniform(ss.child("tau"), 40.0, 350.0)
        relief = residual_relief(r0, r_res, age, tau)
        # buried when the seam lies under the sedimentary cover of the platforms on both
        # sides (a seam against an uncovered terrane or shield stays exposed)
        buried = min(pa.cover_m, pb.cover_m) > 1500.0
        s = GeoStructure(
            structure_id=s_id,
            kind="suture_belt",
            provinces=(a, b),
            age_ma=round(age, 1),
            half_width_km=round(0.5 * (80.0 + 240.0 * u[4]), 1),
            asymmetry=round(0.35 * (2.0 * u[5] - 1.0), 3),
            r0_m=round(r0, 1),
            residual_m=round(r_res, 1),
            tau_ma=round(tau, 1),
            relief_m=0.0 if buried else round(relief, 1),
            ridge_wavelength_km=round(45.0 + 50.0 * u[6], 1),
            ridge_depth=round(0.15 + 0.35 * u[7], 3),
            visible=not buried,
            reason="buried under platform cover" if buried else "seam of provinces, residual prior",
        )
        model.structures.append(s)
        model._pair_index[key] = s_id
        # reactivation: an existing weakness AND an explicit event (T18: not automatic)
        if u[8] < 0.3 * reactivation * rg["reactivation"]:
            es = ss.child("reactivation")
            v = es.random(8)
            rate = 5.0 + 95.0 * v[0] ** 1.5  # m/Ma
            dur = 2.0 + 38.0 * v[1]
            end = 25.0 * v[2] ** 1.5
            disp = min(rate * dur, 1400.0)
            surface = disp * math.exp(-end / max(tau, 40.0))
            ax_, ay_ = pa.anchor_km
            bx_, by_ = pb.anchor_km
            t = 0.3 + 0.4 * v[3]
            model.events.append(
                ReliefEvent(
                    event_id=len(model.events),
                    mechanism="reactivated_orogen",
                    structure_id=s_id,
                    start_age_ma=round(end + dur, 2),
                    end_age_ma=round(end, 2),
                    rate_m_per_ma=round(rate, 2),
                    displacement_m=round(disp, 1),
                    surface_m=round(surface, 1),
                    centre_km=(round(ax_ + t * (bx_ - ax_), 2), round(ay_ + t * (by_ - ay_), 2)),
                    half_length_km=round(0.5 * (160.0 + 1000.0 * v[4]), 1),
                    half_width_km=round(0.5 * (40.0 + 160.0 * v[5]), 1),
                    eligibility="inherited weak structure (suture) + generated reactivation event",
                )
            )


def _add_blocks_and_arches(model: HeritageModel, root: Stream, rg: dict):
    provs = model.provinces
    for p in provs:
        ps = root.child(f"province/{p.province_id}/structures")
        u = ps.random(16)
        scale = math.sqrt(next(b.area_km2 for b in model.blocks if b.block_id == p.block_id)
                          / max(1, next(b.n_provinces for b in model.blocks
                                        if b.block_id == p.block_id)))  # fmt: skip
        p_block = {"shield": 0.2, "platform": 0.12, "terrane": 0.35, "mobile_belt": 0.4}[p.kind]
        if u[0] < p_block * rg["density"]:
            age = 5.0 + 120.0 * u[1] ** 1.5
            tau = _loguniform(ps.child("tau"), 40.0, 200.0)
            disp = (100.0 + 1300.0 * u[2] ** 1.3) * math.exp(-age / tau)
            ang = p.fabric_rad + math.radians(40.0 * (u[3] - 0.5))
            off = 0.3 * scale * u[4]
            phi = 2 * math.pi * u[5]
            s = GeoStructure(
                structure_id=len(model.structures),
                kind="fault_block",
                provinces=(p.province_id,),
                age_ma=round(age, 1),
                half_width_km=round(0.5 * (20.0 + 200.0 * u[6]), 1),
                tau_ma=round(tau, 1),
                visible=True,
                reason="fault block on the province fabric, decayed since faulting",
                centre_km=_dewarped_anchor(p, off, phi),
                angle_rad=ang,
                half_length_km=round(0.5 * (40.0 + 560.0 * u[7]), 1),
                displacement_m=round(disp * (1 if u[8] < 0.8 else -0.6), 1),
                relief_m=round(abs(disp), 1),
                scarp_width_km=round(6.0 + 20.0 * u[9], 1),
            )
            model.structures.append(s)
        if p.kind in ("platform", "shield") and u[10] < 0.55 * rg["density"]:
            disp = (80.0 + 520.0 * u[11] ** 1.6) * rg["broad"]
            half_l = 0.5 * (500.0 + 1500.0 * u[13])
            s = GeoStructure(
                structure_id=len(model.structures),
                kind="platform_arch",
                provinces=(p.province_id,),
                age_ma=round(min(p.assembly_age_ma, 50.0 + 400.0 * u[14]), 1),
                half_width_km=round(half_l * (0.45 + 0.45 * u[15]), 1),
                asymmetry=round(0.5 * (u[12] - 0.5), 3),
                visible=True,
                reason="broad platform arch (anteclise) prior",
                centre_km=_dewarped_anchor(p, 0.25 * scale * u[14], 2 * math.pi * u[15]),
                angle_rad=p.fabric_rad,
                half_length_km=round(half_l, 1),
                displacement_m=round(disp, 1),
                relief_m=round(disp, 1),
            )
            model.structures.append(s)


def _dewarped_anchor(p: GeologicalProvince, off_km: float, phi: float) -> tuple:
    # anchors are stored in warped space; blocks and arches are rigid shapes in material
    # space: the warp displacement is small (~0.16 of its wavelength), so the anchor itself
    # is a fine centre within ``off_km``
    return (round(p.anchor_km[0] + off_km * math.cos(phi), 2),
            round(p.anchor_km[1] + off_km * math.sin(phi), 2))  # fmt: skip
