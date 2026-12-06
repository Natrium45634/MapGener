"""Stage ``plates``: lithospheric plate regions as a resolution-independent model.

Approach (chosen over grid region-growing, see docs/RESEARCH.md):

* plates are cells of an **additively weighted Voronoi diagram** (Apollonius
  diagram) of sites placed in world km: ``plate(p) = argmin_i |W(p) - s_i| - w_i``;
* ``W`` is a smooth multi-octave **domain warp**, which bends the otherwise
  hyperbolic borders into irregular, naturally winding ones;
* large / medium sites are spread by dart throwing with random weights, small
  plates are inserted *on existing boundaries*, where real microplates live.

Every Apollonius cell is star-shaped about its site, hence connected, and a
one-to-one warp preserves connectivity - so plates are connected by
construction, with no destructive repair pass. The model is a pure function of
world coordinates: any hex grid, window or resolution samples the same geology,
and nothing special happens at the edge of the visible map.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field, replace

import numpy as np

from ..config import Config
from ..geometry import PROFILE_CLASS_SHARES, Bounds, WorldGeometry
from ..noise import DomainWarp
from ..rng import Stream

SIZE_CLASSES = ("large", "medium", "small")
_CHUNK = 32768


@dataclass
class PlateModel:
    sites: np.ndarray  # (M, 2) km, in warped space
    weights: np.ndarray  # (M,) km
    size_class: np.ndarray  # (M,) int8 index into SIZE_CLASSES
    halo: np.ndarray  # (M,) bool: site outside the simulation area
    warp: DomainWarp | None = None
    #: Spreading boundaries cut into ridge segments and transform faults
    #: (:func:`segment_divergent`); empty = the smooth Voronoi borders.
    ridges: list[RidgeStair] = field(default_factory=list)

    @property
    def count(self) -> int:
        return int(self.sites.shape[0])

    @classmethod
    def synthetic(cls, sites, weights=None) -> PlateModel:
        """Unwarped model with explicit sites - for tests and experiments."""
        sites = np.asarray(sites, dtype=np.float64).reshape(-1, 2)
        m = sites.shape[0]
        weights = np.zeros(m) if weights is None else np.asarray(weights, dtype=np.float64)
        return cls(sites, weights, np.zeros(m, dtype=np.int8), np.zeros(m, dtype=bool), None)

    def _warp(self, x, y):
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        return (x, y) if self.warp is None else self.warp(x, y)

    def plate_at(self, x, y) -> np.ndarray:
        """Plate ID at world point(s), km. Works for any coordinates."""
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        shape = np.broadcast(x, y).shape
        xf = np.broadcast_to(x, shape).ravel()
        yf = np.broadcast_to(y, shape).ravel()
        out = np.empty(xf.size, dtype=np.int32)
        sx, sy, w = self.sites[:, 0], self.sites[:, 1], self.weights
        for start in range(0, xf.size, _CHUNK):
            sl = slice(start, start + _CHUNK)
            wx, wy = self._warp(xf[sl], yf[sl])
            d = np.hypot(wx[:, None] - sx[None, :], wy[:, None] - sy[None, :]) - w[None, :]
            best = np.argmin(d, axis=1)
            if self.ridges:
                rows = np.arange(best.size)
                d[rows, best] = np.inf
                second = np.argmin(d, axis=1)
                for r in self.ridges:
                    r.apply(xf[sl], yf[sl], best, second)
            out[sl] = best
        return out.reshape(shape)

    def base(self) -> PlateModel:
        """The same plates without ridge segmentation."""
        return replace(self, ridges=[])

    def _pair_difference(self, x, y, a, b):
        wx, wy = self._warp(x, y)
        fa = np.hypot(wx - self.sites[a, 0], wy - self.sites[a, 1]) - self.weights[a]
        fb = np.hypot(wx - self.sites[b, 0], wy - self.sites[b, 1]) - self.weights[b]
        out = fa - fb
        if self.ridges:
            x, y, a, b = np.broadcast_arrays(np.asarray(x, np.float64), np.asarray(y, np.float64),
                                             np.asarray(a), np.asarray(b))  # fmt: skip
            out = np.array(out, dtype=np.float64, copy=True)
            for r in self.ridges:
                r.difference(x, y, a, b, out)
        return out

    def boundary_normal(self, x, y, a, b, step_km: float = 1.0):
        """Unit normal of the A|B boundary near ``(x, y)``, pointing from A into B.

        It is the gradient of ``f_A - f_B`` (negative inside A, positive inside
        B), so it follows the smooth geological boundary rather than the
        zig-zag of hex edges. Returns NaN where the gradient vanishes.
        """
        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        a = np.asarray(a)
        b = np.asarray(b)
        h = step_km
        gx = self._pair_difference(x + h, y, a, b) - self._pair_difference(x - h, y, a, b)
        gy = self._pair_difference(x, y + h, a, b) - self._pair_difference(x, y - h, a, b)
        norm = np.hypot(gx, gy)
        with np.errstate(invalid="ignore", divide="ignore"):
            nx = np.where(norm > 1e-9, gx / norm, np.nan)
            ny = np.where(norm > 1e-9, gy / norm, np.nan)
        return nx, ny

    def model_hash(self) -> str:
        h = hashlib.sha256()
        for arr in (self.sites, self.weights, self.size_class, self.halo):
            h.update(np.ascontiguousarray(arr).tobytes())
        h.update(repr(self.warp.to_dict() if self.warp else None).encode())
        for r in self.ridges:
            h.update(r.digest())
        return h.hexdigest()

    def to_dict(self) -> dict:
        return {
            "kind": "additively-weighted-voronoi+domain-warp",
            "formula": "plate(p) = argmin_i |W(p) - site_i| - weight_i",
            "warp": self.warp.to_dict() if self.warp else None,
            "warp_stream": "plates/warp",
            "ridge_stairs": [r.to_dict() for r in self.ridges],
            "model_hash": self.model_hash(),
        }


@dataclass
class RidgeStair:
    """A spreading boundary A|B cut into ridge segments and transform faults.

    Real spreading ridges are not the smooth line along which a continent broke: they
    are segments normal to the spreading direction, offset by transform faults that run
    parallel to it (Atlantic, Gulf of Aden, Gulf of California). Here the boundary near
    a divergent pair follows a staircase ``p . e = u(s)``: ``e`` is the unit direction
    of the relative motion of ``b`` away from ``a``, ``s = p . t`` runs along the
    boundary (``t`` normal to ``e``), and ``u(s)`` is constant on each segment and
    steps over a short ramp at each transform. Cells between the smooth boundary and the
    staircase change sides; nothing else changes. Transforms are parallel to the motion,
    so they open no gap: the new crust of the history forms only along the segments.
    """

    a: int
    b: int
    e: np.ndarray  # (2,) unit spreading direction, from a towards b
    s_nodes: np.ndarray  # (K,) along-boundary positions of the u(s) polyline, km
    u_nodes: np.ndarray  # (K,) position of the axis along e, km (NaN = keep the smooth border)
    band_nodes: np.ndarray  # (K,) half-width of the band that may change sides, km

    @property
    def t(self) -> np.ndarray:
        return np.array([-self.e[1], self.e[0]])

    def _axis(self, x, y):
        s = x * self.t[0] + y * self.t[1]
        q = x * self.e[0] + y * self.e[1]
        inside = (s >= self.s_nodes[0]) & (s <= self.s_nodes[-1])
        u = np.interp(s, self.s_nodes, self.u_nodes)
        band = np.interp(s, self.s_nodes, self.band_nodes)
        ok = inside & np.isfinite(u) & (np.abs(q - u) <= band)
        return q - u, ok

    def apply(self, x, y, best, second) -> None:
        """Re-assign points whose two nearest plates are this pair (in place)."""
        pair = ((best == self.a) & (second == self.b)) | ((best == self.b) & (second == self.a))
        if not pair.any():
            return
        idx = np.flatnonzero(pair)
        g, ok = self._axis(x[idx], y[idx])
        idx, g = idx[ok], g[ok]
        best[idx] = np.where(g < 0.0, self.a, self.b)

    def difference(self, x, y, a, b, out) -> None:
        """Signed staircase function in place of ``f_a - f_b`` (negative inside ``a``)."""
        fwd = (a == self.a) & (b == self.b)
        rev = (a == self.b) & (b == self.a)
        m = fwd | rev
        if not m.any():
            return
        idx = np.flatnonzero(m.ravel())
        xf, yf = x.ravel()[idx], y.ravel()[idx]
        g, ok = self._axis(xf, yf)
        sign = np.where(fwd.ravel()[idx], 1.0, -1.0)
        flat = out.reshape(-1)
        flat[idx[ok]] = 2.0 * sign[ok] * g[ok]

    def digest(self) -> bytes:
        h = hashlib.sha256()
        h.update(np.array([self.a, self.b], np.int64).tobytes())
        for arr in (self.e, self.s_nodes, self.u_nodes, self.band_nodes):
            h.update(np.ascontiguousarray(arr, dtype=np.float64).tobytes())
        return h.digest()

    def to_dict(self) -> dict:
        seg = int(np.isfinite(self.u_nodes).sum() // 2)
        return {"plates": [self.a, self.b], "spreading_dir": [float(v) for v in self.e],
                "segments": seg}  # fmt: skip


#: Ramp of ``u(s)`` across a transform, km: short against a segment, long enough for
#: the finite-difference normals of the skeleton (1 km steps).
TRANSFORM_RAMP_KM = 8.0
#: slowest relative motion that still opens a rift worth segmenting: 2 mm/yr open
#: ~80 km in the 40 Ma of a world history (world #20: the strait at hex 403,259)
RIDGE_MIN_SPEED_MM_YR = 2.0


def segment_divergent(model: PlateModel, motion, x, y, plate, seed: str, segment_km: float,
                      cell_km: float, straightness: float | None = None) -> PlateModel:  # fmt: skip
    """Cut the divergent boundaries of ``model`` into ridge segments and transforms.

    ``x, y, plate`` is a raster of the unsegmented model (cell ``cell_km``) that gives
    the boundary samples; ``motion`` the plate velocities. A pair is segmented when the
    relative motion opens the boundary (normal component at least 15 % of the speed and
    1.5 mm/yr, speed at least ``RIDGE_MIN_SPEED_MM_YR``) and the boundary is long enough
    for two segments. Segment lengths are lognormal around ``segment_km`` (0.2-3 x),
    shorter for an oblique opening (e.n < 0.5: short ridges, long transforms, the Gulf of
    California). Each segment follows the smooth boundary blended towards its median by
    a straightness ``alpha`` (drawn per boundary, mostly small) and is shifted by an
    offset: mostly a small non-transform step, sometimes a long transform (exponential).
    alpha = 1 is the staircase of an oblique ridge (equatorial Atlantic); with alpha near
    0 the rifted coast keeps its curvature (``straightness`` fixes alpha for every
    segment, for tests). Segments whose boundary piece is too far
    from the axis (spread > the segment length) keep the smooth border.
    """
    from ..rng import Stream

    if segment_km <= 0.0:
        return model.base()
    base = model.base()
    xs, ys, pa, pb = [], [], [], []
    for a, b, xa, ya, xb, yb in (
        (plate[:, :-1], plate[:, 1:], x[:, :-1], y[:, :-1], x[:, 1:], y[:, 1:]),
        (plate[:-1, :], plate[1:, :], x[:-1, :], y[:-1, :], x[1:, :], y[1:, :]),
    ):
        m = a != b
        xs.append(0.5 * (xa[m] + xb[m]))
        ys.append(0.5 * (ya[m] + yb[m]))
        pa.append(np.minimum(a[m], b[m]))
        pb.append(np.maximum(a[m], b[m]))
    bx, by = np.concatenate(xs), np.concatenate(ys)
    lo, hi = np.concatenate(pa).astype(np.int64), np.concatenate(pb).astype(np.int64)
    if not bx.size:
        return base
    nx, ny = base.boundary_normal(bx, by, lo, hi)
    vax, vay = motion.velocity_at(lo, bx, by)
    vbx, vby = motion.velocity_at(hi, bx, by)
    rx, ry = vbx - vax, vby - vay
    code = lo * base.count + hi
    stairs: list[RidgeStair] = []
    ramp = TRANSFORM_RAMP_KM
    for c in np.unique(code):
        m = (code == c) & np.isfinite(nx)
        if m.sum() < 4:
            continue
        a, b = int(c // base.count), int(c % base.count)
        vx, vy = float(rx[m].mean()), float(ry[m].mean())
        speed = float(np.hypot(vx, vy))
        if speed < RIDGE_MIN_SPEED_MM_YR:
            continue
        e = np.array([vx, vy]) / speed
        opening = rx[m] * nx[m] + ry[m] * ny[m]
        open_med = float(np.median(opening))
        en = float(np.median(e[0] * nx[m] + e[1] * ny[m]))
        if open_med < max(0.15 * speed, 1.5) or en < 0.15:
            continue
        # an oblique opening (transtension, the Gulf of California) makes short spreading
        # segments and long transforms: the segments shrink with the obliquity; a boundary
        # within 60 deg of the normal (e.n >= 0.5) keeps the full length
        seg_len = segment_km * min(1.0, en / 0.5) ** 1.5
        t = np.array([-e[1], e[0]])
        sp = bx[m] * t[0] + by[m] * t[1]
        qp = bx[m] * e[0] + by[m] * e[1]
        s0, s1 = float(sp.min()), float(sp.max())
        if s1 - s0 < 1.5 * seg_len:
            continue
        st = Stream(seed, f"plates/ridges/{a}-{b}")
        # the smooth boundary as a function of s (median q in bins of two cells, lightly
        # smoothed): the segments follow its curvature instead of cutting it into straight
        # pieces (1.25 made every curved rifted coast a regular staircase, log v1.2 TG2-19)
        bw = 2.0 * cell_km
        nb = max(int(np.ceil((s1 - s0) / bw)), 1)
        kb = np.minimum(((sp - s0) / bw).astype(np.int64), nb - 1)
        sb, qb = [], []
        for i in np.unique(kb):
            sb.append(float(np.median(sp[kb == i])))
            qb.append(float(np.median(qp[kb == i])))
        qb = np.convolve(np.pad(np.asarray(qb), 1, mode="edge"), np.ones(3) / 3.0, "valid")
        sb = np.asarray(sb)
        # how straight this boundary's segments are: most rifted margins keep the shape of
        # the rift (alpha near 0), a few become the staircase of the equatorial Atlantic
        # (alpha near 1); drawn per boundary, varied per segment
        alpha_pair = st.uniform(0.0, 1.0) ** 2
        if straightness is not None:
            alpha_pair = float(straightness)
        # lengths: broad, not 0.5-1.5 x (mid-ocean ridge first-order segments span ~50-800 km)
        edges = [s0 - cell_km - st.uniform(0.0, 0.5) * seg_len]
        while edges[-1] < s1 + cell_km:
            edges.append(
                edges[-1] + seg_len * float(np.clip(0.8 * np.exp(0.6 * st.normal()), 0.2, 3.0))
            )
        s_nodes, u_nodes, band_nodes = [], [], []
        for k in range(len(edges) - 1):
            # offsets: mostly small non-transform steps, sometimes a long transform
            if st.uniform(0.0, 1.0) < 0.5:
                off = 0.03 * seg_len * st.normal()
            else:
                off = (1.0 if st.uniform(0.0, 1.0) < 0.5 else -1.0) * min(
                    -0.15 * seg_len * np.log(max(st.uniform(0.0, 1.0), 1e-9)), 0.6 * seg_len
                )
            alpha = float(np.clip(alpha_pair + 0.15 * st.normal(), 0.0, 1.0))
            if straightness is not None:
                alpha = alpha_pair
            sel = (sp >= edges[k]) & (sp < edges[k + 1])
            lo_s = edges[k] + (0.0 if k == 0 else 0.5 * ramp)
            hi_s = edges[k + 1] - (0.0 if k == len(edges) - 2 else 0.5 * ramp)
            if sel.sum() >= 1:
                q = qp[sel]
                med = float(np.median(q))
                ss = np.concatenate([[lo_s], sb[(sb > lo_s) & (sb < hi_s)], [hi_s]])
                qs = np.interp(ss, sb, qb)
                us = (1.0 - alpha) * qs + alpha * med + off
                spread = float(np.abs(q - np.interp(sp[sel], ss, us)).max())
                if spread > max(segment_km, 3.0 * cell_km):
                    us = np.full(ss.size, np.nan)
                band = spread + 2.0 * cell_km
            else:
                ss, us, band = np.array([lo_s, hi_s]), np.full(2, np.nan), 0.0
            s_nodes += list(ss)
            u_nodes += list(us)
            band_nodes += [band] * ss.size
        u_arr = np.asarray(u_nodes)
        if np.isfinite(u_arr).sum() < 4:  # fewer than two segments: nothing to stair
            continue
        stairs.append(RidgeStair(a, b, e, np.asarray(s_nodes), u_arr, np.asarray(band_nodes)))
    return replace(base, ridges=stairs)


def _min_distance(points: list[tuple[float, float]], x: float, y: float) -> float:
    if not points:
        return float("inf")
    arr = np.asarray(points)
    return float(np.min(np.hypot(arr[:, 0] - x, arr[:, 1] - y)))


def _throw_darts(stream, count, region: Bounds, exclude: Bounds | None, existing, min_dist):
    """Place ``count`` points with a (gracefully shrinking) minimum distance."""
    placed: list[tuple[float, float]] = []
    everything = list(existing)
    dist = min_dist
    while len(placed) < count:
        ok = False
        cand = stream.random(2 * 300).reshape(300, 2)
        for u, v in cand:
            x = region.xmin + u * region.width
            y = region.ymin + v * region.height
            if exclude is not None and exclude.contains(x, y):
                continue
            if _min_distance(everything, x, y) >= dist:
                placed.append((x, y))
                everything.append((x, y))
                ok = True
                break
        if not ok:
            dist *= 0.9
    return placed


def _insert_small(stream, count, region, exclude, sites, weights, small_sites, spacing):
    """Insert small plates near existing boundaries (in place)."""
    for _ in range(count):
        cand = stream.random(2 * 96).reshape(96, 2)
        r_target = stream.uniform(0.12, 0.3) * spacing
        cx = region.xmin + cand[:, 0] * region.width
        cy = region.ymin + cand[:, 1] * region.height
        s = np.asarray(sites)
        w = np.asarray(weights)
        dist = np.hypot(cx[:, None] - s[None, :, 0], cy[:, None] - s[None, :, 1])
        f = dist - w[None, :]
        part = np.partition(f, 1, axis=1)
        gap = part[:, 1] - part[:, 0]
        new_w = r_target - part[:, 0]
        # the new site must not swallow an existing site's own position
        survives = np.all(dist - new_w[:, None] > -w[None, :] + 0.05 * spacing, axis=1)
        valid = survives
        if exclude is not None:
            valid &= ~exclude.contains(cx, cy)
        if small_sites:
            ss = np.asarray(small_sites)
            dmin = np.min(np.hypot(cx[:, None] - ss[None, :, 0], cy[:, None] - ss[None, :, 1]), 1)
            valid &= dmin > 0.45 * spacing
        if not np.any(valid):
            continue
        k = int(np.argmin(np.where(valid, gap, np.inf)))
        sites.append((float(cx[k]), float(cy[k])))
        weights.append(float(new_w[k]))
        small_sites.append((float(cx[k]), float(cy[k])))


def build_plate_model(config: Config, geometry: WorldGeometry) -> PlateModel:
    stream = Stream(config.seed, "plates/sites")
    sim = geometry.simulation_bounds
    model = geometry.model_bounds
    n_large, n_medium, n_small = geometry.class_counts
    n_primary = n_large + n_medium
    spacing = geometry.plate_spacing_km
    ring_ratio = (model.area - sim.area) / sim.area
    shares = PROFILE_CLASS_SHARES[geometry.profile]
    large_share = shares[0] / (shares[0] + shares[1])

    min_dist = 0.62 * spacing
    sim_primary = _throw_darts(stream, n_primary, sim, None, [], min_dist)
    n_ring = int(round(n_primary * ring_ratio))
    ring_primary = _throw_darts(stream, n_ring, model, sim, sim_primary, min_dist)

    def primary_weight(is_large: bool) -> float:
        u = stream.random()
        return (0.22 + 0.23 * u) * spacing if is_large else 0.18 * u * spacing

    sim_classes = [0] * n_large + [1] * n_medium
    ring_classes = [0 if stream.random() < large_share else 1 for _ in range(n_ring)]
    sim_w = [primary_weight(c == 0) for c in sim_classes]
    ring_w = [primary_weight(c == 0) for c in ring_classes]

    sites = list(sim_primary) + list(ring_primary)
    weights = sim_w + ring_w
    base = len(sites)
    small_all: list[tuple[float, float]] = []
    _insert_small(stream, n_small, sim, None, sites, weights, small_all, spacing)
    sim_small = len(sites) - base
    _insert_small(
        stream, int(round(n_small * ring_ratio)), model, sim, sites, weights, small_all, spacing
    )
    ring_small = len(sites) - base - sim_small

    # Stable IDs: plates of the simulation area first, halo plates after them.
    order = (
        list(range(0, n_primary))
        + list(range(base, base + sim_small))
        + list(range(n_primary, base))
        + list(range(base + sim_small, base + sim_small + ring_small))
    )
    classes = sim_classes + ring_classes + [2] * (sim_small + ring_small)
    n_sim = n_primary + sim_small
    halo = np.arange(len(order)) >= n_sim

    warp = DomainWarp(
        Stream(config.seed, "plates/warp"),
        wavelength_km=config.plates.warp_wavelength_factor * spacing,
        octaves=config.plates.warp_octaves,
        strength=config.plates.warp_strength,
    )
    return PlateModel(
        sites=np.asarray(sites, dtype=np.float64)[order],
        weights=np.asarray(weights, dtype=np.float64)[order],
        size_class=np.asarray(classes, dtype=np.int8)[order],
        halo=halo,
        warp=warp,
    )
