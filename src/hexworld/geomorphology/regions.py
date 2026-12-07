"""Continuous land regionalisation G1 / G2 / G3 (GM-05) on a region adjacency graph.

Pipeline (TZ §5.1 C-G):

1. **Patches** - connected components (real hex edges only, T17) of equal family; for
   MOUNTAIN hexes the nearest existing mountain system is part of the key (structural
   evidence splits two ranges that touch at a saddle).
2. **Absorption** (heap, smallest first, lazy versions, tie-break by canonical id) - a
   patch below the minimum mapping unit joins the adjacent region with the lowest
   feature/family cost (``merge_cost``), never across a non-edge, never across the sea:
   an island without land neighbours stays a region of its own however small (T07).
   UNRESOLVED patches join only UNRESOLVED neighbours (T14).
3. **Similarity merge** (heap) - adjacent regions of the same family merge when the
   size-weighted mean difference (Ward-like, scale-free) stays below ``MERGE_TAU``; the
   cost grows with the heterogeneity of the result, so pairwise similarity cannot chain
   unboundedly (T27).
4. **G1** aggregates whole G2 regions (high / low / ice groups, small divisions absorbed),
   **G3** splits a G2 by its section structure (crests / troughs by meso TPI, height bands
   on plains); a G2 without supported sections is projected unchanged
   (``not_subdivided``).

Every region at every level is connected by construction (merges only along shared
edges), the levels nest exactly, and every valid land hex has an id at every level.
"""

from __future__ import annotations

import heapq

import numpy as np

from .classify import FAM
from .graph import components, edge_list

MMU_KM2 = {1: 200_000.0, 2: 30_000.0, 3: 12_000.0}
#: a region whose share of interior hexes (all six neighbours inside) stays below this
#: is a thin strip (a one-hex coastal fringe ...) and joins its neighbour when it has one
THIN_INTERIOR = 0.15
MERGE_TAU = 0.04
FAMILY_MISMATCH = 1.5


class RAG:
    """Mutable region adjacency graph with union-find owners and additive statistics."""

    def __init__(self, labels, g, domain, feats, fam):
        self.n_reg = int(labels.max()) + 1 if (labels >= 0).any() else 0
        k = self.n_reg
        lab = labels[domain]
        self.size = np.bincount(lab, minlength=k).astype(np.float64)
        self.fsum = np.stack([np.bincount(lab, weights=f[domain], minlength=k) for f in feats], -1)
        nf = int(fam.max()) + 1 if fam.size else 1
        nf = max(nf, len(FAM))
        self.fam = np.zeros((k, nf))
        np.add.at(self.fam, (lab, fam[domain].astype(np.int64)), 1.0)
        self.first = np.full(k, np.iinfo(np.int64).max, dtype=np.int64)
        np.minimum.at(self.first, lab, np.flatnonzero(domain))
        a, b = edge_list(g, domain)
        la, lb = labels[a], labels[b]
        diff = la != lb
        la, lb = la[diff], lb[diff]
        lo, hi = np.minimum(la, lb), np.maximum(la, lb)
        key = lo * k + hi
        uk, cnt = np.unique(key, return_counts=True)
        self.adj: list[dict] = [dict() for _ in range(k)]
        for kk, c in zip(uk.tolist(), cnt.tolist(), strict=True):
            i, j = divmod(kk, k)
            self.adj[i][j] = c
            self.adj[j][i] = c
        self.owner = np.arange(k)
        self.alive = np.ones(k, bool)
        self.version = np.zeros(k, np.int64)

    def mean(self, i):
        return self.fsum[i] / max(self.size[i], 1.0)

    def family(self, i):
        return int(np.argmax(self.fam[i]))

    def merge(self, keep, gone):
        """Merge region ``gone`` into ``keep`` (statistics, adjacency, owners)."""
        self.size[keep] += self.size[gone]
        self.fsum[keep] += self.fsum[gone]
        self.fam[keep] += self.fam[gone]
        self.first[keep] = min(self.first[keep], self.first[gone])
        for nb, c in self.adj[gone].items():
            if nb == keep:
                continue
            self.adj[keep][nb] = self.adj[keep].get(nb, 0) + c
            d = self.adj[nb]
            d.pop(gone, None)
            d[keep] = d.get(keep, 0) + c
        self.adj[keep].pop(gone, None)
        self.adj[gone] = {}
        self.alive[gone] = False
        self.owner[gone] = keep
        self.version[keep] += 1
        self.version[gone] += 1

    def find(self, i):
        root = i
        while self.owner[root] != root:
            root = self.owner[root]
        while self.owner[i] != root:
            self.owner[i], i = root, self.owner[i]
        return root

    def labels_of(self, labels):
        if self.n_reg == 0:
            return np.full(np.shape(labels), -1, dtype=np.int64)
        roots = np.array([self.find(i) for i in range(self.n_reg)], dtype=np.int64)
        out = np.where(labels >= 0, roots[np.maximum(labels, 0)], -1)
        return relabel(out)


def relabel(labels):
    """Compact ids 0..k-1 in the order of the first hex (deterministic)."""
    out = np.full(labels.shape, -1, np.int64)
    m = labels >= 0
    if not m.any():
        return out
    u, first, inv = np.unique(labels[m], return_index=True, return_inverse=True)
    order = np.argsort(np.flatnonzero(m)[first], kind="stable")
    rank = np.empty_like(order)
    rank[order] = np.arange(order.size)
    out[m] = rank[inv]
    return out


def merge_cost(rag: RAG, a: int, b: int) -> float:
    """Feature distance of the means + family mismatch; inf for UNRESOLVED vs valid."""
    fa, fb = rag.family(a), rag.family(b)
    unres = FAM["UNRESOLVED"]
    if (fa == unres) != (fb == unres):
        return np.inf
    d = rag.mean(a) - rag.mean(b)
    return float(np.sqrt(np.dot(d, d))) + (FAMILY_MISMATCH if fa != fb else 0.0)


def absorb_small(rag: RAG, min_cells: float, parent=None, force=None) -> None:
    """Every region below ``min_cells`` joins its cheapest neighbour (smallest first).

    With ``parent`` (array region -> parent id), only neighbours of the same parent are
    allowed (G3 inside G2). ``force`` (bool per region) marks regions that join a
    neighbour whatever their size (thin strips)."""
    force = np.zeros(rag.n_reg, bool) if force is None else force
    heap = [
        (rag.size[i], int(rag.first[i]), i, int(rag.version[i]))
        for i in range(rag.n_reg)
        if rag.alive[i] and (rag.size[i] < min_cells or force[i])
    ]
    heapq.heapify(heap)
    while heap:
        _s, _f, i, ver = heapq.heappop(heap)
        if not rag.alive[i] or rag.version[i] != ver:
            continue
        if rag.size[i] >= min_cells and not force[i]:
            continue
        best = None
        for nb, shared in rag.adj[i].items():
            if parent is not None and parent[nb] != parent[i]:
                continue
            c = merge_cost(rag, i, nb)
            if not np.isfinite(c):
                continue
            # a longer shared boundary is a more natural host (tie-break by canonical id)
            key = (c - 0.02 * np.log1p(shared), int(rag.first[nb]))
            if best is None or key < best[0]:
                best = (key, nb)
        if best is None:
            continue  # isolated (island / own parent): stays a region of its own
        host = best[1]
        rag.merge(host, i)
        if rag.size[host] < min_cells:
            heapq.heappush(
                heap, (rag.size[host], int(rag.first[host]), host, int(rag.version[host]))
            )


def merge_similar(rag: RAG, tau: float = MERGE_TAU) -> None:
    """Merge adjacent same-family regions while the scale-free Ward cost < ``tau``."""

    def cost(a, b):
        if rag.family(a) != rag.family(b) or rag.family(a) == FAM["UNRESOLVED"]:
            return np.inf
        na, nb = rag.size[a], rag.size[b]
        d = rag.mean(a) - rag.mean(b)
        return float(na * nb / (na + nb) ** 2 * np.dot(d, d))

    heap = []
    for i in range(rag.n_reg):
        if not rag.alive[i]:
            continue
        for j in rag.adj[i]:
            if j > i:
                c = cost(i, j)
                if c < tau:
                    heap.append(
                        (
                            c,
                            int(rag.first[i]),
                            int(rag.first[j]),
                            i,
                            j,
                            int(rag.version[i]),
                            int(rag.version[j]),
                        )
                    )
    heapq.heapify(heap)
    while heap:
        _c, _fi, _fj, i, j, vi, vj = heapq.heappop(heap)
        if not (rag.alive[i] and rag.alive[j]) or rag.version[i] != vi or rag.version[j] != vj:
            continue
        keep, gone = (i, j) if rag.size[i] >= rag.size[j] else (j, i)
        rag.merge(keep, gone)
        for nb in rag.adj[keep]:
            c = cost(keep, nb)
            if c < tau:
                a, b = (keep, nb) if rag.first[keep] < rag.first[nb] else (nb, keep)
                heapq.heappush(
                    heap,
                    (
                        c,
                        int(rag.first[a]),
                        int(rag.first[b]),
                        a,
                        b,
                        int(rag.version[a]),
                        int(rag.version[b]),
                    ),
                )


def g2_partition(g, domain, fam, feats, mountain_key, hex_area_km2) -> np.ndarray:
    """G2 region id per hex (N,), -1 outside the land domain."""
    key = fam.astype(np.int64) * 1_000_003 + np.where(
        fam == FAM["MOUNTAIN"], mountain_key.astype(np.int64) + 1, 0
    )
    patches = components(g, domain, labels=key)
    rag = RAG(patches, g, domain, feats, fam)
    absorb_small(rag, MMU_KM2[2] / hex_area_km2)
    merge_similar(rag)
    lab = rag.labels_of(patches)
    # thin strips (one or two hexes wide) are no province of their own
    thin = thin_regions(g, domain, lab)
    if thin.any():
        rag = RAG(lab, g, domain, feats, fam)
        absorb_small(rag, 0.0, force=thin)
        lab = rag.labels_of(lab)
    return lab


def thin_regions(g, domain, lab) -> np.ndarray:
    """Per region: True when fewer than ``THIN_INTERIOR`` of its hexes are interior."""
    n = int(lab.max()) + 1 if (lab >= 0).any() else 0
    interior = domain.copy()
    for d in range(6):
        j = g.nb[:, d]
        same = (j >= 0) & (lab[np.maximum(j, 0)] == lab)
        interior &= same
    cnt = np.bincount(lab[domain], minlength=n)
    inn = np.bincount(lab[interior], minlength=n)
    return (inn < THIN_INTERIOR * cnt) & (cnt > 2)


HIGH = {"MOUNTAIN", "FOOTHILL", "TABLELAND", "VALLEY", "ESCARPMENT_BREAKS", "HIGHLAND"}
LOW = {"PLAIN", "UPLAND_HILLS", "COASTAL_COMPLEX"}


def g1_groups(g2_family, g2_mean_z, g2_adj_high_share):
    """Group code per G2 region: 0 low, 1 high, 2 ice, 3 unresolved."""
    from .classify import FAMILIES

    out = np.zeros(len(g2_family), np.int64)
    for i, fc in enumerate(g2_family):
        f = FAMILIES[int(fc)]
        if f == "ICE_SURFACE_COMPLEX":
            out[i] = 2
        elif f == "UNRESOLVED":
            out[i] = 3
        elif f in HIGH:
            out[i] = 1
        elif f == "BASIN_DEPRESSION":
            out[i] = 1 if (g2_mean_z[i] > 800.0 or g2_adj_high_share[i] > 0.5) else 0
        else:
            out[i] = 0
    return out


def g1_partition(g, domain, g2, group_of_g2, feats, fam, hex_area_km2) -> np.ndarray:
    """G1 id per hex: connected G2 regions of one group, small divisions absorbed."""
    if not domain.any():
        return np.full(domain.shape, -1, np.int64)
    grp = np.where(g2 >= 0, group_of_g2[np.maximum(g2, 0)], -1)
    # components of G2 unions: hexes join when their groups are equal
    lab = components(g, domain, labels=grp)
    # a G1 must be a union of whole G2 regions: relabel by the component of each G2
    g2_to = np.full(int(g2.max()) + 1, -1, np.int64)
    g2_to[g2[domain]] = lab[domain]
    lab = np.where(domain, g2_to[np.maximum(g2, 0)], -1)
    lab = relabel(lab)
    rag = RAG(lab, g, domain, feats, np.where(domain, grp, 0).astype(np.int64))
    unres = 3
    min_cells = MMU_KM2[1] / hex_area_km2
    heap = [
        (rag.size[i], int(rag.first[i]), i, int(rag.version[i]))
        for i in range(rag.n_reg)
        if rag.size[i] < min_cells
    ]
    heapq.heapify(heap)
    while heap:
        _s, _f, i, ver = heapq.heappop(heap)
        if not rag.alive[i] or rag.version[i] != ver or rag.size[i] >= min_cells:
            continue
        cands = [
            (-c, int(rag.first[nb]), nb)
            for nb, c in rag.adj[i].items()
            if (rag.family(nb) == unres) == (rag.family(i) == unres)
        ]
        if not cands:
            continue
        host = min(cands)[2]  # the longest shared boundary
        rag.merge(host, i)
        if rag.size[host] < min_cells:
            heapq.heappush(
                heap, (rag.size[host], int(rag.first[host]), host, int(rag.version[host]))
            )
    return rag.labels_of(lab)


def g3_partition(g, domain, g2, section, feats, fam, hex_area_km2) -> np.ndarray:
    """G3 id per hex inside each G2 (sections of at least the G3 mapping unit)."""
    if not domain.any():
        return np.full(domain.shape, -1, np.int64)
    key = np.where(domain, g2.astype(np.int64) * 8 + section.astype(np.int64), -1)
    patches = components(g, domain, labels=key)
    rag = RAG(patches, g, domain, feats, fam)
    parent = np.full(rag.n_reg, -1, np.int64)
    parent[patches[domain]] = g2[domain]
    absorb_small(rag, MMU_KM2[3] / hex_area_km2, parent=parent)
    return rag.labels_of(patches)


def section_code(family_g2, z, tpi_meso, g2) -> np.ndarray:
    """Section class per hex for the G3 split: 0 flank, 1 crest, 2 trough (relief
    families); 3 lowland < 200 m, 4 plain 200-500 m, 5 elevated > 500 m (flat
    families)."""
    from .classify import FAMILIES

    flat_fams = np.array(
        [f in ("PLAIN", "COASTAL_COMPLEX", "BASIN_DEPRESSION") for f in FAMILIES], bool
    )
    if family_g2.size == 0:
        return np.zeros(g2.shape, np.uint8)
    fam_hex = np.where(g2 >= 0, family_g2[np.maximum(g2, 0)], 0)
    is_flat = flat_fams[fam_hex]
    t = np.nan_to_num(tpi_meso)
    rel = np.where(t > 150.0, 1, np.where(t < -150.0, 2, 0))
    band = np.where(z < 200.0, 3, np.where(z < 500.0, 4, 5))
    return np.where(is_flat, band, rel).astype(np.int64)
