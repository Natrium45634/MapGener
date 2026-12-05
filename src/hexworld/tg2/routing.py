"""Fast flow routing for TG2: basin graph instead of a cell-by-cell priority flood.

``stages.hydrology.route`` floods the surface cell by cell from a Python heap; in a TG2 step
it took 0.34 s of 0.93 s at 500x300. Here the same water levels come from the basin graph
(Cordonnier, Bovy & Braun 2019):

1. every cell drains to its steepest strictly lower neighbour; cells without one are pits;
2. pointer jumping labels each cell with its pit: the basins;
3. two neighbouring basins are joined by their lowest pass, ``max(z_i, z_j)`` over the cell
   pairs on their border; outlet basins hang from a virtual root;
4. the minimum spanning tree of that graph (scipy) gives each basin the pass that leads to
   the outlets with the lowest maximum: the basin's fill level is the highest pass on the
   way, and a cell's level is ``max(z, fill of its basin)``. This is exactly the
   priority-flood level (the minimax path to an outlet);
5. a filled basin drains across its pass: the descent path from the lake-side pass cell to
   the pit is reversed (Cordonnier et al.'s "reverse path"), so the water of the lake runs
   pit -> ... -> pass cell -> across the pass. A lake therefore lies on its river: a
   knickpoint that lowers the spill reaches the rim cell and the lake floor in the same
   implicit sweep (``erosion.step``).

Receivers differ from the priority flood only inside lakes and on exact flats; outside
them both use steepest descent. The receiver graph is acyclic and reaches an outlet from every cell
(a component without an outlet gets its pits as outlets, as in ``route``).
"""

from __future__ import annotations

import numpy as np
from scipy.sparse import coo_matrix, csr_matrix
from scipy.sparse.csgraph import breadth_first_order, minimum_spanning_tree

from ..stages.hydrology import Graph, Routing


def fast_route(z, outlet, graph: Graph) -> Routing:
    z = np.asarray(z, dtype=np.float64).ravel()
    outlet = np.asarray(outlet, bool).ravel().copy()
    n = z.size
    nbr = graph.nbr
    valid = nbr >= 0
    j = np.maximum(nbr, 0)
    ar = np.arange(n)
    # 1. steepest descent on the raw surface
    drop = np.where(valid, (z[:, None] - z[j]) / graph.dist.clip(1e-9), -np.inf)
    k = np.argmax(drop, axis=1)
    best = drop[ar, k]
    rec = np.where((best > 0.0) & ~outlet, j[ar, k], ar)
    # 2. basins by pointer jumping
    lab = rec.copy()
    while True:
        nxt = lab[lab]
        if np.array_equal(nxt, lab):
            break
        lab = nxt
    pits = np.flatnonzero(lab == ar)  # basin roots: outlets and true pits
    inner = pits[~outlet[pits]]
    m = inner.size  # inner basins 0..m-1; everything draining to an outlet is basin m
    bid = np.full(n, m, dtype=np.int64)
    bid[inner] = np.arange(m)
    b = bid[lab]
    rec = rec.copy()
    if m:
        # 3. passes between basins (lowest max(z_i, z_j) per basin pair, with the cell pair)
        rows = np.repeat(ar, nbr.shape[1])
        cols = j.ravel()
        ok = valid.ravel()
        rows, cols = rows[ok], cols[ok]
        bi, bj = b[rows], b[cols]
        cross = bi != bj
        rows, cols, bi, bj = rows[cross], cols[cross], bi[cross], bj[cross]
        w = np.maximum(z[rows], z[cols])
        key = bi * (m + 1) + bj
        o = np.lexsort((w, key))
        key, w, rows, cols, bi, bj = key[o], w[o], rows[o], cols[o], bi[o], bj[o]
        first = np.r_[True, key[1:] != key[:-1]]
        key, w, rows, cols = key[first], w[first], rows[first], cols[first]
        bi, bj = bi[first], bj[first]
        # 4. minimum spanning tree from the outlet region (weights > 0 for scipy)
        ew = w - float(w.min()) + 1.0
        g = coo_matrix((ew, (bi, bj)), shape=(m + 1, m + 1)).tocsr()
        mst = minimum_spanning_tree(g)
        mst = mst + mst.T
        seq, pred = breadth_first_order(mst, m, directed=False, return_predecessors=True)
        parent = pred[:m]
        pass_w = np.full(m, np.nan)
        pass_to = np.full(m, -1, dtype=np.int64)
        pass_from = np.full(m, -1, dtype=np.int64)
        pk = np.flatnonzero(parent >= 0)
        want = pk * (m + 1) + parent[pk]
        pos = np.minimum(np.searchsorted(key, want), key.size - 1)
        good = key[pos] == want
        pass_w[pk[good]] = w[pos[good]]
        pass_to[pk[good]] = cols[pos[good]]
        pass_from[pk[good]] = rows[pos[good]]
        # fill level: the highest pass on the way to the outlet region
        lvl_l = [-np.inf] * (m + 1)
        pw = pass_w.tolist()
        pr = pred.tolist()
        for c in seq[1:].tolist():
            lp = lvl_l[pr[c]]
            lvl_l[c] = pw[c] if pw[c] > lp else lp
        lvl = np.asarray(lvl_l)
        filled = np.maximum(z, lvl[b])
        # 5. reverse the descent path pass cell -> pit, then cross the pass; basins without
        # a way out become outlets
        has = pass_to >= 0
        down = rec.copy()  # steepest descent, ends at the pit of the basin
        cur = pass_from[has]
        prev = pass_to[has]
        while cur.size:
            nxt = down[cur]
            rec[cur] = prev
            go = nxt != cur
            prev, cur = cur[go], nxt[go]
        lost = inner[~has]
        if lost.size:
            outlet[lost] = True  # their basins were never reached: level -inf, filled = z
    else:
        filled = z.copy()
    # downstream-first order: breadth first from the outlets down the reversed graph
    donors = np.flatnonzero(rec != ar)
    roots = np.flatnonzero(rec == ar)
    src = np.r_[rec[donors], np.full(roots.size, n)]
    dst = np.r_[donors, roots]
    tree = csr_matrix((np.ones(src.size, dtype=np.int8), (src, dst)), shape=(n + 1, n + 1))
    order = breadth_first_order(tree, n, directed=True, return_predecessors=False)[1:]
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    return Routing(rec, rank, order.astype(np.int64), filled, outlet)


def flow_levels(receiver, order=None):
    """Depth of every cell in the receiver forest (outlets 0) and the cells of each depth.

    Returns ``(depth, levels)``; ``levels[d]`` holds the cells ``d`` steps above their
    outlet. Cells of one level do not drain into each other, so a downstream sweep can
    treat a whole level at once (``erosion._route_sediment``)."""
    rec = np.asarray(receiver, dtype=np.int64)
    n = rec.size
    ar = np.arange(n)
    donors = np.flatnonzero(rec != ar)
    roots = np.flatnonzero(rec == ar)
    o = np.argsort(rec[donors], kind="stable")
    child = donors[o]
    cnt = np.bincount(rec[donors], minlength=n)
    ptr = np.r_[0, np.cumsum(cnt)[:-1]]
    depth = np.zeros(n, dtype=np.int64)
    levels = [roots]
    frontier = roots
    d = 0
    while True:
        c = cnt[frontier]
        tot = int(c.sum())
        if tot == 0:
            break
        nz = c > 0
        f, c = frontier[nz], c[nz]
        off = np.repeat(ptr[f] - np.r_[0, np.cumsum(c)[:-1]], c) + np.arange(tot)
        frontier = child[off]
        d += 1
        depth[frontier] = d
        levels.append(frontier)
    return depth, levels
