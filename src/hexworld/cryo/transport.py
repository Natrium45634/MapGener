"""Conservative finite-volume shallow-ice transport on the hex graph (CRYO-02, D2).

Control volume of a cell ``a`` (area ``A_a``), dense ice volume ``V_a = A_a h_a`` (``h`` the
cell-mean thickness)::

    V_a' = V_a - dt * sum_b Q_ab,     Q_ab = k_ab (s_a - s_b),   Q_ba = -Q_ab

``s = z_b + H_body`` is the physical ice surface: ``H_body = h / f`` the thickness on the
body support (``f`` the body fraction of the cell, lagged), ``z_b`` the mean bed under the
body. ``k = D w / l`` with the SIA diffusivity ``D = Gamma H_up^(n+2) (|grad s|^2 +
eps^2)^((n-1)/2)`` of the upstream body, the face ``w`` scaled by the upstream body fraction
(ice crosses the part of the face it occupies) and the physical centre distance ``l``.

* backward Euler in ``h``, fully implicit: Picard iterations on the coefficients until the
  residual of the final unknowns meets :class:`SolverTol` (CRYO-FIX-02); a solve that does
  not converge is reported (``converged`` False) and rejected by the caller;
* every edge flux is booked once with a sign (``edge_ledger``): what leaves a donor enters
  its receiver, the total volume changes only by the fluxes into receivers outside the land
  system;
* receivers: any land cell (a warm valley gets a tongue, the ice then melts there by the
  balance - no climate mask deletes it); a sea cell takes the ice as **calving into the
  sea**, a lake cell as **calving into the lake** (separate reservoirs, the ice is not
  deleted); an edge to outside a regional window does not exist (closed, no flux);
* a margin over-drained by the lagged coefficients is corrected by **scaling the donor's
  outgoing edge fluxes** (the receivers get less), so the ledger stays antisymmetric; a
  round-off remainder is reported as ``clamp_correction_m3``.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from dataclasses import dataclass, replace

import numpy as np
from scipy.sparse import coo_matrix, csc_matrix
from scipy.sparse.linalg import splu, spsolve  # noqa: F401  (spsolve: the reference solve)

from .smb import RHO_ICE

G = 9.81
GLEN_A_YR = 1.0e-16
GLEN_N = 3
SLOPE_EPS = 3.0e-4
F_FLOOR = 0.02  # body fraction assumed for an ice-free receiver (surface of a new tongue)


def glen_gamma(a_yr=GLEN_A_YR, n=GLEN_N):
    return 2.0 * a_yr / (n + 2) * (RHO_ICE * G) ** n


@dataclass(frozen=True)
class SolverTol:
    """Acceptance of one implicit transport solve (CRYO-FIX-02 N01).

    The step solves the backward-Euler equation of the dense ice volume of every unknown cell
    ``a`` with the coefficients of the *new* state (fully implicit, by Picard iteration)::

        R_a(h') = A_a (h'_a - h_a) + dt sum_b Q_ab(h'),   Q_ab = k_ab(h') (s'_a - s'_b)

    and is accepted only when the residual of the final unknowns, in metres of ice over the
    cell, is small for every unconstrained cell: ``|R_a| / A_a <= atol_m + rtol |h'_a - h_a|``
    (``atol_m`` 5 cm: the old Picard change floor; ``rtol`` 1 %: the residual stays well below
    the thickness change of the step). Cells where the positivity limiter of a donor acted
    are an active constraint: they are excluded from the criterion and their volume defect
    is reported (``limited_defect_m3``). The criterion never adapts to the outcome."""

    atol_m: float = 0.05
    rtol: float = 0.01
    max_iter: int = 30
    relax: float = 0.5  # under-relaxation of the coefficient state after the first solve
    anderson: int = 4  # Anderson acceleration depth of the Picard map (0: plain relaxation)
    stall: int = 8  # iterations without halving the worst residual -> stop (stagnation)
    linear_rtol: float = 1e-8  # relative residual of the sparse linear solve


DEFAULT_TOL = SolverTol()


#: fill-reducing column orderings of recent sparsity patterns (Cryo 2.0 E-LU): pattern ->
#: ``(indptr, indices, inv, indptr_p, indices_p, gather)``. The ordering is a function of the
#: pattern only; the gather builds the column-permuted matrix without ``mat[:, inv]``.
_ORDERINGS: OrderedDict = OrderedDict()
_ORDERINGS_MAX = 8
_ORDERINGS_LOCK = threading.Lock()


def _ordering_entry(indptr, indices, inv):
    lens = np.diff(indptr)[inv]
    starts = indptr[:-1][inv]
    indptr_p = np.zeros(indptr.size, dtype=indptr.dtype)
    np.cumsum(lens, out=indptr_p[1:])
    gather = np.repeat(starts - indptr_p[:-1], lens) + np.arange(int(lens.sum()))
    return (indptr.copy(), indices.copy(), inv, indptr_p, indices[gather], gather)


class PatternLU:
    """Sparse LU solves of the transport steps (GWC-PERF-03, Cryo 2.0 E-LU).

    The fill-reducing column ordering (COLAMD) depends only on the sparsity pattern, so it is
    computed by the first factorization of a pattern and reused: a later matrix with the same
    pattern is factorized with its columns already in that order and no new ordering. SuperLU
    then performs the same elimination with the same pivots, so the solution is bitwise the
    one of ``spsolve(mat, rhs)`` (checked on the systems of real worlds and by the world
    fingerprints). The Picard iterations of a step drop the exact zeros of ice-free faces, so
    their patterns alternate; the orderings of the last ``_ORDERINGS_MAX`` patterns are kept
    across iterations and steps. No numerical factorization is ever reused. An exactly
    singular matrix gives NaN, as ``spsolve`` does (the caller rejects the solve)."""

    def solve(self, mat, rhs):
        key = (mat.shape[0], mat.indptr.tobytes(), mat.indices.tobytes())
        with _ORDERINGS_LOCK:
            hit = _ORDERINGS.get(key)
            if hit is not None:
                _ORDERINGS.move_to_end(key)
        try:
            if hit is not None:
                _, _, inv, indptr_p, indices_p, gather = hit
                perm = csc_matrix((mat.data[gather], indices_p, indptr_p), shape=mat.shape)
                y = splu(perm, permc_spec="NATURAL").solve(rhs)
                x = np.empty_like(y)
                x[inv] = y
                return x
            lu = splu(mat)
            x = lu.solve(rhs)
        except RuntimeError:  # exactly singular
            return np.full(np.shape(rhs), np.nan)
        entry = _ordering_entry(mat.indptr, mat.indices, np.argsort(lu.perm_c))
        with _ORDERINGS_LOCK:
            _ORDERINGS[key] = entry
            while len(_ORDERINGS) > _ORDERINGS_MAX:
                _ORDERINGS.popitem(last=False)
        return x


def _assemble_reference(act, idx, ea, eb, A_act, m, k, fe, zb, ws, dt, h):
    """The matrix and right-hand side of one Picard iteration, built through COO (the form
    of the solver before Cryo 2.0 E1a; kept as the reference of :class:`StepAssembly`)."""
    rows, cols, vals = [], [], []
    rhs = A_act * h[act]
    for p, q_ in ((ea, eb), (eb, ea)):
        ok = act[p]
        ip = idx[p[ok]]
        kk = k[ok] * dt
        rows.append(ip)
        cols.append(ip)
        vals.append(kk / fe[p[ok]])
        qa = act[q_[ok]]
        rows.append(ip[qa])
        cols.append(idx[q_[ok][qa]])
        vals.append(-kk[qa] / fe[q_[ok][qa]])
        known = zb[p[ok]] - np.where(qa, zb[q_[ok]], ws[q_[ok]])
        np.add.at(rhs, ip, -kk * known)
    diag = coo_matrix((A_act, (np.arange(m), np.arange(m))), shape=(m, m))
    mat = (
        diag
        + coo_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(m, m)
        )
    ).tocsc()
    return mat, rhs


class StepAssembly:
    """Matrix of the Picard iterations of one transport step, assembled directly in CSC
    (Cryo 2.0 E1a), bit for bit the matrix of :func:`_assemble_reference`.

    The unknowns and edges are fixed for the step, so the COO coordinates are too; only the
    values change. The reference sums the duplicates of an entry left to right in the COO
    order (a row of the hex stencil holds at most 12 entries, sorted by SciPy with an
    insertion sort, which keeps that order), then adds the diagonal ``A`` as ``A + sum`` and
    drops the entries that are exactly zero (an ice-free upstream face). Here the order of
    the sums, the diagonal addition and the dropping are the same, without the COO -> CSR
    -> CSC conversions."""

    def __init__(self, act, idx, ea, eb, A_act, m):
        self.act, self.idx, self.ea, self.eb, self.A_act, self.m = act, idx, ea, eb, A_act, m
        self.orient = []
        rows, cols = [], []
        for p, q_ in ((ea, eb), (eb, ea)):
            ok = act[p]
            pok = p[ok]
            qok = q_[ok]
            qa = act[qok]
            ip = idx[pok]
            self.orient.append((ok, pok, qok, qa, ip))
            rows += [ip, ip[qa]]
            cols += [ip, idx[qok[qa]]]
        r = np.concatenate(rows).astype(np.int64)
        c = np.concatenate(cols).astype(np.int64)
        key = r * m + c
        order = np.argsort(key, kind="stable")
        ks = key[order]
        first = np.ones(ks.size, dtype=bool)
        first[1:] = ks[1:] != ks[:-1]
        slot = np.cumsum(first) - 1  # slot of every sorted contribution
        start = np.nonzero(first)[0]
        rank = np.arange(ks.size) - start[slot]
        # the summation passes: pass t adds the t-th contribution of every slot
        self.passes = [(slot[rank == t], order[rank == t]) for t in range(int(rank.max()) + 1)]
        ukey = ks[first]
        # diagonal entries without a contribution (a cell with no edge) still hold A
        dkey = np.arange(m, dtype=np.int64) * (m + 1)
        allkey = np.union1d(ukey, dkey)
        self.n_slots = allkey.size
        self.slot_of_sum = np.searchsorted(allkey, ukey)
        self.slot_of_diag = np.searchsorted(allkey, dkey)
        srow, scol = allkey // m, allkey % m
        # CSC order of the slots (column, then row), as ``tocsc`` of the canonical CSR
        self.csc = np.lexsort((srow, scol))
        self.csc_row = srow[self.csc].astype(np.int32)
        self.csc_col = scol[self.csc]

    def build(self, k, fe, zb, ws, dt, h):
        vals = []
        rhs = self.A_act * h[self.act]
        for ok, pok, qok, qa, ip in self.orient:
            kk = k[ok] * dt
            vals.append(kk / fe[pok])
            vals.append(-kk[qa] / fe[qok[qa]])
            known = zb[pok] - np.where(qa, zb[qok], ws[qok])
            np.add.at(rhs, ip, -kk * known)
        v = np.concatenate(vals)
        sums = np.empty(self.slot_of_sum.size)
        s0, o0 = self.passes[0]
        sums[s0] = v[o0]
        for s_t, o_t in self.passes[1:]:
            sums[s_t] += v[o_t]
        total = np.zeros(self.n_slots)
        total[self.slot_of_sum] = sums
        total[self.slot_of_diag] = self.A_act + total[self.slot_of_diag]
        data = total[self.csc]
        keep = data != 0.0
        if keep.all():
            indices, cols = self.csc_row, self.csc_col
        else:
            data, indices, cols = data[keep], self.csc_row[keep], self.csc_col[keep]
        indptr = np.zeros(self.m + 1, dtype=np.int32)
        np.cumsum(np.bincount(cols, minlength=self.m), out=indptr[1:])
        return csc_matrix((data, indices, indptr), shape=(self.m, self.m)), rhs


#: cell -> incident edge ids (CSR) of recent geometries, keyed by ``id``; the edge array is
#: kept and compared by identity, so a new geometry that reuses an id is never confused
_INCIDENCE: dict[int, tuple] = {}


def incidence(geom):
    """``(ptr, eid)``: the edges incident to cell ``c`` are ``eid[ptr[c]:ptr[c + 1]]``."""
    hit = _INCIDENCE.get(id(geom))
    if hit is not None and hit[0] is geom.i:
        return hit[1], hit[2]
    cells = np.concatenate([geom.i, geom.j])
    eid = np.concatenate([np.arange(geom.i.size), np.arange(geom.j.size)])
    order = np.argsort(cells, kind="stable")
    ptr = np.zeros(geom.n + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(np.bincount(cells, minlength=geom.n))
    if len(_INCIDENCE) >= 8:
        _INCIDENCE.clear()
    _INCIDENCE[id(geom)] = (geom.i, ptr, eid[order])
    return ptr, eid[order]


def edges_of(geom, cells):
    """Ids of the edges incident to ``cells`` (an edge between two of them twice)."""
    ptr, eid = incidence(geom)
    cells = np.asarray(cells, dtype=np.int64)
    start = ptr[cells]
    lens = ptr[cells + 1] - start
    off = np.repeat(start - (np.cumsum(lens) - lens), lens)
    return eid[off + np.arange(int(lens.sum()))]


def ring_masks(geom, seeds, rings):
    """Masks of the cells within ``0 .. rings`` graph steps of the ``seeds`` mask: entry ``r``
    is the mask of the cells at most ``r`` steps away (the neighbours over every edge)."""
    mask = np.asarray(seeds, dtype=bool).copy()
    out = [mask.copy()]
    front = np.nonzero(mask)[0]
    for _ in range(rings):
        if front.size:
            e = edges_of(geom, front)
            nb = np.concatenate([geom.i[e], geom.j[e]])
            nb = nb[~mask[nb]]
            mask[nb] = True
            front = np.unique(nb)
        out.append(mask.copy())
    return out


class SubGeometry:
    """The cells of a window of a geometry and the edges between them, renumbered: cell ``k``
    is the global cell ``cells[k]``, edge ``k`` the global edge ``edges[k]``. Both lists are
    ascending, so every loop over the cells or edges of the window visits them in the order of
    the whole geometry."""

    def __init__(self, geom, mask):
        self.cells = np.nonzero(mask)[0]
        pos = -np.ones(geom.n, dtype=np.int64)
        pos[self.cells] = np.arange(self.cells.size)
        e = np.unique(edges_of(geom, self.cells))
        e = e[mask[geom.i[e]] & mask[geom.j[e]]]
        self.edges = e
        self.n = int(self.cells.size)
        self.i = pos[geom.i[e]]
        self.j = pos[geom.j[e]]
        self.length_m = geom.length_m[e]
        self.face_m = geom.face_m[e]
        self.area_m2 = geom.area_m2[self.cells]


#: graph steps from the ice that a transport solve reads: its unknowns are the ice and the
#: land ring (1), the residual of the new state also its ring (2) and the water beyond (3)
SOLVE_RINGS = 3


#: the last edge set (Cryo 2.0 E-edges): ``(geom, land, ocean, lake, has, result)``. The set
#: depends only on the ice mask and the cell classes; the residual of every Picard iteration
#: asks for it with the mask of the step (unchanged unless ice reached a new cell)
_EDGES_LAST: list = [None]


def _edges(geom, h, land, ocean, lake):
    """Cells that are unknowns (ice cells and their land ring) and the edges of the solve.

    Evaluated on the edges incident to the ice and to the unknowns only (GWC-PERF-02): every
    edge that could qualify has such an end, so the sets are those of the scan over all
    edges of the world (:func:`_edges_full`), in the same ascending order. The arrays
    returned are shared with the next call for the same mask: callers only read them."""
    has = (h > 0) & land
    last = _EDGES_LAST[0]
    if (
        last is not None
        and last[0] is geom
        and last[1] is land
        and last[2] is ocean
        and last[3] is lake
        and np.array_equal(last[4], has)
    ):
        return last[5]
    out = _edges_of_mask(geom, has, land, ocean, lake)
    _EDGES_LAST[0] = (geom, land, ocean, lake, has, out)
    return out


def _edges_of_mask(geom, has, land, ocean, lake):
    water = ocean | lake
    eh = edges_of(geom, np.nonzero(has)[0])
    hi_, hj_ = geom.i[eh], geom.j[eh]
    ring = np.zeros(has.size, dtype=bool)
    ring[hj_[has[hi_]]] = True
    ring[hi_[has[hj_]]] = True
    act = (has | ring) & land
    cand = np.zeros(geom.i.size, dtype=bool)
    cand[edges_of(geom, np.nonzero(act)[0])] = True
    c = np.nonzero(cand)[0]
    gi, gj = geom.i[c], geom.j[c]
    use = (act[gi] & (act[gj] | water[gj])) | (act[gj] & (act[gi] | water[gi]))
    return act, water, c[use]


def _edges_full(geom, h, land, ocean, lake):
    """Reference form of :func:`_edges`: the scan over every edge of the world."""
    water = ocean | lake
    has = (h > 0) & land
    ring = np.zeros(h.size, dtype=bool)
    ring[geom.j[has[geom.i]]] = True
    ring[geom.i[has[geom.j]]] = True
    act = (has | ring) & land
    gi, gj = geom.i, geom.j
    use = (act[gi] & (act[gj] | water[gj])) | (act[gj] & (act[gi] | water[gi]))
    return act, water, np.nonzero(use)[0]


def _coefficients(geom, e, h, f_of, zb_of, water, ws, a_yr, n):
    """Face conductances ``k`` (m2/yr), body fractions, beds and surfaces at state ``h``."""
    ea, eb = geom.i[e], geom.j[e]
    fe = np.clip(np.asarray(f_of(h), dtype=np.float64), F_FLOOR, 1.0)
    zb = np.asarray(zb_of(h), dtype=np.float64)
    s = np.where(water, ws, zb + h / fe)
    sa, sb = s[ea], s[eb]
    up = np.where(sa >= sb, ea, eb)
    H_up = np.where(water[up], 0.0, h[up] / fe[up])
    L = geom.length_m[e]
    grad = (sb - sa) / L
    d = glen_gamma(a_yr, n) * H_up ** (n + 2) * (grad * grad + SLOPE_EPS**2) ** ((n - 1) / 2.0)
    k = d * geom.face_m[e] * fe[up] / L
    return k, fe, zb, s


def residual(geom, h_old, h_new, f_of, zb_of, land, ocean, lake, water_surface, dt,
             a_yr=GLEN_A_YR, n=GLEN_N, skip_edges=None):  # fmt: skip
    """Nonlinear residual (m3, per cell) of the backward-Euler transport equation at the
    final unknowns ``h_new``: ``A (h_new - h_old) + dt sum_b Q_ab(h_new)`` with every
    coefficient evaluated at ``h_new``. Only cells that are unknowns (land) carry a residual;
    the edges are those of the solve (ice cells, their land ring, adjacent water)."""
    h_old = np.asarray(h_old, dtype=np.float64)
    h_new = np.asarray(h_new, dtype=np.float64)
    ws = np.asarray(water_surface, dtype=np.float64)
    act, water, e = _edges(geom, np.maximum(h_old, h_new), land, ocean, lake)
    k, _fe, _zb, s = _coefficients(geom, e, h_new, f_of, zb_of, water, ws, a_yr, n)
    q = k * (s[geom.i[e]] - s[geom.j[e]]) * dt
    if skip_edges is not None:
        q = np.where(np.isin(e, skip_edges), 0.0, q)
    net = np.zeros(h_new.size)
    np.add.at(net, geom.i[e], q)
    np.add.at(net, geom.j[e], -q)
    r = geom.area_m2 * (h_new - h_old) + net
    return np.where(land, r, 0.0)


def step(geom, h, f_of, zb_of, land, ocean, lake, water_surface, dt, picard=None,
         a_yr=GLEN_A_YR, n=GLEN_N, tol: SolverTol = DEFAULT_TOL, embed=None):  # fmt: skip
    """One fully implicit transport solve over ``dt`` years. ``h`` (n,) m cell-mean dense ice.

    ``embed = (cells, n_world)`` when ``geom`` is a :class:`SubGeometry` window of a larger
    world: the clamp correction is then summed in the layout of the whole world (the same
    floating-point sum as a solve on the whole world).

    ``f_of(h) -> (n,)`` body fraction of the cell, ``zb_of(h) -> (n,)`` mean bed under the
    body (m, sea level datum); ``land`` (n,) cells that can hold grounded ice; ``ocean`` /
    ``lake`` receivers; ``water_surface`` (n,) their surface (m). Returns ``(h', info)``:
    the edge ledger (indices into ``geom.i/j`` and signed volumes, m3 over the step), the
    calving into the sea / lakes per cell (m3), the corrections, and the solver record
    (``converged`` = the residual criterion of :class:`SolverTol` holds at the returned
    state; ``reason`` why the iteration stopped; residual norms). The function has no side
    effects: a caller that rejects the result simply discards it.
    """
    if picard is not None:  # legacy keyword: the iteration limit
        tol = replace(tol, max_iter=int(picard))
    h = np.asarray(h, dtype=np.float64)
    nn = h.size
    A = geom.area_m2
    gi, gj = geom.i, geom.j
    has = (h > 0) & land
    info = {
        "edges": np.zeros(0, dtype=np.int64),
        "q_m3": np.zeros(0),
        "calving_sea_m3": np.zeros(nn),
        "calving_lake_m3": np.zeros(nn),
        "clamp_correction_m3": 0.0,
        "converged": True,
        "reason": "no_ice",
        "picard_change_m": 0.0,
        "limited_donors": 0,
        "limited_defect_m3": 0.0,
        "iterations": 0,
        "linear_fail": False,
        "residual_max_m": 0.0,
        "residual_p95_m": 0.0,
        "residual_l1_rel": 0.0,
        "residual_history": [],
    }
    if not has.any() or dt <= 0:
        return h.copy(), info
    act, water, e = _edges(geom, h, land, ocean, lake)
    ea, eb = gi[e], gj[e]
    idx = -np.ones(nn, dtype=np.int64)
    m = int(act.sum())
    idx[act] = np.arange(m)
    ws = np.asarray(water_surface, dtype=np.float64)
    h_it = h.copy()
    new = h.copy()
    info["converged"] = False
    info["reason"] = "max_iter"
    hist = []
    X, Gs, Fs = [], [], []
    lu_solver = PatternLU()
    asm = StepAssembly(act, idx, ea, eb, A[act], m)
    for it in range(max(1, tol.max_iter)):
        k, fe, zb, _s = _coefficients(geom, e, h_it, f_of, zb_of, water, ws, a_yr, n)
        # matrix of the unknowns: A h' + dt sum k (s'_a - s'_b) = A h, s' = zb + h'/fe
        mat, rhs = asm.build(k, fe, zb, ws, dt, h)
        x = lu_solver.solve(mat, rhs)
        lin = float(np.abs(mat @ x - rhs).sum() / max(np.abs(rhs).sum(), 1e-30))
        if not np.all(np.isfinite(x)) or lin > tol.linear_rtol:
            info["linear_fail"] = True
            info["reason"] = "linear_fail"
            break
        prev = new
        new = h.copy()
        new[act] = x
        lin_k, lin_fe, lin_zb = k, fe, zb  # the coefficients this solution belongs to
        info["iterations"] = it + 1
        info["picard_change_m"] = float(np.abs(new[act] - prev[act]).max())
        # residual of the candidate with its own coefficients (negative cells clipped: the
        # limiter below acts on them; they are judged after it)
        r = residual(geom, h, np.maximum(new, 0.0), f_of, zb_of, land, ocean, lake, ws, dt,
                     a_yr, n)  # fmt: skip
        rm = np.abs(r) / A
        bound = tol.atol_m + tol.rtol * np.abs(new - h)
        free = act & (new >= 0)
        worst = float((rm - bound)[free].max()) if free.any() else -1.0
        hist.append(float(rm[act].max()))
        if worst <= 0.0:
            info["converged"] = True
            info["reason"] = "residual"
            break
        # stagnation: no halving of the worst residual over the last ``stall`` iterations
        # (a step this long will not converge; the caller retries it shorter)
        if len(hist) > tol.stall and hist[-1] > 0.5 * min(hist[: -tol.stall]):
            info["reason"] = "stagnation"
            break
        # next coefficient state: Anderson-accelerated Picard on the unknowns (Walker & Ni
        # 2011), falling back to the relaxed update when the least-squares mix is unusable
        x, gx = h_it[act], new[act]
        fx = gx - x
        X.append(x)
        Gs.append(gx)
        Fs.append(fx)
        if len(Fs) > tol.anderson + 1:
            X.pop(0)
            Gs.pop(0)
            Fs.pop(0)
        nxt = None
        if tol.anderson and len(Fs) >= 2:
            dF = np.stack([Fs[i + 1] - Fs[i] for i in range(len(Fs) - 1)], axis=1)
            dG = np.stack([Gs[i + 1] - Gs[i] for i in range(len(Gs) - 1)], axis=1)
            try:
                gam = np.linalg.lstsq(dF, fx, rcond=1e-10)[0]
                cand = gx - dG @ gam
                if np.all(np.isfinite(cand)):
                    nxt = cand
            except np.linalg.LinAlgError:
                nxt = None
        if nxt is None:
            nxt = gx if it == 0 else tol.relax * gx + (1.0 - tol.relax) * x
        h_it = h.copy()
        h_it[act] = np.maximum(nxt, 0.0)
    info["residual_history"] = hist
    if info["linear_fail"] and info["iterations"] == 0:
        return h.copy(), info
    # edge fluxes of the solved linear system: exactly what the matrix moved
    s_new = np.where(water, ws, lin_zb + new / lin_fe)
    q = lin_k * (s_new[ea] - s_new[eb]) * dt  # m3 over the step, + from a to b
    # a water receiver holds no ice: it can never be a donor
    q = np.where(water[eb], np.maximum(q, 0.0), q)
    q = np.where(water[ea], np.minimum(q, 0.0), q)
    # positivity: scale the outgoing fluxes of over-drained donors (receivers get less)
    limited = np.zeros(nn, dtype=bool)
    q_lin = q.copy()
    for _ in range(30):
        vol = A * h
        out = np.zeros(nn)
        inn = np.zeros(nn)
        np.add.at(out, ea, np.maximum(q, 0.0))
        np.add.at(out, eb, np.maximum(-q, 0.0))
        np.add.at(inn, eb, np.maximum(q, 0.0))
        np.add.at(inn, ea, np.maximum(-q, 0.0))
        v_new = vol - out + inn
        neg = (v_new < -1e-9 * np.maximum(vol, 1.0)) & act & (out > 0)
        if not neg.any():
            break
        info["limited_donors"] += int(neg.sum())
        limited |= neg
        r_ = np.ones(nn)
        r_[neg] = np.clip((vol[neg] + inn[neg]) / out[neg], 0.0, 1.0)
        q = np.where(q > 0, q * r_[ea], q * r_[eb])
    info["limited_defect_m3"] = float(np.abs(q - q_lin).sum())
    vol = A * h
    dv = np.zeros(nn)
    np.add.at(dv, ea, -q)
    np.add.at(dv, eb, q)
    v_new = vol + dv
    calv = np.where(water, np.maximum(v_new, 0.0), 0.0)
    info["calving_sea_m3"] = np.where(ocean, calv, 0.0)
    info["calving_lake_m3"] = np.where(lake & ~ocean, calv, 0.0)
    v_land = np.where(water, 0.0, v_new)
    neg = np.minimum(v_land, 0.0)
    if embed is not None:
        full = np.zeros(int(embed[1]))
        full[embed[0]] = neg
        neg = full
    clamp = float(-neg.sum())
    info["clamp_correction_m3"] = clamp
    v_land = np.maximum(v_land, 0.0)
    h_fin = v_land / A
    info["edges"] = e
    info["q_m3"] = q
    # final verdict on the returned state: residual with the final fluxes' constraint set
    touched = limited.copy()
    touched[ea[limited[ea] | limited[eb]]] = True
    touched[eb[limited[ea] | limited[eb]]] = True
    skip = e[limited[ea] | limited[eb]]
    r = residual(geom, h, h_fin, f_of, zb_of, land, ocean, lake, ws, dt, a_yr, n,
                 skip_edges=skip)  # fmt: skip
    rm = np.abs(r) / A
    free = act & ~limited
    bound = tol.atol_m + tol.rtol * np.abs(h_fin - h)
    if free.any():
        info["residual_max_m"] = float(rm[free].max())
        info["residual_p95_m"] = float(np.percentile(rm[free], 95))
        info["residual_l1_rel"] = float(
            np.abs(r[free]).sum() / max((A * np.abs(h_fin - h))[free].sum(), 1e-30)
        )
        if info["converged"] and float((rm - bound)[free].max()) > 0.0:
            info["converged"] = False
            info["reason"] = "residual_after_limiter"
    return h_fin, info
