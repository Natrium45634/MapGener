"""CRYO-CAL-02 test stand: frozen snapshots of a world and diagnostic runs of the production
cryosphere kernel (``hexworld.cryo``). Nothing here changes the production model: variants
are new kernel objects built from copies of the frozen inputs, parameter studies pass
parameters through the public dataclasses or wrap a module function for one call only
(``patched``), and every run reports its inputs' hash.
"""

from __future__ import annotations

import contextlib
import hashlib
import pickle
import time
from dataclasses import replace

import numpy as np

from hexworld.cryo import model as M
from hexworld.cryo import smb as S
from hexworld.cryo import stage as CS
from hexworld.cryo import transport as T
from hexworld.cryo import views as V
from hexworld.cryo.smb import FACET_W, RHO_ICE

RHO_W = 1000.0


class Snapshot:
    """Frozen inputs of one world: geometry, forcing, neighbours, production parameters, the
    published state and the summary of the owner stage."""

    def __init__(self, pkl_path: str):
        t = time.perf_counter()
        self.project = pickle.load(open(pkl_path, "rb"))
        p = self.project
        self.config = p.config
        self.geom, self.forcing, self.nbr, self.invalid = CS.build(p.config, p)
        self.summary = (p.earth.summary or {}).get("ice", {})
        self.owner = self.summary.get("owner", "earth_v53")
        self.params = CS.params(p.config, self.owner)
        self.cr = M.Cryosphere(self.geom, self.forcing, self.params, nbr=self.nbr)
        self.layers = p.earth.layers
        self.published = CS.restore(self.cr, self.layers, self.summary)
        self.load_s = time.perf_counter() - t
        self.shape = (p.layout.height, p.layout.width)

    def kernel(self, forcing=None, **param_changes) -> M.Cryosphere:
        f = forcing if forcing is not None else self.forcing
        cp = replace(self.params, **param_changes) if param_changes else self.params
        return M.Cryosphere(self.geom, f, cp, nbr=self.nbr)

    def forcing_variant(self, dT=0.0, p_scale=1.0, sub_scale=1.0):
        f = self.forcing
        return replace(
            f,
            t_m=np.where(f.land[None], f.t_m + dT, f.t_m),
            p_m=f.p_m * p_scale,
            sub_m=f.sub_m * sub_scale,
        )

    def input_hash(self) -> str:
        h = hashlib.sha1()
        f = self.forcing
        for a in (
            f.t_m,
            f.p_m,
            f.sub_m,
            f.sigma_m,
            f.z_m,
            f.land,
            f.ocean,
            f.lake,
            self.geom.area_m2,
            self.geom.i,
            self.geom.j,
        ):
            h.update(np.ascontiguousarray(a).tobytes())
        return h.hexdigest()[:16]

    def save_frozen(self, path):
        f, g = self.forcing, self.geom
        np.savez_compressed(
            path,
            t_m=f.t_m.astype(np.float32),
            p_m=f.p_m.astype(np.float32),
            sub_m=f.sub_m.astype(np.float32),
            lat_deg=f.lat_deg.astype(np.float32),
            sigma_m=f.sigma_m.astype(np.float32),
            z_m=f.z_m.astype(np.float32),
            land=f.land,
            ocean=f.ocean,
            lake=f.lake,
            edges_i=g.i.astype(np.int32),
            edges_j=g.j.astype(np.int32),
            length_m=g.length_m.astype(np.float32),
            face_m=g.face_m.astype(np.float32),
            area_m2=g.area_m2,
            ice_kg=self.published.ice_kg,
            firn_kg=self.published.firn_kg.astype(np.float32),
            span_yr=self.published.span_yr.astype(np.float32),
        )


@contextlib.contextmanager
def patched(module, name, value):
    """Temporarily replace ``module.name`` (diagnostic parameter studies only)."""
    old = getattr(module, name)
    setattr(module, name, value)
    try:
        yield
    finally:
        setattr(module, name, old)


@contextlib.contextmanager
def glen_a(a_yr):
    """Run the transport with another Glen rate factor (the production default is bound as a
    default argument of ``transport.step``)."""
    orig = T.step

    def step(*args, **kw):
        kw.setdefault("a_yr", a_yr)
        return orig(*args, **kw)

    with patched(T, "step", step):
        yield


class PicardProbe:
    """Records every production transport solve (Picard convergence, iterations, change)."""

    def __init__(self):
        self.calls = []

    @contextlib.contextmanager
    def active(self):
        orig = T.step

        def step(*args, **kw):
            h_new, info = orig(*args, **kw)
            # a key the solver did not report is unknown (None), never "converged" / 0
            g = lambda k, cast: None if info.get(k) is None else cast(info[k])  # noqa: E731
            self.calls.append(
                (
                    g("converged", bool),
                    g("iterations", int),
                    g("picard_change_m", float),
                    float(args[8] if len(args) > 8 else kw.get("dt", np.nan)),
                    g("residual_max_m", float),
                    info.get("reason"),
                )
            )
            return h_new, info

        with patched(T, "step", step):
            yield self

    def summary(self):
        if not self.calls:
            return {"solves": 0}
        known = [x for x in self.calls if x[0] is not None]
        c = np.array([x[0] for x in known], dtype=bool)
        it = np.array([x[1] for x in self.calls if x[1] is not None], dtype=float)
        ch = np.array([x[2] for x in self.calls if x[2] is not None], dtype=float)
        rs = np.array([x[4] for x in self.calls if x[4] is not None], dtype=float)
        reasons = {}
        for x in self.calls:
            reasons[str(x[5])] = reasons.get(str(x[5]), 0) + 1
        nan = float("nan")
        return {
            "solves": len(self.calls),
            "converged_unknown": len(self.calls) - len(known),
            "picard_converged_share": float(c.mean()) if c.size else None,
            "picard_unconverged": int((~c).sum()),
            "iterations_mean": float(it.mean()) if it.size else None,
            "max_picard_change_m": float(ch.max()) if ch.size else nan,
            "p95_picard_change_m": float(np.percentile(ch, 95)) if ch.size else nan,
            "max_residual_m": float(rs.max()) if rs.size else None,
            "reasons": reasons,
        }


def run_span(cr, st, years, record_every=None, ledger=None):
    """Advance a copy of ``st`` by ``years``; returns (state, ledger, trajectory)."""
    st = st.copy()
    led = ledger if ledger is not None else M.new_ledger(st)
    traj = []
    end = st.time_yr + years
    step = record_every or years
    while st.time_yr < end - 1e-9:
        cr.run(st, min(step, end - st.time_yr), led)
        traj.append(metrics(cr, st))
    M.close_ledger(led, st)
    return st, led, traj


def metrics(cr, st):
    h = st.ice_kg / (RHO_ICE * cr.A)
    f = cr.body_fraction(h)
    A_b = f * cr.A
    Hb = np.where(A_b > 0, st.ice_kg / RHO_ICE / np.maximum(A_b, 1e-30), 0.0)
    w = A_b / max(A_b.sum(), 1e-30)
    return {
        "year": float(st.time_yr),
        "ice_kg": float(st.ice_kg.sum()),
        "firn_kg": float(st.firn_kg.sum()),
        "area_km2": float(A_b.sum() / 1e6),
        "H_mean_body_m": float((w * Hb).sum()),
        "H_max_m": float(Hb.max()) if Hb.size else 0.0,
        "cells": int((f > 0).sum()),
    }


def compare(cr, a, b):
    """Differences of two states on the same kernel (area-weighted, body support)."""
    ha = a.ice_kg / (RHO_ICE * cr.A)
    hb = b.ice_kg / (RHO_ICE * cr.A)
    fa, fb = cr.body_fraction(ha), cr.body_fraction(hb)
    A = cr.A
    Ha = np.where(fa > 0, ha / np.maximum(fa, 1e-30), 0.0)
    Hb = np.where(fb > 0, hb / np.maximum(fb, 1e-30), 0.0)
    union = (fa > 0) | (fb > 0)
    wA = A * np.maximum(fa, fb)
    jacc = float((A * np.minimum(fa, fb)).sum() / max((A * np.maximum(fa, fb)).sum(), 1e-30))
    ma, mb = a.ice_kg.sum(), b.ice_kg.sum()
    aa, ab = (fa * A).sum(), (fb * A).sum()
    l1 = float(
        (wA * np.abs(Ha - Hb))[union].sum() / max((wA * np.maximum(Ha, Hb))[union].sum(), 1e-30)
    )
    return {
        "rel_mass_diff": float(abs(ma - mb) / max(ma, mb, 1.0)),
        "rel_area_diff": float(abs(aa - ab) / max(aa, ab, 1.0)),
        "jaccard": jacc,
        "H_L1_norm": l1,
        "max_abs_dH_m": float(np.abs(Ha - Hb).max()) if Ha.size else 0.0,
        "cells_only_a": int(((fa > 0) & (fb <= 0)).sum()),
        "cells_only_b": int(((fb > 0) & (fa <= 0)).sum()),
    }


def facet_firn_area(cr, st):
    """Diagnostic: plan area (m2) of the facets holding firn off the body, by any amount."""
    if not cr.on.size:
        return np.zeros(cr.n)
    h = st.ice_kg / (RHO_ICE * cr.A)
    cov = cr.facet_cover(cr.body_fraction(h))
    fk = st.firn_kg[:, cr.on]
    occ = (fk * (1.0 - cov)) > 0
    out = np.zeros(cr.n)
    out[cr.on] = (FACET_W[:, None] * (1.0 - cov) * occ).sum(axis=0) * cr.A_land[cr.on]
    return out


__all__ = [
    "Snapshot",
    "patched",
    "glen_a",
    "PicardProbe",
    "run_span",
    "metrics",
    "compare",
    "facet_firn_area",
    "V",
    "S",
    "T",
    "M",
    "CS",
    "RHO_ICE",
    "RHO_W",
]
