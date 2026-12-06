"""Spreading boundaries cut into ridge segments and transform faults (TG2-11, HexWorld 1.25)."""

from __future__ import annotations

import numpy as np

from hexworld.config import Config
from hexworld.stages.motion import PlateMotion
from hexworld.stages.plates import PlateModel, segment_divergent


def _grid(cell=10.0, w=3000.0, h=3000.0):
    xs = np.arange(0.0, w, cell) + 0.5 * cell
    ys = np.arange(0.0, h, cell) + 0.5 * cell
    return np.meshgrid(xs, ys)


def _oblique():
    # bisector of the two sites is oblique (~31 deg) to the spreading direction (+x)
    model = PlateModel.synthetic([(1000.0, 1200.0), (2000.0, 1800.0)])
    motion = PlateMotion.uniform([(-20.0, 0.0), (20.0, 0.0)])
    x, y = _grid()
    plate = model.plate_at(x, y)
    seg = segment_divergent(model, motion, x, y, plate, "Ab12", 300.0, 10.0, straightness=1.0)
    return model, motion, seg, x, y, plate


def test_oblique_spreading_boundary_becomes_ridges_and_transforms():
    model, motion, seg, x, y, plate = _oblique()
    assert len(seg.ridges) == 1
    r = seg.ridges[0]
    assert np.allclose(r.e, [1.0, 0.0])
    new = seg.plate_at(x, y)
    changed = new != plate
    assert 0.0 < changed.mean() < 0.2
    # boundary edges of the new raster: horizontal neighbours differ along ridge segments
    # (normal to x), vertical neighbours along transforms (parallel to x); a smooth
    # oblique line has both everywhere, the staircase has long runs of each
    h = new[:, 1:] != new[:, :-1]
    v = new[1:, :] != new[:-1, :]
    rows_with_h = h.any(axis=1)
    # inside a ridge segment the boundary stays in the same column for many rows
    cols = np.array([np.flatnonzero(rw)[0] if rw.any() else -1 for rw in h])
    run = np.diff(cols[rows_with_h]) == 0
    assert run.mean() > 0.8
    # transforms: horizontal runs of vertical edges longer than one cell
    assert v.sum(axis=1).max() >= 5
    # nothing changes far from the boundary
    f = np.hypot(x - 1000, y - 1200) - np.hypot(x - 2000, y - 1800)
    assert not changed[np.abs(f) > 600.0].any()


def test_staircase_function_agrees_with_plate_assignment():
    _model, _motion, seg, x, y, _plate = _oblique()
    new = seg.plate_at(x, y)
    g = seg._pair_difference(x, y, np.zeros_like(new), np.ones_like(new))
    near = np.abs(g) > 1.0
    assert np.all((g[near] < 0) == (new[near] == 0))


def test_skeleton_classifies_transforms_as_transform():
    """The normals of the staircase: ridge pieces open, transform pieces slide."""
    _model, motion, seg, x, y, _plate = _oblique()
    new = seg.plate_at(x, y)
    m = new[:, 1:] != new[:, :-1]
    bx, by = 0.5 * (x[:, 1:][m] + x[:, :-1][m]), y[:, 1:][m]
    nx, ny = seg.boundary_normal(bx, by, np.zeros(bx.size, int), np.ones(bx.size, int))
    ok = np.isfinite(nx)
    # horizontal steps are ridge pieces: normal along the spreading direction
    assert np.median(np.abs(nx[ok])) > 0.9
    m2 = new[1:, :] != new[:-1, :]
    tx, ty = x[1:, :][m2], 0.5 * (y[1:, :][m2] + y[:-1, :][m2])
    nx2, ny2 = seg.boundary_normal(tx, ty, np.zeros(tx.size, int), np.ones(tx.size, int))
    ok2 = np.isfinite(ny2)
    assert np.mean(np.abs(ny2[ok2]) > 0.7) > 0.5


def test_convergent_and_disabled_boundaries_stay_smooth():
    model = PlateModel.synthetic([(1000.0, 1200.0), (2000.0, 1800.0)])
    x, y = _grid()
    plate = model.plate_at(x, y)
    closing = PlateMotion.uniform([(20.0, 0.0), (-20.0, 0.0)])
    assert segment_divergent(model, closing, x, y, plate, "Ab12", 300.0, 10.0).ridges == []
    opening = PlateMotion.uniform([(-20.0, 0.0), (20.0, 0.0)])
    assert segment_divergent(model, opening, x, y, plate, "Ab12", 0.0, 10.0).ridges == []


def test_deterministic_and_hashed():
    _m, _mo, a, x, y, _p = _oblique()
    _m, _mo, b, *_ = _oblique()
    assert a.model_hash() == b.model_hash() != a.base().model_hash()
    assert np.array_equal(a.plate_at(x, y), b.plate_at(x, y))


def test_settings_saved_before_ridges_keep_smooth_borders():
    d = Config().to_dict()
    assert Config.from_dict(d).plates.ridge_segment_km == 300.0
    d["plates"].pop("ridge_segment_km")
    assert Config.from_dict(d).plates.ridge_segment_km == 0.0


def test_slow_and_transtensional_openings_are_segmented_too():
    """1.25: slow rifts (2-5 mm/yr) and oblique (transtensional) openings get ridges."""
    model = PlateModel.synthetic([(1000.0, 1200.0), (2000.0, 1800.0)])
    x, y = _grid()
    plate = model.plate_at(x, y)
    # slow spreading, ~3.9 mm/yr (world #20, strait 403,259)
    slow = PlateMotion.uniform([(-1.95, 0.0), (1.95, 0.0)])
    s = segment_divergent(model, slow, x, y, plate, "Ab12", 300.0, 10.0)
    assert len(s.ridges) == 1
    # transtension: mostly sliding along the boundary, a small opening component
    n = np.array([1000.0, 600.0]) / np.hypot(1000.0, 600.0)
    t = np.array([-n[1], n[0]])
    v = 10.0 * (0.3 * n + 0.95 * t)
    tt = PlateMotion.uniform([tuple(-v), tuple(v)])
    seg = segment_divergent(model, tt, x, y, plate, "Ab12", 300.0, 10.0)
    assert len(seg.ridges) == 1
    # below 2 mm/yr nothing is cut
    crawl = PlateMotion.uniform([(-0.5, 0.0), (0.5, 0.0)])
    assert segment_divergent(model, crawl, x, y, plate, "Ab12", 300.0, 10.0).ridges == []


def test_segments_vary_and_curved_rifts_keep_their_shape():
    """TG2-19 (log v1.2): the 1.25 staircase cut every curved rifted coast into straight
    pieces of 0.5-1.5 x 300 km, a regular saw along the whole margin. Segment lengths are
    now lognormal and the straightness differs between boundaries."""
    from hexworld.stages.plates import TRANSFORM_RAMP_KM

    model = PlateModel.synthetic([(1000.0, 1200.0), (2000.0, 1800.0)])
    motion = PlateMotion.uniform([(-20.0, 0.0), (20.0, 0.0)])
    x, y = _grid()
    plate = model.plate_at(x, y)

    def column_runs(seg):
        new = seg.plate_at(x, y)
        h = new[:, 1:] != new[:, :-1]
        has = h.any(axis=1)
        cols = np.array([np.flatnonzero(rw)[0] if rw.any() else -1 for rw in h])
        return float(np.mean(np.diff(cols[has]) == 0))

    # straightness 0: the oblique boundary keeps its slope between the offsets
    flat = segment_divergent(model, motion, x, y, plate, "Ab12", 300.0, 10.0, straightness=0.0)
    assert column_runs(flat) < 0.6
    runs, lengths = [], []
    for k in range(16):
        seg = segment_divergent(model, motion, x, y, plate, f"s{k}", 150.0, 10.0)
        runs.append(column_runs(seg))
        r = seg.ridges[0]
        cut = np.flatnonzero(np.isclose(np.diff(r.s_nodes), TRANSFORM_RAMP_KM))
        ends = np.concatenate([[r.s_nodes[0]], r.s_nodes[cut + 1], [r.s_nodes[-1]]])
        lengths += list(np.diff(ends)[1:-1])  # interior segments only
    assert max(runs) - min(runs) > 0.3  # some boundaries stairs, others curved
    lengths = np.asarray(lengths)
    assert lengths.std() / lengths.mean() > 0.4  # 0.5-1.5 x uniform gives 0.29
