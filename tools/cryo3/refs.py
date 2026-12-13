"""Transient references of BENCHMARK_PLAN §7.4, run until equilibrium or a year cap.

    PYTHONPATH=src python tools/cryo3/refs.py OUT_DIR CASE:RES:DT [CASE:RES:DT ...]

Each reference integrates the Lie transient of ``minilab`` from ``--start`` (default: zero
ice) in chunks of ``--chunk`` years and stops when, over the last 10 % of the elapsed time,
the mass changes by ≤ 1e-4 (relative) and the ice mask (h > 1 m) is unchanged; otherwise it
stops at ``--cap`` years with status ``not_reached``. Saves ``<tag>.npz`` (final h, mass/area
history) and ``<tag>.json`` (status, years, wall, steps, peak RSS). Existing outputs are skipped.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

import numpy as np

_spec = importlib.util.spec_from_file_location("minilab", Path(__file__).with_name("minilab.py"))
ML = importlib.util.module_from_spec(_spec)
sys.modules["minilab"] = ML
_spec.loader.exec_module(ML)


def check(times, mass, masks):
    """§7.4 test on the history so far: (passed, mass drift, mask changed)."""
    t_end = times[-1]
    sel = times >= 0.9 * t_end
    m = mass[sel]
    drift = float((m.max() - m.min()) / max(abs(m).mean(), 1e-30))
    i0 = int(np.argmax(sel))
    changed = int((masks[i0] != masks[-1]).sum())
    return drift <= 1e-4 and changed == 0, drift, changed


def run(case, res, dt, chunk, cap, snap, start="zero", h0=None):
    g, bed, prob = ML.build(case, res)
    n = g.geom.n
    land = np.ones(n, bool)
    no = np.zeros(n, bool)
    ws = np.zeros(n)
    area = g.geom.area_m2
    h = ML.start_state(start, g, prob, bed) if h0 is None else np.asarray(h0, float).copy()
    t = 0.0
    nsnap = max(1, int(round(snap / dt)))
    times = [0.0]
    mass = [float((area * h).sum())]
    ice = [float(area[h > 1.0].sum())]
    masks = [h > 1.0]
    steps = unconv = k = 0
    tic = time.perf_counter()
    status = "not_reached"
    drift = float("nan")
    changed = -1
    while t < cap - 1e-9:
        stop = min(cap, t + chunk)
        while t < stop - 1e-9:
            h, s_, u_ = ML.lie_step(prob, g, h, dt, land, no, ws)
            steps += s_
            unconv += u_
            t += dt
            k += 1
            if k % nsnap == 0:
                times.append(t)
                mass.append(float((area * h).sum()))
                mk = h > 1.0
                ice.append(float(area[mk].sum()))
                masks.append(mk)
        ok, drift, changed = check(np.array(times), np.array(mass), masks)
        if ok:
            status = "equilibrium"
            break
    wall = time.perf_counter() - tic
    return dict(
        g=g,
        h=h,
        times=np.array(times),
        mass=np.array(mass),
        area=np.array(ice),
        meta=dict(
            case=case,
            res_km=res,
            dt=dt,
            start=start,
            years=t,
            status=status,
            tail_mass_drift=drift,
            tail_mask_changed=changed,
            wall_s=wall,
            steps=steps,
            unconverged=unconv,
            peak_rss_mb=ML.peak_rss_mb(),
        ),
    )


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("out")
    p.add_argument("specs", nargs="+")
    p.add_argument("--chunk", type=float, default=2000.0)
    p.add_argument("--cap", type=float, default=40000.0)
    p.add_argument("--snap", type=float, default=10.0)
    p.add_argument("--start", default="zero")
    a = p.parse_args(argv)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    for spec in a.specs:
        case, res, dt = spec.split(":")
        res, dt = float(res), float(dt)
        tag = f"{case}_r{res:g}_dt{dt:g}" + ("" if a.start == "zero" else f"_{a.start}")
        if (out / f"{tag}.json").exists():
            continue
        r = run(case, res, dt, a.chunk, a.cap, a.snap, a.start)
        np.savez_compressed(
            out / f"{tag}.npz", h=r["h"], times=r["times"], mass=r["mass"], area=r["area"]
        )
        (out / f"{tag}.json").write_text(json.dumps(r["meta"], indent=1))
        m = r["meta"]
        print(
            f"{tag} {m['status']} years {m['years']:g} drift {m['tail_mass_drift']:.2e} "
            f"mask_changed {m['tail_mask_changed']} wall {m['wall_s']:.1f}s "
            f"unconv {m['unconverged']}",
            flush=True,
        )
    print("REFS_DONE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
