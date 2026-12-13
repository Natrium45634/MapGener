"""H0: how far the production seed D0 is from the equilibrium of the same synthetic problem.

    PYTHONPATH=src python tools/cryo4/seed_audit.py REFS_DIR OUT.json

For every C3-2a case with a converged transient reference (``tools/cryo3/refs.py``, start
from zero, dt 1 yr) it builds D0 exactly as the minilab start state ``d0`` does and reports:
seed and reference volume and area (ice h > 1 m), IoU, the net balance over the seeded body
and over the reference body (all cells with ice; m3/yr from ``source_of``, ablation on the
body fraction only; > 0 means the body must still grow, an equilibrium gives about 0), and
the share of the reference area and volume in cells of negative balance at the reference
surface (the ablation tongue D0 never seeds). Nothing is run in time; diagnostics only.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

_here = Path(__file__).resolve().parent.parent / "cryo3"
_spec = importlib.util.spec_from_file_location("minilab", _here / "minilab.py")
ML = importlib.util.module_from_spec(_spec)
sys.modules["minilab"] = ML
_spec.loader.exec_module(ML)

CASES = [("V05", 4), ("V05", 2), ("S-abl", 4), ("S-abl", 2), ("S-val", 4), ("S-cplx", 4),
         ("S-multi", 4), ("S-multi", 2)]  # fmt: skip
THIN = 1.0


def main(argv=None) -> int:
    argv = argv or sys.argv[1:]
    refs, out = Path(argv[0]), Path(argv[1])
    rows = {}
    for case, res in CASES:
        tag = f"{case}_r{res}_dt1"
        meta = json.loads((refs / f"{tag}.json").read_text())
        if meta.get("status") != "equilibrium":
            continue
        href = np.load(refs / f"{tag}.npz")["h"]
        g, bed, prob = ML.build(case, res)
        A = g.geom.area_m2
        h0 = ML.start_state("d0", g, prob, bed)
        b_ref = np.asarray(prob.source_of(href))  # m ice/yr at the reference surface
        b_seed = np.asarray(prob.source_of(h0))
        m_ref, m0 = href > THIN, h0 > THIN
        inter, union = (m_ref & m0).sum(), (m_ref | m0).sum()
        v_ref, v0 = float((href * A).sum()), float((h0 * A).sum())
        tongue = m_ref & (b_ref < 0)
        rows[tag] = {
            "v_ref_km3": v_ref / 1e9,
            "v_seed_over_ref": v0 / v_ref,
            "area_ref_km2": float(A[m_ref].sum() / 1e6),
            "area_seed_over_ref": float(A[m0].sum() / A[m_ref].sum()),
            "iou": float(inter / max(union, 1)),
            "seed_cells_outside_ref": int((m0 & ~m_ref).sum()),
            "ref_cells_not_seeded": int((m_ref & ~m0).sum()),
            "net_balance_seed_m3_yr": float((b_seed * A)[h0 > 0].sum()),
            "net_balance_ref_m3_yr": float((b_ref * A)[href > 0].sum()),
            "accumulation_m3_yr_ref": float((np.maximum(b_ref, 0) * A)[href > 0].sum()),
            "accumulation_m3_yr_seed": float((np.maximum(b_seed, 0) * A)[h0 > 0].sum()),
            "tongue_area_share_ref": float(A[tongue].sum() / A[m_ref].sum()),
            "tongue_volume_share_ref": float((href * A)[tongue].sum() / v_ref),
            "h_max_seed_m": float(h0.max()),
            "h_max_ref_m": float(href.max()),
        }
    out.write_text(json.dumps(rows, indent=1))
    for k, r in rows.items():
        print(k, {kk: round(v, 3) if isinstance(v, float) else v for kk, v in r.items()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
