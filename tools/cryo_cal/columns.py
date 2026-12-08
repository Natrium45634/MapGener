"""CRYO-CAL-02 CAL24/25/28: single-column climate fixtures on the production kernel
(flow off, one 1 km2 cell, 3000 yr). Wet vs dry mountain at the same temperature, cold dry
vs cold snowy continent, and a dry-valley column where the sublimation potential exceeds the
snowfall. Wind drift is not implemented in the kernel: it is reported, not measured as 0.

Usage: python tools/cryo_cal/columns.py OUT_CSV
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fixtures import cells  # noqa: E402
from hexworld.cryo import model as M  # noqa: E402

SEAS = -10.0 * np.cos(2 * np.pi * (np.arange(12) - 0.5) / 12.0)


def column(t_ann, p_month, sub_month, years=3000.0):
    cr = cells(t_ann + SEAS, p_month, sub=sub_month, step_years=50.0, first_step_years=1.0)
    st = cr.initial_state("cold_start")
    led = M.new_ledger(st)
    cr.run(st, years, led)
    M.close_ledger(led, st)
    snowfall = float(led["snowfall_kg"] / years)
    return dict(
        ice_kg_m2=float(st.ice_kg.sum() / cr.A.sum()),
        firn_kg_m2=float(st.firn_kg.sum() / cr.A.sum()),
        body_fraction=float(cr.body_fraction(st.ice_kg / (917.0 * cr.A))[0]),
        snowfall_kg_m2_yr=snowfall / float(cr.A.sum()),
        sublimation_share=float(
            (led["snow_sublimation_kg"] + led["firn_sublimation_kg"] + led["ice_sublimation_kg"])
            / max(led["snowfall_kg"], 1.0)
        ),
        melt_share=float(
            (led["snow_melt_kg"] + led["firn_melt_kg"] + led["ice_melt_kg"])
            / max(led["snowfall_kg"], 1.0)
        ),
        residual=led["relative_residual"],
    )


CASES = [
    ("CAL24", "wet mountain", -8.0, 150.0, 2.0),
    ("CAL24", "dry mountain", -8.0, 20.0, 2.0),
    ("CAL25", "cold snowy continent", -15.0, 25.0, 1.0),
    ("CAL25", "cold dry continent", -15.0, 2.0, 1.0),
    ("CAL28", "dry valley (sublimation > snowfall)", -20.0, 3.0, 8.0),
    ("CAL28", "same, sublimation 2 mm/month", -20.0, 3.0, 2.0),
]


def main(out):
    rows = []
    for cid, name, t, p, sub in CASES:
        r = column(t, p, sub)
        rows.append(
            dict(
                id=cid,
                case=name,
                t_ann_c=t,
                p_mm_month=p,
                sub_mm_month=sub,
                **r,
                wind_drift="not implemented (no redistribution, no drift sublimation)",
            )
        )
        print(cid, name, {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()})
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


if __name__ == "__main__":
    main(sys.argv[1])
