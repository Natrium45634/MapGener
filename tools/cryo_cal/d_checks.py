"""CRYO-CAL-02 Q1/CAL43: the CRYO-AUDIT-01 D-symptoms on a generated world (counts of the
owner conflicts, read through ``tools/cryo_unification/regress.corrected``) and the polar
audit. Usage: python tools/cryo_cal/d_checks.py OUT_JSON WORLD=PKL [WORLD=PKL ...]"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cryo_unification"))
import regress as R  # noqa: E402


def main(out, pairs):
    res = {}
    for pair in pairs:
        w, pkl = pair.split("=", 1)
        p = pickle.load(open(pkl, "rb"))
        C = R.corrected(p)
        d = Path(out).parent / f"polar_{w}"
        d.mkdir(parents=True, exist_ok=True)
        try:
            pol = R.polar(p, d)
        except Exception as e:  # noqa: BLE001
            pol = {"status": f"error {type(e).__name__}: {e}"}
        res[w] = {k: v for k, v in C.items() if not k.startswith("_")}
        res[w]["polar_audit"] = {k: pol.get(k) for k in ("status", "hard_errors", "counts")}
        res[w]["biomes_validation_ok"] = p.biomes.validation.get("ok")
        print(
            w,
            json.dumps(
                {
                    k: res[w][k]
                    for k in (
                        "D1_E>10_but_H=0",
                        "D4_G>0_but_H=0",
                        "H>0_but_G=0",
                        "form>0_but_H=0",
                        "body_without_mass",
                        "actual_accumulation>potential",
                        "ice_over_post_volcanic_lake",
                    )
                }
            ),
            res[w]["polar_audit"].get("status"),
            res[w]["polar_audit"].get("hard_errors"),
        )
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
