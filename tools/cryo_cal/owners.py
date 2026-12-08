"""CRYO-CAL-02 CAL39: owner flags and consumers of the canonical revision on a world built
with earth (owner earth_v53) and without it (owner biomes_v50). Read-only.
Usage: python tools/cryo_cal/owners.py OUT_JSON WORLD=PKL [WORLD=PKL ...]"""

from __future__ import annotations

import json
import pickle
import sys

import numpy as np

from hexworld.cryo import stage as CS


def main(out, pairs):
    res = {}
    for pair in pairs:
        w, pkl = pair.split("=", 1)
        p = pickle.load(open(pkl, "rb"))
        C, s = CS.canonical(p)
        g = CS.grounded_ice(p)
        e = getattr(p, "earth", None)
        bsum = p.biomes.summary or {}
        r = {
            "earth_enabled": bool(p.config.earth.enabled),
            "canonical_owner": (s or {}).get("owner"),
            "canonical_revision": (s or {}).get("revision"),
            "canonical_status": (s or {}).get("status"),
            "biomes_cryo_revision_used": bsum.get("cryo_revision_used"),
            "biomes_cryosphere_owner": (bsum.get("cryosphere_unified") or {}).get("owner"),
            "earth_ice_owner": ((e.summary or {}).get("ice") or {}).get("owner") if e else None,
            "grounded_ice_cells_gt10m": int((g > 10).sum()) if g is not None else None,
            "body_cells": int((np.asarray(C["cryo_body_fraction_cell"]) > 0).sum()) if C else None,
            "biomes_ice_id_equals_cryo": bool(
                np.array_equal(
                    np.asarray(p.biomes.layers["ice_id"]).ravel(),
                    np.asarray(C["cryo_ice_id"]).ravel(),
                )
            )
            if C and "ice_id" in p.biomes.layers
            else None,
        }

        # consumers: what each one reports about its ice input
        def find(obj, key, depth=0):
            if isinstance(obj, dict):
                if key in obj:
                    return obj[key]
                for v in obj.values():
                    x = find(v, key, depth + 1) if depth < 4 else None
                    if x is not None:
                        return x
            return None

        for attr, data in vars(p).items():
            summ = getattr(data, "summary", None)
            if not isinstance(summ, dict):
                continue
            for key in ("subglacial_ice_source", "glacier_hexes"):
                x = find(summ, key)
                if x is not None:
                    r[f"{attr}:{key}"] = x
        mn = getattr(p, "minerals", None)
        r["minerals_present"] = mn is not None
        r["hydro_lake_subglacial_cells"] = int(
            np.asarray(p.hydro.layers.get("lake_subglacial_mask", np.zeros(1))).sum()
        )
        res[w] = r
        print(w, json.dumps(r, default=str))
    json.dump(res, open(out, "w"), indent=1, default=str)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
