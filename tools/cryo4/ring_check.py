"""A2 forcing precheck (BENCHMARK_PLAN §14): does the equilibrium reference touch the
two outer rings of the closed window? Writes docs/cryo4/d/refs/ring_check.json."""

import glob
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "cryo3"))
import minilab as ML  # noqa: E402


def outer_rings(nbr):
    r1 = (nbr < 0).any(axis=1)
    r2 = r1.copy()
    for d in range(6):
        j = nbr[:, d]
        ok = j >= 0
        r2[ok] |= r1[j[ok]]
    return r2


def main(ref_dir):
    out = {}
    for js in sorted(glob.glob(os.path.join(ref_dir, "*_dt*.json"))):
        name = os.path.basename(js)[:-5]
        meta = json.load(open(js))
        case, res = name.split("_r")[0], int(name.split("_r")[1].split("_")[0])
        g, _bed, _prob = ML.build(case, res)
        h = np.load(js[:-5] + ".npz")["h"]
        ring = outer_rings(g.nbr)
        touch = int(((h > 1.0) & ring).sum())
        eq = meta.get("status") == "equilibrium"
        out[name] = {
            "status": meta.get("status"),
            "ring_ice_cells": touch,
            "reference_valid": bool(eq and touch == 0),
        }
        print(name, out[name])
    json.dump(out, open(os.path.join(ref_dir, "ring_check.json"), "w"), indent=1)


if __name__ == "__main__":
    main(sys.argv[1])
