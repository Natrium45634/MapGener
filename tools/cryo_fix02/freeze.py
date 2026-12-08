"""CRYO-FIX-02: freeze a built world into the kernel inputs of its canonical cryosphere.

Usage: python tools/cryo_fix02/freeze.py WORLD.pkl OUT.frz

The ``.frz`` pickle holds geometry, forcing, neighbours, the production parameters of the
owner stage, the published (restored) state and the stage summary
(``tools/cryo_cal/bench.Snapshot``). Read-only on the world.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "cryo_cal"))
from bench import Snapshot  # noqa: E402


def main(pkl, out):
    s = Snapshot(pkl)
    d = dict(geom=s.geom, forcing=s.forcing, nbr=s.nbr, params=s.params, published=s.published,
             summary=s.summary, shape=s.shape, input_hash=s.input_hash())  # fmt: skip
    pickle.dump(d, open(out, "wb"), protocol=pickle.HIGHEST_PROTOCOL)
    print(out, s.params.step_years, s.published.time_yr, d["input_hash"])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
