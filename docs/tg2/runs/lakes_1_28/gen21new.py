"""World #21 (w21e recreation) with the current code. argv: outdir"""

import dataclasses as dc
import os
import pickle
import resource
import sys
import time

from hexworld import pipeline as P
from hexworld import world_tools as wt

out = sys.argv[1]
cfg, through = wt.parse_world_code(
    open(os.path.join(os.path.dirname(__file__), "w20.code")).read().strip()
)
cfg = dc.replace(
    cfg,
    seed="qyuZcrTz",
    plates=dc.replace(cfg.plates, ridge_segment_km=300.0),
    terrain=dc.replace(cfg.terrain, forearc_width_km=100.0, intraplate_groups=1.0),
)
code = wt.world_code(cfg, through)
print(code, flush=True)
assert (
    code == open(os.path.join(os.path.dirname(__file__), "w21e", "run.log")).readline().strip()
), "config differs from w21e"
t0 = time.time()
p = P.generate(cfg, through=through)
print(
    "gen_s",
    round(time.time() - t0),
    "rss_GB",
    round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6, 2),
    flush=True,
)
with open(os.path.join(out, "p.pkl"), "wb") as f:
    pickle.dump(p, f, protocol=5)
print("saved", flush=True)
