"""GWC-C1: fingerprint of the legacy worlds (every array and scalar of the project).

Usage: python tools/gwc_c1/legacy_fingerprint.py OUT_DIR [NAME ...]

Run once on the commit before GWC-C1 and once after it (``orography_mode = "legacy"``, the
default): the two fingerprints must be identical (TZ GWC-C1 §7.1, A keeps its result).
Wall clocks and the list of reused stages are excluded (not deterministic).
"""

from __future__ import annotations

import json
import re
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "gwc_perf"))
sys.path.insert(0, str(ROOT / "tools" / "cryo_cal"))

import fingerprint as FP  # noqa: E402

from hexworld import Config, generate  # noqa: E402

VOLATILE = re.compile(
    r"(seconds|runtime_s|elapsed_s|wall_s|cpu_s|build_s|load_s|stage_s|spinup_s|"
    r"timings|reused_stages|_s'\]$)"
)


def configs() -> dict:
    import worlds

    base = Config(seed="gwcC1fp", width=96, height=64)
    return {
        "tg2_96x64": base,
        "legacy_engine_96x64": replace(base, erosion=replace(base.erosion, engine="legacy")),
        "calWarm": worlds.config("calWarm"),
        "planet_96x48": replace(Config(seed="gwcC1pl", width=96, height=48), mode="planet"),
    }


def main(out, names):
    cs = configs()
    for name in names or list(cs):
        t = time.time()
        p = generate(cs[name])
        arrays, scalars = FP.everything(p)
        scalars = {k: v for k, v in scalars.items() if not VOLATILE.search(k)}
        arrays = {k: v for k, v in arrays.items() if not VOLATILE.search(k)}
        rec = {"name": name, "arrays": arrays, "scalars": scalars,
               "digest": FP.digest(arrays), "generate_s": round(time.time() - t, 1)}  # fmt: skip
        Path(out).mkdir(parents=True, exist_ok=True)
        json.dump(rec, open(Path(out) / f"{name}.fp.json", "w"), default=str)
        print(name, rec["digest"], len(arrays), len(scalars), rec["generate_s"], flush=True)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2:])
