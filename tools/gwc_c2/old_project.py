"""GWC-C2: an old project (written before the soil_mode fields existed) still opens and reuses.

Usage:
  python tools/gwc_c2/old_project.py save DIR     # run with the code BEFORE GWC-C2
  python tools/gwc_c2/old_project.py check DIR    # run with the code AFTER GWC-C2

``save`` writes a small project and its config.json. ``check`` loads that project with hash
verification, confirms the config has no ``soil_mode`` / ``deep_groundwater_tau_yr`` keys
and reads back as ``legacy``, regenerates with ``reuse=`` the loaded project and reports
which stages were reused (all of them must be, since legacy stage keys did not change) and
whether every layer is identical.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hexworld import Config, generate  # noqa: E402
from hexworld.io import load_project, save_project  # noqa: E402


def config() -> Config:
    return Config(seed="gwcC2old", width=64, height=48)


def save(out: Path) -> None:
    p = generate(config())
    save_project(p, out / "project")
    print("saved", out / "project")


def check(out: Path) -> dict:
    raw = json.loads((out / "project" / "config.json").read_text(encoding="utf-8"))
    hydro_raw = raw.get("hydrology", {})
    old_keys = sorted(k for k in hydro_raw if k in ("soil_mode", "deep_groundwater_tau_yr"))
    p_old = load_project(out / "project", verify=True)
    mode = p_old.config.hydrology.soil_mode
    p_new = generate(p_old.config, reuse=p_old)
    reused = list(p_new.stats.get("reused_stages", []))
    same, diff = 0, []
    for name, arr in p_old.layers.items():
        other = p_new.layers.get(name)
        if other is not None and np.array_equal(arr, other, equal_nan=True):
            same += 1
        else:
            diff.append(name)
    fresh = generate(p_old.config)
    fresh_diff = [
        n for n, a in p_old.layers.items()
        if not np.array_equal(a, fresh.layers.get(n), equal_nan=True)
    ]  # fmt: skip
    rec = {
        "soil_keys_in_old_config": old_keys,
        "loaded_mode": mode,
        "hash_verify": "passed",
        "reused_stages": reused,
        "layers_compared": len(p_old.layers),
        "layers_identical_after_reuse": same,
        "layers_different_after_reuse": diff,
        "layers_different_after_fresh_generation": fresh_diff,
    }
    (out / "old_project_check.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    print(json.dumps(rec, indent=1))
    return rec


if __name__ == "__main__":
    cmd, out = sys.argv[1], Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    {"save": save, "check": check}[cmd](out)
