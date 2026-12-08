"""GWC-PERF: compare the fingerprints of two runs of the same world.

Usage: python tools/gwc_perf/compare.py DIR_A DIR_B NAME [VOLATILE.json]
Arrays must be bitwise identical; scalars (floats compared as exact hex) too, except the
keys listed in VOLATILE.json (run-time measurements found to differ between two runs of
the unchanged code) and the run-time keys matched by ``VOLATILE_RE`` (``seconds``,
``runtime_s``, ``build_s`` ... wall clocks). Prints a JSON verdict; exit code 1 on any difference.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

#: scalar keys that are wall-clock measurements (two runs of the same code differ there)
VOLATILE_RE = re.compile(
    r"\['(seconds|runtime_s|elapsed_s|wall_s|cpu_s|build_s|load_s|stage_s|spinup_s)'\]$"
)


def main(a, b, name, volatile=None):
    fa = json.load(open(Path(a) / f"{name}.fp.json"))
    fb = json.load(open(Path(b) / f"{name}.fp.json"))
    vol = set(json.load(open(volatile))) if volatile else set()
    sa = (
        json.load(open(Path(a) / f"{name}.sc.json"))
        if (Path(a) / f"{name}.sc.json").exists()
        else {}
    )
    sb = (
        json.load(open(Path(b) / f"{name}.sc.json"))
        if (Path(b) / f"{name}.sc.json").exists()
        else {}
    )
    arr = {
        "only_a": sorted(set(fa) - set(fb)),
        "only_b": sorted(set(fb) - set(fa)),
        "changed": sorted(k for k in set(fa) & set(fb) if fa[k] != fb[k]),
    }
    keys = {k for k in (set(sa) | set(sb)) - vol if not VOLATILE_RE.search(k)}
    vol |= {k for k in set(sa) | set(sb) if VOLATILE_RE.search(k)}
    sc_changed = sorted(k for k in keys if sa.get(k) != sb.get(k))
    ok = not any(arr.values()) and not sc_changed
    print(json.dumps({"name": name, "identical": ok, "arrays": len(fa),
                      "scalars_compared": len(keys), "volatile_ignored": len(vol),
                      "array_diff": {k: v[:20] for k, v in arr.items()},
                      "scalar_diff": sc_changed[:40], "scalar_diff_n": len(sc_changed)},
                     indent=1))  # fmt: skip
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:5]))
