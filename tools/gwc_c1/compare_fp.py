"""GWC-C1 §7.1: compare two fingerprints of tools/gwc_c1/legacy_fingerprint.py.

Usage: python tools/gwc_c1/compare_fp.py BASE_DIR NEW_DIR [OUT_JSON]

Every array hash and every scalar must be identical (the legacy mode keeps its result).
Keys present on one side only are listed separately (a new key of the new code would be a
change of the legacy output too).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path


def compare(a: dict, b: dict) -> dict:
    out = {}
    for part in ("arrays", "scalars"):
        x, y = a[part], b[part]
        out[part] = {
            "compared": len(set(x) & set(y)),
            "different": sorted(k for k in set(x) & set(y) if x[k] != y[k]),
            "only_base": sorted(set(x) - set(y)),
            "only_new": sorted(set(y) - set(x)),
        }
    out["digest_equal"] = a["digest"] == b["digest"]
    out["identical"] = out["digest_equal"] and all(
        not out[p][k] for p in ("arrays", "scalars") for k in ("different", "only_base", "only_new")
    )
    return out


def main(base, new, out=None):
    res = {}
    for f in sorted(Path(base).glob("*.fp.json")):
        g = Path(new) / f.name
        if not g.exists():
            res[f.stem] = {"missing_in_new": True}
            continue
        r = compare(json.load(open(f)), json.load(open(g)))
        res[f.name.replace(".fp.json", "")] = r
        short = {p: {k: (v if isinstance(v, int) else len(v)) for k, v in r[p].items()}
                 for p in ("arrays", "scalars")}  # fmt: skip
        print(f.name, "IDENTICAL" if r["identical"] else "DIFFERENT", json.dumps(short))
        for p in ("arrays", "scalars"):
            for k in ("different", "only_base", "only_new"):
                if r[p][k]:
                    print("  ", p, k, r[p][k][:20])
    if out:
        json.dump(res, open(out, "w"), indent=1)
    return res


if __name__ == "__main__":
    main(*sys.argv[1:4])
