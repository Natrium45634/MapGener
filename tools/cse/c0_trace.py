"""CSE C0: runtime trace of the layer reads after the Earth stage on a stored world.

Loads a bank world from its checkpoint store up to the Earth stage (v53, which owns the
canonical cryosphere when the Earth ice is on), then regenerates every later group with
each group's ``layers`` dict replaced by a recording dict. Every ``[]``/``get``/``in`` read is
logged with the reading ``file:line``; whole-dict iteration (save, export, fingerprint) is
logged as a bulk read. The reads inside the Earth stage itself are not traced here (the
stage is taken from the checkpoint); they are found statically (C0_AUDIT.md).

    python tools/cse/c0_trace.py OUT.json --world B01 --store STORE
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

LOG: dict = defaultdict(lambda: defaultdict(set))
BULK: dict = defaultdict(set)
_HERE = Path(__file__).resolve()


def _site(depth: int = 2) -> str:
    f = sys._getframe(depth)
    while f is not None and Path(f.f_code.co_filename).resolve() == _HERE:
        f = f.f_back
    if f is None:
        return "?"
    fn = f.f_code.co_filename
    i = fn.find("hexworld")
    return f"{fn[i:] if i >= 0 else fn}:{f.f_lineno} ({f.f_code.co_name})"


class Recording(dict):
    group = "?"

    def __getitem__(self, k):
        LOG[(self.group, k)]["get"].add(_site())
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        LOG[(self.group, k)]["get"].add(_site())
        return dict.get(self, k, default)

    def __contains__(self, k):
        LOG[(self.group, k)]["in"].add(_site())
        return dict.__contains__(self, k)

    def items(self):
        BULK[self.group].add(_site())
        return dict.items(self)

    def values(self):
        BULK[self.group].add(_site())
        return dict.values(self)

    def __iter__(self):
        BULK[self.group].add(_site())
        return dict.__iter__(self)


def install() -> None:
    from hexworld import pipeline as P

    groups = dict((attr, g) for g, attr in P.GROUPS)
    for name in [n for n in dir(P) if n.startswith("_add_")]:
        orig = getattr(P, name)

        def wrap_all(project):
            for attr, g in groups.items():
                obj = getattr(project, attr, None)
                lay = getattr(obj, "layers", None)
                if isinstance(lay, dict) and not isinstance(lay, Recording):
                    rec = Recording(lay)
                    rec.group = g
                    try:
                        obj.layers = rec
                    except AttributeError:  # a read-only view (the biosphere state)
                        holder = getattr(obj, "state", None)
                        if holder is not None and getattr(holder, "layers", None) is lay:
                            holder.layers = rec

        def wrapped(*a, _orig=orig, _wrap=wrap_all, **kw):
            project = next(x for x in a if hasattr(x, "layout") and hasattr(x, "cache"))
            _wrap(project)  # the groups already there are read by this one
            out = _orig(*a, **kw)
            _wrap(project)
            return out

        setattr(P, name, wrapped)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--world", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--from-group", default="v54")
    args = ap.parse_args(argv)
    from hexworld.perf.checkpoints import CheckpointStore, run_with_checkpoints
    from hexworld.perf.worldbank import world_config

    install()
    t0 = time.perf_counter()
    project, dec = run_with_checkpoints(
        world_config(args.world), CheckpointStore(args.store), from_group=args.from_group,
        save_groups=[],
    )  # fmt: skip
    out = {
        "world": args.world,
        "from_group": args.from_group,
        "base_group": getattr(dec, "group", None),
        "seconds": round(time.perf_counter() - t0, 1),
        "reads": [
            {"group": g, "name": k, **{m: sorted(s) for m, s in v.items()}}
            for (g, k), v in sorted(LOG.items(), key=lambda t: (str(t[0][0]), str(t[0][1])))
        ],
        "bulk": {g: sorted(s) for g, s in BULK.items()},
    }
    Path(args.out).write_text(json.dumps(out, indent=1))
    print(len(out["reads"]), "names read;", out["seconds"], "s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
