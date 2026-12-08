"""GWC 1.1 HYD-01: the actual stage -> layer dependency graph of one generation.

Usage: python tools/gwc_hyd/trace_dag.py WORLD OUT_DIR [--small]

WORLD is a name of ``tools/cryo_cal/worlds.py``. ``--small`` keeps its climate settings but
generates a 120x80 window: the graph is the same, the run is short.

Every ``layers`` dict of the project containers (hydro, env, terrain, topo, earth,
atmosphere, biomes, volcanism, resources, ...) is replaced by a recording dict while the
world is generated. The progress callback says which stage is running. Every read
(``[]``, ``get``, ``in``) and write (``[]=``, ``update``, ``setdefault``) of a layer is
recorded with the stage, as is a whole new ``layers`` dict given to a container.

Writes OUT_DIR/dependency_graph.json:
* ``stages`` — the order of the stages;
* ``layers[container/key]`` — ``writers`` and ``readers`` (stages, in order);
* ``conflicts`` — layers written by more than one stage, and layers read by a stage before
  any stage wrote them.

Only accesses through ``layers`` are seen. Data passed between stages as function arguments
or in summaries is not; the audit lists those separately (static reading of the code).
"""

from __future__ import annotations

import json
import sys
from dataclasses import fields, is_dataclass, replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "cryo_cal"))

from hexworld import project as P  # noqa: E402
from hexworld.pipeline import generate  # noqa: E402

STATE = {"stage": "start"}
LOG: dict[str, dict] = {}
ORDER: list[str] = []


def _rec(name: str, key, op: str):
    k = f"{name}/{key}"
    e = LOG.setdefault(k, {"writers": [], "readers": [], "first": None})
    st = STATE["stage"]
    lst = e["writers"] if op == "w" else e["readers"]
    if not lst or lst[-1] != st:
        lst.append(st)
    if e["first"] is None:
        e["first"] = op


class TracingDict(dict):
    def __init__(self, data, name):
        super().__init__(data)
        self._name = name
        for k in data:
            _rec(name, k, "w")

    def __getitem__(self, k):
        _rec(self._name, k, "r")
        return super().__getitem__(k)

    def get(self, k, default=None):
        _rec(self._name, k, "r")
        return super().get(k, default)

    def __contains__(self, k):
        _rec(self._name, k, "r")
        return super().__contains__(k)

    def __setitem__(self, k, v):
        _rec(self._name, k, "w")
        super().__setitem__(k, v)

    def update(self, *a, **kw):
        for k in dict(*a, **kw):
            _rec(self._name, k, "w")
        super().update(*a, **kw)

    def setdefault(self, k, default=None):
        _rec(self._name, k, "w" if k not in dict.keys(self) else "r")
        return super().setdefault(k, default)

    def pop(self, k, *default):
        _rec(self._name, k, "w")
        return super().pop(k, *default)

    def __reduce__(self):  # pickles as a plain dict
        return (dict, (dict(self),))


def _container_classes():
    out = {}
    for name in dir(P):
        obj = getattr(P, name)
        if isinstance(obj, type) and is_dataclass(obj) and name.endswith("Data"):
            if any(f.name == "layers" for f in fields(obj)):
                out[name] = obj
    return out


def install():
    for cname, cls in _container_classes().items():
        label = cname.replace("Data", "").lower()
        orig = cls.__setattr__

        def setattr_(self, attr, value, _orig=orig, _label=label):
            if attr == "layers" and isinstance(value, dict) and not isinstance(value, TracingDict):
                value = TracingDict(value, _label)
            _orig(self, attr, value)

        cls.__setattr__ = setattr_


def main(world: str, out: str, small: bool = False):
    import worlds  # tools/cryo_cal/worlds.py

    cfg = worlds.config(world)
    if small:
        cfg = replace(cfg, width=120, height=80)
    install()

    def progress(stage, fraction):
        stage = str(stage).split("@")[0]
        if stage != STATE["stage"]:
            STATE["stage"] = stage
            ORDER.append(stage)

    generate(cfg, progress=progress)
    rank = {s: i for i, s in enumerate(ORDER)}
    conflicts = {"multiple_writers": [], "read_before_write": [], "stale_reads": []}
    for k, e in sorted(LOG.items()):
        if len(e["writers"]) > 1:
            conflicts["multiple_writers"].append({"layer": k, "writers": e["writers"]})
        if len(e["writers"]) > 1:
            last_w = max(rank.get(s, -1) for s in e["writers"])
            stale = [r for r in e["readers"] if rank.get(r, -1) < last_w]
            if stale:
                conflicts["stale_reads"].append(
                    {"layer": k, "writers": e["writers"], "read_before_last_write": stale}
                )
        if e["readers"]:
            first_w = min((rank.get(s, -1) for s in e["writers"]), default=None)
            first_r = min(rank.get(s, -1) for s in e["readers"])
            if first_w is None or first_r < first_w:
                conflicts["read_before_write"].append(
                    {"layer": k, "readers": e["readers"], "writers": e["writers"]}
                )
    Path(out).mkdir(parents=True, exist_ok=True)
    doc = {
        "world": world,
        "small": small,
        "config": {"width": cfg.width, "height": cfg.height, "seed": cfg.seed},
        "stages": ORDER,
        "layers": {k: {"writers": e["writers"], "readers": e["readers"]} for k, e in LOG.items()},
        "conflicts": conflicts,
        "note": "only accesses through container .layers dicts are traced",
    }
    with open(Path(out) / "dependency_graph.json", "w", encoding="utf-8") as fh:
        json.dump(doc, fh, indent=1, ensure_ascii=False)
    print(
        json.dumps(
            {
                "stages": len(ORDER),
                "layers": len(LOG),
                "multiple_writers": len(conflicts["multiple_writers"]),
                "read_before_write": len(conflicts["read_before_write"]),
                "stale_reads": len(conflicts["stale_reads"]),
            }
        )
    )


if __name__ == "__main__":
    a = sys.argv[1:]
    main(a[0], a[1], "--small" in a)
