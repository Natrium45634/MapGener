"""TSG Performance 2.0, P1: the dependency graph of the stages, traced on a real run.

Usage: PYTHONPATH=src python tools/perf2/trace_dag.py OUT_DIR [WxH] [SEED]

The generator is run once (default 60x40, seed "dagtrace") with every read and write of the
project recorded against the stage that was last reported through the progress callback:

* attributes of the project (``project.hydro``, ``project.layers`` ...) and of its stage
  containers (``hydro.lake_bodies``, ``env.monthly`` ...);
* the keys of every ``layers`` dict (``hydro.layers["runoff_mm_yr"]``); iterating over a
  whole dict is a read of ``owner.layers[*]``.

A stage depends on the stage that last wrote what it reads (a read of a field before any
write is an input of the run: config, geometry). A field written by a later stage after an
earlier stage read it is a feedback (the later stage changes the input of the earlier one):
those are reported as cycles to be merged into one iterative block. In-place changes of
numpy arrays are not visible to the tracer (documented limitation).
The source files of ``hexworld`` that each stage executes are recorded too (sys.monitoring
PY_START, re-armed at every stage change): they define the code part of a checkpoint key.
Writes OUT_DIR/dag_trace.json and OUT_DIR/dag_trace.md.
"""

from __future__ import annotations

import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hexworld import Config, generate  # noqa: E402
from hexworld import project as P  # noqa: E402

STATE = {"stage": "input", "seq": 0, "on": False}
CODE: dict[str, set] = defaultdict(set)  # stage -> source files of hexworld it executed
IMPORTS: dict[str, set] = defaultdict(set)  # stage -> files whose module body ran (imports)
SRC = str(ROOT / "src" / "hexworld")
TOOL = 3  # sys.monitoring tool id (PROFILER)


def _on_start(code, _offset):
    f = code.co_filename
    if f.startswith(SRC):
        rel = f[len(SRC) + 1 :].replace("\\", "/")
        if code.co_name == "<module>":
            IMPORTS[STATE["stage"]].add(rel)
        else:
            CODE[STATE["stage"]].add(f"{rel}:{code.co_firstlineno}")
    return sys.monitoring.DISABLE


def _set_stage(name):
    if name != STATE["stage"]:
        STATE["stage"] = name
        sys.monitoring.restart_events()  # re-arm PY_START for every code object


def start_code_trace():
    sys.monitoring.use_tool_id(TOOL, "trace_dag")
    sys.monitoring.register_callback(TOOL, sys.monitoring.events.PY_START, _on_start)
    sys.monitoring.set_events(TOOL, sys.monitoring.events.PY_START)


def stop_code_trace():
    sys.monitoring.set_events(TOOL, 0)
    sys.monitoring.free_tool_id(TOOL)


EVENTS: list[tuple[int, str, str, str]] = []  # (seq, stage, "r"|"w", field)
SKIP = {"__class__", "__dict__", "__dataclass_fields__", "_trace_name", "cache", "stats",
        "timings", "warnings", "validation", "stage_keys"}  # fmt: skip


def log(kind, field):
    if STATE["on"]:
        STATE["seq"] += 1
        EVENTS.append((STATE["seq"], STATE["stage"], kind, field))


class TracingDict(dict):
    __slots__ = ("_owner",)

    def __getitem__(self, k):
        log("r", f"{self._owner}[{k}]")
        return dict.__getitem__(self, k)

    def get(self, k, default=None):
        log("r", f"{self._owner}[{k}]")
        return dict.get(self, k, default)

    def __contains__(self, k):
        log("r", f"{self._owner}[{k}]")
        return dict.__contains__(self, k)

    def __setitem__(self, k, v):
        log("w", f"{self._owner}[{k}]")
        dict.__setitem__(self, k, v)

    def setdefault(self, k, v=None):
        log("w", f"{self._owner}[{k}]")
        return dict.setdefault(self, k, v)

    def update(self, *a, **kw):
        for k in dict(*a, **kw):
            log("w", f"{self._owner}[{k}]")
        dict.update(self, *a, **kw)

    def pop(self, k, *d):
        log("w", f"{self._owner}[{k}]")
        return dict.pop(self, k, *d)

    def __iter__(self):
        log("r", f"{self._owner}[*]")
        return dict.__iter__(self)

    def items(self):
        log("r", f"{self._owner}[*]")
        return dict.items(self)

    def values(self):
        log("r", f"{self._owner}[*]")
        return dict.values(self)

    def keys(self):
        log("r", f"{self._owner}[*]")
        return dict.keys(self)

    def __reduce__(self):  # pickles as a plain dict
        return (dict, (dict(self),))

    def copy(self):
        log("r", f"{self._owner}[*]")
        return dict(self)


def _wrap_layers(obj, owner):
    lay = getattr(obj, "__dict__", {}).get("layers")
    if isinstance(lay, dict) and not isinstance(lay, TracingDict):
        td = TracingDict(lay)
        td._owner = f"{owner}.layers"
        object.__setattr__(obj, "layers", td)


PATCHED = set()


def _patch_container(cls):
    if cls in PATCHED or cls.__module__.startswith(("builtins", "numpy")):
        return
    PATCHED.add(cls)
    orig_get = cls.__getattribute__
    orig_set = cls.__setattr__

    def getattribute(self, name):
        if not name.startswith("__") and name not in SKIP:
            owner = object.__getattribute__(self, "__dict__").get("_trace_name")
            if owner is not None:
                log("r", f"{owner}.{name}")
        return orig_get(self, name)

    def setattr_(self, name, value):
        owner = object.__getattribute__(self, "__dict__").get("_trace_name")
        if owner is not None and name not in SKIP:
            log("w", f"{owner}.{name}")
            if name == "layers" and isinstance(value, dict) and not isinstance(
                    value, TracingDict):  # fmt: skip
                value = TracingDict(value)
                value._owner = f"{owner}.layers"
        orig_set(self, name, value)

    cls.__getattribute__ = getattribute
    cls.__setattr__ = setattr_


def _adopt(owner, value):
    if value is None or isinstance(value, int | float | str | bool | list | tuple):
        return
    if isinstance(value, dict):
        return
    try:
        object.__setattr__(value, "_trace_name", owner)
    except (AttributeError, TypeError):
        return
    _patch_container(type(value))
    _wrap_layers(value, owner)


def patch_project():
    cls = P.Project
    orig_get = cls.__getattribute__

    def getattribute(self, name):
        if not name.startswith("_") and name not in SKIP:
            log("r", f"project.{name}")
        return orig_get(self, name)

    def setattr_(self, name, value):
        if name not in SKIP:
            log("w", f"project.{name}")
        if name == "layers" and isinstance(value, dict) and not isinstance(value, TracingDict):
            value = TracingDict(value)
            value._owner = "project.layers"
        object.__setattr__(self, name, value)
        if name not in SKIP and name != "layers":
            _adopt(name, value)

    cls.__getattribute__ = getattribute
    cls.__setattr__ = setattr_


def analyse(events, timings):
    order = []
    for _s, st, _k, _f in events:
        if st not in order:
            order.append(st)
    last_writer: dict[str, str] = {}
    edges: dict[tuple[str, str], set] = defaultdict(set)
    inputs: dict[str, set] = defaultdict(set)
    reads: dict[str, set] = defaultdict(set)
    writes: dict[str, set] = defaultdict(set)
    first_read: dict[str, dict[str, int]] = defaultdict(dict)
    feedback: dict[tuple[str, str], set] = defaultdict(set)
    for seq, st, kind, f in events:
        if kind == "r":
            reads[st].add(f)
            first_read[f].setdefault(st, seq)
            w = last_writer.get(f)
            if w is None:
                # project.X before any write: an input of the run unless X is a container
                inputs[st].add(f)
            elif w != st:
                edges[(w, st)].add(f)
        else:
            writes[st].add(f)
            # a write after another stage already read the field: feedback to that stage
            for rd, s0 in first_read.get(f, {}).items():
                if rd != st and s0 < seq and order.index(rd) < order.index(st):
                    prev = last_writer.get(f)
                    if prev is not None and prev != st:
                        feedback[(st, rd)].add(f)
            last_writer[f] = st
    return order, edges, inputs, reads, writes, feedback


#: progress label prefix -> stage group of hexworld.pipeline.GROUPS (labels before v3 = v2)
GROUP_OF = (
    ("geo_history", "v3"), ("mountain_plan", "v3"), ("v3_", "v3"), ("v46", "v46"),
    ("v4_", "v4"), ("v45", "v45"), ("v53", "v53"), ("v54", "v54"), ("v47", "v47"),
    ("v51", "v51"), ("v50", "v50"), ("v52", "v52"), ("v551", "v551"), ("v55_", "v55"),
)  # fmt: skip


def group_of(stage: str) -> str | None:
    if stage == "naming":
        return None
    for prefix, g in GROUP_OF:
        if stage.startswith(prefix):
            return g
    return "v2"


def stage_code_json(code_maps: list[dict]) -> dict:
    """Union over traced runs of the source files per group (src/hexworld/perf/stage_code.json)."""
    funcs: dict[str, dict] = defaultdict(lambda: defaultdict(set))
    for code in code_maps:
        for st, entries in code.items():
            g = group_of(st)
            if g is None:
                continue
            for e in entries:
                rel, _, line = e.rpartition(":")
                funcs[g][rel].add(int(line))
    groups = {g: constant_providers(v) for g, v in funcs.items()}
    return {"schema": "hexworld-stage-code/2",
            "stages": stage_files(code_maps),
            "note": "generated by tools/perf2/trace_dag.py: per stage group, the hexworld files "
                    "whose functions ran, plus the modules they import constants from",
            "groups": {g: sorted(v) for g, v in sorted(groups.items())}}  # fmt: skip


def stage_files(code_maps: list[dict]) -> dict:
    """Per traced stage label (progress stage), the files whose functions ran under it plus
    their constant providers (used to salvage single stages of an outdated checkpoint)."""
    funcs: dict[str, dict] = defaultdict(lambda: defaultdict(set))
    for code in code_maps:
        for st, entries in code.items():
            if group_of(st) is None:
                continue
            for e in entries:
                rel, _, line = e.rpartition(":")
                funcs[st][rel].add(int(line))
    return {st: sorted(constant_providers(v)) for st, v in sorted(funcs.items())}


def _module_file(rel_from: str, module: str | None, level: int) -> str | None:
    """``from <module> import`` inside ``rel_from`` -> the hexworld file it names, if any."""
    src = ROOT / "src" / "hexworld"
    if level == 0:
        if not module or not module.startswith("hexworld"):
            return None
        parts = module.split(".")[1:]
    else:
        base = rel_from.split("/")[:-1]
        if level > 1:
            base = base[: len(base) - (level - 1)]
        parts = base + (module.split(".") if module else [])
    for cand in ("/".join(parts) + ".py", "/".join(parts + ["__init__.py"])):
        if cand and (src / cand).is_file():
            return cand
    return None


def _defined_callables(rel: str) -> set:
    import ast

    tree = ast.parse((ROOT / "src" / "hexworld" / rel).read_text(encoding="utf-8"))
    return {n.name for n in tree.body
            if isinstance(n, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef)}  # fmt: skip


def _imports_in(rel: str, lines: set | None) -> list:
    """ImportFrom nodes at module level and inside the functions starting at ``lines``
    (``None``: the whole file)."""
    import ast

    tree = ast.parse((ROOT / "src" / "hexworld" / rel).read_text(encoding="utf-8"))
    out = []

    def top(nodes):
        for n in nodes:
            if isinstance(n, ast.ImportFrom):
                out.append(n)
            elif isinstance(n, ast.If | ast.Try):
                extra = [x for h in getattr(n, "handlers", []) for x in h.body]
                top(n.body + n.orelse + getattr(n, "finalbody", []) + extra)

    top(tree.body)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            first = min([node.lineno] + [d.lineno for d in node.decorator_list])
            if lines is None or first in lines or node.lineno in lines:
                out += [n for n in ast.walk(node) if isinstance(n, ast.ImportFrom)]
    return out


def constant_providers(funcs: dict) -> set:
    """Files whose functions ran (``funcs``: file -> first lines of the functions that ran)
    plus every hexworld module those functions (or the module level of their files) import
    a non-callable name from: a module constant read by an executed function changes the
    result although its own file ran no function. Fixpoint over such imports (a provider's
    whole file counts)."""
    out = set(funcs)
    todo = [(rel, funcs[rel]) for rel in funcs]
    cache: dict[str, set] = {}
    while todo:
        rel, lines = todo.pop()
        if not (ROOT / "src" / "hexworld" / rel).is_file():
            continue
        for node in _imports_in(rel, lines):
            target = _module_file(rel, node.module, node.level)
            if target is None or target in out:
                continue
            if target not in cache:
                cache[target] = _defined_callables(target)
            names = {a.name for a in node.names}
            # ``from . import submodule`` is not a constant: that file counts only if it ran
            if any(n == "*" or (n not in cache[target] and _module_file(target, n, 1) is None)
                   for n in names):  # fmt: skip
                out.add(target)
                todo.append((target, None))
    return out


def main(out, size="60x40", seed="dagtrace", *flags):
    """``flags``: ``--code-only`` (no field tracing: fast), ``--legacy-erosion``, ``--planet``."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    w, h = (int(v) for v in size.split("x"))
    cfg = Config(seed=seed, width=w, height=h)
    if "--legacy-erosion" in flags:
        from dataclasses import replace

        cfg = replace(cfg, erosion=replace(cfg.erosion, engine="legacy"))
    code_only = "--code-only" in flags
    if not code_only:
        patch_project()

    def progress(stage, fraction=0.0, *a, **k):
        _set_stage(str(stage).partition("@")[0])

    STATE["on"] = not code_only
    start_code_trace()
    t0 = time.perf_counter()
    p = generate(cfg, progress=progress, through="v50")
    _set_stage("naming")
    from hexworld.toponymy.v2.api import apply_world_naming

    apply_world_naming(p)
    STATE["on"] = False
    stop_code_trace()
    wall = time.perf_counter() - t0
    sc = stage_code_json([CODE])
    sc["stages_raw"] = {k: sorted(v) for k, v in CODE.items()}
    json.dump(sc, open(out / "stage_code.json", "w"), indent=1)
    if code_only:
        print(json.dumps({"groups": {g: len(v) for g, v in sc["groups"].items()}}))
        return
    order, edges, inputs, reads, writes, feedback = analyse(EVENTS, p.timings)

    # compact field names to their owner for the graph labels
    def owner(f):
        return f.split("[")[0]

    res = {
        "size": size,
        "seed": seed,
        "wall_s": round(wall, 1),
        "events": len(EVENTS),
        "stages": order,
        "timings": {k: v for k, v in p.timings.items() if isinstance(v, int | float)},
        "edges": [{"from": a, "to": b, "fields": sorted(f)} for (a, b), f in sorted(edges.items())],
        "edges_by_owner": [{"from": a, "to": b, "owners": sorted({owner(x) for x in f})}
                           for (a, b), f in sorted(edges.items())],
        "feedback": [{"writer": a, "earlier_reader": b, "fields": sorted(f)}
                     for (a, b), f in sorted(feedback.items())],
        "reads": {k: sorted(v) for k, v in reads.items()},
        "writes": {k: sorted(v) for k, v in writes.items()},
        "inputs": {k: sorted(v) for k, v in inputs.items()},
        "code": {k: sorted(v) for k, v in CODE.items()},
    }  # fmt: skip
    json.dump(res, open(out / "dag_trace.json", "w"), indent=1)
    lines = [f"# Traced stage graph ({size}, seed {seed}, {res['events']} accesses)", ""]
    lines.append("| stage | depends on (stage: owners) |")
    lines.append("|---|---|")
    for st in order:
        deps = [f"{e['from']}: {', '.join(e['owners'])}" for e in res["edges_by_owner"]
                if e["to"] == st]  # fmt: skip
        lines.append(f"| {st} | {'<br>'.join(deps) or '—'} |")
    lines += ["", "## Feedback (a later stage rewrites what an earlier one read)", ""]
    for fb in res["feedback"]:
        lines.append(f"- {fb['writer']} → {fb['earlier_reader']}: {', '.join(fb['fields'][:12])}")
    (out / "dag_trace.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"stages": len(order), "edges": len(edges), "feedback": len(feedback),
                      "wall_s": res["wall_s"]}))  # fmt: skip


def merge(out, *paths):
    """Union of several stage_code.json files (traces of different configurations)."""
    groups: dict[str, set] = defaultdict(set)
    stages: dict[str, set] = defaultdict(set)
    for p in paths:
        data = json.load(open(p))
        for g, files in data["groups"].items():
            groups[g].update(files)
        if "stages_raw" in data:
            for st, files in stage_files([data["stages_raw"]]).items():
                stages[st].update(files)
        for st, files in data.get("stages", {}).items():
            stages[st].update(files)
    res = {"schema": "hexworld-stage-code/2",
           "note": f"generated by tools/perf2/trace_dag.py (merge of {len(paths)} traced "
                   "configurations): per stage group, the hexworld files whose functions ran, "
                   "plus the modules they import constants from",
           "groups": {g: sorted(v) for g, v in sorted(groups.items())},
           "stages": {st: sorted(v) for st, v in sorted(stages.items())}}  # fmt: skip
    Path(out).write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    if sys.argv[1:2] == ["merge"]:
        merge(*sys.argv[2:])
    else:
        main(*sys.argv[1:])
