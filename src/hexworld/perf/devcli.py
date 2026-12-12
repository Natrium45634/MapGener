"""``hexworld dev ...``: developer runs on persistent checkpoints (TSG Performance 2.0, P1/P2/P7).

* ``dev plan`` - dry run: which checkpoint would be taken, what is recomputed and why,
  the time each group took last time and the memory of that run;
* ``dev run`` - INCREMENTAL by default (from the deepest valid checkpoint to the end,
  everything downstream recomputed consistently); ``--system NAME`` stops after that
  system (SYSTEM: the system and its inputs, nothing downstream); ``--from NAME`` forces
  that system and everything after it to be recomputed;
* ``dev cache list|clear|verify`` - the checkpoint store.

The world is given by ``--code`` (a world code), ``--config`` (JSON) or ``--seed/--size``.
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

#: user-facing system names -> stage group (hexworld.pipeline.GROUPS)
SYSTEMS = {
    "tectonics": "v2",
    "history": "v3",
    "terrain": "v46",
    "hydrology": "v4",
    "environment": "v45",
    "cryosphere": "v53",
    "earth": "v53",
    "atmosphere": "v54",
    "topoclimate": "v47",
    "volcanism": "v51",
    "biomes": "v50",
    "resources": "v52",
    "minerals": "v551",
    "biosphere": "v55",
}
TITLES = {
    "v2": "tectonics, continents, sea",
    "v3": "geological history, mountains",
    "v46": "terrain (sea floor, basins)",
    "v4": "climate, erosion, rivers, lakes",
    "v45": "months, soils, water, wetness",
    "v53": "Earth system: ocean, sea ice, ice sheets",
    "v54": "atmosphere: seasons, storms, weather year",
    "v47": "topoclimate (sub-hex samples)",
    "v51": "volcanism",
    "v50": "biomes",
    "v52": "soils fertility, resources",
    "v551": "mineral deposits",
    "v55": "biosphere",
}


def _group(name: str | None) -> str | None:
    if name is None:
        return None
    from ..pipeline import GROUP_NAMES

    if name in GROUP_NAMES:
        return name
    if name in SYSTEMS:
        return SYSTEMS[name]
    raise ValueError(f"unknown system {name!r}: {', '.join(sorted(SYSTEMS))} or {GROUP_NAMES}")


def _config(args):
    """The config of the run: the world, then the generation profile on top (P7)."""
    config = _base_config(args)
    profile = getattr(args, "profile", None) or "standard"
    if profile != "standard":
        from .profiles import apply

        config = apply(config, profile)
    return config


def _profile_differences(args) -> list:
    from .profiles import differences

    return differences(getattr(args, "profile", None) or "standard")


def _base_config(args):
    from ..config import Config

    if getattr(args, "code", None):
        from ..world_tools import parse_world_code

        return parse_world_code(args.code)[0]
    data: dict = {}
    if getattr(args, "config", None):
        data = json.loads(Path(args.config).read_text(encoding="utf-8"))
    if getattr(args, "world", None):
        try:
            from .worldbank import world_config
        except ImportError:
            raise ValueError("the world bank (B01..B10) is not available yet") from None
        return world_config(args.world)
    if args.seed:
        data["seed"] = args.seed
    if args.size:
        w, h = (int(v) for v in args.size.lower().split("x"))
        data["width"], data["height"] = w, h
    if getattr(args, "config", None):
        return Config.from_dict(data)  # a saved settings file keeps its own meaning
    return Config(**data)  # the defaults of a new world (all systems on)


def _store(args):
    from ..topoclimate import subhex_cache
    from .checkpoints import CheckpointStore

    store = CheckpointStore(args.cache_dir, quota_gb=args.quota_gb)
    # the sub-hex mountain detail cache (P4) lives next to the checkpoints, its own quota
    subhex_cache.configure(directory=store.root / "subhex")
    return store


def _fmt_s(v) -> str:
    return "—" if v is None else f"{v:7.1f} s"


def cmd_plan(args) -> int:
    config = _config(args)
    store = _store(args)
    dec = store.decide(config, from_group=_group(args.from_), until=_group(args.system))
    print(f"world {config.seed} {config.width}x{config.height}; store {store.root}")
    print(f"checkpoint: {dec.group or 'none (from scratch)'}")
    total = 0.0
    unknown = False
    for row in dec.groups:
        est = row["est_s"]
        if row["action"] == "compute":
            if est is None:
                unknown = True
            else:
                total += est
        print(f"  {row['group']:5s} {row['action']:8s} {_fmt_s(est)}  "
              f"{TITLES.get(row['group'], '')}: {row['reason']}")  # fmt: skip
    if not args.from_:
        from .checkpoints import salvage_plan

        sp = salvage_plan(store, config, dec.group, _group(args.system))
        if sp:
            print(f"stages reusable from an older run (code unchanged): {', '.join(sp[1])}")
    peak = dec.entry.meta.get("peak_rss_bytes") if dec.entry else None
    est_txt = f"~{total:.0f} s" + (" + groups never timed on this world" if unknown else "")
    print(f"estimate: {est_txt}" + (f"; last peak memory {peak / 1e9:.1f} GB" if peak else ""))
    return 0


EXPORT_PROFILES = ("none", "minimal", "system", "maps", "full", "debug")

#: share of the free memory kept in reserve (TZ P6: initially 20 %)
MEMORY_RESERVE = float(os.environ.get("HEXWORLD_MEMORY_RESERVE", "0.2"))


def memory_check(config, force: bool = False) -> str | None:
    """A refusal text when the forecast peak memory does not fit into the free memory
    minus the reserve (P6 OOM guard); None when the run may start."""
    from .parallel import workers
    from .worldbank import available_gb, forecast_gb

    have = available_gb()
    budget = None if have is None else (1.0 - MEMORY_RESERVE) * have
    threads = workers()
    need = forecast_gb(config.width, config.height, threads)
    if budget is not None and not force:
        # fewer factorisation threads before refusing the run
        while threads > 1 and need > budget:
            threads -= 1
            need = forecast_gb(config.width, config.height, threads)
        os.environ["HEXWORLD_WORKERS"] = str(threads)
    if force or budget is None or need <= budget:
        return None
    return (f"{config.width}x{config.height}: forecast peak memory {need:.1f} GB, budget "
            f"{budget:.1f} GB (free {have:.1f} GB minus {MEMORY_RESERVE:.0%} reserve); "
            "not started, use --force-memory to run anyway")  # fmt: skip


def cmd_run(args) -> int:
    from ..pipeline import GROUPS
    from .checkpoints import run_with_checkpoints
    from .report import RunMeter, write_report

    config = _config(args)
    refusal = memory_check(config, args.force_memory)
    if refusal:
        print(refusal, file=sys.stderr)
        return 3
    store = _store(args)
    until = _group(args.system)
    from_g = _group(args.from_)
    save = None
    if args.save_groups == "none":
        save = []
    elif args.save_groups != "all":
        save = [_group(g) for g in args.save_groups.split(",")]
    meter = RunMeter(kind="system" if until else "incremental", label=args.system or "")
    last = [""]

    def progress(stage, fraction):
        if not args.quiet and stage != last[0]:
            last[0] = stage
            print(f"  [{time.strftime('%H:%M:%S')}] {stage}", file=sys.stderr)

    if args.no_cache:
        from ..pipeline import generate

        t0 = time.perf_counter()
        project = generate(config, progress=meter.wrap(progress), until=until)
        dec = None
        wall = time.perf_counter() - t0
    else:
        t0 = time.perf_counter()
        project, dec = run_with_checkpoints(config, store, from_group=from_g, until=until,
                                            progress=meter.wrap(progress),
                                            save_groups=save,
                                            salvage=not args.no_salvage)  # fmt: skip
        wall = time.perf_counter() - t0
    extra = {
        "mode": "system" if until else "incremental",
        "system": args.system,
        "from": args.from_,
        "checkpoint_loaded": dec.group if dec else None,
        "stages_salvaged": dec.salvaged if dec else None,
        "generation_profile": getattr(args, "profile", None) or "standard",
        "profile_differences": _profile_differences(args),
        "checkpoint_rows": dec.groups if dec else None,
        "checkpoint_store": None if args.no_cache else {
            k: v for k, v in store.stats.items() if k != "loaded"},
    }  # fmt: skip
    rep = meter.finish(project, config, extra)
    if not args.no_cache and store.stats["saved"]:
        _remember_peak(store, rep.get("peak_rss_bytes"))
    print(f"checkpoint loaded: {dec.group if dec else 'not used'}")
    if dec is not None:
        done = [g for g, attr in GROUPS if getattr(project, attr, None) is not None]
        loaded = [r["group"] for r in dec.groups if r["action"] == "load"]
        print(f"groups from the checkpoint: {', '.join(loaded) or 'none'}")
        print(f"groups computed: {', '.join(g for g in done if g not in loaded) or 'none'}")
        if dec.salvaged:
            print(f"stages taken from an older run (code unchanged): {', '.join(dec.salvaged)}")
    print(f"time {wall:.1f} s, peak memory {rep['peak_rss_bytes'] / 1e9:.2f} GB")
    if args.export_dir and args.export != "none":
        from .export_profiles import export

        loaded = [r["group"] for r in dec.groups if r["action"] == "load"] if dec else []
        done = [g for g, attr in GROUPS if getattr(project, attr, None) is not None]
        res = export(project, args.export, args.export_dir, report=rep,
                     computed=[g for g in done if g not in loaded], loaded=loaded,
                     decision=dec)  # fmt: skip
        io_s = sum(res["export_s"].values())
        print(f"export {args.export} -> {args.export_dir} ({io_s:.1f} s I/O)")
    if args.out:
        from ..io import save_project

        out = save_project(project, args.out)
        print(f"saved {out}")
        print(f"performance {write_report(rep, out)}")
    elif args.perf_report:
        print(f"performance {write_report(rep, Path(args.perf_report))}")
    if args.fingerprint:
        from . import fingerprint as FP

        arrays, scalars = FP.everything(project)
        Path(args.fingerprint).write_text(json.dumps(
            {"digest": FP.digest(arrays), "arrays": arrays}, indent=1))  # fmt: skip
        print(f"fingerprint {FP.digest(arrays)} -> {args.fingerprint}")
    return 0


def _remember_peak(store, peak) -> None:
    """Note the run's peak memory in the checkpoints it wrote (for the next dry run)."""
    if not peak:
        return
    for e in store.entries():
        if e.meta.get("created", 0) > time.time() - 7 * 24 * 3600 and "peak_rss_bytes" not in (
                e.meta):  # fmt: skip
            e.meta["peak_rss_bytes"] = peak
            try:
                e.path.write_text(json.dumps(e.meta, indent=1, default=str), encoding="utf-8")
            except OSError:
                pass


def cmd_cache(args) -> int:
    store = _store(args)
    if args.action == "list":
        ents = sorted(store.entries(), key=lambda e: (e.meta["world"], e.meta["created"]))
        for e in ents:
            m = e.meta
            cfg = m.get("config", {})
            print(f"{m['world'][:10]} {cfg.get('seed', '?')} {cfg.get('width')}x{cfg.get('height')}"
                  f" {m['group']:5s} code {m['code_hash'][:10]} {m['bytes'] / 1e6:8.1f} MB"
                  f" (+{m.get('new_bytes', 0) / 1e6:.1f} new)")  # fmt: skip
        print(f"{len(ents)} checkpoints, {store.total_bytes() / 1e9:.2f} GB on disk "
              f"(quota {store.quota / 1e9:.0f} GB) in {store.root}")  # fmt: skip
    elif args.action == "clear":
        print(f"removed {store.clear()} checkpoints")
    elif args.action == "verify":
        bad = store.verify()
        print(f"{len(bad)} damaged checkpoints removed" + (": " + ", ".join(bad) if bad else ""))
    return 0


def cmd_bank(args) -> int:
    from .worldbank import SYNTHETIC, available_gb, describe

    have = available_gb()
    for w in describe():
        fits = "" if have is None else (" fits" if w["memory_forecast_gb"] <= (
                                         1.0 - MEMORY_RESERVE) * have
                                         else " DOES NOT FIT")  # fmt: skip
        print(f"{w['name']} {w['size']:9s} seed {w['seed']:11s} ~{w['memory_forecast_gb']:.1f} GB"
              f"{fits}  {w['purpose']}")  # fmt: skip
        if w["known_defects"]:
            print(f"      known: {'; '.join(w['known_defects'])}")
    print(f"synthetic maps: {', '.join(SYNTHETIC)}")
    if have is not None:
        print(f"free memory now: {have:.1f} GB")
    return 0


def add_parser(sub) -> None:
    d = sub.add_parser("dev", help="developer runs on persistent stage checkpoints")
    dsub = d.add_subparsers(dest="dev_command", required=True)

    def world_opts(p):
        p.add_argument("--code", help="world code «HW2-…»")
        p.add_argument("--config", help="JSON config file")
        p.add_argument("--world", help="a world of the benchmark bank (B01..B10, S01..)")
        p.add_argument("--seed")
        p.add_argument("--size", help="WxH, e.g. 360x240")
        p.add_argument("--profile", default="standard",
                       choices=("standard", "fast", "fast_b", "reference"),
                       help="generation profile (P7): fast / fast_b = experimental approximate "
                       "worlds (failed their accuracy evaluation; differences listed in "
                       "the run report)")  # fmt: skip
        p.add_argument("--cache-dir", help="checkpoint store (default: user cache folder)")
        p.add_argument("--quota-gb", type=float, help="store quota, GB (default 20)")

    p = dsub.add_parser("plan", help="dry run: what would be loaded and recomputed")
    world_opts(p)
    p.add_argument("--system", help="stop after this system (SYSTEM run)")
    p.add_argument("--from", dest="from_", help="recompute from this system on")
    p.set_defaults(func=cmd_plan)

    p = dsub.add_parser("run", help="run from the best checkpoint (INCREMENTAL / SYSTEM)")
    world_opts(p)
    p.add_argument("--system", help="stop after this system (SYSTEM run)")
    p.add_argument("--from", dest="from_", help="recompute from this system on")
    p.add_argument("--save-groups", default="all",
                   help='"all" (default), "none" or a comma list of systems to store')  # fmt: skip
    p.add_argument("--no-cache", action="store_true", help="ignore and do not write checkpoints")
    p.add_argument("--no-salvage", action="store_true",
                   help="do not take single stages from outdated checkpoints")  # fmt: skip
    p.add_argument("--out", "-o", help="save the project into this folder")
    p.add_argument("--perf-report", help="write performance_report.json into this folder")
    p.add_argument("--fingerprint", help="write the bitwise fingerprint (JSON) to this file")
    p.add_argument("--quiet", action="store_true")
    p.add_argument("--force-memory", action="store_true",
                   help="start even when the memory forecast does not fit")  # fmt: skip
    p.add_argument("--export", default="minimal", choices=EXPORT_PROFILES,
                   help="what to write into --export-dir (default minimal)")  # fmt: skip
    p.add_argument("--export-dir", help="folder for the export profile")
    p.set_defaults(func=cmd_run)

    p = dsub.add_parser("bank", help="list the benchmark world bank B01..B10")
    p.set_defaults(func=cmd_bank)

    p = dsub.add_parser("cache", help="list / clear / verify the checkpoint store")
    p.add_argument("action", choices=("list", "clear", "verify"))
    p.add_argument("--cache-dir")
    p.add_argument("--quota-gb", type=float)
    p.set_defaults(func=cmd_cache)


def add_aliases(sub) -> None:
    """``hexworld test --world B03 --system cryosphere`` and ``hexworld rebuild --world B01
    --from hydrology`` (TZ P7): short forms of ``hexworld dev run``."""
    for name, help_ in (
        ("test", "SYSTEM run of a world up to one system (dev run --system)"),
        ("rebuild", "recompute a world from one system on (dev run --from)"),
    ):
        p = sub.add_parser(name, help=help_)
        p.add_argument("--code")
        p.add_argument("--config")
        p.add_argument("--world")
        p.add_argument("--seed")
        p.add_argument("--size")
        p.add_argument("--profile", default="standard",
                       choices=("standard", "fast", "fast_b", "reference"))  # fmt: skip
        p.add_argument("--cache-dir")
        p.add_argument("--quota-gb", type=float)
        p.add_argument("--system", required=name == "test")
        p.add_argument("--from", dest="from_", required=name == "rebuild")
        p.add_argument("--save-groups", default="all")
        p.add_argument("--no-cache", action="store_true")
        p.add_argument("--no-salvage", action="store_true",
                       help="do not take single stages from outdated checkpoints")  # fmt: skip
        p.add_argument("--out", "-o")
        p.add_argument("--perf-report")
        p.add_argument("--fingerprint")
        p.add_argument("--quiet", action="store_true")
        p.add_argument("--force-memory", action="store_true")
        p.add_argument("--export", default="minimal", choices=EXPORT_PROFILES,
                       help="what to write into --export-dir (default minimal)")  # fmt: skip
        p.add_argument("--export-dir", help="folder for the export profile")
        p.set_defaults(func=cmd_run)
