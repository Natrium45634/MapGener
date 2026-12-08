"""GWC-C impact study: generate one world with the current water numbers and with the
planned GWC-C changes, to see how much the generation changes before anything is changed.

Usage: python tools/gwc_c/impact_run.py WORLD VARIANT OUT_DIR

WORLD: a name of tools/cryo_cal/worlds.py, or wWxH (default settings, seed "gwcimpact").
VARIANT (the default generator code is not changed; the variants patch it in this process):

* ``A`` — current generator (baseline);
* ``B`` — the two local fixes: the hex orographic factor keeps the water mass (normalised
  locally on the factor's own scale, then exactly over the window land) and the yearly snow
  gain is no longer sent to the rivers as ``ice_discharge`` (it stays as snow storage; the
  cryosphere owns it);
* ``C`` — the precipitation amount from the mass-conservative atmosphere 5.4
  (``atmosphere.precipitation_coupling = "full"``) instead of the v4 rain scaled to
  1100 mm/yr over the ocean;
* ``D`` — B and C together (closest to the planned GWC-C state);
* ``B1`` / ``B2`` — the two parts of B alone (orography / no ice_discharge);
* ``N`` — control: the hex precipitation times 1.001 (+0.1 %), to measure how much a
  tiny change moves the world through the erosion feedback (the noise floor).

Writes OUT_DIR/WORLD_VARIANT.pkl and OUT_DIR/WORLD_VARIANT.run.json.
"""

from __future__ import annotations

import inspect
import json
import pickle
import resource
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "cryo_cal"))

from hexworld import Config, generate  # noqa: E402
from hexworld.stages import climate as C  # noqa: E402

VARIANTS = {
    "A": dict(oro=False, noice=False, full=False),
    "B": dict(oro=True, noice=True, full=False),
    "C": dict(oro=False, noice=False, full=True),
    "D": dict(oro=True, noice=True, full=True),
    "B1": dict(oro=True, noice=False, full=False),
    "B2": dict(oro=False, noice=True, full=False),
    "N": dict(oro=False, noice=False, full=False, nudge=True),
}

ORO_OLD = "        return np.where(sea, p_world, p)\n"
ORO_NEW = """        p = np.where(sea, p_world, p)
        # GWC-C impact study: the factor moves water, it does not create it. Normalise on
        # the factor's own band (sigma 3 hexes), then exactly over the window land.
        land_ = ~sea
        num = ndimage.gaussian_filter(np.where(land_, p, 0.0), 3.0)
        den = ndimage.gaussian_filter(np.where(land_, p_world, 0.0), 3.0)
        p = np.where(land_, p * den / np.maximum(num, 1e-12), p_world)
        if land_.any():
            p = np.where(land_, p * p_world[land_].sum() / max(p[land_].sum(), 1e-12), p)
        return p
"""
ICE_OLD = "    ice = np.maximum(d_swe, 0.0)  # perennial accumulation leaves as glacier flow\n"
ICE_NEW = "    ice = np.zeros_like(d_swe)  # GWC-C impact study: the snow gain stays as storage\n"


def _patched(func, old: str, new: str):
    src = inspect.getsource(func)
    if src.count(old) != 1:
        raise RuntimeError(f"patch anchor not found once in {func.__name__}")
    ns: dict = {}
    exec(compile(src.replace(old, new), f"<impact:{func.__name__}>", "exec"), C.__dict__, ns)
    return ns[func.__name__]


NUDGE_NEW = "        return np.where(sea, p_world, p) * 1.001  # impact study: control +0.1 %\n"


def apply(oro: bool, noice: bool, nudge: bool = False) -> list[str]:
    done = []
    if nudge:
        oro_new = NUDGE_NEW
    else:
        oro_new = ORO_NEW
    if noice:
        C.season_balance = _patched(C.season_balance, ICE_OLD, ICE_NEW)
        done.append("season_balance: no ice_discharge")
    if oro or nudge:
        orig = C.hex_climate
        new = _patched(orig, ORO_OLD, oro_new)
        C.hex_climate = new
        import hexworld.api  # noqa: F401
        import hexworld.pipeline_v4  # noqa: F401
        import hexworld.pipeline_v45  # noqa: F401
        import hexworld.stages.landscape  # noqa: F401
        import hexworld.tg2.adapter  # noqa: F401

        for name, mod in list(sys.modules.items()):
            if name.startswith("hexworld") and getattr(mod, "hex_climate", None) is orig:
                mod.hex_climate = new
                done.append(f"hex_climate in {name}")
    return done


def slim(p):
    """Only what impact_compare.py reads (a full project is 0.7-1.3 GB on disk)."""
    from types import SimpleNamespace as NS

    def cont(name, keys=None, summary=False):
        c = getattr(p, name, None)
        if c is None:
            return None
        lay = getattr(c, "layers", {}) or {}
        sel = {k: v for k, v in lay.items() if keys is None or k in keys}
        return NS(layers=sel, summary=(getattr(c, "summary", None) if summary else None))

    wc = p.cache["v4_climate"]["world"]
    return NS(
        hydro=cont("hydro", summary=True),
        env=cont("env"),
        biomes=cont("biomes"),
        earth=NS(
            layers={k: v for k, v in p.earth.layers.items() if k.startswith("cryo_ice_mass")},
            summary={"ice": (p.earth.summary or {}).get("ice", {})},
        )
        if p.earth is not None
        else None,
        resources=cont("resources"),
        biosphere=cont("biosphere", {"npp_gc_m2_yr", "total_richness"}),
        cache={"v4_climate": {"world": NS(precipitation=wc.precipitation, sea=wc.sea)}},
    )


def world_config(name: str) -> Config:
    if name.startswith("w") and "x" in name:
        w, h = (int(v) for v in name[1:].split("x"))
        return Config(seed="gwcimpact", width=w, height=h)
    import worlds

    return worlds.config(name)


def main(world: str, variant: str, out: str):
    v = VARIANTS[variant]
    patches = apply(v["oro"], v["noice"], v.get("nudge", False))
    cfg = world_config(world)
    if v["full"]:
        cfg = replace(cfg, atmosphere=replace(cfg.atmosphere, precipitation_coupling="full"))
        patches.append("atmosphere.precipitation_coupling = full")
    t0 = time.perf_counter()
    p = generate(cfg)
    dt = time.perf_counter() - t0
    Path(out).mkdir(parents=True, exist_ok=True)
    with open(Path(out) / f"{world}_{variant}.pkl", "wb") as fh:
        pickle.dump(slim(p), fh, protocol=pickle.HIGHEST_PROTOCOL)
    info = {
        "world": world,
        "variant": variant,
        "patches": patches,
        "size": f"{cfg.width}x{cfg.height}",
        "seed": cfg.seed,
        "generate_s": round(dt, 1),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024),
    }
    with open(Path(out) / f"{world}_{variant}.run.json", "w") as fh:
        json.dump(info, fh, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main(*sys.argv[1:4])
