"""GWC-C2: compare the runs of tools/gwc_c2/matrix_run.py and write the package.

Usage: python tools/gwc_c2/compare.py RUNS_DIR OUT_DIR

Pairs per world: A -> C1, A -> C2, C1 -> C1C2, A -> C1C2 (those present). Writes:

* ``runs.json``      every run: seed, size, config hash, modes, time, peak RSS, cryo status,
                     the unified-balance and routing ledgers (configs go to ``configs/``);
* ``criteria.csv``   the hard criteria of C2_PLAN.md per C2 / C1C2 run;
* ``summary.csv``    per pair: land runoff routed by the rivers, river and lake hexes, lake
                     area and bodies, endorheic share, ice, biome change and TV of families,
                     NPP, fertility, soils and months unchanged (H2), diagnostic flags;
* ``perf.csv``       time and memory per pair;
* ``maps/*.png``     rivers and lakes of A and C2, the routed runoff of both and their ratio.

Every hex of a regional world has the same area: area shares equal hex shares.
"""

from __future__ import annotations

import csv
import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hexworld.biomes.registry import BIOMES  # noqa: E402

THRESH = {  # C2_PLAN.md: for investigation only, nothing is tuned to them
    "runoff_rel": 0.20,
    "lake_rel": 0.20,
    "river_rel": 0.20,
    "biome_changed_share": 0.30,
    "family_tv_pp": 5.0,
}
PAIRS = (("A", "C1"), ("A", "C2"), ("C1", "C1C2"), ("A", "C1C2"))
H2_SOIL = ("awc_mm", "soil_depth_m", "parent_material_class", "aridity_p_over_pet",
           "gdd5_proxy_c_day")  # fmt: skip


def load(runs: Path):
    out = {}
    for rj in sorted(runs.glob("*.run.json")):
        info = json.loads(rj.read_text())
        out[info["run"]] = (info, rj.with_name(rj.name.replace(".run.json", ".pkl")))
    return out


def _pk(path):
    with open(path, "rb") as fh:
        return pickle.load(fh)


def fam(codes):
    return np.array([BIOMES[int(x)].family for x in np.asarray(codes).ravel()]).reshape(
        np.shape(codes)
    )


def tv(a, b, la, lb):
    ka, kb = np.asarray(a)[la], np.asarray(b)[lb]
    keys = set(np.unique(ka).tolist()) | set(np.unique(kb).tolist())
    na, nb = max(ka.size, 1), max(kb.size, 1)
    return 0.5 * sum(abs((ka == k).sum() / na - (kb == k).sum() / nb) for k in keys)


def scalars(p) -> dict:
    L = p.hydro.layers
    land = np.asarray(L["land_mask"], bool)
    lake = np.asarray(L["lake_id"]) >= 0
    dry = land & ~lake
    river = np.asarray(L["river_mask"], bool)
    nl = max(int(land.sum()), 1)
    ice = ((p.earth.summary or {}).get("ice", {}) if p.earth is not None else {}) or {}
    out = {
        "land_hexes": int(land.sum()),
        "land_P_mm_yr": float(np.asarray(L["precipitation_mm_yr"], float)[land].mean()),
        "dry_land_AET_mm_yr": float(
            np.asarray(L["actual_evapotranspiration_mm_yr"], float)[dry].mean()
        ),
        "routed_land_runoff_mm_yr": float(np.asarray(L["runoff_mm_yr"], float)[dry].mean()),
        "river_hexes": int(river[land].sum()),
        "river_systems": p.rivers,
        "lake_hexes": int(lake[land].sum()),
        "lake_area_hexes": float(np.asarray(L["lake_fraction"], float)[land].sum()),
        "lake_bodies": len(p.lakes),
        "closed_lakes": int(sum(1 for lk in p.lakes if lk.get("closed"))),
        "endorheic_share_of_land": float(np.asarray(L["endorheic_mask"], bool)[land].mean()),
        "max_discharge_m3_s": float(np.asarray(L["discharge_m3_s"], float)[land].max()),
        "ice_mass_Gt": (ice.get("ice_mass_kg") or 0.0) / 1e12,
        "cryo_status": ice.get("status"),
    }
    B = p.biomes.layers if p.biomes is not None else {}
    if "dominant_biome" in B:
        dom = np.asarray(B["dominant_biome"])
        out["biome_classes_on_land"] = int(len(np.unique(dom[land])))
    S = p.biosphere.layers if p.biosphere is not None else {}
    if "npp_gc_m2_yr" in S:
        out["npp_mean_gc_m2_yr"] = float(
            np.asarray(S["npp_gc_m2_yr"], float).reshape(-1)[land.ravel()].mean()
        )
    R = p.resources.layers if p.resources is not None else {}
    if "soil_fertility_potential" in R:
        out["soil_fertility_mean"] = float(
            np.nanmean(np.asarray(R["soil_fertility_potential"], float)[land])
        )
    out["_nl"] = nl
    return out


def compare(pa, pb, ia, ib) -> dict:
    sa, sb = scalars(pa), scalars(pb)
    row = {}
    for k, a in sa.items():
        if k.startswith("_"):
            continue
        b = sb.get(k)
        row[f"{k}_A"], row[f"{k}_V"] = a, b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
            row[f"{k}_rel"] = (b - a) / abs(a)
    la = np.asarray(pa.hydro.layers["land_mask"], bool)
    lb = np.asarray(pb.hydro.layers["land_mask"], bool)
    both = la & lb
    nb = max(int(both.sum()), 1)
    if pa.biomes is not None and pb.biomes is not None:
        ba = np.asarray(pa.biomes.layers["dominant_biome"])
        bb = np.asarray(pb.biomes.layers["dominant_biome"])
        row["biome_changed_share"] = float((both & (ba != bb)).sum()) / nb
        fa, fb = fam(ba), fam(bb)
        row["biome_family_changed_share"] = float((both & (fa != fb)).sum()) / nb
        row["biome_tv_families_pp"] = 100.0 * tv(fa, fb, la, lb)
    va, vb = getattr(pa, "v4_elevation", None), getattr(pb, "v4_elevation", None)
    if va is not None and vb is not None:
        row["v4_relief_bit_identical"] = bool(np.array_equal(np.asarray(va), np.asarray(vb)))
    row["flow_receiver_identical"] = bool(
        np.array_equal(pa.hydro.layers["flow_receiver"], pb.hydro.layers["flow_receiver"])
    )
    same = []
    for k in H2_SOIL:
        a, b = pa.env.layers.get(k), pb.env.layers.get(k)
        if a is None or b is None:
            continue
        m = both & np.isfinite(np.asarray(a, float)) & np.isfinite(np.asarray(b, float))
        same.append(f"{k}={bool(np.array_equal(np.asarray(a)[m], np.asarray(b)[m]))}")
    row["h2_soil_fields_equal_on_common_land"] = ";".join(same)
    flags = []
    if abs(row.get("routed_land_runoff_mm_yr_rel", 0)) > THRESH["runoff_rel"]:
        flags.append("runoff>20%")
    for k, f in (("lake_hexes_rel", "lake_hexes>20%"), ("lake_area_hexes_rel", "lake_area>20%"),
                 ("lake_bodies_rel", "lake_bodies>20%")):  # fmt: skip
        if abs(row.get(k, 0)) > THRESH["lake_rel"]:
            flags.append(f)
    if sa["lake_bodies"] == 0 and sb["lake_bodies"] > 0:
        flags.append("lakes_from_zero")
    if abs(row.get("river_hexes_rel", 0)) > THRESH["river_rel"]:
        flags.append("river_hexes>20%")
    if row.get("biome_changed_share", 0) > THRESH["biome_changed_share"]:
        flags.append("biome_changed>30%")
    if row.get("biome_tv_families_pp", 0) > THRESH["family_tv_pp"]:
        flags.append("family_TV>5pp")
    if sa["cryo_status"] == "CONVERGED" and sb["cryo_status"] != "CONVERGED":
        flags.append("new_cryo_nonconvergence")
    row["diagnostic_flags"] = ";".join(flags)
    row["generate_s_A"], row["generate_s_V"] = ia["generate_s"], ib["generate_s"]
    row["peak_rss_mib_A"], row["peak_rss_mib_V"] = ia["peak_rss_mib"], ib["peak_rss_mib"]
    return row


def criteria(run, info, p) -> dict:
    ub = info.get("unified_balance") or {}
    L = p.hydro.layers
    land = np.asarray(L["land_mask"], bool)
    # the lakes of the present-day network before the subglacial reconciliation (v5.3/v5.0
    # turn lakes under the ice into dry hexes later): the balance of v4.5 runs on these
    dry = land & (np.asarray(L.get("lake_id_hydrology", L["lake_id"])) < 0)
    rr = p.env.layers.get("routed_runoff_mm_yr")
    pub_eq = rr is not None and bool(np.array_equal(np.asarray(L["runoff_mm_yr"])[dry],
                                                    np.asarray(rr)[dry]))  # fmt: skip
    neg = {}
    for k in ("runoff_mm_yr", "discharge_m3_s", "actual_evapotranspiration_mm_yr"):
        a = np.asarray(L[k], float)[land]
        neg[k] = bool(np.isfinite(a).all() and (a >= 0).all())
    for k in ("deep_groundwater_outflow_mm_yr", "deep_groundwater_storage_mm"):
        a = np.asarray(p.env.layers[k], float)[dry]
        neg[k] = bool(np.isfinite(a).all() and (a >= 0).all())
    return {
        "run": run,
        "c3_max_abs_hex_residual_mm_yr": ub.get("max_abs_hex_residual_mm_yr"),
        "c3_max_abs_deep_store_closure_mm_yr": ub.get("max_abs_deep_store_closure_mm_yr"),
        "c3_deep_recharge_mm_yr": ub.get("deep_recharge_mm_yr"),
        "c4_routed_equals_published": pub_eq,
        "c5_routing_relative_residual": ub.get("routing_relative_residual"),
        "c6_no_negative_or_nan": all(neg.values()),
        "c6_detail": ";".join(f"{k}={v}" for k, v in neg.items()),
        "open_storage_mm_yr": ub.get("open_storage_mm_yr"),
        "ice_discharge_pending_gwc_d_mm_yr": ub.get("ice_discharge_pending_gwc_d_mm_yr"),
        "routed_runoff_mm_yr": ub.get("routed_runoff_mm_yr"),
    }


def maps(name, pa, pb, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(2, 2, figsize=(12, 8.5), constrained_layout=True)
    for k, (p, title) in enumerate(((pa, "A (legacy)"), (pb, "C2 (unified_v1)"))):
        L = p.hydro.layers
        land = np.asarray(L["land_mask"], bool)
        img = np.full(land.shape + (3,), (0.78, 0.86, 0.95))
        img[land] = (0.93, 0.91, 0.84)
        img[np.asarray(L["lake_id"]) >= 0] = (0.25, 0.55, 0.85)
        img[np.asarray(L["river_mask"], bool)] = (0.05, 0.25, 0.65)
        a = ax[0, k]
        a.imshow(img, origin="upper", interpolation="nearest")
        a.set_title(f"{name}: {title} — {int(np.asarray(L['river_mask']).sum())} river hexes, "
                    f"{len(p.lakes)} lakes", fontsize=9)  # fmt: skip
        a.set_axis_off()
    ra = np.asarray(pa.hydro.layers["runoff_mm_yr"], float)
    rb = np.asarray(pb.hydro.layers["runoff_mm_yr"], float)
    land = np.asarray(pb.hydro.layers["land_mask"], bool)
    vmax = float(np.nanpercentile(np.r_[ra[land], rb[land]], 98)) or 1.0
    im = ax[1, 0].imshow(np.where(land, rb, np.nan), cmap="Blues", vmin=0, vmax=vmax)
    ax[1, 0].set_title("C2 routed runoff, mm/yr", fontsize=9)
    fig.colorbar(im, ax=ax[1, 0], shrink=0.7)
    ratio = np.log10((rb + 1.0) / (ra + 1.0))
    im2 = ax[1, 1].imshow(np.where(land, ratio, np.nan), cmap="RdBu", vmin=-1.5, vmax=1.5)
    ax[1, 1].set_title("log10((C2 + 1) / (A + 1)) of the routed runoff", fontsize=9)
    fig.colorbar(im2, ax=ax[1, 1], shrink=0.7)
    for a in ax[1]:
        a.set_axis_off()
    (out / "maps").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "maps" / f"{name}_A_vs_C2.png", dpi=110)
    plt.close(fig)


def write(path: Path, rows: list[dict]):
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(runs_dir, out_dir):
    runs = load(Path(runs_dir))
    out = Path(out_dir)
    (out / "configs").mkdir(parents=True, exist_ok=True)
    meta = {}
    for run, (info, _pkp) in runs.items():
        cfg = info.pop("config")
        (out / "configs" / f"{run.replace(':', '_')}.json").write_text(json.dumps(cfg, indent=1))
        meta[run] = info
    (out / "runs.json").write_text(json.dumps(meta, indent=1, default=str))
    worlds = sorted({r.split(":")[0] for r in runs})
    summary, crit, perf = [], [], []
    for world in worlds:
        cache = {}

        def get(v, world=world, cache=cache):
            key = f"{world}:{v}"
            if key not in runs:
                return None
            if key not in cache:
                cache[key] = _pk(runs[key][1])
            return cache[key]

        for v in ("C2", "C1C2"):
            p = get(v)
            if p is not None:
                crit.append(criteria(f"{world}:{v}", runs[f"{world}:{v}"][0], p))
        for a, b in PAIRS:
            pa, pb = get(a), get(b)
            if pa is None or pb is None:
                continue
            ia, ib = runs[f"{world}:{a}"][0], runs[f"{world}:{b}"][0]
            row = {"world": world, "pair": f"{a}->{b}", **compare(pa, pb, ia, ib)}
            summary.append(row)
            perf.append({
                "world": world, "pair": f"{a}->{b}",
                "generate_s_A": ia["generate_s"], "generate_s_V": ib["generate_s"],
                "time_rel": ib["generate_s"] / ia["generate_s"] - 1.0,
                "peak_rss_mib_A": ia["peak_rss_mib"], "peak_rss_mib_V": ib["peak_rss_mib"],
                "rss_rel": ib["peak_rss_mib"] / ia["peak_rss_mib"] - 1.0,
                "v45_network_c2_s": (ib.get("timings") or {}).get("v45_network_c2"),
            })  # fmt: skip
            if (a, b) == ("A", "C2"):
                maps(world, pa, pb, out)
        cache.clear()
    write(out / "summary.csv", summary)
    write(out / "criteria.csv", crit)
    write(out / "perf.csv", perf)
    print(f"{len(runs)} runs, {len(summary)} pairs, {len(crit)} criteria rows -> {out}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
