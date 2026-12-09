"""GWC-C1: compare the runs of tools/gwc_c1/matrix_run.py (TZ §6.3) and write the package.

Usage: python tools/gwc_c1/compare.py RUNS_DIR OUT_DIR

Pairs: every RUN with variant A against the same world and options with C1 (and, on the
original worlds, N and B1). Writes into OUT_DIR:

* ``runs.json`` — every run: seed, size, config hash, options, time, peak RSS, module time,
  cryosphere status (the full configs go to ``configs/``);
* ``summary.csv`` — per pair: land P, AET, runoff v4/v4.5, rivers, lakes, endorheic share,
  ice, denudation, relief, biome change on common land, TV of types and families, NPP,
  fertility, and the §7.2 diagnostic flags;
* ``water_ledger.csv`` — the C1 ledger per season and year (m3) with the residual check;
* ``field_changes.csv`` — per key layer: means, mean |change|, shares changed > 10 / 30 %,
  correlation;
* ``biome_shares.csv`` / ``biome_transitions.csv`` — area shares of the biomes and of
  their families, the top transitions A -> variant;
* ``perf.csv`` — time and memory A vs C1;
* ``maps/*.png`` — P of A and C1, the difference in mm, runoff (0->0 neutral, 0->positive
  and positive->0 marked apart), biome change, for the original worlds and the large ones.

In the regional mode every hex has the same area, so area weighting equals hex counting.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "tools" / "gwc_c"))

import impact_compare as IC  # noqa: E402

from hexworld.biomes.registry import BIOMES  # noqa: E402

ORIGINAL = ("calWarm", "polN1", "w300x200")
MAP_WORLDS = ("calWarm", "polN1", "w300x200", "w500x300", "w1000x800", "polN2", "calWarm2")
THRESH = {  # TZ 7.2: for investigation only, nothing is tuned to them
    "dP_land_rel": 0.10,
    "runoff_rel": 0.20,
    "family_shift_pp": 3.0,
    "family_tv_pp": 5.0,
    "ice_mass_rel": 0.15,
    "biome_changed_share": 0.30,
}


def load(runs: Path):
    out = {}
    for rj in sorted(runs.glob("*.run.json")):
        info = json.loads(rj.read_text())
        pk = rj.with_name(rj.name.replace(".run.json", ".pkl"))
        out[info["run"]] = (info, pk)
    return out


def pairs(runs: dict):
    for run in runs:
        world, var, *opts = run.split(":")
        if var != "A":
            continue
        for v in ("C1", "N", "B1"):
            other = ":".join([world, v, *opts])
            if other in runs:
                yield run, other


def fam(codes):
    return np.array([BIOMES[int(x)].family for x in np.asarray(codes).ravel()]).reshape(
        np.shape(codes)
    )


def tv(a, b, land_a, land_b):
    ka, kb = np.asarray(a)[land_a], np.asarray(b)[land_b]
    keys = set(np.unique(ka).tolist()) | set(np.unique(kb).tolist())
    na, nb = max(ka.size, 1), max(kb.size, 1)
    return 0.5 * sum(abs((ka == k).sum() / na - (kb == k).sum() / nb) for k in keys)


def compare_pair(pa, pb, ia, ib):
    la, lb = IC.land_of(pa), IC.land_of(pb)
    both = la & lb
    sa, sb = IC.scalars(pa), IC.scalars(pb)
    row = {}
    for k in (
        "window_land_P_mm_yr",
        "window_land_AET_mm_yr",
        "window_land_runoff_v4_mm_yr",
        "v45_runoff_mm_yr",
        "v45_recharge_mm_yr",
        "runoff_ratio",
        "river_hexes_share_of_land",
        "max_discharge_m3_s",
        "lake_hexes_share_of_land",
        "lake_bodies",
        "endorheic_share_of_land",
        "mean_denudation_m_ma",
        "ice_mass_Gt",
        "glacier_share_of_land",
        "perennial_snow_share",
        "vegetation_fraction_mean",
        "npp_mean_gc_m2_yr",
        "soil_fertility_mean",
        "biome_classes_on_land",
    ):
        a, b = sa.get(k), sb.get(k)
        row[f"{k}_A"] = a
        row[f"{k}_V"] = b
        if isinstance(a, (int, float)) and isinstance(b, (int, float)) and a:
            row[f"{k}_rel"] = (b - a) / abs(a)
    row["cryo_status_A"], row["cryo_status_V"] = sa.get("cryo_status"), sb.get("cryo_status")
    ba = np.asarray(pa.biomes.layers["dominant_biome"])
    bb = np.asarray(pb.biomes.layers["dominant_biome"])
    nb = max(int(both.sum()), 1)
    row["land_hexes_A"] = int(la.sum())
    row["land_lost_share"] = float((la & ~lb).sum()) / max(int(la.sum()), 1)
    row["land_gained_share"] = float((lb & ~la).sum()) / max(int(la.sum()), 1)
    row["biome_changed_share"] = float((both & (ba != bb)).sum()) / nb
    fa, fb = fam(ba), fam(bb)
    row["biome_family_changed_share"] = float((both & (fa != fb)).sum()) / nb
    row["biome_tv_types_pp"] = 100.0 * tv(ba, bb, la, lb)
    row["biome_tv_families_pp"] = 100.0 * tv(fa, fb, la, lb)
    fams = sorted(set(np.unique(fa[la]).tolist()) | set(np.unique(fb[lb]).tolist()))
    row["max_family_shift_pp"] = max(
        abs(100.0 * ((fb[lb] == f).mean() - (fa[la] == f).mean())) for f in fams
    )
    za = np.asarray(pa.hydro.layers["elevation_m"], float)
    zb = np.asarray(pb.hydro.layers["elevation_m"], float)
    dz = (zb - za)[both]
    row["relief_mae_m"] = float(np.abs(dz).mean()) if dz.size else 0.0
    for q in (50, 90, 99):
        row[f"relief_abs_dz_p{q}_m"] = float(np.percentile(np.abs(dz), q)) if dz.size else 0.0
    row["relief_corr"] = float(np.corrcoef(za[both], zb[both])[0, 1]) if dz.size else None
    row["relief_share_ge_10m"] = float((np.abs(dz) >= 10).mean()) if dz.size else 0.0
    va, vb = getattr(pa, "v4_elevation", None), getattr(pb, "v4_elevation", None)
    if va is not None and vb is not None:
        row["v4_relief_bit_identical"] = bool(np.array_equal(np.asarray(va), np.asarray(vb)))
    # diagnostic flags (TZ 7.2)
    flags = []
    if abs(row.get("window_land_P_mm_yr_rel", 0)) > THRESH["dP_land_rel"]:
        flags.append("dP_land>10%")
    if abs(row.get("window_land_runoff_v4_mm_yr_rel", 0)) > THRESH["runoff_rel"]:
        flags.append("runoff>20%")
    if row["max_family_shift_pp"] > THRESH["family_shift_pp"]:
        flags.append("family_shift>3pp")
    if row["biome_tv_families_pp"] > THRESH["family_tv_pp"]:
        flags.append("family_TV>5pp")
    if abs(row.get("ice_mass_Gt_rel", 0)) > THRESH["ice_mass_rel"]:
        flags.append("ice_mass>15%")
    if row["biome_changed_share"] > THRESH["biome_changed_share"]:
        flags.append("biome_changed>30%")
    if row["cryo_status_A"] == "CONVERGED" and row["cryo_status_V"] != "CONVERGED":
        flags.append("new_cryo_nonconvergence")
    row["diagnostic_flags"] = ";".join(flags)
    row["generate_s_A"], row["generate_s_V"] = ia["generate_s"], ib["generate_s"]
    row["peak_rss_mib_A"], row["peak_rss_mib_V"] = ia["peak_rss_mib"], ib["peak_rss_mib"]
    return row, both, ba, bb


def field_rows(pa, pb, both, label):
    rows = []
    for cont, key, name, dom in IC.FIELDS:
        a, b = IC.layer(pa, cont, key), IC.layer(pb, cont, key)
        if a is None or b is None or a.shape != b.shape:
            continue
        if a.ndim == 1 and a.size == both.size:
            a, b = a.reshape(both.shape), b.reshape(both.shape)
        if a.ndim != both.ndim:
            continue
        m = both if dom != "all" else np.ones(both.shape, bool)
        if dom == "river":
            m = np.asarray(pa.hydro.layers["river_mask"], bool) & both
        m = m & np.isfinite(a) & np.isfinite(b)
        x, y = a[m], b[m]
        if x.size == 0:
            continue
        ok = np.abs(x) > 1e-6 * max(np.abs(x).max(), 1e-30)
        rel = np.abs(y - x) / np.maximum(np.abs(x), 1e-9)
        rows.append(
            {
                **label,
                "container": cont,
                "layer": key,
                "label": name,
                "mean_A": float(x.mean()),
                "mean_V": float(y.mean()),
                "mean_change_%": 100.0 * (y.mean() - x.mean()) / abs(x.mean())
                if x.mean()
                else None,
                "mean_abs_change": float(np.abs(y - x).mean()),
                "share_changed_gt_10%": float((rel[ok] > 0.1).mean()) if ok.any() else None,
                "share_changed_gt_30%": float((rel[ok] > 0.3).mean()) if ok.any() else None,
                "corr": float(np.corrcoef(x, y)[0, 1]) if x.std() > 0 and y.std() > 0 else None,
            }
        )
    return rows


LAKE_BANDS = ((-1e9, 500.0), (500.0, 1500.0), (1500.0, 3000.0), (3000.0, 1e9))


def _q(x, qs=(10, 50, 90)):
    return [float(v) for v in np.percentile(x, qs)] if x.size else [None] * len(qs)


def distribution_rows(pa, pb, both, label):
    """§6.3 quantiles and the rest: P, runoff, elevation and slope quantiles on the common
    land; flow receivers kept (watershed stability); lakes by elevation band; firn and
    perennial snow."""
    rows = []
    for cont, key, name in (
        ("hydro", "precipitation_mm_yr", "осадки, мм/год"),
        ("hydro", "runoff_mm_yr", "сток v4, мм/год"),
        ("env", "local_runoff_annual_mm", "сток v45, мм/год"),
        ("hydro", "elevation_m", "высота, м"),
        ("hydro", "slope_m_per_km", "уклон, м/км"),
        ("biomes", "firn_swe_mm", "фирн, мм в.э."),
        ("biomes", "cover_snow_perennial", "многолетний снег, доля"),
    ):
        a, b = IC.layer(pa, cont, key), IC.layer(pb, cont, key)
        if a is None or b is None or a.size != both.size:
            continue
        a, b = a.reshape(both.shape), b.reshape(both.shape)
        m = both & np.isfinite(a) & np.isfinite(b)
        qa, qb = _q(a[m]), _q(b[m])
        rows.append({**label, "metric": name, "mean_A": float(a[m].mean()),
                     "mean_V": float(b[m].mean()), "p10_A": qa[0], "p10_V": qb[0],
                     "p50_A": qa[1], "p50_V": qb[1], "p90_A": qa[2], "p90_V": qb[2]})  # fmt: skip
    ra = IC.layer(pa, "hydro", "flow_receiver")
    rb = IC.layer(pb, "hydro", "flow_receiver")
    if ra is not None and rb is not None and ra.size == both.size:
        same = (ra.reshape(both.shape) == rb.reshape(both.shape))[both]
        rows.append({**label, "metric": "тот же сток-получатель (водоразделы), доля суши",
                     "mean_A": 1.0, "mean_V": float(same.mean())})  # fmt: skip
    za = np.asarray(pa.hydro.layers["elevation_m"], float)
    zb = np.asarray(pb.hydro.layers["elevation_m"], float)
    fa = np.asarray(pa.hydro.layers["lake_fraction_total"], float)
    fb = np.asarray(pb.hydro.layers["lake_fraction_total"], float)
    la, lb = IC.land_of(pa), IC.land_of(pb)
    for lo, hi in LAKE_BANDS:
        ba_ = la & (za >= lo) & (za < hi)
        bb_ = lb & (zb >= lo) & (zb < hi)
        rows.append({**label, "metric": f"озёра {max(lo, 0):.0f}–{min(hi, 9e3):.0f} м: "
                     "площадь озёр, доля суши пояса",
                     "mean_A": float(fa[ba_].mean()) if ba_.any() else None,
                     "mean_V": float(fb[bb_].mean()) if bb_.any() else None,
                     "band_hexes_A": int(ba_.sum()), "band_hexes_V": int(bb_.sum())})  # fmt: skip
    return rows


def ledger_rows(run, info):
    oro = info.get("orography")
    if not oro:
        return []
    rows = []
    for i, per in enumerate([*oro["periods"], oro["year"]]):
        name = ("DJF", "MAM", "JJA", "SON")[i] if i < len(oro["periods"]) else "year"
        if len(oro["periods"]) == 1 and i == 0:
            name = "single_year"
        thr = max(
            per["input_m3"] + per["boundary_in_m3"], per["output_m3"] + per["boundary_out_m3"]
        )
        tol = 1e-6 + 1e-8 * thr
        rows.append(
            {
                "run": run,
                "period": name,
                **{
                    k: per[k]
                    for k in (
                        "input_m3",
                        "raw_m3",
                        "output_m3",
                        "legacy_artificial_gain_m3",
                        "redistributed_m3",
                        "boundary_in_m3",
                        "boundary_out_m3",
                        "mass_residual_m3",
                        "mass_residual_rel",
                        "unmet_receiver_demand_m3",
                        "unused_donor_budget_m3",
                        "demand_m3",
                        "donor_budget_m3",
                        "negative_count",
                        "nonfinite_count",
                    )
                },
                "tolerance_m3": tol,
                "residual_ok": abs(per["mass_residual_m3"]) <= tol,
                # the year as stored (float32 layer), checked against rtol 1e-6 (TZ §7.1);
                # absent in runs made before this diagnostic existed
                "stored_dtype": per.get("stored_dtype"),
                "stored_m3": per.get("stored_m3"),
                "stored_residual_rel": per.get("stored_residual_rel"),
                "stored_ok": (
                    abs(per["stored_residual_rel"]) <= per["stored_rtol"]
                    if "stored_residual_rel" in per
                    else None
                ),
                "note": "final v4 network climate (the erosion loop calls are not stored)",
            }
        )
    return rows


def ratio_map(a, b, land):
    """log2(b/a) where both > 0; 0->0 neutral (0); 0->positive / positive->0 apart."""
    pos_a, pos_b = a > 1e-6, b > 1e-6
    r = np.where(pos_a & pos_b, np.log2(np.maximum(b, 1e-9) / np.maximum(a, 1e-9)), 0.0)
    r = np.where(land, np.clip(r, -3, 3), np.nan)
    appear = land & ~pos_a & pos_b
    vanish = land & pos_a & ~pos_b
    return r, appear, vanish


def maps(name, pa, pb, both, ba, bb, out: Path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    la = IC.land_of(pa)
    PA = np.asarray(pa.hydro.layers["precipitation_mm_yr"], float)
    PB = np.asarray(pb.hydro.layers["precipitation_mm_yr"], float)
    RA = np.asarray(pa.hydro.layers["runoff_mm_yr"], float)
    RB = np.asarray(pb.hydro.layers["runoff_mm_yr"], float)
    fig, axs = plt.subplots(2, 3, figsize=(16, 9))
    vmax = float(np.percentile(np.r_[PA[la], PB[la]], 99)) if la.any() else 1.0
    for ax, arr, t in (
        (axs[0, 0], PA, "осадки A (legacy), мм/год"),
        (axs[0, 1], PB, "осадки C1, мм/год"),
    ):
        im = ax.imshow(np.where(la, arr, np.nan), cmap="YlGnBu", vmin=0, vmax=vmax)
        ax.set_title(t)
        fig.colorbar(im, ax=ax, shrink=0.7)
    d = np.where(both, PB - PA, np.nan)
    m = float(np.nanpercentile(np.abs(d), 99)) if np.isfinite(d).any() else 1.0
    im = axs[0, 2].imshow(d, cmap="RdBu", vmin=-m, vmax=m)
    axs[0, 2].set_title("C1 − A, мм/год (суша обоих)")
    fig.colorbar(im, ax=axs[0, 2], shrink=0.7)
    r, appear, vanish = ratio_map(RA, RB, both)
    im = axs[1, 0].imshow(r, cmap="BrBG", vmin=-3, vmax=3)
    ys, xs = np.nonzero(appear)
    axs[1, 0].scatter(xs, ys, s=2, c="magenta", label="0 → >0")
    ys, xs = np.nonzero(vanish)
    axs[1, 0].scatter(xs, ys, s=2, c="black", label=">0 → 0")
    axs[1, 0].set_title("сток: log2(C1/A); 0→0 нейтрально")
    axs[1, 0].legend(loc="lower right", fontsize=7)
    fig.colorbar(im, ax=axs[1, 0], shrink=0.7)
    ch = np.where(la | IC.land_of(pb), 0.0, np.nan)
    ch = np.where(both & (ba != bb), 1.0, ch)
    ch = np.where(la & ~IC.land_of(pb), 2.0, ch)
    ch = np.where(~la & IC.land_of(pb), 3.0, ch)
    from matplotlib.colors import ListedColormap

    axs[1, 1].imshow(
        ch,
        cmap=ListedColormap(["#dddddd", "#d62728", "#1f77b4", "#2ca02c"]),
        vmin=-0.5,
        vmax=3.5,
        interpolation="nearest",
    )
    axs[1, 1].set_title(
        "биом: серый — тот же, красный — сменился; синий/зелёный — суша ушла/появилась"
    )
    za = np.asarray(pa.hydro.layers["elevation_m"], float)
    zb = np.asarray(pb.hydro.layers["elevation_m"], float)
    dz = np.where(both, zb - za, np.nan)
    mz = float(np.nanpercentile(np.abs(dz), 99)) if np.isfinite(dz).any() else 1.0
    im = axs[1, 2].imshow(dz, cmap="PuOr", vmin=-max(mz, 1), vmax=max(mz, 1))
    axs[1, 2].set_title("высота C1 − A, м")
    fig.colorbar(im, ax=axs[1, 2], shrink=0.7)
    for ax in axs.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(name)
    fig.tight_layout()
    fig.savefig(out / f"{name}.png", dpi=80)
    plt.close(fig)


def main(runs_dir, out_dir):
    runs = load(Path(runs_dir))
    out = Path(out_dir)
    (out / "maps").mkdir(parents=True, exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)
    summary, fields, shares, trans, ledger, perf = [], [], [], [], [], []
    dists = []
    for run, (info, _) in runs.items():
        (out / "configs" / f"{run.replace(':', '_')}.json").write_text(
            json.dumps(info["config"], indent=1, default=str)
        )
        ledger += ledger_rows(run, info)
    for ra, rb in pairs(runs):
        ia, fa_ = runs[ra]
        ib, fb_ = runs[rb]
        pa = pickle.load(open(fa_, "rb"))
        pb = pickle.load(open(fb_, "rb"))
        world, var, *opts = rb.split(":")
        label = {"world": world, "variant": var, "options": "+".join(opts) or "full_pipeline"}
        row, both, ba, bb = compare_pair(pa, pb, ia, ib)
        summary.append({**label, **row})
        fields += field_rows(pa, pb, both, label)
        dists += distribution_rows(pa, pb, both, label)
        la, lb = IC.land_of(pa), IC.land_of(pb)
        for kind, xa, xb, namef in (
            ("biome", ba, bb, IC.biome_name),
            ("family", fam(ba), fam(bb), str),
        ):
            keys = sorted(
                set(np.unique(xa[la]).tolist()) | set(np.unique(xb[lb]).tolist()), key=str
            )
            for k in keys:
                a_ = 100.0 * float((xa[la] == k).mean())
                b_ = 100.0 * float((xb[lb] == k).mean())
                shares.append(
                    {
                        **label,
                        "kind": kind,
                        "class": namef(k),
                        "A_%": a_,
                        "V_%": b_,
                        "V_minus_A_pp": b_ - a_,
                    }
                )
        ch = both & (ba != bb)
        cnt = {}
        for x, y in zip(ba[ch].tolist(), bb[ch].tolist(), strict=True):
            cnt[(x, y)] = cnt.get((x, y), 0) + 1
        for (x, y), n in sorted(cnt.items(), key=lambda t: -t[1])[:25]:
            trans.append(
                {
                    **label,
                    "from_A": IC.biome_name(x),
                    "to_V": IC.biome_name(y),
                    "hexes": n,
                    "share_of_land_%": 100.0 * n / max(int(both.sum()), 1),
                }
            )
        if var == "C1":
            perf.append(
                {
                    **label,
                    "generate_s_A": ia["generate_s"],
                    "generate_s_C1": ib["generate_s"],
                    "time_rel": ib["generate_s"] / ia["generate_s"] - 1.0,
                    "peak_rss_mib_A": ia["peak_rss_mib"],
                    "peak_rss_mib_C1": ib["peak_rss_mib"],
                    "rss_rel": ib["peak_rss_mib"] / ia["peak_rss_mib"] - 1.0,
                    "module_calls": ib["orography_module_calls"],
                    "module_s": ib["orography_module_s"],
                    "module_share_of_C1_time": ib["orography_module_s"] / ib["generate_s"],
                }
            )
            if world in MAP_WORLDS:
                maps(rb.replace(":", "_"), pa, pb, both, ba, bb, out / "maps")
        print(rb, row["diagnostic_flags"] or "-", flush=True)
    IC.write(out / "summary.csv", summary, ["world", "variant", "options"])
    IC.write(out / "field_changes.csv", fields, ["world", "variant", "options"])
    IC.write(out / "biome_shares.csv", shares, ["world", "variant", "options"])
    IC.write(out / "biome_transitions.csv", trans, ["world", "variant", "options"])
    IC.write(out / "water_ledger.csv", ledger, ["run", "period"])
    IC.write(out / "perf.csv", perf, ["world", "variant", "options"])
    IC.write(out / "distributions.csv", dists, ["world", "variant", "options"])
    slim = {
        r: {k: v for k, v in i.items() if k not in ("config", "orography")}
        for r, (i, _) in runs.items()
    }
    (out / "runs.json").write_text(json.dumps(slim, indent=1, default=str))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
