"""CRYO-AUDIT-01 §3-§6: state census, normalisation, firn diagnostics, budget, traces.

Re-runs the production spin-up on the frozen snapshot (bit-identical to the stored world,
see ``harness.verify``) with the transfer recorder on, then writes the census tables.
Usage: python tools/cryo_audit/census.py SNAP_DIR WORLD OUT_DIR [OLD_POLAR_HEXES_CSV]
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import harness as Hn  # noqa: E402

from hexworld.biomes import cryosphere as C  # noqa: E402

G_BINS = [
    (0, 0, "0"),
    (0, 1e-3, "(0,0.001)"),
    (1e-3, 1e-2, "[0.001,0.01)"),
    (1e-2, 0.1, "[0.01,0.1)"),
    (0.1, 0.5, "[0.1,0.5)"),
    (0.5, 0.9, "[0.5,0.9)"),
    (0.9, 1.0 + 1e-9, "[0.9,1]"),
]
Q = (10, 25, 50, 75, 90, 99)


def wq(v, w, qs=Q):
    """Area-weighted quantiles (inverse CDF on the weights) + max; None when empty."""
    m = np.isfinite(v) & (w > 0)
    if not m.any():
        return [None] * (len(qs) + 1)
    v, w = v[m], w[m]
    o = np.argsort(v)
    v, w = v[o], w[o]
    cw = np.cumsum(w) / w.sum()
    return [float(v[min(np.searchsorted(cw, q / 100.0), v.size - 1)]) for q in qs] + [
        float(v.max())
    ]


def gbin(g):
    out = np.full(g.shape, "", dtype=object)
    for lo, hi, name in G_BINS:
        m = (g == 0) if hi == 0 else ((g > lo) & (g < hi)) if lo == 0 else (g >= lo) & (g < hi)
        out[m] = name
    return out


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, keys)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in keys})


def main(argv):  # noqa: C901 - one linear report
    snap_dir, world, out = argv[1], argv[2], argv[3]
    old_csv = argv[4] if len(argv) > 4 else None
    os.makedirs(out, exist_ok=True)
    s = Hn.load(f"{snap_dir}/{world}.npz")
    with open(f"{snap_dir}/{world}.meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    c = s["cidx"]
    n = int(meta["n_hex"])
    W = int(meta["width"])
    Ah = Hn.hex_area_km2(meta)
    cp = Hn.params(meta)
    # sample units for the traces are chosen after a first pass; run once with the recorder
    with Hn.instrument() as rec:
        res, sec = Hn.run(s, meta)
    u = res.unit
    to_ice_u = np.sum(rec["to_ice"], axis=0)  # mm w.e. per cold unit over the spin-up
    to_ice_last = rec["to_ice"][-1]
    hx = Hn.hex_state(s, meta, u)
    cv = Hn.cover(s, meta, u["ice_swe_mm"], u["firn_swe_mm"], u["firn_density_kg_m3"])
    uh_c = s["u_hex"][c]
    wc = s["u_w"][c]
    t_mean_u = s["t_m"].mean(axis=0)
    t_c_u = C.close_off_age(t_mean_u, cp.firn_tau_yr)
    cw = hx["cold_w"]

    def cold_mean(v):
        tot = np.bincount(uh_c, weights=wc * v, minlength=n)
        return np.where(cw > 0, tot / np.maximum(cw, 1e-12), np.nan)

    dens_u = np.nan_to_num(u["firn_density_kg_m3"], nan=0.0)
    fm = np.bincount(uh_c, weights=wc * u["firn_swe_mm"], minlength=n)
    dens_h = np.where(
        fm > 0,
        np.bincount(uh_c, weights=wc * u["firn_swe_mm"] * dens_u, minlength=n)
        / np.maximum(fm, 1e-12),
        np.nan,
    )
    t_c_h = cold_mean(t_c_u)
    to_ice_h = cold_mean(to_ice_u)
    retreat_h = hx["ice_retreat_mm"]
    flux_h = hx["ice_flux_net_mm_yr"]
    dry_share = cv["dry_share"]
    land_hex = dry_share > 0
    land_km2 = dry_share * Ah
    lat = s["lat"]
    polar = np.abs(lat) >= 60.0
    F = hx["firn_swe_mm"]
    I_ = hx["ice_swe_mm"]
    G = np.nan_to_num(cv["cover_glacier_ice"])
    GL = np.nan_to_num(cv["glacier_fraction"])
    H = np.asarray(s["st_ice_thickness_m"], dtype=np.float64)
    E = np.asarray(s.get("earth_land_ice_thickness_m", np.zeros(n)), dtype=np.float64)
    seed = s["seed"]
    F_kg = F * cw * Ah * 1e6  # 1 mm w.e. = 1 kg/m2 on the cold-unit area of the hex
    I_kg = I_ * cw * Ah * 1e6
    t_hex = s["t_hex"]
    p_hex = s["p_hex"]
    twarm = t_hex.max(axis=0)
    tmean = t_hex.mean(axis=0)
    p_year = p_hex.sum(axis=0)
    snowfall_h = hx["annual_snowfall_mm"]
    melt_h = hx["annual_melt_mm"]
    sub_h = hx.get("annual_sublimation_mm", np.full(n, np.nan))
    smb_h = hx["annual_balance_mm"]
    z = s["z_hex"]
    clim_f = np.nan_to_num(cv["climate_fraction"])
    mass_f = np.nan_to_num(cv["mass_fraction"])
    tot_land = land_km2[land_hex].sum()
    tot_polar = land_km2[land_hex & polar].sum()

    # -- §4 census -----------------------------------------------------------------------------
    modes = {
        "raw": (F > 0, I_ > 0, G > 0, H > 0),
        "tol": (F >= Hn.EPS_PHYS_MM, I_ >= Hn.EPS_PHYS_MM, G >= 1e-3, H >= 1e-3),
    }
    gb = gbin(G)
    rows = []
    for mode, (fF, fI, fG, fH) in modes.items():
        for a in (1, 0):
            for b in (1, 0):
                for cc in (1, 0):
                    for d in (1, 0):
                        m = land_hex & (fF == a) & (fI == b) & (fG == cc) & (fH == d)
                        base = {
                            "world": world,
                            "table": "combo",
                            "eps_mode": mode,
                            "F_pos": a,
                            "I_pos": b,
                            "G_pos": cc,
                            "H_pos": d,
                        }
                        for gname in ["all"] + [g[2] for g in G_BINS]:
                            mm = m if gname == "all" else m & (gb == gname)
                            if gname != "all" and not mm.any():
                                continue
                            rows.append(
                                {
                                    **base,
                                    "G_bin": gname,
                                    "n_hex": int(mm.sum()),
                                    "land_km2": float(land_km2[mm].sum()),
                                    "G_area_km2": float((G * Ah)[mm].sum()),
                                    "F_mass_kg": float(F_kg[mm].sum()),
                                    "I_mass_kg": float(I_kg[mm].sum()),
                                    "share_global_land": float(land_km2[mm].sum() / tot_land),
                                    "share_polar_land": float(
                                        land_km2[mm & polar].sum() / max(tot_polar, 1e-9)
                                    ),
                                    "possible": "impossible_by_construction"
                                    if (b != d and mode == "raw")
                                    else "",
                                }
                            )
    # special classes (raw)
    spec = {
        "I>0,G=0": (I_ > 0) & (G <= 0),
        "I>0,H=0": (I_ > 0) & (H <= 0),
        "I=0,H>0": (I_ <= 0) & (H > 0),
        "F=I=0,G>0": (F <= 0) & (I_ <= 0) & (G > 0),
        "G>land(full basis)": G > dry_share + 1e-6,
        "G>0,H=0,F>0": (G > 0) & (H <= 0) & (F > 0),
        "G>0,H=0": (G > 0) & (H <= 0),
        "G>=0.5 cell,H=0": (G >= 0.5) & (H <= 0),
        "G>=0.5 land,H=0": (GL >= 0.5) & (H <= 0),
        "F>0,G=0 (firn-only, no glacier share)": (F > 0) & (G <= 0),
        "F>=1mm,I=0 all domain": (F >= Hn.EPS_PHYS_MM) & (I_ <= 0),
        "E(v53 sheet)>10m,H=0": (E > 10) & (H <= 0),
        "E>10m,H>0": (E > 10) & (H > 0),
        "E=0,H>=10m": (E <= 0) & (H >= 10),
    }
    for name, m in spec.items():
        m = m & land_hex
        rows.append(
            {
                "world": world,
                "table": "special",
                "class": name,
                "eps_mode": "raw",
                "n_hex": int(m.sum()),
                "land_km2": float(land_km2[m].sum()),
                "G_area_km2": float((G * Ah)[m].sum()),
                "F_mass_kg": float(F_kg[m].sum()),
                "I_mass_kg": float(I_kg[m].sum()),
                "share_global_land": float(land_km2[m].sum() / tot_land),
                "share_polar_land": float(land_km2[m & polar].sum() / max(tot_polar, 1e-9)),
            }
        )
    # conflict causes (G>0, H=0)
    K = land_hex & (G > 0) & (H <= 0)
    cause = np.full(n, "", dtype=object)
    cause[K & (clim_f > 0) & (mass_f <= 0)] = "climate_cover_only"
    cause[K & (clim_f <= 0) & (mass_f > 0)] = "firn_mass_cover_only"
    cause[K & (clim_f > 0) & (mass_f > 0) & (clim_f >= mass_f)] = "both_climate_dominant"
    cause[K & (clim_f > 0) & (mass_f > 0) & (clim_f < mass_f)] = "both_firn_mass_dominant"
    cause[K & (clim_f <= 0) & (mass_f <= 0)] = "unexplained"
    for name in (
        "climate_cover_only",
        "firn_mass_cover_only",
        "both_climate_dominant",
        "both_firn_mass_dominant",
        "unexplained",
    ):
        for sub, mm in (("all", K), ("G>=0.5", K & (G >= 0.5))):
            m = mm & (cause == name)
            rows.append(
                {
                    "world": world,
                    "table": "conflict_cause",
                    "class": name,
                    "G_bin": sub,
                    "n_hex": int(m.sum()),
                    "land_km2": float(land_km2[m].sum()),
                    "G_area_km2": float((G * Ah)[m].sum()),
                    "F_mass_kg": float(F_kg[m].sum()),
                    "seeded_by_v53_or_paleo": int((m & (seed > 0)).sum()),
                    "v53_sheet_gt10m": int((m & (E > 10)).sum()),
                    "retreat_removed_ice": int((m & (retreat_h > 0)).sum()),
                }
            )
    # strata of the conflict
    strata = {
        "hemisphere": np.where(lat >= 0, "N", "S"),
        "abs_lat": np.select(
            [np.abs(lat) < 50, np.abs(lat) < 60, np.abs(lat) < 70, np.abs(lat) < 80],
            ["<50", "50-60", "60-70", "70-80"],
            "80-90",
        ),
        "elev_m": np.select(
            [z < 500, z < 1500, z < 2500, z < 4000],
            ["<500", "500-1500", "1500-2500", "2500-4000"],
            ">=4000",
        ),
        "t_warmest_c": np.select(
            [twarm < -5, twarm < 0, twarm < 5, twarm < 10],
            ["<-5", "-5..0", "0..5", "5..10"],
            ">=10",
        ),
        "precip_mm": np.select(
            [p_year < 100, p_year < 250, p_year < 500, p_year < 1000],
            ["<100", "100-250", "250-500", "500-1000"],
            ">=1000",
        ),
        "snowfall_mm": np.select(
            [snowfall_h < 50, snowfall_h < 150, snowfall_h < 400],
            ["<50", "50-150", "150-400"],
            ">=400",
        ),
        "regime": np.where(s["marine_infl"] > 0.5, "marine", "continental"),
        "relief": np.where(s["mountain"], "mountain_system", "non_mountain"),
    }
    for sname, lab in strata.items():
        for val in sorted(set(lab[land_hex])):
            st = land_hex & (lab == val)
            for kname, km in (("G>0,H=0", K), ("G>=0.5,H=0", K & (G >= 0.5))):
                m = st & km
                rows.append(
                    {
                        "world": world,
                        "table": "strata",
                        "class": kname,
                        "stratum": sname,
                        "value": val,
                        "n_hex": int(m.sum()),
                        "land_km2": float(land_km2[m].sum()),
                        "G_area_km2": float((G * Ah)[m].sum()),
                        "stratum_land_km2": float(land_km2[st].sum()),
                        "share_of_stratum_land": float(
                            land_km2[m].sum() / max(land_km2[st].sum(), 1e-9)
                        ),
                    }
                )
    write_csv(f"{out}/{world}_state_counts.csv", rows)

    # quantiles (area-weighted by land)
    qrows = []
    fields = {
        "F_swe_mm": F,
        "I_swe_mm": I_,
        "firn_density_kg_m3": dens_h,
        "firn_age_mass_w_yr": hx["firn_age_mass_w"],
        "H_m": H,
        "G_cell": G,
        "land_km2": land_km2,
        "snowfall_mm_yr": snowfall_h,
        "melt_mm_yr": melt_h,
        "sublimation_mm_yr": sub_h,
        "smb_last_year_mm": smb_h,
        "closeoff_age_yr": t_c_h,
        "closeoff_over_spinup": t_c_h / cp.spinup_years,
        "to_ice_total_mm": to_ice_h,
        "t_mean_c": tmean,
        "t_warmest_c": twarm,
    }
    fF, fI, fG, fH = modes["raw"]
    for a in (1, 0):
        for b in (1, 0):
            for cc in (1, 0):
                for d in (1, 0):
                    m = land_hex & (fF == a) & (fI == b) & (fG == cc) & (fH == d)
                    if not m.any():
                        continue
                    for fname, v in fields.items():
                        q = wq(np.asarray(v, dtype=np.float64)[m], land_km2[m])
                        valid = float(np.isfinite(np.asarray(v, dtype=float)[m]).mean())
                        qrows.append(
                            {
                                "world": world,
                                "F_pos": a,
                                "I_pos": b,
                                "G_pos": cc,
                                "H_pos": d,
                                "field": fname,
                                "n_hex": int(m.sum()),
                                "valid_share": valid,
                                **{f"P{q_}": x for q_, x in zip(Q, q[:-1], strict=True)},
                                "max": q[-1],
                                "actual_spinup_years": cp.spinup_years,
                            }
                        )
    write_csv(f"{out}/{world}_state_quantiles.csv", qrows)

    # -- §5 firn groups (unit level, cold units) ----------------------------------------------
    Fu, Iu = u["firn_swe_mm"], u["ice_swe_mm"]
    A_u = wc * Ah * 1e6
    seed_u = s["seed"][uh_c] > 0
    groups = {
        "closeoff<=spinup & I=0": (t_c_u <= cp.spinup_years) & (Iu <= 0),
        "closeoff>spinup & F>0": (t_c_u > cp.spinup_years) & (Fu > 0),
        "closeoff>spinup & F>0 & I=0": (t_c_u > cp.spinup_years) & (Fu > 0) & (Iu <= 0),
        "F>0 & to_ice>0 & I=0 (converted ice lost)": (Fu > 0) & (to_ice_u > 0) & (Iu <= 0),
        "closeoff/age unknown (NaN)": ~np.isfinite(t_c_u) | ~np.isfinite(u["firn_age_yr"]),
        "F>0 & age < closeoff/2 (no conversion possible yet)": (Fu > 0)
        & (2 * u["firn_age_yr"] <= t_c_u),
        "seeded & I=0 at end": seed_u & (Iu <= 0),
    }
    frows = []
    for name, m in groups.items():
        frows.append(
            {
                "world": world,
                "group": name,
                "units": int(m.sum()),
                "area_km2": float(A_u[m].sum() / 1e6),
                "firn_mass_kg": float((Fu * A_u)[m].sum()),
                "ice_mass_kg": float((Iu * A_u)[m].sum()),
                "examples_unit": ";".join(str(int(i)) for i in np.flatnonzero(m)[:20]),
            }
        )
    # the mean annual temperature below which close-off exceeds the spin-up
    tau_needed = cp.spinup_years / np.log((C.RHO_ICE - C.RHO_SNOW) / (C.RHO_ICE - C.RHO_CLOSE))
    t_star = -np.log(tau_needed / cp.firn_tau_yr) / 0.05
    write_csv(f"{out}/{world}_firn_groups.csv", frows)

    # -- §6 budget of the cold columns, kg ----------------------------------------------------
    # (the same as spinup.py prod at 100 years; repeated here for the single build state)
    # -- conflict hexes ------------------------------------------------------------------------
    ice_old = np.minimum(
        np.clip(np.nan_to_num(s["st_cover_glacier_ice"]) + np.nan_to_num(s["st_cover_firn"]), 0, 1),
        dry_share,
    )
    H_old = np.where(ice_old > 0, H, 0.0)
    old_flag = land_hex & (ice_old > 1e-6) & (H_old <= 0)
    old_ids = None
    if old_csv and os.path.exists(old_csv):
        old_ids = set()
        with open(old_csv, encoding="utf-8") as f:
            for r in csv.DictReader(f):
                g = float(r["grounded_ice_fraction"] or 0)
                h = float(r["ice_thickness_m"] or 0)
                if g > 1e-6 and h <= 0:
                    old_ids.add(int(r["hex_id"]))
    sel = K | old_flag | (land_hex & (I_ > 0) & (G <= 0)) | (land_hex & (E > 10) & (H <= 0))
    crow = []
    for i in np.flatnonzero(sel):
        crow.append(
            {
                "world": world,
                "hex_id": int(i),
                "row": int(i // W),
                "col": int(i % W),
                "lat_deg": round(float(lat[i]), 4),
                "land_fraction": round(float(dry_share[i]), 6),
                "elevation_m": round(float(z[i]), 1),
                "t_mean_c": round(float(tmean[i]), 2),
                "t_warmest_c": round(float(twarm[i]), 2),
                "precip_mm_yr": round(float(p_year[i]), 1),
                "snowfall_mm_yr": round(float(snowfall_h[i]), 2),
                "melt_mm_yr": round(float(melt_h[i]), 2),
                "sublimation_mm_yr": None
                if not np.isfinite(sub_h[i])
                else round(float(sub_h[i]), 2),
                "smb_last_year_mm": round(float(smb_h[i]), 2),
                "F_swe_mm": round(float(F[i]), 3),
                "I_swe_mm": round(float(I_[i]), 3),
                "firn_age_mass_w_yr": None
                if not np.isfinite(hx["firn_age_mass_w"][i])
                else round(float(hx["firn_age_mass_w"][i]), 2),
                "firn_density_kg_m3": None
                if not np.isfinite(dens_h[i])
                else round(float(dens_h[i]), 1),
                "closeoff_age_yr": None if not np.isfinite(t_c_h[i]) else round(float(t_c_h[i]), 1),
                "closeoff_over_spinup": None
                if not np.isfinite(t_c_h[i])
                else round(float(t_c_h[i] / cp.spinup_years), 3),
                "to_ice_total_mm": round(float(np.nan_to_num(to_ice_h[i])), 3),
                "G_cell": float(G[i]),
                "G_land": float(GL[i]),
                "G_climate_land": float(clim_f[i]),
                "G_mass_land": float(mass_f[i]),
                "H_m_raw": float(H[i]),
                "H_firn_equiv_ice_m": round(float(F[i]) / 1000 * Hn.RHO_W / Hn.RHO_ICE, 3),
                "E_v53_sheet_m": float(E[i]),
                "seed_m": float(seed[i]),
                "retreat_removed_mm": round(float(retreat_h[i]), 3),
                "ice_flux_net_mm_yr": round(float(flux_h[i]), 4),
                "ice_form": int(s["st_ice_form"][i]),
                "glacier_state": int(s["st_glacier_state"][i]),
                "dominant_biome": int(s["st_dominant_biome"][i]),
                "cause": cause[i]
                or (
                    "I>0,G=0"
                    if (I_[i] > 0 and G[i] <= 0)
                    else "E>10,H=0"
                    if (E[i] > 10 and H[i] <= 0)
                    else ""
                ),
                "old_audit_flag_reproduced": bool(old_flag[i]),
                "old_audit_csv_flag": None if old_ids is None else (int(i) in old_ids),
            }
        )
    write_csv(f"{out}/{world}_conflict_hexes.csv", crow)

    # -- the five largest connected conflict areas (real hex adjacency) ---------------------
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    nbr = s["nbr"]
    src, dst = [], []
    for k in range(6):
        j = nbr[:, k]
        ok = K & (j >= 0)
        ok[ok] &= K[j[ok]]
        src.append(np.flatnonzero(ok))
        dst.append(j[ok])
    gph = coo_matrix(
        (np.ones(sum(a.size for a in src)), (np.concatenate(src), np.concatenate(dst))),
        shape=(n, n),
    )
    _, lab = connected_components(gph, directed=False)
    comp = []
    for cid in np.unique(lab[K]):
        m = K & (lab == cid)
        comp.append((float((G * Ah)[m].sum()), int(m.sum()), cid, m))
    comp.sort(key=lambda t: -t[0])
    top5 = []
    for area, cnt, _cid, m in comp[:5]:
        ids = np.flatnonzero(m)
        top5.append(
            {
                "G_area_km2": round(area, 1),
                "n_hex": cnt,
                "lat_range": [round(float(lat[m].min()), 2), round(float(lat[m].max()), 2)],
                "mean_elev_m": round(float(z[m].mean()), 0),
                "F_mass_kg": float(F_kg[m].sum()),
                "causes": {str(k): int((cause[m] == k).sum()) for k in set(cause[m])},
                "hex_ids_first": [int(x) for x in ids[:15]],
            }
        )

    # -- sample traces (§11.2): re-run with a per-year recorder on chosen units --------------
    pick = {}
    rng = np.random.default_rng(12345)

    def take(name, mask_u, k=3):
        idx = np.flatnonzero(mask_u)
        if idx.size:
            pick[name] = rng.choice(idx, size=min(k, idx.size), replace=False)

    K_u = K[uh_c]
    take(
        "pole_conflict",
        K_u & (np.abs(s["u_lat"][c]) >= np.quantile(np.abs(lat[K]), 0.9) if K.any() else K_u),
    )
    take("mountain_conflict", K_u & s["mountain"][uh_c])
    take("small_facet_conflict", K_u & (G[uh_c] < 0.01))
    take("G>=0.5_conflict", K_u & (G[uh_c] >= 0.5))
    take("firn_only_no_glacier", (Fu > 0) & (Iu <= 0) & (G[uh_c] <= 0))
    take("ice_only_no_firn", (Iu > 0) & (Fu <= 0))
    take("melting_ice", (Iu > 0) & (u["annual_melt_mm"] > 100))
    take("old_seeded_ice", seed_u & (Iu > 0) & (Fu > 0))
    take("seeded_retreated", seed_u & (u["ice_retreat_mm"] > 0))
    take("conversion_active", to_ice_last > 0)
    sample = np.concatenate(list(pick.values())) if pick else np.zeros(0, dtype=int)
    names = [n_ for n_, v in pick.items() for _ in v]
    with Hn.instrument(sample_units=sample, record_years=False) as rec2:
        Hn.run(s, meta)
    trows = []
    for yr, rr in enumerate(rec2["to_ice_sample"], start=1):
        for j, ui in enumerate(sample):
            trows.append(
                {
                    "world": world,
                    "category": names[j],
                    "cold_unit": int(ui),
                    "hex_id": int(uh_c[ui]),
                    "year": yr,
                    "firn_plus_new_snow_mm": round(float(rr["firn_in"][j]), 4),
                    "to_ice_mm": round(float(rr["to_ice"][j]), 4),
                    "firn_after_mm": round(float(rr["firn"][j]), 4),
                    "firn_mean_age_yr": round(float(rr["age"][j]), 3),
                    "ice_mm": round(float(rr["ice"][j]), 3),
                    "closeoff_age_yr": round(float(t_c_u[ui]), 2),
                    "unit_t_mean_c": round(float(t_mean_u[ui]), 2),
                    "unit_snowfall_mm_yr": round(float(u["annual_snowfall_mm"][ui]), 2),
                }
            )
    write_csv(f"{out}/{world}_sample_traces.csv", trows)

    summ = {
        "world": world,
        "spinup_runtime_s": round(sec, 2),
        "land_km2": float(tot_land),
        "polar_land_km2_abs_lat_ge_60": float(tot_polar),
        "conflict_G_pos_H0": {
            "n_hex": int(K.sum()),
            "G_area_km2": float((G * Ah)[K].sum()),
            "land_km2": float(land_km2[K].sum()),
            "share_global_land": float(land_km2[K].sum() / tot_land),
            "share_polar_land": float(land_km2[K & polar].sum() / max(tot_polar, 1e-9)),
        },
        "conflict_G_ge05_cell_H0": int((K & (G >= 0.5)).sum()),
        "conflict_G_ge05_land_H0": int((K & (GL >= 0.5)).sum()),
        "old_audit_rule_reproduced": int(old_flag.sum()),
        "old_audit_csv_count": None if old_ids is None else len(old_ids),
        "old_audit_csv_vs_reproduced_symdiff": None
        if old_ids is None
        else len(old_ids ^ set(np.flatnonzero(old_flag).tolist())),
        "old_vs_G_conflict": {
            "in_old_not_G": int((old_flag & ~K).sum()),
            "in_G_not_old": int((K & ~old_flag).sum()),
        },
        "firn_share_among_conflict_hexes": float((F[K] > 0).mean()) if K.any() else None,
        "firn_median_mm_conflict_hexes_cold_basis": float(np.median(F[K])) if K.any() else None,
        "firn_median_mm_conflict_hexes_full_basis": float(np.median(hx["firn_swe_mm_full"][K]))
        if K.any()
        else None,
        "firn_median_mm_conflict_with_firn_cold_basis": float(np.median(F[K & (F > 0)]))
        if (K & (F > 0)).any()
        else None,
        "G_median_conflict": float(np.median(G[K])) if K.any() else None,
        "firn_hexes_without_glacier_share_full_domain": int((land_hex & (F > 0) & (G <= 0)).sum()),
        "firn_hexes_full_domain": int((land_hex & (F > 0)).sum()),
        "closeoff_threshold_t_mean_c": float(t_star),
        "closeoff_age_at": {
            str(t): float(C.close_off_age(t, cp.firn_tau_yr))
            for t in (-5, -10, -15, -20, -25, -30, -40, -50, -60)
        },
        "top5_conflict_areas": top5,
        "sample_units": {k: [int(x) for x in v] for k, v in pick.items()},
        "earth_sheet": {
            "E_gt10_hexes": int((land_hex & (E > 10)).sum()),
            "H_ge10_hexes": int((land_hex & (H >= 10)).sum()),
            "E_gt10_and_H0": int((land_hex & (E > 10) & (H <= 0)).sum()),
            "E_volume_km3": float((E * Ah * 1e6)[land_hex].sum() / 1e9),
            "H_volume_km3_cold_basis": float((H * cw * Ah * 1e6)[land_hex].sum() / 1e9),
        },
        "firn_groups": frows,
    }
    with open(f"{out}/{world}_census.json", "w", encoding="utf-8") as f:
        json.dump(summ, f, ensure_ascii=False, indent=1, default=float)
    print(
        json.dumps(
            {
                k: summ[k]
                for k in (
                    "conflict_G_pos_H0",
                    "conflict_G_ge05_cell_H0",
                    "old_audit_rule_reproduced",
                    "old_audit_csv_count",
                    "old_audit_csv_vs_reproduced_symdiff",
                    "old_vs_G_conflict",
                    "earth_sheet",
                    "closeoff_threshold_t_mean_c",
                )
            },
            indent=1,
        )
    )


if __name__ == "__main__":
    main(sys.argv)
