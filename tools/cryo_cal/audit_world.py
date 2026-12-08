"""CRYO-CAL-02: audit of one generated classic world (read-only; production code untouched).

Usage: python tools/cryo_cal/audit_world.py WORLD PROJECT.pkl OUT_DIR
Writes OUT_DIR/<world>/: world_metrics.json, mass_budget.csv, body_catalog.csv,
conditional_coverage.csv, consumer_matrix.csv, water_handoff.csv, anomalous_cells.csv,
polar_subbiomes.csv, polar_geothermal_off.json (CAL37), cell_stack.csv (CAL38, if a cell is
given), snapshot_manifest.json, fields.npz and the four maps.
"""

from __future__ import annotations

import csv
import hashlib
import json
import sys
import time
from collections import Counter
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bench as B  # noqa: E402

from hexworld.cryo import stage as CS  # noqa: E402
from hexworld.cryo import views as V  # noqa: E402
from hexworld.cryo.smb import RHO_ICE  # noqa: E402

YR = 365.25 * 86400.0


def wcsv(path, rows):
    if not rows:
        Path(path).write_text("", encoding="utf-8")
        return
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def flat(a):
    return np.asarray(a).ravel()


def main(world, pkl, out_dir, stack_cell=None):
    t0 = time.perf_counter()
    out = Path(out_dir) / world
    out.mkdir(parents=True, exist_ok=True)
    sn = B.Snapshot(pkl)
    p, cr, st = sn.project, sn.cr, sn.published
    n = cr.n
    A = cr.A
    E = p.earth.layers
    summ = sn.summary
    diag = {}
    # one 1e-6-yr step for the instantaneous diagnostics (SMB, divergence, calving) of the
    # published state; the state itself is not changed
    tmp = st.copy()
    cr.advance(tmp, 1e-6, None, diag)
    v = V.derive(cr, st, diag)
    f = v["body_fraction_cell"]
    Hb = v["body_thickness_on_body_m"]
    hcell = v["land_ice_thickness_m"]
    pot = v["accumulation_potential_fraction"]
    land = cr.land
    hy = p.hydro.layers
    z_full = flat(hy["elevation_m"]).astype(float) - float(p.hydro.sea_level_m or 0.0)
    lat = flat(hy["latitude_deg"]).astype(float)
    t_ann = cr.f.t_m.mean(axis=0)
    p_ann = cr.f.p_m.sum(axis=0)
    lake = flat(hy["lake_id"]) >= 0 if "lake_id" in hy else np.zeros(n, bool)
    A_land = A * land
    led = summ.get("ledger", {})
    # -- bodies -----------------------------------------------------------------------------
    ids = v["ice_id"]
    form = v["ice_form"]
    g = cr.g
    edge_cells = np.zeros(n, bool)
    W, Hh = p.layout.width, p.layout.height
    rr, cc = np.divmod(np.arange(n), W)
    edge_cells[(rr == 0) | (rr == Hh - 1) | (cc == 0) | (cc == W - 1)] = True
    coast = np.zeros(n, bool)
    coast[g.i[cr.ocean[g.j]]] = True
    coast[g.j[cr.ocean[g.i]]] = True
    calv = diag.get("calving_sea_kg_yr", np.zeros(n))
    # calving is booked at the receiver (ocean cell): attribute it to the adjacent body
    calv_body = np.zeros(n)
    for a, b in ((g.i, g.j), (g.j, g.i)):
        m = cr.ocean[a] & (ids[b] >= 0) & (calv[a] > 0)
        np.add.at(calv_body, ids[b][m], calv[a][m] / 6.0)
    acc = v["firn_on_glacier_fraction_cell"]
    smb_b = diag.get("smb_body_kg_yr", np.zeros(n))
    cat = []
    for b in v["bodies"]:
        m = ids == b["id"]
        ab = f[m] * A[m]
        cat.append(
            dict(
                body_id=b["id"],
                form=b["form"],
                detectable=b["detectable"],
                cells=b["cells"],
                area_km2=round(b["area_km2"], 2),
                mass_kg=b["mass_kg"],
                volume_km3=float(st.ice_kg[m].sum() / RHO_ICE / 1e9),
                H_mean_on_body_m=float((ab * Hb[m]).sum() / max(ab.sum(), 1e-30)),
                H_max_m=float(Hb[m].max()),
                cells_f_ge_0_5=int((f[m] >= 0.5).sum()),
                area_f_lt_0_5_km2=float((ab * (f[m] < 0.5)).sum() / 1e6),
                lat_min=float(lat[m].min()),
                lat_max=float(lat[m].max()),
                bed_mean_m=float(z_full[m].mean()),
                surface_max_m=float(np.nanmax(v["ice_surface_elevation_m"][m])),
                AAR=float((acc[m] * A[m]).sum() / max(ab.sum(), 1e-30)),
                smb_body_kg_yr=float(smb_b[m].sum()),
                calving_kg_yr=float(calv_body[b["id"]]),
                touches_ocean=bool((coast & m).any()),
                touches_window_edge=bool((edge_cells & m).any()),
                over_lake_cells=int((lake & m).sum()),
                mean_T_c=float(t_ann[m].mean()),
                mean_P_mm=float(p_ann[m].mean()),
            )
        )
    wcsv(out / "body_catalog.csv", cat)
    # -- conditional coverage ----------------------------------------------------------------
    cond = []

    def bins(name, x, edges):
        for lo, hi in zip(edges[:-1], edges[1:], strict=True):
            m = land & (x >= lo) & (x < hi)
            if not m.any():
                continue
            al = A_land[m].sum()
            cond.append(
                dict(
                    variable=name,
                    lo=lo,
                    hi=hi,
                    land_cells=int(m.sum()),
                    land_km2=float(al / 1e6),
                    body_share=float((f[m] * A[m]).sum() / al),
                    potential_share=float((pot[m] * A[m]).sum() / al),
                    cells_with_body=int((f[m] > 0).sum()),
                    cells_potential_no_body=int(((pot[m] > 0) & (f[m] <= 0)).sum()),
                    cells_body_no_potential=int(((pot[m] <= 0) & (f[m] > 0)).sum()),
                    sheet_share_of_body=float(
                        (f[m] * A[m] * (form[m] == 3)).sum() / max((f[m] * A[m]).sum(), 1e-30)
                    ),
                    standalone_firn_share=float(
                        (v["standalone_firn_fraction_cell"][m] * A[m]).sum() / al
                    ),
                    perennial_snow_share=float(
                        (v["perennial_snow_fraction_cell"][m] * A[m]).sum() / al
                    ),
                )
            )

    bins("abs_lat_deg", np.abs(lat), np.arange(0, 100, 10.0))
    bins("bed_m", z_full, np.array([-1e4, 0, 500, 1000, 1500, 2000, 3000, 4000, 9e3]))
    bins("T_ann_c", t_ann, np.array([-60, -25, -15, -10, -5, -2, 0, 2, 5, 10, 40.0]))
    bins("P_ann_mm", p_ann, np.array([0, 150, 300, 600, 1000, 2000, 5000, 1e5]))
    bins("sigma_m", cr.sigma, np.array([0, 50, 100, 200, 400, 800, 1e5]))
    # mountains outside the sheets: high relief cells not in a sheet body
    mtn = land & (z_full > 1500) & (cr.sigma > 150)
    no_sheet = mtn & (form != 3)
    cond.append(
        dict(
            variable="mountains_outside_sheets",
            lo="z>1500,sigma>150",
            hi="form!=sheet",
            land_cells=int(no_sheet.sum()),
            land_km2=float(A_land[no_sheet].sum() / 1e6),
            body_share=float((f * A)[no_sheet].sum() / max(A_land[no_sheet].sum(), 1e-30)),
            potential_share=float((pot * A)[no_sheet].sum() / max(A_land[no_sheet].sum(), 1e-30)),
            cells_with_body=int((no_sheet & (f > 0)).sum()),
            cells_potential_no_body=int((no_sheet & (pot > 0) & (f <= 0)).sum()),
        )
    )
    wcsv(out / "conditional_coverage.csv", cond)
    # -- consumers: what each threshold sees ----------------------------------------------------
    gview = np.nan_to_num(flat(CS.grounded_ice_view(E)))
    seen10 = gview > 10.0
    seen1 = gview > 1.0
    seen0 = gview > 0
    has = f > 0
    body_area = float((f * A).sum())
    cons = []
    for name, mask, used_by in (
        ("grounded_ice_view>0 (f>=0.5)", seen0, "minerals, v54 soils/geomorph input"),
        ("grounded_ice_view>1 m", seen1, "v54 glacier hydrology (hs.initial_state), v51"),
        (
            "grounded_ice_view>10 m",
            seen10,
            "v53 ice cover code 5, subglacial lakes, frozen sand, lake ice mask, ice_hexes",
        ),
        ("cryo_body_fraction_cell>0", has, "v50 cover (body share), biomes ice_id, forms"),
        (
            "land_ice_thickness_m>0 (cell mean)",
            hcell > 0,
            "isostasy, sea-level equivalent, shelves, land_surface_with_ice",
        ),
    ):
        cons.append(
            dict(
                view=name,
                consumers=used_by,
                cells=int(mask.sum()),
                body_area_seen_km2=float((f * A)[mask].sum() / 1e6),
                body_area_seen_share=float((f * A)[mask].sum() / max(body_area, 1e-30)),
                ice_mass_seen_share=float(st.ice_kg[mask].sum() / max(st.ice_kg.sum(), 1.0)),
                body_cells_missed=int((has & ~mask).sum()),
                bodies_entirely_missed=int(
                    sum(1 for b in v["bodies"] if not (mask & (ids == b["id"])).any())
                ),
            )
        )
    wcsv(out / "consumer_matrix.csv", cons)
    # -- water handoff -------------------------------------------------------------------------
    yrs = max(float(summ.get("years", 1.0)), 1.0)
    wh = []
    for term, dest in (
        ("snowfall_kg", "input from the climate precipitation (solid share)"),
        ("snow_melt_kg", "runoff of seasonal snow / firn surface -> rivers, lakes"),
        ("firn_melt_kg", "runoff -> rivers, lakes"),
        ("ice_melt_kg", "glacier runoff -> rivers, lakes (subglacial routing absent)"),
        ("snow_sublimation_kg", "atmosphere (vapour; no moisture feedback)"),
        ("firn_sublimation_kg", "atmosphere"),
        ("ice_sublimation_kg", "atmosphere"),
        ("calving_sea_kg", "ocean (icebergs; no freshwater flux to the ocean model)"),
        ("calving_lake_kg", "lakes (not used: lakes are land in the kernel)"),
        ("clamp_source_kg", "numerical source (donor limiting)"),
        ("dust_removed_kg", "numerical sink (dust ice removed)"),
    ):
        kg = float(led.get(term, 0.0))
        wh.append(
            dict(
                term=term,
                spinup_total_kg=kg,
                mean_kg_yr=kg / yrs,
                mean_m3_s_water=kg / yrs / 1000.0 / YR,
                destination=dest,
                hydrology_consumer="none (CRYO-FIX-01 §11 water coupling missing)",
                handoff_status="NOT_COUPLED" if "kg" in term and "clamp" not in term else "n/a",
            )
        )
    # instantaneous at the published state
    for key in ("smb_kg_yr", "calving_sea_kg_yr", "body_melt_kg_yr", "body_sublimation_kg_yr"):
        if key in diag:
            x = float(np.asarray(diag[key]).sum())
            wh.append(
                dict(
                    term=f"published_state:{key}",
                    mean_kg_yr=x,
                    mean_m3_s_water=x / 1000.0 / YR,
                    destination="instantaneous rate of the published state",
                    hydrology_consumer="none",
                    handoff_status="NOT_COUPLED",
                )
            )
    hyd_q = None
    for k in ("discharge_m3s", "river_discharge_m3s", "flow_accum_m3s"):
        if k in hy:
            hyd_q = float(np.nansum(flat(hy[k]) * cr.ocean))  # outlets into the sea
            break
    wh.append(
        dict(
            term="hydrology_outlet_discharge_m3s_reference",
            mean_m3_s_water=hyd_q,
            destination="for scale: the river discharge into the sea (hydrology)",
            hydrology_consumer="",
            handoff_status="reference",
        )
    )
    wcsv(out / "water_handoff.csv", wh)
    # -- mass budget ---------------------------------------------------------------------------
    wcsv(
        out / "mass_budget.csv",
        [
            dict(
                term=k,
                kg=x,
                share_of_snowfall=(x / led["snowfall_kg"]) if led.get("snowfall_kg") else None,
            )
            for k, x in led.items()
        ],
    )
    # -- anomalous cells ----------------------------------------------------------------------
    an = []

    def flag(kind, mask, note):
        for c in np.flatnonzero(mask)[:200]:
            an.append(
                dict(
                    kind=kind,
                    cell=int(c),
                    row=int(c // W),
                    col=int(c % W),
                    lat=float(lat[c]),
                    bed_m=float(z_full[c]),
                    f=float(f[c]),
                    H_body_m=float(Hb[c]),
                    ice_kg=float(st.ice_kg[c]),
                    firn_kg=float(v["firn_mass_kg"][c]),
                    potential=float(pot[c]),
                    bare_balance_mm=float(v["bare_balance_mm_yr"][c]),
                    note=note,
                )
            )
        return int(mask.sum())

    fm_free = (v["standalone_firn_kg"] > 0) & (
        v["standalone_firn_fraction_cell"] + v["perennial_snow_fraction_cell"] <= 0
    )
    counts = {
        "body_without_mass": flag("body_without_mass", has & (st.ice_kg <= 0), "D-check"),
        "mass_without_body": flag("mass_without_body", (st.ice_kg > 0) & ~has, "D-check"),
        "body_invisible_to_f>=0.5_consumers": flag(
            "body_f_lt_0_5", has & (f < 0.5) & (Hb > 100), "body >100 m thick unseen by masks"
        ),
        "standalone_firn_mass_without_area": int(fm_free.sum()),
        "body_on_lake_cell": flag("body_on_lake", has & lake, "lake = land in the kernel"),
        "H_body_gt_4500m": flag("H_gt_4500", Hb > 4500, "thickness outlier"),
        "body_with_bed_below_sea": flag("marine_bed", has & (z_full < 0), "no flotation"),
        "potential_ge_0_5_no_body": int((land & (pot >= 0.5) & ~has).sum()),
        "body_on_window_edge": int((has & edge_cells).sum()),
    }
    flag("standalone_firn_without_area", fm_free & (v["standalone_firn_kg"] > 1e9), "K04")
    wcsv(out / "anomalous_cells.csv", an)
    # -- polar classification and geothermal-off counterfactual (CAL37) ------------------------
    polar_rows, geo = polar_study(p)
    wcsv(out / "polar_subbiomes.csv", polar_rows)
    json.dump(geo, open(out / "polar_geothermal_off.json", "w"), indent=1)
    # -- metrics ------------------------------------------------------------------------------
    fc = Counter(b["form"] for b in v["bodies"])
    fa = Counter()
    for b in v["bodies"]:
        fa[b["form"]] += b["area_km2"]
    sc = Counter(V.STATE_CLASSES[int(k)] for k in v["state_class"][land])
    wm = dict(
        world=world,
        layout=[W, Hh, p.layout.spacing_km],
        owner=sn.owner,
        status=summ.get("status"),
        years=summ.get("years"),
        windows=summ.get("windows"),
        kernel_runtime_s=summ.get("runtime_s"),
        revision=summ.get("revision"),
        input_hash=sn.input_hash(),
        relative_residual=led.get("relative_residual"),
        land_km2=float(A_land.sum() / 1e6),
        body_area_km2=body_area / 1e6,
        body_share_of_land=body_area / float(A_land.sum()),
        potential_area_km2=float((pot * A).sum() / 1e6),
        ice_mass_kg=float(st.ice_kg.sum()),
        firn_mass_kg=float(st.firn_kg.sum()),
        standalone_firn_kg=float(v["standalone_firn_kg"].sum()),
        standalone_firn_kg_without_area=float(v["standalone_firn_kg"][fm_free].sum()),
        standalone_firn_area_km2=float((v["standalone_firn_fraction_cell"] * A).sum() / 1e6),
        perennial_snow_area_km2=float((v["perennial_snow_fraction_cell"] * A).sum() / 1e6),
        bodies=len(v["bodies"]),
        detectable_bodies=sum(1 for b in v["bodies"] if b["detectable"]),
        bodies_by_form=dict(fc),
        area_by_form_km2={k: round(x, 1) for k, x in fa.items()},
        state_counts_land=dict(sc),
        H_body_max_m=float(Hb.max()),
        sea_level_equivalent_m=(p.earth.summary or {}).get("ice", {}).get("sea_level_equivalent_m"),
        calving_kg_yr=float(np.asarray(calv).sum()),
        anomalies=counts,
        polar_geothermal_off=geo.get("summary"),
        biomes_valid=p.biomes.validation.get("ok"),
        audit_runtime_s=None,
    )
    # -- cell stack (CAL38) -------------------------------------------------------------------
    if stack_cell is not None:
        c = int(stack_cell)
        rows = []
        for name, src in (("hydro", hy), ("earth", E), ("biomes", p.biomes.layers)):
            for k, a in src.items():
                a = np.asarray(a)
                if a.ndim >= 1 and a.size >= n and a.shape[-2:] == (Hh, W):
                    val = a.reshape(-1, n)[:, c] if a.ndim > 2 else a.ravel()[c]
                    if any(
                        s in k
                        for s in (
                            "ice",
                            "cryo",
                            "lake",
                            "glac",
                            "firn",
                            "snow",
                            "elevation",
                            "ocean",
                            "cover",
                            "biome",
                        )
                    ):
                        rows.append(
                            dict(
                                stage=name,
                                layer=k,
                                value=json.dumps(np.asarray(val).tolist(), default=float)[:200],
                            )
                        )
        volc = getattr(p, "volcanism", None)
        if volc is not None:
            for k, a in volc.layers.items():
                a = np.asarray(a)
                if a.size == n and ("lake" in k or "ice" in k or "glac" in k):
                    rows.append(dict(stage="volcanism", layer=k, value=float(a.ravel()[c])))
        wcsv(out / f"cell_stack_{c}.csv", rows)
    # -- fields and maps -----------------------------------------------------------------------
    keep = (
        "body_fraction_cell",
        "body_thickness_on_body_m",
        "dense_ice_thickness_on_body_m",
        "ice_equivalent_thickness_on_body_m",
        "land_ice_thickness_m",
        "ice_surface_elevation_m",
        "bed_under_body_m",
        "accumulation_potential_fraction",
        "standalone_firn_fraction_cell",
        "perennial_snow_fraction_cell",
        "firn_on_glacier_fraction_cell",
        "bare_balance_mm_yr",
        "body_smb_mm_yr",
        "state_class",
        "ice_form",
        "ice_id",
        "firn_mass_kg",
        "standalone_firn_kg",
        "ice_mass_kg",
    )
    fields = {k: np.asarray(v[k]).reshape(Hh, W).astype(np.float32) for k in keep if k in v}
    fields["calving_sea_kg_yr"] = np.asarray(calv).reshape(Hh, W).astype(np.float32)
    fields["velocity_m_yr"] = np.asarray(E["ice_velocity_m_yr"], np.float32).reshape(Hh, W)
    fields["grounded_ice_view_m"] = gview.reshape(Hh, W).astype(np.float32)
    np.savez_compressed(out / "fields.npz", **fields)
    man = dict(
        world=world,
        pickle=str(pkl),
        owner=sn.owner,
        revision=summ.get("revision"),
        input_hash=sn.input_hash(),
        status=summ.get("status"),
        years=summ.get("years"),
        config=json.loads(json.dumps(_asdict(p.config), default=str)),
        fields={
            k: [list(a.shape), str(a.dtype), hashlib.sha256(a.tobytes()).hexdigest()[:16]]
            for k, a in fields.items()
        },
    )
    json.dump(man, open(out / "snapshot_manifest.json", "w"), indent=1, default=str)
    maps(out, world, fields, z_full.reshape(Hh, W), land.reshape(Hh, W), p)
    wm["audit_runtime_s"] = round(time.perf_counter() - t0, 1)
    json.dump(wm, open(out / "world_metrics.json", "w"), indent=1, default=float)
    print(
        json.dumps(
            {k: wm[k] for k in ("world", "status", "body_area_km2", "bodies", "anomalies")},
            default=float,
        )
    )


def _asdict(c):
    from dataclasses import asdict

    return asdict(c)


def polar_study(p):
    """Polar surface types as published and with the geothermal heat zeroed on the same
    inputs (CAL37: no polar class may depend on a heat flow that is absent)."""
    from hexworld.subbiomes import classify as SC

    c = SC.gather(p)
    c["_nb"] = SC.neighbours(p.layout.width, p.layout.height)
    r0 = SC.classify_inputs(c)
    c2 = dict(c)
    for k in list(c2):
        if "geotherm" in k and isinstance(c2[k], np.ndarray):
            c2[k] = np.zeros_like(c2[k])
    r1 = SC.classify_inputs(c2)
    rows = []
    names = ["none"] + [r["id"] for r in r0["rows"]]
    area = r0["area_u"]
    realm_names = {v_: k for k, v_ in SC.REALM_CODE.items()}
    for code in np.unique(r0["surface"]):
        m = r0["surface"] == code
        for rc in np.unique(r0["realm"][m]):
            mm = m & (r0["realm"] == rc)
            rows.append(
                dict(
                    surface=names[int(code)],
                    realm=realm_names.get(int(rc), rc),
                    units=int(mm.sum()),
                    area_km2=float(area[mm].sum() / 1e6),
                )
            )
    rows.sort(key=lambda r: -r["area_km2"])
    changed = r0["surface"] != r1["surface"]
    trans = Counter(
        (names[int(a)], names[int(b)])
        for a, b in zip(r0["surface"][changed], r1["surface"][changed], strict=True)
    )
    geo = dict(
        summary=dict(
            geothermal_keys_zeroed=[k for k in c if "geotherm" in k],
            units=int(r0["surface"].size),
            units_changed=int(changed.sum()),
            area_changed_km2=float(area[changed].sum() / 1e6),
            realm_changed=int((r0["realm"] != r1["realm"]).sum()),
        ),
        transitions=[dict(before=a, after=b, units=k) for (a, b), k in trans.most_common(30)],
    )
    return rows, geo


def maps(out, world, F, bed, land, p):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def m(a):
        return np.where(land, a, np.nan)

    f = F["body_fraction_cell"]
    sets = {
        "thickness_and_surface": [
            (
                np.where(f > 0, F["body_thickness_on_body_m"], np.nan),
                "H on body (m)",
                "Blues",
                0,
                4000,
            ),
            (m(F["land_ice_thickness_m"]), "cell-mean dense ice (m) = load", "Blues", 0, 3000),
            (
                np.where(f > 0, F["ice_surface_elevation_m"], np.nan),
                "ice surface (m)",
                "terrain",
                0,
                5000,
            ),
            (m(bed), "bed (m a.s.l.)", "gist_earth", -500, 4000),
        ],
        "coverage_and_potential": [
            (m(f), "actual body fraction", "Blues", 0, 1),
            (m(F["accumulation_potential_fraction"]), "accumulation potential", "Purples", 0, 1),
            (
                m(F["standalone_firn_fraction_cell"] + F["perennial_snow_fraction_cell"]),
                "standalone firn + perennial snow",
                "Greens",
                0,
                1,
            ),
            (m(F["state_class"]), "state class 0-5", "tab10", 0, 9),
        ],
        "balance_and_flow": [
            (m(F["bare_balance_mm_yr"]), "bare balance (mm/yr)", "RdBu", -3000, 3000),
            (np.where(f > 0, F["body_smb_mm_yr"], np.nan), "body SMB (mm/yr)", "RdBu", -3000, 3000),
            (
                np.where(f > 0, np.log10(np.maximum(F["velocity_m_yr"], 1e-3)), np.nan),
                "log10 speed (m/yr)",
                "viridis",
                -2,
                3,
            ),
            (
                np.where(F["calving_sea_kg_yr"] > 0, np.log10(F["calving_sea_kg_yr"] + 1), np.nan),
                "log10 calving into the sea (kg/yr)",
                "magma",
                8,
                14,
            ),
        ],
    }
    for name, panels in sets.items():
        fig, ax = plt.subplots(2, 2, figsize=(12, 8), dpi=100)
        for a, (im, title, cmap, lo, hi) in zip(ax.ravel(), panels, strict=True):
            h = a.imshow(im, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
            a.set_title(title, fontsize=9)
            a.set_xticks([])
            a.set_yticks([])
            fig.colorbar(h, ax=a, fraction=0.03)
        fig.suptitle(f"{world}: {name}")
        fig.tight_layout()
        fig.savefig(out / f"{world}_{name}.png")
        plt.close(fig)
    # polar subtypes: the published cryo surface type of the hex units, coarse
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5), dpi=100)
    a0 = ax[0].imshow(m(F["ice_form"]), cmap="tab10", vmin=0, vmax=9, interpolation="nearest")
    ax[0].set_title("ice form (0 none, 1 mountain, 2 cap, 3 sheet)", fontsize=9)
    fig.colorbar(a0, ax=ax[0], fraction=0.03)
    sub = None
    for k in ("subbiome_surface", "polar_surface_type", "subbiome_surface_hex"):
        if hasattr(p, "subbiomes") and p.subbiomes is not None and k in p.subbiomes.layers:
            sub = np.asarray(p.subbiomes.layers[k], float).reshape(bed.shape)
            break
    if sub is None:
        sub = np.where(F["state_class"] > 0, F["state_class"], np.nan)
        ttl = "state class (no subbiome hex layer in the project)"
    else:
        ttl = "subbiome surface class of the hex"
    a1 = ax[1].imshow(np.where(land, sub, np.nan), cmap="tab20", interpolation="nearest")
    ax[1].set_title(ttl, fontsize=9)
    fig.colorbar(a1, ax=ax[1], fraction=0.03)
    for a in ax:
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"{world}: polar_subtypes")
    fig.tight_layout()
    fig.savefig(out / f"{world}_polar_subtypes.png")
    plt.close(fig)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] if len(sys.argv) > 4 else None)
