"""CRYO-AUDIT-01 §10-§11: offline counterfactual tables A/B/C and the 2x4 map panels.

Analytic only: production fields are never written. A recomputes the production
``facet_cover`` with the dense ice alone as its mass input (the climate part is unchanged:
it does not read the reservoirs). B adds the firn to the body thickness with scenario
densities. C sorts the hexes into candidate body classes from the existing fields only.
Usage: python tools/cryo_audit/counterfactual.py SNAP_DIR WORLD OUT_DIR [EXP_DIR]
"""

from __future__ import annotations

import csv
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
import harness as Hn  # noqa: E402


def main(argv):  # noqa: C901 - one report
    snap_dir, world, out = argv[1], argv[2], argv[3]
    exp_dir = argv[4] if len(argv) > 4 else None
    s = Hn.load(f"{snap_dir}/{world}.npz")
    with open(f"{snap_dir}/{world}.meta.json", encoding="utf-8") as f:
        meta = json.load(f)
    n = int(meta["n_hex"])
    Ah = Hn.hex_area_km2(meta)
    res, _ = Hn.run(s, meta)
    u = res.unit
    hx = Hn.hex_state(s, meta, u)
    base = Hn.cover(s, meta, u["ice_swe_mm"], u["firn_swe_mm"], u["firn_density_kg_m3"])
    cfA = Hn.cover(
        s, meta, u["ice_swe_mm"], np.zeros_like(u["firn_swe_mm"]), u["firn_density_kg_m3"]
    )
    land = base["dry_share"] > 0
    F, I_ = hx["firn_swe_mm"], hx["ice_swe_mm"]
    H = res.hex["ice_thickness_m"]
    E = np.asarray(s["earth_land_ice_thickness_m"], dtype=np.float64)
    G = np.nan_to_num(base["cover_glacier_ice"])
    GA = np.nan_to_num(cfA["cover_glacier_ice"])
    clim = np.nan_to_num(base["climate_fraction"]) * base["dry_share"]
    rows = []

    def add(approach, metric, value, unit, note=""):
        rows.append(
            {
                "world": world,
                "approach": approach,
                "metric": metric,
                "value": value,
                "unit": unit,
                "note": note,
            }
        )

    # A
    add("baseline", "G_area_km2", float((G * Ah)[land].sum()), "km2")
    add("baseline", "G_area_on_I0_km2", float((G * Ah)[land & (I_ <= 0)].sum()), "km2")
    add(
        "A",
        "G_area_km2 (mass part from ice only)",
        float((GA * Ah)[land].sum()),
        "km2",
        "counterfactual input change, not a production formula",
    )
    for tol, name in ((0.0, "raw"), (Hn.EPS_PHYS_MM, "1 mm w.e."), (917.0, "1 m of ice")):
        m = land & (I_ <= tol)
        add("A", f"G_area_on_I<= {name}_km2 (baseline G)", float((G * Ah)[m].sum()), "km2")
        add(
            "A",
            f"G_area_on_I<= {name}_km2 (A: ice-only mass part)",
            float((GA * Ah)[m].sum()),
            "km2",
            "remaining part is the climate (facet) cover, independent of the reservoirs",
        )
    m = land & (I_ <= 0) & (F > 0)
    add(
        "A",
        "area that would move to standalone firn (upper bound: baseline G on F>0,I=0)",
        float((G * Ah)[m].sum()),
        "km2",
        "upper bound: the firn geometry is not modelled; the facet snowfield share is a "
        "separate field",
    )
    add(
        "A",
        "of which climate part (stays glacier under A unless the climate part is masked)",
        float((clim * Ah)[m].sum()),
        "km2",
    )
    add(
        "A",
        "unknown: G>0 with F=I=0 (climate part only)",
        float((G * Ah)[land & (F <= 0) & (I_ <= 0) & (G > 0)].sum()),
        "km2",
    )
    add(
        "A",
        "hexes G>0,H=0 under A (ice-only mass part, climate unchanged)",
        int((land & (GA > 0) & (H <= 0)).sum()),
        "hex",
    )
    # B
    dens = np.nan_to_num(u["firn_density_kg_m3"], nan=0.0)
    c = s["cidx"]
    uh = s["u_hex"][c]
    w = s["u_w"][c]
    cw = hx["cold_w"]
    for rho_name, rho in (
        ("model density", None),
        ("400", 400.0),
        ("550", 550.0),
        ("830", 830.0),
        ("ice-equivalent 917", 917.0),
    ):
        r = np.where(dens > 0, dens, 550.0) if rho is None else np.full(c.size, rho)
        hf_u = u["firn_swe_mm"] / r  # m (mm w.e. / kg m-3 = m)
        hf = np.where(
            cw > 0, np.bincount(uh, weights=w * hf_u, minlength=n) / np.maximum(cw, 1e-12), 0.0
        )
        hb = H + hf
        add(
            "B",
            f"H_total median on hexes H=0,F>0 (firn rho {rho_name})",
            float(np.median(hb[land & (H <= 0) & (F > 0)]))
            if (land & (H <= 0) & (F > 0)).any()
            else None,
            "m",
        )
        add(
            "B",
            f"hexes H=0 that get H_total>=1 m (firn rho {rho_name})",
            int((land & (H <= 0) & (hb >= 1.0)).sum()),
            "hex",
        )
        add(
            "B",
            f"hexes H=0 that get H_total>=10 m (firn rho {rho_name})",
            int((land & (H <= 0) & (hb >= 10.0)).sum()),
            "hex",
            "10 m is the build's ice-body threshold in _ice_forms",
        )
    add("B", "firn mass kg (cold units)", float(w @ u["firn_swe_mm"]) * Ah * 1e6, "kg")
    add("B", "ice mass kg (cold units)", float(w @ u["ice_swe_mm"]) * Ah * 1e6, "kg")
    # C (existing fields only)
    bal = hx["annual_balance_mm"]
    flux = hx["ice_flux_net_mm_yr"]
    retreat = hx["ice_retreat_mm"]
    classes = {
        "standalone firn candidate (F>0, I=0, E<=10)": land & (F > 0) & (I_ <= 0) & (E <= 10),
        "v53 sheet deleted by equilibrium retreat (E>10, I=0, retreat>0)": land
        & (E > 10)
        & (I_ <= 0)
        & (retreat > 0),
        "v53 sheet absent in biome ice, no retreat (E>10, I=0, retreat=0)": land
        & (E > 10)
        & (I_ <= 0)
        & (retreat <= 0),
        "glacier with firn (I>0, F>0)": land & (I_ > 0) & (F > 0),
        "glacier without firn (I>0, F=0)": land & (I_ > 0) & (F <= 0),
        "relic / stagnant candidate (I>0, SMB<0, no inflow)": land
        & (I_ > 0)
        & (bal < 0)
        & (flux <= 0),
        "unresolved perennial cover (G>0, F=I=0)": land & (G > 0) & (F <= 0) & (I_ <= 0),
    }
    for k, m in classes.items():
        add("C", k + " hexes", int(m.sum()), "hex")
        add("C", k + " G area", float((G * Ah)[m].sum()), "km2")
    # comparison with the spin-up experiments
    if exp_dir:
        for v in ("prod", "cold_start", "no_retreat", "no_flow"):
            for p in sorted(os.listdir(exp_dir)):
                if p.startswith(f"{world}_") and p.endswith(".csv") and v in p:
                    with open(f"{exp_dir}/{p}", encoding="utf-8") as f:
                        for r in csv.DictReader(f):
                            if r["variant"] != v or not r.get("conflict_G_pos_H0"):
                                continue
                            add(
                                f"S7_{v}",
                                f"conflict G>0,H=0 at {r['years']} yr",
                                int(r["conflict_G_pos_H0"]),
                                "hex",
                            )
                            add(
                                f"S7_{v}",
                                f"conflict G>=0.5,H=0 at {r['years']} yr",
                                int(r["conflict_G_ge05_H0"]),
                                "hex",
                            )
    with open(f"{out}/{world}_counterfactuals.csv", "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

    # -- maps -----------------------------------------------------------------------------------
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap, LogNorm

    from hexworld.biomes.registry import BIOME_RGB

    hgt, wid = int(meta["height"]), int(meta["width"])
    grid = lambda a: np.asarray(a, dtype=float).reshape(hgt, wid)  # noqa: E731
    ocean = ~land
    rgb = BIOME_RGB[s["st_dominant_biome"].astype(int)].reshape(hgt, wid, 3) / 255.0
    K = np.zeros(n)
    K[land & (G > 0) & (H <= 0) & (F > 0)] = 1
    K[land & (G > 0) & (H <= 0) & (F <= 0)] = 2
    K[land & (E > 10) & (H <= 0) & (G <= 0)] = 3
    K[land & (E > 10) & (H <= 0) & (G > 0)] = 4
    K[land & (H > 0) & (G <= 0)] = 5
    ratio = np.full(n, np.nan)
    t_c = np.full(n, np.nan)
    from hexworld.biomes.cryosphere import close_off_age

    tmean = s["t_hex"].mean(axis=0)
    t_c = close_off_age(tmean)
    ratio = np.where(land, t_c / Hn.params(meta).spinup_years, np.nan)
    fig, ax = plt.subplots(2, 4, figsize=(22, 9.5), constrained_layout=True)
    panels = [
        ("Биомы (production)", None),
        ("G: доля ледника в гексе", grid(np.where(land, G, np.nan))),
        ("H: толщина льда биомов, м", grid(np.where(land & (H > 0), H, np.nan))),
        ("E: щит модуля Земли (v53), м", grid(np.where(land & (E > 0), E, np.nan))),
        ("F: фирн, мм в.э.", grid(np.where(land & (F > 0), F, np.nan))),
        ("Конфликты", grid(np.where(land, K, np.nan))),
        (
            "SMB последнего года, мм/год",
            grid(np.where(land & (base["dry_share"] > 0) & (hx["cold_w"] > 0), bal, np.nan)),
        ),
        ("возраст закрытия пор / разгон", grid(ratio)),
    ]
    for a, (title, data) in zip(ax.ravel(), panels, strict=True):
        a.set_title(title, fontsize=11)
        a.set_xticks([])
        a.set_yticks([])
        a.set_facecolor("#cfd8e3")
        if data is None:
            img = rgb.copy()
            img[grid(ocean).astype(bool)] = (0.80, 0.85, 0.89)
            a.imshow(img, interpolation="nearest")
            continue
        if title.startswith("Конфликты"):
            cmap = ListedColormap(
                ["#f2f2f2", "#d62728", "#ff7f0e", "#1f77b4", "#9467bd", "#2ca02c"]
            )
            im = a.imshow(data, cmap=cmap, vmin=-0.5, vmax=5.5, interpolation="nearest")
            cb = fig.colorbar(im, ax=a, ticks=range(6), shrink=0.8)
            cb.ax.set_yticklabels(
                ["нет", "G>0,H=0,F>0", "G>0,H=0,F=0", "E>10,H=0,G=0", "E>10,H=0,G>0", "H>0,G=0"],
                fontsize=8,
            )
            continue
        if title.startswith("SMB"):
            v = np.nanpercentile(np.abs(data), 95)
            im = a.imshow(data, cmap="RdBu", vmin=-v, vmax=v, interpolation="nearest")
        elif title.startswith("возраст"):
            im = a.imshow(data, cmap="viridis", vmin=0, vmax=4, interpolation="nearest")
        elif title.startswith("G"):
            im = a.imshow(data, cmap="Blues", vmin=0, vmax=1, interpolation="nearest")
        else:
            vmax = np.nanmax(data) if np.isfinite(data).any() else 1.0
            vmin = max(np.nanmin(data), 1e-3) if np.isfinite(data).any() else 1e-3
            im = a.imshow(
                data,
                cmap="cividis",
                norm=LogNorm(vmin=vmin, vmax=max(vmax, vmin * 10)),
                interpolation="nearest",
            )
        fig.colorbar(im, ax=a, shrink=0.8)
    fig.suptitle(
        f"CRYO-AUDIT-01 · {world} · {wid}×{hgt}, {meta['hex_spacing_km']} км · "
        "сетка гексов показана прямоугольником (смещение рядов не рисуется)",
        fontsize=12,
    )
    os.makedirs(f"{out}/maps", exist_ok=True)
    fig.savefig(f"{out}/maps/{world}_panel.png", dpi=80)
    plt.close(fig)
    print(world, "counterfactual rows", len(rows))


if __name__ == "__main__":
    main(sys.argv)
