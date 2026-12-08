"""CRYO-FIX-02 package: mass budget, maps and a representative snapshot of one built world.

Usage: python tools/cryo_fix02/world_package.py WORLD_PKL LABEL OUT_DIR [HANDOFF_NPZ]

Writes OUT_DIR/LABEL_mass_budget.json (spin-up ledger of the canonical revision and the
published stock by reservoir), OUT_DIR/maps/LABEL_cryo.png (body thickness on the body,
firn, body fraction, body SMB, steady-state imbalance SMB + inflow - calving, final ice
difference of the production step against the reference step from the refine study,
handoff receivers of the 30 yr window, window edge distance)
and OUT_DIR/snapshots/LABEL_fields.npz (the canonical layers, float32). Read-only.
"""

from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np

from hexworld.cryo import geometry as G
from hexworld.cryo import stage as CS
from hexworld.cryo.smb import RHO_ICE
from hexworld.cryo.support import IceSupport

RHO_I = RHO_ICE

SNAP = (
    "cryo_body_fraction_cell",
    "cryo_ice_mass_kg",
    "cryo_firn_on_body_kg",
    "cryo_standalone_firn_kg",
    "cryo_body_thickness_on_body_m",
    "cryo_ice_surface_elevation_m",
    "cryo_bed_under_body_m",
    "cryo_smb_kg_m2_yr",
    "cryo_flux_div_kg_m2_yr",
    "cryo_calving_sea_kg_yr",
    "cryo_state_class",
)


def mass_budget(C, s, sup):
    led = dict(s.get("ledger") or {})
    keep = {k: v for k, v in led.items() if isinstance(v, (int, float, bool, str))}
    stock = {
        "dense_ice_kg": float(sup.m_dense_kg.sum()),
        "firn_on_body_kg": float(sup.m_firn_on_kg.sum()),
        "standalone_firn_kg": float(sup.m_firn_free_kg.sum()),
        "total_kg": float(sup.total_mass_kg.sum()),
        "unsupported_mass_kg": float(sup.unsupported_mass_kg.sum()),
        "body_area_km2": float(sup.body_area_m2.sum() / 1e6),
    }
    return {"revision": s.get("revision"), "status": s.get("status"), "ledger": keep,
            "published_stock": stock}  # fmt: skip


def maps(out, label, p, C, sup, handoff_npz):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lay = p.layout
    shape = (lay.height, lay.width)
    g = lambda a: np.asarray(a, np.float64).reshape(shape)  # noqa: E731
    f = g(sup.f)
    body = np.where(f > 0, g(sup.h_geom_on), np.nan)
    firn = g(sup.m_firn_on_kg + sup.m_firn_free_kg) / np.maximum(g(sup.area_m2), 1.0)
    firn = np.where(firn > 0, firn, np.nan)
    smb = np.where(f > 0, g(np.nan_to_num(np.asarray(C["cryo_smb_kg_m2_yr"]).ravel())), np.nan)
    # flux_div is the net inflow (> 0 feeds a tongue); calving leaves the cell
    imb = (np.nan_to_num(np.asarray(C["cryo_smb_kg_m2_yr"], np.float64).ravel())
           + np.nan_to_num(np.asarray(C["cryo_flux_div_kg_m2_yr"], np.float64).ravel())
           - np.nan_to_num(np.asarray(C["cryo_calving_sea_kg_yr"], np.float64).ravel())
           / np.maximum(np.asarray(sup.area_m2, np.float64), 1.0))  # fmt: skip
    imb = np.where(f > 0, g(imb), np.nan)
    land = ~np.asarray(p.hydro.layers["ocean_mask"], bool).reshape(shape)
    edge = G.edge_distance(G.build(lay)).astype(np.float64).reshape(shape)
    edge = np.where(land, np.minimum(edge, 12), np.nan)
    recv = np.full(shape, np.nan)
    if handoff_npz and Path(handoff_npz).exists():
        d = np.load(handoff_npz)
        terms = {"melt + sublimation (liquid / air)": ("default30_ice_melt", "default30_firn_melt"),
                 "calving sea": ("default30_calving_sea",),
                 "calving lake": ("default30_calving_lake",)}  # fmt: skip
        for code, (_name, keys) in enumerate(terms.items(), start=1):
            v = sum(np.asarray(d[k], np.float64) for k in keys if k in d.files)
            recv = np.where(g(v) > 0, code, recv)
    dterr = np.full(shape, np.nan)
    ref = Path(handoff_npz).parent / f"refine_{label}.npz" if handoff_npz else None
    if ref is not None and ref.exists():
        d = np.load(ref)
        if "cap8" in d.files and "cap2_tol4" in d.files:
            a, b = np.asarray(d["cap8"], np.float64), np.asarray(d["cap2_tol4"], np.float64)
            dterr = g((a - b) / RHO_I) / np.maximum(g(sup.area_m2), 1.0)
            dterr = np.where(g(a + b) > 0, dterr, np.nan)
    panels = [
        ("body thickness on the body H_geom (m)", body, "viridis", None),
        ("firn (all reservoirs, kg/m2 of cell)", firn, "magma", "log"),
        ("body fraction f of the cell", np.where(f > 0, f, np.nan), "Blues", None),
        ("body SMB (kg/m2/yr of cell)", smb, "RdBu", "sym"),
        ("imbalance SMB + inflow - calving (kg/m2/yr)", imb, "RdBu", "sym"),
        ("ice H: 8 yr production - 2 yr reference (m)", dterr, "PuOr", "sym"),
        ("30 yr handoff receivers (1 melt, 2 sea, 3 lake)", recv, "receivers", "cat"),
        ("distance to the window edge (cells, land)", edge, "cividis_r", None),
    ]
    fig, ax = plt.subplots(2, 4, figsize=(19, 8.5))
    for a, (title, im, cmap, mode) in zip(ax.ravel(), panels, strict=True):
        a.imshow(np.where(land, 0.0, np.nan), cmap="Greys", vmin=-1, vmax=1,
                 interpolation="nearest")  # fmt: skip
        kw = {}
        if mode == "log" and np.isfinite(im).any():
            from matplotlib.colors import LogNorm

            kw["norm"] = LogNorm(vmin=max(np.nanmin(im), 1.0), vmax=max(np.nanmax(im), 10.0))
        elif mode == "sym" and np.isfinite(im).any():
            v = float(np.nanpercentile(np.abs(im), 98)) or 1.0
            kw.update(vmin=-v, vmax=v)
        elif mode == "cat":
            from matplotlib.colors import ListedColormap

            cmap = ListedColormap(["tab:blue", "tab:red", "tab:green"])
            kw.update(vmin=0.5, vmax=3.5)
        h = a.imshow(im, cmap=cmap, interpolation="nearest", **kw)
        cb = fig.colorbar(h, ax=a, fraction=0.035)
        if mode == "cat":
            cb.set_ticks([1, 2, 3])
        a.set_title(title, fontsize=9)
        a.set_xticks([])
        a.set_yticks([])
    fig.suptitle(f"{label}: canonical cryosphere revision {sup.revision}", fontsize=11)
    fig.tight_layout()
    (out / "maps").mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "maps" / f"{label}_cryo.png", dpi=80)
    plt.close(fig)


def main(pkl, label, out, handoff_npz=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    p = pickle.load(open(pkl, "rb"))
    C, s = CS.canonical(p)
    if C is None:
        json.dump({"label": label, "canonical": None}, open(out / f"{label}_mass_budget.json", "w"))
        print(json.dumps({"label": label, "canonical": None}))
        return
    sup = IceSupport.from_layers(C, s)
    mb = mass_budget(C, s, sup)
    mb["label"] = label
    json.dump(mb, open(out / f"{label}_mass_budget.json", "w"), indent=1, default=str)
    maps(out, label, p, C, sup, handoff_npz)
    (out / "snapshots").mkdir(parents=True, exist_ok=True)
    snap = {k: np.asarray(C[k]).astype(np.float32) for k in SNAP if k in C}
    np.savez_compressed(out / "snapshots" / f"{label}_fields.npz", **snap)
    print(json.dumps({"label": label, "status": mb["status"],
                      "residual": mb["ledger"].get("relative_residual")}, default=str))  # fmt: skip


if __name__ == "__main__":
    main(*sys.argv[1:5])
