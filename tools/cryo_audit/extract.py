"""CRYO-AUDIT-01: freeze the cryosphere inputs and outputs of a saved world into an NPZ.

Read-only: the project pickle is loaded, nothing is written back. The cryosphere inputs are
prepared exactly as ``pipeline_v50.run_biomes`` prepares them (lines 267-337 of the audited
commit, copied, not imported, because they are inline in that function); ``harness.verify``
then re-runs the production ``run_cryosphere`` on the snapshot and checks it reproduces the
stored unit arrays bit for bit.

Usage: python tools/cryo_audit/extract.py WORLD.pkl OUT.npz
"""

from __future__ import annotations

import hashlib
import json
import pickle
import sys
import time

import numpy as np


def _h(a) -> str:
    a = np.ascontiguousarray(np.asarray(a))
    return hashlib.sha256(a.tobytes() + str(a.dtype).encode() + str(a.shape).encode()).hexdigest()[
        :16
    ]


def extract(project) -> tuple[dict, dict]:
    from hexworld.biomes.cryosphere import CryoParams, paleo_seed, sublimation_potential
    from hexworld.pipeline_v50 import _hex_neighbours, _units_from_project

    cfg = project.config
    bp = cfg.biomes
    layout = project.layout
    n_hex = layout.width * layout.height
    L, H = project.hydro.layers, project.hist.layers
    d = _units_from_project(project)
    uh = d["hex"]
    typ = d["type"].copy()
    volc0 = getattr(project, "volcanism", None)
    if volc0 is not None and "volcanic_new_lake" in volc0.layers:
        newlake = volc0.layers["volcanic_new_lake"].ravel()
        typ = np.where((typ == 0) & newlake[uh], 1, typ).astype(typ.dtype)
    dry = typ == 0
    flat = lambda a: np.asarray(a).ravel()  # noqa: E731
    lat = flat(L["latitude_deg"]).astype(np.float64)
    nbr = _hex_neighbours(layout)
    cp = CryoParams(
        spinup_years=bp.cryo_spinup_years,
        paleo_ice=bp.paleo_ice_initialization,
        flow=bp.glacier_flow,
    )
    cold_u = dry & (d["t_m"].min(axis=0) < 2.0)
    t_hex = project.env.monthly["temperature_monthly_c"].reshape(12, n_hex).astype(np.float64)
    p_hex = np.nan_to_num(project.env.monthly["precip_monthly_mm"].reshape(12, n_hex))
    snow_hex = (p_hex * (1.0 - np.clip((t_hex + 1.0) / 3.0, 0, 1))).sum(axis=0)
    land_hex = flat(L["land_mask"]) & (flat(L["lake_id"]) < 0)
    earth = getattr(project, "earth", None)
    sheet = earth.layers.get("land_ice_thickness_m") if earth is not None else None
    if sheet is not None:
        seed = flat(sheet).astype(np.float64)
        cold_u = cold_u | (dry & (seed[uh] > 0))
        seed_source = "v53_ice_sheet"
    else:
        seed = paleo_seed(t_hex.mean(axis=0), snow_hex, land_hex, cp)
        seed_source = "v50_paleo_seed" if cp.paleo_ice else "none"
    cidx = np.nonzero(cold_u)[0]
    sea_lvl = float(getattr(project.hydro, "sea_level_m", 0.0) or 0.0)
    z_rel = d["z"] - sea_lvl
    sub_m = None
    if cidx.size and "rh" in d:
        sub_m = sublimation_potential(
            d["t_m"][:, cidx], d["rh"][:, cidx], d["wind"][cidx], z_rel[cidx]
        )
    # facet-cover inputs (pipeline_v50 lines 397-412)
    topo_l = topo.layers if (topo := getattr(project, "topo", None)) is not None else {}
    if "hyps_z_std_m" in topo_l:
        sig_hex = np.nan_to_num(flat(topo_l["hyps_z_std_m"]).astype(np.float64))
    else:
        sig_hex = np.nan_to_num(flat(L["local_relief_m"]).astype(np.float64)) / 3.29
    wd = d["w"] * dry
    hw = np.maximum(np.bincount(uh, weights=wd, minlength=n_hex), 1e-12)
    zmu = np.bincount(uh, weights=wd * d["z"], minlength=n_hex) / hw
    zvar = np.bincount(uh, weights=wd * (d["z"] - zmu[uh]) ** 2, minlength=n_hex) / hw
    sig_u = np.sqrt(np.maximum(sig_hex[uh] ** 2 - zvar[uh], (0.3 * sig_hex[uh]) ** 2))
    hex_area = layout.spacing_km**2 * np.sqrt(3.0) / 2.0

    B = project.biomes
    E = project.env.layers
    snap = {
        # unit inputs (all units)
        "u_hex": uh,
        "u_w": d["w"],
        "u_dry": dry,
        "u_z": d["z"],
        "u_lat": lat[uh],
        "u_sig": sig_u,
        "u_cold": cold_u,
        # cold-unit climate (the cryosphere domain)
        "cidx": cidx,
        "t_m": d["t_m"][:, cidx],
        "p_m": d["p_m"][:, cidx],
        "pet_m": d["pet_m"][:, cidx],
        "rh_m": d["rh"][:, cidx] if "rh" in d else np.zeros(0),
        "wind": d["wind"][cidx] if "wind" in d else np.zeros(0),
        "z_rel": z_rel[cidx],
        "sub_m": sub_m if sub_m is not None else np.zeros(0),
        # hex inputs
        "z_hex": flat(L["elevation_m"]).astype(np.float64),
        "nbr": nbr,
        "seed": seed,
        "lat": lat,
        "land_mask": flat(L["land_mask"]).astype(bool),
        "lake": flat(L["lake_id"]) >= 0,
        "t_hex": t_hex,
        "p_hex": p_hex,
        "mountain": flat(H["mountain_system_id"]) >= 0,
        "marine_infl": np.nan_to_num(flat(E["coastal_marine_influence"]).astype(np.float64))
        if "coastal_marine_influence" in E
        else np.zeros(n_hex),
        # stored outputs of the build (for reproduction and the census)
        **{f"st_unit_{k[5:]}": np.asarray(B.units[k]) for k in B.units if k.startswith("cryo_")},
        "st_unit_cover": np.asarray(B.units["cover_fractions"], dtype=np.float32),
        "st_unit_biome": np.asarray(B.units["biome"]),
    }
    for k in (
        "cover_glacier_ice",
        "cover_firn",
        "cover_snow_perennial",
        "cover_bare_soil",
        "cover_rock",
        "cover_sand",
        "cover_salt",
        "cover_vegetation",
        "cover_open_water",
        "glacier_fraction",
        "glacier_accumulation_fraction",
        "perennial_snow_fraction",
        "ice_thickness_m",
        "firn_swe_mm",
        "ice_form",
        "ice_id",
        "glacier_state",
        "ice_initial_condition",
        "ice_mass_balance_mm",
        "dominant_biome",
        "dominant_land_biome",
        "snow_months",
    ):
        if k in B.layers:
            snap[f"st_{k}"] = flat(B.layers[k])
    if earth is not None:
        for k in (
            "land_ice_thickness_m",
            "ice_seed_m",
            "land_ice_smb_m_yr",
            "ice_velocity_m_yr",
            "shelf_thickness_m",
            "grounding_line",
            "ice_cover",
            "land_surface_with_ice_m",
            "bedrock_deflection_m",
        ):
            if k in earth.layers:
                snap[f"earth_{k}"] = flat(earth.layers[k])
    snap = {k: np.asarray(v) for k, v in snap.items()}
    from hexworld.version import GENERATOR_VERSION as gen_v
    from hexworld.version import PRODUCT_VERSION as app_v

    cryo_sum = dict(B.summary.get("cryosphere", {}))
    earth_sum = {}
    if earth is not None:
        s = getattr(earth, "summary", {}) or {}
        earth_sum = {k: s[k] for k in s if "ice" in k.lower()}
    meta = {
        "world_id": project.world_id,
        "seed": cfg.seed,
        "mode": cfg.mode,
        "width": layout.width,
        "height": layout.height,
        "hex_spacing_km": layout.spacing_km,
        "hex_area_km2": float(hex_area),
        "geometry": type(layout).__name__,
        "latitude_layout": getattr(cfg.climate, "latitude_layout", None),
        "lat_range_deg": [float(lat.min()), float(lat.max())],
        "n_hex": n_hex,
        "n_units": int(uh.size),
        "n_cold_units": int(cidx.size),
        "cryo_params": {k: getattr(cp, k) for k in cp.__dataclass_fields__},
        "seed_source": seed_source,
        "sea_level_m": sea_lvl,
        "app_version_at_extract": app_v,
        "generator_version_at_extract": gen_v,
        "stored_cryo_summary": cryo_sum,
        "stored_earth_ice_summary": earth_sum,
        "earth_cfg": {
            k: getattr(cfg.earth, k)
            for k in (
                "ice_init_mode",
                "ice_min_spinup_years",
                "ice_max_spinup_years",
                "ice_window_years",
                "quality",
                "ice_shelves",
                "isostasy",
            )
            if hasattr(cfg.earth, k)
        },
        "stored_timings_s": {k: v for k, v in B.timings.items() if k.startswith("v50")},
        "hashes": {k: _h(v) for k, v in snap.items()},
    }
    return snap, meta


def _json_default(o):
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def main(argv):
    src, out = argv[1], argv[2]
    t = time.time()
    with open(src, "rb") as f:
        p = pickle.load(f)
    snap, meta = extract(p)
    if hasattr(p, "earth") and p.earth is not None:
        es = getattr(p.earth, "summary", None) or {}
        meta["stored_earth_summary_keys"] = sorted(es)[:200]
        ice = es.get("ice_sheets") or es.get("ice") or {}
        if isinstance(ice, dict):
            meta["stored_earth_ice_sheets"] = {
                k: v for k, v in ice.items() if not isinstance(v, (list, dict)) or k == "ledger"
            }
    meta["source_pickle_sha256_16"] = None  # large file: hash of key arrays instead
    meta["extract_s"] = round(time.time() - t, 1)
    np.savez_compressed(out, **snap)
    with open(out[:-4] + ".meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1, default=_json_default)
    print(out, meta["n_units"], meta["n_cold_units"], meta["extract_s"])


if __name__ == "__main__":
    main(sys.argv)
