"""TG2 M0: height checkpoints of the legacy pipeline, stage statistics, dz maps, spectral
damping and the run manifest (TZ TG2 §0 p.3, §10; codex 117, 120, 122, 123).

Read only: the project is never modified. Every statistic of a checkpoint is taken on one
fixed reference land mask (the published land of the world), so differences between
checkpoints are changes of the surface, not of the mask (codex 123). Units: m, km, km^2,
km^3; the plane geometry has equal hex areas (``layout.hex_area_km2``).

Band amplitudes (codex 117): the land surface is band-passed with normalised Gaussian
convolution on the offset raster (anisotropic steps 1.5 r in x and the spacing in y; the
half-row shift of odd columns is ignored, which is an error of at most half a spacing, so
bands shorter than four spacings are flagged unreliable). The band ``[l1, l2)`` is
``S(l1) - S(l2)`` with ``S(l) = G_sigma(z m) / G_sigma(m)``, ``sigma = l / (2 pi)``; its RMS
over the reference land is the amplitude. Retention = amplitude after / before.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import subprocess
import time
from pathlib import Path

import numpy as np

#: legacy height checkpoints in pipeline order: (id, owner, field, process)
CHECKPOINTS = (
    ("v2_macro", "geo", "macro_elevation_m", "v2 continents and macro relief"),
    ("v3_base", "hist", "base_component_m", "v2 surface carried to the epoch (new floor in gaps)"),
    (
        "v3_epoch",
        "hist",
        "elevation_m",
        "v3 geohistory window: uplift, v3 erosion, deposition, heritage",
    ),
    ("v46_surface", "terrain", "surface_elevation_m", "v4.6: bathymetry, basins, canyons, fans"),
    ("v4_pre", "hydro", "pre_erosion_elevation_m", "input of the v4 erosion"),
    (
        "v4_post",
        "hydro",
        "post_erosion_elevation_m",
        "v4 climate erosion (stream power, diffusion, sediment)",
    ),
    ("v51_volcanic", "volcanism", "post_volcanic_elevation_m", "v5.1 volcanic deposits"),
    ("final", "hydro", "elevation_m", "published elevation"),
)

#: process fields that explain the differences (owner, field, meaning)
PROCESS_FIELDS = (
    ("hist", "uplift_total_m", "v3 tectonic uplift of the window"),
    ("hist", "erosion_total_m", "v3 erosion of the window"),
    ("hist", "sediment_thickness_m", "v3 deposition"),
    ("hist", "heritage_relief_m", "6.1.1 inherited relief added at the epoch"),
    ("hist", "trench_relief_m", "v3 trench relief"),
    ("terrain", "bathymetry_delta_m", "v4.6 sea floor change"),
    ("terrain", "basin_delta_m", "v4.6 basin fill"),
    ("terrain", "canyon_depth_m", "v4.6 submarine canyons"),
    ("terrain", "foreland_deflection_m", "v4.6 foreland flexure"),
    ("hydro", "v4_erosion_m", "v4 erosion depth"),
    ("hydro", "v4_delta_elevation_m", "v4 net change"),
    ("volcanism", "volcanic_deposit_delta_m", "v5.1 volcanic deposits"),
    ("earth", "bedrock_deflection_m", "v5.3 ice-load isostasy"),
)

BANDS_KM = (50.0, 100.0, 200.0, 500.0, 1000.0, 2000.0)


def _layer(project, owner: str, field: str):
    obj = getattr(project, owner, None)
    if obj is None or not hasattr(obj, "layers"):
        return None
    try:
        a = obj.layers[field]
    except (KeyError, TypeError):
        return None
    if a is None:
        return None
    return np.asarray(a, dtype=np.float64)


def _sea_level(project, owner: str) -> float:
    for o in (owner, "hydro", "hist", "geo") if owner != "geo" else ("geo",):
        v = getattr(getattr(project, o, None), "sea_level_m", None)
        if v is not None:
            return float(v)
    return 0.0


def reference_land(project) -> np.ndarray:
    return np.asarray(project.hydro.layers["land_mask"], dtype=bool)


def checkpoints(project) -> list[dict]:
    """The checkpoints present in the project, in pipeline order."""
    out = []
    for cid, owner, field, process in CHECKPOINTS:
        z = _layer(project, owner, field)
        if z is None:
            continue
        out.append(
            dict(
                id=cid,
                owner=owner,
                field=field,
                process=process,
                z=z,
                sea_level_m=_sea_level(project, owner),
            )
        )
    return out


def _smooth(field, mask, sigma_km: float, dx_km: float, dy_km: float):
    from scipy.ndimage import gaussian_filter

    s = (sigma_km / dy_km, sigma_km / dx_km)
    num = gaussian_filter(np.where(mask, field, 0.0), s, mode="nearest", truncate=3.0)
    den = gaussian_filter(mask.astype(np.float64), s, mode="nearest", truncate=3.0)
    return np.divide(num, den, out=np.zeros_like(num), where=den > 1e-6)


def band_amplitudes(z, mask, layout, bands_km=BANDS_KM) -> dict:
    """RMS amplitude (m) of the land surface in the bands ``[b_i, b_i+1)`` km."""
    dx, dy = 1.5 * layout.radius, layout.spacing_km
    m = np.asarray(mask, bool)
    zz = np.where(m, np.asarray(z, dtype=np.float64), 0.0)
    smooth = {b: _smooth(zz, m, b / (2.0 * math.pi), dx, dy) for b in bands_km}
    out = {}
    for lo, hi in zip(bands_km[:-1], bands_km[1:], strict=True):
        band = (smooth[lo] - smooth[hi])[m]
        out[f"{lo:.0f}-{hi:.0f}"] = dict(
            rms_m=float(np.sqrt(np.mean(band**2))) if band.size else float("nan"),
            reliable=bool(lo >= 4.0 * layout.spacing_km),
        )
    return out


def spectral_retention(dt_diff_m2: float, wavelengths_km=(50, 100, 200, 500, 1000, 2000)):
    """Codex 117: amplitude kept by linear diffusion, ``exp(-4 pi^2 D t / lambda^2)``."""
    return {
        f"{w}": math.exp(-4.0 * math.pi**2 * dt_diff_m2 / (w * 1000.0) ** 2) for w in wavelengths_km
    }


def _quant(a, qs=(0.01, 0.1, 0.5, 0.9, 0.99)):
    if a.size == 0:
        return {f"p{int(q * 100):02d}": None for q in qs}
    v = np.quantile(a, qs)
    return {f"p{int(q * 100):02d}": float(x) for q, x in zip(qs, v, strict=True)}


def stage_stats(project, relief_radius_km: float | None = 150.0, bands=True) -> dict:
    """``terrain_stage_stats``: per checkpoint and per transition, on the reference mask."""
    lay = project.geometry.layout if hasattr(project.geometry, "layout") else project.layout
    area = float(lay.hex_area_km2)
    ref = reference_land(project)
    cps = checkpoints(project)
    rows, prev = [], None
    for cp in cps:
        z, sl = cp["z"], cp["sea_level_m"]
        fin = np.isfinite(z)
        zl = z[ref & fin]
        own_land = fin & (z > sl)
        r = dict(
            id=cp["id"],
            owner=cp["owner"],
            field=cp["field"],
            process=cp["process"],
            sea_level_m=sl,
            finite_share=float(fin.mean()),
            land_fraction_own=float(own_land.mean()),
            ref_land_mean_m=float(zl.mean()) if zl.size else None,
            ref_land_max_m=float(zl.max()) if zl.size else None,
            ref_land=_quant(zl),
            ocean_depth_p50_m=float(np.median(sl - z[fin & ~own_land]))
            if (fin & ~own_land).any()
            else None,
        )
        if relief_radius_km:
            from ..geomorph.relief_diag import window_relief

            try:
                rel = window_relief(np.where(fin, z, np.nan), ref & fin, lay, relief_radius_km)
                key = f"R{relief_radius_km:.0f}_land_p50_m"
                if not rel.get("resolvable", True):
                    r[key] = "unavailable: window below 2 spacings"
                else:
                    rr = np.asarray(rel["R"], dtype=np.float64).reshape(z.shape)
                    rv = rr[ref & np.isfinite(rr)]
                    r[key] = float(np.median(rv)) if rv.size else None
            except Exception as exc:  # diagnostics must not stop on a resolution limit
                r[f"R{relief_radius_km:.0f}_land_p50_m"] = f"unavailable: {exc}"
        if bands:
            r["bands"] = band_amplitudes(np.where(fin, z, 0.0), ref & fin, lay)
        if prev is not None:
            d = (z - prev["z"])[ref & fin & np.isfinite(prev["z"])]
            sea_prev = prev["sea_level_m"]
            flip = (np.isfinite(prev["z"]) & fin) & ((prev["z"] > sea_prev) != own_land)
            r["delta_from"] = prev["id"]
            r["delta"] = dict(
                mean_m=float(d.mean()) if d.size else None,
                mean_abs_m=float(np.abs(d).mean()) if d.size else None,
                **_quant(d),
                land_volume_change_km3=float(d.sum() * area / 1000.0) if d.size else None,
                land_sea_flips=int(flip.sum()),
            )
            if bands and "bands" in rows[-1]:
                r["band_retention"] = {
                    k: (
                        v["rms_m"] / rows[-1]["bands"][k]["rms_m"]
                        if rows[-1]["bands"][k]["rms_m"] > 0
                        else None
                    )
                    for k, v in r["bands"].items()
                }
        rows.append(r)
        prev = cp
    proc = []
    for owner, field, meaning in PROCESS_FIELDS:
        a = _layer(project, owner, field)
        if a is None:
            continue
        v = a[ref & np.isfinite(a)]
        proc.append(
            dict(
                owner=owner,
                field=field,
                meaning=meaning,
                land_mean_m=float(v.mean()) if v.size else None,
                **_quant(v),
                land_volume_km3=float(v.sum() * area / 1000.0) if v.size else None,
            )
        )
    er = project.config.erosion
    diff_m2 = float(er.diffusivity_m2_yr) * float(er.duration_ma) * 1e6
    return dict(
        reference_mask="published land (hydro.land_mask)",
        reference_land_hexes=int(ref.sum()),
        hex_area_km2=area,
        checkpoints=rows,
        processes=proc,
        v4_diffusion=dict(
            D_m2_yr=float(er.diffusivity_m2_yr),
            duration_ma=float(er.duration_ma),
            Dt_km2=diff_m2 / 1e6,
            predicted_retention=spectral_retention(diff_m2),
        ),
    )


def delta_maps(project) -> dict[str, np.ndarray]:
    """float32 dz maps between consecutive checkpoints (``terrain_deltas``)."""
    cps = checkpoints(project)
    return {
        f"{a['id']}__{b['id']}": (b["z"] - a["z"]).astype(np.float32)
        for a, b in zip(cps[:-1], cps[1:], strict=True)
    }


def _git_commit() -> str | None:
    try:
        return (
            subprocess.run(
                ["git", "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
                cwd=Path(__file__).resolve().parents[3],
                timeout=5,
            ).stdout.strip()
            or None
        )
    except Exception:
        return None


def run_manifest(project, extra: dict | None = None) -> dict:
    from .. import version
    from . import TG2_VERSION

    cfg = project.config
    cfg_json = json.dumps(getattr(cfg, "to_dict", lambda: str(cfg))(), sort_keys=True, default=str)
    lay = project.geometry.layout
    try:
        import scipy

        sp = scipy.__version__
    except Exception:
        sp = None
    return dict(
        status="ok",
        tg2_version=TG2_VERSION,
        backend="legacy",
        product_version=getattr(version, "PRODUCT_VERSION", None),
        generator_version=getattr(version, "GENERATOR_VERSION", None),
        git_commit=_git_commit(),
        seed=cfg.seed,
        mode=getattr(cfg, "mode", None),
        config_sha256=hashlib.sha256(cfg_json.encode()).hexdigest(),
        geometry=dict(
            kind="plane flat-top odd-q hex window",
            width=lay.width,
            height=lay.height,
            spacing_km=lay.spacing_km,
            hex_area_km2=lay.hex_area_km2,
        ),
        units=dict(
            height="m",
            z="positive up, model datum",
            depth="positive down",
            area="km^2",
            volume="km^3",
            time="Ma at the interface",
        ),
        stage_timings_s=dict(project.timings),
        hardware=dict(
            machine=platform.machine(),
            cpus=os.cpu_count(),
            system=platform.system(),
            python=platform.python_version(),
        ),
        dependencies=dict(numpy=np.__version__, scipy=sp),
        created_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        **(extra or {}),
    )


def write_run_artifacts(project, out_dir, extra: dict | None = None, relief_radius_km=150.0):
    """``run_manifest.json``, ``terrain_stage_stats.json``, ``terrain_deltas.npz``."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    stats = stage_stats(project, relief_radius_km=relief_radius_km)
    stats["diagnostics_s"] = round(time.perf_counter() - t0, 2)
    (out / "terrain_stage_stats.json").write_text(json.dumps(stats, indent=1, default=str))
    (out / "run_manifest.json").write_text(
        json.dumps(run_manifest(project, extra), indent=1, default=str)
    )
    np.savez_compressed(out / "terrain_deltas.npz", **delta_maps(project))
    return stats
