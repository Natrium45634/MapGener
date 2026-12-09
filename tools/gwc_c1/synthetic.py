"""GWC-C1 synthetic scenarios (TZ §6.2 item 2, without a full generation).

Usage: python tools/gwc_c1/synthetic.py OUT_DIR

Four synthetic worlds on the v4 world climate + hex climate, legacy vs conservative_v1:

* ``mountain`` — mid-latitude westerlies, a north-south ridge 3 km high: windward /
  leeward contrast (the rain shadow must stay);
* ``dry_continent`` — a wide flat-topped continent at 25 deg N with the "dry" climate profile;
* ``monsoon`` — 5 deg N, ocean to the east, a coastal range ("wet" profile; the land gets
  ~5x more rain in JJA than in DJF);
* ``island`` — a 300 km island with a 2 km peak at 45 deg N, and a narrow coastal strip
  under a ridge at the window edge.

Writes OUT_DIR/synthetic.json (per scenario: land P input / legacy / C1, windward and
leeward means and their ratio, the ledger, the edge-band change) and OUT_DIR/synthetic.png.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from hexworld.config import ClimateParams  # noqa: E402
from hexworld.geometry import HexLayout  # noqa: E402
from hexworld.stages import orography as O  # noqa: E402
from hexworld.stages.climate import Latitude, hex_climate, world_climate  # noqa: E402

GRID = {"x0_km": 0.0, "y0_km": 0.0, "cell_km": 60.0}
NY, NX = 64, 160
SPEC = O.OrographySpec("conservative_v1", 120.0, 360.0)


def _world(z_fn, lat_c, profile="earthlike"):
    ys = (np.arange(NY) * GRID["cell_km"])[:, None]
    xs = (np.arange(NX) * GRID["cell_km"])[None, :]
    z = z_fn(np.broadcast_to(xs, (NY, NX)), np.broadcast_to(ys, (NY, NX)))
    cp = ClimateParams(profile=profile)
    wc = world_climate(cp, GRID, z, 0.0, Latitude(lat_c, 0.5 * NY * GRID["cell_km"], 111.2, False))
    return cp, wc, z_fn


def scenarios():
    def ridge(x, y):
        return np.where(x < 1800, -3000.0, 200.0) + 3000.0 * np.exp(-(((x - 3600) / 240) ** 2))

    def dry(x, y):
        return np.where((x > 1500) & (x < 8000), 600.0, -3000.0) + 1500.0 * np.exp(
            -(((x - 5000) / 300) ** 2)
        )

    def monsoon(x, y):
        land = x < 6000  # the ocean to the east: summer rain from the sea (JJA >> DJF)
        return np.where(land, 300.0 + 2500.0 * np.exp(-(((x - 5500) / 200) ** 2)), -3000.0)

    def island(x, y):
        r = np.hypot(x - 4200, y - 1900)
        isl = np.where(r < 300, 100.0 + 2000.0 * np.exp(-((r / 120) ** 2)), -3000.0)
        strip = np.where((x > 2000) & (x < 2300), 50.0 + 1800.0 * (x - 2000) / 300, -3000.0)
        return np.maximum(isl, strip)

    return {
        "mountain": (_world(ridge, 45.0), HexLayout(60, 40, 40.0, 2000.0, 1100.0)),
        "dry_continent": (_world(dry, 25.0, "dry"), HexLayout(90, 40, 40.0, 3000.0, 1100.0)),
        "monsoon": (_world(monsoon, 5.0, "wet"), HexLayout(70, 50, 40.0, 3600.0, 600.0)),
        "island": (_world(island, 45.0), HexLayout(80, 40, 40.0, 1900.0, 1100.0)),
    }


def run(out):
    res = {}
    panels = []
    for name, ((cp, wc, z_fn), layout) in scenarios().items():
        hx, hy = layout.centers()
        zh = z_fn(hx, hy)
        a = hex_climate(cp, wc, layout, zh, 0.0)
        c = hex_climate(cp, wc, layout, zh, 0.0, orography=SPEC)
        land = zh > 0.0
        pa = a["precipitation_mm_yr"].astype(float)
        pc = c["precipitation_mm_yr"].astype(float)
        y = c.orography["year"]
        # windward / leeward: the sign of the slope along the annual wind
        u, v = a["wind_u_ms"].astype(float), a["wind_v_ms"].astype(float)
        from hexworld.views import hex_gradient

        gx, gy = hex_gradient(np.where(land, zh, 0.0), layout)
        up = (u * gx + v * gy) / np.maximum(np.hypot(u, v), 1e-9)
        steep = np.abs(up) > np.percentile(np.abs(up[land]), 50) if land.any() else land
        ww, lw = land & steep & (up > 0), land & steep & (up < 0)
        edge = np.zeros_like(land)
        edge[:3], edge[-3:], edge[:, :3], edge[:, -3:] = True, True, True, True
        rec = {
            "land_hexes": int(land.sum()),
            "P_input_land_m3": y["input_m3"],
            "P_legacy_land_m3": y["raw_m3"],
            "P_C1_land_m3": y["output_m3"],
            "legacy_gain_rel": y["legacy_artificial_gain_m3"] / max(y["input_m3"], 1e-9),
            "redistributed_rel": y["redistributed_m3"] / max(y["input_m3"], 1e-9),
            "unmet_demand_rel": y["unmet_receiver_demand_m3"] / max(y["demand_m3"], 1e-9),
            "unused_budget_rel": y["unused_donor_budget_m3"] / max(y["donor_budget_m3"], 1e-9),
            "mass_residual_rel": y["mass_residual_rel"],
            "windward_P_legacy": float(pa[ww].mean()) if ww.any() else None,
            "leeward_P_legacy": float(pa[lw].mean()) if lw.any() else None,
            "windward_P_C1": float(pc[ww].mean()) if ww.any() else None,
            "leeward_P_C1": float(pc[lw].mean()) if lw.any() else None,
            "edge_band_mean_abs_dP_C1_vs_legacy": float(np.abs(pc - pa)[land & edge].mean())
            if (land & edge).any()
            else None,
            "interior_mean_abs_dP_C1_vs_legacy": float(np.abs(pc - pa)[land & ~edge].mean())
            if (land & ~edge).any()
            else None,
            "sea_unchanged": bool(np.array_equal(pa[~land], pc[~land])),
        }
        if ww.any() and lw.any():
            rec["contrast_legacy"] = rec["windward_P_legacy"] / max(rec["leeward_P_legacy"], 1e-9)
            rec["contrast_C1"] = rec["windward_P_C1"] / max(rec["leeward_P_C1"], 1e-9)
        res[name] = rec
        panels.append((name, zh, pa, pc, land))
        print(name, json.dumps({k: (round(v, 4) if isinstance(v, float) else v)
                                for k, v in rec.items()}))  # fmt: skip
    Path(out).mkdir(parents=True, exist_ok=True)
    json.dump(res, open(Path(out) / "synthetic.json", "w"), indent=1)
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(len(panels), 3, figsize=(13, 3.2 * len(panels)))
        for i, (name, _zh, pa, pc, land) in enumerate(panels):
            vmax = float(np.percentile(np.r_[pa[land], pc[land]], 99)) if land.any() else 1
            axs[i, 0].imshow(np.where(land, pa, np.nan), vmin=0, vmax=vmax, cmap="YlGnBu")
            axs[i, 0].set_title(f"{name}: legacy, мм/год")
            axs[i, 1].imshow(np.where(land, pc, np.nan), vmin=0, vmax=vmax, cmap="YlGnBu")
            axs[i, 1].set_title("conservative_v1, мм/год")
            d = np.where(land, pc - pa, np.nan)
            m = float(np.nanmax(np.abs(d))) if np.isfinite(d).any() else 1
            axs[i, 2].imshow(d, vmin=-m, vmax=m, cmap="RdBu")
            axs[i, 2].set_title("C1 − legacy, мм/год")
            for ax in axs[i]:
                ax.set_xticks([])
                ax.set_yticks([])
        fig.tight_layout()
        fig.savefig(Path(out) / "synthetic.png", dpi=90)
    except ImportError:
        pass
    return res


if __name__ == "__main__":
    run(sys.argv[1])
