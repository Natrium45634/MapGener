"""TG2 Earth references (TZ TG2 §7): real relief resampled onto the generator's hex grid.

The generator is judged against the Earth with *the same* metric code: an ETOPO window
(lat/lon samples) is projected with the sinusoidal (equal-area) projection around the
window centre, every sample is assigned to its nearest hex centre of a ``HexLayout`` with
the generator's spacing (25 / 50 / 75 km), and the hex value is the **area mean** of its
samples (not a point sample - TZ §7: "aggregate by area, do not compare a DEM maximum with a
hex mean"). The metrics (``metrics``) are then computed identically for Earth windows and
for generated worlds.

Raw DEM data are not stored in the repository. ``download_window`` (offline step) fetches a
thinned ETOPO1 window from NOAA ERDDAP; ``build_reference`` writes aggregates + a manifest
(query URL, sha256 of the downloaded bytes, date) to ``data/earth_reference.json``.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ..geometry import HexLayout

R_EARTH_KM = 6371.0
ERDDAP = "https://coastwatch.pfeg.noaa.gov/erddap/griddap/etopo180.csv"
DATA_FILE = Path(__file__).with_name("data") / "earth_reference.json"


@dataclass(frozen=True)
class Window:
    key: str
    family: str
    name_ru: str
    lat: tuple[float, float]
    lon: tuple[float, float]


# Reference windows by landform family (TZ §7 table). Boxes are generous: the metrics are
# taken on land inside the box, so the surrounding plains/sea are part of the context.
WINDOWS = (
    Window("himalaya", "young_orogen", "Гималаи", (26.0, 36.0), (74.0, 96.0)),
    Window("andes_central", "young_orogen", "Центральные Анды", (-28.0, -12.0), (-76.0, -62.0)),
    Window("alps", "young_orogen", "Альпы", (43.0, 48.5), (5.0, 17.0)),
    Window("zagros", "fold_belt", "Загрос", (27.0, 36.0), (46.0, 58.0)),
    Window("appalachians", "ancient_orogen", "Аппалачи", (33.0, 45.0), (-86.0, -72.0)),
    Window("urals", "ancient_orogen", "Урал", (50.0, 64.0), (53.0, 66.0)),
    Window("tibet", "plateau", "Тибет", (30.0, 37.0), (80.0, 98.0)),
    Window(
        "central_siberia", "platform", "Среднесибирское плоскогорье", (58.0, 70.0), (90.0, 115.0)
    ),  # fmt: skip
    Window("australia", "platform", "Внутренняя Австралия", (-32.0, -20.0), (120.0, 145.0)),
    Window("west_siberia", "lowland", "Западная Сибирь", (55.0, 66.0), (65.0, 85.0)),
    Window("amazon", "lowland", "Амазония", (-10.0, 0.0), (-70.0, -52.0)),
    Window("caspian", "lowland", "Прикаспий", (42.0, 50.0), (45.0, 58.0)),
    Window("east_africa", "rift", "Восточно-Африканский рифт", (-10.0, 10.0), (28.0, 42.0)),
    Window("deccan", "volcanic_plateau", "Декан", (16.0, 24.0), (72.0, 80.0)),
)
SPACINGS_KM = (25.0, 50.0, 75.0)


def window_url(w: Window, stride: int) -> str:
    q = f"altitude%5B({w.lat[0]}):{stride}:({w.lat[1]})%5D%5B({w.lon[0]}):{stride}:({w.lon[1]})%5D"
    return f"{ERDDAP}?{q}"


def parse_erddap_csv(raw: bytes):
    """ERDDAP csv: header, units line, then ``lat,lon,altitude`` rows."""
    a = np.loadtxt(io.BytesIO(raw), delimiter=",", skiprows=2, dtype=np.float64)
    return a[:, 0], a[:, 1], a[:, 2]


def download_window(w: Window, stride: int = 2, timeout: float = 300.0):
    """Offline step: fetch a thinned ETOPO1 window. Returns (lat, lon, z, sha256, url)."""
    import urllib.request

    url = window_url(w, stride)
    with urllib.request.urlopen(url, timeout=timeout) as r:  # noqa: S310 - fixed NOAA host
        raw = r.read()
    lat, lon, z = parse_erddap_csv(raw)
    return lat, lon, z, hashlib.sha256(raw).hexdigest(), url


def project(lat, lon, lat0: float, lon0: float):
    """Sinusoidal (equal-area) projection around (lat0, lon0); km, x east, y south."""
    lat = np.radians(np.asarray(lat, np.float64))
    dlon = np.radians(np.asarray(lon, np.float64) - lon0)
    x = R_EARTH_KM * dlon * np.cos(lat)
    y = -R_EARTH_KM * (lat - math.radians(lat0))
    return x, y


def resample_to_hexes(lat, lon, z, spacing_km: float):
    """Area mean of the samples in each hex of a plane hex window. Returns
    (layout, z_hex 2-D with NaN where a hex got no sample, sample count 2-D)."""
    from scipy.spatial import cKDTree

    lat0 = 0.5 * (float(np.min(lat)) + float(np.max(lat)))
    lon0 = 0.5 * (float(np.min(lon)) + float(np.max(lon)))
    x, y = project(lat, lon, lat0, lon0)
    x = x - x.min()
    y = y - y.min()
    dx = 1.5 * spacing_km / math.sqrt(3.0)  # column step of the flat-top odd-q layout
    w = max(3, int(x.max() / dx) + 1)
    h = max(3, int(y.max() / spacing_km) + 1)
    lay = HexLayout(w, h, float(spacing_km), 0.0, 0.0)
    cx, cy = lay.centers()
    tree = cKDTree(np.column_stack([cx.ravel(), cy.ravel()]))
    _, idx = tree.query(np.column_stack([x, y]))
    n = w * h
    cnt = np.bincount(idx, minlength=n).astype(np.float64)
    s = np.bincount(idx, weights=z, minlength=n)
    zh = np.where(cnt > 0, s / np.maximum(cnt, 1.0), np.nan)
    # drop the ragged rim of the sinusoidal footprint: a hex needs most of its samples
    full = cnt >= 0.5 * np.median(cnt[cnt > 0])
    zh = np.where(full, zh, np.nan)
    return lay, zh.reshape(h, w), cnt.reshape(h, w)


ELEV_BINS_M = (0.0, 200.0, 500.0, 1000.0, 2000.0, 3000.0, 4000.0, 9000.0)
PLATFORM_BINS_M = (0.0, 200.0, 500.0, 1000.0, 1500.0)
PLATFORM_RADIUS_KM = 300.0
PLATFORM_MAX_M = 1500.0


def hex_fields(z2d, land2d, layout, sea_level: float = 0.0) -> dict:
    """Per land hex: height above sea, local relief at r = 4 spacings (TZ §7) and the
    steepest gradient to a land neighbour (m/km). Shared by Earth and generated worlds."""
    from ..geomorph.relief_diag import window_relief
    from ..stages.hydrology import hex_graph

    z = np.asarray(z2d, np.float64)
    land = np.asarray(land2d, bool) & np.isfinite(z)
    zz = np.where(np.isfinite(z), z, sea_level)
    radius = 4.0 * layout.spacing_km
    rel = window_relief(zz, land, layout, radius)
    R = np.full(z.shape, np.nan)
    if rel.get("resolvable", False):
        R = np.asarray(rel["R"], np.float64).reshape(z.shape)
    g = hex_graph(layout)
    zr, lr = zz.ravel(), land.ravel()
    j = np.maximum(g.nbr, 0)
    ok = (g.nbr >= 0) & lr[:, None] & lr[j]
    grad = np.abs(zr[:, None] - zr[j]) / (g.dist / 1000.0)
    gmax = np.where(ok, grad, 0.0).max(axis=1)
    # platform hexes: no land above PLATFORM_MAX_M within PLATFORM_RADIUS_KM. This removes
    # mountain forelands from the comparison, so a world is compared with the Earth's
    # platforms and plains, not with a pool dominated by the Himalaya and the Andes.
    from ..geomorph.relief_diag import _gather, hex_offsets

    e, o, _ = hex_offsets(layout, PLATFORM_RADIUS_KM)
    st = _gather(zz.ravel() - sea_level, land.ravel(), layout, e, o)
    near_max = np.nanmax(np.where(np.isfinite(st), st, -np.inf), axis=0)
    return {
        "platform": (near_max < PLATFORM_MAX_M)[land.ravel()],
        "z": zz[land] - sea_level,
        "R": R[land],
        "gmax": gmax[lr],
        "radius_km": radius,
        "zz": zz,
        "land": land,
    }


def conditional(fields: list[dict], bins=ELEV_BINS_M, platform_only: bool = False) -> list[dict]:
    """Relief and gradient conditioned on elevation, pooled over windows/worlds. This is the
    composition-independent realism curve: a world with more mountains than an Earth window
    is not penalised, but mountains with the wrong relief for their height are."""
    sel = [f["platform"] if platform_only else np.ones(f["z"].size, bool) for f in fields]
    z = np.concatenate([f["z"][m] for f, m in zip(fields, sel, strict=True)])
    R = np.concatenate([f["R"][m] for f, m in zip(fields, sel, strict=True)])
    g = np.concatenate([f["gmax"][m] for f, m in zip(fields, sel, strict=True)])
    out = []
    for lo, hi in zip(bins[:-1], bins[1:], strict=True):
        m = (z >= lo) & (z < hi)
        rm = m & np.isfinite(R)
        rec = {"lo_m": lo, "hi_m": hi, "hexes": int(m.sum())}
        if rm.sum() >= 20:
            rec["relief_p25"] = float(np.quantile(R[rm], 0.25))
            rec["relief_p50"] = float(np.median(R[rm]))
            rec["relief_p75"] = float(np.quantile(R[rm], 0.75))
        if m.sum() >= 20:
            rec["grad_p50"] = float(np.median(g[m]))
            rec["grad_p90"] = float(np.quantile(g[m], 0.9))
        out.append(rec)
    return out


def metrics(z2d, land2d, layout, sea_level: float = 0.0, fields: dict | None = None) -> dict:
    """The metric set used for Earth windows *and* generated worlds (land only)."""
    from .diagnostics import band_amplitudes

    f = fields if fields is not None else hex_fields(z2d, land2d, layout, sea_level)
    zl = f["z"]
    out: dict = {"land_hexes": int(zl.size), "spacing_km": float(layout.spacing_km)}
    if zl.size < 20:
        return out
    qs = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
    out["hypsometry_m"] = {f"p{int(q * 100):02d}": float(np.quantile(zl, q)) for q in qs}
    out["mean_m"] = float(zl.mean())
    R = f["R"][np.isfinite(f["R"])]
    if R.size:
        out["relief_r4_m"] = {
            "radius_km": f["radius_km"],
            "p25": float(np.quantile(R, 0.25)),
            "p50": float(np.median(R)),
            "p90": float(np.quantile(R, 0.9)),
        }
    gm = f["gmax"]
    out["max_gradient_m_per_km"] = {
        "p50": float(np.median(gm)),
        "p90": float(np.quantile(gm, 0.9)),
        "p99": float(np.quantile(gm, 0.99)),
    }
    b = band_amplitudes(f["zz"], f["land"], layout)
    out["band_rms_m"] = {k: v["rms_m"] for k, v in b.items() if v["reliable"]}
    return out


def weighted_quantiles(v, w, qs):
    o = np.argsort(v)
    c = np.cumsum(w[o])
    c = c / c[-1]
    return [float(np.interp(q, c, v[o])) for q in qs]


def global_hypsometry(stride: int = 15) -> dict:
    """Area-weighted (cos lat) land and ocean hypsometry of the whole Earth. ``land_no_ice``
    drops Antarctica and Greenland, whose ETOPO1 ice surface the generator does not model."""
    import urllib.request

    url = f"{ERDDAP}?altitude%5B(-90):{stride}:(90)%5D%5B(-180):{stride}:(180)%5D"
    with urllib.request.urlopen(url, timeout=600) as r:  # noqa: S310 - fixed NOAA host
        raw = r.read()
    lat, lon, z = parse_erddap_csv(raw)
    w = np.cos(np.radians(lat))
    land = z > 0
    ice = (lat < -60) | ((lat > 59) & (lon > -75) & (lon < -10) & land)
    qs = (0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95, 0.99)
    out = {"url": url, "sha256": hashlib.sha256(raw).hexdigest(), "samples": int(z.size)}
    out["land_fraction"] = float(w[land].sum() / w.sum())
    for key, m in (("land", land), ("land_no_ice", land & ~ice), ("ocean", ~land)):
        out[key] = {
            "mean_m": float((z[m] * w[m]).sum() / w[m].sum()),
            "quantiles": dict(
                zip(
                    [f"p{int(q * 100):02d}" for q in qs],
                    weighted_quantiles(z[m], w[m], qs),
                    strict=True,
                )
            ),  # fmt: skip
            "percentiles_1_99": [
                round(v, 1) for v in weighted_quantiles(z[m], w[m], np.arange(1, 100) / 100.0)
            ],
        }
    return out


def hypsometry_w1(z_land, ref_percentiles) -> float:
    """Wasserstein-1 distance (m) between a land height sample and a reference given by its
    1..99 percentiles (the mean |quantile difference| over the 1-99 % range)."""
    q = np.quantile(np.asarray(z_land, np.float64), np.arange(1, 100) / 100.0)
    return float(np.mean(np.abs(q - np.asarray(ref_percentiles, np.float64))))


def build_reference(stride: int = 2, windows=WINDOWS, spacings=SPACINGS_KM, log=print):
    """Offline: download every window, resample, compute metrics, write the JSON."""
    import datetime

    out = {
        "source": "ETOPO1 (NOAA NCEI) via NOAA CoastWatch ERDDAP dataset etopo180",
        "built": datetime.date.today().isoformat(),
        "stride_arcmin": stride,
        "method": "sinusoidal equal-area projection, nearest-hex area mean, land = z > 0",
        "windows": {},
        "global": global_hypsometry(),
    }
    pooled: dict[str, list] = {f"{sp:.0f}": [] for sp in spacings}
    for w in windows:
        lat, lon, z, sha, url = download_window(w, stride)
        rec = {
            "family": w.family,
            "name_ru": w.name_ru,
            "lat": list(w.lat),
            "lon": list(w.lon),
            "url": url,
            "sha256": sha,
            "samples": int(z.size),
            "by_spacing": {},
        }
        for sp in spacings:
            lay, zh, _ = resample_to_hexes(lat, lon, z, sp)
            f = hex_fields(zh, zh > 0, lay)
            rec["by_spacing"][f"{sp:.0f}"] = metrics(zh, zh > 0, lay, fields=f)
            pooled[f"{sp:.0f}"].append(f)
        out["windows"][w.key] = rec
        log(f"{w.key}: {z.size} samples")
    out["relief_given_elevation"] = {sp: conditional(fl) for sp, fl in pooled.items()}
    out["platform_relief_given_elevation"] = {
        sp: conditional(fl, PLATFORM_BINS_M, platform_only=True) for sp, fl in pooled.items()
    }
    DATA_FILE.parent.mkdir(parents=True, exist_ok=True)
    DATA_FILE.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    return out


def load_reference() -> dict:
    return json.loads(DATA_FILE.read_text())


if __name__ == "__main__":  # pragma: no cover - offline tool
    build_reference()
