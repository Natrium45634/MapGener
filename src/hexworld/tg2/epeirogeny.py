"""TG2 M2: epeirogeny - slow vertical motions of platforms during landscape evolution.

Why: against the ETOPO1 reference (``earthref``) the platforms of generated worlds are a
single table. On Earth, land at least 300 km from any mountain (> 1500 m) is 47 % lowland
(0-200 m), 42 % 200-500 m and 10 % 500-1000 m, and its local relief grows with height
(R50 = 81 / 176 / 288 m at 25 km). In the 500x300 world wxUm02dp 72-79 % of such land
sits at 500-1000 m with R50 ~100 m. Erosion alone cannot fix that: a uniform table is cut
uniformly.

Physics: intraplate vertical motions of 10-50 m/Myr over 300-2000 km (dynamic topography,
lithospheric flexure, thermal subsidence of old rifts: the West Siberian, Michigan or
Congo basins, the Ozark, Aldan or Anabar arches). Rising arches are dissected by rivers;
subsiding basins collect the sediment and become flat lowlands. So the realistic
correlation "higher platform -> more relief, lowland -> flat plain" *emerges* from the
erosion model instead of being painted on.

Subsiding basins: the field gives the tectonic (air-loaded) part only; the sediment load
adds the rest through the flexure of ``tg2.erosion`` (see ``subsidence_factor``), so a
basin that is fed sinks and fills, a starved one stays shallow.

The rate field is a band-limited Gaussian random field (wavelengths ``lambda_min`` to
``lambda_max``, a red spectrum) with zero mean over land, scaled to ``rms_m_myr``. Old
cratons (crust age > 1.5 Ga, thick lithosphere) move less and only at long wavelengths;
the field fades towards the coast, so the shoreline is not moved (dynamic coastlines are a
later milestone). Deterministic: the RNG stream ``tg2/epeirogeny`` of the world seed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..rng import Stream


@dataclass(frozen=True)
class EpeirogenyParams:
    rms_m_myr: float = 12.0  # rms rate over platforms
    lambda_min_km: float = 300.0
    lambda_max_km: float = 2000.0
    spectral_slope: float = 1.0  # amplitude ~ lambda^slope inside the band (red)
    coast_taper_km: float = 250.0  # 0 at the coast, full inland
    craton_age_ma: float = 1500.0  # older crust moves at craton_factor
    craton_factor: float = 0.6
    craton_lambda_min_km: float = 600.0
    # Subsidence is prescribed as *tectonic* (air-loaded) subsidence: the sediment that
    # fills a basin adds its own isostatic subsidence through the flexure of the erosion
    # model (x ~2 for rho_s / rho_m). An empty basin therefore sinks only by the tectonic
    # part, (rho_m - rho_s) / rho_m ~ 0.3 of a filled one, as in backstripping.
    subsidence_factor: float = 0.3


def _band_field(shape, dx_km, dy_km, lmin, lmax, slope, rng_normal):
    """Unit-rms Gaussian field on a rectangular grid, band-limited in wavelength."""
    h, w = shape
    # pad to avoid wrap-around correlation between opposite window edges
    ph = int(2 ** math.ceil(math.log2(h + int(lmax / dy_km) + 1)))
    pw = int(2 ** math.ceil(math.log2(w + int(lmax / dx_km) + 1)))
    noise = rng_normal(ph * pw).reshape(ph, pw)
    ky = np.fft.fftfreq(ph, d=dy_km)
    kx = np.fft.rfftfreq(pw, d=dx_km)
    k = np.hypot(ky[:, None], kx[None, :])
    lam = np.where(k > 0, 1.0 / np.maximum(k, 1e-12), np.inf)

    # smooth band edges (raised cosine over a factor of 1.5 in wavelength)
    def edge(x):
        return np.clip(0.5 - 0.5 * np.cos(np.pi * np.clip(x, 0.0, 1.0)), 0.0, 1.0)

    lo = edge(np.log(lam / lmin) / math.log(1.5) + 1.0)
    hi = edge(np.log(lmax / np.where(np.isfinite(lam), lam, lmax * 10)) / math.log(1.5) + 1.0)
    amp = lo * hi * np.where(np.isfinite(lam), (lam / lmax) ** slope, 0.0)
    f = np.fft.irfft2(np.fft.rfft2(noise) * amp, s=(ph, pw))[:h, :w]
    s = f.std()
    return f / s if s > 0 else f


def rate_field(
    seed: str,
    layout,
    land,
    coast_km,
    crust_age_ma=None,
    p: EpeirogenyParams | None = None,
):
    """Epeirogenic rock-uplift rate, m/yr, per hex (flat array). ``coast_km`` is the
    distance from the sea of every land hex; sea hexes get 0."""
    p = EpeirogenyParams() if p is None else p
    shape = (layout.height, layout.width)
    land = np.asarray(land, bool).ravel()
    if p.rms_m_myr <= 0 or not land.any():
        return np.zeros(land.size)
    dx = 1.5 * layout.radius
    dy = layout.spacing_km
    st = Stream(seed, "tg2/epeirogeny")
    young = _band_field(
        shape, dx, dy, p.lambda_min_km, p.lambda_max_km, p.spectral_slope,
        st.child("platform").normal,
    ).ravel()  # fmt: skip
    old = _band_field(
        shape, dx, dy, p.craton_lambda_min_km, p.lambda_max_km, p.spectral_slope,
        st.child("craton").normal,
    ).ravel()  # fmt: skip
    if crust_age_ma is None:
        wc = np.zeros(land.size)
    else:
        age = np.nan_to_num(np.asarray(crust_age_ma, np.float64).ravel(), nan=0.0)
        wc = np.clip((age - 0.6 * p.craton_age_ma) / (0.4 * p.craton_age_ma), 0.0, 1.0)
    field = (1.0 - wc) * young + wc * p.craton_factor * old
    taper = np.clip(np.asarray(coast_km, np.float64).ravel() / max(p.coast_taper_km, 1e-9), 0, 1)
    taper = taper * taper * (3.0 - 2.0 * taper)
    field = np.where(land, field * taper, 0.0)
    # zero mean over land: epeirogeny redistributes, it does not lift the continent
    wt = np.where(land, taper, 0.0)
    if wt.sum() > 0:
        field = np.where(land, field - taper * (field * wt).sum() / (taper * wt).sum(), 0.0)
    rms = math.sqrt(float((field[land] ** 2).mean())) if land.any() else 0.0
    if rms > 0:
        field = field * (p.rms_m_myr / rms)
    field = np.where(field < 0, p.subsidence_factor * field, field)
    return field * 1e-6  # m/Myr -> m/yr


def coast_distance_km(graph, land, spacing_km: float, max_steps: int = 400):
    """Hex-graph distance from the sea (BFS over neighbours), km; sea = 0."""
    land = np.asarray(land, bool)
    d = np.where(land, np.inf, 0.0)
    nbr = graph.nbr
    valid = nbr >= 0
    j = np.maximum(nbr, 0)
    for _ in range(max_steps):
        nd = np.where(valid, d[j], np.inf).min(axis=1) + spacing_km
        new = np.where(land, np.minimum(d, nd), 0.0)
        if np.array_equal(new, d):
            break
        d = new
    return np.where(np.isfinite(d), d, max_steps * spacing_km)
