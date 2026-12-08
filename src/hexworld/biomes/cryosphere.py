"""LEGACY cryosphere kernel of TZ 5.0 (snow - firn - ice per unit, light ice flow).

Since CRYO-FIX-01 (Cryosphere Unification 3.0) the pipeline does **not** run this kernel:
the land cryosphere is owned by :mod:`hexworld.cryo` (one state, one revision). What is still
used from here are the stateless helpers (:func:`month_step` for the seasonal snow
diagnostic, :func:`sublimation_potential`, :func:`close_off_age`). :func:`run_cryosphere`,
:func:`flow_step` and :func:`facet_cover` are kept only to replay the pre-unification
baseline (``tools/cryo_audit``); its end-of-run ``equilibrium_retreat`` is the unbooked sink
D1 of the audit and must not be used for new worlds.

Snow - firn - glacier ice: three mass reservoirs with memory, and a light ice flow (TZ 5.0, 10).

Reservoirs per dry terrain unit, all in **mm water equivalent on the plan area of the unit**:

* ``snow`` - this year's snow (seasonal pack);
* ``firn`` - snow that survived at least one melt season, with a mass-weighted age (years) and
  a density from the age (``rho = rho_ice - (rho_ice - rho_snow) exp(-age / tau(T))`` [А]);
  firn older than the pore close-off age becomes ice (see :func:`year_end`);
* ``ice`` - glacier ice; thickness ``H = ice / 1000 * rho_w / rho_ice`` (m).

Each month (the year starts after the locally warmest month, so a melt season is never cut
in two): snowfall by a smooth air-temperature phase, sublimation (a share of PET in freezing
months), degree-day melt taken from snow, then firn, then ice (``k_ice > k_snow``); melt and
rain leave as runoff. At the year end the surviving snow becomes firn; firn whose density
reached the close-off density turns into ice. **Every transfer moves mass, none creates it**:
``M_end = M_start + snowfall - melt - sublimation + flux_in - flux_out`` per unit and per
hex (``mass_audit``).

Ice flow [А, regional_lite]: the ice of a hex (area-weighted over its dry units) flows on the
hex graph by the shallow-ice diffusion ``dH/dt = b/rho_i - div q``, ``q = -D grad s``,
``D = Gamma H^5 |grad s|^2`` (Glen n = 3, ``Gamma = 2A(rho g)^3 / 5``), explicit steps with
a capped ``D`` (stability; flagged), double-buffered (order free). Mass leaving one hex enters
its neighbour exactly. A short spin-up cannot grow a kilometre-thick ice sheet; a cold, snowy
region may start from a documented **seeded paleoclimate ice** (``ice_initial_condition``),
which then follows the present balance (it shrinks where the balance is negative).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..stages.environment import MONTH_DAYS, positive_degree_days

RHO_W = 1000.0
RHO_ICE = 917.0
RHO_SNOW = 350.0
RHO_CLOSE = 830.0
SECONDS_YR = 365.25 * 86400.0


@dataclass(frozen=True)
class CryoParams:
    spinup_years: int = 100
    snow_t_c: float = -1.0
    rain_t_c: float = 2.0
    k_snow_mm: float = 3.5  # mm w.e. per degC day
    k_ice_mm: float = 7.0
    daily_sd_c: float = 4.0
    sublimation_share: float = 0.12  # of PET in freezing months
    firn_tau_yr: float = 15.0  # densification time scale at 0 degC [П]
    paleo_ice: bool = True
    paleo_t_c: float = -9.0  # mean annual T below which a seeded paleo ice may exist [П]
    paleo_h_m: float = 1800.0
    glen_a_pa3_yr: float = 1.0e-16  # Glen A (Pa^-3 a^-1), about -10 degC ice
    flow: bool = True
    flow_every_years: int = 1
    # after the spin-up, ice that still thins (surface balance + ice inflow < 0) is a relic
    # of the seed, not ice the present climate keeps: it retreats to the equilibrium
    # extent. A 100-year spin-up cannot melt a seeded 1.3 km sheet, so without this the
    # seed decided the glaciers: ice on mountains with 17 mm/yr of snow, whole hexes
    # glaciated down to the valley floors (TG2-18, world #21)
    equilibrium_retreat: bool = True
    retreat_tolerance_mm_yr: float = 1.0


def _phase(t):
    x = np.clip((t - (-1.0)) / 3.0, 0.0, 1.0)
    return 1.0 - x * x * (3.0 - 2.0 * x)  # snow share


def ice_thickness_m(ice_swe_mm):
    return np.asarray(ice_swe_mm, dtype=np.float64) / 1000.0 * RHO_W / RHO_ICE


def firn_density(age_yr, t_mean_c, tau0=15.0):
    tau = np.clip(tau0 * np.exp(-0.05 * np.asarray(t_mean_c, dtype=np.float64)), 3.0, 200.0)
    return RHO_ICE - (RHO_ICE - RHO_SNOW) * np.exp(-np.asarray(age_yr, dtype=np.float64) / tau)


def sublimation_potential(t_m, rh_m, wind_ms, z_m, days=None, c_e: float = 1.5e-3):
    """Monthly potential sublimation of a snow / ice surface (mm w.e.), bulk-aerodynamic.

    ``E = rho_a C_E U (q_sat,ice(T_s) - q_a)`` with the surface at ``T_s = min(T, 0)``, the air
    humidity ``rh`` (over water) at the air temperature and the pressure of the height
    (scale height 8.4 km). ``C_E`` 1.5e-3 is the neutral-to-stable 2 m transfer coefficient
    over snow [Л: Andreas 1987; Box & Steffen 2001]. Dry, windy, moderately cold air
    sublimates 100-300 mm/yr (Tien Shan, Pamir, the dry Andes), humid maritime air a few tens,
    very cold air little (the saturation deficit vanishes) [Л: Wagnon et al. 2003; MacDonell
    et al. 2013]. Replaces the earlier 12 % of a crop PET in freezing months, which gave a cold
    dry plateau almost no sublimation and inherited PET outliers.
    """
    t = np.asarray(t_m, dtype=np.float64)
    rh = np.clip(np.asarray(rh_m, dtype=np.float64), 0.0, 1.0)
    u = np.maximum(np.asarray(wind_ms, dtype=np.float64), 0.5)
    p_hpa = 1013.25 * np.exp(-np.maximum(np.asarray(z_m, dtype=np.float64), 0.0) / 8400.0)
    ts = np.minimum(t, 0.0)
    e_ice = 6.112 * np.exp(22.46 * ts / (272.62 + ts))  # Magnus over ice, hPa
    e_air = rh * 6.112 * np.exp(17.62 * t / (243.12 + t))  # over water, hPa
    dq = np.maximum(0.622 * (e_ice - e_air) / p_hpa, 0.0)  # kg/kg
    rho_a = 1.225 * p_hpa / 1013.25
    if days is None:
        days = np.asarray(MONTH_DAYS, dtype=np.float64)
    days = np.asarray(days, dtype=np.float64).reshape((-1,) + (1,) * (t.ndim - 1))
    return rho_a * c_e * u * dq * 86400.0 * days  # kg/m2 = mm w.e.


def month_step(state, p, t, pet, days, cp: CryoParams, sub_pot=None):
    """One month for every unit; returns the fluxes (mm w.e.). Mass is conserved exactly.

    ``sub_pot`` (mm, this month) is the bulk-aerodynamic sublimation potential when the
    humidity and wind are known; otherwise ``sublimation_share`` of PET in freezing months.
    """
    snow, firn, ice = state["snow"], state["firn"], state["ice"]
    snowfall = p * _phase(t)
    rain = p - snowfall
    snow = snow + snowfall
    if sub_pot is None:
        sub_pot = np.where(t < 0.0, cp.sublimation_share * pet, 0.0)
    sub = np.minimum(sub_pot, snow)
    snow = snow - sub
    # bare firn and ice sublimate too once the snow is gone (the dry Andes, blue-ice areas):
    # without it a cold desert never lost a seeded ice cap (TG2-18)
    left_s = sub_pot - sub
    s_firn = np.minimum(left_s, firn)
    firn = firn - s_firn
    s_ice = np.minimum(left_s - s_firn, ice)
    ice = ice - s_ice
    sub = sub + s_firn + s_ice
    pdd = positive_degree_days(t, cp.daily_sd_c, days)
    pot = cp.k_snow_mm * pdd
    m_snow = np.minimum(snow, pot)
    snow = snow - m_snow
    left = np.where(pot > 0, 1.0 - m_snow / np.maximum(pot, 1e-12), 0.0)  # unused energy share
    m_firn = np.minimum(firn, left * pot)
    firn = firn - m_firn
    left2 = np.where(pot > 0, left - m_firn / np.maximum(pot, 1e-12), 0.0)
    m_ice = np.minimum(ice, np.clip(left2, 0, None) * pdd * cp.k_ice_mm)
    ice = ice - m_ice
    state["snow"], state["firn"], state["ice"] = snow, firn, ice
    melt = m_snow + m_firn + m_ice
    return {"snowfall": snowfall, "rain": rain, "sublimation": sub, "melt": melt,
            "ice_melt": m_ice, "runoff": rain + melt}  # fmt: skip


def close_off_age(t_mean_c, tau0=15.0):
    """Firn age (years) at which the density reaches the pore close-off ``RHO_CLOSE``."""
    tau = np.clip(tau0 * np.exp(-0.05 * np.asarray(t_mean_c, dtype=np.float64)), 3.0, 200.0)
    return tau * np.log((RHO_ICE - RHO_SNOW) / (RHO_ICE - RHO_CLOSE))


def year_end(state, t_mean, cp: CryoParams):
    """Surviving snow -> firn (age 0), firn ages, its oldest part becomes ice.

    The firn column is one reservoir with a mass-weighted mean age; under steady
    accumulation its mass is spread evenly over ages ``0 .. 2 * mean`` [А]. The share older
    than the close-off age (density ``RHO_CLOSE``) turns into glacier ice each year, and the
    remaining firn keeps the mean age of the younger part. Mass moves, none is created.
    """
    snow, firn, age = state["snow"], state["firn"], state["firn_age"]
    total = firn + snow
    age = np.where(total > 0, firn * (age + 1.0) / np.maximum(total, 1e-12), 0.0)
    firn = total
    t_c = close_off_age(t_mean, cp.firn_tau_yr)
    span = 2.0 * age
    share = np.where(span > t_c, 1.0 - t_c / np.maximum(span, 1e-12), 0.0)
    to_ice = firn * np.clip(share, 0.0, 1.0)
    firn = firn - to_ice
    age = np.where(to_ice > 0, np.minimum(age, 0.5 * t_c), age)
    state["ice"] = state["ice"] + to_ice
    state["snow"] = np.zeros_like(snow)
    state["firn"], state["firn_age"] = firn, age
    return to_ice


def flow_step(h_ice_m, z_bed_m, nbr, spacing_km, glen_a, dt_yr):
    """Shallow-ice diffusion of hex ice thickness on the hex graph; returns the new H (m).

    Fluxes are computed for every edge once (antisymmetric), so what leaves a hex enters its
    neighbour: the total volume is conserved exactly (no ice leaves the graph). ``D`` is
    capped for an explicit stable step; the cap is reported by the caller.
    """
    L = spacing_km * 1000.0
    gamma = 2.0 * glen_a * (RHO_ICE * 9.81) ** 3 / 5.0
    h = np.asarray(h_ice_m, dtype=np.float64)
    s = z_bed_m + h
    n = h.size
    dh = np.zeros(n)
    d_cap = 0.08 * L * L / max(dt_yr, 1e-9)
    capped = 0
    for k in range(3):  # each undirected edge once: directions 0..2 of the six
        j = nbr[:, k]
        ok = (j >= 0) & ((h > 0) | (h[np.maximum(j, 0)] > 0))
        i = np.nonzero(ok)[0]
        jj = j[i]
        grad = (s[jj] - s[i]) / L
        hm = 0.5 * (h[i] + h[jj])
        d = gamma * hm**5 * grad * grad
        capped += int((d > d_cap).sum())
        d = np.minimum(d, d_cap)
        # flux from the higher surface to the lower one (volume per unit area of a hex)
        q = d * grad / L * dt_yr * (2.0 / 3.0)
        # never take more ice than the donor has (a margin hex can empty, not go negative)
        donor_h = np.where(q > 0, h[jj], h[i])
        q = np.sign(q) * np.minimum(np.abs(q), 0.25 * donor_h)
        np.add.at(dh, i, q)
        np.add.at(dh, jj, -q)
    return np.maximum(h + dh, 0.0), capped


@dataclass
class CryoResult:
    unit: dict  # per unit arrays
    hex: dict  # per hex arrays
    summary: dict


def run_cryosphere(units_hex, weights, dry, t_m, p_m, pet_m, z_hex, nbr, spacing_km,
                   n_hex, cp: CryoParams, seed_ice_hex=None, progress=None,
                   sub_m=None):  # fmt: skip
    """Spin the snow / firn / ice reservoirs up on the dry units of every hex.

    ``t_m, p_m, pet_m``: (12, U). ``seed_ice_hex`` (n_hex,) optional initial ice thickness (m)
    of the paleo scenario. Returns per-unit and per-hex results with a mass audit.
    """
    U = units_hex.size
    w = np.where(dry, weights, 0.0)
    hex_w = np.bincount(units_hex, weights=w, minlength=n_hex)
    state = {"snow": np.zeros(U), "firn": np.zeros(U), "firn_age": np.zeros(U), "ice": np.zeros(U)}
    seeded_hex = np.zeros(n_hex, dtype=bool)
    if seed_ice_hex is not None:
        seed_mm = np.asarray(seed_ice_hex, dtype=np.float64)[units_hex] * RHO_ICE / RHO_W * 1000.0
        state["ice"] = np.where(dry, seed_mm, 0.0)
        seeded_hex = (np.asarray(seed_ice_hex) > 0) & (hex_w > 0)
    mass0 = _total(state)
    t_mean = t_m.mean(axis=0)
    start = (np.argmax(t_m, axis=0) + 1) % 12  # the year starts after the warmest month
    order = (start[None, :] + np.arange(12)[:, None]) % 12  # (12, U) month index
    cols = np.arange(U)
    acc = {
        k: np.zeros(U) for k in ("snowfall", "rain", "sublimation", "melt", "ice_melt", "runoff")
    }
    flux_net = np.zeros(U)
    capped_total = 0
    last_year = {}
    snow_monthly_last = np.zeros((12, U))
    for year in range(cp.spinup_years):
        if progress is not None and year % 5 == 0:
            progress(year / max(cp.spinup_years, 1))
        year_acc = {k: np.zeros(U) for k in acc}
        for step in range(12):
            mi = order[step]
            fl = month_step(state, p_m[mi, cols], t_m[mi, cols], pet_m[mi, cols],
                            MONTH_DAYS[mi], cp,
                            None if sub_m is None else sub_m[mi, cols])  # fmt: skip
            for k in year_acc:
                year_acc[k] += fl[k]
            if year == cp.spinup_years - 1:
                snow_monthly_last[mi, cols] = state["snow"] + state["firn"] + state["ice"]
        to_ice = year_end(state, t_mean, cp)
        del to_ice
        if cp.flow and (year % cp.flow_every_years == 0):
            # hex mean ice (m) -> flow -> back to the units in proportion (mass exact)
            ice_mm_hex = np.bincount(units_hex, weights=w * state["ice"], minlength=n_hex)
            h_hex = np.where(hex_w > 0, ice_thickness_m(ice_mm_hex / np.maximum(hex_w, 1e-12)), 0.0)
            if (h_hex > 0).any():
                h_new, capped = flow_step(h_hex, z_hex, nbr, spacing_km, cp.glen_a_pa3_yr,
                                          float(cp.flow_every_years))  # fmt: skip
                # ice cannot flow into a hex without dry land: keep it where it was
                h_new = np.where(hex_w > 0, h_new, 0.0)
                lost = (h_hex - h_new)[hex_w <= 0].sum() if (hex_w <= 0).any() else 0.0
                del lost
                capped_total += capped
                d_mm = (h_new - h_hex) * RHO_ICE / RHO_W * 1000.0  # per unit area of the hex
                old_hex_mm = np.where(hex_w > 0, ice_mm_hex / np.maximum(hex_w, 1e-12), 0.0)
                gain = np.where(dry, d_mm[units_hex], 0.0)
                # removal in proportion to each unit's ice; addition spread evenly over dry units
                ratio = np.where(old_hex_mm > 0, d_mm / np.maximum(old_hex_mm, 1e-12), 0.0)
                take = np.where(d_mm[units_hex] < 0, state["ice"] * ratio[units_hex], 0.0)
                add = np.where(d_mm[units_hex] > 0, gain, 0.0)
                delta = np.where(dry, take + add, 0.0)
                state["ice"] = np.maximum(state["ice"] + delta, 0.0)
                flux_net += delta
        for k in acc:
            acc[k] += year_acc[k]
        last_year = year_acc
    years = max(cp.spinup_years, 1)
    retreat = np.zeros(U)
    if cp.equilibrium_retreat and cp.spinup_years > 0:
        bal = last_year["snowfall"] - last_year["melt"] - last_year["sublimation"]
        # ice flow of the last year: the mean over the spin-up (flux_net / years) mixes in
        # the early redistribution of the seed
        thinning = bal + flux_net / years
        dead = (state["ice"] > 0.0) & (thinning < -cp.retreat_tolerance_mm_yr)
        retreat = np.where(dead, state["ice"], 0.0)
        state["ice"] = state["ice"] - retreat
    mass1 = _total(state)
    resid = mass1 - (
        mass0 + acc["snowfall"] - acc["melt"] - acc["sublimation"] + flux_net - retreat
    )
    ice_m = ice_thickness_m(state["ice"])
    rho = firn_density(state["firn_age"], t_mean, cp.firn_tau_yr)
    balance = last_year.get("snowfall", np.zeros(U)) - last_year.get("melt", np.zeros(U)) - \
        last_year.get("sublimation", np.zeros(U))  # fmt: skip

    def hex_mean(v):
        tot = np.bincount(units_hex, weights=w * v, minlength=n_hex)
        return np.where(hex_w > 0, tot / np.maximum(hex_w, 1e-12), 0.0)

    unit = {
        "snow_max_mm": snow_monthly_last.max(axis=0),
        "snow_months": (snow_monthly_last >= 5.0).sum(axis=0).astype(np.int8),
        "firn_swe_mm": state["firn"],
        "firn_age_yr": state["firn_age"],
        "firn_density_kg_m3": np.where(state["firn"] > 0, rho, np.nan),
        "ice_swe_mm": state["ice"],
        "ice_thickness_m": ice_m,
        "annual_balance_mm": balance,
        "annual_melt_mm": last_year.get("melt", np.zeros(U)),
        "annual_sublimation_mm": last_year.get("sublimation", np.zeros(U)),
        "annual_snowfall_mm": last_year.get("snowfall", np.zeros(U)),
        "ice_flux_net_mm_yr": flux_net / years,
        "ice_retreat_mm": retreat,
    }
    hx = {
        "ice_thickness_m": hex_mean(ice_m),
        "firn_swe_mm": hex_mean(state["firn"]),
        "annual_balance_mm": hex_mean(balance),
        "seeded_paleo_ice": seeded_hex,
    }
    total_snowfall = float((w * acc["snowfall"]).sum())
    summary = {
        "spinup_years": int(cp.spinup_years),
        "mass_residual_mm_max": float(np.abs(resid).max()) if U else 0.0,
        "flow_d_capped_edges": int(capped_total),
        "ice_hexes": int((hx["ice_thickness_m"] > 10.0).sum()),
        "max_ice_thickness_m": float(hx["ice_thickness_m"].max()) if n_hex else 0.0,
        "seeded_paleo_ice_hexes": int(seeded_hex.sum()),
        "total_snowfall_area_mm": total_snowfall,
        # relic seed ice removed by the equilibrium retreat (area-weighted mm w.e.)
        "equilibrium_retreat_area_mm": float((w * retreat).sum()),
        "equilibrium_retreat_units": int((retreat > 0).sum()),
    }
    return CryoResult(unit=unit, hex=hx, summary=summary)


def _total(state):
    return state["snow"] + state["firn"] + state["ice"]


def paleo_seed(t_annual_hex, snowfall_hex_mm, land, cp: CryoParams):
    """Seeded paleoclimate ice thickness (m) of cold, snowy land [А, documented scenario].

    Only where the present mean annual T is below ``paleo_t_c`` **and** snow falls
    (> 50 mm/yr): latitude alone or a dry cold desert does not seed ice.
    """
    if not cp.paleo_ice:
        return np.zeros_like(t_annual_hex)
    cold = np.clip((cp.paleo_t_c - t_annual_hex) / 10.0, 0.0, 1.0)
    wet = np.clip((snowfall_hex_mm - 50.0) / 250.0, 0.0, 1.0)
    return np.where(land, cp.paleo_h_m * np.sqrt(cold) * wet, 0.0)


# -- sub-unit glacier cover (TG2 log 1.27, glacier audit) -----------------------------------------
@dataclass(frozen=True)
class FacetParams:
    """Sub-unit glacier cover: hypsometric and aspect facets of one terrain unit.

    A terrain unit is 1-4 per hex in mountains, so a unit-level "ice / no ice" made the hex
    glacier cover near-binary, and the aspect never mattered (the unit radiation spread inside
    a hex is ~0.1 MJ/m2/day). Each unit is split into 3 x 3 facets: elevation offsets by the
    3-point Gauss-Hermite rule on the sub-unit height spread, and poleward / level /
    equatorward slopes.
    """

    lapse_k_per_m: float = -0.0065  # [Л] standard environmental lapse rate
    # facet slope from the sub-hex height spread: tan(s) = sigma / L, L ~ 800 m makes an
    # alpine 23 km cell (ETOPO sigma 400-600 m) 27-37 deg facets [П]
    slope_length_m: float = 800.0
    slope_max_deg: float = 40.0
    # radiative share of the melt energy of mid-latitude glaciers [Л: Ohmura 2001, J. Appl.
    # Meteor. 40] - the degree-day factor of a facet scales with its clear-sky radiation
    radiative_share: float = 0.6
    # accumulation-area ratio of glaciers in balance [Л: Dyurgerov, Meier & Bahr 2009, AAR0 0.58]
    aar: float = 0.58
    # a facet whose snow survives the summer but gains less than this a year is a perennial
    # snowfield (snow patch), not the accumulation area of a glacier [П]
    glacier_min_balance_mm: float = 30.0
    # glacier volume-area scaling V = c A^gamma (km^3, km^2) [Л: Bahr, Meier & Peckham 1997;
    # Bahr, Pfeffer & Kaser 2015]: the area that the unit's perennial ice and firn can cover
    va_c_km: float = 0.034
    va_gamma: float = 1.375


_GH_DZ = np.array([-np.sqrt(3.0), 0.0, np.sqrt(3.0)])  # 3-point Gauss-Hermite nodes (in sigma)
_GH_W = np.array([1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0])
_ASPECT_W = np.array([0.25, 0.5, 0.25])  # poleward, level / east-west, equatorward


def _crossing_u(bal, level):
    """Standardised height (in sigma) where the node balances ``bal`` (3, N) cross ``level``.

    Piecewise-linear between the Gauss-Hermite nodes, linear extrapolation beyond them; the
    highest crossing is taken. +inf: nowhere above the level, -inf: everywhere.
    """
    u = _GH_DZ
    b0, b1, b2 = bal
    with np.errstate(divide="ignore", invalid="ignore"):
        s_lo = (b1 - b0) / (u[1] - u[0])
        s_hi = (b2 - b1) / (u[2] - u[1])
        seg_hi = u[1] + (level - b1) / np.where(b2 != b1, b2 - b1, 1.0) * (u[2] - u[1])
        seg_lo = u[0] + (level - b0) / np.where(b1 != b0, b1 - b0, 1.0) * (u[1] - u[0])
        ext_hi = np.where(s_hi > 0, u[2] + (level - b2) / np.where(s_hi > 0, s_hi, 1.0), np.inf)
        ext_lo = np.where(s_lo > 0, u[0] - (b0 - level) / np.where(s_lo > 0, s_lo, 1.0), -np.inf)
    return np.select([b2 < level, b1 < level, b0 < level], [ext_hi, seg_hi, seg_lo], default=ext_lo)


def _share_above(u, ndtr, cut: float = 3.0):
    """Share of a normal height distribution truncated at +/-``cut`` sigma above ``u``."""
    lo = ndtr(-cut)
    return np.clip((ndtr(-u) - lo) / (1.0 - 2.0 * lo), 0.0, 1.0)


def facet_balance(t_m, p_m, pet_m, start, k_factor, cp: CryoParams, sub_m=None):
    """Climatological one-year surface balance of a glacier surface (mm w.e.), per element.

    Starts with no snow after the warmest month; ice under the snow is unlimited, so a negative
    result is the ice melt of an ablation surface and a positive one the snow that survived
    the summer. ``k_factor`` (12, N) scales the degree-day factors (radiation).
    """
    n = t_m.shape[1]
    cols = np.arange(n)
    snow = np.zeros(n)
    bal = np.zeros(n)
    for step in range(12):
        mi = (start + step) % 12
        t = t_m[mi, cols]
        p = p_m[mi, cols]
        sf = p * _phase(t)
        snow = snow + sf
        if sub_m is None:
            sub_pot = np.where(t < 0.0, cp.sublimation_share * pet_m[mi, cols], 0.0)
        else:
            sub_pot = sub_m[mi, cols]
        sub = np.minimum(sub_pot, snow)
        snow = snow - sub
        # a bare ice surface sublimates too (blue ice of a dry ablation area)
        sub_ice = np.where(snow <= 0.0, sub_pot - sub, 0.0)
        pdd = positive_degree_days(t, cp.daily_sd_c, np.asarray(MONTH_DAYS, dtype=float)[mi])
        kf = k_factor[mi, cols]
        pot = cp.k_snow_mm * kf * pdd
        m_snow = np.minimum(snow, pot)
        snow = snow - m_snow
        left = np.where(pot > 0, 1.0 - m_snow / np.maximum(pot, 1e-12), 0.0)
        m_ice = left * cp.k_ice_mm * kf * pdd
        bal += sf - sub - sub_ice - m_snow - m_ice
    return bal


def facet_cover(t_m, p_m, pet_m, lat_deg, sigma_m, unit_area_km2, perennial_mm,
                cp: CryoParams, fp: FacetParams | None = None, rh_m=None, wind_ms=None,
                z_m=None):  # fmt: skip
    """Glacier and perennial-snowfield cover fractions of terrain units (0..1).

    ``t_m, p_m, pet_m`` (12, N) unit monthly climate; ``sigma_m`` sub-unit height spread;
    ``perennial_mm`` the unit's perennial ice + firn (mm w.e.) from the reservoir spin-up.

    * climate cover: the facets with a glacier balance >= ``glacier_min_balance_mm`` are the
      accumulation area; a glacier in balance covers ``accumulation / AAR`` (its tongue
      reaches into the lower facets);
    * mass cover: the area the unit's ice and firn would cover by volume-area scaling (a
      valley tongue fed by ice flow, an ice cap, an ice sheet);
    * glacier = max of the two; perennial snowfield = facets with a small positive balance
      outside the glacier.
    """
    from scipy.special import ndtr

    from ..topoclimate.solar import REPRESENTATIVE_DOY, ra_analytic, ra_ns_slope

    fp = fp or FacetParams()
    t_m = np.asarray(t_m, dtype=np.float64)
    n = t_m.shape[1]
    out_g = np.zeros(n)
    out_s = np.zeros(n)
    acc_share = np.zeros(n)
    if n == 0:
        return {"glacier": out_g, "snowfield": out_s, "accumulation": acc_share,
                "climate": out_g.copy(), "mass": out_g.copy()}  # fmt: skip
    lat = np.asarray(lat_deg, dtype=np.float64)
    sig = np.maximum(np.asarray(sigma_m, dtype=np.float64), 0.0)
    hemi = np.where(lat >= 0.0, 1.0, -1.0)
    s_deg = np.minimum(np.degrees(np.arctan(sig / fp.slope_length_m)), fp.slope_max_deg)
    start = (np.argmax(t_m, axis=0) + 1) % 12
    ra0 = np.stack([ra_analytic(np.radians(lat), REPRESENTATIVE_DOY[m, 1]) for m in range(12)])
    for a_k, a_w in zip((1.0, 0.0, -1.0), _ASPECT_W, strict=True):
        if a_k == 0.0:
            kf = np.ones((12, n))
        else:
            lat_eq = np.clip(lat + a_k * hemi * s_deg, -90.0, 90.0)
            ra = np.stack([ra_ns_slope(np.radians(lat), np.radians(lat_eq),
                                       REPRESENTATIVE_DOY[m, 1]) for m in range(12)])  # fmt: skip
            ratio = np.where(ra0 > 0.5, ra / np.maximum(ra0, 1e-9), 1.0)
            kf = 1.0 - fp.radiative_share + fp.radiative_share * np.clip(ratio, 0.0, 3.0)
        bal = []
        for dz_k in _GH_DZ:
            t_f = t_m + fp.lapse_k_per_m * dz_k * sig[None, :]
            sub_f = None
            if rh_m is not None and wind_ms is not None and z_m is not None:
                sub_f = sublimation_potential(t_f, rh_m, wind_ms, z_m + dz_k * sig)
            bal.append(facet_balance(t_f, p_m, pet_m, start, kf, cp, sub_f))
        bal = np.stack(bal)
        # continuous hypsometry: the share of a normal height distribution above the height
        # where the balance crosses the threshold (piecewise-linear between the nodes)
        above_g = _share_above(_crossing_u(bal, fp.glacier_min_balance_mm), ndtr)
        above_0 = _share_above(_crossing_u(bal, 0.0), ndtr)
        acc_share += a_w * above_g
        out_s += a_w * np.maximum(above_0 - above_g, 0.0)
    climate = np.clip(acc_share / fp.aar, 0.0, 1.0)
    vol_km3 = (
        np.maximum(np.asarray(perennial_mm, dtype=np.float64), 0.0) / 1.0e6 / (RHO_ICE / RHO_W)
    )
    vol_km3 = vol_km3 * np.asarray(unit_area_km2, dtype=np.float64)
    area = np.where(vol_km3 > 0, (vol_km3 / fp.va_c_km) ** (1.0 / fp.va_gamma), 0.0)
    mass = np.clip(area / np.maximum(np.asarray(unit_area_km2, dtype=np.float64), 1e-9), 0.0, 1.0)
    out_g = np.maximum(climate, mass)
    out_s = np.clip(np.minimum(out_s, 1.0 - out_g), 0.0, 1.0)
    return {"glacier": out_g, "snowfield": out_s, "accumulation": acc_share,
            "climate": climate, "mass": mass}  # fmt: skip
