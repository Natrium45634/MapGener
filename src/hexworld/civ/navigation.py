"""Hydraulic navigability screen of river, lake and sea links (TZ 6.0.1 §§20-22).

Method hierarchy (§21.1): the 6.1.2 network has no surveyed sections, stage, bed profile,
fairway or obstacle inventory, so methods A and B are unavailable. Every river link uses
method **C** — the owner's hydraulic geometry ``W = 5 Q^0.5``, ``D = 0.3 Q^0.4`` evaluated
at the monthly discharge — turned into *intervals* by channel-form factors [К] for the
fairway minimum and the usable width (a mean depth is not a fairway depth). Results are
``feasible`` / ``conditional`` / ``blocked`` / ``unknown`` per link, month, direction and
vessel, with the reasons (§20). ``feasible`` means "feasible under the model", never safe
navigation; with no obstacle data every reach carries ``obstacles_unknown``.

Links:

* river: channel cell -> its receiver (channel, lake or sea), plus delta distributaries
  with their own discharge share (R21);
* lake: between adjacent lake cells of the same lake (both directions);
* sea: between adjacent ocean cells, with monthly sea ice and seasonal currents.
"""

from __future__ import annotations

import json
from importlib import resources

import numpy as np

from . import numerics as N
from .adapter import DAYS, SEASON_OF_MONTH

#: fairway-minimum / mean-depth and usable-width / wetted-width intervals by channel form [К]
FORM_DEPTH = {
    "braided": (0.3, 0.7),
    "glacial_outwash": (0.3, 0.7),
    "meandering_alluvial": (0.5, 1.2),
    "sinuous": (0.5, 1.1),
    "straight_confined": (0.6, 1.2),
    "step_pool_mountain": (0.2, 0.8),
    "intermittent_wadi": (0.0, 0.5),
    "delta_distributary": (0.4, 1.0),
    "unknown": (0.3, 1.2),
}
FORM_WIDTH = {
    "braided": (0.2, 0.6),
    "glacial_outwash": (0.2, 0.6),
    "step_pool_mountain": (0.2, 0.6),
    "intermittent_wadi": (0.0, 0.5),
}
DEFAULT_WIDTH = (0.4, 0.9)
#: bend radius / width of alluvial bends (Leopold & Wolman ~2-3) [К]
BEND_RC_OVER_W = (2.0, 3.0)
Q_DRY = 0.05  # m³/s: a dry or nearly dry bed is not water
ICE_T_C = (-3.0, 0.0)  # monthly mean below -3 °C: ice; between: ice possible [К]
SLOPE_BLOCK_FACTOR = 3.0  # slope above 3 x the vessel screen: rapids assumed (blocked) [К]
FLOOD_Q_RATIO = 2.5  # monthly Q above 2.5 x annual mean: flood regime (current, debris) [К]
#: sea vessels by era permission [К] (provisional; draft m, through-water km/h, range of
#: open water from land in hexes or None for unlimited, ice capable)
SEA_VESSELS = {
    "small_craft_coastal": {"draft_m": 0.5, "speed_kmh": 3.0, "max_offshore_km": 25.0},
    "coastal_sail": {"draft_m": 1.5, "speed_kmh": 6.0, "max_offshore_km": 80.0},
    "ocean_sail_limited": {"draft_m": 3.0, "speed_kmh": 7.0, "max_offshore_km": 400.0},
    "ocean_sail": {"draft_m": 4.0, "speed_kmh": 8.0, "max_offshore_km": None},
    "steam_ship": {"draft_m": 5.0, "speed_kmh": 14.0, "max_offshore_km": None},
    "powered_ship": {"draft_m": 8.0, "speed_kmh": 25.0, "max_offshore_km": None},
}
SEA_ORDER = tuple(SEA_VESSELS)


def load_vessels() -> dict:
    with (
        resources.files("hexworld.civ.data")
        .joinpath("river_navigation_profiles.json")
        .open(encoding="utf-8") as fh
    ):
        d = json.load(fh)
    return d


def vessel(vid: str) -> dict:
    for v in load_vessels()["vessels"]:
        if v["id"] == vid:
            return v
    raise KeyError(f"unknown vessel {vid!r}")


#: channel sinuosity by form and the DEM uncertainty factor of hex-scale gradients [К]
SINUOSITY = {
    "meandering_alluvial": 1.8,
    "sinuous": 1.3,
    "braided": 1.1,
    "glacial_outwash": 1.1,
    "straight_confined": 1.05,
    "step_pool_mountain": 1.05,
    "intermittent_wadi": 1.2,
    "delta_distributary": 1.3,
    "unknown": 1.3,
}
DEM_FACTOR = 3.0
#: Manning roughness by channel form [К] (s/m^(1/3))
FORM_N = {
    "meandering_alluvial": 0.030,
    "sinuous": 0.032,
    "straight_confined": 0.040,
    "step_pool_mountain": 0.055,
    "braided": 0.035,
    "glacial_outwash": 0.035,
    "intermittent_wadi": 0.035,
    "delta_distributary": 0.028,
    "unknown": 0.035,
}


def hydraulic(q):
    """Owner hydraulic geometry (method C): wetted width, mean depth, velocity."""
    from ..stages.hydrology import hydraulic_geometry

    w, d, v = hydraulic_geometry(q)
    return np.asarray(w, dtype=np.float64), np.asarray(d, dtype=np.float64), np.asarray(v)


def manning_depth(q, width, n, slope, iters: int = 60):
    """Vectorized uniform-flow depth of a rectangular section of the owner's width at
    discharge ``q`` (bracket + bisection, exact continuity ``Q = W h U``). Links without a
    positive slope keep the owner's hydraulic-geometry depth (flagged by the caller)."""
    q = np.asarray(q, dtype=np.float64)
    w = np.broadcast_to(np.asarray(width, dtype=np.float64), q.shape)
    n = np.broadcast_to(np.asarray(n, dtype=np.float64), q.shape)
    s = np.broadcast_to(np.asarray(slope, dtype=np.float64), q.shape)
    ok = (q > 0) & (s > 0) & (w > 0)
    lo = np.zeros(q.shape)
    hi = np.full(q.shape, 1e-3)

    def qf(h):
        a = w * h
        p = w + 2.0 * h
        with np.errstate(divide="ignore", invalid="ignore"):
            return a * np.power(a / p, 2.0 / 3.0) * np.sqrt(np.maximum(s, 0)) / n

    for _ in range(40):
        grow = ok & (qf(hi) < q)
        if not grow.any():
            break
        hi = np.where(grow, hi * 2.0, hi)
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        low = qf(mid) < q
        lo = np.where(ok & low, mid, lo)
        hi = np.where(ok & ~low, mid, hi)
    h = np.where(ok, 0.5 * (lo + hi), np.nan)
    return h


class RiverLinks:
    """River links of the network with monthly discharge (arrays over links)."""

    def __init__(self, ctx):
        hg = ctx.hg
        n = ctx.n
        rc = np.asarray(ctx.f["flow_receiver"]).ravel()
        land = np.asarray(ctx.f["land_mask"]).ravel()
        lake = np.asarray(ctx.f["lake_id"]).ravel() >= 0
        ocean = np.asarray(ctx.f["ocean_mask"]).ravel()
        q_cell = np.asarray(ctx.f["discharge_m3_s"], dtype=np.float64).ravel()
        src, dst, q, qm, length, slope, form, reach, kind, regime = ([] for _ in range(10))
        reach_of = np.asarray(hg.reach_of_cell).ravel()
        frac_main = {}
        branch_links = []
        for r in hg.rivers:
            dl = r.get("delta")
            if dl and dl.get("branches"):
                frac_main[int(dl["apex_cell"])] = float(dl.get("main_fraction", 1.0))
                for b in dl["branches"]:
                    branch_links.append((r, b))
        for rec in hg.reaches:
            cells = np.asarray(
                hg.reach_cells[hg.reach_ptr[rec["id"]] : hg.reach_ptr[rec["id"] + 1]]
            )
            qa = float(rec["q_m3s"]) or 1e-9
            shape = (
                np.asarray(rec["q_monthly"], dtype=np.float64) / qa
                if rec.get("q_monthly") is not None
                else np.ones(12)
            )
            step_len = float(rec["length_m"]) / max(len(cells), 1)
            s = float(rec["slope_m_per_km"]) / 1000.0
            for c in cells.tolist():
                t = int(rc[c])
                if t == c or t < 0:
                    continue
                if not (land[t] or ocean[t]):
                    continue
                f = frac_main.get(c, 1.0) if ocean[t] else 1.0
                qc = q_cell[c] * f
                src.append(c)
                dst.append(t)
                q.append(qc)
                qm.append(qc * shape)
                length.append(step_len)
                slope.append(s)
                form.append(rec.get("form") or "unknown")
                reach.append(rec["id"])
                kind.append(
                    "river_to_sea" if ocean[t] else ("river_to_lake" if lake[t] else "river")
                )
                regime.append(rec.get("regime") or "unknown")
        for r, b in branch_links:
            cells = list(b["cells"]) + [int(b["sea_cell"])]
            rec = hg.reaches[r["trunk"][-1]]
            qa = float(rec["q_m3s"]) or 1e-9
            shape = (
                np.asarray(rec["q_monthly"], dtype=np.float64) / qa
                if rec.get("q_monthly") is not None
                else np.ones(12)
            )
            for a, c in zip(cells[:-1], cells[1:], strict=True):
                src.append(int(a))
                dst.append(int(c))
                q.append(float(b["q_m3s"]))
                qm.append(float(b["q_m3s"]) * shape)
                length.append(ctx.spacing_km * 1000.0)
                slope.append(float(rec["slope_m_per_km"]) / 1000.0)
                form.append("delta_distributary")
                reach.append(-1)
                kind.append("distributary_to_sea" if ocean[c] else "distributary")
                regime.append(rec.get("regime") or "unknown")
        self.src = np.asarray(src, dtype=np.int64)
        self.dst = np.asarray(dst, dtype=np.int64)
        self.q = np.asarray(q, dtype=np.float64)
        self.q_monthly = np.asarray(qm, dtype=np.float64).reshape(-1, 12)
        self.length_m = np.asarray(length, dtype=np.float64)
        self.slope = np.asarray(slope, dtype=np.float64)
        self.form = np.asarray(form, dtype=object)
        self.reach = np.asarray(reach, dtype=np.int64)
        self.kind = np.asarray(kind, dtype=object)
        self.regime = np.asarray(regime, dtype=object)
        T = ctx.monthly.get("temperature_monthly_c")
        self.t_monthly = (
            np.asarray(T)[:, self.src].T if T is not None else np.full((self.src.size, 12), np.nan)
        )
        # energy-slope interval: the drop between the two hexes over the link length is an
        # upper bound (hex-mean DEM, path of hex centres); the channel is longer by its
        # sinuosity and the coarse DEM overstates gradients, so the lower bound divides by
        # sinuosity × DEM_FACTOR [К]. Without a positive drop the reach slope is used.
        z = np.asarray(ctx.f["elevation_m"], dtype=np.float64).ravel()
        zt = np.where(
            ocean[self.dst] | lake[self.dst], np.minimum(z[self.dst], z[self.src]), z[self.dst]
        )
        drop = np.maximum(z[self.src] - zt, 0.0)
        s_drop = drop / np.maximum(self.length_m, 1.0)
        self.slope_hi = np.where(s_drop > 0, s_drop, self.slope)
        sin = np.array([SINUOSITY.get(f, 1.3) for f in self.form])
        self.slope_lo = self.slope_hi / (sin * DEM_FACTOR)
        self.slope = self.slope_hi
        self.method = (
            "C/B: owner width W(Q) + Manning uniform-flow depth on an energy-slope "
            "interval (hex drop / [1, sinuosity × 3]); fairway and usable width "
            "intervals by channel form"
        )
        self.reach_of = reach_of
        self.n = n
        tide = np.asarray(ctx.f.get("tidal_range_m", np.zeros(n)), dtype=np.float64).ravel()
        estuary_mouth = set()
        for r in hg.rivers:
            if r.get("mouth_type") == "estuary":
                estuary_mouth.add(int(r["mouth_cell"]))
        self.tidal = np.array(
            [
                (int(a) in estuary_mouth) and bool(ocean[b]) and tide[b] >= 1.0
                for a, b in zip(self.src.tolist(), self.dst.tolist(), strict=True)
            ],
            dtype=bool,
        )


def screen_river(links: RiverLinks, ves: dict) -> dict:
    """Monthly gates of every river link for one vessel and both directions.

    Returns arrays ``status_down`` / ``status_up`` (L, 12) with codes 0 feasible,
    1 conditional, 2 blocked, 3 unknown; ``time_down_h`` / ``time_up_h`` (L, 12) (NaN when
    closed) and the dominant reason codes (L, 12)."""
    L = links.src.size
    need_d = float(ves["draft_loaded_m"]) + float(ves["clearance_m"])
    need_w = float(ves["beam_m"]) * float(ves["corridor_width_factor"])
    v_craft = float(ves["through_water_speed_mps"])
    adm = float(ves["admissible_current_mps"])
    up_ok = bool(ves.get("upstream_allowed", True))
    smax = float(ves["max_slope_screen"])
    rad = float(ves["min_turn_radius_m"])
    qm = links.q_monthly
    w, d_sh, d_dp = links_geometry(links)
    with np.errstate(divide="ignore", invalid="ignore"):
        u_hi = np.where(qm > 0, qm / np.maximum(w * d_sh, 1e-9), 0.0)  # steep bound: fast
        u_lo = np.where(qm > 0, qm / np.maximum(w * d_dp, 1e-9), 0.0)
    u = np.sqrt(np.maximum(u_hi, 0) * np.maximum(u_lo, 0))  # central estimate for times
    lo_d = (
        np.array([FORM_DEPTH.get(f, FORM_DEPTH["unknown"])[0] for f in links.form])[:, None] * d_sh
    )
    hi_d = (
        np.array([FORM_DEPTH.get(f, FORM_DEPTH["unknown"])[1] for f in links.form])[:, None] * d_dp
    )
    fw = np.array([FORM_WIDTH.get(f, DEFAULT_WIDTH) for f in links.form])
    lo_w, hi_w = fw[:, 0:1] * w, fw[:, 1:2] * w
    st = np.zeros((L, 12), dtype=np.int8)
    reason = np.zeros((L, 12), dtype=np.int8)

    def worse(mask, code, why):
        nonlocal st, reason
        upd = mask & (code > st)
        st = np.where(upd, code, st)
        reason = np.where(upd, why, reason)

    dry = qm < Q_DRY
    worse(dry, 2, REASONS["dry"])
    # depth gate (interval)
    worse(~dry & (hi_d < need_d), 2, REASONS["depth"])
    worse(~dry & (lo_d < need_d) & (hi_d >= need_d), 1, REASONS["depth"])
    worse(~dry & (hi_w < need_w), 2, REASONS["width"])
    worse(~dry & (lo_w < need_w) & (hi_w >= need_w), 1, REASONS["width"])
    # bend radius proxy for alluvial channels
    rc_lo, rc_hi = BEND_RC_OVER_W[0] * w, BEND_RC_OVER_W[1] * w
    worse(~dry & (rc_hi < rad), 2, REASONS["bend"])
    worse(~dry & (rc_lo < rad) & (rc_hi >= rad), 1, REASONS["bend"])
    # slope screen (possible rapids), not a physical limit: the physical effect of a steep
    # bed acts through the Manning current; far above the screen rapids are assumed [К]
    s_lo = links.slope_lo[:, None] * np.ones((1, 12))
    s_hi = links.slope_hi[:, None] * np.ones((1, 12))
    worse(s_lo > SLOPE_BLOCK_FACTOR * smax, 2, REASONS["slope"])
    worse((s_hi > smax) & (s_lo <= SLOPE_BLOCK_FACTOR * smax), 1, REASONS["slope"])
    # ice from the monthly temperature (proxy: no ice-regime owner)
    t = links.t_monthly
    if ves.get("ice_capability", "none") == "none":
        worse(t < ICE_T_C[0], 2, REASONS["ice"])
        worse((t >= ICE_T_C[0]) & (t < ICE_T_C[1]), 1, REASONS["ice"])
    # current: control limit both ways (interval); flood regime
    worse(u_lo > adm, 2, REASONS["current"])
    worse((u_hi > adm) & (u_lo <= adm), 1, REASONS["current"])
    flood = qm > FLOOD_Q_RATIO * np.maximum(links.q[:, None], 1e-9)
    worse(flood & (st == 0), 1, REASONS["flood"])
    # tidal estuary mouths: tide windows and currents are not modelled -> unknown (R22)
    tidal = getattr(links, "tidal", np.zeros(L, dtype=bool))[:, None] & np.ones((1, 12), dtype=bool)
    worse(tidal & (st == 0), 1, REASONS["unknown"])
    length_km = links.length_m / 1000.0
    v_kmh = v_craft * 3.6
    u_kmh = u * 3.6
    if ves.get("propulsion") == "drift":
        down_v = u_kmh
        up_v = np.zeros_like(u_kmh)
    else:
        down_v = v_kmh + u_kmh
        up_v = v_kmh - u_kmh
    st_down = st.copy()
    st_up = st.copy()
    why_up = reason.copy()
    st_down = np.where(down_v <= 0.05, 2, st_down)
    closed_up = (v_kmh - u_lo * 3.6 <= 0) | (not up_ok)  # certainly closed upstream
    maybe_up = ~closed_up & (v_kmh - u_hi * 3.6 <= 0)  # closed at the steep bound
    why_up = np.where((closed_up | maybe_up) & (st_up < 2), REASONS["upstream"], why_up)
    st_up = np.where(closed_up, 2, np.where(maybe_up, np.maximum(st_up, 1), st_up))
    with np.errstate(divide="ignore", invalid="ignore"):
        t_down = np.where(st_down < 2, length_km[:, None] / down_v, np.nan)
        t_up = np.where(st_up < 2, length_km[:, None] / np.where(up_v > 0, up_v, np.nan), np.nan)
    return {
        "status_down": st_down,
        "status_up": st_up,
        "reason_down": reason,
        "reason_up": why_up,
        "time_down_h": t_down,
        "time_up_h": t_up,
        "depth_interval_m": (lo_d, hi_d),
        "width_interval_m": (lo_w, hi_w),
        "velocity_ms": u,
        "velocity_interval_ms": (u_lo, u_hi),
        "need_depth_m": need_d,
        "need_width_m": need_w,
        "vessel": ves["id"],
        "method": links.method,
        "obstacles": "unknown (no rapids / waterfall inventory; slope screen only)",
    }


def links_geometry(links):
    """Monthly wetted width (owner hydraulic geometry) and the mean-depth interval from
    the Manning uniform-flow proxy on the energy-slope interval: ``(w, d_shallow,
    d_deep)``; ``d_shallow`` belongs to the steep bound. Links without a positive slope
    keep the owner's hydraulic-geometry depth for both bounds (flagged). Cached."""
    got = getattr(links, "_geom", None)
    if got is not None:
        return got
    qm = links.q_monthly
    w, d_hg, _u = hydraulic(qm)
    nn = np.array([FORM_N.get(f, FORM_N["unknown"]) for f in links.form])[:, None]
    d1 = manning_depth(qm, w, nn, links.slope_hi[:, None])
    d2 = manning_depth(qm, w, nn, links.slope_lo[:, None])
    no_slope = ~np.isfinite(d1) | ~np.isfinite(d2)
    d1 = np.where(no_slope, d_hg, d1)
    d2 = np.where(no_slope, d_hg, d2)
    links.depth_method = np.where(
        no_slope.any(axis=1), "hydraulic_geometry", "manning_uniform_proxy"
    )
    links._geom = (w, d1, d2)
    return links._geom


def central_depth(links):
    w, d1, d2 = links_geometry(links)
    return w, np.sqrt(np.maximum(d1, 1e-9) * np.maximum(d2, 1e-9))


REASONS = {
    "ok": 0,
    "dry": 1,
    "depth": 2,
    "width": 3,
    "bend": 4,
    "slope": 5,
    "ice": 6,
    "current": 7,
    "flood": 8,
    "upstream": 9,
    "sea_ice": 10,
    "offshore": 11,
    "shallow_sea": 12,
    "unknown": 13,
}
REASON_RU = {
    0: "проходимо (по модели)",
    1: "сухое русло",
    2: "мала глубина фарватера",
    3: "мала ширина",
    4: "крутые излучины",
    5: "уклон/пороги (скрининг)",
    6: "лёд",
    7: "течение сильнее допустимого",
    8: "паводок",
    9: "вверх по течению невозможно",
    10: "морской лёд",
    11: "далеко от берега",
    12: "мелко для судна",
    13: "нет данных",
}
STATUS_RU = {0: "проходимо", 1: "условно", 2: "закрыто", 3: "нет данных"}


def season_summary(status) -> dict:
    """Open fraction bounds and the longest contiguous open season of a (12,) status row."""
    states = [True if s == 0 else (False if s == 2 else None) for s in status.tolist()]
    of = N.open_fraction(states, DAYS)
    return {
        "open_lower": of["lower"],
        "open_upper": of["upper"],
        "longest_open_days": N.longest_open_season(states, DAYS),
    }


def sea_current_kmh(ctx, month: int):
    """Seasonal surface current (u east, v south-positive in grid coordinates), km/h."""
    s = int(SEASON_OF_MONTH[month])
    cu = ctx.monthly.get("season_current_u_ms")
    cv = ctx.monthly.get("season_current_v_ms")
    if cu is None or cv is None:
        return None, None
    return (
        np.nan_to_num(np.asarray(cu[s], dtype=np.float64)) * 3.6,
        np.nan_to_num(np.asarray(cv[s], dtype=np.float64)) * 3.6,
    )
