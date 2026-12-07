"""The read-only hazard atlas of a finished world, computed part by part on demand.

``atlas(project, part)`` returns the cached result of one part (``volcano``, ``vflows``
(lava, pyroclastic currents, lahars), ``climate``,
``cyclones``, ``convection``, ``seismic``, ``dust``, ``extra``) and computes it the first
time. The cache key holds every input the part reads (relief, shelf, drainage, soils,
climate normals, volcanism, plates, the algorithm version), so a changed world never
shows a stale layer (H08), and viewing never writes into the world (H09). Nothing is
saved with the world: an old save opens without hazard layers and they are computed
when a tab asks (G05).
"""

from __future__ import annotations

import time

import numpy as np

from . import ALGORITHM_VERSION, core

PARTS = ("volcano", "vflows", "climate", "cyclones", "convection", "seismic", "dust", "extra")

#: Inputs read by each part: (project attribute, layer names or None for the whole object)
_INPUTS = {
    "volcano": (
        ("hydro", ("land_mask",)),
        ("volcanism", None),
        ("atmosphere", None),
        ("env", ("precip_monthly_mm",)),
    ),
    "vflows": (
        ("hydro", ("elevation_m", "flow_receiver", "ocean_mask")),
        ("volcanism", None),
        ("biomes", ("glacier_fraction",)),
        ("env", ("precip_monthly_mm",)),
    ),
    "climate": (
        ("env", ("precip_monthly_mm", "pet_monthly_mm", "temperature_monthly_c")),
        ("atmosphere", None),
    ),
    "cyclones": (
        ("atmosphere", None),
        ("hydro", ("land_mask", "ocean_mask", "elevation_m", "shelf_width_km")),
    ),
    "convection": (("atmosphere", None), ("env", ("temperature_monthly_c",))),
    "seismic": (
        ("v1", ("plate_id", "boundary_type", "velocity_x", "velocity_y")),
        ("hydro", ("ocean_mask", "elevation_m", "land_mask", "local_relief_m")),
        ("env", ("slope_deg", "hand_m", "sand_frac")),
    ),
    "dust": (
        ("env", None),
        ("biomes", ("vegetation_fraction", "cover_bare_soil")),
        ("atmosphere", None),
    ),
    "extra": (
        ("env", None),
        ("hydro", ("elevation_m", "flow_receiver", "lake_id")),
        ("biomes", ("fuel_load_kg_c_m2",)),
    ),
}


def _input_key(project, part) -> str:
    """Key of everything ``part`` reads. Memoised on the identity of the input objects and
    arrays, so drawing a tab does not hash the world again and again."""
    ident = [part]
    for attr, names in _INPUTS.get(part, ()):
        obj = project if attr == "v1" else getattr(project, attr, None)
        ident.append(id(obj))
        for store in ("layers", "monthly", "grid_fields"):
            d = getattr(obj, store, None) if obj is not None else None
            if isinstance(d, dict):
                ident.extend(id(d.get(n)) for n in (names or ()))
    ident.append(tuple(sorted((getattr(project, "stage_keys", {}) or {}).items())))
    memo = project.cache.setdefault("hazard_keys", {})
    tid = tuple(ident)
    hit = memo.get(part)
    if hit is not None and hit[0] == tid:
        return hit[1]
    key = _input_key_full(project, part)
    memo[part] = (tid, key)
    return key


def _input_key_full(project, part) -> str:
    parts = [
        ALGORITHM_VERSION,
        part,
        project.config.seed,
        project.layout.width,
        project.layout.height,
        project.layout.spacing_km,
    ]
    keys = getattr(project, "stage_keys", {}) or {}
    parts.append(sorted(keys.items()))
    for attr, names in _INPUTS.get(part, ()):
        obj = project if attr == "v1" else getattr(project, attr, None)
        if obj is None:
            parts.append(f"{attr}:none")
            continue
        sk = getattr(obj, "stage_keys", None)
        if sk:
            parts.append(sorted(sk.items()))
        if names:
            for nme in names:
                arr = None
                if attr == "v1":
                    arr = project.layer(nme)
                else:
                    for store in ("layers", "monthly"):
                        d = getattr(obj, store, None)
                        if isinstance(d, dict) and nme in d:
                            arr = d[nme]
                            break
                if arr is not None:
                    a = np.asarray(arr)
                    parts.append(core.stable_key(a[:: max(1, a.shape[0] // 64)]))
    return core.stable_key(*parts)


def cached(project, part):
    """The cached part if it is still valid, else ``None`` (no computation)."""
    c = project.cache.get("hazards", {}).get(part)
    if c is not None and c["key"] == _input_key(project, part):
        return c["data"]
    return None


def atlas(project, part: str, report=None):
    if part not in PARTS:
        raise KeyError(part)
    hit = cached(project, part)
    if hit is not None:
        return hit
    t0 = time.perf_counter()
    data = _compute(project, part, report)
    data["seconds"] = round(time.perf_counter() - t0, 3)
    project.cache.setdefault("hazards", {})[part] = {
        "key": _input_key(project, part),
        "data": data,
    }
    return data


def _compute(project, part, report):
    from . import climate, dust, extra, seismic, volcano

    if part == "volcano":
        reg = volcano.registry(project)
        res = volcano.ash_atlas(project, reg, report)
        res["registry"] = reg
        if res.get("available"):
            res.update(_fertility(project, res))
        return res
    if part == "vflows":
        if getattr(project, "env", None) is None:
            return {"available": False, "reason": "monthly climate (4.5) not computed"}
        return volcano.flow_atlas(project, report)
    if part == "climate":
        if getattr(project, "env", None) is None:
            return {"available": False, "reason": "monthly climate (4.5) not computed"}
        return dict(climate.passport(project), available=True)
    if part == "cyclones":
        return climate.cyclones(project, report=report)
    if part == "convection":
        return climate.convection(project)
    if part == "seismic":
        segs = seismic.fault_segments(project)
        res = seismic.psha(project, segs, report)
        res["segments"] = segs
        res["susceptibility"] = seismic.susceptibility(project, segs)
        res["catalog"] = seismic.synthetic_catalog(project, segs, years=200.0, m_min=6.5)
        res["tsunami"] = seismic.tsunami(project, segs)
        res["moment_budget"] = {
            "moment_rate_nm_yr": float(sum(s["moment_rate_nm_yr"] for s in segs)),
            "gr_moment_nm_yr": float(
                sum((s["rates"] * seismic.m0_from_mw(s["mags"])).sum() for s in segs)
            ),
        }
        res["available"] = True
        res.update(seismic.site_maps(project, res["pga_10in50_g"], res["pga_2in50_g"]))
        res["liquefaction_susceptibility"] = _liquefaction(project, res["pga_10in50_site_g"])
        return res
    if part == "dust":
        return dust.dust_atlas(project, report)
    if part == "extra":
        if getattr(project, "env", None) is None:
            return {"available": False, "reason": "soils and monthly water (4.5) not computed"}
        pga = cached(project, "seismic")
        cyc = cached(project, "cyclones")
        return dict(
            extra.compute(
                project,
                None if pga is None else pga["pga_10in50_g"],
                None if not cyc or not cyc.get("available") else cyc["surge_index"],
            ),
            available=True,
            seismic_used=pga is not None,
            surge_used=bool(cyc and cyc.get("available")),
        )
    raise KeyError(part)


def _fertility(project, res) -> dict:
    """VOL-03 on the atlas: the soil effect of 100 years of expected ash (signed)."""
    from .volcano import soil_effect

    load100 = res["expected_kg_m2_yr"].astype(np.float64) * 100.0
    t = project.env.monthly["temperature_monthly_c"].astype(np.float64).mean(axis=0)
    p = np.nan_to_num(project.env.monthly["precip_monthly_mm"].astype(np.float64)).sum(axis=0)
    soil_k = None
    r = getattr(project, "resources", None)
    if r is not None and "soil_K_exchange_kg_m2" in r.layers:
        soil_k = np.nan_to_num(r.layers["soil_K_exchange_kg_m2"].astype(np.float64))
    # magma class of the dominant source of each hex (andesite where none)
    reg = res.get("registry") or []
    cls = np.array([e.get("magma_class") or "andesite" for e in reg] + ["andesite"])
    dom = res["dominant_source"]
    k_in = np.zeros(dom.shape)
    k_rel = np.zeros(dom.shape)
    dmg = np.zeros(dom.shape)
    delta = np.zeros(dom.shape)
    for c in np.unique(cls):
        sel = cls[np.where(dom >= 0, dom, len(cls) - 1)] == c
        if not sel.any():
            continue
        a, b, d, e = soil_effect(
            load100[sel], c, t[sel], p[sel], 100.0, None if soil_k is None else soil_k[sel]
        )
        k_in[sel], k_rel[sel], dmg[sel], delta[sel] = a, b, d, e
    land = project.hydro.layers["land_mask"].astype(bool)
    return {
        "fertility_delta_100yr": np.where(land, delta, np.nan).astype(np.float32),
        "ash_k_input_kg_m2_100yr": np.where(land, k_in, 0).astype(np.float32),
        "ash_k_released_kg_m2_100yr": np.where(land, k_rel, 0).astype(np.float32),
    }


def _liquefaction(project, pga10):
    """Loose wet sediment x shaking (10 % in 50 years); susceptibility only."""
    H = project.hydro.layers
    E = project.env.layers if project.env is not None else {}
    sed = np.nan_to_num(np.asarray(H.get("sediment_thickness_m", 0.0), dtype=np.float64))
    hand = np.nan_to_num(np.asarray(E.get("hand_m", 50.0), dtype=np.float64), nan=50.0)
    sand = np.nan_to_num(np.asarray(E.get("sand_frac", 0.4), dtype=np.float64), nan=0.4)
    wet = np.clip(1.0 - hand / 10.0, 0.0, 1.0)
    loose = np.clip(sed / 20.0, 0.0, 1.0) * np.clip(sand / 0.5, 0.2, 1.0)
    shake = np.clip((np.asarray(pga10, dtype=np.float64) - 0.1) / 0.3, 0.0, 1.0)
    land = H["land_mask"].astype(bool)
    return np.where(land, wet * loose * shake, np.nan).astype(np.float32)


def hex_card(project, col: int, row: int) -> dict:
    """The leading hazards and benefits of one hex from the parts already computed
    (never computes: hovering does not run a simulation). Values keep their units;
    probabilities are for a stated horizon; indices are marked as indices."""
    items = []
    notes = []
    v = cached(project, "volcano")
    if v and v.get("available"):
        r = v["exceedance_rate"][:, row, col].astype(float)
        items.append(("Пеплопад ≥1 кг/м²: P за 50 лет", float(core.prob_from_rate(r[0], 50)), ""))
        items.append(("Пеплопад ≥10 кг/м²: P за 50 лет", float(core.prob_from_rate(r[1], 50)), ""))
        items.append(("Ожидаемый пепел, кг/м²·год", float(v["expected_kg_m2_yr"][row, col]), ""))
        dom = int(v["dominant_source"][row, col])
        if dom >= 0:
            notes.append(f"главный источник пепла: {v['registry'][dom]['edifice_id']}")
        fd = float(np.nan_to_num(v["fertility_delta_100yr"][row, col]))
        if fd:
            items.append(("Пепел: Δ плодородия за 100 лет (индекс ±)", fd, ""))
    f = cached(project, "vflows")
    if f and f.get("available"):
        for k, label in (("lava", "Лава"), ("pdc", "Пирокластические потоки"), ("lahar", "Лахары")):
            r = float(f[f"{k}_rate_per_yr"][row, col])
            if r > 0:
                items.append((f"{label}: P за 100 лет", float(core.prob_from_rate(r, 100)), ""))
    cv = cached(project, "convection")
    if cv and cv.get("available"):
        items.append(
            ("CAPE-прокси, макс. за месяц", float(cv["cape_proxy_monthly_j_kg"][:, row, col].max()),
             "Дж/кг")
        )  # fmt: skip
        for key, label in (
            ("severe_convective_susceptibility_monthly", "Сильные грозы (индекс, макс. месяц)"),
            ("tornado_environment_monthly", "Условия для смерчей (индекс)"),
            ("hail_environment_monthly", "Условия для града (индекс)"),
        ):
            val = float(cv[key][:, row, col].max())
            if val > 0:
                items.append((label, val, ""))
    s = cached(project, "seismic")
    if s and s.get("available"):
        items.append(("PGA 10% за 50 лет (прокси)", float(s["pga_10in50_g"][row, col]), "g"))
        if "pga_10in50_site_g" in s:
            items.append(
                ("PGA 10%/50 с грунтом (Vs30)", float(s["pga_10in50_site_g"][row, col]), "g")
            )
            vs = float(s["vs30_proxy_m_s"][row, col])
            if np.isfinite(vs):
                items.append(("Vs30 (прокси по уклону)", vs, "м/с"))
        items.append(("Mw ≥6 в 50 км, в год", float(s["rate_m6_within_50km"][row, col]), ""))
        t = float(s["tsunami"]["coastal_arrival_min"][row, col])
        if np.isfinite(t):
            items.append(("Цунами: добегание от субдукции, мин", t, ""))
    c = cached(project, "cyclones")
    if c and c.get("available"):
        r = c["exceedance_rate"][:, row, col].astype(float)
        items.append(("Шторм ≥17.5 м/с: P за год", float(core.prob_from_rate(r[0], 1)), ""))
        items.append(("Ураган ≥32.9 м/с: P за 10 лет", float(core.prob_from_rate(r[2], 10)), ""))
    p = cached(project, "climate")
    if p and p.get("available"):
        wet = int(p["wet_season_month_mask"][row, col])
        if wet:
            months = [i + 1 for i in range(12) if wet & (1 << i)]
            items.append(
                (
                    "Влажных месяцев (сезонов дождей)",
                    float(len(months)),
                    f"({int(p['wet_season_count'][row, col])})",
                )
            )
        items.append(("Дефицит сухого сезона, мм", float(p["dry_season_deficit_mm"][row, col]), ""))
    d = cached(project, "dust")
    if d and d.get("available"):
        items.append(("Пыль: выпадение, кг/м²·год", float(d["deposition_kg_m2_yr"][row, col]), ""))
        items.append(("Пыль: дней выноса в год", float(d["event_days_yr"][row, col]), ""))
    e = cached(project, "extra")
    if e and e.get("available"):
        for key, label in (
            ("flood_susceptibility", "Паводки (индекс)"),
            ("landslide_affected_fraction", "Оползни: доля гекса"),
            ("fire_susceptibility", "Пожары (индекс)"),
        ):
            val = e.get(key)
            if val is not None and np.isfinite(val[row, col]):
                items.append((label, float(val[row, col]), ""))
    return {"items": items, "notes": notes}
