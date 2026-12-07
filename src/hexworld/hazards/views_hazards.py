"""Hazard tabs (GUI-01): one black-and-white relief under every hazard field.

Colour policy: perceptual sequential scales (ColorBrewer YlOrRd, BuPu, YlOrBr, PuBu)
per phenomenon, a diverging purple-green scale for signed soil effects, zero left
transparent, unknown hatched grey (checker of hexes), not applicable left as relief.
Scales are absolute (fixed bounds in physical units or probability) - never stretched
to the maximum of one seed. Scenario maps say «если произойдёт извержение».
"""

from __future__ import annotations

import numpy as np

from ..views import (
    LegendItem,
    Option,
    VectorLayer,
    ViewSpec,
    _relief_gray,
    _shade,
    mask_rim,
    register_view,
)
from . import atlas as A
from . import core
from .volcano import DEEP_VENT_M

YLORRD = ((255, 255, 178), (254, 204, 92), (253, 141, 60), (240, 59, 32), (189, 0, 38))
BUPU = ((224, 236, 244), (158, 188, 218), (140, 150, 198), (136, 86, 167), (110, 1, 107))
YLORBR = ((255, 247, 188), (254, 227, 145), (254, 196, 79), (236, 112, 20), (153, 52, 4))
PUBU = ((236, 231, 242), (166, 189, 219), (54, 144, 192), (4, 90, 141), (2, 56, 88))
REDS = ((254, 224, 210), (252, 146, 114), (239, 59, 44), (203, 24, 29), (103, 0, 13))
GREENS = ((229, 245, 224), (161, 217, 155), (65, 171, 93), (0, 109, 44), (0, 68, 27))
PRGN_NEG = (118, 42, 131)
PRGN_POS = (27, 120, 55)
HATCH = ((150, 150, 150), (110, 110, 110))
ALPHA = 0.7


def _ramp(t, stops):
    t = np.clip(np.nan_to_num(t), 0.0, 1.0)
    s = np.asarray(stops, dtype=np.float64)
    pos = t * (len(s) - 1)
    i = np.minimum(pos.astype(int), len(s) - 2)
    f = (pos - i)[..., None]
    return s[i] * (1 - f) + s[i + 1] * f


def _norm(v, lo, hi, log=False):
    v = np.asarray(v, dtype=np.float64)
    if log:
        lv = np.log10(np.maximum(v, 1e-30))
        return (lv - np.log10(lo)) / (np.log10(hi) - np.log10(lo))
    return (v - lo) / (hi - lo)


def paint(project, value, lo, hi, stops, *, log=False, zero=0.0, unknown=None, base=None):
    """Relief with ``value`` in colour: ``<= zero`` transparent, NaN hatched."""
    rgb = (_relief_gray(project) if base is None else base).astype(np.float64)
    v = np.asarray(value, dtype=np.float64)
    nan = ~np.isfinite(v) if unknown is None else unknown
    show = np.isfinite(v) & (v > zero)
    col = _ramp(_norm(v, lo, hi, log), stops)
    rgb[show] = rgb[show] * (1 - ALPHA) + col[show] * ALPHA
    if nan.any():
        rr, cc = np.nonzero(nan)
        par = (rr + cc) % 2
        rgb[rr, cc] = np.where(par[:, None] == 0, HATCH[0], HATCH[1])
    return rgb.astype(np.uint8)


def paint_signed(project, value, span):
    rgb = _relief_gray(project).astype(np.float64)
    v = np.nan_to_num(np.asarray(value, dtype=np.float64))
    t = np.clip(np.abs(v) / span, 0.0, 1.0)[..., None]
    pos = v > 1e-4
    neg = v < -1e-4
    for m, c in ((pos, PRGN_POS), (neg, PRGN_NEG)):
        rgb[m] = rgb[m] * (1 - ALPHA * t[m]) + np.array(c) * ALPHA * t[m]
    return rgb.astype(np.uint8)


def _finish(project, rgb, overlays):
    if "coast" in overlays:
        land = project.hydro.layers["land_mask"].astype(bool)
        _shade(rgb, mask_rim(land, project.layout), 0.55)
    return rgb


def _month(overlays) -> int:
    for o in overlays:
        if str(o).startswith("month:"):
            return int(str(o)[6:]) % 12
    return 0


def _selected(overlays):
    for o in overlays:
        if str(o).startswith("sel:"):
            c, r = str(o)[4:].split(",")
            return int(c), int(r)
    return None


def scale_legend(title, units, lo, hi, stops, *, log=False, quality="", extra=()):
    out = [LegendItem(f"{title}" + (f", {units}" if units else ""))]
    for k in range(len(stops)):
        f = k / (len(stops) - 1)
        val = (
            10 ** (np.log10(lo) + f * (np.log10(hi) - np.log10(lo))) if log else lo + f * (hi - lo)
        )
        out.append(LegendItem(f"{'≥ ' if k == len(stops) - 1 else ''}{val:.3g}", stops[k]))
    out.append(LegendItem("0 / ниже порога — прозрачно (виден рельеф)"))
    out.append(LegendItem("штриховка — неизвестно (нет входных данных)", HATCH[0]))
    if quality:
        out.append(LegendItem(f"Качество: {quality}"))
    out += [LegendItem(e) for e in extra]
    return out


def _unavailable(project, res):
    rgb = _relief_gray(project)
    rr, cc = np.indices(rgb.shape[:2])
    rgb[(rr + cc) % 2 == 0] = HATCH[0]
    return rgb


# -- volcano tab -----------------------------------------------------------------------------
SCENARIOS = {"scen_s": 1e7, "scen_m": 1e8, "scen_l": 1e9}
_VOL_MODES = (
    Option("ash_p50_1", "Пеплопад ≥1 кг/м²: P за 50 лет"),
    Option("ash_p50_10", "Пеплопад ≥10 кг/м²: P за 50 лет"),
    Option("ash_p50_100", "Пеплопад ≥100 кг/м²: P за 50 лет"),
    Option("ash_p10_10", "Пеплопад ≥10 кг/м²: P за 10 лет"),
    Option("ash_p100_10", "Пеплопад ≥10 кг/м²: P за 100 лет"),
    Option("ash_rate_1", "Пеплопад ≥1 кг/м²: событий в год"),
    Option("ash_expected", "Ожидаемый пепел, кг/м² в год"),
    Option("scen_s", "Сценарий: 0.01 км³ (выбранный вулкан, месяц)"),
    Option("scen_m", "Сценарий: 0.1 км³ (выбранный вулкан, месяц)"),
    Option("scen_l", "Сценарий: 1 км³ (выбранный вулкан, месяц)"),
    Option("dominant", "Главный источник пеплопада"),
    Option("flow_lava", "Лавовые потоки: P за 100 лет"),
    Option("flow_pdc", "Пирокластические потоки: P за 100 лет"),
    Option("flow_lahar", "Лахары: P за 100 лет"),
    Option("fertility", "Плодородие: вклад пепла за 100 лет (±)"),
    Option("hist_tephra", "История мира: выпавший пепел (v5.1)"),
    Option("hist_lava", "История мира: лава (v5.1)"),
    Option("hist_pdc", "Зона пирокластических потоков (v5.1)"),
    Option("hist_lahar", "Лахары (v5.1)"),
    Option("gas", "Газовый стресс (v5.1)"),
)


def _edifice_near(project, reg, sel):
    if not reg:
        return None
    ok = [
        e
        for e in reg
        if e["current_status"] in ("active_capable", "dormant", "uncertain")
        and e["environment"] != "deep_submarine"
        and e["depth_m"] < DEEP_VENT_M  # no ash from a deep vent: nothing to show
    ]
    if not ok:
        return None
    if sel is None:
        return ok[0]
    x, y = project.layout.center(sel[0], sel[1])
    return min(ok, key=lambda e: (e["x_km"] - float(x)) ** 2 + (e["y_km"] - float(y)) ** 2)


def _scenario(project, overlays, mode):
    res = A.atlas(project, "volcano")
    ed = _edifice_near(project, res.get("registry"), _selected(overlays))
    if ed is None:
        return None, None
    from .volcano import ash_scenario

    key = ("scenario", ed["edifice_id"], mode, _month(overlays))
    store = project.cache.setdefault("hazard_scenarios", {})
    if key not in store:
        if len(store) > 8:
            store.clear()
        store[key] = ash_scenario(project, ed, SCENARIOS[mode], _month(overlays))
    return ed, store[key]


def _render_volcano(project, mode, overlays):
    res = A.atlas(project, "volcano")
    if not res.get("available"):
        return _unavailable(project, res)
    V = project.volcanism.layers
    if mode.startswith("ash_p"):
        horizon, thr = mode[5:].split("_")
        k = {"1": 0, "10": 1, "100": 2}[thr]
        p = core.prob_from_rate(res["exceedance_rate"][k], float(horizon))
        rgb = paint(project, p, 0.0, 1.0, YLORRD, zero=1e-4)
    elif mode == "ash_rate_1":
        rgb = paint(project, res["exceedance_rate"][0], 1e-5, 1e-1, YLORRD, log=True, zero=1e-5)
    elif mode == "ash_expected":
        rgb = paint(project, res["expected_kg_m2_yr"], 1e-4, 1.0, YLORBR, log=True, zero=1e-4)
    elif mode in SCENARIOS:
        _ed, sc = _scenario(project, overlays, mode)
        if sc is None:
            return _unavailable(project, res)
        rgb = paint(project, sc["load_kg_m2"], 0.1, 1000.0, YLORRD, log=True, zero=0.1)
    elif mode == "dominant":
        from ..views import id_colors

        dom = res["dominant_source"]
        cols = id_colors(len(res["registry"]) + 1, 0.11)
        rgb = _relief_gray(project).astype(np.float64)
        m = dom >= 0
        rgb[m] = rgb[m] * 0.35 + cols[dom[m]] * 0.65
        rgb = rgb.astype(np.uint8)
    elif mode.startswith("flow_"):
        fl = A.atlas(project, "vflows")
        if not fl.get("available"):
            return _unavailable(project, fl)
        p = core.prob_from_rate(fl[f"{mode[5:]}_rate_per_yr"], 100.0)
        ramp = PUBU if mode == "flow_lahar" else REDS
        rgb = paint(project, p, 0.0, 1.0, ramp, zero=1e-4)
    elif mode == "fertility":
        rgb = paint_signed(project, res["fertility_delta_100yr"], 0.5)
    elif mode == "hist_tephra":
        rgb = paint(project, V["tephra_load_kg_m2"], 0.1, 1000.0, YLORBR, log=True, zero=0.1)
    elif mode == "hist_lava":
        rgb = paint(project, V["lava_fraction"], 0.0, 1.0, REDS, zero=1e-3)
    elif mode == "hist_pdc":
        rgb = paint(project, V["pdc_hazard_fraction"], 0.0, 1.0, REDS, zero=1e-3)
    elif mode == "hist_lahar":
        rgb = paint(project, V["lahar_fraction"], 0.0, 1.0, PUBU, zero=1e-3)
    else:  # gas
        rgb = paint(project, V["degassing_stress_fraction"], 0.0, 1.0, BUPU, zero=1e-3)
    return _finish(project, rgb, overlays)


_VOL_COLORS = {
    "active_capable": (200, 30, 30),
    "dormant": (240, 140, 20),
    "uncertain": (190, 160, 60),
    "extinct_probable": (120, 120, 120),
}


def _vectors_volcano(project, mode, overlays):
    res = A.cached(project, "volcano")
    if not res or not res.get("available"):
        return []
    reg = res["registry"]
    out = []
    if "volcanoes" in overlays:
        for st, col in _VOL_COLORS.items():
            pts = [e for e in reg if e["current_status"] == st]
            if not pts:
                continue
            sub = [e for e in pts if e["environment"] in ("deep_submarine", "shallow_submarine")]
            air = [e for e in pts if e not in sub]
            for group, filled, tag in ((air, True, ""), (sub, False, " (подводные)")):
                if group:
                    out.append(
                        VectorLayer(
                            "points",
                            np.array([e["x_km"] for e in group]),
                            np.array([e["y_km"] for e in group]),
                            col,
                            size=3.5 if st == "active_capable" else 2.5,
                            filled=filled,
                            label=f"volcano {st}{tag}",
                        )
                    )
    if mode in SCENARIOS or mode == "dominant":
        ed = _edifice_near(project, reg, _selected(overlays))
        if ed is not None:
            out.append(
                VectorLayer(
                    "points",
                    np.array([ed["x_km"]]),
                    np.array([ed["y_km"]]),
                    (20, 20, 255),
                    size=7.0,
                    filled=False,
                    label="selected",
                )
            )
    return out


def _legend_volcano(project, mode):
    res = A.cached(project, "volcano") or {}
    marks = [
        LegendItem("Вулканы: ● активные", _VOL_COLORS["active_capable"]),
        LegendItem("● спящие", _VOL_COLORS["dormant"]),
        LegendItem("● неопределённые", _VOL_COLORS["uncertain"]),
        LegendItem("● вероятно потухшие; ○ подводные", _VOL_COLORS["extinct_probable"]),
    ]
    q = "пуассоновский атлас по сезонным ветрам; перенос — гауссов шлейф по классам частиц"
    if mode.startswith("flow_"):
        what = {
            "flow_lava": (
                "лавового потока",
                "сток по уклону; длина — меньшая из длины "
                "остывания (v5.1) и длины лопасти 5 м × 1 км этого объёма",
            ),
            "flow_pdc": (
                "пирокластического потока",
                "энергетический конус z_жерла + H_обрушения − μ·d > z гекса (Malin & Sheridan)",
            ),
            "flow_lahar": (
                "лахара",
                "нужны и вода (таяние льда, ливень), и рыхлая тефра; "
                "маршрут по стоку v4, объём сохраняется",
            ),
        }[mode]
        return (
            scale_legend(
                f"P, что {what[0]} коснётся гекса хотя бы раз за 100 лет",
                "",
                0.0,
                1.0,
                PUBU if mode == "flow_lahar" else REDS,
                quality=what[1],
                extra=[
                    "Гекс считается задетым, если задета любая его часть; доля площади "
                    "гекса обычно мала (см. экспорт *_affected_fraction)",
                    "Только наземные жерла; вторичные дождевые лахары годы спустя не учтены",
                ],
            )
            + marks
        )
    if mode.startswith("ash_p"):
        horizon, thr = mode[5:].split("_")
        return (
            scale_legend(
                f"P хотя бы одного пеплопада ≥{thr} кг/м² за {horizon} лет",
                "",
                0.0,
                1.0,
                YLORRD,
                quality=q,
                extra=[
                    "Это не вероятность извержения конкретного вулкана; "
                    "1 кг/м² ≈ 1 мм свежего пепла"
                ],
            )
            + marks
        )
    if mode == "ash_rate_1":
        return (
            scale_legend(
                "Пеплопадов ≥1 кг/м² в год", "1/год", 1e-5, 1e-1, YLORRD, log=True, quality=q
            )
            + marks
        )
    if mode == "ash_expected":
        led = res.get("ledger_per_year", {})
        tot = led.get("emitted_kg", 0.0)
        return (
            scale_legend(
                "Ожидаемая нагрузка пеплом",
                "кг/м²·год",
                1e-4,
                1.0,
                YLORBR,
                log=True,
                quality=q,
                extra=[
                    f"Бюджет за год: выброшено {tot / 1e9:.3g} млн т; на суше "
                    f"{led.get('deposited_land_kg', 0) / 1e9:.3g}, в воде "
                    f"{led.get('deposited_water_kg', 0) / 1e9:.3g}, за краем "
                    f"{led.get('boundary_out_kg', 0) / 1e9:.3g}, в воздухе "
                    f"{led.get('airborne_kg', 0) / 1e9:.3g} млн т"
                ],
            )
            + marks
        )
    if mode in SCENARIOS:
        sc = None
        for k, v in project.cache.get("hazard_scenarios", {}).items():
            if k[2] == mode:
                sc = v
        extra = [
            "УСЛОВНО: если произойдёт извержение (conditional_on_event)",
            "Вулкан — ближайший к выбранному кликом гексу; месяц — селектор месяца",
        ]
        if sc:
            led = sc["ledger"]
            pr = sc["products"]
            gt = {k: led[k] / 1e9 for k in led if k.endswith("_kg") and k != "residual_kg"}
            extra += [
                f"Вулкан {sc['edifice_id']}, колонна {pr['plume_height_m'] / 1000:.1f} км, "
                f"тефра {pr['tephra_mass_kg'] / 1e9:.3g} млн т; ветер {sc['wind_quality']}",
                f"Баланс: суша {gt['deposited_land_kg']:.3g}, вода "
                f"{gt['deposited_water_kg']:.3g}, за краем {gt['boundary_out_kg']:.3g}, "
                f"в воздухе {gt['airborne_kg']:.3g} млн т, остаток {led['residual_kg']:.2g} кг",
            ]
            if pr["plume_height_m"] <= 0:
                extra.append("Эффузивное извержение: колонны нет, тефра ложится у жерла")
        return (
            scale_legend(
                "Нагрузка пеплом сценария", "кг/м²", 0.1, 1000.0, YLORRD, log=True, extra=extra
            )
            + marks
        )
    if mode == "fertility":
        return [
            LegendItem("Вклад пепла в почву за 100 лет (индекс, ±)"),
            LegendItem("+ высвобождение K из пепла относительно запаса почвы", PRGN_POS),
            LegendItem("− погребение толстым пеплом (временный ущерб)", PRGN_NEG),
            LegendItem("Никаких «колец» вокруг вулкана: только там, где выпадает пепел"),
            LegendItem("Качество: индекс, не урожайность; текущая почва не меняется"),
        ] + marks
    if mode == "dominant":
        return [LegendItem("Цвет — вулкан, дающий наибольшую частоту пеплопадов ≥1 кг/м²")] + marks
    return [
        LegendItem("История мира (v5.1): смоделированные извержения окна, не вероятность")
    ] + marks


# -- climate tab -----------------------------------------------------------------------------
_CLIM_MODES = (
    Option("wet_month", "Сезон дождей / засухи (месяц)"),
    Option("wet_count", "Число сезонов дождей"),
    Option("dry_deficit", "Дефицит воды сухого сезона, мм"),
    Option("balance_month", "Водный баланс P−PET (месяц), мм"),
    Option("aridity", "Индекс аридности P/PET"),
    Option("monsoon", "Муссон: сила (5.4)"),
    Option("tc_genesis", "Циклоны: области зарождения"),
    Option("tc_p1_17", "Циклоны: шторм ≥17.5 м/с, P за год"),
    Option("tc_p10_33", "Ураганный ветер ≥32.9 м/с, P за 10 лет"),
    Option("tc_p50_50", "Сильнейший ветер ≥50 м/с, P за 50 лет"),
    Option("tc_month", "Циклоны ≥17.5 м/с в месяц (селектор)"),
    Option("surge", "Нагон: подверженность побережья (индекс)"),
    Option("conv", "Грозы: конвективный потенциал (месяц)"),
    Option("severe", "Сильные грозы: подверженность (месяц)"),
    Option("tornado", "Смерчи: благоприятные условия (месяц)"),
    Option("hail", "Крупный град: благоприятные условия (месяц)"),
    Option("cape", "Неустойчивость: CAPE-прокси, Дж/кг (месяц)"),
    Option("etc", "Внетропические штормы (5.4, индекс)"),
    Option("ar", "Атмосферные реки: доля дней (5.4)"),
    Option("heat", "Жара: дни с Tmax ≥35 °C (месяц)"),
    Option("cold", "Мороз: дни с Tmin ≤−25 °C (месяц)"),
    Option("blizzard", "Метели: подверженность (месяц)"),
)


def _render_climate(project, mode, overlays):
    m = _month(overlays)
    land = project.hydro.layers["land_mask"].astype(bool)
    if mode.startswith("tc_") or mode == "surge":
        c = A.atlas(project, "cyclones")
        if not c.get("available"):
            return _unavailable(project, c)
        if mode == "tc_genesis":
            rgb = paint(project, c["genesis_per_1e4km2_yr"], 1e-4, 1e-1, BUPU, log=True, zero=1e-4)
        elif mode == "tc_month":
            rgb = paint(project, c["monthly_rate_ts"][m], 1e-3, 1.0, BUPU, log=True, zero=1e-3)
        elif mode == "surge":
            rgb = paint(project, c["surge_index"], 0.0, 1.0, PUBU, zero=1e-3)
        else:
            horizon, thr = mode[4:].split("_")
            k = {"17": 0, "33": 2, "50": 3}[thr]
            p = core.prob_from_rate(c["exceedance_rate"][k], float(horizon))
            rgb = paint(project, p, 0.0, 1.0, BUPU, zero=1e-4)
        return _finish(project, rgb, overlays)
    if mode in ("conv", "severe", "tornado", "hail", "cape"):
        cv = A.atlas(project, "convection")
        if not cv.get("available"):
            return _finish(project, _unavailable(project, cv), overlays)
        if mode == "cape":
            rgb = paint(project, cv["cape_proxy_monthly_j_kg"][m], 100.0, 3000.0, YLORRD,
                        zero=100.0)  # fmt: skip
            return _finish(project, rgb, overlays)
        key = {
            "conv": "convective_potential_monthly",
            "severe": "severe_convective_susceptibility_monthly",
            "tornado": "tornado_environment_monthly",
            "hail": "hail_environment_monthly",
        }[mode]
        return _finish(project, paint(project, cv[key][m], 0.0, 1.0, YLORRD, zero=0.02), overlays)
    if mode in ("etc", "ar", "monsoon"):
        L = getattr(getattr(project, "atmosphere", None), "layers", None)
        name = {"etc": "etc_activity", "ar": "ar_day_frequency", "monsoon": "monsoon_suitability"}
        if not L or name[mode] not in L:
            return _finish(project, _unavailable(project, {}), overlays)
        hi = 0.3 if mode == "ar" else 1.0
        return _finish(project, paint(project, L[name[mode]], 0.0, hi, PUBU, zero=0.02), overlays)
    pp = A.atlas(project, "climate")
    if not pp.get("available"):
        return _unavailable(project, pp)
    if mode == "wet_month":
        bit = 1 << m
        wet = (pp["wet_season_month_mask"] & bit) > 0
        dry = (pp["dry_season_month_mask"] & bit) > 0
        rgb = _relief_gray(project).astype(np.float64)
        rgb[wet] = rgb[wet] * 0.3 + np.array((33, 113, 181)) * 0.7
        rgb[dry] = rgb[dry] * 0.3 + np.array((217, 95, 14)) * 0.7
        rgb = rgb.astype(np.uint8)
    elif mode == "wet_count":
        v = pp["wet_season_count"].astype(float)
        rgb = paint(project, np.where(land, v, 0), 0.0, 3.0, PUBU, zero=0.5)
    elif mode == "dry_deficit":
        rgb = paint(
            project, np.where(land, pp["dry_season_deficit_mm"], 0), 0, 1500, YLORBR, zero=1.0
        )
    elif mode == "balance_month":
        rgb = paint_signed(project, np.where(land, pp["water_balance_monthly_mm"][m], 0), 200.0)
    elif mode == "aridity":
        ai = pp["aridity_index"]
        rgb = paint(
            project,
            np.where(land, 1.0 - np.clip(ai, 0, 1), 0),
            0.0,
            1.0,
            YLORBR,
            zero=0.0,
            unknown=land & ~np.isfinite(ai),
        )
    elif mode == "heat":
        rgb = paint(project, pp["heat_days_monthly"][m], 0.0, 31.0, REDS, zero=0.2)
    elif mode == "cold":
        rgb = paint(project, pp["cold_days_monthly"][m], 0.0, 31.0, PUBU, zero=0.2)
    else:  # blizzard
        rgb = paint(project, pp["blizzard_susceptibility_monthly"][m], 0, 1, BUPU, zero=0.02)
    return _finish(project, rgb, overlays)


def _vectors_climate(project, mode, overlays):
    if "tracks" not in overlays or not mode.startswith("tc_"):
        return []
    c = A.cached(project, "cyclones")
    if not c or not c.get("available"):
        return []
    xs, ys = [], []
    for t in c["tracks"][::3]:  # thinned: every third synthetic track
        pts = [p for p in t["points"] if p[2] >= 17.0]
        if len(pts) > 1:
            xs.append(np.array([p[0] for p in pts]))
            ys.append(np.array([p[1] for p in pts]))
    return [VectorLayer("lines", xs, ys, (60, 20, 120), size=1.0, label="tc tracks")] if xs else []


_MONTHS_RU = ("янв", "фев", "мар", "апр", "май", "июн", "июл", "авг", "сен", "окт", "ноя", "дек")


def _legend_climate(project, mode):
    if mode == "wet_month":
        return [
            LegendItem("Влажный месяц (избыток воды или выраженный пик дождей)", (33, 113, 181)),
            LegendItem("Сухой месяц (P < PET/2)", (217, 95, 14)),
            LegendItem("Без цвета — переходный месяц или море"),
            LegendItem(
                "Засуха как аномалия (SPI/SPEI) не считается: 12 средних месяцев "
                "не дают вероятности засухи"
            ),
        ]
    tc_note = (A.cached(project, "cyclones") or {}).get("note", "")
    if mode.startswith("tc") and tc_note:
        return [LegendItem(tc_note)]
    if mode.startswith("tc_p"):
        horizon, thr = mode[4:].split("_")
        val = {"17": "17.5", "33": "32.9", "50": "50"}[thr]
        return scale_legend(
            f"P ветра ≥{val} м/с (1-мин) хотя бы раз за {horizon} лет",
            "",
            0.0,
            1.0,
            BUPU,
            quality="синтетические треки 5.4 + поле ветра Ренкина; не калибровано по IBTrACS",
            extra=[
                "Одно событие засчитывается гексу один раз",
                "Галочка «Треки» — прорежённые синтетические траектории",
            ],
        )
    if mode == "tc_genesis":
        return scale_legend(
            "Зарождение циклонов",
            "на 10⁴ км² в год",
            1e-4,
            1e-1,
            BUPU,
            log=True,
            quality="индекс генезиса 5.4 × λ₀",
        )
    if mode == "tc_month":
        return scale_legend("Циклонов ≥17.5 м/с за месяц", "событий", 1e-3, 1.0, BUPU, log=True)
    if mode == "surge":
        return scale_legend(
            "Подверженность нагону",
            "индекс 0–1",
            0.0,
            1.0,
            PUBU,
            quality="индекс: частота ураганов × ширина шельфа × низкий берег; "
            "высота в метрах не считается",
        )
    conv_q = (
        "условия месяца: индекс подъёма LI дневной частицы (T + 4 °C) на 500 гПа, разброс "
        "LI по дням σ = 3 K, CAPE ≈ 190·(−LI); доля дней с WMAXSHEAR = √(2·CAPE)·сдвиг "
        "0–500 гПа > 500 м²/с²; индекс, не частота событий"
    )
    if mode == "cape":
        return scale_legend("CAPE-прокси", "Дж/кг", 100.0, 3000.0, YLORRD, quality=conv_q,
                            extra=["Ниже 100 Дж/кг — прозрачно"])  # fmt: skip
    if mode in ("conv", "severe", "tornado", "hail"):
        t = {
            "conv": "Конвективный потенциал (CAPE/1500 × конвективные осадки)",
            "severe": "Условия для сильных гроз: доля дней с WMAXSHEAR > 500 м²/с²",
            "tornado": "Условия для смерчей: сильные грозы × сдвиг > 8 м/с × низкое облако (LCL)",
            "hail": "Условия для крупного града: сильные грозы × низкий уровень 0 °C",
        }[mode]
        extra = []
        if mode in ("tornado", "hail"):
            extra = [
                "Частота смерчей и града не считается: нужна климатология событий; "
                "смерч — узкий след, не весь гекс"
            ]
        return scale_legend(t, "индекс 0–1", 0.0, 1.0, YLORRD, quality=conv_q, extra=extra)
    if mode in ("etc", "ar", "monsoon"):
        name = {
            "etc": "Активность внетропических штормов (Eady)",
            "ar": "Доля дней с атмосферной рекой",
            "monsoon": "Сила муссона (пригодность 5.4)",
        }[mode]
        return scale_legend(name, "", 0.0, 0.3 if mode == "ar" else 1.0, PUBU, quality="прокси 5.4")
    units = {
        "wet_count": ("Сезонов дождей", "", 0, 3, PUBU),
        "dry_deficit": ("Дефицит сухого сезона", "мм", 0, 1500, YLORBR),
        "aridity": ("Аридность 1 − P/PET", "", 0, 1, YLORBR),
        "heat": ("Дней с Tmax ≥35 °C", "дней/мес", 0, 31, REDS),
        "cold": ("Дней с Tmin ≤−25 °C", "дней/мес", 0, 31, PUBU),
        "blizzard": ("Метели (снег × ветер)", "индекс", 0, 1, BUPU),
    }
    if mode == "balance_month":
        return [
            LegendItem("P − PET выбранного месяца, ±200 мм"),
            LegendItem("избыток воды", PRGN_POS),
            LegendItem("дефицит воды", PRGN_NEG),
        ]
    t, u, lo, hi, st = units.get(mode, ("", "", 0, 1, PUBU))
    q = (
        "оценка дней по нормальному разбросу вокруг месячной нормы [A]"
        if mode in ("heat", "cold")
        else ""
    )
    return scale_legend(t, u, lo, hi, st, quality=q)


# -- seismic tab -----------------------------------------------------------------------------
_SEIS_MODES = (
    Option("pga10", "PGA с вероятностью 10% за 50 лет (~475 лет), g"),
    Option("pga2", "PGA с вероятностью 2% за 50 лет (~2475 лет), g"),
    Option("pga10_site", "PGA 10% за 50 лет с учётом грунта (Vs30), g"),
    Option("vs30", "Vs30: скорость поперечных волн в верхних 30 м (прокси), м/с"),
    Option("p50_0.1", "P(PGA ≥0.1 g) за 50 лет"),
    Option("p50_0.2", "P(PGA ≥0.2 g) за 50 лет"),
    Option("p50_0.4", "P(PGA ≥0.4 g) за 50 лет"),
    Option("p1_0.1", "P(PGA ≥0.1 g) за 1 год"),
    Option("m6", "Землетрясения Mw ≥6 в 50 км: в год"),
    Option("suscept", "Тектоническая предрасположенность (индекс)"),
    Option("liquefaction", "Разжижение грунтов (индекс)"),
    Option("eq_landslide", "Сейсмические оползни: доля гекса"),
    Option("tsunami_time", "Цунами: время добегания, мин"),
    Option("tsunami_exp", "Цунами: подверженность берега (индекс)"),
)
_FAULT_COLORS = {
    "subduction_interface": (200, 0, 120),
    "continental_collision_thrust": (180, 60, 0),
    "transform_strike_slip": (0, 110, 200),
    "oceanic_transform": (110, 150, 210),
    "normal_rift": (0, 150, 80),
    "spreading_ridge": (90, 170, 170),
}


def _render_seismic(project, mode, overlays):
    s = A.atlas(project, "seismic")
    if mode == "pga10":
        rgb = paint(project, s["pga_10in50_g"], 0.0, 1.0, YLORRD, zero=0.01)
    elif mode == "pga2":
        rgb = paint(project, s["pga_2in50_g"], 0.0, 1.0, YLORRD, zero=0.01)
    elif mode == "pga10_site":
        rgb = paint(project, s["pga_10in50_site_g"], 0.0, 1.0, YLORRD, zero=0.01)
    elif mode == "vs30":
        rgb = paint(project, 900.0 - np.nan_to_num(s["vs30_proxy_m_s"], nan=900.0), 0.0, 735.0,
                    YLORBR, zero=1.0)  # fmt: skip
    elif mode.startswith("p"):
        horizon, lvl = mode[1:].split("_")
        k = s["map_levels_g"].index(float(lvl))
        p = core.prob_from_rate(s["exceedance_rate"][k], float(horizon))
        rgb = paint(project, p, 0.0, 1.0, YLORRD, zero=1e-3)
    elif mode == "m6":
        rgb = paint(project, s["rate_m6_within_50km"], 1e-4, 1.0, REDS, log=True, zero=1e-4)
    elif mode == "suscept":
        rgb = paint(project, s["susceptibility"], 0.0, 1.0, REDS, zero=0.01)
    elif mode == "liquefaction":
        rgb = paint(project, s["liquefaction_susceptibility"], 0.0, 1.0, BUPU, zero=0.01)
    elif mode == "eq_landslide":
        ex = A.atlas(project, "extra")
        v = ex.get("seismic_landslide_affected_fraction")
        if v is None:
            return _unavailable(project, ex)
        rgb = paint(project, v, 1e-3, 0.3, YLORBR, log=True, zero=1e-3)
    elif mode == "tsunami_time":
        t = s["tsunami"]["arrival_min"]
        ocean = project.hydro.layers["ocean_mask"].astype(bool)
        v = np.where(ocean & np.isfinite(t), np.clip(600.0 - t, 1.0, 600.0), 0.0)
        rgb = paint(project, v, 0.0, 600.0, PUBU, zero=0.5)
    else:
        rgb = paint(project, s["tsunami"]["exposure_index"], 0.0, 1.0, PUBU, zero=0.01)
    return _finish(project, rgb, overlays)


def _vectors_seismic(project, mode, overlays):
    s = A.cached(project, "seismic")
    if not s:
        return []
    lay = project.layout
    hx, hy = lay.centers()
    fx, fy = hx.ravel(), hy.ravel()
    out = []
    if "faults" in overlays:
        for st, col in _FAULT_COLORS.items():
            for seg in s["segments"]:
                if seg["source_type"] != st:
                    continue
                h = np.asarray(seg["hexes"])
                out.append(VectorLayer("points", fx[h], fy[h], col, size=1.5, label=f"fault {st}"))
    if "epicentres" in overlays:
        ev = [e for e in s["catalog"] if e["mw"] >= 7.0]
        if ev:
            out.append(
                VectorLayer(
                    "points",
                    np.array([e["x_km"] for e in ev]),
                    np.array([e["y_km"] for e in ev]),
                    (0, 0, 0),
                    size=3.0,
                    filled=False,
                    label="epicentres Mw>=7",
                )
            )
    return out


def _legend_seismic(project, mode):
    s = A.cached(project, "seismic") or {}
    faults = [LegendItem("Разломы (прокси из кинематики плит):")] + [
        LegendItem(t, c)
        for t, c in (
            ("субдукция", _FAULT_COLORS["subduction_interface"]),
            ("надвиг коллизии", _FAULT_COLORS["continental_collision_thrust"]),
            ("сдвиг", _FAULT_COLORS["transform_strike_slip"]),
            ("океанский трансформ", _FAULT_COLORS["oceanic_transform"]),
            ("рифт (сброс)", _FAULT_COLORS["normal_rift"]),
            ("срединный хребет", _FAULT_COLORS["spreading_ridge"]),
        )
    ]
    q = (
        "PGA прокси: одна опубликованная модель затухания (Fukushima & Tanaka 1990) для всех "
        "источников; на картах PGA 10%/2% — опорная скала (Vs30 = 760 м/с)"
    )
    mb = s.get("moment_budget", {})
    budget = (
        f"Моментный бюджет: {mb.get('moment_rate_nm_yr', 0):.3g} Н·м/год, "
        f"в законе Г–Р {mb.get('gr_moment_nm_yr', 0):.3g}"
    )
    if mode == "vs30":
        return [
            LegendItem("Vs30, м/с (темнее — мягче грунт, сильнее усиление):"),
            LegendItem("< 240 — рыхлые осадки равнин", (140, 45, 4)),
            LegendItem("240–360 — плотные осадки", (217, 95, 14)),
            LegendItem("360–760 — холмы, плотные породы", (254, 196, 79)),
            LegendItem("≥ 760 — скальный грунт (опорный)", (255, 247, 188)),
            LegendItem(
                "Метод: Vs30 по уклону (Wald & Allen 2007, активные области); уклон — склон "
                "холмов по местному перепаду высот, гекс крупнее 1 км. Прокси, не изыскания"
            ),
        ]
    if mode == "pga10_site":
        return (
            scale_legend(
                "PGA 10% за 50 лет на грунте гекса",
                "g",
                0.0,
                1.0,
                YLORRD,
                quality=q,
                extra=[
                    "Грунт: Fa = (760/Vs30)^ma (Borcherdt 1994), ma падает с силой "
                    "сотрясения; на скале множитель 1",
                    budget,
                ],
            )
            + faults
        )
    if mode in ("pga10", "pga2"):
        t = "10% за 50 лет (≈475 лет)" if mode == "pga10" else "2% за 50 лет (≈2475 лет)"
        return (
            scale_legend(
                f"PGA {t}",
                "g",
                0.0,
                1.0,
                YLORRD,
                quality=q,
                extra=[budget, "Пороги иллюстративные, не строительные нормы"],
            )
            + faults
        )
    if mode.startswith("p"):
        horizon, lvl = mode[1:].split("_")
        return (
            scale_legend(
                f"P(PGA ≥{lvl} g) за {horizon} лет", "", 0, 1, YLORRD, quality=q, extra=[budget]
            )
            + faults
        )
    if mode == "m6":
        return (
            scale_legend(
                "Землетрясений Mw ≥6 в радиусе 50 км",
                "1/год",
                1e-4,
                1.0,
                REDS,
                log=True,
                quality="усечённый закон Гутенберга–Рихтера по моментному бюджету",
                extra=[budget],
            )
            + faults
        )
    if mode == "suscept":
        return (
            scale_legend(
                "Тектоническая предрасположенность",
                "индекс",
                0,
                1,
                REDS,
                quality="плотность накопления момента, без частоты",
            )
            + faults
        )
    if mode == "liquefaction":
        return scale_legend(
            "Разжижение", "индекс", 0, 1, BUPU, quality="рыхлые насыщенные осадки × PGA 10%/50 лет"
        )
    if mode == "eq_landslide":
        return scale_legend(
            "Доля гекса круче критического угла при PGA 10%/50 лет",
            "",
            1e-3,
            0.3,
            YLORBR,
            log=True,
            quality="бесконечный склон, псевдостатика k = PGA/2",
        )
    if mode == "tsunami_time":
        return [
            LegendItem(
                "Время добегания длинной волны от ближайшей субдукции (Mw ≥8 "
                "возможно), c = √(g·h), по воде"
            ),
            LegendItem("0–60 мин", PUBU[4]),
            LegendItem("≈5 ч", PUBU[2]),
            LegendItem("≥10 ч", PUBU[0]),
            LegendItem("Высота наката не считается"),
        ]
    return (
        scale_legend(
            "Цунами: подверженность берега",
            "индекс",
            0,
            1,
            PUBU,
            quality="низкий берег × близость источника по воде",
        )
        + faults
    )


# -- dust tab --------------------------------------------------------------------------------
_DUST_MODES = (
    Option("emission", "Источники: эмиссия пыли, кг/м²·год"),
    Option("emission_month", "Эмиссия выбранного месяца, кг/м²"),
    Option("deposition", "Выпадение пыли, кг/м²·год"),
    Option("days", "Дни с выносом пыли (ожидание), в год"),
    Option("erodible", "Доля открытой эрозионно-доступной поверхности"),
    Option("fertility", "Влияние на почвы (±)"),
)


def _render_dust(project, mode, overlays):
    d = A.atlas(project, "dust")
    if not d.get("available"):
        return _unavailable(project, d)
    m = _month(overlays)
    if mode == "emission":
        rgb = paint(project, d["emission_kg_m2_yr"], 1e-3, 10.0, YLORBR, log=True, zero=1e-3)
    elif mode == "emission_month":
        rgb = paint(project, d["emission_monthly_kg_m2"][m], 1e-4, 1.0, YLORBR, log=True, zero=1e-4)
    elif mode == "deposition":
        rgb = paint(project, d["deposition_kg_m2_yr"], 1e-3, 1.0, BUPU, log=True, zero=1e-3)
    elif mode == "days":
        rgb = paint(project, d["event_days_yr"], 1.0, 200.0, YLORRD, log=True, zero=0.5)
    elif mode == "erodible":
        rgb = paint(project, d["erodible_fraction"], 0.0, 1.0, YLORBR, zero=0.01)
    else:
        rgb = paint_signed(project, d["fertility_delta"], 0.5)
    return _finish(project, rgb, overlays)


def _legend_dust(project, mode):
    d = A.cached(project, "dust") or {}
    led = d.get("ledger", {})
    bud = (
        f"Бюджет пыли за год: {led.get('emitted_kg', 0) / 1e9:.3g} млн т; суша "
        f"{led.get('deposited_land_kg', 0) / 1e9:.3g}, "
        f"море {led.get('deposited_water_kg', 0) / 1e9:.3g}, "
        f"за краем {led.get('boundary_out_kg', 0) / 1e9:.3g}, в воздухе "
        f"{led.get('airborne_kg', 0) / 1e9:.3g} млн т"
    )
    q = "порог u*t (влажность, покров), закон Вейбулла ветра, сальтация q ∝ u*³; прокси"
    if mode == "fertility":
        return [
            LegendItem("Влияние пыли на почвы (индекс ±)"),
            LegendItem("+ осаждение (P, K, Ca) на суше", PRGN_POS),
            LegendItem("− вынос тонкой фракции из источника", PRGN_NEG),
            LegendItem("Осаждение в море не повышает плодородие суши"),
            LegendItem(bud),
        ]
    t = {
        "emission": ("Эмиссия пыли", "кг/м²·год", 1e-3, 10.0, YLORBR, True),
        "emission_month": ("Эмиссия месяца", "кг/м²", 1e-4, 1.0, YLORBR, True),
        "deposition": ("Выпадение пыли", "кг/м²·год", 1e-3, 1.0, BUPU, True),
        "days": ("Дней с превышением порога", "дней/год", 1.0, 200.0, YLORRD, True),
        "erodible": ("Эрозионно-доступная доля", "", 0.0, 1.0, YLORBR, False),
    }[mode]
    return scale_legend(t[0], t[1], t[2], t[3], t[4], log=t[5], quality=q, extra=[bud])


# -- summary tab (with hydrology, fires, cryosphere sections) -----------------------------------
_SUM_MODES = (
    Option("count", "Сводка: число опасностей выше порога"),
    Option("dominant", "Сводка: главная опасность гекса"),
    Option("flood", "Гидрология: речные паводки (индекс)"),
    Option("flash", "Гидрология: ливневые паводки (индекс)"),
    Option("glof", "Гидрология: прорывы ледниковых озёр"),
    Option("landslide", "Оползни: доля гекса круче критического угла"),
    Option("avalanche", "Криосфера: лавины (индекс)"),
    Option("sea_ice", "Криосфера: месяцев морского льда"),
    Option("fire_weather", "Пожары: пожарная погода (индекс)"),
    Option("fire", "Пожары: подверженность (погода × топливо)"),
    Option("coastal", "Берег: затопление нагоном (индекс)"),
)
#: (title, part, getter, threshold) of the summary: each is «over its own threshold»
_SUMMARY = (
    (
        "Пеплопад ≥10 кг/м² (P50 ≥10%)",
        "volcano",
        lambda r: core.prob_from_rate(r["exceedance_rate"][1], 50),
        0.10,
        (189, 0, 38),
    ),
    (
        "PGA ≥0.2 g (P50 ≥10%)",
        "seismic",
        lambda r: core.prob_from_rate(r["exceedance_rate"][2], 50),
        0.10,
        (153, 52, 4),
    ),
    (
        "Ураган ≥32.9 м/с (P10 ≥10%)",
        "cyclones",
        lambda r: core.prob_from_rate(r["exceedance_rate"][2], 10),
        0.10,
        (110, 1, 107),
    ),
    (
        "Лава / пирокл. потоки (P100 ≥10%)",
        "vflows",
        lambda r: core.prob_from_rate(np.maximum(r["lava_rate_per_yr"], r["pdc_rate_per_yr"]), 100),
        0.10,
        (165, 15, 21),
    ),
    (
        "Лахары (P100 ≥10%)",
        "vflows",
        lambda r: core.prob_from_rate(r["lahar_rate_per_yr"], 100),
        0.10,
        (84, 39, 143),
    ),
    (
        "Сильные грозы (индекс ≥0.1)",
        "convection",
        lambda r: r["severe_convective_susceptibility_monthly"].max(axis=0),
        0.10,
        (35, 139, 69),
    ),
    ("Пыльные бури ≥30 дней/год", "dust", lambda r: r["event_days_yr"], 30.0, (236, 112, 20)),
    ("Паводки (индекс ≥0.2)", "extra", lambda r: r["flood_susceptibility"], 0.2, (4, 90, 141)),
    ("Оползни (доля ≥5%)", "extra", lambda r: r["landslide_affected_fraction"], 0.05, (102, 66, 0)),
    ("Пожарная погода (≥0.5)", "extra", lambda r: r.get("fire_susceptibility"), 0.5, (240, 59, 32)),
    (
        "Цунами (индекс ≥0.3)",
        "seismic",
        lambda r: r["tsunami"]["exposure_index"],
        0.3,
        (54, 144, 192),
    ),
)


def summary_layers(project) -> list[tuple[str, np.ndarray, tuple]]:
    out = []
    for title, part, get, thr, col in _SUMMARY:
        r = A.atlas(project, part)
        if not r.get("available", True):
            continue
        v = get(r)
        if v is None:
            continue
        v = np.nan_to_num(np.asarray(v, dtype=np.float64))
        out.append((title, v / thr, col))
    return out


def _render_summary(project, mode, overlays):
    if mode in ("count", "dominant"):
        lay = summary_layers(project)
        if not lay:
            return _unavailable(project, {})
        stack = np.stack([v for _t, v, _c in lay])
        if mode == "count":
            n = (stack >= 1.0).sum(axis=0).astype(float)
            rgb = paint(project, n, 0.0, 4.0, YLORRD, zero=0.5)
        else:
            k = np.argmax(stack, axis=0)
            over = stack.max(axis=0) >= 1.0
            cols = np.array([c for _t, _v, c in lay], dtype=np.float64)
            rgb = _relief_gray(project).astype(np.float64)
            rgb[over] = rgb[over] * 0.3 + cols[k[over]] * 0.7
            rgb = rgb.astype(np.uint8)
        return _finish(project, rgb, overlays)
    ex = A.atlas(project, "extra")
    key = {
        "flood": ("flood_susceptibility", 0, 0.5, PUBU, False),
        "flash": ("flash_flood_susceptibility", 0, 1, PUBU, False),
        "glof": ("glof_path_index", 0, 1, PUBU, False),
        "landslide": ("landslide_affected_fraction", 1e-3, 0.3, YLORBR, True),
        "avalanche": ("avalanche_susceptibility", 0, 1, BUPU, False),
        "sea_ice": ("sea_ice_months", 0, 12, PUBU, False),
        "fire_weather": ("fire_weather_index", 0, 1, YLORRD, False),
        "fire": ("fire_susceptibility", 0, 1, YLORRD, False),
        "coastal": ("coastal_flood_exposure", 0, 1, PUBU, False),
    }[mode]
    v = ex.get(key[0])
    if v is None:
        return _finish(project, _unavailable(project, ex), overlays)
    zero = key[1] if key[4] else 0.01
    return _finish(
        project,
        paint(
            project,
            v,
            max(key[1], 1e-3) if key[4] else key[1],
            key[2],
            key[3],
            log=key[4],
            zero=zero,
        ),
        overlays,
    )


def _legend_summary(project, mode):
    if mode == "count":
        return scale_legend(
            "Число опасностей выше своего порога",
            "",
            0,
            4,
            YLORRD,
            extra=["Не вероятность и не ущерб: несоизмеримые величины не складываются; пороги:"]
            + [t for t, *_ in _SUMMARY],
        )
    if mode == "dominant":
        return [LegendItem("Опасность, сильнее всего превышающая свой порог:")] + [
            LegendItem(t, c) for t, _p, _g, _thr, c in _SUMMARY
        ]
    names = {
        "flood": "Речные паводки: пойма × сезонный пик стока (индекс, не период повторения)",
        "flash": "Ливневые паводки: дождь сильнее впитывания на крутых склонах (индекс)",
        "glof": "Путь возможного прорыва озера у ледника; объём ограничен водой озера",
        "landslide": "Доля гекса круче критического угла бесконечного склона (FS<1)",
        "avalanche": "Лавины: снег × склоны 28–50° (индекс)",
        "sea_ice": "Месяцев с морским льдом >15% (5.3)",
        "fire_weather": "Пожарная погода: сухие месяцы × тепло × ветер (без топлива)",
        "fire": "Подверженность пожарам: погода × топливо; без топлива — 0",
        "coastal": "Затопление нагоном (индекс; высота в метрах не считается)",
    }
    return [
        LegendItem(names[mode]),
        LegendItem("слабо", PUBU[1]),
        LegendItem("сильно", PUBU[4]),
        LegendItem("штриховка — неизвестно", HATCH[0]),
    ]


#: The parts each hazard tab needs (computed in the background before the first draw).
VIEW_PARTS = {
    "hazards_volcanic": ("volcano", "vflows"),
    "hazards_climate": ("climate", "cyclones", "convection"),
    "seismicity": ("seismic", "extra"),
    "hazards_dust": ("dust",),
    "hazards_summary": ("volcano", "vflows", "seismic", "cyclones", "convection", "dust", "extra"),
}

register_view(
    ViewSpec(
        id="hazards_volcanic",
        title="Вулканические опасности",
        stage="v51",
        layers=("volcano_status", "tephra_load_kg_m2"),
        modes=_VOL_MODES,
        overlays=(
            Option("volcanoes", "Вулканы", True),
            Option("coast", "Берег", True),
            Option("rivers", "Реки"),
        ),
        note="Атлас по готовому миру: пеплопад (частота, P за горизонт, сценарий), источники, "
        "плодородие. Клик по карте выбирает ближайший вулкан для сценария",
        render=_render_volcano,
        legend=_legend_volcano,
        vectors=_vectors_volcano,
        months=True,
    )
)
register_view(
    ViewSpec(
        id="hazards_climate",
        title="Климатические опасности",
        stage="v45",
        layers=("precip_monthly_mm", "pet_monthly_mm"),
        modes=_CLIM_MODES,
        overlays=(Option("tracks", "Треки циклонов"), Option("coast", "Берег", True)),
        note="Сезоны дождей и засух, муссоны, циклоны, грозы, жара/холод, метели; без "
        "профиля атмосферы — индексы, не проценты",
        render=_render_climate,
        legend=_legend_climate,
        vectors=_vectors_climate,
        months=True,
    )
)
register_view(
    ViewSpec(
        id="seismicity",
        title="Землетрясения",
        stage="v4",
        layers=("plate_id", "boundary_type", "velocity_x", "velocity_y"),
        modes=_SEIS_MODES,
        overlays=(
            Option("faults", "Разломы", True),
            Option("epicentres", "Эпицентры Mw ≥7"),
            Option("coast", "Берег", True),
        ),
        note="Источники из кинематики плит, моментный бюджет, вероятностная карта колебаний "
        "(прокси PGA), разжижение, цунами",
        render=_render_seismic,
        legend=_legend_seismic,
        vectors=_vectors_seismic,
    )
)
register_view(
    ViewSpec(
        id="hazards_dust",
        title="Пыльные бури",
        stage="v50",
        layers=("cover_bare_soil", "soil_storage_monthly_mm"),
        modes=_DUST_MODES,
        overlays=(Option("coast", "Берег", True),),
        note="Источники, перенос и выпадение пыли с общим балансом массы",
        render=_render_dust,
        legend=_legend_dust,
        months=True,
    )
)
register_view(
    ViewSpec(
        id="hazards_summary",
        title="Природные опасности",
        stage="v50",
        layers=("land_mask",),
        modes=_SUM_MODES,
        overlays=(Option("coast", "Берег", True), Option("rivers", "Реки")),
        note="Сводка: какие опасности превышают свой порог в гексе (не сумма); гидрология, "
        "оползни, криосфера, пожары, берег",
        render=_render_summary,
        legend=_legend_summary,
    )
)
