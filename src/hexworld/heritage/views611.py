"""Map tab «Рельеф: геологическое наследие» (TZ 6.1.1 §9).

Display only: the provinces, structures and heritage relief are read from the v3 layers;
the local relief and the flat diagnostics are computed from the stored final elevation
(physical windows in km) and cached on the project for the session — switching tabs never
regenerates anything, and the physical arrays are never written."""

from __future__ import annotations

import numpy as np

from ..views import (
    LegendItem,
    Option,
    ViewSpec,
    _diverging,
    _relief_gray,
    _shade,
    id_colors,
    mask_rim,
    register_view,
)
from .model import KIND_TITLES, STRUCTURE_TITLES

KIND_RGB = {
    0: (150, 150, 150),
    1: (196, 120, 80),  # shield
    2: (226, 205, 140),  # platform
    3: (120, 160, 110),  # accreted terrane
    4: (150, 110, 170),  # young mobile belt
}
STRUCT_RGB = {
    0: None,
    1: (170, 60, 40),
    2: (230, 40, 30),
    3: (60, 90, 170),
    4: (230, 170, 50),
    5: (120, 150, 100),
    6: (130, 130, 130),
}
MODES = (
    ("hillshade", "Отмывка ×20 (видны перепады равнин)"),
    ("provinces", "Геологические провинции"),
    ("structures", "Древние структуры"),
    ("heritage", "Вклад наследия в высоту"),
    ("relief150", "Локальный перепад R150 (окно 150 км)"),
    ("flat", "Плоские участки (аудит 6.1.1)"),
    ("basement_age", "Возраст фундамента"),
)


def _blend(base, color, mask, a):
    base[mask] = ((1.0 - a) * base[mask] + a * np.asarray(color, dtype=np.float64)).astype(np.uint8)


def diagnostics(project):
    """Cached multi-scale relief diagnostics of the final surface (land only)."""
    from ..geomorph import relief_diag as rd

    z = np.asarray(project.hydro.layers["elevation_m"], dtype=np.float64)
    key = (id(project.hydro), z.shape, float(np.nansum(z[:: max(1, z.shape[0] // 7)])))
    cache = getattr(project, "_relief611_diag", None)
    if cache is not None and cache[0] == key:
        return cache[1]
    land = np.asarray(project.hydro.layers["land_mask"], dtype=bool)
    active = np.asarray(project.hist.layers["boundary_class"]) > 0
    arrs, summary = rd.flat_diagnostics(z.ravel(), land.ravel(), project.layout, active.ravel())
    out = {
        k: (v.reshape(z.shape) if isinstance(v, np.ndarray) and v.size == z.size else v)
        for k, v in arrs.items()
    }
    out["summary"] = summary
    try:
        project._relief611_diag = (key, out)
    except Exception:  # noqa: BLE001 - a frozen project just recomputes
        pass
    return out


def _render(project, mode, overlays):
    H = project.hist.layers
    land = np.asarray(project.hydro.layers["land_mask"], dtype=bool)
    rgb = _relief_gray(project).astype(np.float64)
    if mode == "hillshade":
        from ..views import hillshade, hypsometric

        z = np.asarray(project.hydro.layers["elevation_m"], dtype=np.float64)
        sea = project.current_sea_level_m
        # the usual tint, but 20x the usual vertical exaggeration of the shading: relief of
        # a few hundred metres over 100 km (old belts, uplands) becomes visible (TZ §9)
        shade = hillshade(z, project.layout, exaggeration=280.0)
        base = hypsometric(z - sea, ~land).astype(np.float64)
        rgb = np.where(land[..., None], base * (0.25 + 0.95 * shade[..., None]), base)
        rgb = rgb.clip(0, 255).astype(np.uint8)
    elif mode == "provinces":
        kind = np.asarray(H["geo_province_kind"])
        pid = np.asarray(H["geo_province_id"])
        cols = id_colors(int(pid.max()) + 2)
        for k, c in KIND_RGB.items():
            m = (kind == k) & (pid >= 0)
            if m.any():
                tone = 0.75 * np.asarray(c, float) + 0.25 * cols[np.maximum(pid[m], 0)]
                rgb[m] = 0.35 * rgb[m] + 0.65 * tone
        rgb = rgb.astype(np.uint8)
        edge = np.zeros(pid.shape, dtype=bool)
        for v in np.unique(pid[pid >= 0]):
            edge |= mask_rim(pid == v, project.layout) & (pid >= 0)
        _shade(rgb, edge, 0.45)
    elif mode == "structures":
        st = np.asarray(H["heritage_structure"])
        out = rgb.astype(np.uint8)
        for k, c in STRUCT_RGB.items():
            if c is not None:
                _blend(out, c, st == k, 0.7 if k not in (5, 6) else 0.45)
        rgb = out
    elif mode == "heritage":
        her = np.asarray(H["heritage_relief_m"], dtype=np.float64)
        col = _diverging(her, 600.0).astype(np.float64)
        has = np.abs(her) > 1.0
        rgb[has] = 0.3 * rgb[has] + 0.7 * col[has]
        rgb = rgb.astype(np.uint8)
    elif mode == "relief150":
        d = diagnostics(project)
        r = d["R150_m"]
        t = np.clip(np.log10(np.maximum(np.nan_to_num(r, nan=1.0), 1.0)) / np.log10(3000.0), 0, 1)
        lut = np.array(
            [
                [40, 40, 120],
                [60, 140, 200],
                [120, 200, 120],
                [240, 210, 90],
                [200, 90, 50],
                [250, 250, 250],
            ],
            dtype=np.float64,
        )
        pos = t * (len(lut) - 1)
        i0 = np.floor(pos).astype(int).clip(0, len(lut) - 2)
        f = (pos - i0)[..., None]
        col = (1 - f) * lut[i0] + f * lut[i0 + 1]
        ok = land & np.isfinite(r)
        rgb[ok] = col[ok]
        rgb = rgb.astype(np.uint8)
    elif mode == "flat":
        d = diagnostics(project)
        out = rgb.astype(np.uint8)
        _blend(out, (90, 170, 230), d["flat_candidate"] & land, 0.55)
        _blend(out, (220, 60, 60), d["unexplained_flat"] & land & ~d["flat_candidate"], 0.7)
        _blend(out, (240, 200, 40), d["near_constant"] & land, 0.75)
        rgb = out
    else:  # basement age
        age = np.asarray(H["basement_age_ma"], dtype=np.float64)
        t = np.clip(np.nan_to_num(age, nan=0.0) / 3500.0, 0, 1)
        col = np.stack([90 + 150 * t, 170 - 60 * t, 200 - 150 * t], axis=-1)
        ok = np.isfinite(age)
        rgb[ok] = 0.35 * rgb[ok] + 0.65 * col[ok]
        rgb = rgb.astype(np.uint8)
    rgb = rgb.astype(np.uint8)
    if "coast" in overlays:
        _shade(rgb, mask_rim(land, project.layout), 0.55)
    return rgb


def _legend(project, mode):
    H = project.hist.layers if project.hist is not None else {}
    items = []
    model = project.config.history.relief_model
    if model == "legacy" or "geo_province_kind" not in H:
        items.append(
            LegendItem(
                "Мир создан в режиме рельефа «как до 6.1.1»: провинций и "
                "древних структур нет (переключите «Рельеф материков»)"
            )
        )
    items.append(
        LegendItem(
            "Геологическое наследие — модельная предыстория (generated prior), "
            "не реконструкция реального прошлого; параметры предварительные"
        )
    )
    if mode == "hillshade":
        items.append(
            LegendItem(
                "цвет — высота как на вкладке «Рельеф»; тени с вертикальным "
                "преувеличением ×20 (свет с северо-запада): видны древние "
                "пояса, своды и гряды высотой в сотни метров"
            )
        )
    if mode == "provinces":
        for k, t in KIND_TITLES.items():
            if k:
                items.append(LegendItem(t, KIND_RGB[k]))
        items.append(LegendItem("тёмные линии — границы провинций (древние швы)"))
    elif mode == "structures":
        for k, t in STRUCTURE_TITLES.items():
            if STRUCT_RGB.get(k) is not None:
                items.append(LegendItem(t, STRUCT_RGB[k]))
    elif mode == "heritage":
        items.append(LegendItem("коричневое — поднято наследием, синее — опущено (±600 м)"))
    elif mode == "relief150":
        d = diagnostics(project)
        s = d["summary"]
        items.append(
            LegendItem(
                "R150 = P95 − P05 высоты суши в радиусе 150 км; шкала логарифмическая 1 м … 3 км"
            )
        )
        q = s["R_land"].get("R150")
        if q:
            items.append(
                LegendItem(
                    f"по суше: медиана {q['q50']:.0f} м, P05 {q['q05']:.0f} м, P95 {q['q95']:.0f} м"
                )
            )
    elif mode == "flat":
        d = diagnostics(project)
        s = d["summary"]
        items.append(
            LegendItem("плоский кандидат: R150 ≤ 30 м и медианный уклон ≤ 0.15°", (90, 170, 230))
        )
        items.append(LegendItem("почти константа: размах в 150 км ≤ 1 м", (240, 200, 40)))
        items.append(
            LegendItem(
                f"плоское — {100 * s['flat_fraction_land']:.1f} % суши; "
                f"крупнейшее пятно {s['largest_flat_km2'][0] / 1e6:.2f} млн км²"
                if s["largest_flat_km2"]
                else "плоских пятен нет"
            )
        )
    else:
        items.append(LegendItem("голубое — молодой фундамент, рыжее — древний (до 3.5 млрд лет)"))
    return items


register_view(
    ViewSpec(
        id="heritage",
        title="Рельеф: геологическое наследие",
        stage="v4",
        layers=("geo_province_kind", "heritage_structure", "heritage_relief_m"),
        modes=tuple(Option(k, t) for k, t in MODES),
        overlays=(Option("coast", "Берег", True),),
        note="Провинции, древние швы, реактивации, блоки и своды (6.1.1); аудит плоских "
        "участков по физическим окнам",
        render=_render,
        legend=_legend,
    )
)
