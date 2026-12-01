"""Thematic PNG maps of the AI package (TZ 6.1.4 §4, §5): the existing tab renderer on an
offscreen surface, one shared transform for every map of a package (same bbox, scale and
map rectangle; title and legend slots reserved before the transform is computed), the
sector grid A–H × 1–6, a scale bar in km, short-ID markers with collision avoidance (an ID
that does not fit is reported as marker_hidden, never silently dropped) and a legend with
units. Independent of the screen, zoom, current tab and DPI."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import numpy as np

#: minimum text sizes at 1280 px on the long side (§3): ids 12, legend 13
ID_PX_1280 = 13.0
LEGEND_PX_1280 = 14.0
TITLE_PX_1280 = 18.0
LEGEND_ROWS = 7

GROUP_STYLE = {  # resource group -> (shape, colour)
    "ferrous": ("square", (120, 70, 50)),
    "base_metals": ("circle", (200, 90, 30)),
    "precious": ("star", (225, 175, 0)),
    "critical": ("diamond", (170, 40, 160)),
    "fuels": ("triangle", (25, 25, 25)),
    "chem_agro": ("hexagon", (40, 150, 90)),
    "gems": ("pentagon", (30, 150, 210)),
    "industrial_building": ("cross", (110, 110, 110)),
}


@dataclass(frozen=True)
class Frame:
    """The shared frame of every map of one package."""

    width: int
    height: int
    map_x: int
    map_y: int
    map_w: int
    map_h: int
    km_per_px: float
    bbox: tuple
    scale: float  # text scale (long side / 1280)
    legend_y: int
    legend_h: int
    title_h: int

    def to_px(self, x_km, y_km):
        return (
            self.map_x + (np.asarray(x_km) - self.bbox[0]) / self.km_per_px,
            self.map_y + (np.asarray(y_km) - self.bbox[1]) / self.km_per_px,
        )


def make_frame(bbox, prof: dict) -> Frame:
    long = int(prof["long_side_px"])
    short_max = int(prof.get("short_side_max_px", round(long * 0.9)))
    s = long / 1280.0
    margin = int(round(34 * s))
    title_h = int(round(TITLE_PX_1280 * s * 2.0))
    leg_row = LEGEND_PX_1280 * s * 1.45
    legend_h = int(round(LEGEND_ROWS * leg_row + 2 * 10 * s))
    bw, bh = bbox[2] - bbox[0], bbox[3] - bbox[1]
    a = bw / bh
    fixed_v = title_h + legend_h + 2 * margin
    if a >= 1.0:  # landscape: width is the long side
        map_w = long - 2 * margin
        map_h = map_w / a
        if map_h + fixed_v > short_max:
            map_h = short_max - fixed_v
            map_w = map_h * a
    else:  # portrait: height is the long side
        map_h = long - fixed_v
        map_w = map_h * a
        if map_w + 2 * margin > short_max:
            map_w = short_max - 2 * margin
            map_h = map_w / a
    map_w, map_h = int(math.floor(map_w)), int(math.floor(map_h))
    width = map_w + 2 * margin
    height = map_h + fixed_v
    kmpp = max(bw / map_w, bh / map_h)
    return Frame(
        width,
        height,
        margin,
        title_h + margin,
        map_w,
        map_h,
        kmpp,
        tuple(bbox),
        s,
        title_h + 2 * margin + map_h,
        legend_h,
        title_h,
    )


def ensure_qt():
    """A Qt application for fonts and painting (offscreen when none is running). A widgets
    QApplication, so the same process can still open dialogs afterwards."""
    from PySide6.QtCore import QCoreApplication
    from PySide6.QtWidgets import QApplication

    app = QCoreApplication.instance()
    if app is None:
        os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
        app = QApplication([])
        ensure_qt._app = app  # keep alive
    return app


# -- map plan --------------------------------------------------------------------------------


@dataclass
class MapSpec:
    file: str
    title: str
    meaning: str
    view: str
    mode: str
    overlays: frozenset
    kinds: str  # short-id kinds drawn on the map, in priority order
    symbols: bool = False  # mineral district symbols
    min_q: float = 1000.0  # rivers drawn from this mean discharge, m³/s

    def __post_init__(self):
        if self.view == "relief":
            self.min_q = 100.0
        elif self.view == "biomes":
            self.min_q = 300.0


def plan_maps(bundle) -> list:
    """The maps of the profile that can be drawn from the available owners; the others are
    listed as skipped (manifest), never drawn blank."""
    from .. import views

    req = bundle.request
    names = req.maps or bundle.prof["maps"]
    eA, eB = bundle.eras["A"], bundle.eras["B"]
    titles = __import__("hexworld.aiexport.core", fromlist=["profiles"]).profiles()["map_titles"]
    civ = bundle.ana is not None
    rv = frozenset({"coast", "rivers", "lakes"})
    cand = {
        "01_RELIEF.png": MapSpec(
            "01_RELIEF.png",
            titles["01_RELIEF.png"],
            "рельеф и глубины с отмывкой, береговая линия, реки по расходу, озёра; "
            "ID морей, рек, озёр, районов",
            "relief",
            "shaded",
            rv,
            "SVLR",
        ),
        "02_NATURE.png": MapSpec(
            "02_NATURE.png",
            titles["02_NATURE.png"],
            "группы биомов 5.0 (точное соответствие в легенде), реки; ID районов",
            "biomes",
            "family",
            frozenset({"coast", "rivers"}),
            "RV",
        ),
        "03_RESOURCES.png": MapSpec(
            "03_RESOURCES.png",
            titles["03_RESOURCES.png"],
            "минеральные районы на серой карте высот: форма значка — группа "
            "сырья, контур — выход на поверхность / скрытые",
            "heights",
            "gray",
            frozenset({"coast"}),
            "M",
            True,
        ),
        "04_ANCIENT.png": MapSpec(
            "04_ANCIENT.png",
            f"{titles['04_ANCIENT.png']} — {eA[1]}",
            f"индекс освоения 6.0.1 для «{eA[1]}» (0–100, единая шкала), "
            "реки; узлы G и кандидаты происхождения O (условно)",
            "civ_epochs",
            eA[0],
            frozenset({"rivers"}),
            "GOV",
        ),
        "05_INDUSTRIAL.png": MapSpec(
            "05_INDUSTRIAL.png",
            f"{titles['05_INDUSTRIAL.png']} — {eB[1]}",
            f"индекс освоения 6.0.1 для «{eB[1]}» (та же шкала, что 04), "
            "реки; сырьевые районы M и узлы G",
            "civ_epochs",
            eB[0],
            frozenset({"rivers"}),
            "GM",
            True,
        ),
        "02_OVERVIEW.png": MapSpec(
            "02_OVERVIEW.png",
            titles["02_OVERVIEW.png"] + f" — {eA[1]}",
            f"индекс освоения «{eA[1]}», сырьевые районы M и узлы G",
            "civ_epochs",
            eA[0],
            frozenset({"rivers"}),
            "GM",
            True,
        ),
        "02_NATURE_RESOURCES.png": MapSpec(
            "02_NATURE_RESOURCES.png",
            titles["02_NATURE_RESOURCES.png"],
            "группы биомов и минеральные районы M; ID районов R",
            "biomes",
            "family",
            frozenset({"coast", "rivers"}),
            "RM",
            True,
        ),
        "03_STRATEGY.png": MapSpec(
            "03_STRATEGY.png",
            titles["03_STRATEGY.png"] + f" — {eA[1]}",
            f"индекс освоения «{eA[1]}», узлы G, реки V",
            "civ_epochs",
            eA[0],
            frozenset({"rivers"}),
            "GV",
        ),
        "06_AGRICULTURE.png": MapSpec(
            "06_AGRICULTURE.png",
            titles["06_AGRICULTURE.png"],
            "индекс земледелия 6.0.1 (без урожаев в тоннах)",
            "civ_economy",
            "crops",
            frozenset({"rivers"}),
            "R",
        ),
        "07_NAVIGATION.png": MapSpec(
            "07_NAVIGATION.png",
            titles["07_NAVIGATION.png"],
            "доступ к водным путям 6.0.1",
            "civ_transport",
            "access",
            frozenset({"rivers"}),
            "VG",
        ),
        "08_ORIGIN.png": MapSpec(
            "08_ORIGIN.png",
            titles["08_ORIGIN.png"],
            "экран среды: кандидаты происхождения (условно)",
            "civ_origin",
            "screen",
            frozenset(),
            "O",
        ),
    }
    out, skipped = [], []
    cap = int(bundle.prof["max_maps"])
    for nm in names:
        sp = cand.get(nm)
        if sp is None:
            skipped.append((nm, "неизвестная карта"))
            continue
        if sp.symbols and sp.kinds.startswith("M") and not bundle.objects.get("M"):
            skipped.append((nm, "нет минеральных районов (недра 5.5.1 не рассчитаны или пусты)"))
            continue
        if sp.view.startswith("civ_") and not civ:
            skipped.append((nm, "нет анализа 6.0.1"))
            continue
        spec = views.VIEWS.get(sp.view)
        if spec is None or not spec.availability(bundle.project)[0]:
            skipped.append((nm, "слой недоступен"))
            continue
        if len(out) >= cap:
            skipped.append((nm, f"превышен предел профиля ({cap} карт)"))
            continue
        out.append(sp)
    return out, skipped


# -- drawing ---------------------------------------------------------------------------------


def _font(px: float, bold=False, italic=False):
    from PySide6.QtGui import QFont

    f = QFont()
    f.setPixelSize(max(1, int(round(px))))
    f.setBold(bold)
    f.setItalic(italic)
    return f


def _halo_text(p, x, y, text, font, color, halo=(255, 255, 255)):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QPainterPath, QPen

    path = QPainterPath()
    path.addText(QPointF(x, y), font, text)
    p.setPen(QPen(QColor(*halo, 235), max(2.0, font.pixelSize() * 0.22)))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawPath(path)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor(*color))
    p.drawPath(path)


def _shape(p, kind, x, y, r, fill, dashed=False):
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QPen, QPolygonF

    pen = QPen(QColor(15, 15, 15), max(1.4, r * 0.28))
    if dashed:
        pen.setStyle(Qt.PenStyle.DashLine)
        pen.setColor(QColor(60, 60, 60))
    p.setPen(pen)
    p.setBrush(QColor(*fill))

    def poly(n, rot=-math.pi / 2, rr=None):
        pts = []
        for k in range(n):
            a = rot + 2 * math.pi * k / n
            rad = r if rr is None else rr[k % len(rr)]
            pts.append(QPointF(x + rad * math.cos(a), y + rad * math.sin(a)))
        p.drawPolygon(QPolygonF(pts))

    if kind == "circle":
        p.drawEllipse(QPointF(x, y), r, r)
    elif kind == "square":
        p.drawRect(int(x - r * 0.85), int(y - r * 0.85), int(1.7 * r), int(1.7 * r))
    elif kind == "triangle":
        poly(3)
    elif kind == "diamond":
        poly(4)
    elif kind == "pentagon":
        poly(5)
    elif kind == "hexagon":
        poly(6, 0.0)
    elif kind == "star":
        poly(10, -math.pi / 2, [r * 1.15, r * 0.5])
    elif kind == "cross":
        poly(12, -math.pi / 2, [r, r * 0.45, r * 0.45])
    else:
        p.drawEllipse(QPointF(x, y), r, r)


GROUP_SHORT = {
    "ferrous": "Fe и легирующие",
    "base_metals": "Цветные",
    "precious": "Благородные",
    "critical": "Редкие, критичные",
    "fuels": "Топливо",
    "chem_agro": "Хим. и агро",
    "gems": "Самоцветы",
    "industrial_building": "Пром. и строит.",
}

KIND_STYLE = {  # short-id kind -> (text colour, marker)
    "R": ((90, 40, 10), "dot"),
    "V": ((10, 60, 150), "none"),
    "L": ((10, 80, 170), "dot"),
    "S": ((20, 60, 140), "none"),
    "M": ((20, 20, 20), "symbol"),
    "G": ((150, 20, 20), "triangle"),
    "O": ((90, 20, 120), "ring"),
    "C": ((40, 40, 40), "none"),
    "W": ((60, 60, 60), "dot"),
}


def render_map(bundle, spec: MapSpec, frame: Frame, cancel=None):
    """One map as a QImage (RGB888) plus the ids whose label did not fit."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QImage, QPainter, QPen

    from .. import render, views

    ensure_qt()
    project = bundle.project
    rgb = views.view_rgb(project, spec.view, spec.mode, spec.overlays)
    x0, y0 = frame.bbox[0], frame.bbox[1]
    img = render.render_view(
        project.layout, rgb, x0, y0, frame.km_per_px, frame.map_w, frame.map_h, outline=False
    )
    # rivers: the 6.1.2 lines of the tab, thinned to the rivers that matter at this scale
    # (a fixed discharge floor per map, never normalised to the window)
    vec = views.view_vectors(project, spec.view, spec.mode, spec.overlays - {"rivers"})
    if "rivers" in spec.overlays:
        vec += views._river_vectors(project, spec.min_q)
    if cancel is not None and cancel():
        return None, []
    img = np.ascontiguousarray(img, dtype=np.uint8)
    q = QImage(
        img.data, frame.map_w, frame.map_h, 3 * frame.map_w, QImage.Format.Format_RGB888
    ).copy()
    out = QImage(frame.width, frame.height, QImage.Format.Format_RGB888)
    out.fill(QColor(252, 252, 250))
    p = QPainter(out)
    p.setRenderHint(QPainter.RenderHint.Antialiasing, True)
    p.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)
    s = frame.scale
    # title (left) and the file name (right) never overlap: the title is elided if needed
    from PySide6.QtGui import QFontMetricsF

    sub = _font(LEGEND_PX_1280 * s * 0.92)
    subtxt = f"{spec.file} · гекс {project.layout.spacing_km:.0f} км"
    sub_w = QFontMetricsF(sub).horizontalAdvance(subtxt) + 16 * s
    tf = _font(TITLE_PX_1280 * s, bold=True)
    title = QFontMetricsF(tf).elidedText(
        spec.title, Qt.TextElideMode.ElideRight, frame.map_w - sub_w
    )
    p.setFont(tf)
    p.setPen(QColor(20, 20, 20))
    p.drawText(
        QRectF(frame.map_x, 0, frame.map_w - sub_w, frame.title_h),
        int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft),
        title,
    )
    p.setFont(sub)
    p.setPen(QColor(90, 90, 90))
    p.drawText(
        QRectF(frame.map_x, 0, frame.map_w, frame.title_h),
        int(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight),
        subtxt,
    )
    # the map and its frame
    p.drawImage(frame.map_x, frame.map_y, q)
    p.setClipRect(QRectF(frame.map_x, frame.map_y, frame.map_w, frame.map_h))
    _draw_vectors(p, vec, frame)
    p.setClipping(False)
    p.setPen(QPen(QColor(40, 40, 40), 1.2))
    p.setBrush(Qt.BrushStyle.NoBrush)
    p.drawRect(QRectF(frame.map_x, frame.map_y, frame.map_w, frame.map_h))
    _sectors(p, bundle.grid, frame)
    bar = _scale_bar(None, frame)
    p.setClipRect(QRectF(frame.map_x, frame.map_y, frame.map_w, frame.map_h))
    hidden = _markers(p, bundle, spec, frame, reserved=[bar])
    p.setClipping(False)
    _scale_bar(p, frame)
    _legend(p, bundle, spec, frame)
    p.end()
    return out, hidden


def _draw_vectors(p, layers, frame):
    """Vector overlays of the tab (rivers by discharge, lines, points) drawn by QPainter in
    the shared frame: the same geometry and widths as the window, antialiased."""
    from PySide6.QtCore import QPointF, Qt
    from PySide6.QtGui import QColor, QPen, QPolygonF

    styles = {"solid": Qt.PenStyle.SolidLine, "dash": Qt.PenStyle.DashLine,
              "dot": Qt.PenStyle.DotLine}  # fmt: skip
    for layer in layers:
        if layer.kind == "lines":
            pen = QPen(QColor(*layer.color), max(1.0, float(layer.size)))
            pen.setStyle(styles.get(getattr(layer, "style", "solid"), Qt.PenStyle.SolidLine))
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            p.setPen(pen)
            p.setBrush(Qt.BrushStyle.NoBrush)
            for xs, ys in zip(layer.x, layer.y, strict=True):
                px, py = frame.to_px(np.asarray(xs, float), np.asarray(ys, float))
                if px.size < 2:
                    continue
                # vertices closer than ~0.7 px add nothing at this scale: keep the ends
                step = np.hypot(np.diff(px), np.diff(py))
                keep = np.ones(px.size, bool)
                if px.size > 2:
                    acc = np.cumsum(step)
                    bins = np.floor(acc / 0.7)
                    keep[1:] = np.r_[bins[1:] != bins[:-1], True]
                    keep[-1] = True
                xs_, ys_ = px[keep].tolist(), py[keep].tolist()
                p.drawPolyline(QPolygonF([QPointF(a, b) for a, b in zip(xs_, ys_, strict=True)]))
        else:
            px, py = frame.to_px(np.asarray(layer.x, float), np.asarray(layer.y, float))
            r = max(1.0, float(layer.size), float(layer.size_km) / frame.km_per_px)
            p.setPen(QPen(QColor(20, 20, 20), 1.0))
            p.setBrush(QColor(*layer.color) if layer.filled else Qt.BrushStyle.NoBrush)
            for a, b in zip(np.ravel(px).tolist(), np.ravel(py).tolist(), strict=True):
                p.drawEllipse(QPointF(a, b), r, r)


def _sectors(p, grid, frame):
    from PySide6.QtCore import QPointF, QRectF, Qt
    from PySide6.QtGui import QColor, QPen

    s = frame.scale
    pen = QPen(QColor(30, 30, 30, 110), max(1.0, 1.0 * s))
    pen.setStyle(Qt.PenStyle.DashLine)
    f = _font(ID_PX_1280 * s, bold=True)
    p.setFont(f)
    bx0, by0, bx1, by1 = frame.bbox
    dx = (grid.xmax - grid.xmin) / grid.cols
    dy = (grid.ymax - grid.ymin) / grid.rows
    for c in range(grid.cols + 1):
        x = grid.xmin + c * dx
        if bx0 < x < bx1:
            px, _ = frame.to_px(x, by0)
            p.setPen(pen)
            p.drawLine(QPointF(px, frame.map_y), QPointF(px, frame.map_y + frame.map_h))
    for r in range(grid.rows + 1):
        y = grid.ymin + r * dy
        if by0 < y < by1:
            _, py = frame.to_px(bx0, y)
            p.setPen(pen)
            p.drawLine(QPointF(frame.map_x, py), QPointF(frame.map_x + frame.map_w, py))
    p.setPen(QColor(40, 40, 40))
    for c in range(grid.cols):
        xa, xb = max(bx0, grid.xmin + c * dx), min(bx1, grid.xmin + (c + 1) * dx)
        if xb - xa <= 0:
            continue
        pa, _ = frame.to_px(xa, by0)
        pb, _ = frame.to_px(xb, by0)
        p.drawText(
            QRectF(pa, frame.map_y - frame.map_x, pb - pa, frame.map_x),
            int(Qt.AlignmentFlag.AlignCenter),
            chr(ord("A") + c),
        )
    for r in range(grid.rows):
        ya, yb = max(by0, grid.ymin + r * dy), min(by1, grid.ymin + (r + 1) * dy)
        if yb - ya <= 0:
            continue
        _, pa = frame.to_px(bx0, ya)
        _, pb = frame.to_px(bx0, yb)
        p.drawText(
            QRectF(0, pa, frame.map_x, pb - pa), int(Qt.AlignmentFlag.AlignCenter), str(r + 1)
        )


def _scale_bar(p, frame):
    """Draw the scale bar (or, with ``p`` None, only return its box)."""
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QPen

    s = frame.scale
    target = frame.map_w * 0.18 * frame.km_per_px
    mag = 10 ** math.floor(math.log10(target))
    km = max(v * mag for v in (1, 2, 5) if v * mag <= target)
    px = km / frame.km_per_px
    x0 = frame.map_x + 14 * s
    y0 = frame.map_y + frame.map_h - 16 * s
    h = 6 * s
    box = QRectF(x0 - 6 * s, y0 - 26 * s, px + 12 * s, 36 * s)
    if p is None:
        return box
    p.setPen(QPen(QColor(20, 20, 20), 1.0))
    p.setBrush(QColor(255, 255, 255, 220))
    p.drawRect(box)
    p.setBrush(QColor(20, 20, 20))
    p.drawRect(QRectF(x0, y0, px / 2, h))
    p.setBrush(QColor(255, 255, 255))
    p.drawRect(QRectF(x0 + px / 2, y0, px / 2, h))
    p.setFont(_font(ID_PX_1280 * s))
    p.setPen(QColor(20, 20, 20))
    lab = f"{km:,.0f} км".replace(",", " ")
    p.drawText(QRectF(x0, y0 - 24 * s, px, 22 * s), int(Qt.AlignmentFlag.AlignCenter), lab)


def _markers(p, bundle, spec, frame, reserved=()) -> list:
    from PySide6.QtCore import QPointF, QRectF
    from PySide6.QtGui import QColor, QFontMetricsF, QPen

    s = frame.scale
    font = _font(ID_PX_1280 * s, bold=True)
    fm = QFontMetricsF(font)
    placed: list = list(reserved)
    hidden: list = []
    r = 6.0 * s
    if spec.symbols and "M" in spec.kinds:
        # every other district of the scope as a small faint symbol without an id
        p.setOpacity(0.55)
        for x, y, g in bundle.extra.get("M_all", []):
            if frame.bbox[0] <= x <= frame.bbox[2] and frame.bbox[1] <= y <= frame.bbox[3]:
                px, py = frame.to_px(x, y)
                shape, fill = GROUP_STYLE.get(g, ("circle", (120, 120, 120)))
                _shape(p, shape, float(px), float(py), r * 0.7, fill)
        p.setOpacity(1.0)
    bx0, by0, bx1, by1 = frame.bbox
    items = []
    for k in spec.kinds:
        for o in bundle.objects.get(k, []):
            x, y = (o.data.get("mid") or (o.x_km, o.y_km)) if k == "V" else (o.x_km, o.y_km)
            if not (bx0 <= x <= bx1 and by0 <= y <= by1):
                continue
            items.append((k, o, x, y))
    # symbols first (they are the data), then labels
    pts = []
    for k, o, x, y in items:
        px, py = frame.to_px(x, y)
        px, py = float(px), float(py)
        col, mk = KIND_STYLE.get(k, ((0, 0, 0), "dot"))
        if k == "M" and spec.symbols:
            shape, fill = GROUP_STYLE.get(o.group, ("circle", (120, 120, 120)))
            _shape(p, shape, px, py, r * 1.35, fill, dashed=(o.status == "concealed"))
        elif mk == "triangle":
            hyp = o.status.startswith("hypothetical")
            _shape(
                p,
                "triangle",
                px,
                py,
                r * 1.2,
                (255, 255, 255) if hyp else (200, 30, 30),
                dashed=hyp,
            )
        elif mk == "ring":
            p.setPen(QPen(QColor(255, 255, 255, 220), 5.0 * s))
            p.setBrush(QColor(0, 0, 0, 0))
            p.drawEllipse(QPointF(px, py), r * 2.4, r * 2.4)
            pen = QPen(QColor(*col), 2.6 * s)
            pen.setStyle(__import__("PySide6.QtCore", fromlist=["Qt"]).Qt.PenStyle.DashLine)
            p.setPen(pen)
            p.setBrush(QColor(0, 0, 0, 0))
            p.drawEllipse(QPointF(px, py), r * 2.4, r * 2.4)
        elif mk == "dot":
            p.setPen(QPen(QColor(255, 255, 255), 1.5 * s))
            p.setBrush(QColor(*col))
            p.drawEllipse(QPointF(px, py), r * 0.6, r * 0.6)
        placed.append(QRectF(px - r, py - r, 2 * r, 2 * r))
        pts.append((k, o, px, py, col))
    for _k, o, px, py, col in pts:
        text = o.short_id
        tw, th = fm.horizontalAdvance(text), fm.height()
        ok = None
        d = r * 1.3
        for dx, dy in (
            (d, -th / 2),
            (-d - tw, -th / 2),
            (-tw / 2, -d - th),
            (-tw / 2, d),
            (d, -th),
            (d, 0),
            (-d - tw, -th),
            (-d - tw, 0),
            (-tw / 2, -th / 2),
        ):
            rect = QRectF(px + dx, py + dy, tw, th)
            inside = (
                rect.left() >= frame.map_x
                and rect.right() <= frame.map_x + frame.map_w
                and rect.top() >= frame.map_y
                and rect.bottom() <= frame.map_y + frame.map_h
            )
            if inside and not any(rect.adjusted(-2, -1, 2, 1).intersects(q) for q in placed):
                ok = rect
                break
        if ok is None:
            hidden.append(text)
            continue
        placed.append(ok)
        _halo_text(p, ok.left(), ok.top() + fm.ascent(), text, font, col)
    return hidden


def _legend(p, bundle, spec, frame):
    from PySide6.QtCore import QRectF, Qt
    from PySide6.QtGui import QColor, QFontMetricsF, QPen

    from .. import views

    s = frame.scale
    font = _font(LEGEND_PX_1280 * s)
    fm = QFontMetricsF(font)
    row = LEGEND_PX_1280 * s * 1.45
    top = frame.legend_y + 8 * s
    p.setPen(QPen(QColor(190, 190, 190), 1.0))
    p.drawLine(
        int(frame.map_x), int(frame.legend_y), int(frame.map_x + frame.map_w), int(frame.legend_y)
    )
    vs = views.VIEWS[spec.view]
    try:
        items = list(vs.legend(bundle.project, spec.mode)) if vs.legend else []
    except Exception:  # noqa: BLE001 - a legend never stops the export
        items = []
    sw = [it for it in items if it.color is not None]
    notes = [it for it in items if it.color is None]
    p.setFont(font)
    # left: the colours of the layer (swatches in columns), then one-line notes
    x = frame.map_x
    y = top
    # short labels in a grid of columns, labels that would be cut get a full row
    # many classes (biomes): the colour key takes more of the strip than the id key
    left_w = frame.width * (0.72 if len(sw) > 2 * (LEGEND_ROWS - 1) else 0.56)
    widths = [fm.horizontalAdvance(it.label) for it in sw[:24]]
    short = [w for w in widths if w + row <= left_w / 2]
    col_w = (max(short + [80]) if short else left_w / 2 - row) + row * 1.2
    ncol = max(1, int(left_w // col_w))
    fits = [it for it in sw if fm.horizontalAdvance(it.label) + row <= col_w]
    wide = [it for it in sw if it not in fits]
    grid_rows = (len(fits) + ncol - 1) // ncol
    rows_sw = min(LEGEND_ROWS - 1, grid_rows + len(wide))
    cells = [(it, k % ncol, k // ncol) for k, it in enumerate(fits)]
    cells += [(it, 0, grid_rows + j) for j, it in enumerate(wide)]
    cells = [c for c in cells if c[2] < rows_sw]
    shown = [c[0] for c in cells]
    for it, ci, ri in cells:
        cx = x + ci * col_w
        cy = y + ri * row
        cwid = left_w if it in wide else col_w
        p.setPen(QPen(QColor(60, 60, 60), 0.8))
        p.setBrush(QColor(*it.color))
        p.drawRect(QRectF(cx, cy + row * 0.2, row * 0.6, row * 0.6))
        p.setPen(QColor(25, 25, 25))
        txt = fm.elidedText(it.label, Qt.TextElideMode.ElideRight, cwid - row * 0.9)
        p.drawText(
            QRectF(cx + row * 0.8, cy, cwid - row * 0.9, row),
            int(Qt.AlignmentFlag.AlignVCenter),
            txt,
        )
    y += rows_sw * row
    if len(sw) > len(shown):
        notes.insert(0, views.LegendItem(f"… ещё {len(sw) - len(shown)} классов — см. вкладку"))
    left_rows = LEGEND_ROWS - rows_sw
    for it in notes[:left_rows]:
        p.setPen(QColor(70, 70, 70))
        txt = fm.elidedText(it.label, Qt.TextElideMode.ElideRight, left_w - 10 * s)
        p.drawText(QRectF(x, y, left_w, row), int(Qt.AlignmentFlag.AlignVCenter), txt)
        y += row
    # right: the symbols and ids of this map
    rx = frame.map_x + left_w + 16 * s
    rw = frame.map_x + frame.map_w - rx
    y = top
    keys = []
    kind_ru = {
        "R": "R — природный район",
        "V": "V — река (метка у русла)",
        "L": "L — озеро",
        "S": "S — море / океан",
        "M": "M — сырьевой район",
        "G": "G — узел: ▲ природный, △ пунктир — гипотеза",
        "O": "O — кандидат происхождения (условно, пунктир)",
        "C": "C — массив суши",
        "W": "W — физический рекорд",
    }
    for k in spec.kinds:
        if bundle.objects.get(k):
            keys.append(kind_ru[k])
    for t in keys:
        p.setPen(QColor(25, 25, 25))
        p.drawText(
            QRectF(rx, y, rw, row),
            int(Qt.AlignmentFlag.AlignVCenter),
            fm.elidedText(t, Qt.TextElideMode.ElideRight, rw),
        )
        y += row
    if spec.symbols and bundle.objects.get("M"):
        gl = GROUP_SHORT
        groups = {o.group for o in bundle.objects["M"]}
        groups |= {g for _x, _y, g in bundle.extra.get("M_all", [])}
        present = sorted(groups & set(GROUP_STYLE), key=list(GROUP_STYLE).index)
        cw = rw / 2
        for k, g in enumerate(present):
            cx = rx + (k % 2) * cw
            cy = y + (k // 2) * row
            if cy + row > frame.height - 4:
                break
            shape, fill = GROUP_STYLE[g]
            _shape(p, shape, cx + row * 0.35, cy + row * 0.5, row * 0.3, fill)
            p.setPen(QColor(25, 25, 25))
            p.drawText(
                QRectF(cx + row * 0.8, cy, cw - row, row),
                int(Qt.AlignmentFlag.AlignVCenter),
                fm.elidedText(gl[g], Qt.TextElideMode.ElideRight, cw - row),
            )
        y += ((len(present) + 1) // 2) * row
        for line in (
            "сплошной контур — на поверхности, пунктир — скрыт",
            "бледные — прочие районы; размер ≠ запас",
        ):
            if y + row > frame.height - 4:
                break
            p.setPen(QColor(70, 70, 70))
            p.drawText(
                QRectF(rx, y, rw, row),
                int(Qt.AlignmentFlag.AlignVCenter),
                fm.elidedText(line, Qt.TextElideMode.ElideRight, rw),
            )
            y += row


def save_png(img, path) -> None:
    if not img.save(str(path), "PNG", -1):
        raise OSError(f"cannot write {path}")
