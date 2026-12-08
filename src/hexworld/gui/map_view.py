"""Map widget: hex colours drawn as cached tiles, overlays as cached vector paths.

The widget knows nothing about individual views: it asks the view registry for
the colour of every hex and for the vector overlays. Zoom, pan and the selected
hex belong to the widget, so they are shared by all tabs.

Smoothness:

* the map is cut into 256 px tiles anchored in world coordinates; a tile is
  rendered once per zoom level and kept (LRU), so panning only draws the few
  tiles that come into view, and returning to a zoom level is instant;
* tiles that are missing are rendered in small slices from an idle timer, so a
  drag or a wheel turn never waits for the renderer. Until a tile is ready the
  previous frame, scaled, stands in for it (no blank holes, no blurry pass);
* overlays (rivers, ridges, boundaries, arrows, symbols) are built once as
  ``QPainterPath`` objects in world km, in spatial chunks, and drawn through a
  transform with cosmetic pens - nothing is rebuilt in Python on a pan.
"""

from __future__ import annotations

import math
import time
from collections import OrderedDict

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QFont,
    QFontMetricsF,
    QImage,
    QPainter,
    QPainterPath,
    QPen,
    QTransform,
)
from PySide6.QtWidgets import QWidget

from .. import render, views
from ..project import Project
from ..stages.boundaries import TYPE_NAMES

TILE = 256
#: Tiles kept in memory (about 190 KB each).
MAX_TILES = 700
#: Time the idle renderer may take in one slice, seconds.
SLICE_S = 0.014
#: Overlay polylines are grouped into chunks of this many tiles across the map.
_CHUNKS = 12
_MAX_POINTS = 8000


#: Label drawing order (earlier wins a place) and style:
#: (point size, bold, italic, RGB, minimum size of the feature on screen px, capitals).
#: tabs whose regions are highlighted on hover and pinned by a click
REGION_VIEWS = ("geomorphology", "natural_atlas", "biomes")
_LABEL_ORDER = ("ocean", "landmass", "sea", "mountains", "desert", "ice", "lake", "river")
#: titles of the label kinds for the «Подписи на карте» menu
LABEL_KIND_RU = {"ocean": "Океаны", "landmass": "Материки и острова", "sea": "Моря и заливы",
                 "mountains": "Горы", "desert": "Пустыни", "ice": "Ледники и ледяные щиты",
                 "lake": "Озёра", "river": "Реки"}  # fmt: skip
_LABEL_STYLE = {
    "ocean": (15.0, False, True, (30, 60, 130), 150, True),
    "landmass": (13.0, True, False, (45, 32, 22), 70, True),
    "sea": (11.0, False, True, (35, 75, 150), 70, False),
    "mountains": (9.5, True, False, (105, 55, 20), 45, False),
    "desert": (9.5, False, True, (150, 95, 20), 50, False),
    "ice": (9.5, False, True, (35, 95, 150), 40, False),
    "lake": (8.5, False, True, (25, 70, 165), 14, False),
    "river": (8.5, False, True, (25, 85, 185), 110, False),
}


class _Chunked:
    """Paths of one overlay layer split into spatial chunks (world km)."""

    def __init__(self):
        self.parts: list[tuple[QRectF, QPainterPath]] = []

    def draw(self, painter: QPainter, view: QRectF):
        for rect, path in self.parts:
            if rect.intersects(view):
                painter.drawPath(path)


def _chunk_lines(segments, bounds) -> _Chunked:
    """``segments``: iterable of (xs, ys) arrays; returns chunked QPainterPaths."""
    out = _Chunked()
    width = max(bounds.width, 1e-6)
    height = max(bounds.height, 1e-6)
    groups: dict[tuple[int, int], QPainterPath] = {}
    for xs, ys in segments:
        xs = np.asarray(xs, dtype=np.float64)
        ys = np.asarray(ys, dtype=np.float64)
        if xs.size < 2:
            continue
        cx = int(np.clip((xs.mean() - bounds.xmin) / width * _CHUNKS, 0, _CHUNKS - 1))
        cy = int(np.clip((ys.mean() - bounds.ymin) / height * _CHUNKS, 0, _CHUNKS - 1))
        path = groups.get((cx, cy))
        if path is None:
            path = groups[(cx, cy)] = QPainterPath()
        path.moveTo(float(xs[0]), float(ys[0]))
        for a, b in zip(xs[1:].tolist(), ys[1:].tolist(), strict=True):
            path.lineTo(a, b)
    for path in groups.values():
        out.parts.append((path.boundingRect(), path))
    return out


class MapView(QWidget):
    hexHovered = Signal(str)
    hexClicked = Signal(int, int)
    #: A cross-section line drawn with the right mouse button: x0, y0, x1, y1 in world km.
    sectionDrawn = Signal(float, float, float, float)
    #: A click on a river line (reach id and the clicked cell); -1 = clear the selection.
    riverClicked = Signal(int, int)

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setMouseTracking(True)
        self.setMinimumSize(320, 240)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.project: Project | None = None
        self.view_id = "plates"
        self.mode = views.VIEWS["plates"].default_mode()
        self.overlays: frozenset = views.VIEWS["plates"].default_overlays()
        #: Selected hex (col, row); shared by every tab, like zoom and pan.
        self.selected_hex: tuple[int, int] | None = None
        self._km_per_px = 1.0
        self._cx = 0.0
        self._cy = 0.0
        self._hex_rgb: np.ndarray | None = None
        self._tiles: OrderedDict = OrderedDict()
        self._queue: list = []
        self._backdrop = None  # (QImage, x0, y0, km_per_px) of an earlier frame
        self._vectors: list | None = None
        self._vector_paths: list | None = None
        self._boundary_paths: list | None = None
        self._level_cache: dict = {}  # zoom-dependent paths (points, arrows)
        self._lod_cache: dict = {}  # river lines per level of detail (kept across zooms)
        self._zoom_key = None  # (tier, bucket) of a zoom-tiered mode (subbiomes «авто»)
        self._drag = None
        self._moved = False
        self._hover_hex = None
        self._section = None  # [x0, y0, x1, y1] world km while / after drawing
        self._section_live = False
        self.tiles_rendered = 0  # statistics for tests / diagnostics
        #: Place names on the map (oceans, continents, mountains, rivers ...).
        self.show_names = True
        #: label kinds the user switched off («Вид → Подписи на карте»), display only
        self.hidden_label_kinds: set = set()
        self.labels_drawn: list[str] = []
        #: Selected river system / river (TZ 6.1.2): dict with "lines" [(xs, ys, width)],
        #: "basin" (bool hexes) and "outline" ((k, 2) starts, ends) in world km.
        self.river_sel: dict | None = None
        self._sel_img = None  # (key, QImage) of the basin fill for the current view
        self._sel_paths = None
        #: Geomorphology (GM-09): hovered region id and pinned hex (the pinned region is
        #: looked up at the level of the current mode, so G1/G2/G3 keep the same hex)
        self.region_hover: int = 0
        self.region_pin: tuple[int, int] | None = None
        self._region_paths: dict = {}
        self._pin_img = None
        #: Natural atlas (ATL-08): feature chosen in the atlas window (index), drawn on every
        #: tab - polygon outline + light fill, river line or point marker
        self.feature_sel: int | None = None
        self._feat_img = None
        self._pump = QTimer(self)
        self._pump.setInterval(0)
        self._pump.timeout.connect(self._render_some)

    # -- state -------------------------------------------------------------
    def set_project(self, project: Project | None, keep_view: bool = False):
        same_grid = (
            project is not None
            and self.project is not None
            and project.layout == self.project.layout
        )
        self.project = project
        if not same_grid:
            self.selected_hex = None
        # a river selection indexes the old world's reaches: never carry it over
        self.river_sel = None
        self.region_hover = 0
        self.region_pin = None
        self._region_paths = {}
        self._pin_img = None
        self.feature_sel = None
        self._feat_img = None
        self._sel_img = None
        self._sel_paths = None
        self._reset_content()
        if project is not None and not (keep_view or same_grid):
            self.fit()
        self.update()

    def set_view(self, view_id: str, mode: str, overlays) -> None:
        """Switch the presentation only: no generation; zoom, pan and selection are kept."""
        if view_id not in REGION_VIEWS or view_id != self.view_id:
            # region contours belong to their own tab (never over river basins)
            self.region_hover = 0
            self.region_pin = None
        self._pin_img = None
        self.view_id = view_id
        self.mode = mode
        self.overlays = frozenset(overlays)
        self._reset_content()
        self.update()

    def _reset_content(self):
        self._hex_rgb = None
        self._tiles.clear()
        self._queue.clear()
        self._backdrop = None
        self._vectors = None
        self._vector_paths = None
        self._boundary_paths = None
        self._level_cache.clear()
        self._lod_cache.clear()
        self._hover_hex = None

    def select_hex(self, hexagon: tuple[int, int] | None):
        self.selected_hex = hexagon
        self.update()

    def fit(self):
        if self.project is None:
            return
        b = self.project.geometry.viewport_bounds
        self._cx = 0.5 * (b.xmin + b.xmax)
        self._cy = 0.5 * (b.ymin + b.ymax)
        self._set_scale(
            1.04 * max(b.width / max(1, self.width()), b.height / max(1, self.height()))
        )
        self.update()

    def center_on(self, x_km: float, y_km: float, km_per_px: float | None = None):
        if km_per_px is not None:
            self._set_scale(km_per_px)
        self._cx, self._cy = float(x_km), float(y_km)
        self.update()

    def zoom_to_hex(self, col: int, row: int, px_per_hex: float = 40.0):
        if self.project is None:
            return
        x, y = self.project.layout.center(col, row)
        self.center_on(float(x), float(y), self.project.layout.spacing_km / px_per_hex)

    @property
    def km_per_px(self) -> float:
        return self._km_per_px

    def view_state(self) -> tuple[float, float, float]:
        return self._cx, self._cy, self._km_per_px

    def _scale_limits(self):
        spacing = self.project.layout.spacing_km
        b = self.project.geometry.viewport_bounds
        return spacing / 120.0, 4.0 * max(b.width, b.height) / max(1, self.width())

    def _set_scale(self, km_per_px: float):
        if self.project is not None:
            lo, hi = self._scale_limits()
            km_per_px = float(np.clip(km_per_px, lo, hi))
        if km_per_px != self._km_per_px:
            self._capture_backdrop()
            self._km_per_px = float(km_per_px)
            self._queue.clear()
            self._level_cache.clear()
            key = self._zoom_state()
            if key is not None and key[:2] != (self._zoom_key or (None, None))[:2]:
                self._hex_rgb = None
                self._tiles.clear()

    def _zoom_state(self):
        """``(tier, bucket, px)`` of a zoom-tiered mode, else ``None``: the hex diameter in
        device pixels picks the drawing tier (with hysteresis); on the regional tier the
        size bucket also matters (small areas fold into the parent colour)."""
        spec = views.VIEWS.get(self.view_id)
        if self.project is None or spec is None or self.mode not in spec.zoom_modes:
            return None
        from ..subbiomes.regions import tier_of

        dpr = float(self.devicePixelRatioF()) if hasattr(self, "devicePixelRatioF") else 1.0
        px = 2.0 * self.project.layout.spacing_km / math.sqrt(3.0) / self._km_per_px * dpr
        prev = self._zoom_key[0] if self._zoom_key else None
        t = tier_of(px, prev)
        bucket = round(2.0 * math.log2(max(px, 1e-6))) if t == 1 else 0
        return t, bucket, px

    # -- coordinates -------------------------------------------------------
    def _origin(self):
        """World coordinates of the top-left pixel, snapped to the tile pixel grid."""
        k = self._km_per_px
        x0 = math.floor((self._cx - 0.5 * self.width() * k) / k) * k
        y0 = math.floor((self._cy - 0.5 * self.height() * k) / k) * k
        return x0, y0

    def to_world(self, px: float, py: float):
        x0, y0 = self._origin()
        return x0 + px * self._km_per_px, y0 + py * self._km_per_px

    def to_screen(self, x, y):
        x0, y0 = self._origin()
        return (x - x0) / self._km_per_px, (y - y0) / self._km_per_px

    def _world_transform(self) -> QTransform:
        x0, y0 = self._origin()
        k = self._km_per_px
        return QTransform(1.0 / k, 0.0, 0.0, 1.0 / k, -x0 / k, -y0 / k)

    def _view_rect_world(self, margin_px: float = 8.0) -> QRectF:
        x0, y0 = self._origin()
        k = self._km_per_px
        m = margin_px * k
        return QRectF(x0 - m, y0 - m, self.width() * k + 2 * m, self.height() * k + 2 * m)

    # -- tiles -------------------------------------------------------------
    def _ensure_colors(self):
        if self._hex_rgb is None:
            overlays = self.overlays
            key = self._zoom_state()
            self._zoom_key = key
            if key is not None:
                overlays = overlays | {f"lod:{key[0]}:{key[2]:.3f}"}
            self._hex_rgb = views.view_rgb(self.project, self.view_id, self.mode, overlays)

    def _visible_tiles(self, ring: int = 0):
        k = self._km_per_px
        x0, y0 = self._origin()
        ix, iy = round(x0 / k), round(y0 / k)
        tx0 = (ix // TILE) - ring
        ty0 = (iy // TILE) - ring
        tx1 = ((ix + self.width() - 1) // TILE) + ring
        ty1 = ((iy + self.height() - 1) // TILE) + ring
        return [(k, tx, ty) for ty in range(ty0, ty1 + 1) for tx in range(tx0, tx1 + 1)]

    def _render_tile(self, key):
        k, tx, ty = key
        self._ensure_colors()
        img = render.render_view(
            self.project.layout, self._hex_rgb, tx * TILE * k, ty * TILE * k, k, TILE, TILE
        )
        buf = np.ascontiguousarray(img)
        qimg = QImage(buf.data, TILE, TILE, 3 * TILE, QImage.Format.Format_RGB888).convertToFormat(
            QImage.Format.Format_RGB32
        )
        self._bake_overlays(qimg, k, tx, ty)
        self._tiles[key] = qimg
        self._tiles.move_to_end(key)
        while len(self._tiles) > MAX_TILES:
            self._tiles.popitem(last=False)
        self.tiles_rendered += 1
        return qimg

    def _bake_overlays(self, qimg: QImage, k: float, tx: int, ty: int):
        """Draw the vector overlays into the tile: panning then costs only image copies."""
        boundaries = self.view_id == "plates" and "boundaries" in self.overlays
        arrows = self.view_id == "plates" and "motion" in self.overlays
        if self._vectors is None:
            self._vectors = views.view_vectors(self.project, self.view_id, self.mode, self.overlays)
        if not (boundaries or arrows or self._vectors):
            return
        transform = QTransform(1.0 / k, 0.0, 0.0, 1.0 / k, -tx * TILE, -ty * TILE)
        m = 14.0 * k  # line widths and symbols reach over the tile border
        view = QRectF(tx * TILE * k - m, ty * TILE * k - m, TILE * k + 2 * m, TILE * k + 2 * m)
        painter = QPainter(qimg)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if boundaries:
            self._paint_boundaries(painter, transform, view)
        if arrows:
            self._paint_arrows(painter, transform, view)
        self._paint_vectors(painter, transform, view)
        painter.end()

    def _schedule(self, keys):
        cx, cy = self._cx / (TILE * self._km_per_px), self._cy / (TILE * self._km_per_px)
        keys = sorted(keys, key=lambda kk: (kk[1] + 0.5 - cx) ** 2 + (kk[2] + 0.5 - cy) ** 2)
        known = set(self._queue)
        self._queue.extend(kk for kk in keys if kk not in known)
        if self._queue and not self._pump.isActive():
            self._pump.start()

    def _render_some(self):
        if self.project is None:
            self._queue.clear()
        t0 = time.perf_counter()
        k = self._km_per_px
        wanted = set(self._visible_tiles(ring=1))
        drew = False
        while self._queue and time.perf_counter() - t0 < SLICE_S:
            key = self._queue.pop(0)
            if key[0] != k or key in self._tiles or key not in wanted:
                continue
            self._render_tile(key)
            drew = True
        if not self._queue:
            # prefetch one ring around the view once everything visible is ready
            missing = [kk for kk in self._visible_tiles(ring=1) if kk not in self._tiles]
            if missing:
                self._queue.extend(missing)
            else:
                self._pump.stop()
                self._backdrop = None if self._all_visible_ready() else self._backdrop
        if drew:
            self.update()

    def _all_visible_ready(self) -> bool:
        return all(kk in self._tiles for kk in self._visible_tiles())

    def flush(self):
        """Render every visible tile now (tests, screenshots, export)."""
        if self.project is None:
            return
        for key in self._visible_tiles():
            if key not in self._tiles:
                self._render_tile(key)
        self._queue.clear()
        self._backdrop = None
        self.update()

    def _capture_backdrop(self):
        """Keep the current frame so the next zoom level has something to show."""
        if self.project is None or self.width() <= 0 or self.height() <= 0:
            return
        if not self._tiles and self._backdrop is None:
            return
        img = QImage(self.width(), self.height(), QImage.Format.Format_RGB32)
        img.fill(QColor(*render.BACKGROUND))
        painter = QPainter(img)
        self._draw_backdrop(painter)
        self._draw_tiles(painter, schedule=False)
        painter.end()
        x0, y0 = self._origin()
        self._backdrop = (img, x0, y0, self._km_per_px)

    def _draw_backdrop(self, painter: QPainter):
        if self._backdrop is None:
            return
        img, bx0, by0, bk = self._backdrop
        x0, y0 = self._origin()
        k = self._km_per_px
        s = bk / k
        target = QRectF((bx0 - x0) / k, (by0 - y0) / k, img.width() * s, img.height() * s)
        painter.drawImage(target, img)

    def _draw_tiles(self, painter: QPainter, schedule: bool = True):
        k = self._km_per_px
        x0, y0 = self._origin()
        ix, iy = round(x0 / k), round(y0 / k)
        missing = []
        for key in self._visible_tiles():
            img = self._tiles.get(key)
            if img is None:
                missing.append(key)
                continue
            self._tiles.move_to_end(key)
            painter.drawImage(key[1] * TILE - ix, key[2] * TILE - iy, img)
        if schedule and missing:
            if self._backdrop is None and len(missing) == len(self._visible_tiles()):
                # a new view: draw it at once rather than show an empty map
                for key in missing:
                    painter.drawImage(
                        key[1] * TILE - ix, key[2] * TILE - iy, self._render_tile(key)
                    )
                self._schedule(self._visible_tiles(ring=1))
            else:
                self._schedule(missing)

    # -- painting ----------------------------------------------------------
    def paintEvent(self, _event):
        painter = QPainter(self)
        painter.fillRect(self.rect(), QColor(*render.BACKGROUND))
        if self.project is None:
            painter.setPen(QColor(170, 170, 170))
            painter.drawText(
                self.rect(),
                Qt.AlignmentFlag.AlignCenter,
                "Нажмите «🌍 Новый мир…», чтобы создать карту",
            )
            return
        ok, reason = views.VIEWS[self.view_id].availability(self.project)
        if not ok:
            painter.setPen(QColor(210, 210, 210))
            painter.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, reason)
            return
        self._draw_backdrop(painter)
        self._draw_tiles(painter)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        if self.show_names:
            self._paint_labels(painter)
        if self._section is not None:
            ax, ay = self.to_screen(self._section[0], self._section[1])
            bx, by = self.to_screen(self._section[2], self._section[3])
            for pen in (QPen(QColor(0, 0, 0), 4.0), QPen(QColor(255, 230, 80), 2.0)):
                painter.setPen(pen)
                painter.drawLine(QPointF(ax, ay), QPointF(bx, by))
        if self.river_sel is not None:
            self._paint_river_selection(painter)
        if self.view_id in REGION_VIEWS and (self.region_hover or self.region_pin):
            self._paint_regions(painter)
        if self.feature_sel is not None:
            self._paint_feature(painter)
        if self.selected_hex is not None and self.river_sel is None:
            self._paint_selection(painter)

    # -- rivers (TZ 6.1.2) -------------------------------------------------------------
    def set_river_selection(self, sel: dict | None) -> None:
        """Highlight a river system / river and its basin (display only)."""
        self.river_sel = sel
        self._sel_img = None
        self._sel_paths = None
        self.update()

    def rivers_shown(self) -> bool:
        if self.project is None or getattr(self.project, "hydro", None) is None:
            return False
        if self._vectors is None:
            self._vectors = views.view_vectors(self.project, self.view_id, self.mode, self.overlays)
        return any(str(v.label).startswith("rivers") for v in self._vectors)

    def river_at(self, pos):
        """``(reach, cell)`` of the river line under the cursor, or ``None``: hit radius 5
        logical px plus half the drawn stroke (§11.2), nearest wins, then the reach id."""
        if not self.rivers_shown():
            return None
        from ..hydrography import get_hydrography

        hg = get_hydrography(self.project)
        if hg is None or getattr(hg, "index", None) is None:
            return None
        k = self._km_per_px
        preset = float(np.clip(self.project.layout.spacing_km / k / 16.0, 0.45, 1.0))
        hg.index.max_stroke = 0.5 * 7.5 * preset * k
        wx, wy = self.to_world(pos.x(), pos.y())
        hit = hg.index.nearest(
            wx, wy, 5.0 * k, stroke=lambda r: 0.5 * hg.reaches[r]["stroke_px"] * preset * k
        )
        if hit is None:
            return None
        col, row = self.project.layout.world_to_offset(wx, wy)
        cell = int(row) * self.project.layout.width + int(col)
        return hit[0], cell

    def _paint_river_selection(self, painter: QPainter):
        sel = self.river_sel
        k = self._km_per_px
        x0, y0 = self._origin()
        w, h = self.width(), self.height()
        basin = sel.get("basin")
        if basin is not None:
            key = (id(sel), x0, y0, k, w, h)
            if self._sel_img is None or self._sel_img[0] != key:
                lay = self.project.layout
                rgb = np.zeros((lay.height, lay.width, 3), dtype=np.uint8)
                rgb[np.asarray(basin).reshape(lay.height, lay.width)] = (255, 255, 255)
                img = render.render_view(lay, rgb, x0, y0, k, w, h, outline=False)
                rgba = np.zeros((h, w, 4), dtype=np.uint8)
                on = img[..., 0] > 127
                rgba[on] = (235, 120, 20, 46)  # selection fill, alpha 0.18
                buf = np.ascontiguousarray(rgba)
                qimg = QImage(buf.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
                self._sel_img = (key, qimg)
            painter.drawImage(0, 0, self._sel_img[1])
        if self._sel_paths is None:
            outline = QPainterPath()
            st, en = sel.get("outline", (np.zeros((0, 2)), np.zeros((0, 2))))
            for a, b in zip(np.asarray(st).tolist(), np.asarray(en).tolist(), strict=True):
                outline.moveTo(a[0], a[1])
                outline.lineTo(b[0], b[1])
            groups: dict[float, QPainterPath] = {}
            for xs, ys, width in sel.get("lines", []):
                path = groups.setdefault(round(float(width) * 4) / 4, QPainterPath())
                path.moveTo(float(xs[0]), float(ys[0]))
                for a, b in zip(xs[1:].tolist(), ys[1:].tolist(), strict=True):
                    path.lineTo(a, b)
            self._sel_paths = (outline, sorted(groups.items()))
        outline, groups = self._sel_paths
        preset = float(np.clip(self.project.layout.spacing_km / k / 16.0, 0.45, 1.0))
        painter.save()
        painter.setTransform(self._world_transform())
        painter.setBrush(Qt.BrushStyle.NoBrush)
        pen = QPen(QColor(205, 90, 10), 1.6)
        pen.setCosmetic(True)
        painter.setPen(pen)
        painter.drawPath(outline)
        for halo in (True, False):
            for width, path in groups:
                ww = width * preset + (3.0 if halo else 1.0)
                pen = QPen(QColor(255, 255, 255, 230) if halo else QColor(215, 40, 20), ww)
                pen.setCosmetic(True)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                painter.setPen(pen)
                painter.drawPath(path)
        painter.restore()

    # -- geomorphology regions (GM-09) -------------------------------------------------------
    def _geomorph(self):
        if self.project is None:
            return None
        from ..geomorphology import get_analysis, surface_of

        return get_analysis(self.project, surface_of(self.project))

    def _regions(self):
        """Region source of the current tab: ``(key, id_at(col, row) -> int > 0 or 0,
        outline(rid) -> (starts, ends), mask(rid) -> bool (H, W))`` or ``None``. Geomorphology
        regions (GM-09) and natural atlas features of the chosen scheme (ATL-08, id = feature
        index + 1) share the same hover / pin drawing."""
        if self.project is None:
            return None
        if self.view_id == "geomorphology":
            res = self._geomorph()
            if res is None:
                return None
            from ..geomorphology.views_geomorph import level_of_mode

            lab = res.region_id[level_of_mode(self.mode)]
            return (
                (id(res), id(lab)),
                lambda c, r: int(lab[r, c]),
                res.outline,
                res.region_mask,
            )
        if self.view_id == "natural_atlas":
            from ..atlas import get_atlas
            from ..atlas.views_atlas import scheme_of_mode

            a = get_atlas(self.project)
            lab = None if a is None else a.schemes.get(scheme_of_mode(self.mode))
            if lab is None:
                return None
            w = a.shape[1]
            return (
                (id(a), id(lab)),
                lambda c, r: int(lab[r * w + c]) + 1,
                lambda rid: a.outline(rid - 1),
                lambda rid: a.mask(rid - 1),
            )
        if self.view_id == "biomes" and self.mode in ("sub_auto", "sub_surface"):
            # polar 2.1: the connected area of the cold-barren sub-type (display only)
            from ..subbiomes import regions as G

            comp = G.display_components(self.project, "detail")
            w = self.project.layout.width
            return (
                ("biomes", id(comp)),
                lambda c, r: int(comp[r * w + c]) + 1,
                lambda rid: G.component_outline(self.project, rid - 1),
                lambda rid: G.component_mask(self.project, rid - 1),
            )
        return None

    def _region_id_at(self, hexagon) -> int:
        src = self._regions()
        if src is None or hexagon is None:
            return 0
        return src[1](*hexagon)

    def _update_region_hover(self, hexagon) -> None:
        """O(1) lookup of the region under the cursor; a repaint only when it changes."""
        if self.view_id not in REGION_VIEWS:
            return
        rid = self._region_id_at(hexagon)
        if rid != self.region_hover:
            self.region_hover = rid
            self.update()

    def _region_path(self, rid: int, src=None) -> QPainterPath:
        src = src or self._regions()
        key = (src[0], rid)
        path = self._region_paths.get(key)
        if path is None:
            out = src[2](rid)
            st, en = out if out is not None else (np.zeros((0, 2)), np.zeros((0, 2)))
            path = QPainterPath()
            for a, b in zip(st.tolist(), en.tolist(), strict=True):
                path.moveTo(a[0], a[1])
                path.lineTo(b[0], b[1])
            if len(self._region_paths) > 64:
                self._region_paths.clear()
            self._region_paths[key] = path
        return path

    def _paint_regions(self, painter: QPainter):
        """Full contour of the hovered region (dark + light dual stroke) and the pinned
        region (orange, with a light fill); the region is the whole object even when it
        extends beyond the screen."""
        src = self._regions()
        if src is None:
            return
        pin = self._region_id_at(self.region_pin) if self.region_pin else 0
        k = self._km_per_px
        x0, y0 = self._origin()
        w, h = self.width(), self.height()
        if pin:
            key = (src[0], pin, x0, y0, k, w, h)
            if self._pin_img is None or self._pin_img[0] != key:
                lay = self.project.layout
                rgb = np.zeros((lay.height, lay.width, 3), dtype=np.uint8)
                rgb[src[3](pin)] = (255, 255, 255)
                img = render.render_view(lay, rgb, x0, y0, k, w, h, outline=False)
                rgba = np.zeros((h, w, 4), dtype=np.uint8)
                rgba[img[..., 0] > 127] = (255, 150, 30, 50)
                buf = np.ascontiguousarray(rgba)
                qimg = QImage(buf.data, w, h, 4 * w, QImage.Format.Format_RGBA8888).copy()
                self._pin_img = (key, qimg)
            painter.drawImage(0, 0, self._pin_img[1])
        painter.save()
        painter.setTransform(self._world_transform())
        painter.setBrush(Qt.BrushStyle.NoBrush)
        strokes = []
        if pin:
            strokes.append((pin, QColor(20, 20, 20), QColor(255, 140, 0)))
        if self.region_hover and self.region_hover != pin:
            strokes.append((self.region_hover, QColor(15, 15, 15), QColor(255, 255, 140)))
        for rid, dark, light in strokes:
            path = self._region_path(rid, src)
            for color, width in ((dark, 4.2), (light, 2.0)):
                pen = QPen(color, width)
                pen.setCosmetic(True)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                painter.setPen(pen)
                painter.drawPath(path)
        painter.restore()

    # -- natural atlas feature chosen in the atlas window (ATL-08) ------------------------
    def set_feature_selection(self, idx: int | None, zoom: bool = False) -> None:
        """Highlight one atlas feature (display only, any tab); ``None`` clears it."""
        self.feature_sel = None if idx is None else int(idx)
        self._feat_img = None
        if zoom and idx is not None:
            self.zoom_to_feature(int(idx))
        self.update()

    def _atlas(self):
        if self.project is None:
            return None
        from ..atlas import get_atlas

        return get_atlas(self.project)

    def zoom_to_feature(self, idx: int) -> None:
        a = self._atlas()
        if a is None:
            return
        f = a.features[idx]
        if f.geometry == "point" and f.xy_km and f.xy_km[0] is not None:
            self.center_on(f.xy_km[0], f.xy_km[1], self.project.layout.spacing_km / 30.0)
            return
        m = a.mask(idx).ravel()
        if not m.any():
            return
        xs, ys = a._cx[m], a._cy[m]
        x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
        sp = self.project.layout.spacing_km
        k = 1.25 * max((x1 - x0 + 2 * sp) / max(1, self.width()),
                       (y1 - y0 + 2 * sp) / max(1, self.height()))  # fmt: skip
        self.center_on(0.5 * (x0 + x1), 0.5 * (y0 + y1), max(k, sp / 60.0))

    def _feature_fill(self, a, idx, x0, y0, k, w, h):
        """Light fill of a polygon feature rendered only over its on-screen bounding box
        (a small region never pays for a full-window render): ``(px, py, QImage)``."""
        m = a.mask(idx)
        flat = m.ravel()
        if not flat.any():
            return None
        sp = self.project.layout.spacing_km
        xs, ys = a._cx[flat], a._cy[flat]
        bx0 = int(max(0, np.floor((xs.min() - sp - x0) / k)))
        by0 = int(max(0, np.floor((ys.min() - sp - y0) / k)))
        bx1 = int(min(w, np.ceil((xs.max() + sp - x0) / k)))
        by1 = int(min(h, np.ceil((ys.max() + sp - y0) / k)))
        if bx1 <= bx0 or by1 <= by0:
            return None
        bw, bh = bx1 - bx0, by1 - by0
        lay = self.project.layout
        rgb = np.zeros((lay.height, lay.width, 3), dtype=np.uint8)
        rgb[m] = (255, 255, 255)
        img = render.render_view(lay, rgb, x0 + bx0 * k, y0 + by0 * k, k, bw, bh, outline=False)
        rgba = np.zeros((bh, bw, 4), dtype=np.uint8)
        rgba[img[..., 0] > 127] = (40, 220, 255, 60)
        buf = np.ascontiguousarray(rgba)
        qimg = QImage(buf.data, bw, bh, 4 * bw, QImage.Format.Format_RGBA8888).copy()
        return bx0, by0, qimg

    def _paint_feature(self, painter: QPainter):
        a = self._atlas()
        if a is None or self.feature_sel is None or self.feature_sel >= len(a.features):
            return
        idx = self.feature_sel
        f = a.features[idx]
        k = self._km_per_px
        x0, y0 = self._origin()
        w, h = self.width(), self.height()
        polygon = f.scheme is not None or f.geometry == "group"
        if polygon:
            key = (id(a), idx, x0, y0, k, w, h)
            if self._feat_img is None or self._feat_img[0] != key:
                self._feat_img = (key, self._feature_fill(a, idx, x0, y0, k, w, h))
            if self._feat_img[1] is not None:
                px, py, qimg = self._feat_img[1]
                painter.drawImage(px, py, qimg)
        painter.save()
        painter.setTransform(self._world_transform())
        painter.setBrush(Qt.BrushStyle.NoBrush)
        path = QPainterPath()
        if polygon:
            out = a.outline(idx)
            if out is not None:
                for p, q in zip(out[0].tolist(), out[1].tolist(), strict=True):
                    path.moveTo(p[0], p[1])
                    path.lineTo(q[0], q[1])
        for poly in a.line(idx):
            if len(poly) > 1:
                path.moveTo(float(poly[0][0]), float(poly[0][1]))
                for x, y in poly[1:].tolist():
                    path.lineTo(x, y)
        for color, width in ((QColor(10, 10, 10), 4.6), (QColor(40, 220, 255), 2.2)):
            pen = QPen(color, width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
            painter.setPen(pen)
            painter.drawPath(path)
        painter.restore()
        if not polygon and not a.line(idx):
            pt = f.xy_km if f.xy_km and f.xy_km[0] is not None else None
            if pt is None and f.anchor is not None:
                pt = self.project.layout.center(*f.anchor)
            if pt is not None:
                sx, sy = self.to_screen(float(pt[0]), float(pt[1]))
                for color, r, wd in ((QColor(10, 10, 10), 11.0, 4.0),
                                     (QColor(40, 220, 255), 11.0, 2.0)):  # fmt: skip
                    painter.setPen(QPen(color, wd))
                    painter.drawEllipse(QPointF(sx, sy), r, r)

    def _paint_labels(self, painter: QPainter):
        """Names of the features large enough at this zoom; labels never overlap."""
        from .. import names

        try:
            labels = names.place_labels(self.project)
        except Exception:  # noqa: BLE001 - names are decoration
            labels = []
        self.labels_drawn = []
        if not labels:
            return
        k = self._km_per_px
        placed: list[QRectF] = []
        base = QFont(self.font())
        order = {kind: i for i, kind in enumerate(_LABEL_ORDER)}

        def rank(b):
            return (order.get(b.kind, 9), -getattr(b, "priority", 0.0), -b.size_km)

        for lab in sorted(labels, key=rank):
            if lab.kind in self.hidden_label_kinds:
                continue
            pt, bold, italic, color, min_px, caps = _LABEL_STYLE[lab.kind]
            if lab.size_km / k < min_px:
                continue
            sx, sy = self.to_screen(lab.x_km, lab.y_km)
            if not (-50 <= sx <= self.width() + 50 and -20 <= sy <= self.height() + 20):
                continue
            text = lab.title_ru.upper() if caps else lab.title_ru
            font = QFont(base)
            font.setPointSizeF(pt)
            font.setBold(bold)
            font.setItalic(italic)
            if caps:
                font.setLetterSpacing(QFont.SpacingType.PercentageSpacing, 112)
            fm = QFontMetricsF(font)
            w, h = fm.horizontalAdvance(text), fm.height()
            angle = float(getattr(lab, "angle", 0.0) or 0.0)
            if angle and abs(angle) > 2.0:
                # a river name along its line: rotated about its point, readable (-90..90)
                rot = QTransform().translate(sx, sy).rotate(angle)
                box = rot.mapRect(QRectF(-w / 2, -h / 2, w, h))
                if not (0 <= box.left() and box.right() <= self.width() and 0 <= box.top()
                        and box.bottom() <= self.height()):  # fmt: skip
                    continue
                if any(box.adjusted(-3, -3, 3, 3).intersects(r) for r in placed):
                    continue
                placed.append(box)
                path = QPainterPath()
                path.addText(QPointF(-w / 2, -h / 2 + fm.ascent()), font, text)
                path = rot.map(path)
                painter.setPen(QPen(QColor(255, 255, 255, 215), 3.2))
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(QColor(*color))
                painter.drawPath(path)
                self.labels_drawn.append(text)
                continue
            rect = QRectF(sx - w / 2, sy - h / 2, w, h)
            # keep the whole label on the widget
            dx = max(0.0, 4.0 - rect.left()) - max(0.0, rect.right() - (self.width() - 4.0))
            dy = max(0.0, 2.0 - rect.top()) - max(0.0, rect.bottom() - (self.height() - 2.0))
            rect.translate(dx, dy)
            if any(rect.adjusted(-4, -2, 4, 2).intersects(r) for r in placed):
                continue
            placed.append(rect)
            path = QPainterPath()
            path.addText(QPointF(rect.left(), rect.top() + fm.ascent()), font, text)
            painter.setPen(QPen(QColor(255, 255, 255, 215), 3.2))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(*color))
            painter.drawPath(path)
            self.labels_drawn.append(text)
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _paint_selection(self, painter: QPainter):
        lay = self.project.layout
        wx, wy = lay.center(*self.selected_hex)
        sx, sy = self.to_screen(float(wx), float(wy))
        r = lay.radius / self._km_per_px
        if r < 5.0:
            for pen in (QPen(QColor(0, 0, 0), 4.0), QPen(QColor(255, 255, 255), 2.0)):
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                painter.drawEllipse(QPointF(sx, sy), 7.0, 7.0)
            return
        pts = [
            QPointF(
                sx + r * math.cos(math.radians(60 * i)), sy + r * math.sin(math.radians(60 * i))
            )
            for i in range(6)
        ]
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for pen in (QPen(QColor(0, 0, 0), 4.5), QPen(QColor(255, 236, 90), 2.2)):
            painter.setPen(pen)
            painter.drawPolygon(pts)

    def _paint_vectors(self, painter: QPainter, transform: QTransform, view: QRectF):
        """Vector overlays of the current view (ridges, peaks, volcanoes, events ...)."""
        if self._vectors is None:
            self._vectors = views.view_vectors(self.project, self.view_id, self.mode, self.overlays)
        if not self._vectors:
            return
        bounds = self.project.geometry.viewport_bounds
        if self._vector_paths is None:
            self._vector_paths = [
                _chunk_lines(zip(layer.x, layer.y, strict=True), bounds)
                if layer.kind == "lines"
                else None
                for layer in self._vectors
            ]
        k = self._km_per_px
        grow = float(np.clip(0.02 * self.project.layout.spacing_km / k + 0.8, 0.8, 2.2))
        painter.save()
        painter.setTransform(transform)
        for i, layer in enumerate(self._vectors):
            color = QColor(*layer.color)
            if layer.kind == "lines":
                river = str(layer.label).startswith("rivers")
                # river strokes are logical px of a fixed legend (no zoom growth, §9)
                # scale preset: thinner symbols while a hex is only a few px on screen
                preset = float(np.clip(self.project.layout.spacing_km / k / 16.0, 0.45, 1.0))
                pen = QPen(color, layer.size * preset if river else layer.size * grow)
                pen.setCosmetic(True)
                pen.setCapStyle(Qt.PenCapStyle.RoundCap)
                pen.setJoinStyle(Qt.PenJoinStyle.RoundJoin)
                style = getattr(layer, "style", "solid")
                if style == "dash":
                    pen.setStyle(Qt.PenStyle.DashLine)
                    pen.setCapStyle(Qt.PenCapStyle.FlatCap)
                elif style == "dot":
                    pen.setStyle(Qt.PenStyle.DotLine)
                painter.setPen(pen)
                painter.setBrush(Qt.BrushStyle.NoBrush)
                self._lod_paths(i, layer, bounds).draw(painter, view)
            else:
                path = self._points_path(i, layer, grow, view)
                if path is None:
                    continue
                pen = QPen(QColor(20, 20, 20) if layer.filled else color, 1.4)
                pen.setCosmetic(True)
                painter.setPen(pen)
                painter.setBrush(QBrush(color) if layer.filled else Qt.BrushStyle.NoBrush)
                painter.drawPath(path)
        painter.restore()
        painter.setBrush(Qt.BrushStyle.NoBrush)

    def _lod_paths(self, i, layer, bounds):
        """Chunked paths of a line layer at the coarsest level of detail whose error stays
        below half a pixel (T51); every line exists at every level, anchors fixed."""
        lod = getattr(layer, "lod", ()) or ()
        half_px = 0.5 * self._km_per_px
        level = -1
        for j, (tol, _xs, _ys) in enumerate(lod):
            if tol <= half_px:
                level = j
        if level < 0:
            return self._vector_paths[i]
        key = (i, level)
        cached = self._lod_cache.get(key)
        if cached is None:
            _tol, xs, ys = lod[level]
            cached = _chunk_lines(zip(xs, ys, strict=True), bounds)
            self._lod_cache[key] = cached
        return cached

    def lod_level(self, layer) -> int:
        """Index of the level of detail drawn now (-1 = full geometry)."""
        level = -1
        for j, (tol, _xs, _ys) in enumerate(getattr(layer, "lod", ()) or ()):
            if tol <= 0.5 * self._km_per_px:
                level = j
        return level

    def _points_path(self, i, layer, grow, view: QRectF):
        """Circles of a point layer for the current zoom; cached per zoom level."""
        xs, ys = np.asarray(layer.x, dtype=np.float64), np.asarray(layer.y, dtype=np.float64)
        key = ("points", i)
        cached = self._level_cache.get(key)
        if cached is None:
            k = self._km_per_px
            r = max(layer.size * grow, layer.size_km / k) * k  # world km
            cached = []
            if xs.size:
                b = self.project.geometry.viewport_bounds
                cx = np.clip(((xs - b.xmin) / max(b.width, 1e-6) * _CHUNKS).astype(int), 0, 11)
                cy = np.clip(((ys - b.ymin) / max(b.height, 1e-6) * _CHUNKS).astype(int), 0, 11)
                cell = cx * _CHUNKS + cy
                for c in np.unique(cell):
                    sel = cell == c
                    path = QPainterPath()
                    for a, bb in zip(xs[sel].tolist(), ys[sel].tolist(), strict=True):
                        path.addEllipse(QPointF(a, bb), r, r)
                    cached.append((path.boundingRect(), path, int(sel.sum())))
            self._level_cache[key] = cached
        vis = [(rect, path, n) for rect, path, n in cached if rect.intersects(view)]
        if not vis or sum(n for _r, _p, n in vis) > _MAX_POINTS:
            return None
        out = QPainterPath()
        for _rect, path, _n in vis:
            out.addPath(path)
        return out

    def _paint_boundaries(self, painter: QPainter, transform: QTransform, view: QRectF):
        edges = self.project.boundaries
        if len(edges) == 0:
            return
        if self._boundary_paths is None:
            ax, ay, bx, by = edges.segment_endpoints()
            bounds = self.project.geometry.viewport_bounds
            self._boundary_paths = []
            for kind in range(1, len(TYPE_NAMES)):
                sel = np.nonzero(edges.boundary_type == kind)[0]
                if sel.size == 0:
                    continue
                segs = ((np.array([ax[j], bx[j]]), np.array([ay[j], by[j]])) for j in sel.tolist())
                color = tuple(int(v) for v in render.BOUNDARY_COLORS[kind])
                self._boundary_paths.append((color, _chunk_lines(segs, bounds)))
        width = float(np.clip(0.22 * self.project.layout.spacing_km / self._km_per_px, 1.6, 5.0))
        painter.save()
        painter.setTransform(transform)
        for color, chunked in self._boundary_paths:
            pen = QPen(QColor(*color), width)
            pen.setCosmetic(True)
            pen.setCapStyle(Qt.PenCapStyle.RoundCap)
            painter.setPen(pen)
            chunked.draw(painter, view)
        painter.restore()

    def _paint_arrows(self, painter: QPainter, transform: QTransform, view: QRectF):
        """Plate-motion arrows on a world-anchored grid, only the anchors near ``view``."""
        step_px = 64.0
        k = self._km_per_px
        step = step_px * k
        b = self.project.geometry.viewport_bounds
        reach = 0.8 * step  # an arrow is at most 0.78 grid steps long

        def anchors(lo, hi, start, stop):
            i0 = max(0, math.floor((lo - reach - start) / step - 0.5))
            i1 = math.ceil((hi + reach - start) / step)
            v = start + (np.arange(i0, max(i0, i1)) + 0.5) * step
            return v[v < stop]

        xs = anchors(view.left(), view.right(), b.xmin, b.xmax)
        ys = anchors(view.top(), view.bottom(), b.ymin, b.ymax)
        path = QPainterPath()
        if xs.size and ys.size and xs.size * ys.size <= 40000:
            gx, gy = np.meshgrid(xs, ys)
            col, row = self.project.layout.world_to_offset(gx, gy)
            ok = self.project.layout.inside(col, row)
            gx, gy, col, row = gx[ok], gy[ok], col[ok], row[ok]
            vx = self.project.layer("velocity_x")[row, col]
            vy = self.project.layer("velocity_y")[row, col]
            vmax = self._level_cache.get("vmax")
            if vmax is None:
                vmax = self._level_cache["vmax"] = max(
                    1e-6,
                    float(
                        np.hypot(
                            self.project.layer("velocity_x"), self.project.layer("velocity_y")
                        ).max()
                    ),
                )
            speed = np.hypot(vx, vy)
            for i in range(gx.size):
                length = 0.78 * step_px * speed[i] / vmax
                if length < 3:
                    continue
                ang = float(np.arctan2(vy[i], vx[i]))
                sx, sy = float(gx[i]), float(gy[i])
                ex = sx + length * k * math.cos(ang)
                ey = sy + length * k * math.sin(ang)
                path.moveTo(sx, sy)
                path.lineTo(ex, ey)
                for da in (2.6, -2.6):
                    path.moveTo(ex, ey)
                    path.lineTo(ex + 7 * k * math.cos(ang + da), ey + 7 * k * math.sin(ang + da))
        if path.isEmpty():
            return
        painter.save()
        painter.setTransform(transform)
        painter.setBrush(Qt.BrushStyle.NoBrush)
        for pen in (QPen(QColor(0, 0, 0, 170), 3.4), QPen(QColor(255, 255, 255), 1.5)):
            pen.setCosmetic(True)
            painter.setPen(pen)
            painter.drawPath(path)
        painter.restore()

    # -- interaction -------------------------------------------------------
    def resizeEvent(self, _event):
        self.update()

    def zoom_by(self, factor: float, anchor: QPointF | None = None):
        if self.project is None:
            return
        if anchor is None:
            anchor = QPointF(0.5 * self.width(), 0.5 * self.height())
        wx, wy = self.to_world(anchor.x(), anchor.y())
        self._set_scale(self._km_per_px * factor)
        new = self._km_per_px
        self._cx = wx - (anchor.x() - 0.5 * self.width()) * new
        self._cy = wy - (anchor.y() - 0.5 * self.height()) * new
        self.update()

    def wheelEvent(self, event):
        if self.project is None:
            return
        steps = event.angleDelta().y() / 120.0
        if steps == 0:
            return
        self.zoom_by(0.8**steps, event.position())

    def keyPressEvent(self, event):
        key = event.key()
        step = 80.0 * self._km_per_px
        if key in (Qt.Key.Key_Plus, Qt.Key.Key_Equal):
            self.zoom_by(0.8)
        elif key == Qt.Key.Key_Minus:
            self.zoom_by(1.25)
        elif key == Qt.Key.Key_Left:
            self._cx -= step
        elif key == Qt.Key.Key_Right:
            self._cx += step
        elif key == Qt.Key.Key_Up:
            self._cy -= step
        elif key == Qt.Key.Key_Down:
            self._cy += step
        elif key == Qt.Key.Key_Home:
            self.fit()
        elif key == Qt.Key.Key_Escape and self.river_sel is not None:
            self.riverClicked.emit(-1, -1)
        elif key == Qt.Key.Key_Escape and self.region_pin is not None:
            self.region_pin = None
            self._pin_img = None
        elif key == Qt.Key.Key_Escape and self.feature_sel is not None:
            self.set_feature_selection(None)
        else:
            super().keyPressEvent(event)
            return
        self.update()

    def mouseDoubleClickEvent(self, event):
        if event.button() == Qt.MouseButton.LeftButton:
            self.zoom_by(0.5, event.position())

    def mousePressEvent(self, event):
        self.setFocus()
        if event.button() in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            self._drag = event.position()
            self._moved = False
        elif event.button() == Qt.MouseButton.RightButton and self.project is not None:
            wx, wy = self.to_world(event.position().x(), event.position().y())
            self._section = [wx, wy, wx, wy]
            self._section_live = True
            self.update()

    def mouseMoveEvent(self, event):
        pos = event.position()
        if self._section_live and self._section is not None:
            self._section[2], self._section[3] = self.to_world(pos.x(), pos.y())
            self.update()
            return
        if self._drag is not None:
            delta = pos - self._drag
            if abs(delta.x()) + abs(delta.y()) > 2 or self._moved:
                self._moved = True
                self._cx -= delta.x() * self._km_per_px
                self._cy -= delta.y() * self._km_per_px
                self._drag = pos
                self.update()
            return
        if self.project is None:
            return
        hexagon = self._hex_at(pos)
        hit = self.river_at(pos) if hexagon is not None else None
        if hit is not None:
            self._hover_hex = None
            self.hexHovered.emit(river_hover_text(self.project, hit[0]))
            return
        if hexagon == self._hover_hex and hexagon is not None:
            return
        self._hover_hex = hexagon
        self._update_region_hover(hexagon)
        if hexagon is None:
            wx, wy = self.to_world(pos.x(), pos.y())
            self.hexHovered.emit(f"x {wx:,.0f} км, y {wy:,.0f} км - вне карты\nданных нет")
            return
        text = hover_text(self.project, *hexagon)
        if self.view_id == "natural_atlas" and self.region_hover > 0:
            a = self._atlas()
            if a is not None and self.region_hover - 1 < len(a.features):
                f = a.features[self.region_hover - 1]
                text = text.replace(
                    "\nщелчок —", f"\nатлас: {f.name} ({f.kind_ru}, {f.fid})\nщелчок —", 1
                )
        self.hexHovered.emit(text)

    def mouseReleaseEvent(self, event):
        if event.button() == Qt.MouseButton.RightButton and self._section_live:
            self._section_live = False
            x0, y0, x1, y1 = self._section
            if np.hypot(x1 - x0, y1 - y0) > 2.0 * self._km_per_px:
                self.sectionDrawn.emit(float(x0), float(y0), float(x1), float(y1))
            else:
                self._section = None
            self.update()
            return
        if event.button() not in (Qt.MouseButton.LeftButton, Qt.MouseButton.MiddleButton):
            return
        moved = self._moved
        self._drag = None
        if event.button() == Qt.MouseButton.LeftButton and not moved and self.project is not None:
            hit = self.river_at(event.position())
            if hit is not None:  # a click on a river selects the river, not the hex
                self.riverClicked.emit(hit[0], hit[1])
                return
            if self.river_sel is not None:
                self.riverClicked.emit(-1, -1)  # background click clears it
            hexagon = self._hex_at(event.position())
            if hexagon is not None and self.view_id in REGION_VIEWS:
                rid = self._region_id_at(hexagon)
                self.region_pin = hexagon if rid > 0 else None  # a sea click clears it
                self._pin_img = None
            if hexagon is not None:
                self.select_hex(hexagon)
                self.hexClicked.emit(hexagon[0], hexagon[1])

    def _hex_at(self, pos):
        wx, wy = self.to_world(pos.x(), pos.y())
        col, row = self.project.layout.world_to_offset(wx, wy)
        col, row = int(col), int(row)
        return (col, row) if self.project.layout.inside(col, row) else None


def hover_text(project: Project, col: int, row: int) -> str:
    """Short two-to-four line summary of a hex for the hover panel."""
    info = project.hex_info(col, row)
    text = (
        f"гекс ({info['col']}, {info['row']})  x {info['x_km']:,.0f} км, "
        f"y {info['y_km']:,.0f} км  |  плита {info['plate_id']} {info['plate_name']}"
    )
    if "elevation_m" in info or "macro_elevation_m" in info:
        height = info.get("elevation_m", info.get("macro_elevation_m"))
        rel = height - info["sea_level_m"]
        text += f"\n{'высота' if rel > 0 else 'глубина'} {abs(rel):,.0f} м"
        if "epoch_time_ma" in info:
            text += f"  |  материк {info['landmass_id']}  |  порода: {info['rock']}"
    if info.get("biome_title"):
        text += f"\nбиом: {info['biome_title']}"
    if "temperature_mean_c" in info:
        text += (
            f"\nT {info['temperature_mean_c']:+.1f} °C  |  осадки "
            f"{info['precipitation_mm_yr']:,.0f} мм/год"
        )
        if info.get("lake_id", -1) >= 0:
            text += f"  |  озеро {info['lake_id']}"
        elif info.get("river_mask"):
            text += f"  |  река, порядок {info['strahler_order']}"
    try:
        from ..geomorphology import hover_line

        gm = hover_line(project, col, row)
    except Exception:  # noqa: BLE001 - the hover line is a convenience
        gm = None
    if gm:
        text += f"\n{gm}"
    text += "\nщелчок — вся информация о гексе справа"
    return text


def river_hover_text(project: Project, reach: int) -> str:
    """Tooltip of a river line: name, system, discharge, length, regime (no solver)."""
    from ..hydrography import get_hydrography
    from ..hydrography.model import REGIME_RU
    from ..names import ru

    hg = get_hydrography(project)
    rec = hg.reaches[reach]
    r = hg.rivers[rec["river"]]
    name = hg.display_name(r["id"])
    title = f"р. {ru(name)}" if name else "река без имени"
    if r["parent"] >= 0:
        pn = hg.display_name(r["parent"])
        title += f" — приток р. {ru(pn)}" if pn else " — приток"
    s = hg.systems[r["system"]] if r["system"] >= 0 else None
    sysname = None
    if s is not None and s.get("trunk_river") is not None:
        tn = hg.display_name(s["trunk_river"])
        sysname = f"система р. {ru(tn)}" if tn else None
    text = title + (f"  |  {sysname}" if sysname and s["trunk_river"] != r["id"] else "")
    text += (
        f"\nрасход здесь {rec['q_m3s']:,.0f} м³/с, длина реки {r['length_m'] / 1000:,.0f} км, "
        f"ширина ~{rec['width_m']:,.0f} м; {REGIME_RU.get(rec['regime'], rec['regime'])}"
    )
    text += "\nщелчок — выделить систему со всеми притоками и водосбором"
    return text
