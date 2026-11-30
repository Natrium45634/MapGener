"""«Река» panel, river catalogue and longitudinal profile (TZ 6.1.2 §11.3).

The panel shows what is stored in the hydrography (no solver on a click): the clicked
reach, the named river and its system. Missing values read «нет данных», never 0.
"""

from __future__ import annotations

import numpy as np
from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import QColor, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..hydrography.model import FORMS_RU, MOUTH_RU, REGIME_RU
from ..hydrography.selection import MODES
from ..names import ru

MONTHS = "янв фев мар апр май июн июл авг сен окт ноя дек".split()


def _n(v, fmt="{:,.0f}", unit=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "нет данных"
    return (fmt.format(v) + (f" {unit}" if unit else "")).replace(",", "\u202f")


def river_title(hg, k: int) -> str:
    name = hg.display_name(k)
    return f"р. {ru(name)}" if name else f"река без имени №{k}"


class RiverPanel(QWidget):
    modeChanged = Signal(str)
    onlyTributary = Signal()
    clearRequested = Signal()
    catalogRequested = Signal()
    profileRequested = Signal()
    exportRequested = Signal()
    renameRequested = Signal()

    def __init__(self, parent=None):
        super().__init__(parent)
        lay = QVBoxLayout(self)
        self.title = QLabel("Река не выбрана")
        f = self.title.font()
        f.setPointSizeF(f.pointSizeF() + 3)
        f.setBold(True)
        self.title.setFont(f)
        self.title.setWordWrap(True)
        lay.addWidget(self.title)
        row = QHBoxLayout()
        row.addWidget(QLabel("Выделять:"))
        self.mode = QComboBox()
        for key, title in MODES:
            self.mode.addItem(title, key)
        self.mode.currentIndexChanged.connect(self._on_mode)
        row.addWidget(self.mode, 1)
        lay.addLayout(row)
        self.text = QTextBrowser()
        self.text.setOpenExternalLinks(False)
        lay.addWidget(self.text, 1)
        buttons = [
            ("Только этот приток", self.onlyTributary),
            ("Профиль…", self.profileRequested),
            ("Каталог рек…", self.catalogRequested),
            ("Экспорт гидрографии…", self.exportRequested),
            ("Переименовать…", self.renameRequested),
            ("Снять выделение (Esc)", self.clearRequested),
        ]
        grid = QHBoxLayout()
        col = QVBoxLayout()
        for i, (title, sig) in enumerate(buttons):
            b = QPushButton(title)
            b.clicked.connect(sig)
            col.addWidget(b)
            if i % 2 == 1:
                grid.addLayout(col)
                col = QVBoxLayout()
        lay.addLayout(grid)

    def _on_mode(self, _i: int):
        # bound method, not a lambda over ``self`` (see CatalogDialog._on_double_click)
        self.modeChanged.emit(self.mode.currentData())

    def set_mode(self, mode: str):
        i = self.mode.findData(mode)
        if i >= 0 and i != self.mode.currentIndex():
            self.mode.blockSignals(True)
            self.mode.setCurrentIndex(i)
            self.mode.blockSignals(False)

    def show_selection(self, project, hg, sel: dict):
        k = sel["river"]
        r = hg.rivers[k]
        rec = hg.reaches[sel["reach"]]
        self.title.setText(river_title(hg, k))
        lay = project.layout
        hx, hy = lay.centers()
        hx, hy = hx.ravel(), hy.ravel()
        parts = []
        sub = r["size_label"]
        if r["parent"] >= 0:
            sub += f", приток: {river_title(hg, r['parent'])}"
        if r.get("through_lake") is not None:
            sub += f", впадает в озеро, из которого вытекает {river_title(hg, r['through_lake'])}"
        parts.append(f"<p><i>{sub}</i></p>")
        # -- clicked reach
        mq = rec.get("q_monthly")
        parts.append("<h4>Участок под курсором</h4><table>")
        rows = [
            ("расход (средний годовой)", _n(rec["q_m3s"], "{:,.1f}", "м³/с")),
            ("площадь водосбора выше", _n(rec["area_km2"], unit="км²")),
            ("уклон", _n(rec["slope_m_per_km"], "{:,.2f}", "м/км")),
            (
                "ширина / глубина (оценка)",
                f"{_n(rec['width_m'])} м / {_n(rec['depth_m'], '{:,.1f}')} м",
            ),
            ("режим", REGIME_RU.get(rec["regime"], rec["regime"])),
            ("тип русла", FORMS_RU.get(rec["form"], rec["form"])),
            ("порядок Стралера / Шрив", f"{rec['strahler']} / {rec['shreve']}"),
            ("высота русла", f"{_n(rec['z_top_m'])} → {_n(rec['z_bottom_m'])} м"),
        ]
        if mq:
            per = " · ".join(
                f"{m}&nbsp;{_n(v, '{:,.0f}')}" for m, v in zip(MONTHS, mq, strict=True)
            )
            rows.append(("по месяцам, м³/с", per))
        parts.append(
            "".join(f"<tr><td>{a}</td><td><b>{b}</b></td></tr>" for a, b in rows) + "</table>"
        )
        # -- named river
        head, mouth = r["head_cell"], r["mouth_cell"]
        L = r["length_m"]
        drop = r["z_head_m"] - r["z_mouth_m"]
        delta = r.get("delta")
        rows = [
            ("длина главного русла", _n(L / 1000, unit="км") + " (по графу; ± шаг гекса)"),
            ("расход в устье", _n(r["q_m3s"], "{:,.1f}", "м³/с")),
            ("площадь бассейна", _n(r["area_km2"], unit="км²")),
            (
                "исток",
                f"x {_n(hx[head])} км, y {_n(hy[head])} км, {_n(r['z_head_m'])} м"
                + (", втекает из-за края карты" if r.get("head_kind") == "boundary_inlet" else ""),
            ),
            (
                "устье",
                f"x {_n(hx[mouth])} км, y {_n(hy[mouth])} км, "
                f"{MOUTH_RU.get(r['mouth_type'], r['mouth_type'])}",
            ),
            (
                "притоки (прямые / всего)",
                f"{r['n_tributaries_direct']} / {r['n_tributaries_total']}",
            ),
            (
                "падение / средний уклон",
                f"{_n(drop)} м / {_n(1000 * drop / max(L, 1), '{:,.2f}')} м/км",
            ),
            (
                "ранги в мире (расход, площадь, длина)",
                " / ".join(
                    _n(v, "{}") if v else "—"
                    for v in (r["rank_q"], r["rank_area"], r["rank_length"])
                )
                + (" — неполный бассейн, без мирового ранга" if r["partial"] else ""),
            ),
        ]
        if r.get("imported_m3s"):
            rows.append(("приток воды из-за края карты", _n(r["imported_m3s"], "{:,.1f}", "м³/с")
                         + " (учтён один раз, уже входит в расход)"))  # fmt: skip
        if delta:
            rows.append(("рукава дельты", f"{len(delta['branches']) + 1} (главный "
                         f"{100 * delta['main_fraction']:.0f} % расхода)"))  # fmt: skip
        parts.append("<h4>Река</h4><table>" + "".join(
            f"<tr><td>{a}</td><td><b>{b}</b></td></tr>" for a, b in rows) + "</table>")  # fmt: skip
        tribs = sorted(r["children"], key=lambda i: -hg.rivers[i]["q_m3s"])[:8]
        if tribs:
            parts.append("<p>крупнейшие притоки: " + ", ".join(
                f"{river_title(hg, i)} ({hg.rivers[i]['q_m3s']:,.0f} м³/с)".replace(",", " ")
                for i in tribs) + "</p>")  # fmt: skip
        # -- system
        if r["system"] >= 0:
            s = hg.systems[r["system"]]
            terms = {
                "sea": "море",
                "endorheic": "бессточная котловина / озеро",
                "window_edge": "уходит за край карты",
            }
            term = terms.get(s["terminal"], s["terminal"])
            rows = [
                (
                    "главная река",
                    river_title(hg, s["trunk_river"]) if s["trunk_river"] is not None else "—",
                ),
                ("площадь бассейна", _n(s["area_km2"], unit="км²")),
                ("куда впадает", term),
                ("рек в системе", str(len(s["rivers"]))),
                ("суммарная длина русел", _n(s["channel_length_m"] / 1000, unit="км")),
                ("сток в устье (в море)", _n(s["outlet_q_m3s"], "{:,.0f}", "м³/с")),
                ("полнота", "неполный (часть за краем карты)" if s["partial"] else "полный"),
            ]
            body = "".join(f"<tr><td>{a}</td><td><b>{b}</b></td></tr>" for a, b in rows)
            parts.append("<h4>Речная система</h4><table>" + body + "</table>")
        if sel.get("basin_area_km2") is not None:
            parts.append(f"<p>выделено: {len(sel['rivers'])} рек, водосбор "
                         f"{_n(sel['basin_area_km2'], unit='км²')}</p>")  # fmt: skip
        parts.append(
            "<p style='color:gray'>геометрия русел — схема по гексам (пересечения на "
            "общих сторонах гексов), не измеренная долина; параметры предварительные</p>"
        )
        prov = hg.quality.get("provenance", "")
        if prov.startswith("legacy"):
            parts.append("<p style='color:gray'>старое сохранение (до 6.1.2): сеть пересобрана "
                         "из сохранённых направлений стока и расхода, сохранённые данные не "
                         "изменены; старые линии — оверлей «Старые линии рек»</p>")  # fmt: skip
        planform = rec.get("planform")
        if planform == "unresolved":
            parts.append("<p style='color:gray'>меандры этого участка мельче гекса — форма в "
                         "плане не разрешена, линия схематична</p>")  # fmt: skip
        self.text.setHtml("".join(parts))


class CatalogDialog(QDialog):
    """All rivers of the world, independent of the window: search, sort, zoom to."""

    riverChosen = Signal(int)

    def __init__(self, hg, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Каталог рек")
        self.resize(820, 600)
        self.hg = hg
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("поиск по имени или номеру…")
        self.search.textChanged.connect(self._fill)
        self.filter = QComboBox()
        for key, title in (("named", "только с именами"), ("great", "величайшие реки мира"),
                           ("all", "все реки")):  # fmt: skip
            self.filter.addItem(title, key)
        self.filter.currentIndexChanged.connect(self._fill)
        top.addWidget(self.search, 1)
        top.addWidget(self.filter)
        lay.addLayout(top)
        self.table = QTableWidget(0, 7)
        self.table.setHorizontalHeaderLabels(["Река", "Расход, м³/с", "Длина, км", "Бассейн, км²",
                                              "Класс", "Впадает", "Ранг"])  # fmt: skip
        self.table.setSortingEnabled(True)
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        lay.addWidget(self.table, 1)
        lay.addWidget(QLabel("двойной щелчок — показать реку на карте и выделить её систему"))
        self._fill()

    def _on_double_click(self, row: int, _col: int):
        # a bound method, not a lambda over ``self``: PySide6 corrupted the heap on exit
        # when a widget's own child signal held a closure back to the widget
        self.riverChosen.emit(int(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole)))

    def _fill(self, *_a):
        hg = self.hg
        text = self.search.text().strip().lower()
        mode = self.filter.currentData()
        rows = []
        for r in hg.rivers:
            name = hg.display_name(r["id"])
            if mode == "named" and not name:
                continue
            if mode == "great" and not r.get("mandatory_name"):
                continue
            title = ru(name) if name else f"без имени №{r['id']}"
            if text and text not in title.lower() and text != str(r["id"]):
                continue
            rows.append((r, title))
        rows.sort(key=lambda t: -t[0]["q_m3s"])
        self.table.setSortingEnabled(False)
        self.table.setRowCount(len(rows))
        for i, (r, title) in enumerate(rows):
            into = "в реку" if r["parent"] >= 0 else MOUTH_RU.get(r["mouth_type"], r["mouth_type"])
            vals = [title, r["q_m3s"], r["length_m"] / 1000.0, r["area_km2"], r["size_label"], into,
                    r["rank_q"] or 0]  # fmt: skip
            for j, v in enumerate(vals):
                item = QTableWidgetItem()
                if isinstance(v, str):
                    item.setText(v)
                else:
                    item.setData(Qt.ItemDataRole.DisplayRole, round(float(v), 1))
                if j == 0:
                    item.setData(Qt.ItemDataRole.UserRole, r["id"])
                self.table.setItem(i, j, item)
        self.table.setSortingEnabled(True)


class ProfileWidget(QWidget):
    """Longitudinal profile of a river's main stem: bed height of the cells (m) against
    the distance from the source (km), with the discharge as a second curve."""

    def __init__(self, hg, river: int, parent=None):
        super().__init__(parent)
        self.setMinimumSize(640, 340)
        cells, dist, conf = [], [], []
        d = 0.0
        step = hg.spacing_km
        for k in hg.rivers[river]["trunk"]:
            cs = hg.reach_cells_of(k).tolist()
            for c in cs:
                cells.append(c)
                dist.append(d)
                d += step
            if hg.reaches[k]["next_reach"] >= 0:
                conf.append(d)
        z = hg.z
        self.dist = np.asarray(dist)
        self.z = np.asarray([z[c] for c in cells])
        disc = []
        for k in hg.rivers[river]["trunk"]:
            rec = hg.reaches[k]
            n = rec["cells"]
            disc.extend(np.linspace(rec["q_up_m3s"], rec["q_m3s"], n).tolist())
        self.q = np.asarray(disc)
        # water surface = bed + bankfull-type depth of the mean discharge (T76: distinct)
        from ..stages.hydrology import hydraulic_geometry

        self.water = self.z + np.asarray(hydraulic_geometry(self.q)[1], dtype=float)
        self.conf = conf

    def paintEvent(self, _e):
        p = QPainter(self)
        p.fillRect(self.rect(), QColor(255, 255, 255))
        if self.dist.size < 2:
            return
        w, h = self.width(), self.height()
        x0, x1, y0, y1 = 60, w - 60, h - 40, 20
        dmax = max(self.dist.max(), 1e-9)
        zmin, zmax = float(self.z.min()), float(self.water.max())
        zmax = zmax if zmax > zmin else zmin + 1
        qmax = max(float(self.q.max()), 1e-9)

        def px(d):
            return x0 + (x1 - x0) * d / dmax

        def pz(v):
            return y0 - (y0 - y1) * (v - zmin) / (zmax - zmin)

        def pq(v):
            return y0 - (y0 - y1) * v / qmax

        p.setPen(QPen(QColor(120, 120, 120), 1))
        p.drawLine(x0, y0, x1, y0)
        p.drawLine(x0, y0, x0, y1)
        p.drawLine(x1, y0, x1, y1)
        for d in self.conf:
            p.setPen(QPen(QColor(200, 200, 230), 1, Qt.PenStyle.DashLine))
            p.drawLine(int(px(d)), y0, int(px(d)), y1)
        curves = (
            (self.z, pz, QColor(120, 70, 30)),
            (self.water, pz, QColor(90, 170, 230)),
            (self.q, pq, QColor(30, 90, 200)),
        )
        for arr, f, color in curves:
            path = QPainterPath()
            path.moveTo(QPointF(px(self.dist[0]), f(arr[0])))
            for d, v in zip(self.dist[1:], arr[1:], strict=True):
                path.lineTo(QPointF(px(d), f(v)))
            p.setPen(QPen(color, 2))
            p.drawPath(path)
        p.setPen(QColor(60, 60, 60))
        p.drawText(x0, h - 12, f"0 км (исток) … {dmax:,.0f} км (устье)".replace(",", " "))
        p.setPen(QColor(120, 70, 30))
        p.drawText(4, y1 + 10, f"{zmax:,.0f} м".replace(",", " "))
        p.drawText(4, y0, f"{zmin:,.0f} м".replace(",", " "))
        p.setPen(QColor(90, 140, 200))
        p.drawText(x0 + 6, y1 + 12, "коричневая — дно, голубая — уровень воды, синяя — расход")
        p.setPen(QColor(30, 90, 200))
        p.drawText(x1 + 4, y1 + 10, f"{qmax:,.0f} м³/с".replace(",", " "))
        p.end()


class ProfileDialog(QDialog):
    def __init__(self, hg, river: int, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Продольный профиль: {river_title(hg, river)}")
        lay = QVBoxLayout(self)
        lay.addWidget(ProfileWidget(hg, river), 1)
        lay.addWidget(QLabel("коричневое — высота дна по гексам главного русла (м), синее — "
                             "средний расход (м³/с); пунктир — впадение притоков; разрешение — "
                             "один гекс, без сглаживания"))  # fmt: skip
