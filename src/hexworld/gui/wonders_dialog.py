"""«Чудеса природы и топонимика» (TZ 6.1.3 §6–7): the catalogue of wonders and records with
filters and search, a detail card (metrics with units, ranks with their scope, evidence,
missing data), manual renaming with locks, name-only regeneration with a preview and undo,
the table of type statuses and the export. Reads the cached catalogue; never regenerates
relief, climate or ids."""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from ..toponymy import registry as treg
from ..wonders.catalog import CATEGORY_RU, TYPE_RU, build, name_requests, title, visible

STATUS_RU = {"actual": "есть", "potential": "потенциальный"}
TYPE_STATUS_RU = {
    "detected": "найдены",
    "none_found": "не найдено",
    "unknown": "нет данных",
    "blocked": "заблокировано (P1)",
    "potential": "только потенциальные",
}
SOURCE_RU = {
    "legacy": "имя карты",
    "6.1.2": "река 6.1.2",
    "owner": "из данных",
    "generated": "сгенерировано",
    "manual": "вручную (закреплено)",
}


def _fmt(v) -> str:
    if v is None:
        return "—"
    v = float(v)
    if abs(v) >= 100:
        return f"{v:,.0f}".replace(",", " ")
    if abs(v) >= 1:
        return f"{v:.1f}"
    return f"{v:.3g}"


def best_metric(f: dict):
    """(metric, rank dict) of the feature's best rank, or (None, None)."""
    if not f["ranks"]:
        return None, None
    k = min(f["ranks"], key=lambda k: (f["ranks"][k]["rank"], k))
    return k, f["ranks"][k]


def card_html(f: dict, cat: dict) -> str:
    """The detail card of one feature (also used by tests and the export preview)."""
    e = html.escape
    rows = []
    for k, v in f["metrics"].items():
        r = f["ranks"].get(k)
        rank = ""
        if r:
            scope = "в мире" if r["scope"] == "world" else "в окне карты"
            rank = f"{r['rank']} из {r['of']} {scope}"
            if r.get("percentile") is not None:
                rank += f", P = {r['percentile']:.3f}"
        rows.append(
            f"<tr><td>{e(k)}</td><td align=right>{_fmt(v)}</td>"
            f"<td>{e(f['units'].get(k, ''))}</td><td>{e(rank)}</td></tr>"
        )
    src = SOURCE_RU.get(f.get("name_source"), f.get("name_source") or "—")
    al = ", ".join(f.get("aliases") or [])
    parts = [
        f"<h3>{e(title(f))}</h3>",
        f"<p><b>Тип:</b> {e(TYPE_RU.get(f['type'], f['type']))} · "
        f"<b>категория:</b> {e(CATEGORY_RU.get(f['category'], f['category']))} · "
        f"<b>статус:</b> {e(STATUS_RU.get(f['status'], f['status']))}</p>",
        f"<p><b>Имя:</b> {e(f.get('name') or '—')} ({e(src)})"
        + (f"; прежние: {e(al)}" if al else "")
        + "</p>",
        f"<p><b>Место:</b> x = {f['x_km']:.0f} км, y = {f['y_km']:.0f} км; "
        f"гексов: {len(f['hexes'])}; id <code>{e(f['id'])}</code></p>",
        "<table border=0 cellspacing=4><tr><th align=left>Показатель</th><th>Значение</th>"
        "<th>Ед.</th><th align=left>Ранг</th></tr>" + "".join(rows) + "</table>",
    ]
    if f["evidence"]:
        parts.append("<p><b>Основание:</b> " + e("; ".join(f["evidence"])) + "</p>")
    if f["missing"]:
        parts.append("<p><b>Не хватает данных:</b> " + e(", ".join(f["missing"])) + "</p>")
    if f["tags"]:
        parts.append("<p><b>Метки:</b> " + e(", ".join(f["tags"])) + "</p>")
    parts.append(
        f"<p style='color:gray'>Источники: {e(', '.join(f['sources']))}. Охват рангов: "
        f"{'весь мир' if cat['scope'] == 'world' else 'только окно карты'}.</p>"
    )
    return "".join(parts)


class WondersDialog(QDialog):
    featureChosen = Signal(str)
    namesChanged = Signal()

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Чудеса природы и топонимика")
        self.resize(1100, 680)
        self.project = project
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.search = QLineEdit()
        self.search.setPlaceholderText("поиск по имени, прежнему имени или типу…")
        self.search.textChanged.connect(self._fill)
        self.category = QComboBox()
        self.category.addItem("все категории", "all")
        for c, t in CATEGORY_RU.items():
            self.category.addItem(t, c)
        self.category.currentIndexChanged.connect(self._fill)
        self.only_display = QCheckBox("только выдающиеся")
        self.only_display.setChecked(True)
        self.only_display.toggled.connect(self._fill)
        self.potential = QCheckBox("потенциальные")
        self.potential.toggled.connect(self._fill)
        top.addWidget(self.search, 1)
        top.addWidget(self.category)
        top.addWidget(self.only_display)
        top.addWidget(self.potential)
        lay.addLayout(top)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 6)
        self.table.setHorizontalHeaderLabels(
            ["Название", "Тип", "Категория", "Главный показатель", "Ранг", "Имя"]
        )
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.cellDoubleClicked.connect(self._on_double_click)
        self.table.itemSelectionChanged.connect(self._on_select)
        self.card = QTextBrowser()
        split.addWidget(self.table)
        split.addWidget(self.card)
        split.setSizes([650, 450])
        lay.addWidget(split, 1)
        self.info = QLabel()
        lay.addWidget(self.info)
        row = QHBoxLayout()
        for text, slot in (
            ("Показать на карте", self._show),
            ("Переименовать…", self._rename),
            ("Сбросить имя", self._reset),
            ("Новые имена…", self._regenerate),
            ("Отменить", self._undo),
            ("Типы и статусы…", self._types),
            ("Экспорт…", self._export),
        ):
            b = QPushButton(text)
            b.clicked.connect(slot)
            row.addWidget(b)
        row.addStretch(1)
        lay.addLayout(row)
        self._rows: list = []
        self._fill()

    # -- data -------------------------------------------------------------------------------
    @property
    def cat(self) -> dict:
        return build(self.project)

    def _fill(self, *_a):
        cat = self.cat
        rows = visible(
            cat,
            category=self.category.currentData() or "all",
            show_potential=self.potential.isChecked(),
            only_display=self.only_display.isChecked(),
            query=self.search.text().strip(),
        )
        self._rows = rows
        self.table.setRowCount(len(rows))
        for i, f in enumerate(rows):
            k, r = best_metric(f)
            metric = ""
            if k is not None:
                metric = f"{k} = {_fmt(f['metrics'].get(k))} {f['units'].get(k, '')}".strip()
            rank = f"{r['rank']}/{r['of']}" if r else "—"
            vals = [
                title(f),
                TYPE_RU.get(f["type"], f["type"]),
                CATEGORY_RU.get(f["category"], f["category"]),
                metric,
                rank,
                SOURCE_RU.get(f.get("name_source"), f.get("name_source") or "—"),
            ]
            for j, v in enumerate(vals):
                it = QTableWidgetItem(str(v))
                if j == 0:
                    it.setData(Qt.ItemDataRole.UserRole, f["id"])
                self.table.setItem(i, j, it)
        q = cat["names"]["generated"]
        n_act = sum(1 for f in cat["features"] if f["status"] == "actual")
        self.info.setText(
            f"Объектов: {n_act} (показано {len(rows)}); охват рангов: "
            f"{'весь мир' if cat['scope'] == 'world' else 'окно карты'}; имён сгенерировано "
            f"{q['names']}, точных повторов {q['exact_duplicates']}, близких пар "
            f"{q['near_duplicate_share']:.1%}"
        )

    def _current(self):
        rows = self.table.selectionModel().selectedRows() if self.table.selectionModel() else []
        if not rows:
            return None
        i = rows[0].row()
        return self._rows[i] if 0 <= i < len(self._rows) else None

    # -- slots ------------------------------------------------------------------------------
    def _on_select(self):
        f = self._current()
        self.card.setHtml(card_html(f, self.cat) if f else "")

    def _on_double_click(self, row: int, _col: int):
        # bound method (no lambda over self): see the river catalogue
        it = self.table.item(row, 0)
        if it is not None:
            self.featureChosen.emit(str(it.data(Qt.ItemDataRole.UserRole)))

    def _show(self):
        f = self._current()
        if f is not None:
            self.featureChosen.emit(f["id"])

    def _changed(self):
        self._fill()
        self._on_select()
        self.namesChanged.emit()

    def _rename(self):
        f = self._current()
        if f is None:
            return
        text, ok = QInputDialog.getText(
            self, "Переименовать", "Новое имя (закрепляется):", text=f.get("name") or ""
        )
        if not ok or not text.strip():
            return
        base = {
            "object_id": f["id"],
            "class": "summit" if f["type"] == "summit" else "wonder",
            "x_km": f["x_km"],
            "y_km": f["y_km"],
        }
        clash = treg.rename(self.project, f["id"], text.strip(), base, current=f.get("name"))
        if clash:
            QMessageBox.information(
                self,
                "Совпадение имён",
                "Такое же имя уже носят: " + ", ".join(clash[:10]) + ". Имя сохранено; "
                "повторы разрешены, но заметны в отчёте.",
            )
        self._changed()

    def _reset(self):
        f = self._current()
        if f is not None and f.get("name_source") == "manual":
            treg.reset(self.project, f["id"])
            self._changed()

    def _regenerate(self):
        from ..wonders.detect import World

        seed, ok = QInputDialog.getText(
            self,
            "Новые имена",
            "Ключ имён (name_seed). Меняются только сгенерированные имена; рельеф, климат, "
            "id и закреплённые вручную имена не трогаются:",
            text=str(treg.get(self.project).get("name_seed") or "") + "1",
        )
        if not ok:
            return
        reqs = name_requests(self.cat["features"], World(self.project), regenerate=True)
        prev = treg.preview(self.project, reqs, seed)
        changed = [(o, n) for _i, o, n in prev if o != n]
        lines = "\n".join(f"{o or '—'} → {n}" for o, n in changed[:25])
        more = f"\n… и ещё {len(changed) - 25}" if len(changed) > 25 else ""
        box = QMessageBox(self)
        box.setWindowTitle("Предпросмотр новых имён")
        box.setText(f"Изменится имён: {len(changed)} из {len(prev)}.\n\n{lines}{more}")
        box.setStandardButtons(QMessageBox.StandardButton.Apply | QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Apply:
            return
        treg.apply(self.project, reqs, seed)
        self._changed()

    def _undo(self):
        if treg.undo(self.project):
            self._changed()

    def _types(self):
        cat = self.cat
        dlg = QDialog(self)
        dlg.setWindowTitle("Типы чудес: что найдено и почему нет остального")
        dlg.resize(900, 600)
        v = QVBoxLayout(dlg)
        t = QTableWidget(len(cat["types"]), 5)
        t.setHorizontalHeaderLabels(["Тип", "Категория", "Статус", "Найдено", "Причина"])
        t.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        t.horizontalHeader().setSectionResizeMode(4, QHeaderView.ResizeMode.Stretch)
        for i, (_tid, s) in enumerate(sorted(cat["types"].items())):
            for j, val in enumerate(
                (
                    s["title"],
                    CATEGORY_RU.get(s["category"], s["category"] or ""),
                    TYPE_STATUS_RU.get(s["status"], s["status"]),
                    s["count"],
                    s["reason"],
                )
            ):
                t.setItem(i, j, QTableWidgetItem(str(val)))
        v.addWidget(t, 1)
        bb = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        bb.rejected.connect(dlg.reject)
        v.addWidget(bb)
        dlg.exec()

    def _export(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта чудес")
        if not folder:
            return
        from ..wonders.export import export

        paths = export(self.project, folder)
        QMessageBox.information(self, "Экспорт", "Сохранено: " + ", ".join(p.name for p in paths))
