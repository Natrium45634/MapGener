"""Window «Природный атлас» (ATL-08 / ATL-09 / ATL-10 / ATL-11).

Left: a search box over the name index (Cyrillic / Latin, partial words, typos; kind words
such as «река» narrow the kinds) and the category tree with counts (filled lazily on
expand). Right, in tabs: the passport of the chosen feature (links to related features and
hexes), the world overview (summary, records, highlights) when nothing is chosen, the
comparison of 2-4 features, and the validator issues. Choosing a feature highlights it on
the map (outline + light fill, river line or point marker); a double click zooms to it;
Esc on the map clears it. The window reads the cached atlas only: no recomputation on a
click.
"""

from __future__ import annotations

import html

from PySide6.QtCore import Qt, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QMessageBox,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from ..atlas import get_atlas
from ..atlas.build import FAMILY_OF_KIND, KIND_RU, SCHEMES

FAMILY_RU = {
    "land": "Суша: материки, острова, архипелаги",
    "geomorphology": "Рельеф: GM-районы и горные системы",
    "hydrology": "Реки и водосборы",
    "inland_water": "Озёра",
    "marine": "Океаны и моря",
    "cryosphere": "Ледники",
    "landscape": "Ландшафтные страны",
    "volcanism": "Вулканы",
    "minerals": "Минеральные ресурсы",
    "records": "Природные объекты и рекорды",
}
_ROLE = Qt.ItemDataRole.UserRole
_LAZY = "…"
PAGE = 50
MAX_CHILDREN = 400


def _num(v, unit="") -> str:
    if v is None:
        return "—"
    if isinstance(v, float):
        if abs(v) >= 100:
            s = f"{v:,.0f}".replace(",", " ")
        elif abs(v) >= 1:
            s = f"{v:.1f}"
        else:
            s = f"{v:.3g}"
    else:
        s = str(v)
    return f"{s} {unit}".strip()


class NaturalAtlasDialog(QDialog):
    #: (feature index or -1 to clear, zoom)
    featureChosen = Signal(int, bool)
    hexChosen = Signal(int, int)

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Природный атлас")
        self.setWindowFlag(Qt.WindowType.Window, True)
        self.resize(1180, 760)
        self.project = project
        self.atlas = get_atlas(project)
        self.current: int | None = None
        self.compare_ids: list[int] = []
        self._page = 0
        self._history: list[int] = []

        lay = QVBoxLayout(self)
        split = QSplitter(Qt.Orientation.Horizontal)
        lay.addWidget(split, 1)

        # -- left: search + tree ----------------------------------------------------------
        left = QWidget()
        ll = QVBoxLayout(left)
        ll.setContentsMargins(0, 0, 0, 0)
        self.search = QLineEdit()
        self.search.setPlaceholderText(
            "Поиск: имя, часть имени, латиница, ID; «река …», «озеро …», «горы …»"
        )
        self.search.setClearButtonEnabled(True)
        self.search.textChanged.connect(self._on_search)
        ll.addWidget(self.search)
        self.tree = QTreeWidget()
        self.tree.setHeaderLabels(["Объект", "Размер"])
        self.tree.setColumnWidth(0, 300)
        self.tree.itemExpanded.connect(self._expand)
        self.tree.itemClicked.connect(self._clicked)
        self.tree.itemDoubleClicked.connect(self._double)
        self.tree.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        ll.addWidget(self.tree, 1)
        nav = QHBoxLayout()
        self.prev_btn = QPushButton("◀")
        self.prev_btn.setToolTip("Предыдущая страница результатов")
        self.prev_btn.clicked.connect(lambda: self._turn(-1))
        self.next_btn = QPushButton("▶")
        self.next_btn.setToolTip("Следующая страница результатов")
        self.next_btn.clicked.connect(lambda: self._turn(1))
        self.page_lbl = QLabel("")
        for w in (self.prev_btn, self.page_lbl, self.next_btn):
            nav.addWidget(w)
        ll.addLayout(nav)
        split.addWidget(left)

        # -- right: tabs ------------------------------------------------------------------
        right = QWidget()
        rl = QVBoxLayout(right)
        rl.setContentsMargins(0, 0, 0, 0)
        self.tabs = QTabWidget()
        self.passport = QTextBrowser()
        self.passport.setOpenLinks(False)
        self.passport.anchorClicked.connect(self._link)
        self.overview = QTextBrowser()
        self.overview.setOpenLinks(False)
        self.overview.anchorClicked.connect(self._link)
        cmp_w = QWidget()
        cl = QVBoxLayout(cmp_w)
        self.cmp_info = QLabel("Добавьте 2–4 объекта кнопкой «＋ В сравнение».")
        self.cmp_info.setWordWrap(True)
        cl.addWidget(self.cmp_info)
        self.cmp_table = QTableWidget()
        self.cmp_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        cl.addWidget(self.cmp_table, 1)
        clr = QPushButton("Очистить сравнение")
        clr.clicked.connect(self._clear_compare)
        cl.addWidget(clr)
        self.issues = QTreeWidget()
        self.issues.setHeaderLabels(["Проверка", "Подробности"])
        self.issues.setColumnWidth(0, 380)
        self.issues.itemClicked.connect(self._issue_clicked)
        self.tabs.addTab(self.overview, "Обзор мира")
        self.tabs.addTab(self.passport, "Паспорт")
        self.tabs.addTab(cmp_w, "Сравнение")
        self.tabs.addTab(self.issues, "Проверка")
        rl.addWidget(self.tabs, 1)
        btns = QHBoxLayout()
        self.back_btn = QPushButton("← Назад")
        self.back_btn.clicked.connect(self._back)
        self.show_btn = QPushButton("🔍 Показать на карте")
        self.show_btn.clicked.connect(lambda: self._emit(True))
        self.cmp_btn = QPushButton("＋ В сравнение")
        self.cmp_btn.clicked.connect(self._add_compare)
        self.copy_btn = QPushButton("📋 Копировать паспорт")
        self.copy_btn.clicked.connect(self._copy)
        self.clear_btn = QPushButton("✕ Снять выделение")
        self.clear_btn.clicked.connect(self._clear_selection)
        self.export_btn = QPushButton("💾 Экспорт…")
        menu = QMenu(self)
        for prof, title in (
            ("brief", "Кратко (для LLM-ассистента)"),
            ("analysis", "Анализ (все объекты и показатели)"),
            ("full", "Полный (с геометрией границ)"),
        ):
            menu.addAction(title, lambda p=prof: self._export(p, None))
        menu.addSeparator()
        menu.addAction("Выбранный объект и сравнение (анализ)", self._export_selected)
        self.export_btn.setMenu(menu)
        for b in (self.back_btn, self.show_btn, self.cmp_btn, self.copy_btn, self.clear_btn,
                  self.export_btn):  # fmt: skip
            btns.addWidget(b)
        rl.addLayout(btns)
        split.addWidget(right)
        split.setSizes([380, 800])

        self._fill_tree()
        self._fill_overview()
        self._fill_issues()
        self._update_buttons()

    # -- tree ---------------------------------------------------------------------------------
    def _fill_tree(self):
        self.tree.clear()
        self.page_lbl.setText("")
        for w in (self.prev_btn, self.next_btn):
            w.setEnabled(False)
        by_kind: dict = {}
        for f in self.atlas.features:
            by_kind.setdefault(f.kind, []).append(f)
        fams: dict = {}
        for kind in by_kind:
            fams.setdefault(FAMILY_OF_KIND.get(kind, "records"), []).append(kind)
        for fam in FAMILY_RU:
            kinds = fams.get(fam)
            if not kinds:
                continue
            n = sum(len(by_kind[k]) for k in kinds)
            top = QTreeWidgetItem([FAMILY_RU[fam], str(n)])
            self.tree.addTopLevelItem(top)
            for kind in sorted(kinds, key=lambda k: list(KIND_RU).index(k)
                               if k in KIND_RU else 99):  # fmt: skip
                feats = by_kind[kind]
                named = sum(1 for f in feats if f.named)
                it = QTreeWidgetItem([KIND_RU.get(kind, kind), f"{len(feats)} ({named} с именем)"])
                it.setData(0, _ROLE, ("kind", kind))
                it.addChild(QTreeWidgetItem([_LAZY]))
                top.addChild(it)
            top.setExpanded(fam in ("land",))

    def _feature_item(self, f) -> QTreeWidgetItem:
        a = f.area()
        ln = (f.metrics.get("length_km") or {}).get("value")
        size = _num(a, "км²") if a else (_num(ln, "км") if ln else "")
        it = QTreeWidgetItem([f.name, size])
        it.setData(0, _ROLE, ("f", f.idx))
        it.setToolTip(0, f"{f.kind_ru} · {f.fid}")
        return it

    def _expand(self, item):
        data = item.data(0, _ROLE)
        if not data or data[0] != "kind":
            return
        if item.childCount() != 1 or item.child(0).text(0) != _LAZY:
            return
        item.takeChildren()
        kind = data[1]
        feats = [f for f in self.atlas.features if f.kind == kind]
        feats.sort(key=lambda f: (not f.named, -(f.area() or 0.0),
                                  -((f.metrics.get("length_km") or {}).get("value") or 0.0),
                                  f.fid))  # fmt: skip
        for f in feats[:MAX_CHILDREN]:
            item.addChild(self._feature_item(f))
        if len(feats) > MAX_CHILDREN:
            more = QTreeWidgetItem([f"… ещё {len(feats) - MAX_CHILDREN} — найдите поиском"])
            more.setFlags(Qt.ItemFlag.NoItemFlags)
            item.addChild(more)

    def _on_search(self, text):
        self._page = 0
        if not text.strip():
            self._fill_tree()
            return
        self._run_search()

    def _turn(self, d):
        self._page = max(0, self._page + d)
        self._run_search()

    def _run_search(self):
        from ..atlas.search import search

        res = search(self.atlas, self.search.text(), page=self._page, page_size=PAGE)
        self.tree.clear()
        for r in res["results"]:
            f = self.atlas.get(r["feature_id"])
            it = self._feature_item(f)
            it.setText(0, f"{f.name} — {r['kind_ru']}")
            it.setToolTip(0, r["context"])
            self.tree.addTopLevelItem(it)
        pages = max(1, (res["total"] + PAGE - 1) // PAGE)
        self.page_lbl.setText(f"найдено {res['total']} · стр. {self._page + 1}/{pages}")
        self.prev_btn.setEnabled(self._page > 0)
        self.next_btn.setEnabled(self._page + 1 < pages)
        if not res["results"]:
            none = QTreeWidgetItem(["ничего не найдено"])
            none.setFlags(Qt.ItemFlag.NoItemFlags)
            self.tree.addTopLevelItem(none)

    def _clicked(self, item, _col):
        data = item.data(0, _ROLE)
        if data and data[0] == "f":
            self.open_feature(data[1])

    def _double(self, item, _col):
        data = item.data(0, _ROLE)
        if data and data[0] == "f":
            self.open_feature(data[1])
            self._emit(True)

    # -- passport -------------------------------------------------------------------------------
    def open_feature(self, key):
        """Show the passport of a feature (id, index) or the context of ``("hex", c, r)``."""
        if isinstance(key, tuple) and key and key[0] == "hex":
            self._show_hex(int(key[1]), int(key[2]))
            return
        f = self.atlas.get(key)
        if f is None:
            return
        if self.current is not None and self.current != f.idx:
            self._history.append(self.current)
        self.current = f.idx
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            from ..atlas.passport import get_passport

            p = get_passport(self.atlas, f.idx, project=self.project)
            self.passport.setHtml(passport_html(p, self.atlas))
        finally:
            QApplication.restoreOverrideCursor()
        self.tabs.setCurrentWidget(self.passport)
        self._emit(False)
        self._update_buttons()

    def _show_hex(self, col, row):
        a = self.atlas
        rows = []
        for s, title in SCHEMES.items():
            f = a.at(col, row, s)
            if f is None:
                continue
            rows.append(f"<tr><td>{html.escape(title)}</td><td><a href='f:{f.idx}'>"
                        f"{html.escape(f.name)}</a></td><td style='color:gray'>"
                        f"{html.escape(f.fid)}</td></tr>")  # fmt: skip
        body = "".join(rows) or "<tr><td>гекс вне всех схем атласа</td></tr>"
        self.passport.setHtml(
            f"<h2>Гекс {col}, {row}</h2><p>Объекты атласа, которым принадлежит гекс "
            f"(щёлкните, чтобы открыть паспорт):</p><table cellpadding=4>{body}</table>"
        )
        self.tabs.setCurrentWidget(self.passport)

    def _link(self, url):
        s = url.toString()
        if s.startswith("f:"):
            self.open_feature(int(s[2:]))
        elif s.startswith("hex:"):
            c, r = (int(v) for v in s[4:].split(","))
            self.hexChosen.emit(c, r)

    def _back(self):
        if self._history:
            idx = self._history.pop()
            self.current = None
            self.open_feature(idx)
            if self._history and self._history[-1] == idx:
                self._history.pop()

    def _emit(self, zoom):
        if self.current is not None:
            self.featureChosen.emit(self.current, zoom)

    def _clear_selection(self):
        self.current = None
        self.featureChosen.emit(-1, False)
        self.tabs.setCurrentWidget(self.overview)
        self._update_buttons()

    def _copy(self):
        if self.current is None:
            return
        from ..atlas.passport import get_passport, passport_text

        p = get_passport(self.atlas, self.current, project=self.project)
        QGuiApplication.clipboard().setText(passport_text(p))

    def _update_buttons(self):
        on = self.current is not None
        for b in (self.show_btn, self.cmp_btn, self.copy_btn, self.clear_btn):
            b.setEnabled(on)
        self.back_btn.setEnabled(bool(self._history))

    # -- overview -------------------------------------------------------------------------------
    def _fill_overview(self):
        from ..atlas.export import summary_markdown
        from ..atlas.summary import world_summary

        s = world_summary(self.atlas, "brief", project=self.project)
        self.overview.setMarkdown(summary_markdown(s))

    # -- comparison -----------------------------------------------------------------------------
    def _add_compare(self):
        if self.current is None:
            return
        if self.current in self.compare_ids:
            self.tabs.setCurrentIndex(2)
            return
        if len(self.compare_ids) >= 4:
            QMessageBox.information(self, "Сравнение", "Сравниваются не более 4 объектов.")
            return
        self.compare_ids.append(self.current)
        self._fill_compare()
        self.tabs.setCurrentIndex(2)

    def _clear_compare(self):
        self.compare_ids = []
        self._fill_compare()

    def _fill_compare(self):
        from ..atlas.passport import fmt_value
        from ..atlas.search import compare

        t = self.cmp_table
        t.clear()
        feats = [self.atlas.features[i] for i in self.compare_ids]
        if len(feats) < 2:
            t.setRowCount(0)
            t.setColumnCount(0)
            names = ", ".join(f.name for f in feats)
            self.cmp_info.setText(
                "Добавьте 2–4 объекта кнопкой «＋ В сравнение»."
                + (f" Выбрано: {names}" if names else "")  # fmt: skip
            )
            return
        res = compare(self.atlas, [f.fid for f in feats])
        t.setColumnCount(len(feats))
        t.setHorizontalHeaderLabels([f"{f.name}\n{f.kind_ru}" for f in feats])
        t.setRowCount(len(res["rows"]))
        labels = []
        for i, r in enumerate(res["rows"]):
            labels.append(f"{r['label']}" + (f", {r['unit']}" if r["unit"] else ""))
            for j, c in enumerate(r["values"]):
                v = c.get("value")
                if r["metric_id"] == "biome_composition" and v is not None:
                    txt = f"{v} ({100 * (c.get('share') or 0):.0f}%)"
                elif v is None:
                    txt = "—" if c.get("status") == "not_applicable" else "нет данных"
                else:
                    txt = fmt_value(v, "")
                cov = c.get("coverage")
                if cov is not None and cov < 0.999:
                    txt += f" (покрытие {100 * cov:.0f}%)"
                t.setItem(i, j, QTableWidgetItem(txt))
        t.setVerticalHeaderLabels(labels)
        t.resizeColumnsToContents()
        warn = "; ".join(res["warnings"])
        self.cmp_info.setText(res["note"] + (f"\n⚠ {warn}" if warn else ""))

    # -- validator ------------------------------------------------------------------------------
    def _fill_issues(self):
        from ..atlas.validate import validate

        self.issues.clear()
        order = {"HARD_ERROR": 0, "WARNING": 1, "UNKNOWN": 2, "INFO": 3}
        for i in sorted(validate(self.atlas, self.project),
                        key=lambda i: (order.get(i["severity"], 9), i["id"])):  # fmt: skip
            it = QTreeWidgetItem([f"{i['severity']} · {i['id']} — {i['title']}", i["reason"]])
            it.setToolTip(1, i["reason"])
            for fid in i["features"][:50]:
                f = self.atlas.get(fid)
                if f is None:
                    continue
                ch = QTreeWidgetItem([f"{f.name} ({f.kind_ru})", f.fid])
                ch.setData(0, _ROLE, ("f", f.idx))
                it.addChild(ch)
            if i["features_total"] > 50:
                it.addChild(QTreeWidgetItem([f"… ещё {i['features_total'] - 50}"]))
            if i["cells"]:
                w = self.atlas.shape[1]
                for c in i["cells"][:20]:
                    ch = QTreeWidgetItem([f"гекс {c % w}, {c // w}"])
                    ch.setData(0, _ROLE, ("hex", c % w, c // w))
                    it.addChild(ch)
            self.issues.addTopLevelItem(it)

    def _issue_clicked(self, item, _col):
        data = item.data(0, _ROLE)
        if not data:
            return
        if data[0] == "f":
            self.open_feature(data[1])
            self._emit(True)
        elif data[0] == "hex":
            self.hexChosen.emit(data[1], data[2])

    # -- export ---------------------------------------------------------------------------------
    def _export(self, profile, scope):
        from ..atlas.export import export

        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта атласа")
        if not folder:
            return
        QApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = export(self.atlas, folder, profile=profile, scope=scope, project=self.project)
        except Exception as exc:  # noqa: BLE001 - reported, never swallowed
            QApplication.restoreOverrideCursor()
            QMessageBox.warning(self, "Экспорт атласа", f"Ошибка: {exc}")
            return
        QApplication.restoreOverrideCursor()
        mb = res["bytes"] / 1e6
        QMessageBox.information(
            self, "Экспорт атласа",
            f"Записано файлов: {len(res['files'])}, {mb:.1f} МБ\n{res['folder']}",
        )  # fmt: skip

    def _export_selected(self):
        ids = list(dict.fromkeys(([self.current] if self.current is not None else [])
                                 + self.compare_ids))  # fmt: skip
        if not ids:
            QMessageBox.information(self, "Экспорт атласа", "Сначала выберите объект.")
            return
        self._export("analysis", [self.atlas.features[i].fid for i in ids])


# -- passport HTML ---------------------------------------------------------------------------
def _ref_link(atlas, x) -> str:
    f = atlas.get(x["feature_id"])
    if f is None:
        return html.escape(x.get("name", x["feature_id"]))
    return f"<a href='f:{f.idx}'>{html.escape(f.name)}</a>"


def passport_html(p: dict, atlas) -> str:
    h = p["header"]
    out = [f"<h2>{html.escape(h['name'])}</h2>",
           f"<p><b>{html.escape(h['kind_ru'])}</b> · <span style='color:gray'>"
           f"{html.escape(h['feature_id'])}</span>"]  # fmt: skip
    if h.get("scheme_ru"):
        out.append(f" · схема: {html.escape(h['scheme_ru'])}")
    out.append("</p>")
    if h["aliases"]:
        out.append(f"<p>Другие имена: {html.escape(', '.join(h['aliases']))}</p>")
    if h["parent_path"]:
        out.append("<p>Путь: " + " › ".join(_ref_link(atlas, x) for x in h["parent_path"])
                   + "</p>")  # fmt: skip
    if h["context"]:
        out.append(
            "<p>Контекст: "
            + "; ".join(f"{html.escape(x['kind_ru'])} {_ref_link(atlas, x)}" for x in h["context"])
            + "</p>"
        )
    loc = h.get("location") or {}
    if loc:
        c, r = loc["hex"]
        out.append(f"<p>Опорный гекс: <a href='hex:{c},{r}'>{c}, {r}</a> · x {loc['x_km']} км, "
                   f"y {loc['y_km']} км <span style='color:gray'>({html.escape(loc['crs'])})"
                   "</span></p>")  # fmt: skip
    if h.get("quality"):
        out.append(f"<p style='color:#a60'>Качество: {html.escape(', '.join(h['quality']))}</p>")
    for s in p["sections"]:
        out.append(f"<h3>{html.escape(s['title'])}</h3>")
        if s["id"] == "relations":
            out.append("<ul>")
            for g in s["groups"]:
                items = ", ".join(_ref_link(atlas, x) for x in g["items"][:12])
                more = f" … (+{g['total'] - 12})" if g["total"] > 12 else ""
                out.append(f"<li>{html.escape(g['title'])}: {items}{more}</li>")
            out.append("</ul>")
            continue
        rows = list(s.get("known", [])) + list(s.get("estimated", []))
        if rows:
            out.append("<table cellspacing=0 cellpadding=3>")
            for r in rows:
                note = r.get("note") or ""
                out.append(
                    f"<tr><td>{html.escape(r['label'])}</td><td><b>{html.escape(r['text'])}</b>"
                    f"</td><td style='color:gray'>{html.escape(note)}</td></tr>"
                )
            out.append("</table>")
        charts = s.get("charts") or {}
        for key, vals in charts.items():
            if not vals:
                continue
            title = {"temperature_monthly_c": "Температура по месяцам, °C",
                     "precip_monthly_mm": "Осадки по месяцам, мм",
                     "discharge_monthly_m3s": "Расход по месяцам, м³/с"}.get(key, key)  # fmt: skip
            cells = "".join(f"<td align=right>{_num(float(v)) if v is not None else '—'}</td>"
                            for v in vals)  # fmt: skip
            hdr = "".join(f"<td align=right style='color:gray'>{m}</td>" for m in
                          ("I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X", "XI",
                           "XII"))  # fmt: skip
            out.append(f"<p>{title}</p><table cellpadding=2><tr>{hdr}</tr><tr>{cells}</tr>"
                       "</table>")  # fmt: skip
        links = s.get("links") or []
        if links:
            out.append("<p>" + ", ".join(_ref_link(atlas, x) for x in links[:15]) + "</p>")
        for x in s.get("not_modeled", []):
            out.append(f"<p style='color:gray'>не моделируется: {html.escape(str(x))}</p>")
    return "".join(out)
