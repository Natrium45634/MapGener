"""«Цивилизационный потенциал» (TZ 6.0.1 §§15, 27): scenario controls, river systems and
passports, geostrategic features with temporary exclusion, route A->B against land-only,
origin screen and export. Every value comes from the cached headless analysis; the
dialog never changes the natural world. Heavy steps run in a background worker."""

from __future__ import annotations

import html

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QTextBrowser,
    QVBoxLayout,
    QWidget,
)

from ..civ import settings
from ..civ.profiles import load
from ..civ.rivers import INDEX_RU, ROLE_RU

NOTE = (
    "<p style='color:#a05000'><b>Аналитический сценарий — цивилизации не созданы.</b> "
    "Баллы — «из 100», не вероятность; неизвестное показано интервалом.</p>"
)


PARTIAL_RU = "неполный (у края окна): без мирового ранга"


def _f(v, fmt="{:,.0f}"):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "нет данных"
    return fmt.format(v).replace(",", " ")


class CivDialog(QDialog):
    settingsChanged = Signal()

    def __init__(self, project, analysis, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Цивилизационный потенциал (6.0.1) — аналитический сценарий")
        self.resize(1180, 760)
        self.project, self.ana = project, analysis
        self._worker = None
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.era = QComboBox()
        for p in load("era_profiles")["profiles"]:
            self.era.addItem(p["label_ru"], p["id"])
        self.live = QComboBox()
        for p in load("livelihood_profiles")["profiles"]:
            self.live.addItem(p["label_ru"], p["id"])
        self.vessel = QComboBox()
        self.vessel.addItem("судно эпохи", None)
        for v in load("river_navigation_profiles")["vessels"]:
            self.vessel.addItem(v["id"], v["id"])
        self.month = QSpinBox()
        self.month.setRange(1, 12)
        self.strict = QCheckBox("строгий граф (условное закрыто)")
        s = settings(project)
        self.era.setCurrentIndex(max(0, self.era.findData(s["era"])))
        self.live.setCurrentIndex(max(0, self.live.findData(s["livelihood"])))
        self.vessel.setCurrentIndex(max(0, self.vessel.findData(s["vessel"])))
        self.month.setValue(int(s["month"]) + 1)
        self.strict.setChecked(bool(s["strict"]))
        apply_btn = QPushButton("Применить к картам")
        apply_btn.clicked.connect(self._apply)
        for w_, t in (
            (self.era, "Эпоха:"),
            (self.live, "Уклад:"),
            (self.vessel, "Судно:"),
            (self.month, "Месяц:"),
        ):
            top.addWidget(QLabel(t))
            top.addWidget(w_)
        top.addWidget(self.strict)
        top.addWidget(apply_btn)
        lay.addLayout(top)
        self.tabs = QTabWidget()
        lay.addWidget(self.tabs, 1)
        self._build_rivers()
        self._build_strategy()
        self._build_route()
        self._build_origin()
        self._build_export()
        self.status = QLabel("")
        lay.addWidget(self.status)
        self._refresh_all()

    # -- helpers ------------------------------------------------------------------------------
    def _state(self):
        return {
            "era": self.era.currentData(),
            "livelihood": self.live.currentData(),
            "vessel": self.vessel.currentData(),
            "month": self.month.value() - 1,
            "strict": self.strict.isChecked(),
        }

    def _apply(self):
        settings(self.project).update(self._state())
        self.settingsChanged.emit()
        self._refresh_all()

    def _run(self, job, done, label):
        from .app import Worker

        if self._worker is not None:
            return
        self.status.setText(f"Расчёт: {label}…")
        w = Worker(lambda report: job(), self)
        self._worker = w

        def ok(res):
            self._worker = None
            self.status.setText("")
            done(res)

        def bad(msg):
            self._worker = None
            self.status.setText("Ошибка: " + msg.splitlines()[0])

        w.succeeded.connect(ok)
        w.failed.connect(bad)
        w.start()

    def _refresh_all(self):
        st = self._state()
        ana = self.ana

        def job():
            return {
                "rivers": ana.rivers(
                    st["era"], vessel=st["vessel"], month=st["month"], strict=st["strict"]
                ),
                "strategy": ana.strategy(st["era"], month=st["month"]),
            }

        self._run(job, self._fill, "реки и геостратегия")

    def _fill(self, res):
        self._riv = res["rivers"]
        self._str = res["strategy"]
        self._fill_rivers()
        self._fill_strategy()

    # -- rivers -----------------------------------------------------------------------------------
    def _build_rivers(self):
        w = QWidget()
        v = QVBoxLayout(w)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.rtab = QTableWidget(0, 6)
        self.rtab.setHorizontalHeaderLabels(
            [
                "Система (главная река)",
                "Q устья, м³/с",
                "Судох., км",
                "Выход к морю",
                "Открыто (доля)",
                "Роли",
            ]
        )
        self.rtab.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.rtab.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.rtab.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.rtab.itemSelectionChanged.connect(self._show_river)
        self.rtext = QTextBrowser()
        split.addWidget(self.rtab)
        split.addWidget(self.rtext)
        split.setSizes([620, 520])
        v.addWidget(split)
        self.tabs.addTab(w, "Реки и бассейны")

    def _river_name(self, s):
        hg = self.ana.ctx.hg
        tr = s.get("trunk_river")
        if tr is None:
            return f"система {s['system_id']}"
        r = hg.rivers[tr]
        name = (
            hg.overrides.get(r["key"], r.get("name")) if hasattr(hg, "overrides") else r.get("name")
        )
        return f"{name or 'без имени'} (система {s['system_id']})"

    def _fill_rivers(self):
        rows = sorted(self._riv["systems"], key=lambda s: -s["outlet_q_m3s"])[:400]
        self._rrows = rows
        self.rtab.setRowCount(len(rows))
        for i, s in enumerate(rows):
            vals = [
                self._river_name(s),
                _f(s["outlet_q_m3s"]),
                _f(s["navigable_km"]),
                "да" if s["sea_access"] else "нет",
                f"{s['open_fraction']:.2f}",
                ", ".join(ROLE_RU.get(r, r) for r in s["roles"]),
            ]
            for j, val in enumerate(vals):
                self.rtab.setItem(i, j, QTableWidgetItem(val))
        lon = self._riv["longitudinal"]
        self.rtext.setHtml(
            NOTE + f"<p>Судно <b>{self._riv['vessel']}</b>, месяц {self._riv['month'] + 1}: "
            f"уникальная судоходная длина {_f(lon['unique_navigable_km'])} км, изолированных "
            f"участков {lon['isolated_components']}; береговых узлов-кандидатов "
            f"{len(self._riv['interfaces'])}, волоков-кандидатов {len(self._riv['portages'])}.</p>"
            "<p>Гидравлика — прокси: ширина W(Q) владельца, глубина по Маннингу на интервале "
            "уклонов; порогов и фарватера в данных нет.</p>"
        )

    def _show_river(self):
        rows = sorted({i.row() for i in self.rtab.selectedItems()})
        if not rows:
            return
        s = self._rrows[rows[0]]
        idx = "".join(
            f"<tr><td>{INDEX_RU[k]}</td><td><b>{'нет данных' if v is None else f'{v:.0f}'}</b>"
            "</td></tr>"
            for k, v in s["indices"].items()
        )
        c = s["composite"]
        comp = (
            f"{c['base']:.0f}"
            if c["base"] is not None
            else f"{c['lower']:.0f}–{c['upper']:.0f} (покрытие {c['coverage']:.2f})"
        )
        tb = (
            "нет данных"
            if s["transverse_barrier"] is None
            else f"{s['transverse_barrier']:.0f} % длины без брода"
        )
        self.rtext.setHtml(
            NOTE + f"<h3>{html.escape(self._river_name(s))}</h3>"
            f"<p>Тип стока: {s['terminal']};"
            f" {PARTIAL_RU if s['partial'] else 'бассейн целиком в окне'}</p>"
            "<table><tr><td>Q устья</td><td>"
            f"<b>{_f(s['outlet_q_m3s'])} м³/с</b> (не суммируется по руслу)</td></tr>"
            "<tr><td>сеть / судоходно</td><td>"
            f"<b>{_f(s['network_km'])} / {_f(s['navigable_km'])} км</b></td></tr>"
            f"<tr><td>долины (пойма)</td><td><b>{_f(s['valley_km2'])} км²</b></td></tr>"
            f"<tr><td>пашня (индекс &gt; 0,3)</td><td><b>{_f(s['crop_suitable_km2'])} км²</b>"
            "</td></tr>"
            "<tr><td>гидроэнергия (гарант.)</td><td>"
            f"<b>{_f(s['hydro_firm_w'] / 1e6, '{:,.1f}')} МВт</b></td></tr>"
            "<tr><td>поперечная преграда</td><td>"
            f"<b>{tb}</b> (отдельная отрицательная ось)</td></tr></table>"
            f"<h4>Независимые оси (баллы из 100)</h4><table>{idx}</table>"
            f"<p>Сводный речной индекс эпохи: <b>{comp}</b> — только для сравнения рек,"
            " не входит в балл эпохи повторно.</p>"
            f"<p>Роли: {', '.join(ROLE_RU.get(r, r) for r in s['roles']) or '—'}</p>"
        )

    # -- strategy ----------------------------------------------------------------------------------
    def _build_strategy(self):
        w = QWidget()
        v = QVBoxLayout(w)
        self.stab = QTableWidget(0, 7)
        self.stab.setHorizontalHeaderLabels(
            [
                "Узел",
                "Тип",
                "B (использование)",
                "D (разрыв)",
                "R (обход)",
                "Критичность",
                "Обход, ч (медиана)",
            ]
        )
        self.stab.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.stab.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.stab.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        v.addWidget(self.stab, 1)
        self.stext = QTextBrowser()
        v.addWidget(self.stext, 1)
        self.tabs.addTab(w, "Геостратегия")

    def _fill_strategy(self):
        kinds = {
            "strait": "пролив",
            "isthmus": "перешеек",
            "pass": "перевал",
            "river_reach": "участок реки",
        }
        feats = self._str["criticality"]["features"]
        self.stab.setRowCount(len(feats))
        for i, f in enumerate(feats):
            vals = [
                f["feature_id"],
                kinds.get(f["kind"], f["kind"]),
                f"{f['B']:.3f}",
                f"{f['D']:.3f}",
                f"{f['R']:.3f}",
                f"{f['criticality']:.3f}",
                f"{f['detour_h_median']:.1f}",
            ]
            for j, val in enumerate(vals):
                self.stab.setItem(i, j, QTableWidgetItem(val))
        c = self._str["criticality"]
        regs = self._str["regions"]
        cats = {}
        for r in regs:
            for k in r["categories"]:
                cats[k] = cats.get(k, 0) + 1
        self.stext.setHtml(
            NOTE + f"<p>Опорных точек (не городов): {c['anchors']}; связанных пар OD "
            f"{c['pairs_reachable']} из {c['pairs_total']}. {html.escape(c['method'])}. "
            f"{html.escape(self._str['criticality'].get('scope', ''))}.</p>"
            f"<p>Районы возможностей (по 24 первым точкам, категории не исключают друг друга): "
            f"{', '.join(f'{k}: {v}' for k, v in sorted(cats.items())) or '—'}.</p>"
            "<p>Исключение узла — во вкладке «Маршрут»: укажите узел, маршрут пересчитается "
            "без него (сам мир не меняется).</p>"
        )

    # -- route -------------------------------------------------------------------------------------
    def _build_route(self):
        w = QWidget()
        v = QVBoxLayout(w)
        row = QHBoxLayout()
        self.a = QLineEdit()
        self.a.setPlaceholderText("A: столбец,строка")
        self.b = QLineEdit()
        self.b.setPlaceholderText("B: столбец,строка")
        self.obj = QComboBox()
        self.obj.addItem("время, ч", "time")
        self.obj.addItem("усилие на тонну груза", "effort")
        self.excl = QLineEdit()
        self.excl.setPlaceholderText("исключить узел (ID из «Геостратегии»), необязательно")
        go = QPushButton("Построить")
        go.clicked.connect(self._route)
        for x in (self.a, self.b, self.obj, self.excl, go):
            row.addWidget(x)
        v.addLayout(row)
        self.rout = QTextBrowser()
        v.addWidget(self.rout, 1)
        self.tabs.addTab(w, "Маршрут A→B")

    def _hex_of(self, txt):
        c, r = (int(t) for t in txt.replace(";", ",").split(",")[:2])
        return r * self.project.layout.width + c

    def _route(self):
        try:
            a, b = self._hex_of(self.a.text()), self._hex_of(self.b.text())
        except ValueError:
            self.rout.setHtml(
                "<p>Введите A и B как «столбец,строка» (их можно скопировать в панели гекса).</p>"
            )
            return
        st = self._state()
        ex = []
        fid = self.excl.text().strip()
        if fid:
            for f in self._str["features"]:
                if f["id"] == fid:
                    ex = f["hexes"].tolist()
        ana = self.ana
        obj = self.obj.currentData()

        def job():
            base = ana.route(a, b, st["era"], st["month"], obj, vessel=st["vessel"])
            alt = (
                ana.route(a, b, st["era"], st["month"], obj, exclude_hexes=ex, vessel=st["vessel"])
                if ex
                else None
            )
            return base, alt

        self._run(job, lambda res: self._show_route(*res, fid), "маршрут")

    def _show_route(self, base, alt, fid):
        unit = "ч" if base["objective"] == "time" else "ед. усилия/т"

        def block(r, title):
            if r["cost"] is None:
                return (
                    f"<h4>{title}</h4><p>Пути нет: {html.escape(r.get('blocked_reason', ''))}</p>"
                )
            legs = " → ".join(f"{lg['kind_ru']} ({lg['nodes']})" for lg in r["legs"][:20])
            cmp_ = r["comparison"]
            cmp_t = (
                "новый доступ (по суше пути нет)"
                if cmp_["status"] == "new_access"
                else f"экономия {100 * cmp_['saving']:.0f} % против пути только по суше"
                if cmp_["status"] == "ok"
                else cmp_["status"]
            )
            land = (
                "нет пути" if r["cost_land_only"] is None else f"{r['cost_land_only']:.1f} {unit}"
            )
            return (
                f"<h4>{title}</h4><p>Стоимость: <b>{r['cost']:.1f} {unit}</b>;"
                f" только суша: {land}; {cmp_t}; "
                f"пересадок: {r['transfers']}</p><p>Участки: {legs}</p>"
            )

        html_ = NOTE + block(base, "Базовый граф эпохи")
        if alt is not None:
            html_ += block(alt, f"Сценарий: узел {html.escape(fid)} исключён")
        html_ += (
            "<p>Граф месяца: все участки должны быть открыты в этот месяц; "
            "это не расписание рейса.</p>"
        )
        self.rout.setHtml(html_)

    # -- origin ------------------------------------------------------------------------------------
    def _build_origin(self):
        w = QWidget()
        v = QVBoxLayout(w)
        t = QTextBrowser()
        o = self.ana.base["origin"]
        rows = "".join(
            f"<tr><td>{c['region_id']}</td><td>{_f(c['area_km2'])} км²</td>"
            f"<td>{c['habitat_score']:.0f}</td>"
            f"<td>{c['score_interval'][0]:.0f}–{c['score_interval'][1]:.0f}</td>"
            f"<td>{c['limiting']}</td></tr>"
            for c in o["candidates"][:40]
        )
        t.setHtml(
            NOTE + f"<h3>Экран среды: {html.escape(o['note'])}</h3>"
            f"<p>Режим: {o['mode']}; предковая линия: {o['lineage_status']};"
            f" {html.escape(o['history'])}.</p>"
            "<p>Вероятностная масса не выдаётся без явно заданной предковой линии.</p>"
            "<table><tr><th>ID</th><th>Площадь</th><th>Экран</th><th>Интервал</th>"
            "<th>Ограничивает</th></tr>"
            f"{rows}</table>"
        )
        v.addWidget(t)
        self.tabs.addTab(w, "Колыбель (экран среды)")

    # -- export ------------------------------------------------------------------------------------
    def _build_export(self):
        w = QWidget()
        v = QVBoxLayout(w)
        b = QPushButton("Экспорт анализа (JSON, CSV, GeoJSON в координатах мира)…")
        b.clicked.connect(self._export)
        v.addWidget(b)
        ai = QPushButton("🤖 Экспорт для анализа ИИ (паспорт + карты)…")
        ai.clicked.connect(self._ai_export)
        v.addWidget(ai)
        self.eout = QTextBrowser()
        v.addWidget(self.eout, 1)
        self.tabs.addTab(w, "Экспорт")

    def _ai_export(self):
        from .ai_export_dialog import AIExportDialog

        era = self.era.currentData()
        dlg = AIExportDialog(self.project, self)
        if era and era != dlg.era_a.currentData():
            dlg.era_a.setCurrentIndex(max(0, dlg.era_a.findData(era)))
        dlg.show()
        self._ai_dialog = dlg

    def _export(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта анализа")
        if not folder:
            return
        from ..civ.export import export

        st = self._state()
        ana, project = self.ana, self.project
        self._run(
            lambda: export(project, ana, folder, st["era"], st["month"], st["vessel"]),
            lambda files: self.eout.setHtml(
                "<p>Сохранено:</p><ul>"
                + "".join(f"<li>{html.escape(str(f))}</li>" for f in files)
                + "</ul>"
            ),
            "экспорт",
        )
