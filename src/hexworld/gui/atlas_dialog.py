"""«Атлас ландшафтов»: natural regions L1-L5, their passports, comparison, export (6.1).

Everything shown is read from the cached atlas; the dialog never changes the world. The
values are the same as in the headless API (passport / export)."""

from __future__ import annotations

import json

import numpy as np
from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QComboBox,
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QTextBrowser,
    QVBoxLayout,
)

from ..landscape.atlas import TOKEN_RU
from ..landscape.passport import LEVEL_RU, region_passport, region_title


def _ru(axis, k):
    if k in ("unknown", None):
        return "нет данных"
    if k == "not_applicable":
        return "не применимо"
    return TOKEN_RU.get(axis, {}).get(k, k)


REALM_RU = {"land": "суша", "inland_water": "внутренние воды", "marine": "море"}


def _n(v, fmt="{:,.0f}", unit=""):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "нет данных"
    return (fmt.format(v) + (f" {unit}" if unit else "")).replace(",", " ")


def passport_html(p: dict) -> str:
    idn = p["identification"]
    rows = [
        ("площадь", _n(idn["area_km2"], unit="км²")),
        (
            "суша / внутренние воды / море",
            f"{_n(idn['land_km2'])} / {_n(idn['inland_water_km2'])} / {_n(idn['sea_km2'])} км²",
        ),
        ("нет данных", _n(idn["unknown_km2"], unit="км²")),
        (
            "ведущий тип",
            f"{idn['dominant_label']} ({100 * (idn['dominant_share'] or 0):.0f} %)"
            + (", мозаика" if idn["mosaic"] else ""),
        ),
        ("гексов", str(idn["hexes"])),
        (
            "уровень / родитель",
            f"L{idn['level']} {LEVEL_RU.get(idn['level'], '')} / {idn['parent'] or '—'}",
        ),
        ("граница по сторонам гексов", _n(p["geometry"]["boundary_km"], unit="км")),
        ("у края карты", "да (обрезан)" if p["geometry"]["clipped"] else "нет"),
    ]
    rel = p["relief"]
    zq = rel["z_quantiles_m"]
    rows += [
        ("высоты 5 / 50 / 95 %", f"{_n(zq.get(0.05))} / {_n(zq.get(0.5))} / {_n(zq.get(0.95))} м"),
        ("перепад на 100 км", _n(rel["meso_relief_m"], unit="м")),
        (
            "пологие склоны (&lt; 5°)",
            _n(100 * rel["gentle_share"], unit="%")
            if rel["gentle_share"] is not None
            else "нет данных",
        ),
    ]
    cl = p["climate"]
    rows += [
        ("температура года", _n(cl["t_annual_c"], "{:,.1f}", "°C")),
        ("осадки года", _n(cl["p_annual_mm"], unit="мм")),
        ("P / PET", _n(cl["aridity_p_over_pet"], "{:,.2f}")),
    ]
    hy = p["hydrology"]
    if "channel_length_km" in hy:
        rows.append(("длина русел", _n(hy["channel_length_km"], unit="км")))
        outs = ", ".join(
            f"{o['river'] or 'без имени'} {_n(o['q_m3s'], '{:,.0f}')} м³/с"
            for o in hy["outflows_m3s"][:3]
        )
        rows.append(("вытекают (не суммируются)", outs or "—"))
    eco = p["ecology"]
    cov = ", ".join(f"{_ru('cover', k)} {100 * v:.0f} %" for k, v in list(eco["cover"].items())[:4])
    rows.append(("покров", cov or "—"))
    rows.append(
        (
            "биомасса факт / потенциал",
            f"{_n(eco['biomass_actual_kg_c_m2'], '{:,.1f}')} / "
            f"{_n(eco['biomass_potential_kg_c_m2'], '{:,.1f}')} кгC/м²",
        )
    )
    gen = ", ".join(
        f"{_ru('genesis', k)} {100 * v:.0f} %" for k, v in list(p["geology"]["genesis"].items())[:3]
    )
    rows.append(("происхождение", gen or "—"))
    coast = ", ".join(
        f"{k} {_n(v)} км" for k, v in list(p["coast"]["length_km_by_type"].items())[:4]
    )
    if coast:
        rows.append(("берега", coast))
    integ = p["integral"]
    rows.append(
        (
            "типов / exp(H) / Симпсон",
            f"{integ['types']} / {_n(integ.get('effective_types'), '{:,.2f}')} / "
            f"{_n(integ.get('simpson'), '{:,.2f}')}",
        )
    )
    if p["resources"]["bodies"]:
        rows.append(("рудные тела (ID)", ", ".join(map(str, p["resources"]["bodies"][:6]))))
    body = "".join(f"<tr><td>{a}</td><td><b>{b}</b></td></tr>" for a, b in rows)
    cls = "".join(f"<li>{c['label']} — {100 * c['share']:.0f} %</li>" for c in integ["classes"])
    return (
        f"<h3>{idn['title']}</h3><p>{p['summary']}</p><table>{body}</table>"
        f"<h4>Состав</h4><ul>{cls}</ul>"
        "<p style='color:gray'>границы по сторонам гексов; внутри гекса показан состав, не "
        "положение; районы аналитические, не административные</p>"
    )


class AtlasDialog(QDialog):
    regionChosen = Signal(int, int)  # level, record index

    def __init__(self, project, atlas, hydrography=None, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Атлас ландшафтов и природных районов")
        self.resize(1100, 700)
        self.project, self.atlas, self.hg = project, atlas, hydrography
        lay = QVBoxLayout(self)
        top = QHBoxLayout()
        self.level = QComboBox()
        for lv in (5, 4, 3, 2, 1):
            self.level.addItem(f"L{lv}: {LEVEL_RU[lv]}", lv)
        self.level.setCurrentIndex(2)
        self.level.currentIndexChanged.connect(self._fill)
        self.realm = QComboBox()
        for k, t in REALM_RU.items():
            self.realm.addItem(t, k)
        self.realm.currentIndexChanged.connect(self._fill)
        self.search = QLineEdit()
        self.search.setPlaceholderText("поиск по типу…")
        self.search.textChanged.connect(self._fill)
        top.addWidget(QLabel("Уровень:"))
        top.addWidget(self.level)
        top.addWidget(self.realm)
        top.addWidget(self.search, 1)
        self.compare_btn = QPushButton("Сравнить два выбранных")
        self.compare_btn.clicked.connect(self._compare)
        self.export_btn = QPushButton("Экспорт атласа…")
        self.export_btn.clicked.connect(self._export)
        top.addWidget(self.compare_btn)
        top.addWidget(self.export_btn)
        lay.addLayout(top)
        split = QSplitter(Qt.Orientation.Horizontal)
        self.table = QTableWidget(0, 4)
        self.table.setHorizontalHeaderLabels(["Район", "Площадь, км²", "Гексов", "Неоднородность"])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.table.itemSelectionChanged.connect(self._show)
        self.table.cellDoubleClicked.connect(self._on_double)
        split.addWidget(self.table)
        self.text = QTextBrowser()
        split.addWidget(self.text)
        split.setSizes([450, 650])
        lay.addWidget(split, 1)
        self._fill()

    def _records(self):
        lv = self.level.currentData()
        realm = self.realm.currentData()
        recs = self.atlas.regions["levels"][lv]["records"]
        return lv, [(i, r) for i, r in enumerate(recs) if r["realm"] == realm]

    def _fill(self, *_a):
        lv, rows = self._records()
        q = self.search.text().strip().lower()
        self.table.setSortingEnabled(False)
        self.table.setRowCount(0)
        rows.sort(key=lambda t: -t[1]["area_km2"])
        for i, r in rows[:3000]:
            title = region_title(self.atlas, r)
            if q and q not in title.lower():
                continue
            k = self.table.rowCount()
            self.table.insertRow(k)
            it = QTableWidgetItem(title)
            it.setData(Qt.ItemDataRole.UserRole, i)
            self.table.setItem(k, 0, it)
            for j, v in ((1, r["area_km2"]), (2, r["n_hex"]), (3, r["dispersion"])):
                c = QTableWidgetItem()
                c.setData(Qt.ItemDataRole.DisplayRole, round(float(v), 3) if j == 3 else int(v))
                self.table.setItem(k, j, c)
        self.table.setSortingEnabled(True)
        self.table.sortItems(1, Qt.SortOrder.DescendingOrder)  # largest first

    def _selected(self):
        rows = sorted({i.row() for i in self.table.selectedItems()})
        return [int(self.table.item(r, 0).data(Qt.ItemDataRole.UserRole)) for r in rows]

    def _show(self):
        sel = self._selected()
        if not sel:
            return
        p = region_passport(
            self.project, self.atlas, self.level.currentData(), sel[0], hydrography=self.hg
        )
        self.text.setHtml(passport_html(p))

    def _on_double(self, row: int, _col: int):
        i = int(self.table.item(row, 0).data(Qt.ItemDataRole.UserRole))
        self.regionChosen.emit(int(self.level.currentData()), i)

    def _compare(self):
        sel = self._selected()[:2]
        if len(sel) < 2:
            self.text.setHtml("<p>Выделите две строки (Ctrl+щелчок).</p>")
            return
        lv = self.level.currentData()
        ps = [region_passport(self.project, self.atlas, lv, i, hydrography=self.hg) for i in sel]

        def row(label, f):
            return (
                f"<tr><td>{label}</td>" + "".join(f"<td><b>{f(p)}</b></td>" for p in ps) + "</tr>"
            )

        html = "<h3>Сравнение районов (на единицу площади)</h3><table>"
        html += "<tr><td></td>" + "".join(f"<td>{p['identification']['title']}</td>" for p in ps)
        html += row("площадь, км²", lambda p: _n(p["identification"]["area_km2"]))
        html += row("ведущий тип", lambda p: p["identification"]["dominant_label"])
        html += row(
            "доля ведущего", lambda p: f"{100 * (p['identification']['dominant_share'] or 0):.0f} %"
        )
        html += row("перепад на 100 км, м", lambda p: _n(p["relief"]["meso_relief_m"]))
        html += row("температура, °C", lambda p: _n(p["climate"]["t_annual_c"], "{:,.1f}"))
        html += row("осадки, мм", lambda p: _n(p["climate"]["p_annual_mm"]))
        html += row(
            "густота русел, км/км²",
            lambda p: _n(p["hydrology"].get("river_density_km_per_km2"), "{:,.4f}"),
        )
        html += row("exp(H)", lambda p: _n(p["integral"].get("effective_types"), "{:,.2f}"))
        html += row(
            "нет данных, %",
            lambda p: _n(
                100
                * p["identification"]["unknown_km2"]
                / max(p["identification"]["area_km2"], 1e-9),
                "{:,.1f}",
            ),
        )
        html += "</table>"
        self.text.setHtml(html)

    def _export(self):
        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта атласа")
        if not folder:
            return
        from ..landscape.export import export

        files = export(self.project, self.atlas, folder)
        sel = self._selected()
        if sel:
            p = region_passport(
                self.project, self.atlas, self.level.currentData(), sel[0], hydrography=self.hg
            )
            from pathlib import Path

            out = Path(folder) / "landscape_passport.json"
            out.write_text(json.dumps(p, ensure_ascii=False, default=str), encoding="utf-8")
            files.append(out)
        self.text.setHtml(
            "<p>Сохранено:</p><ul>" + "".join(f"<li>{f}</li>" for f in files) + "</ul>"
        )
