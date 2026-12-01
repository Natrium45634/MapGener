"""Dialog «Экспорт для анализа ИИ» (TZ 6.1.4 §2): profile, scope, two eras, maps, folder,
ZIP / seed options and the editable analyst prompt; a preview of files, characters and
pixels; export in the background with progress and cancel; copy the passport or the
prompt; open the folder. The last preset is a user preference, not part of the world."""

from __future__ import annotations

import html
from pathlib import Path

from PySide6.QtCore import Qt, QUrl
from PySide6.QtGui import QDesktopServices, QGuiApplication
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QTextBrowser,
    QVBoxLayout,
)

from ..aiexport import PROMPT_RU, ExportRequest, profiles

PROFILE_RU = {
    "quick": "Быстрый — 2 карты, ≤ 12 тыс. знаков",
    "standard": "Стандартный — 5 карт, ≤ 24 тыс. знаков",
    "regional": "Региональный — область и её связи, ≤ 3 карт",
    "extended": "Расширенный (P1) — выбранные карты, ≤ 8",
}
STAGE_RU = {"hydrography": "гидрография", "atlas": "атлас ландшафтов", "civ": "анализ 6.0.1",
            "objects": "объекты", "resources": "сырьё", "regions": "районы",
            "gateways": "узлы", "maps": "карты", "passport": "паспорт"}  # fmt: skip


def load_preset() -> dict:
    from .. import saved_worlds as sw

    try:
        return dict(sw.load_prefs().get("ai_export", {}))
    except Exception:  # noqa: BLE001
        return {}


def save_preset(d: dict) -> None:
    from .. import saved_worlds as sw

    try:
        prefs = sw.load_prefs()
        prefs["ai_export"] = d
        sw.save_prefs(prefs)
    except Exception:  # noqa: BLE001 - a preference never blocks an export
        pass


class AIExportDialog(QDialog):
    def __init__(self, project, parent=None, selected_hex=None):
        super().__init__(parent)
        self.setWindowTitle("Экспорт для анализа ИИ (6.1.4)")
        self.resize(900, 760)
        self.project = project
        self.selected_hex = selected_hex
        self._worker = None
        self.last = None
        pre = load_preset()
        lay = QVBoxLayout(self)
        form = QFormLayout()
        self.profile = QComboBox()
        for k, t in PROFILE_RU.items():
            self.profile.addItem(t, k)
        self.profile.setCurrentIndex(max(0, self.profile.findData(pre.get("profile", "standard"))))
        form.addRow("Профиль:", self.profile)
        self.scope = QComboBox()
        self._fill_scopes()
        form.addRow("Область:", self.scope)
        from ..civ.profiles import load

        eras = [(p["id"], p["label_ru"]) for p in load("era_profiles")["profiles"]]
        self.era_a, self.era_b = QComboBox(), QComboBox()
        for cb, key, default in ((self.era_a, "era_a", "classical_iron"),
                                 (self.era_b, "era_b", "early_industrial")):  # fmt: skip
            for i, t in eras:
                cb.addItem(t, i)
            cb.setCurrentIndex(max(0, cb.findData(pre.get(key, default))))
        row = QHBoxLayout()
        row.addWidget(QLabel("A:"))
        row.addWidget(self.era_a, 1)
        row.addWidget(QLabel("B:"))
        row.addWidget(self.era_b, 1)
        form.addRow("Эпохи:", row)
        self.maps = QListWidget()
        self.maps.setMaximumHeight(130)
        form.addRow("Карты:", self.maps)
        opts = QHBoxLayout()
        self.zip = QCheckBox("ZIP рядом с папкой")
        self.zip.setChecked(bool(pre.get("zip", False)))
        self.seed = QCheckBox("Указать зерно мира")
        self.seed.setChecked(False)  # never remembered: off by default (privacy)
        self.json = QCheckBox("99_DATA.json (P1)")
        self.compute = QCheckBox("Досчитать анализ 6.0.1 и атлас, если их нет")
        self.compute.setChecked(True)
        for w in (self.zip, self.seed, self.json, self.compute):
            opts.addWidget(w)
        form.addRow("", opts)
        frow = QHBoxLayout()
        self.folder = QLineEdit(pre.get("folder", str(Path.home())))
        pick = QPushButton("…")
        pick.clicked.connect(self._pick)
        frow.addWidget(self.folder, 1)
        frow.addWidget(pick)
        form.addRow("Папка:", frow)
        lay.addLayout(form)
        lay.addWidget(QLabel("Запрос для аналитика (первым в паспорте; можно изменить):"))
        self.prompt = QPlainTextEdit(pre.get("prompt") or PROMPT_RU)
        self.prompt.setMaximumHeight(110)
        lay.addWidget(self.prompt)
        self.preview = QLabel()
        self.preview.setWordWrap(True)
        lay.addWidget(self.preview)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setVisible(False)
        lay.addWidget(self.bar)
        self.out = QTextBrowser()
        lay.addWidget(self.out, 1)
        btns = QHBoxLayout()
        self.go = QPushButton("Экспорт")
        self.go.setDefault(True)
        self.go.clicked.connect(self.start)
        self.cancel_btn = QPushButton("Отмена экспорта")
        self.cancel_btn.setEnabled(False)
        self.cancel_btn.clicked.connect(self.cancel)
        self.copy_md = QPushButton("Копировать паспорт")
        self.copy_md.setEnabled(False)
        self.copy_md.clicked.connect(self._copy_passport)
        self.copy_prompt = QPushButton("Копировать запрос для ИИ")
        self.copy_prompt.clicked.connect(
            lambda: QGuiApplication.clipboard().setText(self.prompt.toPlainText())
        )
        self.open_btn = QPushButton("Открыть папку")
        self.open_btn.setEnabled(False)
        self.open_btn.clicked.connect(self._open)
        close = QPushButton("Закрыть")
        close.clicked.connect(self.reject)
        for b in (self.go, self.cancel_btn, self.copy_md, self.copy_prompt, self.open_btn):
            btns.addWidget(b)
        btns.addStretch(1)
        btns.addWidget(close)
        lay.addLayout(btns)
        self.profile.currentIndexChanged.connect(self._fill_maps)
        self.scope.currentIndexChanged.connect(self._update_preview)
        self._fill_maps()

    # -- choices --
    def _fill_scopes(self):
        self.scope.addItem("Весь мир", None)
        p = self.project
        hist = getattr(p, "hist", None)
        lms = sorted(getattr(hist, "landmasses", []) or [], key=lambda m: -m.get("area_km2", 0))
        from ..names import ru

        for m in lms[:12]:
            self.scope.addItem(
                f"Массив суши: {ru(m.get('name', str(m['id'])))} ({m.get('area_km2', 0):,.0f} км²)"
                .replace(",", " "),
                {"kind": "landmass", "id": int(m["id"]), "name": ru(m.get("name", ""))},
            )  # fmt: skip
        if self.selected_hex is not None:
            from ..landscape import cached_atlas

            at = cached_atlas(p, "actual")
            c, r = self.selected_hex
            h = int(r) * p.layout.width + int(c)
            if at is not None:
                idx = int(at.regions["labels"]["land"][4].ravel()[h])
                if idx >= 0:
                    self.scope.addItem(f"Природный район выделенного гекса ({c}, {r})",
                                       {"kind": "region", "level": 4, "index": idx})  # fmt: skip
            sp = p.layout.spacing_km * 40
            cx, cy = p.layout.centers()
            x, y = float(cx.ravel()[h]), float(cy.ravel()[h])
            box = {"kind": "bbox", "km": [x - sp, y - sp, x + sp, y + sp]}
            self.scope.addItem(f"Окно ±{sp:.0f} км вокруг выделенного гекса", box)

    def _fill_maps(self):
        key = self.profile.currentData()
        prof = profiles()["profiles"][key]
        names = list(prof["maps"]) or ["01_RELIEF.png", "02_NATURE.png", "03_RESOURCES.png",
                                       "04_ANCIENT.png", "05_INDUSTRIAL.png"]  # fmt: skip
        names += [m for m in prof.get("optional_maps", []) if m not in names]
        titles = profiles()["map_titles"]
        self.maps.clear()
        for nm in names:
            it = QListWidgetItem(f"{nm} — {titles.get(nm, '')}")
            it.setData(Qt.ItemDataRole.UserRole, nm)
            it.setFlags(it.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            on = nm in prof["maps"] or (key == "extended" and nm in names[:5])
            it.setCheckState(Qt.CheckState.Checked if on else Qt.CheckState.Unchecked)
            self.maps.addItem(it)
        if key == "regional" and self.scope.currentData() is None and self.scope.count() > 1:
            self.scope.setCurrentIndex(1)
        self._update_preview()

    def chosen_maps(self) -> list:
        out = []
        for i in range(self.maps.count()):
            it = self.maps.item(i)
            if it.checkState() == Qt.CheckState.Checked:
                out.append(it.data(Qt.ItemDataRole.UserRole))
        return out

    def request(self) -> ExportRequest:
        return ExportRequest(
            profile=self.profile.currentData(),
            era_a=self.era_a.currentData(),
            era_b=self.era_b.currentData(),
            scope=self.scope.currentData(),
            maps=self.chosen_maps(),
            include_seed=self.seed.isChecked(),
            include_zip=self.zip.isChecked(),
            include_json=self.json.isChecked(),
            prompt=self.prompt.toPlainText().strip() or None,
            compute_missing=self.compute.isChecked(),
        )

    def _update_preview(self):
        from ..aiexport.maps import make_frame

        key = self.profile.currentData()
        prof = profiles()["profiles"][key]
        b = self.project.geometry.viewport_bounds
        fr = make_frame((b.xmin, b.ymin, b.xmax, b.ymax), prof)
        maps = self.chosen_maps()
        missing = []
        from ..civ import available, cached_analysis

        if cached_analysis(self.project) is None:
            missing.append("анализ 6.0.1 ещё не рассчитан" + (
                " (будет рассчитан перед экспортом)" if available(self.project)[0]
                else " и недоступен: карты эпох будут пропущены"))  # fmt: skip
        if getattr(self.project, "minerals", None) is None:
            missing.append("нет недр 5.5.1")
        self.preview.setText(
            f"Файлы: 00_WORLD.md + {', '.join(maps) or '—'}. Текст: цель "
            f"{prof['text_target_chars']:,} / предел {prof['text_cap_chars']:,} знаков (Unicode). "
            f"Карты (оценка для всего мира): {len(maps)} × {fr.width}×{fr.height} px = "
            f"{len(maps) * fr.width * fr.height / 1e6:.1f} Мп (предел "
            f"{prof['max_total_pixels'] / 1e6:.1f} Мп)."
            + (" Нет данных: " + "; ".join(missing) + "." if missing else "")
        )  # fmt: skip

    def _pick(self):
        f = QFileDialog.getExistingDirectory(self, "Папка для пакета", self.folder.text())
        if f:
            self.folder.setText(f)

    # -- run --
    def start(self):
        if self._worker is not None:
            return
        from ..aiexport import Cancelled, run_export
        from ..pipeline import GenerationCancelled
        from .app import Worker

        req = self.request()
        folder = self.folder.text().strip()
        if not folder:
            return
        save_preset({"profile": req.profile, "era_a": req.era_a, "era_b": req.era_b,
                     "zip": req.include_zip, "folder": folder,
                     "prompt": self.prompt.toPlainText().strip()})  # fmt: skip
        project = self.project

        def job(report):
            w = self._worker
            try:
                return run_export(project, req, folder, report=report,
                                  cancel=lambda: bool(w is not None and w._cancel))  # fmt: skip
            except Cancelled as exc:
                raise GenerationCancelled() from exc

        w = Worker(job, self)
        self._worker = w
        w.progress.connect(self._progress)
        w.succeeded.connect(self._done)
        w.failed.connect(self._failed)
        w.cancelled.connect(self._cancelled)
        self.go.setEnabled(False)
        self.cancel_btn.setEnabled(True)
        self.bar.setVisible(True)
        self.bar.setValue(0)
        self.out.setHtml("<p>Экспорт…</p>")
        w.start()

    def cancel(self):
        if self._worker is not None:
            self._worker.cancel()
            self.out.setHtml("<p>Отмена… (прежний экспорт и папка не меняются)</p>")

    def _progress(self, stage, frac):
        self.bar.setValue(int(1000 * frac))
        self.bar.setFormat(f"{STAGE_RU.get(stage, stage)} — %p%")

    def _finish(self):
        self._worker = None
        self.go.setEnabled(True)
        self.cancel_btn.setEnabled(False)
        self.bar.setVisible(False)

    def _done(self, s):
        self._finish()
        self.last = s
        self.copy_md.setEnabled(True)
        self.open_btn.setEnabled(True)
        rows = "".join(
            f"<li>{html.escape(f)} — {s['bytes'][f] / 1024:,.0f} КиБ</li>".replace(",", " ")
            for f in s["files"]
        )
        warn = "".join(f"<li>{html.escape(w)}</li>" for w in s["warnings"])
        hid = ", ".join(s["hidden_markers"]) or "нет"
        state = "частичный (часть данных отсутствует)" if s["partial"] else "полный профиль"
        self.out.setHtml(
            f"<p><b>Готово:</b> {html.escape(s['folder'])} ({state}).</p><ul>{rows}</ul>"
            f"<p>Паспорт: {s['chars']:,} знаков, {s['utf8_bytes']:,} байт UTF-8; карт "
            f"{s['maps']} по {s['frame'][0]}×{s['frame'][1]} px; всего "
            f"{s['total_bytes'] / 1048576:.1f} МиБ; {s['seconds']:.1f} с.</p>".replace(",", " ")
            + (f"<p>ZIP: {html.escape(s['zip'])}</p>" if s.get("zip") else "")
            + f"<p>Метки, не уместившиеся на картах: {html.escape(hid)} (они есть в таблицах).</p>"
            + (f"<p>Предупреждения:</p><ul>{warn}</ul>" if warn else "")
            + "<p>Прикрепите в чат 00_WORLD.md и PNG по отдельности; ZIP — только для "
            "пересылки (не каждый чат распакует архив).</p>"
        )  # fmt: skip

    def _failed(self, msg):
        self._finish()
        first = msg.split("\n\n")[0]
        self.out.setHtml(f"<p><b>Экспорт не выполнен:</b> {html.escape(first)}</p>"
                         "<p>Папка не изменена.</p>")  # fmt: skip

    def _cancelled(self):
        self._finish()
        self.out.setHtml("<p>Экспорт отменён; временные файлы удалены, папка не изменена.</p>")

    def _copy_passport(self):
        if self.last:
            QGuiApplication.clipboard().setText(self.last["passport"])

    def _open(self):
        if self.last:
            QDesktopServices.openUrl(QUrl.fromLocalFile(self.last["folder"]))

    def closeEvent(self, ev):  # noqa: N802 - Qt API
        if self._worker is not None:
            self._worker.cancel()
            self._worker.wait(10000)
        super().closeEvent(ev)
