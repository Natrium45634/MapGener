"""PySide6 viewer: one map, tabs for geographic views. The core never imports this module.

Tabs come from :mod:`hexworld.views`; a new generation stage only registers its
view there. Switching a tab changes the presentation only.
"""

from __future__ import annotations

import os
import sys
import traceback
from dataclasses import replace
from pathlib import Path

import numpy as np
from PySide6.QtCore import Qt, QThread, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QComboBox,
    QDockWidget,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QInputDialog,
    QLabel,
    QLineEdit,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressBar,
    QProgressDialog,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QSpinBox,
    QTabBar,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from .. import render, views
from ..api import stage_depth
from ..config import (
    CLIMATE_PROFILES,
    CONTINENT_PROFILES,
    HISTORY_PROFILES,
    MODES,
    PRESETS,
    PROFILES,
    ROUTING_MODES,
    SEA_MODES,
    ClimateParams,
    Config,
    ContinentParams,
    SeaParams,
)
from ..io import load_project, save_project
from ..pipeline import GenerationCancelled, generate
from ..project import Project
from ..settings_schema import LATITUDE_LAYOUT_TITLES
from ..version import GENERATOR_VERSION, PRODUCT_VERSION
from .hex_panel import HexInfoPanel
from .map_view import MapView
from .river_panel import CatalogDialog, ProfileDialog, RiverPanel

STAGE_TITLES = {
    "plates": "плиты",
    "crust": "кора",
    "motion": "движение",
    "raster": "выборка на гексы",
    "boundary_edges": "границы",
    "tectonic_fields": "диагностические поля",
    "assemble": "сборка",
    "world_tectonics": "мировой каркас границ",
    "continental_blocks": "континентальные блоки",
    "macro_elevation": "макрорельеф",
    "v2_raster": "выборка v2 на гексы",
    "sea_level_landmasses": "уровень моря и суша",
    "geo_history": "геологическая история",
    "mountain_plan": "план горных систем",
    "v3_raster": "итоговый рельеф на гексах",
    "v3_sea": "суша итоговой эпохи",
    "v4_climate": "климат мира и приток извне",
    "v4_evolution": "климат ↔ сток ↔ эрозия",
    "v4_network": "реки, озёра, бассейны",
    "v4_assemble": "слои v4",
    "validate": "проверка",
    "done": "готово",
}
SEA_MODE_TITLES = {
    "target_land_fraction": "доля суши (target_land_fraction)",
    "fixed_sea_level_m": "уровень моря (fixed_sea_level_m)",
}


def release_reuse_cache(project) -> None:
    """Drop the intermediate arrays a project keeps only to speed up a regeneration of the
    same world; the project itself stays complete and displayable."""
    import gc

    cache = getattr(project, "cache", None)
    if isinstance(cache, dict):
        cache.clear()
    gc.collect()


def _with_names(project):
    """Geographic names chosen in the world settings (Toponymy 2.0/2.1; legacy: none).

    Runs in the worker thread after the physical world; a failure keeps the legacy names
    and is reported in the status bar."""
    from ..toponymy.v2.api import apply_world_naming

    project._naming_status = apply_world_naming(project)
    return project


class Worker(QThread):
    progress = Signal(str, float)
    succeeded = Signal(object)
    failed = Signal(str)
    cancelled = Signal()

    def __init__(self, job, parent=None):
        super().__init__(parent)
        self._job = job
        self._cancel = False

    def cancel(self):
        self._cancel = True

    def _report(self, stage: str, fraction: float):
        if self._cancel:
            raise GenerationCancelled()
        self.progress.emit(stage, fraction)

    def run(self):
        try:
            self.succeeded.emit(self._job(self._report))
        except GenerationCancelled:
            self.cancelled.emit()
        except Exception as exc:  # shown to the user, never swallowed
            self.failed.emit(f"{exc}\n\n{traceback.format_exc()}")


class _GenLogJob(QThread):
    """Writes the generation log off the GUI thread (a few seconds on a large world)."""

    written = Signal(str, str)

    def __init__(self, project, folder, recorder, through, parent=None):
        super().__init__(parent)
        self._args = (project, folder, recorder, through)

    def run(self):
        from ..genlog import write_log

        project, folder, recorder, through = self._args
        self._args = None
        try:
            md, _js = write_log(project, folder, recorder, through)
            self.written.emit(str(md), "")
        except Exception as exc:  # noqa: BLE001 - reported in the status bar
            self.written.emit("", repr(exc)[:300])


class _WarmJob(QThread):
    """Builds the derived read-only caches of a new world off the GUI thread (TZ 6.1.5:
    the sub-biome catalogue and the river network), so the first click on a large map
    does not wait for them. A click that comes first builds them itself (same result)."""

    def __init__(self, project, parent=None):
        super().__init__(parent)
        self._project = project

    def run(self):
        project, self._project = self._project, None
        try:
            if getattr(project, "biomes", None) is not None:
                from ..subbiomes.catalog import build

                build(project)
            if getattr(project, "hydro", None) is not None:
                from ..hydrography import get_hydrography

                get_hydrography(project)
                # GM-09: the region path of the base panel is ready right after loading
                from ..geomorphology import ensure_full

                ensure_full(project)
        except Exception:  # noqa: BLE001 - a warm-up never fails the app; the click retries
            pass


def _season_name(code) -> str:
    names = ("декабрь–февраль", "март–май", "июнь–август", "сентябрь–ноябрь")
    try:
        return names[int(code)]
    except (TypeError, ValueError, IndexError):
        return "нет стока"


class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle(f"HexWorld {PRODUCT_VERSION}")
        self.resize(1480, 920)
        self.project: Project | None = None
        self._worker: Worker | None = None
        #: Remembered mode and overlays of every view (display state only).
        self._view_state = {
            spec.id: (spec.default_mode(), set(spec.default_overlays()))
            for spec in views.VIEWS.values()
        }
        self._view_ids: list[str] = []

        self.view = MapView()
        self.view.hexHovered.connect(self._on_hover)
        self.view.hexClicked.connect(self._on_hex_clicked)
        self.view.sectionDrawn.connect(self._on_section)

        # -- tabs + per-view controls above the map ---------------------------
        self.tabs = QTabBar()
        self.tabs.setExpanding(False)
        self._rebuild_tabs()
        self.tabs.currentChanged.connect(self._on_tab_changed)
        self.mode_box = QComboBox()
        self.mode_box.currentIndexChanged.connect(self._on_mode_changed)
        # month of the views that show one month (v4.5): a display choice only
        self.month_box = QComboBox()
        for k, name in enumerate(
            ("январь", "февраль", "март", "апрель", "май", "июнь", "июль", "август",
             "сентябрь", "октябрь", "ноябрь", "декабрь")
        ):  # fmt: skip
            self.month_box.addItem(name, k)
        self.month_box.setCurrentIndex(6)
        self.month_box.setVisible(False)
        self.month_box.currentIndexChanged.connect(lambda _i: self._apply_view())
        self.overlay_row = QHBoxLayout()
        self.note = QLabel()
        self.note.setStyleSheet("font-weight: bold;")
        self.v2_button = QPushButton("Сгенерировать материки и высоты (v2.0)")
        self.v2_button.clicked.connect(self.start_generation)
        self.v2_button.setVisible(False)
        controls = QHBoxLayout()
        controls.addWidget(QLabel("Режим:"))
        controls.addWidget(self.mode_box)
        controls.addWidget(self.month_box)
        controls.addLayout(self.overlay_row)
        controls.addStretch(1)
        self.snap_btn = QPushButton("📷 Снимок")
        self.snap_btn.setToolTip(
            "Сохранить эту вкладку картинкой в папку снимков одним щелчком (F12). "
            "Папка выбирается при первом снимке; сменить — «Вид → Папка для снимков…»"
        )
        self.snap_btn.clicked.connect(lambda: self.snapshot())
        controls.addWidget(self.snap_btn)
        self.snap_opts_btn = QPushButton("⚙")
        self.snap_opts_btn.setFixedWidth(30)
        self.snap_opts_btn.setToolTip(
            "Снимок с настройками (Ctrl+F12): разрешение, названия, легенда под картой"
        )
        self.snap_opts_btn.clicked.connect(lambda: self.snapshot_with_options())
        controls.addWidget(self.snap_opts_btn)
        controls.addWidget(self.v2_button)
        controls.addWidget(self.note)
        map_column = QVBoxLayout()
        map_column.addWidget(self.tabs)
        map_column.addLayout(controls)
        map_column.addWidget(self.view, 1)
        # hover inspector: bottom right, under the map
        self.hover = QLabel(
            "Колесо — масштаб · перетаскивание — сдвиг · щелчок — информация о гексе · "
            "двойной щелчок — приблизить · правая кнопка — разрез"
        )
        self.hover.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignTop)
        self.hover.setStyleSheet("padding: 2px 6px;")
        # a fixed height for HOVER_LINES lines: a longer hover text (a river, a lake) never
        # changes the layout, so the map does not jump under the cursor
        self._fix_hover_height()
        hover_row = QHBoxLayout()
        hover_row.addStretch(1)
        hover_row.addWidget(self.hover)
        map_column.addLayout(hover_row)

        # -- side panel -------------------------------------------------------
        side = QWidget()
        col = QVBoxLayout(side)
        self.new_world_btn = QPushButton("🌍 Новый мир… (все настройки генерации)")
        self.new_world_btn.setToolTip(
            "Сид, все параметры генерации с замками, пресеты миров, размер карты и старт"
        )
        self.new_world_btn.setMinimumHeight(36)
        self.new_world_btn.clicked.connect(self.new_world)
        col.addWidget(self.new_world_btn)
        col.addWidget(self._build_world_box())
        col.addWidget(self._build_v2_box())
        col.addWidget(self._build_v3_box())
        col.addWidget(self._build_v4_box())
        buttons = QHBoxLayout()
        self.generate_btn = QPushButton("Сгенерировать")
        self.generate_btn.clicked.connect(self.start_generation)
        self.cancel_btn = QPushButton("Отмена")
        self.cancel_btn.clicked.connect(self.cancel_generation)
        self.cancel_btn.setEnabled(False)
        self.open_btn = QPushButton("Открыть…")
        self.open_btn.clicked.connect(self.open_project)
        self.save_btn = QPushButton("Сохранить…")
        self.save_btn.clicked.connect(self.save_project)
        for b in (self.generate_btn, self.cancel_btn):
            buttons.addWidget(b)
        col.addLayout(buttons)
        files = QHBoxLayout()
        for b in (self.open_btn, self.save_btn):
            files.addWidget(b)
        col.addLayout(files)
        export = QHBoxLayout()
        self.png_btn = QPushButton("PNG этой вкладки…")
        self.png_btn.clicked.connect(self.export_png)
        self.png_all_btn = QPushButton("PNG всех вкладок…")
        self.png_all_btn.clicked.connect(self.export_all_png)
        fit = QPushButton("Вся карта")
        fit.clicked.connect(self.view.fit)
        for b in (self.png_btn, self.png_all_btn, fit):
            export.addWidget(b)
        col.addLayout(export)
        scale_row = QHBoxLayout()
        scale_row.addWidget(QLabel("Масштаб интерфейса"))
        self.ui_scale = self._spin(70, 220, 100)
        self.ui_scale.setSuffix(" %")
        self.ui_scale.setSingleStep(10)
        self.ui_scale.valueChanged.connect(self._apply_ui_scale)
        scale_row.addWidget(self.ui_scale)
        col.addLayout(scale_row)
        self._base_font_pt = max(6.0, QApplication.instance().font().pointSizeF())
        from .. import saved_worlds as sw

        saved = int(sw.load_prefs().get("ui_scale_percent", 100))
        if saved != 100:
            QTimer.singleShot(0, lambda: self.ui_scale.setValue(saved))

        box = QGroupBox("Легенда вкладки")
        inner = QVBoxLayout(box)
        self.legend = QLabel()
        self.legend.setWordWrap(True)
        self.legend.setTextFormat(Qt.TextFormat.RichText)
        inner.addWidget(self.legend)
        col.addWidget(box)

        box = QGroupBox("Проект / выбранный гекс")
        inner = QVBoxLayout(box)
        self.info = QPlainTextEdit()
        self.info.setStyleSheet("font-family: 'DejaVu Sans Mono', Consolas, monospace;")
        self.info.setReadOnly(True)
        self.info.setMinimumHeight(200)
        inner.addWidget(self.info)
        col.addWidget(box, 1)

        scroll = QScrollArea()
        scroll.setWidget(side)
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(420)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

        # the left tool panel hides with one click on the strip next to it (or Ctrl+\)
        self.side_panel = scroll
        self.side_toggle = QToolButton()
        self.side_toggle.setAutoRaise(True)
        self.side_toggle.setFixedWidth(18)
        self.side_toggle.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Expanding)
        self.side_toggle.clicked.connect(lambda: self.set_side_panel_visible(None))

        central = QWidget()
        row = QHBoxLayout(central)
        row.addWidget(scroll)
        row.addWidget(self.side_toggle)
        row.addLayout(map_column, 1)
        self.setCentralWidget(central)

        # -- «Информация о гексе»: right side panel, opens on a click on the map ----------
        self.hex_panel = HexInfoPanel()
        self.hex_panel.zoom_requested.connect(lambda c, r: self.view.zoom_to_hex(c, r))
        self.hex_panel.close_requested.connect(self._close_hex_panel)
        self.hex_panel.atlas_requested.connect(lambda c, r: self.open_natural_atlas(("hex", c, r)))
        self.hex_panel.context = self._report_context
        self.hex_dock = QDockWidget("Информация о гексе", self)
        self.hex_dock.setObjectName("hex_info_dock")
        self.hex_dock.setWidget(self.hex_panel)
        self.hex_dock.setMinimumWidth(440)
        self.hex_dock.setFeatures(
            QDockWidget.DockWidgetFeature.DockWidgetClosable
            | QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
        )
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.hex_dock)
        self.hex_dock.hide()

        # -- «Река»: a click on a river line selects its system (TZ 6.1.2) ----------------
        self.river_panel = RiverPanel()
        self.river_dock = QDockWidget("Река", self)
        self.river_dock.setObjectName("river_dock")
        self.river_dock.setWidget(self.river_panel)
        self.river_dock.setMinimumWidth(420)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.river_dock)
        self.river_dock.hide()
        self._river_click: tuple[int, int] | None = None  # (reach, cell)
        self._river_mode = "system"
        self.view.riverClicked.connect(self._on_river_clicked)
        self.river_panel.modeChanged.connect(self._on_river_mode)
        # bound methods, not lambdas over ``self`` (PySide6 corrupted the heap at exit)
        self.river_panel.onlyTributary.connect(self._on_only_tributary)
        self.river_panel.clearRequested.connect(self._on_river_clear)
        self.river_panel.catalogRequested.connect(self.open_river_catalog)
        self.river_panel.profileRequested.connect(self.open_river_profile)
        self.river_panel.exportRequested.connect(self.export_hydrography)
        self.river_panel.renameRequested.connect(self.rename_river)

        self.progress = QProgressBar()
        self.progress.setRange(0, 1000)
        self.progress.setFixedWidth(260)
        self.progress.setVisible(False)
        self.statusBar().addPermanentWidget(self.progress)
        self.statusBar().showMessage("Готов")
        self._build_menu()
        self._set_busy(False)
        self._refresh_view_controls()
        from .. import saved_worlds as sw

        self.set_side_panel_visible(not sw.load_prefs().get("side_panel_hidden", False),
                                    remember=False)  # fmt: skip

    # -- menu --------------------------------------------------------------
    def _build_menu(self):
        from PySide6.QtGui import QAction, QKeySequence

        bar = self.menuBar()

        def act(menu, title, slot, shortcut=None, tip=None):
            a = QAction(title, self)
            a.triggered.connect(lambda _checked=False: slot())
            if shortcut:
                a.setShortcut(QKeySequence(shortcut))
            if tip:
                a.setStatusTip(tip)
            menu.addAction(a)
            return a

        world = bar.addMenu("&Мир")
        act(world, "🌍 Новый мир…", self.new_world, "Ctrl+N", "Все настройки генерации и старт")
        act(world, "🎲 Пакет миров…", self.open_batch, "Ctrl+B",
            "Много быстрых эскизов сразу — выберите понравившийся мир")  # fmt: skip
        world.addSeparator()
        act(world, "📂 Сохранённые миры…", self.open_saved_worlds, "Ctrl+O",
            "Папка с мирами: открыть, пересчитать, скопировать код")  # fmt: skip
        self.recent_menu = world.addMenu("🕘 Недавние миры")
        self.recent_menu.aboutToShow.connect(self._fill_recent)
        act(world, "💾 Сохранить мир…", self.save_world, "Ctrl+S",
            "Своя папка для мира: данные, код, картинка")  # fmt: skip
        act(world, "💾 Сохранить только сид и настройки…", self.save_world_code, "Ctrl+Shift+S",
            "Лёгкая запись: по коду мир пересчитывается точно таким же")  # fmt: skip
        act(world, "📋 Скопировать код мира", self.copy_world_code, "Ctrl+Shift+C",
            "Сид и все настройки одной строкой «HW2-…»")  # fmt: skip
        act(world, "📥 Открыть мир по коду…", self.open_world_code, "Ctrl+Shift+V")
        world.addSeparator()
        act(
            world,
            "📚 Мои миры (история)…",
            self.open_library,
            "Ctrl+L",
            "История миров и избранное",
        )
        act(world, "⚖ Сравнить с миром из «Моих миров»…", self.compare_with_library)
        world.addSeparator()
        act(world, "Открыть папку проекта…", self.open_project)
        act(world, "Сохранить проект в папку…", self.save_project)
        world.addSeparator()
        act(
            world,
            "📤 Экспорт для игровых движков…",
            self.export_game,
            tip="Карта высот 16 бит, карты биомов и рек, таблица гексов (Unity, Unreal, Godot)",
        )
        act(world, "⛏ Экспорт недр 5.5.1 (GeoJSON, CSV)…", self.export_minerals,
            tip="Контуры тел, лоты с единицами и ключами, план и журнал масс")  # fmt: skip
        act(world, "🌿 Экспорт природы 5.5 (JSON, CSV)…", self.export_biosphere,
            tip="Сводка, гексы, аналоги и ареалы, ресурсы, выбранный гекс")  # fmt: skip
        act(world, "⚠ Экспорт природных опасностей (NPZ, CSV, GeoJSON)…", self.export_hazards,
            tip="Поля опасностей, гексы, источники и следы, события, балансы масс")  # fmt: skip
        act(world, "🌱 Экспорт плодородия (CSV, JSON)…", self.export_fertility,
            tip="Плодородие почв по гексам: классы, лимитирующие факторы, сводка")  # fmt: skip
        act(world, "⛰ Экспорт высот (CSV, JSON)…", self.export_elevation,
            tip="Высоты и глубины по гексам, гипсометрия, крайние точки, вершины")  # fmt: skip
        act(world, "🧊 Ледники: полный расчёт", self.complete_ice,
            tip="Мир создан с быстрыми ледниками (5 000 лет разгона): досчитать их до "
                "равновесия и обновить биомы, почвы, ресурсы и природу. Рельеф, климат и "
                "реки берутся готовыми")  # fmt: skip
        act(world, "🧊 Экспорт ледников (CSV, JSON)…", self.export_glaciers,
            tip="Ледники, фирн и многолетний снег по гексам, ледниковые тела, баланс массы, "
                "потоки талой воды и отёла, статус решателя")  # fmt: skip
        act(world, "🤖 Экспорт для анализа ИИ…", self.open_ai_export, "Ctrl+Alt+E",
            tip="Паспорт мира 00_WORLD.md и тематические PNG с общей рамкой и ID")  # fmt: skip
        act(world, "PNG этой вкладки…", self.export_png)
        act(world, "PNG всех вкладок…", self.export_all_png)
        world.addSeparator()
        act(world, "Выход", self.close, "Ctrl+Q")
        view = bar.addMenu("&Вид")
        act(view, "Вся карта", self.view.fit, "Home")
        act(view, "☑ Вкладки карты…", self.choose_views, tip="Какие вкладки показывать")
        act(view, "🌐 Глобус…", self.open_globe, "Ctrl+G", "Мир на вращающемся шаре")
        self.side_action = act(
            view,
            "Панель инструментов слева",
            lambda: self.set_side_panel_visible(self.side_action.isChecked()),
            "Ctrl+\\",
            "Скрыть или вернуть левую панель (или щёлкните по полоске ◀ / ▶ у её края)",
        )
        self.side_action.setCheckable(True)
        self.side_action.setChecked(True)
        act(view, "Информация о гексе (панель справа)", self._toggle_hex_panel, "Ctrl+I")
        act(view, "🏞 Каталог рек…", self.open_river_catalog, "Ctrl+Shift+K",
            "Все реки мира: поиск, расход, длина, бассейн; двойной щелчок — показать")  # fmt: skip
        act(view, "Экспорт гидрографии…", self.export_hydrography, None,
            "Граф рек, реки, системы в JSON и CSV (все реки, не только видимые)")  # fmt: skip
        act(view, "🗺 Атлас ландшафтов…", self.open_landscape_atlas, "Ctrl+Shift+L",
            "Природные районы L1–L5, паспорта, сравнение и экспорт (6.1)")  # fmt: skip
        act(view, "🧭 Природный атлас…", self.open_natural_atlas, "Ctrl+Shift+N",
            "Реестр природных объектов: паспорта, поиск, сравнение, рекорды, экспорт")  # fmt: skip
        act(view, "⛰ Чудеса природы и топонимика…", self.open_wonders, "Ctrl+Shift+W",
            "Рекорды и редкие ландшафты, поиск, имена, экспорт (6.1.3)")  # fmt: skip
        act(view, "🏛 Цивилизационный потенциал…", self.open_civ_dialog, "Ctrl+Alt+C",
            "Эпоха и уклад, реки, геостратегия, маршрут A→B, экспорт (6.0.1)")  # fmt: skip
        act(view, "📍 Скопировать гекс для отчёта", self.hex_panel.copy_report, "Ctrl+Shift+R",
            "Код мира, координаты выбранного гекса, вкладка и главное о нём")  # fmt: skip
        view.addSeparator()
        act(view, "📷 Снимок вкладки", lambda: self.snapshot(), "F12",
            "Картинка этой вкладки в папку снимков, одним нажатием")  # fmt: skip
        act(view, "📷 Снимок с настройками…", lambda: self.snapshot_with_options(), "Ctrl+F12",
            "Разрешение (высокое, среднее, низкое), названия, легенда под картой")  # fmt: skip
        act(view, "Папка для снимков…", lambda: self.choose_snapshot_dir(), None,
            "Куда сохранять снимки по F12")  # fmt: skip
        act(view, "🧾 Папка логов генерации…", lambda: self.choose_generation_log_dir(), None,
            "Каждый созданный мир записывает сюда лог для анализа работы генератора")  # fmt: skip
        act(view, "Открыть последний лог генерации", self.open_last_generation_log, None,
            "Сводка последней генерации (Markdown) в системной программе")  # fmt: skip
        view.addSeparator()
        self.names_action = act(view, "Названия на карте", self._toggle_names, "Ctrl+T")
        self.names_action.setCheckable(True)
        self.names_action.setChecked(True)
        # which kinds of names are shown: one checkbox per kind, remembered between runs
        from .. import saved_worlds as sw
        from .map_view import LABEL_KIND_RU

        hidden = set(sw.load_prefs().get("hidden_label_kinds", []))
        self.view.hidden_label_kinds = set(hidden)
        labels_menu = view.addMenu("Подписи на карте: что показывать")
        self.label_actions = {}
        for kind, title in LABEL_KIND_RU.items():
            a = labels_menu.addAction(title)
            a.setCheckable(True)
            a.setChecked(kind not in hidden)
            a.setData(kind)
            a.toggled.connect(self._on_label_kind)
            self.label_actions[kind] = a
        labels_menu.addSeparator()
        labels_menu.addAction("Показать все", self._labels_all_on)
        labels_menu.addAction("Скрыть все", self._labels_all_off)
        names2 = view.addMenu("Географические названия")
        act(names2, "Создать названия (с предпросмотром)…", lambda: self._names2_generate(),
            None, "Имена всех объектов новым генератором; данные мира не меняются")  # fmt: skip
        act(names2, "Стиль и генератор названий…", self._names_style_dialog, None,
            "Сменить стиль (2.1), распределение языков или сид; изменения видны до "
            "применения")  # fmt: skip
        act(names2, "Новый вариант названий…", lambda: self._names2_generate(new_seed=True),
            None, "Другой ключ имён: меняются все незакреплённые имена")  # fmt: skip
        act(names2, "Показывать новые / прежние названия", self._names2_toggle, None,
            "Переключить карту между новыми и прежними именами (ничего не удаляется)")  # fmt: skip
        act(names2, "Экспорт названий…", self._names2_export, None,
            "JSONL, CSV, профили языков, провинции и сводка метрик")  # fmt: skip
        view.addSeparator()
        act(view, "Шрифт крупнее (весь интерфейс)", lambda: self.zoom_ui(1), "Ctrl+=")
        act(view, "Шрифт мельче (весь интерфейс)", lambda: self.zoom_ui(-1), "Ctrl+-")
        act(view, "Обычный размер шрифта", lambda: self.zoom_ui(0), "Ctrl+0")
        help_ = bar.addMenu("&Справка")
        act(help_, "Как пользоваться", self.show_help, "F1")
        act(help_, "О программе", self.show_about)

    def set_side_panel_visible(self, visible: bool | None = None, remember: bool = True):
        """Show / hide the left tool panel (``None`` toggles); the choice is remembered."""
        if visible is None:
            visible = self.side_panel.isHidden()
        self.side_panel.setVisible(bool(visible))
        self.side_toggle.setText("◀" if visible else "▶")
        self.side_toggle.setToolTip(
            "Скрыть панель инструментов (Ctrl+\\)"
            if visible
            else "Показать панель инструментов (Ctrl+\\)"
        )
        if hasattr(self, "side_action"):
            self.side_action.setChecked(bool(visible))
        if remember:
            from .. import saved_worlds as sw

            prefs = sw.load_prefs()
            prefs["side_panel_hidden"] = not visible
            sw.save_prefs(prefs)

    def _toggle_hex_panel(self):
        if self.hex_dock.isVisible():
            self.hex_dock.hide()
        elif self.view.selected_hex is not None:
            self.show_hex_panel(*self.view.selected_hex)
        else:
            self.hex_panel.clear()
            self.hex_dock.show()

    def _on_label_kind(self, _checked: bool = False):
        from .. import saved_worlds as sw

        hidden = {k for k, a in self.label_actions.items() if not a.isChecked()}
        self.view.hidden_label_kinds = hidden
        prefs = sw.load_prefs()
        prefs["hidden_label_kinds"] = sorted(hidden)
        sw.save_prefs(prefs)
        self.view.update()

    def _labels_all_on(self):
        for a in self.label_actions.values():
            a.blockSignals(True)
            a.setChecked(True)
            a.blockSignals(False)
        self._on_label_kind()

    def _labels_all_off(self):
        for a in self.label_actions.values():
            a.blockSignals(True)
            a.setChecked(False)
            a.blockSignals(False)
        self._on_label_kind()

    def _toggle_names(self):
        self.view.show_names = self.names_action.isChecked()
        self.view.update()

    # -- Toponymy 2.0 ------------------------------------------------------------------------
    def _names2_ready(self) -> bool:
        if self.project is None or getattr(self.project, "hydro", None) is None:
            QMessageBox.information(self, "Названия 2.0", "Сначала создайте или откройте мир.")
            return False
        return True

    def _names2_refresh(self, message: str) -> None:
        from ..toponymy.v2.api import _invalidate

        _invalidate(self.project)
        if hasattr(self.project, "_hydrography"):
            hg = self.project._hydrography[1]
            from ..hydrography.model import _v2_river_names

            hg.v2_names = _v2_river_names(self.project)
        self.view.update()
        self._show_info()
        self.statusBar().showMessage(message)

    def _names2_generate(self, new_seed: bool = False, cfg: dict | None = None,
                         scope: str | None = None):  # fmt: skip
        if not self._names2_ready():
            return
        import secrets

        from ..toponymy.v2 import api
        from ..toponymy.v2.export import summary

        if cfg is None:  # the generator chosen in the world settings (legacy there: 2.0)
            nm = getattr(self.project.config, "naming", None)
            cfg = dict((nm.engine_config() if nm is not None else None) or {})
            reg = api.registry(self.project)
            if reg is not None and not new_seed:  # keep the displayed snapshot's engine
                cfg = {"naming_engine": api.engine_of(reg)}
        scope = scope or "missing"
        if new_seed:
            cfg, scope = {**cfg, "name_seed": secrets.token_hex(8)}, "all_unlocked"
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            res = api.generate(self.project, cfg, scope=scope, preview=True)
        except api.NamingExhausted as exc:
            QMessageBox.warning(self, "Географические названия",
                                f"Названия не созданы, ничего не изменено:\n{exc}")  # fmt: skip
            return
        except ValueError as exc:
            QMessageBox.warning(self, "Географические названия", str(exc))
            return
        finally:
            QGuiApplication.restoreOverrideCursor()
        diff = res["diff"]
        verdict = summary(res["registry"])["verdict"]
        bad = [k for k, v in verdict.items() if str(v).startswith("fail")]
        lines = "\n".join(f"{b or '—'} → {a}" for _f, b, a in diff[:25])
        more = f"\n… и ещё {len(diff) - 25}" if len(diff) > 25 else ""
        check = "все проверки качества пройдены" if not bad else "не пройдены: " + ", ".join(bad)
        box = QMessageBox(self)
        box.setWindowTitle("Географические названия: предпросмотр")
        box.setText(
            f"Объектов: {len(res['registry']['records'])}, изменится имён: {len(diff)}; "
            f"{check}.\n\n{lines}{more}\n\nПрименить? Прежние имена сохраняются как "
            "варианты, вернуть их можно пунктом «Показывать новые / прежние названия»."
        )
        box.setStandardButtons(QMessageBox.StandardButton.Apply | QMessageBox.StandardButton.Cancel)
        if box.exec() != QMessageBox.StandardButton.Apply:
            return
        QGuiApplication.setOverrideCursor(Qt.CursorShape.WaitCursor)
        try:
            api.generate(self.project, cfg, scope=scope)
        finally:
            QGuiApplication.restoreOverrideCursor()
        self._names2_refresh(
            f"Названия применены: изменено {len(diff)} (сохраните мир, чтобы они остались)"
        )

    def _names_style_dialog(self):
        """Engine, style, distribution and seed of the names of the open world, with
        example names of the chosen style; the change is previewed before it is applied."""
        if not self._names2_ready():
            return
        from PySide6.QtWidgets import (
            QComboBox,
            QDialog,
            QDialogButtonBox,
            QFormLayout,
            QLabel,
            QLineEdit,
            QVBoxLayout,
        )

        from ..settings_schema import (
            NAMING_DISTRIBUTION_TITLES,
            NAMING_ENGINE_TITLES,
            NAMING_STYLE_TITLES,
        )
        from ..toponymy.v2 import api

        reg = api.registry(self.project)
        rcfg = (reg or {}).get("config") or {}
        dlg = QDialog(self)
        dlg.setWindowTitle("Стиль и генератор названий")
        lay = QVBoxLayout(dlg)
        form = QFormLayout()
        engine = QComboBox()
        for v, t in NAMING_ENGINE_TITLES:
            if v != "legacy":
                engine.addItem(t, v)
        engine.setCurrentIndex(max(0, engine.findData(api.engine_of(reg) if reg else "v2.1")))
        style = QComboBox()
        for v, t in NAMING_STYLE_TITLES:
            style.addItem(t, v)
        style.setCurrentIndex(max(0, style.findData(rcfg.get("style_id") or "realistic")))
        dist = QComboBox()
        for v, t in NAMING_DISTRIBUTION_TITLES:
            dist.addItem(t, v)
        dist.setCurrentIndex(max(0, dist.findData(rcfg.get("naming_mode") or "regional_hybrid")))
        seed = QLineEdit((reg or {}).get("name_seed") or "")
        seed.setPlaceholderText("пусто — от сида мира")
        form.addRow("Генератор", engine)
        form.addRow("Стиль (2.1)", style)
        form.addRow("Распределение языков", dist)
        form.addRow("Сид названий", seed)
        lay.addLayout(form)
        sample = QLabel()
        sample.setWordWrap(True)
        lay.addWidget(sample)

        def update_sample():
            v21 = engine.currentData() == "v2.1"
            style.setEnabled(v21)
            if not v21:
                sample.setText("Примеры есть только у 2.1 (у 2.0 один стиль).")
                return
            try:
                ex = api.preview_style({"style_id": style.currentData()}, demo_seed="demo")
            except Exception as exc:  # noqa: BLE001 - shown in the dialog
                sample.setText(f"Ошибка стиля: {exc}")
                return
            sample.setText("Примеры стиля (демонстрационный сид, не имена этого мира):\n"
                           + ", ".join(x["ru"] for x in ex))  # fmt: skip

        engine.currentIndexChanged.connect(update_sample)
        style.currentIndexChanged.connect(update_sample)
        update_sample()
        bb = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel
        )
        bb.button(QDialogButtonBox.StandardButton.Ok).setText("Предпросмотр…")
        bb.accepted.connect(dlg.accept)
        bb.rejected.connect(dlg.reject)
        lay.addWidget(bb)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return
        cfg = {"naming_engine": engine.currentData(), "naming_mode": dist.currentData(),
               "name_seed": seed.text().strip() or None}  # fmt: skip
        if cfg["naming_engine"] == "v2.1":
            cfg["style_id"] = style.currentData()
        self._names2_generate(cfg=cfg, scope="all_unlocked")

    def _names2_toggle(self):
        if not self._names2_ready():
            return
        from ..toponymy.v2 import api

        if api.registry(self.project) is None:
            self._names2_generate()
            return
        on = not api.is_active(self.project)
        api.set_active(self.project, on)
        self._names2_refresh("Показаны названия 2.0" if on else "Показаны прежние названия")

    def _names2_export(self):
        if not self._names2_ready():
            return
        from ..toponymy.v2.export import export as export_v2

        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта названий 2.0")
        if not folder:
            return
        try:
            files = export_v2(self.project, folder)
        except ValueError:
            QMessageBox.information(self, "Названия 2.0", "Сначала создайте названия 2.0.")
            return
        self.statusBar().showMessage(f"Названия 2.0 экспортированы: {', '.join(files)}")

    def show_help(self):
        QMessageBox.information(
            self,
            "Как пользоваться HexWorld",
            "<b>Создать мир</b>: «Мир → Новый мир» (Ctrl+N). Введите сид или нажмите «🎲», "
            "двигайте ползунки, справа сразу виден эскиз мира. «▶ Старт» — создать мир.<br><br>"
            "<b>Карта</b>: колесо мыши — масштаб, перетаскивание — сдвиг, щелчок по гексу — "
            "вся информация о нём справа, двойной щелчок — приблизить, правая кнопка — "
            "вертикальный разрез, Home — вся карта. Вкладки над картой — разные слои мира.<br><br>"
            "<b>Сохранённые миры</b> (Ctrl+O): у каждого мира своя папка (данные, код, картинка, "
            "заметки). «Сохранить мир» (Ctrl+S) — весь мир, открывается сразу; «Сохранить "
            "только сид и настройки» (Ctrl+Shift+S) — лёгкая запись, мир пересчитается таким же."
            "<br><br>"
            "<b>Код мира</b> «HW2-…» (Ctrl+Shift+C) — сид и все настройки одной строкой: "
            "вставьте его в поле сида в «Новом мире» или «Мир → Открыть мир по коду».<br><br>"
            "<b>Вкладки карты</b>: «Вид → Вкладки карты» или вкладка «☑ Вкладки карты» в "
            "настройках мира — показывать только нужные.<br><br>"
            "<b>Левая панель</b>: щелчок по полоске ◀ у её края (или Ctrl+\\) прячет её, "
            "чтобы смотреть мир на весь экран; ▶ — вернуть.<br><br>"
            "<b>Климатические пояса</b>: в настройках мира («Мир») — «от полюса до полюса» даёт "
            "полярные шапки сверху и снизу, тропики посередине.<br><br>"
            "<b>📷 Снимок</b> (F12): эта вкладка картинкой в папку снимков. <b>📍 Для "
            "отчёта</b> (Ctrl+Shift+R): код мира, координаты и главное о выбранном гексе — "
            "в буфер, чтобы указать на место на карте.<br><br>"
            "<b>Ресурсы по видам</b>: выберите сырьё в «Режиме» — его месторождения видны "
            "цветом на чёрно-белой карте высот.<br><br>"
            "<b>Мои миры</b> (Ctrl+L): история всех созданных миров, избранное, сравнение.<br><br>"
            "<b>Пакет миров</b> (Ctrl+B): много эскизов за минуту — выберите лучший.<br><br>"
            "<b>Глобус</b> (Ctrl+G) и <b>экспорт для игр</b> — в меню «Вид» и «Мир».",
        )

    def show_about(self):
        from ..version import PRODUCT_VERSION

        QMessageBox.about(
            self,
            "О программе",
            f"<b>HexWorld {PRODUCT_VERSION}</b><br>Генератор гексагональных карт миров: "
            "тектоника плит, материки, геологическая история, климат, реки, почвы, высотные "
            f"пояса, биомы и ледники.<br>Алгоритмы генератора: {GENERATOR_VERSION}.",
        )

    # -- widgets -----------------------------------------------------------
    def _build_world_box(self) -> QGroupBox:
        box = QGroupBox("Мир и тектоника (v1.0)")
        form = QFormLayout(box)
        self.seed = QLineEdit("HexWorld1")
        self.seed.setToolTip("Цифры и латинские буквы, регистр значим: Ab12 и ab12 - разные миры")
        self.preset = QComboBox()
        self.preset.addItem("свой размер", None)
        for name, data in PRESETS.items():
            self.preset.addItem(f"{name}: {data['width']}x{data['height']}, {data['mode']}", name)
        self.preset.currentIndexChanged.connect(self._apply_preset)
        self.width_box = self._spin(2, 8192, 100)
        self.height_box = self._spin(2, 8192, 100)
        self.hex_km = self._double(0.1, 2000.0, 40.0, 1, " км")
        self.mode = QComboBox()
        self.mode.addItems(MODES)
        self.auto_plates = QCheckBox("auto")
        self.auto_plates.setChecked(True)
        self.plate_count = self._spin(1, 400, 15)
        self.plate_count.setEnabled(False)
        self.auto_plates.toggled.connect(lambda on: self.plate_count.setEnabled(not on))
        plates_row = QHBoxLayout()
        plates_row.addWidget(self.auto_plates)
        plates_row.addWidget(self.plate_count)
        self.profile = QComboBox()
        self.profile.addItems(PROFILES)
        self.profile.setCurrentText("earthlike")
        self.origin_x = self._double(-1e7, 1e7, 0.0, 0, " км", 500.0)
        self.origin_y = self._double(-1e7, 1e7, 0.0, 0, " км", 500.0)
        self.pin_world = QCheckBox("Тот же мир, другое окно/разрешение")
        self.pin_world.setToolTip(
            "Закрепляет область симуляции и число плит текущего проекта: меняются только "
            "окно (начало, размер) и размер гекса, геология остаётся той же."
        )
        form.addRow("Сид", self.seed)
        form.addRow("Пресет", self.preset)
        form.addRow("Ширина, гексов", self.width_box)
        form.addRow("Высота, гексов", self.height_box)
        form.addRow("Размер гекса", self.hex_km)
        form.addRow("Режим", self.mode)
        form.addRow("Число плит", plates_row)
        form.addRow("Профиль плит", self.profile)
        form.addRow("Начало окна X", self.origin_x)
        form.addRow("Начало окна Y", self.origin_y)
        form.addRow(self.pin_world)
        return box

    def _build_v2_box(self) -> QGroupBox:
        box = QGroupBox("Материки, рельеф и море (v2.0)")
        form = QFormLayout(box)
        defaults = ContinentParams()
        self.continent_profile = QComboBox()
        self.continent_profile.addItems(CONTINENT_PROFILES)
        self.auto_major = QCheckBox("auto")
        self.auto_major.setChecked(True)
        self.major_count = self._spin(1, 30, 5)
        self.major_count.setEnabled(False)
        self.major_count.setToolTip(
            "Цель для области симуляции, не гарантия; окно может показывать меньше."
        )
        self.auto_major.toggled.connect(lambda on: self.major_count.setEnabled(not on))
        major_row = QHBoxLayout()
        major_row.addWidget(self.auto_major)
        major_row.addWidget(self.major_count)
        self.size_variety = self._double(0.0, 1.0, defaults.continent_size_variety, 2, "", 0.1)
        self.coast_irregularity = self._double(0.0, 1.5, defaults.coast_irregularity, 2, "", 0.1)
        self.relief_strength = self._double(0.0, 3.0, 1.0, 2, "", 0.1)
        self.sea_mode = QComboBox()
        for mode in SEA_MODES:
            self.sea_mode.addItem(SEA_MODE_TITLES[mode], mode)
        self.land_fraction = self._double(0.01, 0.99, SeaParams().target_land_fraction, 2, "", 0.02)
        self.sea_level = self._double(-9000.0, 9000.0, 0.0, 0, " м", 25.0)
        self.sea_mode.currentIndexChanged.connect(self._sync_sea_mode)
        self.sea_btn = QPushButton("Применить только уровень моря")
        self.sea_btn.setToolTip(
            "Пересчитывает сушу, материки и шельф. Плиты, кора и высоты не пересоздаются."
        )
        self.sea_btn.clicked.connect(self.apply_sea_level)
        form.addRow("Профиль материков", self.continent_profile)
        form.addRow("Крупных массивов", major_row)
        form.addRow("Разброс размеров", self.size_variety)
        form.addRow("Изрезанность берегов", self.coast_irregularity)
        form.addRow("Сила макрорельефа", self.relief_strength)
        form.addRow("Режим моря", self.sea_mode)
        form.addRow("Доля суши", self.land_fraction)
        form.addRow("Уровень моря", self.sea_level)
        form.addRow(self.sea_btn)
        self._sync_sea_mode()
        return box

    def _build_v3_box(self) -> QGroupBox:
        box = QGroupBox("Геоистория, горы, вулканизм (v3.0)")
        form = QFormLayout(box)
        self.history_on = QCheckBox("считать геологическую историю")
        self.history_on.setChecked(True)
        self.duration = self._double(0.0, 400.0, 30.0, 1, " млн лет", 5.0)
        self.time_step = self._double(0.05, 20.0, 1.0, 2, " млн лет", 0.5)
        self.history_profile = QComboBox()
        self.history_profile.addItems(HISTORY_PROFILES)
        self.history_profile.setCurrentText("earthlike")
        self.uplift_scale = self._double(0.0, 5.0, 1.0, 2, "", 0.1)
        self.erosion = self._double(0.0, 5.0, 1.0, 2, "", 0.1)
        self.hotspots = self._double(0.0, 5.0, 1.0, 2, "", 0.25)
        self.mountain_detail = self._double(0.0, 2.0, 1.0, 2, "", 0.1)
        self.epoch_box = QComboBox()
        self.epoch_box.setToolTip(
            "Сохранённые снимки истории. Смена снимка не пересчитывает "
            "историю: строятся только слои выбранной эпохи."
        )
        self.epoch_btn = QPushButton("Показать выбранный снимок")
        self.epoch_btn.clicked.connect(self.apply_epoch)
        form.addRow(self.history_on)
        form.addRow("Длительность", self.duration)
        form.addRow("Шаг времени", self.time_step)
        form.addRow("Интенсивность", self.history_profile)
        form.addRow("Скорость поднятия ×", self.uplift_scale)
        form.addRow("Эрозия ×", self.erosion)
        form.addRow("Горячие точки ×", self.hotspots)
        form.addRow("Детализация гор", self.mountain_detail)
        form.addRow("Снимок", self.epoch_box)
        form.addRow(self.epoch_btn)
        return box

    def _build_v4_box(self) -> QGroupBox:
        box = QGroupBox("Климат, реки, эрозия (v4.0)")
        form = QFormLayout(box)
        c = ClimateParams()
        self.v4_on = QCheckBox("считать климат, гидрологию и эрозию")
        self.v4_on.setChecked(True)
        self.climate_profile = QComboBox()
        self.climate_profile.addItems(CLIMATE_PROFILES)
        self.latitude = self._double(-90.0, 90.0, c.latitude_center_deg, 1, "°", 5.0)
        self.latitude.setToolTip(
            "Условная широта центра области симуляции (север - вверх карты). "
            "Экватор и полюса могут лежать вне карты."
        )
        self.latitude_layout = QComboBox()
        for key, title in LATITUDE_LAYOUT_TITLES:
            self.latitude_layout.addItem(title, key)
        self.latitude_layout.setToolTip(
            "Как лежат климатические пояса. «От полюса до полюса»: сверху северный полюс, "
            "снизу южный — полярные шапки, умеренные пояса, тропики. В режимах поясов широта "
            "центра и масштаб широты не используются."
        )
        self.km_per_degree = self._double(0.0, 2000.0, 0.0, 1, " км/°", 10.0)
        self.km_per_degree.setToolTip(
            "Масштаб широты. 0 - реальный (111,2 км/°); если область тогда перешла бы "
            "через полюс, шкала сжимается, о чём пишется предупреждение."
        )
        self.temperature_offset = self._double(-30.0, 30.0, 0.0, 1, " °C", 1.0)
        self.precipitation_scale = self._double(0.1, 5.0, 1.0, 2, "", 0.1)
        self.wind_strength = self._double(0.0, 3.0, 1.0, 2, "", 0.1)
        self.erosion_ma = self._double(0.0, 50.0, 2.0, 2, " млн лет", 0.5)
        self.erosion_ma.setToolTip("0 - климат и реки без изменения рельефа")
        self.erosion_steps = self._spin(1, 100, 8)
        self.river_threshold = self._double(0.1, 100000.0, 25.0, 1, " м³/с", 5.0)
        self.river_threshold.setToolTip(
            "Порог показа реки. Меняет только сеть рек: расход и эрозия не пересчитываются."
        )
        self.routing = QComboBox()
        self.routing.addItems(ROUTING_MODES)
        self.routing.setToolTip(
            "stochastic - выбор среди нижних соседей пропорционально перепаду (Rho8): "
            "сходящаяся древовидная сеть; steepest - классический D6"
        )
        self.v4_btn = QPushButton("Пересчитать только v4 (климат, реки, эрозию)")
        self.v4_btn.setToolTip("Плиты, материки и геоистория берутся из текущего проекта.")
        self.v4_btn.clicked.connect(self.apply_v4)
        form.addRow(self.v4_on)
        form.addRow("Профиль климата", self.climate_profile)
        form.addRow("Климатические пояса", self.latitude_layout)
        form.addRow("Широта центра", self.latitude)
        form.addRow("Масштаб широты", self.km_per_degree)
        form.addRow("Сдвиг температуры", self.temperature_offset)
        form.addRow("Осадки ×", self.precipitation_scale)
        form.addRow("Сила ветра ×", self.wind_strength)
        form.addRow("Эрозия v4", self.erosion_ma)
        form.addRow("Шагов связки", self.erosion_steps)
        form.addRow("Река от", self.river_threshold)
        form.addRow("Направление стока", self.routing)
        form.addRow(self.v4_btn)
        return box

    def _apply_ui_scale(self, percent: int):
        from .. import saved_worlds as sw

        font = QApplication.instance().font()
        font.setPointSizeF(self._base_font_pt * percent / 100.0)
        QApplication.instance().setFont(font)
        for widget in self.findChildren(QWidget):
            widget.setFont(font)
        self.note.setStyleSheet("font-weight: bold;")
        if hasattr(self, "hex_panel"):
            self.hex_panel._apply_font()  # the panel keeps its own (larger) size
        if hasattr(self, "hover"):
            self._fix_hover_height()
        prefs = sw.load_prefs()
        if prefs.get("ui_scale_percent") != percent:
            prefs["ui_scale_percent"] = int(percent)
            sw.save_prefs(prefs)

    def zoom_ui(self, step: int):
        """Whole interface larger / smaller (Ctrl + = / Ctrl + -), 0 = back to 100 %."""
        self.ui_scale.setValue(100 if step == 0 else self.ui_scale.value() + 10 * step)

    HOVER_LINES = 4

    def _fix_hover_height(self):
        fm = self.hover.fontMetrics()
        self.hover.setFixedHeight(fm.lineSpacing() * self.HOVER_LINES + 8)

    def _on_hover(self, text: str):
        lines = text.split("\n")
        if len(lines) > self.HOVER_LINES:  # keep the panel height constant
            lines = lines[: self.HOVER_LINES - 1] + ["  ·  ".join(lines[self.HOVER_LINES - 1 :])]
        self.hover.setText("\n".join(lines))

    def _fill_epochs(self):
        self.epoch_box.blockSignals(True)
        self.epoch_box.clear()
        hist = self.project.hist if self.project is not None else None
        if hist is not None:
            for t in hist.epochs:
                tag = (
                    " (исходная)"
                    if t == hist.epochs[0]
                    else (" (итоговая)" if t == hist.epochs[-1] else "")
                )
                self.epoch_box.addItem(f"t = {t:g} млн лет{tag}", t)
            index = min(
                range(len(hist.epochs)), key=lambda i: abs(hist.epochs[i] - hist.epoch_time_ma)
            )
            self.epoch_box.setCurrentIndex(index)
        self.epoch_box.blockSignals(False)

    @staticmethod
    def _spin(lo, hi, value):
        box = QSpinBox()
        box.setRange(lo, hi)
        box.setValue(value)
        return box

    @staticmethod
    def _double(lo, hi, value, decimals, suffix="", step=1.0):
        box = QDoubleSpinBox()
        box.setRange(lo, hi)
        box.setDecimals(decimals)
        box.setSingleStep(step)
        box.setValue(value)
        if suffix:
            box.setSuffix(suffix)
        return box

    def _sync_sea_mode(self):
        target = self.sea_mode.currentData() == "target_land_fraction"
        self.land_fraction.setEnabled(target)
        self.sea_level.setEnabled(not target)

    def _apply_preset(self, _index):
        name = self.preset.currentData()
        if name is None:
            return
        data = PRESETS[name]
        self.width_box.setValue(data["width"])
        self.height_box.setValue(data["height"])
        self.hex_km.setValue(data["hex_spacing_km"])
        self.mode.setCurrentText(data["mode"])

    # -- views (tabs) ------------------------------------------------------
    def _rebuild_tabs(self):
        """Tabs of the map: the views the user chose to see (Вид → Вкладки карты)."""
        from .. import saved_worlds as sw

        keep = self._view_ids[self.tabs.currentIndex()] if self._view_ids and \
            self.tabs.currentIndex() >= 0 else None  # fmt: skip
        self.tabs.blockSignals(True)
        while self.tabs.count():
            self.tabs.removeTab(0)
        self._view_ids = sw.visible_views(list(views.VIEWS))
        for i, vid in enumerate(self._view_ids):
            spec = views.VIEWS[vid]
            self.tabs.addTab(spec.title)
            if spec.status != "ready":
                self.tabs.setTabEnabled(i, False)
                self.tabs.setTabText(i, f"{spec.title} (запланировано)")
                self.tabs.setTabToolTip(i, "Запланировано: этой стадии генерации ещё нет")
        if keep in self._view_ids:
            self.tabs.setCurrentIndex(self._view_ids.index(keep))
        self.tabs.blockSignals(False)

    def choose_views(self):
        from .saved_dialogs import ViewsDialog

        if ViewsDialog(self).exec():
            self._rebuild_tabs()
            self._refresh_view_controls()
            if self.project is not None:
                self._apply_view()

    def current_view(self) -> views.ViewSpec:
        return views.VIEWS[self._view_ids[self.tabs.currentIndex()]]

    def _on_tab_changed(self, _index):
        self._refresh_view_controls()

    def _refresh_view_controls(self):
        """Rebuild mode list, overlay toggles, legend and note for the current tab."""
        spec = self.current_view()
        mode, overlays = self._view_state[spec.id]
        self.mode_box.blockSignals(True)
        self.mode_box.clear()
        for option in spec.modes:
            self.mode_box.addItem(option.title, option.id)
        index = max(0, self.mode_box.findData(mode))
        self.mode_box.setCurrentIndex(index)
        self.mode_box.blockSignals(False)
        while self.overlay_row.count():
            item = self.overlay_row.takeAt(0)
            widget = item.widget()
            if widget is not None:
                widget.setParent(None)
                widget.deleteLater()
        for option in spec.overlays:
            box = QCheckBox(option.title)
            box.setChecked(option.id in overlays)
            box.toggled.connect(lambda on, oid=option.id: self._on_overlay_toggled(oid, on))
            self.overlay_row.addWidget(box)
        note = spec.note
        if spec.id in self.ICE_VIEWS:
            from ..world_tools import ice_completion_pending

            if ice_completion_pending(self.project):
                note += ("  ·  Ледники посчитаны быстро (5 000 лет разгона): «Мир → Ледники: "
                         "полный расчёт»")  # fmt: skip
        self.note.setText(note)
        self.month_box.setVisible(bool(getattr(spec, "months", False)))
        self._apply_view()

    def _on_mode_changed(self, _index):
        spec = self.current_view()
        if self.mode_box.currentData() is not None:
            self._view_state[spec.id] = (self.mode_box.currentData(), self._view_state[spec.id][1])
            self._apply_view()

    def _on_overlay_toggled(self, overlay_id: str, on: bool):
        spec = self.current_view()
        mode, overlays = self._view_state[spec.id]
        (overlays.add if on else overlays.discard)(overlay_id)
        self._apply_view()

    LANDSCAPE_VIEWS = ("landscapes", "natural_regions", "coasts_marine")

    def _atlas_views_missing(self, spec, mode) -> list:
        """Atlas views a landscape tab needs that are not cached yet."""
        if spec.id not in self.LANDSCAPE_VIEWS or self.project is None:
            return []
        if getattr(self.project, "biomes", None) is None:
            return []
        from ..landscape import cached_atlas

        need = ["actual"] + (["potential"] if mode == "potential" else [])
        return [v for v in need if cached_atlas(self.project, v) is None]

    def _civ_missing(self, spec) -> bool:
        """A civilization tab whose analysis is not cached yet."""
        if not spec.id.startswith("civ_") or self.project is None:
            return False
        from ..civ import available, cached_analysis

        return available(self.project)[0] and cached_analysis(self.project) is None

    def _build_civ_then_apply(self, open_dialog: bool = False):
        """Build the civilization analysis in the background (progress, cancel); the map
        keeps its last valid state until the finished analysis is swapped in whole."""
        if getattr(self, "_civ_worker", None) is not None:
            return
        from ..civ import analyze, settings, store_analysis

        project = self.project
        month = settings(project)["month"]

        def job(report):
            return analyze(project, month=month, report=report)

        dlg = QProgressDialog("Расчёт цивилизационного потенциала…", "Отмена", 0, 1000, self)
        dlg.setWindowTitle("Цивилизационный потенциал (6.0.1)")
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        worker = Worker(job, self)
        self._civ_worker = worker
        names = {"adapter": "чтение мира", "topology": "граф движения",
                 "habitat_water": "обитаемость и вода", "livelihood": "хозяйство",
                 "water_access": "доступ к воде", "origin": "экран среды",
                 "energy": "энергия", "factors": "факторы"}  # fmt: skip

        def on_progress(stage, frac):
            dlg.setLabelText(f"Цивилизационный потенциал: {names.get(stage, stage)}…")
            dlg.setValue(int(1000 * frac))

        def done():
            self._civ_worker = None
            dlg.close()

        def ok(result):
            done()
            if self.project is project:
                store_analysis(project, result)
                self._apply_view()
                if open_dialog:
                    self.open_civ_dialog()

        def cancelled():
            done()
            self.statusBar().showMessage("Расчёт отменён: карта не изменилась", 6000)

        def failed(msg):
            done()
            QMessageBox.warning(self, "Цивилизационный потенциал", msg)

        worker.progress.connect(on_progress)
        worker.succeeded.connect(ok)
        worker.cancelled.connect(cancelled)
        worker.failed.connect(failed)
        dlg.canceled.connect(worker.cancel)
        worker.start()

    def open_civ_dialog(self):
        from ..civ import available, cached_analysis

        if self.project is None or not available(self.project)[0]:
            QMessageBox.information(self, "Цивилизационный потенциал",
                                    "Нужны гидрология, почвы 4.5, топоклимат 4.7 и "
                                    "биомы 5.0 этого мира.")  # fmt: skip
            return
        ana = cached_analysis(self.project)
        if ana is None:
            self._build_civ_then_apply(open_dialog=True)
            return
        from .civ_dialog import CivDialog

        dlg = CivDialog(self.project, ana, self)
        dlg.settingsChanged.connect(self._apply_view)
        dlg.show()
        self._civ_dialog = dlg

    def _geomorph_missing(self, spec) -> bool:
        if spec.id != "geomorphology" or self.project is None:
            return False
        if not spec.availability(self.project)[0]:
            return False
        from ..geomorphology import get_analysis, surface_of

        _mode, overlays = self._view_state[spec.id]
        return get_analysis(self.project, surface_of(self.project, overlays)) is None

    def _build_geomorph_then_apply(self):
        """Analytical geomorphology in the background (progress, cancel); read-only."""
        if getattr(self, "_geomorph_worker", None) is not None:
            return
        from ..geomorphology import ensure_full, surface_of

        project = self.project
        surf = surface_of(project)
        dlg = QProgressDialog("Геоморфологический анализ…", "Отмена", 0, 1000, self)
        dlg.setWindowTitle("Геоморфология")
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        worker = Worker(lambda report: ensure_full(project, report=report, surface=surf), self)
        self._geomorph_worker = worker

        def on_progress(stage, frac):
            dlg.setLabelText(f"Геоморфология: {stage}…")
            dlg.setValue(int(1000 * frac))

        def done():
            self._geomorph_worker = None
            dlg.close()

        def ok(_res):
            done()
            if self.project is project:  # a new world meanwhile: never apply a stale result
                self._apply_view()

        def cancelled():
            done()
            self.statusBar().showMessage("Анализ рельефа отменён: карта не изменилась", 6000)

        def failed(msg):
            done()
            QMessageBox.warning(self, "Геоморфология", msg)

        worker.progress.connect(on_progress)
        worker.succeeded.connect(ok)
        worker.cancelled.connect(cancelled)
        worker.failed.connect(failed)
        dlg.canceled.connect(worker.cancel)
        worker.start()

    def _natural_atlas_missing(self, spec) -> bool:
        if spec.id != "natural_atlas" or self.project is None:
            return False
        if not spec.availability(self.project)[0]:
            return False
        from ..atlas import get_atlas

        return get_atlas(self.project) is None

    def _build_natural_atlas_then(self, then):
        """Natural atlas (ATL) in the background with progress and cancel; read-only: the
        world is never changed, a cancel leaves the map as it was."""
        if getattr(self, "_natural_atlas_worker", None) is not None:
            return
        from ..atlas import ensure_atlas

        project = self.project
        dlg = QProgressDialog("Природный атлас…", "Отмена", 0, 1000, self)
        dlg.setWindowTitle("Природный атлас")
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        worker = Worker(
            lambda report: ensure_atlas(project, report=lambda f, t: report(t, f)), self
        )
        self._natural_atlas_worker = worker

        def on_progress(stage, frac):
            dlg.setLabelText(f"Природный атлас: {stage}…")
            dlg.setValue(int(1000 * frac))

        def done():
            self._natural_atlas_worker = None
            dlg.close()

        def ok(_res):
            done()
            if self.project is project:  # a new world meanwhile: never apply a stale result
                then()

        def cancelled():
            done()
            self.statusBar().showMessage("Природный атлас не построен: отменено", 6000)

        def failed(msg):
            done()
            QMessageBox.warning(self, "Природный атлас", msg)

        worker.progress.connect(on_progress)
        worker.succeeded.connect(ok)
        worker.cancelled.connect(cancelled)
        worker.failed.connect(failed)
        dlg.canceled.connect(worker.cancel)
        worker.start()

    def open_natural_atlas(self, feature=None):
        """Window «Природный атлас» (ATL-08); ``feature``: id or index to open at once."""
        if self.project is None or getattr(self.project, "hydro", None) is None:
            QMessageBox.information(self, "Природный атлас", "Сначала создайте мир.")
            return
        from ..atlas import get_atlas

        if get_atlas(self.project) is None:
            self._build_natural_atlas_then(lambda: self.open_natural_atlas(feature))
            return
        from .natural_atlas_dialog import NaturalAtlasDialog

        dlg = getattr(self, "_natural_atlas_dialog", None)
        if dlg is None or dlg.project is not self.project:
            if dlg is not None:
                dlg.close()
            dlg = NaturalAtlasDialog(self.project, self)
            dlg.featureChosen.connect(self._show_atlas_feature)
            dlg.hexChosen.connect(lambda c, r: self.view.zoom_to_hex(c, r))
            self._natural_atlas_dialog = dlg
        if feature is not None:
            dlg.open_feature(feature)
        dlg.show()
        dlg.raise_()

    def _show_atlas_feature(self, idx: int, zoom: bool):
        self.view.set_feature_selection(None if idx < 0 else idx, zoom=zoom)

    def _hazards_missing(self, spec) -> list:
        """Hazard-atlas parts a hazard tab needs that are not computed yet."""
        from ..hazards.views_hazards import VIEW_PARTS

        if spec.id not in VIEW_PARTS or self.project is None:
            return []
        if not spec.availability(self.project)[0]:
            return []
        from ..hazards.atlas import cached

        return [p for p in VIEW_PARTS[spec.id] if cached(self.project, p) is None]

    def _build_hazards_then_apply(self, parts, then=None):
        """Compute the hazard atlas parts in the background (progress, cancel); the world
        itself is never changed, only the atlas cache of the project is filled."""
        if getattr(self, "_hazard_worker", None) is not None:
            return
        from ..hazards.atlas import atlas

        project = self.project
        names = {"volcano": "вулканы и пеплопады", "climate": "сезонный паспорт",
                 "cyclones": "тропические циклоны", "convection": "грозы",
                 "seismic": "землетрясения и цунами", "dust": "пыль",
                 "extra": "паводки, оползни, пожары"}  # fmt: skip

        def job(report):
            for i, part in enumerate(parts):
                atlas(project, part, report=lambda f, i=i, part=part: report(
                    part, (i + f) / len(parts)))  # fmt: skip
            return True

        dlg = QProgressDialog("Расчёт атласа природных опасностей…", "Отмена", 0, 1000, self)
        dlg.setWindowTitle("Природные опасности")
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        worker = Worker(job, self)
        self._hazard_worker = worker

        def on_progress(stage, frac):
            dlg.setLabelText(f"Природные опасности: {names.get(stage, stage)}…")
            dlg.setValue(int(1000 * frac))

        def done():
            self._hazard_worker = None
            dlg.close()

        def ok(_result):
            done()
            if self.project is project:
                (then or self._apply_view)()

        def cancelled():
            done()
            self.statusBar().showMessage("Расчёт опасностей отменён: карта не изменилась", 6000)

        def failed(msg):
            done()
            QMessageBox.warning(self, "Природные опасности", msg)

        worker.progress.connect(on_progress)
        worker.succeeded.connect(ok)
        worker.cancelled.connect(cancelled)
        worker.failed.connect(failed)
        dlg.canceled.connect(worker.cancel)
        worker.start()

    def _build_atlas_then_apply(self, views_needed):
        """Build the atlas in the background (progress, cancel); the map keeps showing the
        last valid state until the new atlas is swapped in whole (TZ 6.1 §§14-16)."""
        if getattr(self, "_atlas_worker", None) is not None:
            return
        from ..landscape import build_for, store_atlas

        project = self.project

        def job(report):
            out = {}
            for i, v in enumerate(views_needed):

                def sub(stage, frac, i=i):
                    report(stage, (i + frac) / len(views_needed))

                out[v] = build_for(project, v, report=sub)
            return out

        dlg = QProgressDialog("Расчёт ландшафтного атласа…", "Отмена", 0, 1000, self)
        dlg.setWindowTitle("Ландшафты (6.1)")
        dlg.setMinimumDuration(0)
        dlg.setWindowModality(Qt.WindowModality.WindowModal)
        worker = Worker(job, self)
        self._atlas_worker = worker
        names = {"landscape_hydrography": "реки", "landscape_morphometry": "рельеф",
                 "landscape_axes": "оси природы", "landscape_classes": "классы",
                 "landscape_composition": "состав гексов", "landscape_regions": "районирование",
                 "landscape_thematic": "тематические связи"}  # fmt: skip

        def on_progress(stage, frac):
            dlg.setLabelText(f"Расчёт ландшафтного атласа: {names.get(stage, stage)}…")
            dlg.setValue(int(1000 * frac))

        def done():
            self._atlas_worker = None
            dlg.close()

        def ok(result):
            done()
            if self.project is project:
                for v, a in result.items():
                    store_atlas(project, v, a)
                self._apply_view()

        def cancelled():
            done()
            self.statusBar().showMessage("Расчёт атласа отменён: карта не изменилась", 6000)

        def failed(msg):
            done()
            QMessageBox.warning(self, "Ландшафты", msg)

        worker.progress.connect(on_progress)
        worker.succeeded.connect(ok)
        worker.cancelled.connect(cancelled)
        worker.failed.connect(failed)
        dlg.canceled.connect(worker.cancel)
        worker.start()

    #: tabs that show the ice itself: opening one on a world with the fast ice spin-up
    #: offers the full calculation (once per world)
    ICE_VIEWS = ("ice_sheets", "cryosphere")

    def _maybe_offer_full_ice(self, spec):
        from ..world_tools import ice_completion_pending

        p = self.project
        if spec.id not in self.ICE_VIEWS or p is None or getattr(self, "_worker", None):
            return
        if getattr(self, "_ice_offered_for", None) is p or not ice_completion_pending(p):
            return
        self._ice_offered_for = p
        ans = QMessageBox.question(
            self,
            "Ледники: быстрый расчёт",
            "Ледники этого мира посчитаны быстро: 5 000 лет разгона, а не до равновесия. "
            "Щиты и ледники могут быть чуть тоньше и меньше итоговых.\n\n"
            "Посчитать их полностью сейчас? Рельеф, климат и реки возьмутся готовыми; "
            "ледники, биомы, почвы, ресурсы и природа пересчитаются. На большом ледниковом "
            "мире это может занять десятки минут.\n\n"
            "Позже: «Мир → Ледники: полный расчёт».",
        )
        if ans == QMessageBox.StandardButton.Yes:
            self.complete_ice()

    def complete_ice(self):
        """The full ice spin-up of a world built with the fast one, and every stage after it;
        the stages before the ice are reused. The map keeps the quick world until the full
        one is ready (cancel keeps it)."""
        from ..world_tools import complete_ice, ice_completion_pending

        p = self.project
        if p is None:
            return
        if not ice_completion_pending(p):
            mode = getattr(p.config.earth, "ice_spinup", "full")
            QMessageBox.information(
                self,
                "Ледники: полный расчёт",
                "Ледники этого мира уже посчитаны до равновесия."
                if mode == "full"
                else "Ледники этого мира дошли до равновесия уже в быстром расчёте: "
                "полный расчёт их не изменит.",
            )
            return
        self._ice_offered_for = p
        previous = p

        def done(project):
            self._show_project(project, "Ледники посчитаны полностью")
            self._remember_world(project, stage_depth(project))

        self._run(
            lambda progress: complete_ice(previous, progress=progress),
            done,
            through=stage_depth(previous),
            hexes=previous.config.width * previous.config.height,
            title=f"Ледники: полный расчёт «{previous.config.seed}»",
        )

    def _apply_view(self):
        spec = self.current_view()
        mode, overlays = self._view_state[spec.id]
        self._maybe_offer_full_ice(spec)
        missing = self._atlas_views_missing(spec, mode)
        if missing:
            self._build_atlas_then_apply(missing)
            return
        if self._civ_missing(spec):
            self._build_civ_then_apply()
            return
        if self._geomorph_missing(spec):
            self._build_geomorph_then_apply()
            return
        if self._natural_atlas_missing(spec):
            self._build_natural_atlas_then(self._apply_view)
            return
        haz = self._hazards_missing(spec)
        if haz:
            self._build_hazards_then_apply(haz)
            return
        if getattr(spec, "months", False):
            overlays = set(overlays) | {f"month:{int(self.month_box.currentData() or 0)}"}
        sel = getattr(self, "_hazard_sel", None)
        if spec.id == "hazards_volcanic" and sel is not None:
            overlays = set(overlays) | {f"sel:{sel[0]},{sel[1]}"}
        self.view.set_view(spec.id, mode, overlays)
        ok, reason = spec.availability(self.project)
        needs_v2 = self.project is not None and spec.stage == "v2" and self.project.geo is None
        self.v2_button.setVisible(needs_v2)
        if ok and spec.legend is not None:
            rows = []
            for item in spec.legend(self.project, mode):
                if item.color is None:
                    rows.append(item.label)
                else:
                    r, g, b = (int(v) for v in item.color)
                    rows.append(f"<span style='color:rgb({r},{g},{b})'>■</span> {item.label}")
            self.legend.setText("<br>".join(rows))
        else:
            self.legend.setText(reason if self.project is not None else "Нет проекта")
        self.png_btn.setEnabled(ok and self._worker_idle())

    # -- config ------------------------------------------------------------
    def build_config(self) -> Config:
        base = self.project.config if self.project is not None else Config()
        config = replace(
            base,
            seed=self.seed.text().strip(),
            width=self.width_box.value(),
            height=self.height_box.value(),
            hex_spacing_km=self.hex_km.value(),
            mode=self.mode.currentText(),
            viewport_origin_km=(self.origin_x.value(), self.origin_y.value()),
            simulation_bounds_km=None,
            plates=replace(
                base.plates,
                count="auto" if self.auto_plates.isChecked() else self.plate_count.value(),
                profile=self.profile.currentText(),
            ),
            continents=replace(
                base.continents,
                continent_profile=self.continent_profile.currentText(),
                major_landmass_count=(
                    "auto" if self.auto_major.isChecked() else self.major_count.value()
                ),
                continent_size_variety=self.size_variety.value(),
                coast_irregularity=self.coast_irregularity.value(),
            ),
            relief=replace(base.relief, relief_strength=self.relief_strength.value()),
            sea=self._sea_params(base.sea),
            history=replace(
                base.history,
                enabled=self.history_on.isChecked(),
                duration_ma=self.duration.value(),
                time_step_ma=self.time_step.value(),
                intensity=self.history_profile.currentText(),
                uplift_scale=self.uplift_scale.value(),
                erosion_intensity=self.erosion.value(),
                hotspot_density=self.hotspots.value(),
                epoch="final",
            ),
            mountains=replace(base.mountains, detail=self.mountain_detail.value()),
        )
        config = self._v4_params(config)
        if self.pin_world.isChecked() and self.project is not None:
            g = self.project.geometry
            config = replace(
                config,
                seed=self.project.config.seed,
                simulation_bounds_km=tuple(g.simulation_bounds.as_list()),
                plates=replace(self.project.config.plates, count=g.plate_count),
            )
        return config

    def _v4_params(self, config: Config) -> Config:
        erosion_on = self.erosion_ma.value() > 0.0
        return replace(
            config,
            climate=replace(
                config.climate,
                profile=self.climate_profile.currentText(),
                latitude_center_deg=self.latitude.value(),
                km_per_degree=self.km_per_degree.value(),
                latitude_layout=self.latitude_layout.currentData() or "custom",
                temperature_offset_c=self.temperature_offset.value(),
                precipitation_scale=self.precipitation_scale.value(),
                wind_strength=self.wind_strength.value(),
            ),
            hydrology=replace(
                config.hydrology,
                river_min_discharge_m3_s=self.river_threshold.value(),
                routing=self.routing.currentText(),
            ),
            erosion=replace(
                config.erosion,
                enabled=erosion_on,
                duration_ma=self.erosion_ma.value() if erosion_on else config.erosion.duration_ma,
                steps=self.erosion_steps.value(),
            ),
        )

    def _through(self) -> str:
        return "v50" if self.v4_on.isChecked() else "v3"  # v4 .. v4.7 + v5.0 biomes

    def _sea_params(self, base: SeaParams) -> SeaParams:
        return replace(
            base,
            sea_mode=self.sea_mode.currentData(),
            target_land_fraction=self.land_fraction.value(),
            fixed_sea_level_m=self.sea_level.value(),
        )

    # -- background work ---------------------------------------------------
    def _worker_idle(self) -> bool:
        return self._worker is None or not self._worker.isRunning()

    def _set_busy(self, busy: bool):
        for w in (self.generate_btn, self.open_btn, self.v2_button, self.new_world_btn):
            w.setEnabled(not busy)
        has_v3 = self.project is not None and self.project.hist is not None
        self.v4_btn.setEnabled(not busy and has_v3)
        has = self.project is not None
        self.save_btn.setEnabled(not busy and has)
        self.png_all_btn.setEnabled(not busy and has)
        self.png_btn.setEnabled(not busy and has)
        self.sea_btn.setEnabled(not busy and has and self.project.geo is not None)
        self.epoch_btn.setEnabled(not busy and has and self.project.hist is not None)
        self.cancel_btn.setEnabled(busy)
        self.progress.setVisible(busy)

    def _run(self, job, on_done, through: str | None = None, hexes: int | None = None,
             title: str = "Генерация мира"):  # fmt: skip
        from ..progress import ProgressTracker
        from .progress_dialog import ProgressDialog

        self._set_busy(True)
        self.progress.setValue(0)
        self._tracker = None
        self._progress_dialog = None
        if through is not None:
            self._tracker = ProgressTracker(through, hexes or 10_000)
            self._progress_dialog = ProgressDialog(title, self._tracker, self)
            self._progress_dialog.cancel_requested.connect(self.cancel_generation)
            self._progress_dialog.show()
        worker = Worker(job, self)
        worker.progress.connect(self._on_progress)
        worker.succeeded.connect(on_done)
        worker.failed.connect(self._on_failed)
        worker.cancelled.connect(self._on_cancelled)
        worker.finished.connect(self._on_worker_finished)
        self._worker = worker
        worker.start()

    def _on_worker_finished(self):
        dlg = getattr(self, "_progress_dialog", None)
        if dlg is not None:
            dlg.finish()
            self._progress_dialog = None
        # the finished job's closure holds the previous project (the reuse source): drop it
        # so the old world can be freed now, not at the next generation
        w = self._worker
        self._worker = None
        if w is not None:
            w._job = None
            w.deleteLater()
        import gc

        gc.collect()
        self._set_busy(False)
        self._apply_view()

    def _on_progress(self, stage: str, fraction: float):
        from ..progress import format_seconds

        dlg = getattr(self, "_progress_dialog", None)
        tracker = getattr(self, "_tracker", None)
        if dlg is not None:
            dlg.report(stage, fraction)
        if tracker is not None:
            st = tracker.state()
            self.progress.setValue(int(1000 * st.overall))
            self.statusBar().showMessage(
                f"Генерация: {st.title}… прошло {format_seconds(st.elapsed_s)}, "
                f"осталось ~{format_seconds(st.eta_s)}"
            )
            return
        key = stage.partition("@")[0]
        self.progress.setValue(int(1000 * fraction))
        self.statusBar().showMessage(f"Генерация: {STAGE_TITLES.get(key, key)}…")

    def _on_failed(self, message: str):
        self.statusBar().showMessage("Ошибка; прежние данные сохранены")
        QMessageBox.critical(self, "HexWorld - ошибка", message)

    def _on_cancelled(self):
        self.statusBar().showMessage("Генерация отменена; прежние данные не изменены")

    def cancel_generation(self):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self.statusBar().showMessage("Отмена после текущей стадии…")

    # -- actions -----------------------------------------------------------
    def new_world(self, config: Config | None = None, through: str | None = None):
        """The world settings window; generates with its settings on «Старт»."""
        from .world_settings import WorldSettingsDialog

        if not self._worker_idle():
            return
        base = config
        if base is None:
            try:
                base = self.build_config()
            except ValueError:
                base = self.project.config if self.project is not None else Config()
        current = self.project.config if self.project is not None else None
        dlg = WorldSettingsDialog(base, through or self._through(), self, current=current)
        if config is not None:
            dlg.seed_lock.setChecked(True)
        self._settings_dialog = dlg
        if not dlg.exec() or not dlg.start or dlg.config is None:
            return
        self._rebuild_tabs()
        self._refresh_view_controls()
        self.generate_with(dlg.config, dlg.through)

    # -- library, batch, globe, export -------------------------------------------------
    @property
    def library(self):
        if getattr(self, "_library", None) is None:
            from ..world_library import WorldLibrary

            self._library = WorldLibrary()
        return self._library

    def _remember_world(self, project: Project, through: str):
        try:
            self.library.add(project, through)
        except Exception as exc:  # noqa: BLE001 - the history is a convenience
            self.statusBar().showMessage(f"Мир не добавлен в «Мои миры»: {exc}")

    def open_library(self):
        from ..world_tools import parse_world_code
        from .worlds_dialogs import LibraryDialog

        self.library.load()
        dlg = LibraryDialog(self.library, self)
        if not dlg.exec() or dlg.entry is None:
            return
        try:
            config, through = parse_world_code(dlg.entry["code"])
        except ValueError as exc:
            QMessageBox.warning(self, "Мои миры", str(exc))
            return
        if dlg.action == "generate":
            self.generate_with(config, through)
        else:
            self.new_world(config, through)

    def open_batch(self):
        from .. import settings_schema as ss
        from .worlds_dialogs import BatchDialog

        try:
            base = self.project.config if self.project is not None else self.build_config()
        except ValueError:
            base = Config()
        dlg = BatchDialog(
            ss.values_from_config(base), base.seed, ss.default_locked(), self.library, self
        )
        if not dlg.exec() or dlg.config is None:
            return
        if dlg.action == "generate":
            self.generate_with(dlg.config, self._through())
        else:
            self.new_world(dlg.config)

    def open_globe(self):
        from .worlds_dialogs import GlobeDialog

        if self.project is None:
            self.statusBar().showMessage("Сначала создайте или откройте мир")
            return
        self._globe = GlobeDialog(self.project, self)
        self._globe.show()

    def export_game(self):
        from ..export_game import export_game

        if self.project is None:
            self.statusBar().showMessage("Сначала создайте или откройте мир")
            return
        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта мира для игр")
        if not folder:
            return
        out = Path(folder) / f"HexWorld_{self.project.config.seed}"
        try:
            files = export_game(self.project, out)
        except Exception as exc:  # noqa: BLE001 - shown to the user
            QMessageBox.critical(self, "Экспорт", f"Не удалось: {exc}")
            return
        QMessageBox.information(
            self,
            "Экспорт для игр",
            f"Записано файлов: {len(files)} в папку\n{out}\n\nКак импортировать в Unity, "
            "Unreal, Godot — в файле ИМПОРТ.txt.",
        )

    def compare_with_library(self):
        """Compare the world on screen with one from «Мои миры»."""
        from PySide6.QtWidgets import QInputDialog

        from ..world_tools import world_summary
        from .worlds_dialogs import CompareDialog, _entry_pixmap, _pixmap

        if self.project is None:
            self.statusBar().showMessage("Сначала создайте или откройте мир")
            return
        self.library.load()
        entries = self.library.entries
        if not entries:
            QMessageBox.information(self, "Сравнение", "В «Моих мирах» пока ничего нет.")
            return
        names = [f"{e['title']} — {e['created']}" for e in entries]
        name, ok = QInputDialog.getItem(
            self, "Сравнение", "С каким миром сравнить:", names, 0, False
        )
        if not ok:
            return
        e = entries[names.index(name)]
        from ..world_tools import thumbnail

        here = (
            f"Текущий: {self.project.config.seed}",
            world_summary(self.project),
            _pixmap(thumbnail(self.project, "biomes", 440)),
        )
        CompareDialog([here, (e["title"], e.get("summary", {}), _entry_pixmap(self.library, e))],
                      self).exec()  # fmt: skip

    def _reuse_for(self, config: Config):
        """The previous project as a source of unchanged stages, or ``None`` when the new world
        is another world (seed, size, hex, mode): then the arrays the previous project keeps only
        for reuse are released *before* the run, so two large worlds never sit in memory at once
        (on a 1000×800 world that pushed the second generation into swap: up to an hour)."""
        prev = self.project
        if prev is None:
            return None
        a, b = prev.config, config
        same = (a.seed, a.width, a.height, a.hex_spacing_km, a.mode) == \
            (b.seed, b.width, b.height, b.hex_spacing_km, b.mode)  # fmt: skip
        if same:
            return prev
        release_reuse_cache(prev)
        return None

    def generate_with(self, config: Config, through: str = "v50"):
        from ..genlog import Recorder

        previous = self._reuse_for(config)
        rec = Recorder()
        self._ensure_generation_log_dir()

        def done(project):
            rec.finish()
            self._show_project(project, "Сгенерировано", sync_form=True)
            self._remember_world(project, through)
            self._write_generation_log(project, rec, through)

        self._run(
            lambda progress: _with_names(
                generate(config, progress=rec.wrap(progress), reuse=previous, through=through)
            ),
            done,
            through=through,
            hexes=config.width * config.height,
            title=f"Генерация мира «{config.seed}» ({config.width}×{config.height})",
        )

    def start_generation(self):
        try:
            config = self.build_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры", str(exc))
            return
        from ..genlog import Recorder

        previous = self._reuse_for(config)
        through = self._through()
        rec = Recorder()
        self._ensure_generation_log_dir()

        def done(project):
            rec.finish()
            self._show_project(project, "Сгенерировано")
            self._remember_world(project, through)
            self._write_generation_log(project, rec, through)

        self._run(
            lambda progress: _with_names(
                generate(config, progress=rec.wrap(progress), reuse=previous, through=through)
            ),
            done,
            through=through,
            hexes=config.width * config.height,
            title=f"Генерация мира «{config.seed}»",
        )

    def apply_v4(self):
        """Recompute climate, hydrology and erosion only; v1-v3 are reused as they are."""
        if self.project is None or self.project.hist is None:
            return
        try:
            config = self._v4_params(self.project.config)
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры", str(exc))
            return
        previous = self.project
        self._run(
            lambda progress: generate(config, progress=progress, reuse=previous, through="v50"),
            lambda project: self._show_project(project, "Климат, реки и эрозия пересчитаны"),
        )

    def apply_sea_level(self):
        """Recompute land / landmasses / shelf only; everything else is reused."""
        if self.project is None or self.project.geo is None:
            return
        try:
            config = replace(self.project.config, sea=self._sea_params(self.project.config.sea))
        except ValueError as exc:
            QMessageBox.warning(self, "Параметры", str(exc))
            return
        previous = self.project
        self._run(
            lambda progress: generate(
                config, progress=progress, reuse=previous, through=stage_depth(previous)
            ),
            lambda project: self._show_project(project, "Уровень моря применён"),
        )

    def apply_epoch(self):
        """Build the layers of another stored snapshot; the history itself is reused."""
        if self.project is None or self.project.hist is None:
            return
        when = self.epoch_box.currentData()
        if when is None:
            return
        config = replace(
            self.project.config, history=replace(self.project.config.history, epoch=float(when))
        )
        previous = self.project
        self._run(
            lambda progress: generate(
                config, progress=progress, reuse=previous, through=stage_depth(previous)
            ),
            lambda project: self._show_project(project, f"Снимок t = {when:g} млн лет"),
        )

    # -- saved worlds ------------------------------------------------------------------
    def save_world(self):
        from .. import saved_worlds as sw
        from .saved_dialogs import SaveWorldDialog

        if self.project is None:
            self.save_world_code()
            return
        dlg = SaveWorldDialog(self.project.config.seed, True, self)
        if not dlg.exec():
            return
        project, title = self.project, dlg.title.text()
        with_data, notes = dlg.with_data.isChecked(), dlg.notes.toPlainText()
        through = self._project_through(project)
        self._run(
            lambda _p: sw.save_world(
                project, title, through=through, with_data=with_data, notes=notes
            ),  # fmt: skip
            lambda folder: (
                sw.remember_recent(folder),
                self.statusBar().showMessage(f"Мир сохранён: {folder}"),
            ),  # fmt: skip
        )

    def save_world_code(self):
        from .. import saved_worlds as sw

        try:
            config = self.project.config if self.project is not None else self.build_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Сохранить", str(exc))
            return
        title, ok = QInputDialog.getText(self, "Сохранить сид и настройки", "Название:",
                                         text=config.seed)  # fmt: skip
        if not ok:
            return
        through = self._project_through(self.project) if self.project is not None else "v50"
        folder = sw.save_code(config, title, through=through)
        sw.remember_recent(folder)
        self.statusBar().showMessage(f"Сохранено: {folder}")

    @staticmethod
    def _project_through(project) -> str:
        try:
            return stage_depth(project)
        except Exception:  # noqa: BLE001
            return "v50"

    def copy_world_code(self):
        from ..world_tools import world_code

        try:
            config = self.project.config if self.project is not None else self.build_config()
        except ValueError as exc:
            QMessageBox.warning(self, "Код мира", str(exc))
            return
        through = self._project_through(self.project) if self.project is not None else "v50"
        code = world_code(config, through)
        QGuiApplication.clipboard().setText(code)
        self.statusBar().showMessage(f"Код мира скопирован: {code}")

    def open_world_code(self):
        from ..world_tools import is_world_code, parse_world_code

        text = QGuiApplication.clipboard().text().strip()
        code, ok = QInputDialog.getText(self, "Мир по коду", "Код мира (HW2-…):",
                                        text=text if is_world_code(text) else "")  # fmt: skip
        if not ok or not code.strip():
            return
        try:
            config, through = parse_world_code(code)
        except ValueError as exc:
            QMessageBox.warning(self, "Код мира", str(exc))
            return
        self.new_world(config, through)

    def open_saved_worlds(self):
        from .saved_dialogs import SavedWorldsDialog

        dlg = SavedWorldsDialog(self)
        if dlg.exec() and dlg.meta is not None:
            self._open_saved(dlg.meta["folder"], dlg.action)

    def _open_saved(self, folder: str, action: str = "open"):
        from .. import saved_worlds as sw
        from ..world_tools import parse_world_code

        meta = sw.read_meta(folder)
        if meta is None:
            QMessageBox.warning(self, "Сохранённые миры", f"Не найден мир в папке {folder}")
            return
        try:
            config, through = parse_world_code(meta["code"])
        except ValueError as exc:
            QMessageBox.warning(self, "Сохранённые миры", str(exc))
            return
        sw.remember_recent(folder)
        if action == "settings":
            self.new_world(config, through)
        elif action == "open" and (Path(folder) / "project" / "manifest.json").exists():
            self.load_path(str(Path(folder) / "project"))
        else:
            self.generate_with(config, through)

    def _fill_recent(self):
        from .. import saved_worlds as sw

        self.recent_menu.clear()
        items = sw.recent_worlds()
        if not items:
            a = self.recent_menu.addAction("(пусто)")
            a.setEnabled(False)
            return
        for folder in items:
            meta = sw.read_meta(folder) or {}
            a = self.recent_menu.addAction(meta.get("title", folder.name))
            a.triggered.connect(lambda _c=False, f=str(folder): self._open_saved(f, "open"))

    def open_project(self):
        path = QFileDialog.getExistingDirectory(self, "Открыть проект HexWorld")
        if path:
            self.load_path(path)

    def load_path(self, path: str):
        self._run(
            lambda _progress: load_project(path),
            lambda project: self._show_project(project, f"Открыт {path}", sync_form=True),
        )

    def save_project(self):
        if self.project is None:
            return
        path = QFileDialog.getExistingDirectory(self, "Папка для сохранения проекта")
        if not path:
            return
        try:
            save_project(self.project, path)
        except Exception as exc:
            QMessageBox.critical(self, "Сохранение", str(exc))
            return
        self.statusBar().showMessage(f"Сохранено в {path}")

    def export_png(self):
        if self.project is None:
            return
        spec = self.current_view()
        mode, overlays = self._view_state[spec.id]
        path, _ = QFileDialog.getSaveFileName(
            self, "Экспорт PNG", f"view_{spec.id}_{mode}.png", "PNG (*.png)"
        )
        if path:
            image = views.render_view_image(self.project, spec.id, mode, overlays)
            render.write_png(Path(path), image)
            self.statusBar().showMessage(f"Изображение сохранено: {path}")

    def _report_context(self) -> dict:
        from ..world_tools import world_code

        out = {}
        if self.project is not None:
            try:
                out["code"] = world_code(self.project.config, self._project_through(self.project))
            except Exception:  # noqa: BLE001
                pass
            spec = self.current_view()
            mode, _ov = self._view_state.get(spec.id, ("", frozenset()))
            mode_title = next((o.title for o in spec.modes if o.id == mode), mode)
            same = not mode_title or mode_title == spec.title
            out["view"] = spec.title + ("" if same else f" — {mode_title}")
        return out

    # -- automatic generation log ---------------------------------------------------------
    def choose_generation_log_dir(self) -> Path | None:
        from .. import saved_worlds as sw

        start = sw.generation_log_dir() or sw.default_generation_log_dir()
        folder = QFileDialog.getExistingDirectory(self, "Папка логов генерации", str(start))
        if not folder:
            return None
        sw.set_generation_log_dir(folder)
        prefs = sw.load_prefs()
        prefs["generation_log_asked"] = True
        sw.save_prefs(prefs)
        self.statusBar().showMessage(f"Логи генерации записываются в {folder}")
        return Path(folder)

    def _ensure_generation_log_dir(self):
        """Ask once (on the first generation) where the logs go; never again after that."""
        from .. import saved_worlds as sw

        if sw.generation_log_dir() is not None or os.environ.get("HEXWORLD_NO_GENLOG_PROMPT"):
            return
        prefs = sw.load_prefs()
        if prefs.get("generation_log_asked"):
            return
        prefs["generation_log_asked"] = True
        sw.save_prefs(prefs)
        ans = QMessageBox.question(
            self,
            "Лог генерации",
            "Записывать после каждой генерации лог мира (версии, код мира, время стадий, "
            "память, предупреждения, статистика слоёв, полярные районы) в выбранную папку?\n\n"
            "Папка выбирается один раз; поменять её или выключить запись — "
            "«Вид → Папка логов генерации…».",
        )
        if ans == QMessageBox.StandardButton.Yes:
            if self.choose_generation_log_dir() is None:
                sw.set_generation_log_dir(None)
        else:
            sw.set_generation_log_dir(None)

    def _warm_caches(self, project) -> None:
        if os.environ.get("HEXWORLD_NO_WARMUP"):
            return
        jobs = [j for j in getattr(self, "_warm_jobs", []) if j.isRunning()]
        job = _WarmJob(project, self)
        job.finished.connect(job.deleteLater)
        job.finished.connect(lambda p=project: self._after_warmup(p))
        jobs.append(job)
        self._warm_jobs = jobs
        job.start(QThread.LowPriority)

    def _after_warmup(self, project) -> None:
        """Refresh the open hex panel once the derived caches (geomorphology) are ready."""
        if project is not self.project:
            return
        if self.view.selected_hex is not None and self.hex_dock.isVisible():
            self.show_hex_panel(*self.view.selected_hex)

    def _write_generation_log(self, project, recorder, through):
        from .. import saved_worlds as sw

        folder = sw.generation_log_dir()
        if folder is None:
            return
        job = _GenLogJob(project, folder, recorder, through, self)
        job.written.connect(self._on_generation_log)
        job.finished.connect(job.deleteLater)
        self._genlog_jobs = [j for j in getattr(self, "_genlog_jobs", []) if j.isRunning()]
        self._genlog_jobs.append(job)
        job.start()

    def _on_generation_log(self, path: str, error: str):
        if error:
            self.statusBar().showMessage(f"Лог генерации не записан: {error}")
            return
        self._last_generation_log = path
        self.statusBar().showMessage(f"Лог генерации: {path}")

    def open_last_generation_log(self):
        from PySide6.QtCore import QUrl
        from PySide6.QtGui import QDesktopServices

        from .. import saved_worlds as sw

        path = getattr(self, "_last_generation_log", None)
        if path is None:
            folder = sw.generation_log_dir()
            logs = sorted(Path(folder).glob("*.md")) if folder and Path(folder).is_dir() else []
            path = str(logs[-1]) if logs else None
        if path is None:
            QMessageBox.information(self, "Лог генерации", "Логов генерации пока нет.")
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(path))

    def choose_snapshot_dir(self) -> Path | None:
        from .. import saved_worlds as sw

        start = sw.snapshot_dir() or sw.default_snapshot_dir()
        folder = QFileDialog.getExistingDirectory(self, "Папка для снимков", str(start))
        if not folder:
            return None
        sw.set_snapshot_dir(folder)
        self.statusBar().showMessage(f"Снимки сохраняются в {folder}")
        return Path(folder)

    def snapshot(self, folder: Path | None = None, options: dict | None = None) -> Path | None:
        """The current tab as a PNG in the snapshot folder, one click (F12), with the
        remembered resolution / names / legend choice (Ctrl+F12 changes it)."""
        from .. import saved_worlds as sw
        from . import snapshot as snap

        if self.project is None:
            return None
        folder = folder or sw.snapshot_dir() or self.choose_snapshot_dir()
        if folder is None:
            return None
        opt = {**snap.settings(), **(options or {})}
        spec = self.current_view()
        mode, overlays = self._view_state[spec.id]
        month = next((t for t in overlays if t.startswith("month:")), "")
        tag = mode + (f"_m{int(month[6:]) + 1}" if month else "") + f"_{opt['quality']}"
        if opt["legend"]:
            tag += "_legend"
        name = sw.snapshot_name(self.project.config.seed, spec.id, tag)
        Path(folder).mkdir(parents=True, exist_ok=True)
        path = Path(folder) / name
        img = snap.compose(self.project, spec.id, mode, overlays, opt["quality"],
                           bool(opt["names"]), bool(opt["legend"]))  # fmt: skip
        img.save(str(path), "PNG")
        self.statusBar().showMessage(f"📷 Снимок сохранён: {path} ({img.width()}×{img.height()})")
        return path

    def snapshot_with_options(self) -> Path | None:
        from .. import saved_worlds as sw
        from .snapshot import SnapshotDialog

        if self.project is None:
            return None
        start = str(sw.snapshot_dir() or sw.default_snapshot_dir())
        dlg = SnapshotDialog(start, self)
        if not dlg.exec():
            return None
        folder = Path(dlg.folder.text())
        sw.set_snapshot_dir(folder)
        return self.snapshot(folder, dlg.choice())

    def open_ai_export(self):
        """TZ 6.1.4: one-button export of the world for AI analysis."""
        if self.project is None:
            return None
        from .ai_export_dialog import AIExportDialog

        sel = getattr(self.view, "selected_hex", None)
        dlg = AIExportDialog(self.project, self, selected_hex=sel)
        dlg.show()
        self._ai_dialog = dlg
        return dlg

    def export_minerals(self, folder: str | None = None) -> list[str]:
        from ..minerals.export import export_minerals

        if self.project is None or getattr(self.project, "minerals", None) is None:
            msg = "В этом мире нет недр 5.5.1: включите их в настройках."
            QMessageBox.information(self, "Экспорт недр", msg)
            return []
        folder = folder or QFileDialog.getExistingDirectory(self, "Папка для экспорта недр")
        if not folder:
            return []
        files = export_minerals(self.project, folder)
        self.statusBar().showMessage(f"Недра экспортированы: {len(files)} файла → {folder}")
        return files

    def export_fertility(self, folder: str | None = None) -> list[str]:
        from ..data_export import export_fertility

        if self.project is None or getattr(self.project, "resources", None) is None:
            msg = "В этом мире нет почв 5.2: включите плодородие и ресурсы в настройках."
            QMessageBox.information(self, "Экспорт плодородия", msg)
            return []
        folder = folder or QFileDialog.getExistingDirectory(self, "Папка для экспорта плодородия")
        if not folder:
            return []
        files = export_fertility(self.project, folder)
        self.statusBar().showMessage(f"Плодородие экспортировано: {len(files)} файла → {folder}")
        return files

    def export_elevation(self, folder: str | None = None) -> list[str]:
        from ..data_export import export_elevation

        if self.project is None or getattr(self.project, "hydro", None) is None:
            msg = "В этом мире ещё нет рельефа с уровнем моря."
            QMessageBox.information(self, "Экспорт высот", msg)
            return []
        folder = folder or QFileDialog.getExistingDirectory(self, "Папка для экспорта высот")
        if not folder:
            return []
        files = export_elevation(self.project, folder)
        self.statusBar().showMessage(f"Высоты экспортированы: {len(files)} файла → {folder}")
        return files

    def export_glaciers(self, folder: str | None = None) -> list[str]:
        from ..cryo.stage import canonical
        from ..data_export import export_cryosphere

        if self.project is None or canonical(self.project)[0] is None:
            msg = ("В этом мире нет единой криосферы (мир создан до её появления "
                   "или без стадии ледников): пересоздайте мир.")  # fmt: skip
            QMessageBox.information(self, "Экспорт ледников", msg)
            return []
        folder = folder or QFileDialog.getExistingDirectory(self, "Папка для экспорта ледников")
        if not folder:
            return []
        files = export_cryosphere(self.project, folder)
        self.statusBar().showMessage(f"Ледники экспортированы: {len(files)} файлов → {folder}")
        return files

    def export_hazards(self, folder: str | None = None) -> list[str]:
        """Hazard atlas files (manifest, fields NPZ, hexes CSV, GeoJSON, events, budget).
        Parts not computed yet are computed first in the background."""
        from ..hazards.atlas import PARTS, cached
        from ..hazards.export import export_hazards

        if self.project is None or getattr(self.project, "env", None) is None:
            msg = "В этом мире ещё нет климата и почв 4.5: опасности не из чего считать."
            QMessageBox.information(self, "Экспорт опасностей", msg)
            return []
        folder = folder or QFileDialog.getExistingDirectory(self, "Папка для экспорта опасностей")
        if not folder:
            return []
        missing = [p for p in PARTS if cached(self.project, p) is None]
        if missing:
            self._build_hazards_then_apply(missing, then=lambda: self.export_hazards(folder))
            return []
        files = list(export_hazards(self.project, folder).values())
        self.statusBar().showMessage(f"Опасности экспортированы: {len(files)} файлов → {folder}")
        return files

    def export_biosphere(self, folder: str | None = None) -> list[str]:
        from ..biosphere.export import export_biosphere

        if self.project is None or getattr(self.project, "biosphere", None) is None:
            msg = "В этом мире нет природы 5.5: включите её в настройках."
            QMessageBox.information(self, "Экспорт природы", msg)
            return []
        folder = folder or QFileDialog.getExistingDirectory(self, "Папка для экспорта природы")
        if not folder:
            return []
        sel = getattr(self.view, "selected_hex", None)
        hexes = None
        if sel is not None:
            hexes = {int(sel[1]) * self.project.layout.width + int(sel[0])}
        files = export_biosphere(self.project, folder, hexes)
        self.statusBar().showMessage(f"Природа экспортирована: {len(files)} файла → {folder}")
        return files

    def export_all_png(self):
        if self.project is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Папка для PNG всех вкладок")
        if not folder:
            return
        count = 0
        for spec in views.VIEWS.values():
            if not spec.availability(self.project)[0]:
                continue
            mode, overlays = self._view_state[spec.id]
            image = views.render_view_image(self.project, spec.id, mode, overlays)
            render.write_png(Path(folder) / f"view_{spec.id}_{mode}.png", image)
            count += 1
        self.statusBar().showMessage(f"Сохранено изображений: {count} → {folder}")

    def _show_project(self, project: Project, message: str, sync_form: bool = False):
        self.project = project
        self._warm_caches(project)
        self._river_click = None  # reach ids belong to the previous world
        self.river_dock.hide()
        if sync_form:
            self._sync_form(project.config)
        if project.geo is not None:
            self.sea_level.setValue(project.geo.sea_level_m)
        self._fill_epochs()
        self.view.set_project(project)
        self._refresh_view_controls()  # the tab note depends on the world (fast ice)
        self._show_info()
        if self.view.selected_hex is not None and self.hex_dock.isVisible():
            self.show_hex_panel(*self.view.selected_hex)
        elif self.view.selected_hex is None:
            self.hex_panel.clear()
        total = project.timings.get("total")
        ok = (
            project.validation.get("ok")
            and (project.geo is None or project.geo.validation.get("ok"))
            and (project.hist is None or project.hist.validation.get("ok"))
            and (project.hydro is None or project.hydro.validation.get("ok"))
        )
        state = "проверка пройдена" if ok else "ПРОВЕРКА НЕ ПРОЙДЕНА"
        timing = f", {total:.1f} с" if total else ""
        extra = "" if project.geo is not None else "; материки и высоты ещё не сгенерированы"
        if project.geo is not None and project.hist is None:
            extra = "; геоистория ещё не сгенерирована"
        elif project.hist is not None and project.hydro is None:
            extra = "; климат и реки (v4) ещё не рассчитаны"
        nm = getattr(project, "_naming_status", None)
        if nm:
            extra += ("; названия: ошибка, оставлены прежние" if "error" in nm
                      else f"; названия {nm['engine']}: {nm['objects']}")  # fmt: skip
        self.statusBar().showMessage(f"{message}: {state}{timing}{extra}")
        if not ok:
            errors = list(project.validation.get("errors", []))
            if project.geo is not None:
                errors += project.geo.validation.get("errors", [])
            if project.hist is not None:
                errors += project.hist.validation.get("errors", [])
            if project.hydro is not None:
                errors += project.hydro.validation.get("errors", [])
            QMessageBox.warning(self, "Проверка", "\n".join(errors))

    def _sync_form(self, c: Config):
        self.seed.setText(c.seed)
        self.preset.setCurrentIndex(0)
        self.width_box.setValue(c.width)
        self.height_box.setValue(c.height)
        self.hex_km.setValue(c.hex_spacing_km)
        self.mode.setCurrentText(c.mode)
        self.auto_plates.setChecked(c.plates.count == "auto")
        if c.plates.count != "auto":
            self.plate_count.setValue(int(c.plates.count))
        self.profile.setCurrentText(c.plates.profile)
        self.origin_x.setValue(c.viewport_origin_km[0])
        self.origin_y.setValue(c.viewport_origin_km[1])
        self.continent_profile.setCurrentText(c.continents.continent_profile)
        self.auto_major.setChecked(c.continents.major_landmass_count == "auto")
        if c.continents.major_landmass_count != "auto":
            self.major_count.setValue(int(c.continents.major_landmass_count))
        self.size_variety.setValue(c.continents.continent_size_variety)
        self.coast_irregularity.setValue(c.continents.coast_irregularity)
        self.relief_strength.setValue(c.relief.relief_strength)
        self.sea_mode.setCurrentIndex(self.sea_mode.findData(c.sea.sea_mode))
        self.land_fraction.setValue(c.sea.target_land_fraction)
        self.sea_level.setValue(c.sea.fixed_sea_level_m)
        self.history_on.setChecked(c.history.enabled)
        self.duration.setValue(c.history.duration_ma)
        self.time_step.setValue(c.history.time_step_ma)
        self.history_profile.setCurrentText(c.history.intensity)
        self.uplift_scale.setValue(c.history.uplift_scale)
        self.erosion.setValue(c.history.erosion_intensity)
        self.hotspots.setValue(c.history.hotspot_density)
        self.mountain_detail.setValue(c.mountains.detail)
        self.climate_profile.setCurrentText(c.climate.profile)
        self.latitude.setValue(c.climate.latitude_center_deg)
        self.km_per_degree.setValue(c.climate.km_per_degree)
        i = self.latitude_layout.findData(c.climate.latitude_layout)
        self.latitude_layout.setCurrentIndex(max(i, 0))
        self.temperature_offset.setValue(c.climate.temperature_offset_c)
        self.precipitation_scale.setValue(c.climate.precipitation_scale)
        self.wind_strength.setValue(c.climate.wind_strength)
        self.erosion_ma.setValue(c.erosion.duration_ma if c.erosion.enabled else 0.0)
        self.erosion_steps.setValue(c.erosion.steps)
        self.river_threshold.setValue(c.hydrology.river_min_discharge_m3_s)
        self.routing.setCurrentText(c.hydrology.routing)
        self.v4_on.setChecked(self.project is not None and self.project.hydro is not None)

    # -- property panel ----------------------------------------------------
    def _project_text(self) -> str:
        p = self.project
        g = p.geometry
        lines = [
            f"world_id: {p.world_id}",
            f"сетка: {g.layout.width} x {g.layout.height}, гекс {g.layout.spacing_km:g} км",
            f"окно: {g.viewport_bounds.width:,.0f} x {g.viewport_bounds.height:,.0f} км",
            f"область симуляции: {g.simulation_bounds.width:,.0f} x "
            f"{g.simulation_bounds.height:,.0f} км",
            f"плит: {p.stats.get('plates_in_simulation')} в симуляции, "
            f"{p.stats.get('plates_visible')} в окне; граничных рёбер: {len(p.boundaries)}",
        ]
        if p.geo is None:
            lines.append("Материки/Высоты ещё не сгенерированы (проект v1.0).")
        else:
            s = p.geo.summary
            w = s["world"]
            lines += [
                f"уровень моря: {p.geo.sea_level_m:+.0f} м ({s['sea_mode']})",
                f"суша: {100 * s['land_fraction_viewport']:.1f} % окна, "
                f"{100 * w['land_fraction_simulation']:.1f} % области симуляции",
                f"материков в окне: {len(p.geo.landmasses)} (крупных "
                f"{s['major_landmasses_in_window']}); крупных в симуляции: "
                f"{w['major_landmass_count']}",
                f"континентальных блоков в окне: {len(p.geo.blocks)}; шельф "
                f"{100 * s['shelf_fraction_viewport']:.1f} % окна",
                f"высоты: {s['min_elevation_m']:+.0f} … {s['max_elevation_m']:+.0f} м",
            ]
        if p.hist is None:
            if p.geo is not None:
                lines.append("Геоистория ещё не сгенерирована (проект v2.0).")
        else:
            m = p.hist.summary
            backend = m["mountain_backend"]
            lines += [
                f"история: {p.hist.duration_ma:g} млн лет, показан снимок t = "
                f"{p.hist.epoch_time_ma:g}",
                f"изменилось гексов (> 50 м): {100 * m['changed_hex_share']:.0f} %; новая кора "
                f"{100 * m['new_crust_share_viewport']:.1f} % окна",
                f"итоговые высоты: {m['min_elevation_m']:+.0f} … {m['max_elevation_m']:+.0f} м; "
                f"суша {100 * m['land_fraction_viewport']:.1f} % окна",
                f"горных систем {m['mountain_systems']}, хребтов {m['ridges']}, вершин "
                f"{m['peaks']}, перевалов {m['passes']}",
                f"вулканов {m['volcanoes']} (действующих {m['active_volcanoes']}), горячих "
                f"точек {m['hotspots']}; событий {m['events']}",
                "горный модуль: "
                + ("PMGE" if backend["is_pmge"] else "встроенный (библиотека PMGE не найдена)"),
            ]
        if p.hydro is None:
            if p.hist is not None:
                lines.append("Климат, реки и эрозия (v4) ещё не рассчитаны.")
        else:
            lines += self._v4_project_lines(p)
        if p.stats.get("reused_stages"):
            lines.append("без пересчёта: " + ", ".join(p.stats["reused_stages"]))
        for w in p.warnings:
            lines.append(f"⚠ {w}")
        lines += ["", "Щёлкните по карте, чтобы выбрать гекс."]
        return "\n".join(lines)

    def _show_info(self):
        if self.project is None:
            self.info.setPlainText("")
            return
        hexagon = self.view.selected_hex
        if hexagon is None:
            self.info.setPlainText(self._project_text())
            return
        p = self.project
        info = p.hex_info(*hexagon)
        plate = p.plate(info["plate_id"])
        lines = [
            f"Гекс ({info['col']}, {info['row']}):  x {info['x_km']:,.0f} км, "
            f"y {info['y_km']:,.0f} км",
            "",
            f"plate_id {plate['id']}: {plate['name']} ({plate['size_class']})",
            f"  скорость vx {plate['velocity_mm_yr'][0]:+.1f}, vy "
            f"{plate['velocity_mm_yr'][1]:+.1f} мм/год; +x восток, +y юг",
            f"  площадь {plate['area_km2'] / 1e6:,.2f} млн км², континентальной коры "
            f"{100 * plate['continental_fraction']:.0f} % (prior)",
            f"  граница здесь: {info['boundary']}; до границы "
            f"{info['boundary_distance_km']:,.0f} км",
            f"  диагностика: uplift {info['uplift']:.2f}, rifting {info['rifting']:.2f}, "
            f"subduction {info['subduction']:.2f}, volcanism {info['volcanism']:.2f}, "
            f"seismicity {info['seismicity']:.2f}",
            f"  кора prior v1.0: {info['crust']}",
        ]
        if p.geo is None:
            lines += ["", "Материки/Высоты ещё не сгенерированы для этого проекта."]
        else:
            lines += [
                "",
                f"доля континентальной коры: {info['continental_fraction']:.2f}",
            ]
            block = info["continental_block_id"]
            if block >= 0:
                b = p.geo.blocks[block]
                lines.append(
                    f"continental_block_id {block}: {b['name']}, "
                    f"{b['area_km2'] / 1e6:,.2f} млн км² в окне (над водой "
                    f"{b['land_area_km2'] / 1e6:,.2f}), плит: {b['plate_count']}"
                )
            else:
                lines.append("continental_block_id −1: океаническая кора")
            # the v2 landmass of this hex (later stages re-label ``landmass_id`` with their
            # own lists, so the merged value may not index ``geo.landmasses``)
            land = int(p.geo.layers["landmass_id"][info["row"], info["col"]])
            if 0 <= land < len(p.geo.landmasses):
                m = p.geo.landmasses[land]
                tail = ", уходит за край окна" if m["touches_window_edge"] else ""
                lines.append(
                    f"landmass_id {land}: {m['name']}, {m['area_km2'] / 1e6:,.2f} млн км² "
                    f"в окне{tail}"
                )
            else:
                where = "шельф" if info["shelf_mask"] else "под водой"
                lines.append(f"landmass_id −1: {where}")
            lines += [
                f"макровысота: {info['macro_elevation_m']:+,.0f} м (нуль модели)",
                f"уровень моря: {info['sea_level_m']:+,.0f} м",
                f"высота над морем: {info['height_above_sea_m']:,.0f} м; "
                f"глубина: {info['depth_m']:,.0f} м",
                f"тектонический вклад в высоту: {info['tectonic_relief_m']:+,.0f} м",
            ]
        if p.hist is not None:

            def shown(key, unit="", digits=0):
                value = info.get(key)
                return "нет данных" if value is None else f"{value:,.{digits}f}{unit}"

            system = info["mountain_system_id"]
            v3_elevation = info.get("v3_elevation_m", info["elevation_m"])
            v3_sediment = info.get("v3_sediment_thickness_m", info["sediment_thickness_m"])
            lines += [
                "",
                f"— снимок t = {info['epoch_time_ma']:g} млн лет —",
                f"высота эпохи: {v3_elevation:+,.0f} м (исходная "
                f"{info['macro_elevation_m']:+,.0f} м, изменение "
                f"{info['delta_elevation_m']:+,.0f} м)",
                f"плита в эту эпоху: {info['plate_id_epoch']} "
                f"{p.plate(info['plate_id_epoch'])['name']}"
                + (" (новая кора)" if info["new_crust"] else ""),
                f"порода: {info['rock']}, сопротивление эрозии "
                f"{info['rock_resistance']:.2f}; возраст коры {shown('crust_age_ma', ' млн лет')}",
                f"скорость поднятия: {info['uplift_rate_mm_yr']:+.3f} мм/год; поднято всего "
                f"{info['uplift_total_m']:+,.0f} м",
                f"снято эрозией {info['erosion_total_m']:,.0f} м; осадков {v3_sediment:,.0f} м",
                f"горная система: {system if system >= 0 else 'нет'}; возраст горообразования: "
                f"{shown('orogen_age_ma', ' млн лет')}",
                f"вулкан: {info['volcano_id'] if info['volcano_id'] >= 0 else 'нет'}; возраст "
                f"постройки: {shown('volcanic_age_ma', ' млн лет', 1)}; потенциал "
                f"{info['volcanic_potential']:.2f}",
                f"уклон {info['slope_m_per_km']:.1f} м/км; перепад внутри гекса "
                f"{info['local_relief_m']:,.0f} м",
            ]
        if p.hydro is not None:
            lines += ["", *self._v4_hex_lines(info)]
        if getattr(p, "terrain", None) is not None:
            lines += ["", *self._v46_hex_lines(info)]
        if p.env is not None:
            lines += ["", *self._v45_hex_lines(info)]
        if "terrain_units" in info:
            lines += ["", *self._v47_hex_lines(info)]
        if "biomes" in info:
            lines += ["", *self._v50_hex_lines(info["biomes"])]
        lines += ["", "— проект —", self._project_text()]
        self.info.setPlainText("\n".join(lines))

    @staticmethod
    def _v4_project_lines(p: Project) -> list[str]:
        s = p.hydro.summary
        lat = p.hydro.latitude
        a = s["aridity_shares"]
        dry = a["hyper_arid"] + a["arid"] + a["semi_arid"] + a["dry_subhumid"]
        squeeze = " (сжато)" if lat.get("compressed") else ""
        return [
            f"климат: {s['climate_profile']}, широта центра {lat['center_deg']:+.1f}°, "
            f"{lat['km_per_degree']:.0f} км/°{squeeze}",
            "суши в окне нет"
            if s["land_mean_temperature_c"] is None
            else f"суша: {s['land_mean_temperature_c']:+.1f} °C, "
            f"{s['land_mean_precipitation_mm_yr']:.0f} мм/год, коэффициент стока "
            f"{s['runoff_ratio']:.2f}",
            f"аридные земли (P/PET < 0,2): {100 * (a['hyper_arid'] + a['arid']):.0f} %; "
            f"все засушливые (< 0,65): {100 * dry:.0f} %",
            f"рек {s['rivers']}, порядок Стралера до {s['max_strahler']}; озёр {s['lakes']} "
            f"({100 * s['lake_share_of_land']:.1f} % суши)",
            f"не доходит до моря: {100 * s['no_outflow_share_of_land']:.0f} % суши",
            f"эрозия v4: {s['erosion_duration_ma']:g} млн лет, средний размыв "
            f"{s['mean_denudation_m_ma']:.0f} м/млн лет",
        ]

    @staticmethod
    def _v45_hex_lines(info: dict) -> list[str]:
        from ..pipeline_v45 import QUALITY
        from ..stages.environment import DRAINAGE_TITLES, PARENT_MATERIALS, PARENT_TITLES

        if not info.get("land_mask", False) or info.get("lake_id", -1) >= 0:
            return [
                "— экологические параметры (v4.5) —",
                "вода: почвы и водный баланс суши не считаются",
            ]

        def f(key, spec=".0f", unit=""):
            v = info.get(key)
            return "нет данных" if v is None else f"{v:{spec}}{unit}"

        pm = PARENT_MATERIALS[int(info.get("parent_material_class", 0))]
        dc = int(info.get("drainage_class", 255))
        quality = [k for k, bit in QUALITY.items() if int(info.get("quality_flags", 0)) & bit]
        lines = [
            "— экологические параметры (v4.5), оценки —",
            f"порода: {PARENT_TITLES[pm]}; почва "
            + (
                f"песок {f('sand_frac', '.0%')}, пыль {f('silt_frac', '.0%')}, глина "
                f"{f('clay_frac', '.0%')}; мощность {f('soil_depth_m', '.1f', ' м')}, камни "
                f"{f('coarse_fragment_frac', '.0%')}"
                if info.get("soil_present")
                else "нет (скала или лёд)"
            ),
            f"FC {f('field_capacity_vol', '.2f')}, PWP {f('wilting_point_vol', '.2f')}, AWC "
            f"{f('awc_mm', '.0f', ' мм')}; дренаж: "
            f"{DRAINAGE_TITLES[dc] if dc < len(DRAINAGE_TITLES) else '—'}",
            f"GDD5 {f('gdd5_proxy_c_day', ',.0f')} °C·сут (оценка); сухих месяцев "
            f"{f('dry_month_count', 'd')}, холодных {f('cold_month_count', 'd')}; P/PET "
            f"{f('aridity_p_over_pet', '.2f')}",
            f"TWI {f('twi', '.1f')}, HAND {f('hand_m', ',.0f', ' м')}; переувлажнение "
            f"{f('wetness_potential', '.2f')}, пойма {f('floodplain_potential', '.2f')}; "
            f"мерзлота (потенциал) {f('permafrost_potential', '.2f')}",
            "качество: " + (", ".join(quality) if quality else "обычное"),
        ]
        monthly = info.get("monthly") or {}
        rows = (
            ("T, °C", "temperature_monthly_c", "{:+5.0f}"),
            ("P, мм", "precip_monthly_mm", "{:5.0f}"),
            ("PET", "pet_monthly_mm", "{:5.0f}"),
            ("AET", "aet_monthly_mm", "{:5.0f}"),
            ("снег", "snowpack_monthly_swe_mm", "{:5.0f}"),
            ("почва", "soil_storage_monthly_mm", "{:5.0f}"),
            ("сток", "runoff_monthly_mm", "{:5.0f}"),
        )
        if monthly:
            lines.append("мес.    " + "".join(f"{m:>5}" for m in "ЯФМАМИИАСОНД"))
            for title, key, fmt in rows:
                vals = monthly.get(key) or []
                cells = "".join("    —" if v is None else fmt.format(v) for v in vals)
                lines.append(f"{title:<8}{cells}")
        return lines

    @staticmethod
    def _v50_hex_lines(b: dict) -> list[str]:
        def num(v, digits=2):
            return "—" if v is None else f"{v:,.{digits}f}"

        out = [f"— v5.0: биомы ({b['basis']}, сумма 100 %) —"]
        for c in b["composition"][:12]:
            land = c["land_only_fraction"]
            extra = "" if land is None else f" (суши {100 * land:.0f} %)"
            out.append(f"  {100 * c['fraction']:5.1f} %  {c['title']}{extra}")
        out.append(f"климат Кёппена {b['climate_zone_koppen']}; растительность "
                   f"{num(b['vegetation_fraction'])}, кроны {num(b['tree_canopy_fraction'])}, "
                   f"продуктивность {num(b['productivity_index'])}")  # fmt: skip
        ai = num(b["aridity_index"]) if b["aridity_valid"] else "не определена (PET ≈ 0)"
        out.append(f"аридность P/PET {ai}")
        if b["limiting_factors"]:
            out.append("ограничения: " + ", ".join(b["limiting_factors"]))
        if b["habitat_modifiers"]:
            out.append("местообитания: " + ", ".join(b["habitat_modifiers"]))
        if b["ice_form"] != "none" or (b["firn_swe_mm"] or 0) > 0:
            out.append(
                f"лёд: {b['ice_form']}, {num(b['ice_thickness_m'], 0)} м "
                f"({b['glacier_state']}); фирн {num(b['firn_swe_mm'], 0)} мм в.э."
            )
        out.append(f"качество входа: {b['quality']}; модель {b['model']}")
        return out

    @staticmethod
    def _v47_hex_lines(info: dict) -> list[str]:
        from ..topoclimate.thermal import BELT_TITLES

        def num(key, digits=0, unit=""):
            v = info.get(key)
            return "—" if v is None else f"{v:,.{digits}f}{unit}"

        out = ["— v4.7: высотная поясность и топоклимат —"]
        out.append(
            f"площадь гекса: суша {100 * (info.get('topo_dry_fraction') or 0):.0f} %, озеро "
            f"{100 * (info.get('topo_lake_fraction') or 0):.0f} %, море "
            f"{100 * (info.get('topo_ocean_fraction') or 0):.0f} %"
        )
        if not info.get("topo_dry_fraction"):
            return out
        out.append(
            f"высоты суши: 5 % {num('hyps_q05_m', 0, ' м')}, медиана {num('hyps_q50_m', 0, ' м')}"
            f", 95 % {num('hyps_q95_m', 0, ' м')} (перепад {num('hyps_relief_m', 0, ' м')})"
        )
        belt = info.get("dominant_thermal_belt_name", "unknown")
        out.append(f"преобладает: {BELT_TITLES.get(belt, belt)} (термический класс, не биом)")
        out.append(
            f"сезон роста {num('gsl_days_mean', 0, ' сут')}, его T {num('gst_c_mean', 1, ' °C')}; "
            f"запас тепла {num('thermal_margin_mean', 2)}"
        )
        state = info.get("treeline_state", 0)
        if state == 1:
            out.append(f"термическая граница деревьев в гексе: ~{num('treeline_proxy_m', 0, ' м')}")
        elif state == 2:
            out.append("вся суша гекса выше термической границы деревьев")
        elif state == 3:
            out.append("вся суша гекса ниже термической границы деревьев")
        if (info.get("perennial_snow_fraction") or 0) > 0:
            out.append(f"многолетний снег: {100 * info['perennial_snow_fraction']:.0f} % суши")
        units = info.get("terrain_units") or []
        dry = [u for u in units if u["surface"] == "dry"]
        out.append(f"участки рельефа (TU): {len(dry)} сухих; доля, высота, склон, T янв/июл, "
                   "P, сезон, пояс")  # fmt: skip
        for u in sorted(dry, key=lambda r: r["z_m"] or 0)[:16]:
            out.append(
                f"  {100 * (u['weight_land'] or 0):4.0f} % {u['z_m'] or 0:6.0f} м "
                f"{u['slope_deg'] or 0:4.0f}° {u['landform'][:11]:<11} "
                f"{u['t_jan_c']:+5.1f}/{u['t_jul_c']:+5.1f} °C {u['precip_mm_yr']:5.0f} мм "
                f"{u['gsl_days'] or 0:3.0f} сут  {u['belt'].replace('thermal_', '')}"
            )
        return out

    def _on_section(self, x0: float, y0: float, x1: float, y1: float) -> None:
        """Right-button line on the map: show the vertical profile along it."""
        from ..geomorph.sections import cross_section
        from .section_dialog import SectionDialog

        if self.project is None or self.project.hist is None:
            self.statusBar().showMessage("Разрез: нужна хотя бы геоистория (v3)")
            return
        month = int(self.month_box.currentData() or 0)
        rows = cross_section(self.project, (x0, y0), (x1, y1), month=month)
        self._section_dialog = SectionDialog(rows, self)
        self._section_dialog.show()

    @staticmethod
    def _v46_hex_lines(info: dict) -> list[str]:
        from ..geomorph.margins import MARGIN_NAMES
        from ..views import _BASIN_TITLES

        def num(key, digits=0, unit=""):
            v = info.get(key)
            return "—" if v is None else f"{v:,.{digits}f}{unit}"

        out = ["— v4.6: поверхность, бассейны, дно —"]
        surf = info.get("surface_elevation_m")
        bed = info.get("bedrock_elevation_m")
        out.append(
            f"поверхность до эрозии v4: {num('surface_elevation_m', 0, ' м')}; фундамент "
            f"{num('bedrock_elevation_m', 0, ' м')}; рыхлый чехол "
            f"{(surf - bed) if surf is not None and bed is not None else 0:,.0f} м"
        )
        if info.get("ocean_mask"):
            out.append(f"мировой океан: глубина {num('water_depth_m', 0, ' м')}")
        elif info.get("inland_water_mask"):
            out.append(
                f"озеро: уровень {num('lake_surface_level_m', 0, ' м')}, глубина "
                f"{num('water_depth_m', 0, ' м')}"
            )
        elif info.get("below_sea_level_land_mask"):
            out.append("сухая суша НИЖЕ уровня моря: впадина не связана с океаном")
        spill = info.get("spill_level_m")
        z = info.get("elevation_m")
        if spill is not None and z is not None and spill - z > 0.5 and not info.get("ocean_mask"):
            out.append(f"замкнутое понижение: до порога перелива {spill - z:,.0f} м")
        b = info.get("basin")
        if b:
            w = b.get("water") or {}
            out.append(
                f"бассейн {b['basin_id']}: {_BASIN_TITLES.get(b['basin_type'], b['basin_type'])}"
            )
            out.append(
                f"  опускание фундамента {num('basin_subsidence_m', 0, ' м')}, осадки "
                f"{num('basin_fill_m', 0, ' м')}; z_min {w.get('z_min_m', '—')} м, порог "
                f"{w.get('z_spill_m', '—')} м, озеро {w.get('lake_level_m') or 'нет'}"
            )
            out.append(f"  причина: {b.get('cause', '')}")
        if info.get("marine_floor_mask"):
            out.append(
                f"дно: возраст коры {num('oceanic_crust_age_ma', 1, ' млн лет')}, глубина "
                f"фундамента по возрасту {num('basement_depth_m', 0, ' м')}, осадки "
                f"{num('marine_sediment_thickness_m', 0, ' м')}"
            )
            mt = info.get("margin_type", 0) or 0
            if mt:
                out.append(f"окраина: {MARGIN_NAMES[mt]}")
            if info.get("fracture_zone_mask"):
                out.append(
                    "зона разломов: скачок возраста "
                    f"{num('fracture_zone_offset_ma', 1, ' млн лет')}"
                )
            if info.get("trench_axis_mask"):
                out.append("ось глубоководного желоба")
            st = info.get("seamount_type", 0) or 0
            if st:
                out.append(
                    (
                        "",
                        "подводная гора",
                        "гайот (срезан у уровня моря, погружён)",
                        "вулканический остров",
                    )[st]
                )
            if info.get("submarine_canyon_mask"):
                out.append(f"подводный каньон, глубина ~{num('canyon_depth_m', 0, ' м')} (подгекс)")
            if (info.get("submarine_fan_m") or 0) > 1:
                out.append(f"конус выноса: {num('submarine_fan_m', 0, ' м')} осадков")
        if (info.get("prominence_m") or 0) > 0:
            out.append(f"вершина: относительная высота {num('prominence_m', 0, ' м')}")
        if (info.get("dissection_index") or 0) > 0:
            out.append(f"расчленённость (эвристика): {num('dissection_index', 2)}")
        return out

    @staticmethod
    def _v4_hex_lines(info: dict) -> list[str]:
        def num(key, digits=0):
            value = info.get(key)
            return "нет данных" if value is None else f"{value:,.{digits}f}"

        lines = [
            "— климат, реки, эрозия (v4) —",
            f"высота после эрозии: {info['elevation_m']:+,.0f} м (до "
            f"{info['pre_erosion_elevation_m']:+,.0f} м, изменение "
            f"{info['v4_delta_elevation_m']:+,.1f} м)",
            f"широта {info['latitude_deg']:+.1f}°; температура "
            f"{info['temperature_mean_c']:+.1f} °C (годовой размах "
            f"{num('temperature_seasonal_c', 1)} °C); снег {100 * info['snow_fraction']:.0f} %"
            " осадков",
            f"ветер u {info['wind_u_ms']:+.1f}, v {info['wind_v_ms']:+.1f} м/с "
            "(+u на восток, +v на юг)",
            f"осадки {num('precipitation_mm_yr')} мм/год; PET "
            f"{num('potential_evapotranspiration_mm_yr')}, AET "
            f"{num('actual_evapotranspiration_mm_yr')} мм/год; сток {num('runoff_mm_yr')} мм/год",
            f"индекс увлажнения P/PET {num('humidity_index', 2)}",
            f"зима/лето: декабрь–февраль {num('temperature_djf_c', 1)} °C, "
            f"{num('precipitation_djf_mm')} мм; июнь–август {num('temperature_jja_c', 1)} °C, "
            f"{num('precipitation_jja_mm')} мм",
            f"половодье: {_season_name(info.get('runoff_peak_season'))}; талые воды "
            f"{100 * float(info.get('snowmelt_share', 0.0)):.0f} %, подземное питание "
            f"{100 * float(info.get('baseflow_index', 0.0)):.0f} % стока",
            f"площадь водосбора {num('flow_accumulation_area_km2')} км²; расход "
            f"{num('discharge_m3_s', 1)} м³/с; приток извне {num('external_inflow_m3_s', 1)} м³/с",
        ]
        if info.get("river_mask"):
            lines.append(
                f"река, порядок Стралера {info['strahler_order']}; русло ~"
                f"{info.get('river_width_m', 0):.0f} м шириной, "
                f"~{info.get('river_depth_m', 0):.1f} м глубиной"
            )
        if info.get("lake_id", -1) >= 0:
            lines.append(
                f"озеро {info['lake_id']}: уровень {num('lake_level_m', 1)} м, глубина "
                f"{num('lake_depth_m', 1)} м"
            )
        if info.get("coast_type", 0):
            from ..stages.coasts import COAST_TITLES, COAST_TYPES

            lines.append(
                f"берег: {COAST_TITLES[COAST_TYPES[info['coast_type']]]}; волнение "
                f"{num('wave_exposure', 2)}, прилив {num('tidal_range_m', 1)} м, шельф "
                f"{num('shelf_width_km')} км, вода {num('sea_surface_temperature_c', 1)} °C"
            )
        basin = info.get("basin_id", -1)
        tail = " (бессточный)" if info.get("endorheic_mask") else ""
        lines += [
            f"бассейн {basin}{tail}; доля стока, доходящая до моря "
            f"{100 * info.get('outflow_share', 0.0):.0f} %",
            f"размыв {num('v4_erosion_m', 1)} м, отложено {num('v4_deposition_m', 1)} м, "
            f"осадков {num('sediment_thickness_m')} м; темп {num('erosion_rate_m_ma')} м/млн лет",
        ]
        return lines

    def _on_hex_clicked(self, col: int, row: int):
        self._show_info()
        self._hazard_sel = (int(col), int(row))
        if self.project is not None and self._view_ids and self.current_view().id == \
                "hazards_volcanic":  # fmt: skip
            mode = self._view_state["hazards_volcanic"][0]
            if mode.startswith("scen_") or mode == "dominant":
                self._apply_view()  # the scenario follows the volcano nearest to the click
        self.show_hex_panel(col, row)

    def show_hex_panel(self, col: int, row: int):
        """Open the right panel with everything about the hex."""
        if self.project is None:
            return
        try:
            self.hex_panel.show_hex(self.project, col, row)
        except Exception as exc:  # noqa: BLE001 - a broken field must not kill the viewer
            self.hex_panel.clear()
            self.hex_panel.title.setText(f"Гекс ({col}, {row}): ошибка сведений — {exc}")
        self.hex_dock.show()
        self.hex_dock.raise_()

    # -- rivers (TZ 6.1.2) ------------------------------------------------------------------
    def _hydrography(self):
        if self.project is None or getattr(self.project, "hydro", None) is None:
            return None
        from ..hydrography import get_hydrography

        return get_hydrography(self.project)

    def _on_river_clicked(self, reach: int, cell: int):
        if reach < 0:
            self._river_click = None
            self.view.set_river_selection(None)
            self.river_dock.hide()
            return
        self._river_click = (int(reach), int(cell))
        self._apply_river_selection()

    def _on_only_tributary(self):
        self._on_river_mode("tributary")

    def _on_river_clear(self):
        self._on_river_clicked(-1, -1)

    def _on_river_mode(self, mode: str):
        self._river_mode = mode
        self.river_panel.set_mode(mode)
        if self._river_click is not None:
            self._apply_river_selection()

    def _apply_river_selection(self):
        hg = self._hydrography()
        if hg is None or self._river_click is None:
            return
        from ..hydrography import stroke_px
        from ..hydrography.selection import basin_outline, select

        reach, cell = self._river_click
        sel = select(hg, reach, self._river_mode, cell)
        lines = [(hg.reaches[k]["xs"], hg.reaches[k]["ys"], hg.reaches[k]["stroke_px"])
                 for k in sel["reaches"] if hg.reaches[k].get("xs") is not None]  # fmt: skip
        lines += [(np.asarray(b["xs"]), np.asarray(b["ys"]), float(stroke_px(b["q_m3s"])))
                  for b in sel["branches"]]  # fmt: skip
        draw = {"lines": lines, "basin": sel["basin"]}
        if sel["basin"] is not None:
            draw["outline"] = basin_outline(sel["basin"], self.project.layout)
        self.view.set_river_selection(draw)
        self.river_panel.set_mode(self._river_mode)
        self.river_panel.show_selection(self.project, hg, sel)
        self.river_dock.show()
        self.river_dock.raise_()

    def open_landscape_atlas(self):
        if self.project is None or getattr(self.project, "biomes", None) is None:
            QMessageBox.information(self, "Атлас ландшафтов",
                                    "Нужны биомы 5.0 и топоклимат 4.7 этого мира.")  # fmt: skip
            return
        from ..landscape import cached_atlas
        from .atlas_dialog import AtlasDialog

        atlas = cached_atlas(self.project)
        if atlas is None:
            # computed in the background first; open the atlas again when it is ready
            self._build_atlas_then_apply(["actual"])
            self.statusBar().showMessage("Атлас рассчитывается; откройте его снова после расчёта",
                                         8000)  # fmt: skip
            return
        dlg = AtlasDialog(self.project, atlas, self._hydrography(), self)
        dlg.regionChosen.connect(self._goto_region)
        dlg.show()
        self._atlas_dialog = dlg

    def _goto_region(self, level: int, index: int):
        from ..landscape import get_atlas

        atlas = get_atlas(self.project)
        rec = atlas.regions["levels"][level]["records"][index]
        lab = atlas.regions["labels"][rec["realm"]][level]
        hexes = np.nonzero(lab == index)[0]
        lay = self.project.layout
        hx, hy = lay.centers()
        xs, ys = hx.ravel()[hexes], hy.ravel()[hexes]
        w = max(float(xs.max() - xs.min()), float(ys.max() - ys.min()), lay.spacing_km * 4)
        k_px = 1.15 * w / max(1, min(self.view.width(), self.view.height()))
        self.view.center_on(0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max()), k_px)

    def open_wonders(self):
        if self.project is None or getattr(self.project, "hydro", None) is None:
            QMessageBox.information(self, "Чудеса природы", "Сначала создайте мир.")
            return
        from .wonders_dialog import WondersDialog

        dlg = WondersDialog(self.project, self)
        dlg.featureChosen.connect(self._goto_wonder)
        dlg.namesChanged.connect(self._on_wonder_names)
        dlg.show()
        self._wonders_dialog = dlg

    def _goto_wonder(self, fid: str):
        from ..wonders.catalog import build

        f = next((f for f in build(self.project)["features"] if f["id"] == fid), None)
        if f is None:
            return
        x0, y0, x1, y1 = (float(v) for v in f["bbox_km"])
        w = max(x1 - x0, y1 - y0, self.project.layout.spacing_km * 6)
        k_px = 1.3 * w / max(1, min(self.view.width(), self.view.height()))
        self.project._wonder_highlight = fid
        self.view.center_on(0.5 * (x0 + x1), 0.5 * (y0 + y1), k_px)
        self.view.set_view(self.view.view_id, self.view.mode, self.view.overlays)

    def _on_wonder_names(self):
        self.view.set_view(self.view.view_id, self.view.mode, self.view.overlays)

    def open_river_catalog(self):
        hg = self._hydrography()
        if hg is None:
            QMessageBox.information(self, "Каталог рек", "Реки ещё не рассчитаны (v4).")
            return
        dlg = CatalogDialog(hg, self)
        dlg.riverChosen.connect(self._goto_river)
        dlg.show()
        self._catalog = dlg

    def _goto_river(self, k: int):
        hg = self._hydrography()
        r = hg.rivers[k]
        xs = np.concatenate([hg.reaches[t]["xs"] for t in r["trunk"]])
        ys = np.concatenate([hg.reaches[t]["ys"] for t in r["trunk"]])
        w = max(
            float(xs.max() - xs.min()),
            float(ys.max() - ys.min()),
            self.project.layout.spacing_km * 4,
        )
        k_px = 1.15 * w / max(1, min(self.view.width(), self.view.height()))
        self.view.center_on(0.5 * (xs.min() + xs.max()), 0.5 * (ys.min() + ys.max()), k_px)
        self._river_click = (int(r["trunk"][-1]), int(r["mouth_cell"]))
        self._apply_river_selection()

    def open_river_profile(self):
        hg = self._hydrography()
        if hg is None or self._river_click is None:
            return
        k = hg.reaches[self._river_click[0]]["river"]
        dlg = ProfileDialog(hg, k, self)
        dlg.resize(820, 440)
        dlg.show()
        self._profile = dlg

    def export_hydrography(self):
        hg = self._hydrography()
        if hg is None:
            return
        folder = QFileDialog.getExistingDirectory(self, "Папка для экспорта гидрографии")
        if not folder:
            return
        from ..hydrography.export import export

        paths = export(self.project, hg, folder)
        self.statusBar().showMessage("Гидрография сохранена: " + ", ".join(p.name for p in paths))

    def rename_river(self):
        hg = self._hydrography()
        if hg is None or self._river_click is None:
            return
        k = hg.reaches[self._river_click[0]]["river"]
        r = hg.rivers[k]
        from ..names import ru

        old = hg.display_name(k)
        text, ok = QInputDialog.getText(self, "Переименовать реку",
                                        "Новое имя (латиницей или кириллицей; пусто — сбросить):",
                                        text=old or "")  # fmt: skip
        if not ok:
            return
        overrides = dict(getattr(self.project.hydro, "river_name_overrides", {}) or {})
        if text.strip():
            overrides[r["key"]] = text.strip()
        else:
            overrides.pop(r["key"], None)
        self.project.hydro.river_name_overrides = overrides
        hg.overrides = dict(overrides)
        for attr in ("_place_labels",):
            if hasattr(self.project, attr):
                delattr(self.project, attr)
        self.view.update()
        self._apply_river_selection()
        was, now = ru(old) if old else "—", text.strip() or "сброшено"
        self.statusBar().showMessage(
            f"Река переименована: {was} → {now} (сохраните мир, чтобы имя осталось)"
        )

    def _close_hex_panel(self):
        self.hex_dock.hide()
        self.view.select_hex(None)
        self._show_info()

    def closeEvent(self, event):
        if self._worker is not None and self._worker.isRunning():
            self._worker.cancel()
            self._worker.wait()
        for job in getattr(self, "_warm_jobs", []):
            try:
                if job.isRunning():
                    job.wait()  # a few seconds at most; a child QThread must not outlive us
            except RuntimeError:  # the finished job was already deleted by Qt
                pass
        super().closeEvent(event)


def run(project_path: str | None = None) -> int:
    app = QApplication.instance() or QApplication(sys.argv)
    window = MainWindow()
    window.show()
    if project_path:
        window.load_path(project_path)
    elif os.environ.get("HEXWORLD_NO_START_DIALOG") != "1":
        # a new session starts with the world settings (seed, parameters, size, start)
        QTimer.singleShot(0, window.new_world)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(run())
