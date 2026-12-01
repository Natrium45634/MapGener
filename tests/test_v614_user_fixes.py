"""User fixes of the 6.1.4 session: a hover panel that never changes height (the map does
not jump when a river line adds a line of text) and per-kind map label toggles."""

from __future__ import annotations

import os

import pytest

pytest.importorskip("PySide6")


@pytest.fixture(scope="module")
def qapp():
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    return QApplication.instance() or QApplication([])


def test_hover_panel_height_is_constant(qapp, hist_project):
    from hexworld.gui.app import MainWindow

    os.environ["HEXWORLD_NO_START_DIALOG"] = "1"
    w = MainWindow()
    w._show_project(hist_project, "test")
    for _ in range(20):  # deferred start-up work (a remembered interface scale) settles first
        qapp.processEvents()
    h0 = w.hover.height()
    map_h = w.view.height()
    w._on_hover("одна строка")
    qapp.processEvents()
    w._on_hover("р. Длинная — приток р. Другая\nрасход 100 м³/с\nщелчок — выделить\nещё\nи ещё")
    qapp.processEvents()
    assert w.hover.height() == h0 and w.view.height() == map_h
    assert w.hover.text().count("\n") == w.HOVER_LINES - 1  # extra lines joined, not added
    w.close()


def test_label_kinds_can_be_switched_off(qapp, hist_project, tmp_path):
    from hexworld.gui.app import MainWindow

    os.environ["HEXWORLD_NO_START_DIALOG"] = "1"
    w = MainWindow()
    w._show_project(hist_project, "test")
    assert set(w.label_actions) >= {"river", "lake", "ocean", "mountains"}
    w.label_actions["river"].setChecked(False)
    assert "river" in w.view.hidden_label_kinds
    from hexworld import saved_worlds as sw

    assert "river" in sw.load_prefs()["hidden_label_kinds"]  # remembered between runs
    w._labels_all_off()
    assert w.view.hidden_label_kinds == set(w.label_actions)
    w._labels_all_on()
    assert not w.view.hidden_label_kinds
    w.close()
