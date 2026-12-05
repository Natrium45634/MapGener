"""Automatic generation log (folder chosen once, written after every generation)."""

import json

import numpy as np

from hexworld import saved_worlds as sw
from hexworld.genlog import Recorder, collect, layer_stats, render_markdown, write_log


def test_recorder_wraps_progress_and_measures_spans():
    seen = []
    rec = Recorder()
    rep = rec.wrap(lambda s, f: seen.append((s, f)))
    rep("plates", 0.0)
    rep("plates", 1.0)
    rep("climate@3", 0.5)
    rec.finish()
    assert seen == [("plates", 0.0), ("plates", 1.0), ("climate@3", 0.5)]
    spans = rec.spans()
    assert [r["stage"] for r in spans] == ["plates", "climate"]
    assert all(r["duration_s"] >= 0 for r in spans)


def test_layer_stats_kinds():
    land = np.array([[True, False], [True, False]])
    assert layer_stats(np.array([[True, False], [False, False]]), land)["true_share"] == 0.25
    cat = layer_stats(np.array([[1, 1], [2, 3]], dtype=np.uint8), land)
    assert cat["categories"] == {"1": 2, "2": 1, "3": 1}
    f = layer_stats(np.array([[1.0, np.nan], [3.0, 5.0]], dtype=np.float32), land)
    assert f["min"] == 1.0 and f["max"] == 5.0 and f["nonfinite_share"] == 0.25
    assert f["mean_land"] == 2.0 and f["mean_ocean"] == 5.0


def test_write_log_on_a_generated_world(small_project, tmp_path):
    md, js = write_log(small_project, tmp_path / "logs", Recorder(), "v2")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["meta"]["format"] == "hexworld_genlog_v1"
    assert data["world"]["seed"] == small_project.config.seed
    assert data["world"]["world_code"].startswith("HW")
    assert 0 < data["geography"]["land_share"] < 1
    assert data["layers"]  # every hex layer summarised
    text = md.read_text(encoding="utf-8")
    assert "лог генерации" in text and "Ab12" in text


def test_failing_section_does_not_stop_the_log(small_project, monkeypatch):
    import hexworld.genlog as G

    def boom(project, land):
        raise RuntimeError("broken section")

    monkeypatch.setattr(G, "SECTIONS", (("climate", boom, True),) + G.SECTIONS[2:])
    d = collect(small_project)
    assert "broken section" in d["log_errors"]["climate"]
    assert "layers" in d
    assert "Разделы лога" in render_markdown(d)


def test_log_folder_is_chosen_once(tmp_path, monkeypatch):
    monkeypatch.delenv("HEXWORLD_GENLOG_DIR", raising=False)
    sw.set_generation_log_dir(tmp_path)
    assert sw.generation_log_dir() == tmp_path
    sw.set_generation_log_dir(None)  # switched off
    assert sw.generation_log_dir() is None
    sw.set_generation_log_dir(tmp_path)
    assert sw.generation_log_dir() == tmp_path


def test_gui_writes_the_log_in_the_background(small_project, tmp_path, monkeypatch):
    import os

    import pytest

    pytest.importorskip("PySide6")
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    from PySide6.QtWidgets import QApplication

    from hexworld.gui.app import MainWindow

    _app = QApplication.instance() or QApplication([])
    monkeypatch.setenv("HEXWORLD_GENLOG_DIR", str(tmp_path))
    w = MainWindow()
    titles = [a.text() for a in w.findChildren(type(w.names_action))]
    assert any("Папка логов генерации" in t for t in titles)
    rec = Recorder()
    rec.finish()
    w._write_generation_log(small_project, rec, "v2")
    job = w._genlog_jobs[-1]
    assert job.wait(120_000)
    _app.processEvents()
    logs = list(tmp_path.glob("*.md"))
    assert len(logs) == 1 and list(tmp_path.glob("*.json"))
    assert w._last_generation_log == str(logs[0])
    w.close()
