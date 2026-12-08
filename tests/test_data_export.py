"""Fertility, elevation and glacier data exports: files, columns, units, totals."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from hexworld import data_export as D


def test_fertility_export(hist_project, tmp_path):
    files = D.export_fertility(hist_project, tmp_path)
    names = {Path(p).name for p in files}
    assert names == {"fertility_hexes.csv", "fertility_summary.json", "fertility_fields.npz",
                     "fertility_manifest.json"}  # fmt: skip
    pot = hist_project.resources.layers["soil_fertility_potential"]
    with open(tmp_path / "fertility_hexes.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == int(np.isfinite(pot).sum()) > 0
    r0 = rows[0]
    assert float(r0["fertility_potential"]) == np.float64(
        pot[int(r0["row"]), int(r0["col"])]
    ).round(4)
    s = json.loads((tmp_path / "fertility_summary.json").read_text(encoding="utf-8"))
    assert sum(c["hexes"] for c in s["by_class"].values()) == s["soil_hexes"]
    assert abs(sum(s["limiting_factor_share"].values()) - 1.0) < 1e-3
    m = json.loads((tmp_path / "fertility_manifest.json").read_text(encoding="utf-8"))
    assert m["units"]["soil_ph"]["unit"]
    assert set(m["files"]) == names
    npz = np.load(tmp_path / "fertility_fields.npz")
    assert np.array_equal(npz["soil_fertility_potential"], pot, equal_nan=True)


def test_elevation_export(hist_project, tmp_path):
    files = D.export_elevation(hist_project, tmp_path)
    assert len(files) == 4
    lay = hist_project.layout
    with open(tmp_path / "elevation_hexes.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == lay.width * lay.height
    s = json.loads((tmp_path / "elevation_summary.json").read_text(encoding="utf-8"))
    land = sum(b["hexes"] for b in s["land_bands_m"])
    sea = sum(b["hexes"] for b in s["ocean_depth_bands_m"])
    assert land == s["land"]["n"] and sea == s["ocean_depth"]["n"]
    assert (
        s["highest"][0]["elevation_m"] == s["land"]["max"]
        or abs(s["highest"][0]["elevation_m"] - s["land"]["max"]) < 0.1
    )
    surf = {r["surface"] for r in rows}
    assert surf <= {"land", "lake", "ocean", "inland_water"}
    npz = np.load(tmp_path / "elevation_fields.npz")
    assert npz["elevation_m"].shape == (lay.height, lay.width)
    m = json.loads((tmp_path / "elevation_manifest.json").read_text(encoding="utf-8"))
    assert "elevation_m" in m["units"] and m["crs"]


def test_glaciers_export(hist_project, tmp_path):
    from hexworld.cryo import stage as CS

    C, s0 = CS.canonical(hist_project)
    assert C is not None
    files = D.export_cryosphere(hist_project, tmp_path)
    names = {Path(p).name for p in files}
    assert names == {"glaciers_hexes.csv", "glaciers_bodies.csv", "glaciers_summary.json",
                     "glaciers_fields.npz", "glaciers_manifest.json"}  # fmt: skip
    with open(tmp_path / "glaciers_hexes.csv", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    f = np.nan_to_num(np.asarray(C["cryo_body_fraction_cell"], np.float64))
    assert len(rows) >= int((f > 0).sum())
    # masses per hex add up to the published stock
    ice = sum(float(r["ice_mass_kg"]) for r in rows if r["ice_mass_kg"])
    total = float(np.nan_to_num(np.asarray(C["cryo_ice_mass_kg"], np.float64)).sum())
    assert abs(ice - total) <= 1e-5 * max(total, 1.0)
    for r in rows:
        if r["ice_id"]:
            assert int(r["ice_id"]) >= 0 and r["ice_form"] != "none"
    s = json.loads((tmp_path / "glaciers_summary.json").read_text(encoding="utf-8"))
    assert s["revision"] == s0["revision"] and s["status"] == s0["status"]
    assert s["water_coupling_ready"] == (not s["water_coupling_gate"])
    with open(tmp_path / "glaciers_bodies.csv", encoding="utf-8") as fh:
        bodies = list(csv.DictReader(fh))
    assert len(bodies) == min(s0["bodies"], 200)
    npz = np.load(tmp_path / "glaciers_fields.npz")
    assert np.array_equal(npz["cryo_body_fraction_cell"], C["cryo_body_fraction_cell"],
                          equal_nan=True)  # fmt: skip
    m = json.loads((tmp_path / "glaciers_manifest.json").read_text(encoding="utf-8"))
    assert set(m["files"]) == names and m["cryosphere_revision"] == s0["revision"]
    assert m["units"]["cryo_ice_mass_kg"]["column"] == "ice_mass_kg"


def test_gui_menu_and_cli(hist_project, tmp_path, monkeypatch):
    import os

    import pytest

    from hexworld import cli
    from hexworld.io import save_project

    proj = save_project(hist_project, tmp_path / "p")
    assert cli.main(["elevation-export", str(proj), str(tmp_path / "e")]) == 0
    assert (tmp_path / "e" / "elevation_manifest.json").exists()
    assert cli.main(["resources", str(proj), "--export-fertility", str(tmp_path / "f")]) == 0
    assert (tmp_path / "f" / "fertility_hexes.csv").exists()
    assert cli.main(["glaciers-export", str(proj), str(tmp_path / "c")]) == 0
    assert (tmp_path / "c" / "glaciers_hexes.csv").exists()

    monkeypatch.setenv("HEXWORLD_DATA_DIR", str(tmp_path / "data"))
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    os.environ["HEXWORLD_NO_START_DIALOG"] = "1"
    try:
        from PySide6.QtWidgets import QApplication
    except ImportError as exc:
        pytest.skip(f"Qt unavailable: {exc}")
    QApplication.instance() or QApplication([])
    from hexworld.gui.app import MainWindow

    w = MainWindow()
    w._show_project(hist_project, "test")
    titles = [a.text() for m in w.menuBar().findChildren(type(w.menuBar().actions()[0].menu()))
              for a in m.actions()]  # fmt: skip
    assert any("Экспорт плодородия" in t for t in titles)
    assert any("Экспорт высот" in t for t in titles)
    assert any("Экспорт ледников" in t for t in titles)
    assert len(w.export_fertility(str(tmp_path / "g1"))) == 4
    assert len(w.export_elevation(str(tmp_path / "g2"))) == 4
    assert len(w.export_glaciers(str(tmp_path / "g3"))) == 5
    w.close()
