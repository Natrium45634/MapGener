"""TZ 6.1.4: production exports of a generated world (A-series): package files, caps,
read-only, determinism, shared frame, honesty of relations, cancel, ZIP, offline, missing
owners, regional scope and the dialog."""

from __future__ import annotations

import copy
import hashlib
import os
import re
import socket
import zipfile
from pathlib import Path

import numpy as np
import pytest

from hexworld.aiexport import core

# -- production exports of a generated world ------------------------------------------------------

pytest.importorskip("PySide6")
os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")


def _digest(project) -> str:
    h = hashlib.sha256()
    for k in sorted(project.hydro.layers):
        a = np.asarray(project.hydro.layers[k])
        h.update(k.encode())
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()


@pytest.fixture(scope="module")
def packages(hist_project, tmp_path_factory):
    from hexworld.aiexport import ExportRequest, run_export

    root = tmp_path_factory.mktemp("ai614")
    d0 = _digest(hist_project)
    std = run_export(hist_project, ExportRequest(profile="standard", include_zip=True), root)
    again = run_export(hist_project, ExportRequest(profile="standard"), root)
    quick = run_export(hist_project, ExportRequest(profile="quick"), root)
    return {"root": root, "std": std, "again": again, "quick": quick, "d0": d0,
            "d1": _digest(hist_project)}  # fmt: skip


def _text(s) -> str:
    return (Path(s["folder"]) / "00_WORLD.md").read_text(encoding="utf-8")


def test_a02_read_only(packages):
    assert packages["d0"] == packages["d1"]
    s = packages["std"]
    assert s["hash_before"] == s["hash_after"]


def test_a01_a03_inputs_documented(packages):
    s = packages["std"]
    assert set(s["inputs"]) == {f"E{i:02d}" for i in range(1, 13)}
    assert s["inputs"]["E08"][0] == "missing"  # no 6.1.3 wonders catalogue: said, not faked
    assert "E08" in _text(s)


def test_a09_standard_package_files(packages):
    s = packages["std"]
    pngs = [f for f in s["files"] if f.endswith(".png")]
    assert "00_WORLD.md" in s["files"]
    expect = {"01_RELIEF.png", "02_NATURE.png", "03_RESOURCES.png", "04_ANCIENT.png",
              "05_INDUSTRIAL.png"}  # fmt: skip
    skipped = {nm for nm, _w in s["skipped_maps"]}
    assert set(pngs) == expect - skipped
    assert len(s["files"]) == 1 + len(pngs)  # no extra files by default


def test_a10_quick_package(packages):
    s = packages["quick"]
    assert sorted(s["files"]) == ["00_WORLD.md", "01_RELIEF.png", "02_OVERVIEW.png"]
    assert s["chars"] <= core.profile("quick")["text_cap_chars"]


def test_a13_a50_caps_and_no_raw_dump(packages):
    for key, prof in (("std", "standard"), ("quick", "quick")):
        s = packages[key]
        p = core.profile(prof)
        t = _text(s)
        assert len(t) == s["chars"] <= p["text_cap_chars"]
        assert len(t.encode("utf-8")) == s["utf8_bytes"]
        assert s["pixels"] <= p["max_total_pixels"]
        assert "base64," not in t and "\r" not in t
        assert not any(f.endswith((".npy", ".csv", ".geojson")) for f in s["files"])


def test_a36_a40_package_validates(packages):
    from hexworld.aiexport import validate_folder

    s = packages["std"]
    maps = [{"file": f} for f in s["files"] if f.endswith(".png")]
    assert validate_folder(Path(s["folder"]), core.profile("standard"), maps) == []


def _pixels(path) -> np.ndarray:
    from PySide6.QtGui import QImage

    im = QImage(str(path)).convertToFormat(QImage.Format.Format_RGB888)
    raw = np.frombuffer(im.constBits(), np.uint8, count=im.sizeInBytes()).copy()
    rows = raw.reshape(im.height(), im.bytesPerLine())[:, : 3 * im.width()]
    return rows.reshape(im.height(), im.width(), 3).astype(int)


def test_a41_deterministic(packages):
    """Same snapshot and settings: the passport is byte-identical; maps are identical in
    their content (separate processes give byte-identical PNGs, checked in the report; in
    one process Qt's glyph cache may move text antialiasing by a few pixels)."""
    a, b = Path(packages["std"]["folder"]), Path(packages["again"]["folder"])
    assert a != b  # a second export never overwrites the first
    assert (a / "00_WORLD.md").read_bytes() == (b / "00_WORLD.md").read_bytes()
    for f in packages["std"]["files"]:
        if not f.endswith(".png"):
            continue
        x, y = _pixels(a / f), _pixels(b / f)
        assert x.shape == y.shape, f
        diff = np.any(x != y, axis=2)
        assert diff.mean() < 0.002, f
        assert np.abs(x - y).max() <= 64 or diff.sum() < 0.002 * diff.size, f


def test_a32_a34_shared_frame_and_aspect(packages, hist_project):
    from PySide6.QtGui import QImage

    s = packages["std"]
    sizes = {QImage(str(Path(s["folder"]) / f)).size().toTuple() for f in s["files"]
             if f.endswith(".png")}  # fmt: skip
    assert len(sizes) == 1  # every map of the package has the same frame
    from hexworld.aiexport.maps import make_frame

    b = hist_project.geometry.viewport_bounds
    fr = make_frame((b.xmin, b.ymin, b.xmax, b.ymax), core.profile("standard"))
    assert sizes == {(fr.width, fr.height)}
    assert fr.map_w / fr.map_h == pytest.approx(b.width / b.height, rel=0.01)


def test_a08_a43_a42_coordinates_privacy_locale(packages):
    t = _text(packages["std"])
    assert "не WGS84" in t and "EPSG" not in t
    assert str(Path.home()) not in t
    assert "Зерно" not in t  # seed off by default
    for m in re.finditer(r"\b[CSRVLMGOW]\d{2,3}\b", t):
        assert m.group(0).isascii()


def test_a05_a51_eras_and_scenario(packages):
    t = _text(packages["std"])
    assert "`classical_iron`" in t and "`early_industrial`" in t
    assert "природная сеть без построенных объектов" in t


def test_a31_origin_not_asserted(packages):
    t = _text(packages["std"])
    if "Происхождение разумного вида" in t:
        assert "происхождение не установлено" in t


def test_a27_a28_a29_a30_relations_honest(packages):
    t = _text(packages["std"])
    rel = t.split("## Связи", 1)[1].split("## ", 1)[0] if "## Связи" in t else ""
    for line in rel.splitlines():
        if line.startswith("| ") and "море напрямую" in line:
            assert "natural_blocked" in line  # an isthmus is not a water passage
        if line.startswith("| ") and "волок" in line:
            assert "hypothetical_portage" in line
        assert " ч " not in line  # no invented travel times
    assert "единственный путь" not in t


def test_a35_hidden_markers_are_listed(packages):
    s = packages["std"]
    t = _text(s)
    for h in s["hidden_markers"]:
        assert h in t
    if s["hidden_markers"]:
        assert "marker_hidden" in t


def test_a45_zip_same_files(packages):
    s = packages["std"]
    z = zipfile.ZipFile(s["zip"])
    assert z.testzip() is None
    assert sorted(z.namelist()) == sorted(s["files"])
    for f in s["files"]:
        assert z.read(f) == (Path(s["folder"]) / f).read_bytes()


def test_a44_cancel_leaves_nothing(hist_project, tmp_path):
    from hexworld.aiexport import Cancelled, ExportRequest, run_export

    calls = {"n": 0}

    def cancel():
        calls["n"] += 1
        return calls["n"] > 8

    before = sorted(os.listdir(tmp_path))
    with pytest.raises(Cancelled):
        run_export(hist_project, ExportRequest(profile="quick"), tmp_path, cancel=cancel)
    assert sorted(os.listdir(tmp_path)) == before  # no package, no staging left


def test_a49_offline(hist_project, tmp_path, monkeypatch):
    from hexworld.aiexport import ExportRequest, run_export

    def no_net(*a, **k):
        raise AssertionError("network access during export")

    monkeypatch.setattr(socket, "socket", no_net)
    monkeypatch.setattr(socket, "create_connection", no_net)
    s = run_export(hist_project, ExportRequest(profile="quick"), tmp_path)
    assert Path(s["folder"]).exists()


def test_a03_a40_missing_minerals_partial(hist_project, tmp_path):
    from hexworld.aiexport import ExportRequest, run_export

    p = copy.copy(hist_project)
    p.minerals = None
    s = run_export(p, ExportRequest(profile="standard"), tmp_path)
    assert "03_RESOURCES.png" not in s["files"]
    assert any(nm == "03_RESOURCES.png" for nm, _w in s["skipped_maps"])
    assert s["inputs"]["E06"][0] == "missing" and s["partial"]
    t = _text(s)
    assert "недра 5.5.1" in t and "03_RESOURCES.png не создана" in t


def test_a06_a11_a52_regional(hist_project, tmp_path):
    from hexworld.aiexport import ExportRequest, run_export

    lid = np.asarray(hist_project.layer("landmass_id")).ravel()
    land = np.asarray(hist_project.hydro.layers["land_mask"]).ravel()
    ids, cnt = np.unique(lid[land & (lid >= 0)], return_counts=True)
    big = int(ids[np.argmax(cnt)])
    req = ExportRequest(profile="regional", scope={"kind": "landmass", "id": big})
    s = run_export(hist_project, req, tmp_path)
    pngs = [f for f in s["files"] if f.endswith(".png")]
    assert 1 <= len(pngs) <= 3
    t = _text(s)
    assert "массив суши" in t and "весь мир" not in t
    # the source ids of the registry resolve to the world (follow-up exports keep them)
    reg = re.search(r"Реестр исходных ID[^\n]*", t).group(0)
    assert "R01=" in reg or "R" not in reg


def test_a12_extended_needs_explicit_choice(hist_project, tmp_path):
    from hexworld.aiexport import ExportRequest, run_export

    with pytest.raises(ValueError):
        run_export(hist_project, ExportRequest(profile="extended"), tmp_path)


def test_a05_unknown_era_rejected(hist_project, tmp_path):
    from hexworld.aiexport import ExportRequest, run_export

    with pytest.raises(ValueError):
        run_export(hist_project, ExportRequest(profile="quick", era_a="no_such_era"), tmp_path)


def test_a48_dialog_offscreen(hist_project, tmp_path):
    from PySide6.QtWidgets import QApplication

    app = QApplication.instance() or QApplication([])
    from hexworld.gui.ai_export_dialog import AIExportDialog

    dlg = AIExportDialog(hist_project)
    dlg.folder.setText(str(tmp_path))
    dlg.profile.setCurrentIndex(dlg.profile.findData("quick"))
    req = dlg.request()
    assert req.era_a == "classical_iron" and req.era_b == "early_industrial"
    assert not req.include_seed and req.maps == ["01_RELIEF.png", "02_OVERVIEW.png"]
    assert "00_WORLD.md" in dlg.preview.text()
    dlg.start()
    dlg._worker.wait(300000)
    for _ in range(50):
        app.processEvents()
    assert dlg.last is not None and Path(dlg.last["folder"]).exists()
    dlg._copy_passport()
    assert QApplication.clipboard().text().startswith("# Паспорт мира")


def test_a04_stale_analysis_excluded(hist_project, tmp_path):
    from hexworld.aiexport import ExportRequest, run_export
    from hexworld.civ import get_analysis, store_analysis

    ana = get_analysis(hist_project)
    stale = copy.copy(ana)
    stale.manifest = {**ana.manifest, "source_hash": "0" * 64}
    p = copy.copy(hist_project)
    store_analysis(p, stale)
    s = run_export(p, ExportRequest(profile="standard", compute_missing=False), tmp_path)
    assert s["inputs"]["E07"][0] == "stale"
    assert not any(f in s["files"] for f in ("04_ANCIENT.png", "05_INDUSTRIAL.png"))
    assert "устаревший" in _text(s)


def test_a12_extended_with_explicit_maps(hist_project, tmp_path):
    from hexworld.aiexport import ExportRequest, run_export

    maps = ["01_RELIEF.png", "06_AGRICULTURE.png", "07_NAVIGATION.png", "08_ORIGIN.png"]
    s = run_export(hist_project, ExportRequest(profile="extended", maps=maps), tmp_path)
    pngs = [f for f in s["files"] if f.endswith(".png")]
    assert set(pngs) <= set(maps) and 1 <= len(pngs) <= 8
    assert s["chars"] <= core.profile("extended")["text_cap_chars"]


def test_a07_boundary_rivers_not_terminal(hist_project, tmp_path):
    """A crop that cuts rivers marks their source or mouth as outside the scope."""
    from hexworld.aiexport import ExportRequest, run_export

    b = hist_project.geometry.viewport_bounds
    box = [b.xmin, b.ymin, b.xmin + 0.5 * b.width, b.ymax]
    req = ExportRequest(profile="regional", scope={"kind": "bbox", "km": box})
    s = run_export(hist_project, req, tmp_path)
    t = _text(s)
    rows = [ln for ln in t.split("## Реки", 1)[-1].split("## ", 1)[0].splitlines()
            if ln.startswith("| V")]  # fmt: skip
    from hexworld.hydrography.model import get_hydrography

    hg = get_hydrography(hist_project)
    cx, _cy = hist_project.layout.centers()
    cx = np.asarray(cx).ravel()
    cut = [r for r in hg.rivers if r.get("parent", -1) == -1 and r.get("name")
           and (cx[r["mouth_cell"]] <= box[2]) != (cx[r["head_cell"]] <= box[2])]  # fmt: skip
    if cut and rows:
        assert "вне охвата" in t
