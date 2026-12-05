"""Names of the place of a hex: the summit or volcano at it and the regions around it
(``toponymy.places``), shown in the card of the hex panel and the «Положение» section."""

from __future__ import annotations

import numpy as np

from hexworld.hex_description import describe
from hexworld.hex_report import hex_report
from hexworld.toponymy.places import landform_regions, place_of, point_names


def test_named_summits_and_volcanoes_lead_the_line(hist_project):
    p = hist_project
    pts = point_names(p)
    assert pts, "a generated world has named summits"
    w = p.layout.width
    for h, (title, _type) in list(pts.items())[:30]:
        line = place_of(p, h % w, h // w)["line"]
        assert line.startswith(title)
        assert title.split(" ")[0] in ("гора", "холм", "вулкан", "подводный", "кальдера",
                                       "подводная", "лавовое", "долина")  # fmt: skip
    summits = [t for t, ty in pts.values() if ty == "summit"]
    assert all(t.endswith(" м)") for t in summits)


def test_every_land_hex_has_a_region_and_mountains_name_their_system(hist_project):
    p = hist_project
    land = p.layer("land_mask").astype(bool)
    mount = p.layer("mountain_system_id")
    rows, cols = np.nonzero(land)
    with_region = 0
    for r, c in zip(rows[::7], cols[::7], strict=True):
        pl = place_of(p, int(c), int(r))
        with_region += bool(pl["regions"])
        if mount[r, c] >= 0 and pl["regions"]:
            assert any(x.startswith("горы ") for x in pl["regions"])
    assert with_region >= 0.95 * len(rows[::7])
    ocean = p.layer("ocean_mask").astype(bool)
    r, c = np.argwhere(ocean)[len(np.argwhere(ocean)) // 2]
    reg = place_of(p, int(c), int(r))["regions"]
    assert reg and ("море" in reg[0] or "океан" in reg[0])


def test_landform_regions_are_large_and_named_by_height(hist_project):
    lab, titles = landform_regions(hist_project)
    assert titles and len(set(titles)) == len(titles)
    assert all(t.split(" ")[0] in ("низменность", "возвышенность", "плато") for t in titles)
    sizes = np.bincount(lab[lab >= 0].ravel(), minlength=len(titles))
    assert sizes.min() > 0


def test_card_and_report_show_the_place(hist_project):
    p = hist_project
    pts = point_names(p)
    h = next(h for h, (_t, ty) in pts.items() if ty == "summit")
    col, row = h % p.layout.width, h // p.layout.width
    d = describe(p, col, row)
    assert d["place_name"] == pts[h][0]
    facts = dict(d["facts"])
    assert facts["Название"] == pts[h][0] and facts["Регион"]
    rep = hex_report(p, col, row)
    place = dict(next(s for s in rep.sections if s.key == "place").rows)
    assert place["Название"] == pts[h][0]
    assert place["Регион"] == ", ".join(d["place_regions"])
