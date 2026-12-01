"""TZ 6.1.4: AI world atlas export — independent reference checks (N01–N12) and the budget,
selection and arithmetic rules of the exporter (no world needed)."""

from __future__ import annotations

import numpy as np
import pytest

from hexworld.aiexport import core

# -- N01–N12: independent reference arithmetic -------------------------------------------------


def test_n01_known_share_and_coverage():
    s = core.area_share(known_area=60, eligible_area=100, qualifying_area=30)
    assert s["share_of_known"] == pytest.approx(0.5)
    assert s["coverage"] == pytest.approx(0.6)


def test_n02_area_weighted_mean():
    assert core.weighted_mean([10, 30], [1, 3]) == pytest.approx(25.0)
    assert core.weighted_mean([np.nan, np.nan], [1, 1]) is None  # unknown, not zero


def test_n03_a21_distinct_lots_counted_once():
    lots = [{"id": "lot1", "t": 120}, {"id": "lot1", "t": 120}, {"id": "lot2", "t": 30}]
    assert core.sum_distinct(lots) == 150


def test_n04_a24_split_mouth_discharge():
    assert core.outlet_discharge([90, 60]) == 150  # the trunk upstream is not added


def test_n05_a25_continuous_navigation_stops_at_a_barrier():
    seg = [(100, True), (80, True), (20, False), (200, True)]
    assert core.continuous_length(seg) == 180


def test_n06_n07_n08_pixels_bytes_and_chars():
    std = core.profile("standard")
    assert 5 * 1920 * 1440 == std["max_total_pixels"]
    assert 1920 * 1440 * 4 == 11_059_200
    assert len("река") == 4 and len("река".encode()) == 8


def test_n09_sector_grid_half_open_and_orientation():
    g = core.SectorGrid(0, 0, 4000, 3000, 8, 6, y_down=False)  # y north
    assert g.sector(750, 2750) == "B1"
    assert g.sector(4000, 3000) == "H1" and g.sector(4000, 0) == "H6"  # far edge closed
    assert g.sector(500, 1500) == "B4"  # boundary belongs to the next cell
    gd = core.SectorGrid(0, 0, 4000, 3000, 8, 6, y_down=True)  # HexWorld: y south
    assert gd.sector(750, 250) == "B1"
    assert gd.span([10, 3990], [10, 2990]) == "A1–H6"


def test_n10_a18_a23_disjoint_partition_only():
    areas = {"R1": 1.2, "R2": 0.9, "R3": 2.1, "R4": 1.8, "B01": 3.0}
    assert core.disjoint_total(areas, {"R1", "R2", "R3", "R4"}) == pytest.approx(6.0)


def test_n11_a28_natural_and_hypothetical_edges_are_not_mixed():
    assert "hypothetical_portage" not in core.NATURAL_STATUSES
    assert "hypothetical_engineering" not in core.NATURAL_STATUSES
    assert set(core.RELATION_STATUSES) == set(core.profiles()["relation_statuses"])


def test_n12_a15_protected_rare_before_the_cap():
    cands = [{"id": "common1", "v": 100}, {"id": "common2", "v": 90}, {"id": "rare", "v": 5}]
    sel, info = core.select(cands, 2, [lambda c: c["v"]], protect=lambda c: c["id"] == "rare")
    assert [c["id"] for c in sel] == ["rare", "common1"]
    assert info["protected"] == 1


def test_a16_tie_at_cutoff_disclosed_and_stable():
    vals = [10, 9, 8, 5, 5, 5, 1]
    cands = [{"id": f"x{i}", "v": v} for i, v in enumerate(vals)]
    a, info = core.select(cands, 4, [lambda c: c["v"]])
    b, _ = core.select(list(reversed(cands)), 4, [lambda c: c["v"]])
    assert [c["id"] for c in a] == [c["id"] for c in b]
    assert [c["id"] for c in a] == ["x0", "x1", "x2", "x3"]  # tie broken by the stable id
    assert info["ties"] == ["x4", "x5"], "a tie at the cutoff must be disclosed"


def test_a17_unknown_is_not_zero():
    assert core.fmt_num(None) == "?" and core.fmt_num(float("nan")) == "?"
    assert core.fmt_num(0.0) == "0"
    assert core.fmt_share(0.0004) == "<0,1 %" and core.fmt_share(None) == "?"
    # unknown metric values rank after known ones, never as zero
    sel, _ = core.select([{"id": "a", "v": None}, {"id": "b", "v": 0.0}], 1, [lambda c: c["v"]])
    assert sel[0]["id"] == "b"


def test_a20_units_never_added_across_kinds():
    ok = [{"unit": "t", "value": 1}, {"unit": "t", "value": 2}]
    assert core.sum_same_unit(ok, "t") == 3
    with pytest.raises(ValueError):
        core.sum_same_unit(ok + [{"unit": "ct", "value": 5}], "t")


def test_a13_a14_budget_never_cuts_a_line_and_reports_overflow():
    rows = [[f"R{i:02d}", "x" * 40] for i in range(30)]
    sec = core.Section("t", "Таблица", header=["ID", "Текст"], rows=rows,
                       row_ids=[r[0] for r in rows], min_rows=3, priority=5)  # fmt: skip
    text, info = core.fit_budget(["# П", ""], [sec], 900, 1200)
    assert info["chars"] == len(text) <= 1200
    assert info["bytes"] == len(text.encode("utf-8"))
    assert "Показано" in text and "из 30" in text
    for line in text.splitlines():
        assert not line.startswith("|") or line.endswith("|")  # whole table rows only
    with pytest.raises(core.BudgetOverflow):
        core.fit_budget(["# П", "", "y" * 500], [sec], 300, 400)


def test_short_ids_unique_and_configured():
    ids = core.assign_short_ids("R", ["a", "b", "c"])
    assert list(ids.values()) == ["R01", "R02", "R03"]
    with pytest.raises(ValueError):
        core.assign_short_ids("R", ["a", "a"])
    pre = core.profiles()["short_id_prefixes"]
    assert len(set(pre.values())) == len(pre)


def test_profiles_match_the_reference_config():
    p = core.profiles()
    assert p["defaults"]["profile"] == "standard"
    assert not p["defaults"]["include_seed"] and not p["defaults"]["include_zip"]
    assert p["defaults"]["era_ids"] == ["classical_iron", "early_industrial"]
    for _k, pr in p["profiles"].items():
        assert len(pr["maps"]) <= pr["max_maps"]
        assert pr["text_target_chars"] <= pr["text_cap_chars"]


def test_a39_resource_symbols_distinct_per_group():
    pytest.importorskip("PySide6")
    from hexworld.aiexport.maps import GROUP_STYLE

    groups = {g["id"] for g in core.profiles()["resource_groups"]}
    assert set(GROUP_STYLE) == groups
    assert len({s for s, _c in GROUP_STYLE.values()}) == len(GROUP_STYLE)
