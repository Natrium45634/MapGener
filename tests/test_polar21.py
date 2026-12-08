"""Polar 2.1 (cold / polar sub-biome diversity): palette, zoom tiers, regional stage,
display modes and the §9 diagnostics against the independent TZ auditors.

Modest on purpose: the per-type physical fixtures of the 13 new types live in
``test_subbiomes.py`` (positive + every condition false / unknown / forbidden)."""

from __future__ import annotations

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

from hexworld import views
from hexworld.subbiomes import catalog, spatial_metrics, views21
from hexworld.subbiomes import regions as G

TOOLS = Path(__file__).resolve().parents[1] / "tools" / "polar"


def _tool(name):
    spec = importlib.util.spec_from_file_location(f"tz_{name}", TOOLS / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def world(hist_project):
    catalog.invalidate(hist_project)
    hist_project.__dict__.pop(G.CACHE, None)
    return hist_project


# -- pure helpers -------------------------------------------------------------------------------
def test_palette_is_offset_from_the_prototype_and_distinct():
    demo = G._hex_rgb(G.DEMO_PARENT)
    pal = G.adapted_palette(demo)
    for tid in G.FRAMEWORK + G.LINEAR:
        code = catalog.R.index()[tid]
        assert np.abs(pal[code] - G.swatch(tid)).max() <= 1.0, tid  # the parent IS the demo
    assert float(G.ciede2000(demo, demo)) == pytest.approx(0.0, abs=1e-9)
    polar = ("POLAR_BEDROCK_DESERT", "POLAR_GRAVEL_DESERT", "POLAR_SAND_DESERT")
    for i, a in enumerate(polar):
        for b in polar[i + 1 :]:
            assert float(G.ciede2000(G.swatch(a), G.swatch(b))) > 2.0, (a, b)


def test_zoom_tiers_and_hysteresis():
    assert [G.tier_of(px) for px in (2, 3.9, 4, 11.9, 12, 40)] == [0, 0, 1, 1, 2, 2]
    # near a threshold the previous tier is kept (no flicker on small zoom steps)
    assert G.tier_of(4.2, previous=0) == 0
    assert G.tier_of(11.0, previous=2) == 2
    assert G.tier_of(3.8, previous=1) == 1
    assert views21.tier(frozenset({"lod:1:6.5"})) == 1
    assert views21.tier(frozenset()) == 2  # export / no zoom: the detailed tier


def test_S01_S03_components_and_metrics_match_the_tz_auditor():
    nb = np.full((4, 6), -1)
    nb[0, 0], nb[1, 0], nb[1, 1], nb[2, 0], nb[2, 1], nb[3, 1] = 1, 0, 2, 1, 3, 2
    comp = G._components(np.array([5, 5, 7, 7]), nb, np.ones(4, bool))
    assert comp.tolist() == [0, 0, 1, 1]
    nodes = [
        dict(hex_id=str(i), parent_id="polar", scope_id="0", area_km2=10, subbiome=lab)
        for i, lab in enumerate(["A", "A", "B", "mixed"])
    ]
    edges = [dict(a=str(a), b=str(b), edge_km=2) for a, b in ((0, 1), (1, 2), (2, 3))]
    ours = spatial_metrics.audit(nodes, edges, complete_graph=True)
    theirs = _tool("spatial_audit").audit(nodes, edges, complete_graph=True)
    assert ours == theirs


# -- on a generated world ---------------------------------------------------------------------
def test_modes_render_parent_tier_keeps_the_exact_biome_colour(world):
    from hexworld.biomes.registry import BIOME_RGB

    base = BIOME_RGB[world.biomes.layers["dominant_biome"].astype(int)]
    far = views.view_rgb(world, "biomes", "sub_auto", frozenset({"lod:0:2.0"}))
    assert np.array_equal(far, base)  # far zoom: the parent colour, untouched
    for mode in views21.MODE_TITLES:
        rgb = views.view_rgb(world, "biomes", mode, frozenset({"coast", "lod:1:6.0"}))
        assert rgb.shape == base.shape and rgb.dtype == np.uint8
        assert views.VIEWS["biomes"].legend(world, mode)


def test_regional_stage_only_generalises_framework_classes(world):
    s = G.stages(world)
    changed = s["reason"] == 1
    fw = [catalog.R.index()[t] for t in G.FRAMEWORK]
    lin = [catalog.R.index()[t] for t in G.LINEAR]
    assert np.isin(s["regional"][changed], fw).all()
    assert not np.isin(s["raw"][changed], lin).any()  # rivers / lakes / salt never absorbed
    assert np.array_equal(s["detail"], s["raw"])


def test_I01_exports_pass_the_tz_auditors(world, tmp_path):
    from hexworld.subbiomes import polar_diag

    out = polar_diag.export(world, tmp_path)
    with open(tmp_path / "polar_hexes.csv", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == out["rows"]
    if rows:
        rep = _tool("polar_audit").audit(rows)
        bad = {k for k in rep["counts"] if k.startswith("error:")}
        # the only accepted hard error is the documented source mismatch (facet glacier cover
        # of accumulation areas without modelled ice mass), never a broken fraction or SMB
        assert bad <= {"error:ice_thickness_inconsistent"}, rep["counts"]
    funnel = list(csv.reader(open(tmp_path / "subbiome_gate_funnel.csv", encoding="utf-8")))
    for r in funnel[1:]:
        steps = [float(x) for x in r[3:8]]  # a funnel only narrows
        assert all(a + 1e-6 >= b for a, b in zip(steps[:-1], steps[1:], strict=True)), r
    for stage in ("raw", "regional", "detail"):
        m = json.loads((tmp_path / f"polar_spatial_{stage}.json").read_text(encoding="utf-8"))
        assert m["status"] in ("METRICS_ONLY", "NO_COLD_BARREN")
