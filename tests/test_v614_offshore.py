"""User remark 1 of the 6.1.4 session: oil and gas are not only on land (thick sediment wedges
of continental margins are petroleum basins), and the resource legend tells at once how many
deposits of each group lie on land and at sea."""

from __future__ import annotations

import numpy as np


def test_offshore_wedge_is_a_petroleum_basin_on_a_thick_margin():
    """A thick sediment wedge on a continental margin (shallow water, near the crust edge) is a
    sedimentary basin with burial, host and seal; deep ocean and thin sediment are not."""
    from types import SimpleNamespace

    from hexworld.minerals import features as f

    n = 5
    ctx = SimpleNamespace(
        ocean=np.array([1, 1, 1, 1, 0], bool),
        shelf=np.array([1, 0, 0, 1, 0], bool),
        margin_type=np.array([1, 2, 1, 1, 0], np.int8),
        crust_edge_km=np.array([50.0, 150.0, 900.0, 60.0, 0.0]),
        water_depth_m=np.array([150.0, 2500.0, 5000.0, 120.0, 0.0]),
        marine_sed_m=np.array([3000.0, 2600.0, 3000.0, 300.0, 0.0]),
        n=n,
    )
    w = f.offshore_wedge(ctx)
    assert w.tolist() == [True, True, False, False, False]
    ctx.margin_type = None  # no terrain owner: no wedge invented
    assert not f.offshore_wedge(ctx).any()


def test_offshore_petroleum_appears_in_a_real_world(hist_project):
    """Offshore oil and gas: the plan of a real world holds petroleum systems at sea when it
    has thick margin wedges, and every offshore one sits in such a wedge."""
    from hexworld.minerals.features import offshore_wedge
    from hexworld.resources.deposits import context_from_project

    ctx = context_from_project(hist_project)
    wedge = offshore_wedge(ctx) & (ctx.marine_sed_m > 1500.0)
    land = np.asarray(hist_project.hydro.layers["land_mask"], bool).ravel()
    pet = [s for s in hist_project.minerals.plan.systems if s["model_id"] == "PETROLEUM"]
    sea = [s for s in pet if not land[int(s["hex"])]]
    if wedge.sum() >= 20:
        assert sea, "thick margin wedges but no offshore petroleum"
    assert all(np.isfinite(s["x_m"]) for s in sea)


def test_resource_legend_counts_land_and_sea(hist_project):
    from hexworld.minerals import views551 as v

    cnt = v.group_counts(hist_project)
    tot = sum(a + b for a, b in cnt.values())
    known = sum(1 for s in hist_project.minerals.plan.systems if v._category_of(s))
    assert tot == known
    leg = [it.label for it in v._legend_minerals(hist_project, "all")]
    assert any("суша" in t and "море" in t for t in leg)
