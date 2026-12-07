"""HAZ-03: cascade links between events (``parent_event_id``).

Children are written next to their parents in ``hazard_events.jsonl``:

* eruption class -> lahar (``volcano.flow_atlas``: water and loose tephra both needed);
* earthquake -> tsunami: a subduction-interface event of Mw >= 7.5 (an interface
  rupture under water lifts the sea floor); arrival times are the tsunami part's paths,
  no wave height;
* earthquake -> landslides: the area with triggered landslides grows as
  ``log10 A[km^2] = M - 3.46`` (Keefer & Wilson 1989, mean of world events); the child
  lists the land hexes within ``sqrt(A / pi)`` of the epicentre whose static landslide
  share (``extra``) is above 1 %.
"""

from __future__ import annotations

import math

import numpy as np

from . import core

TSUNAMI_MIN_MW = 7.5
LANDSLIDE_MIN_MW = 5.5


def landslide_area_km2(mw: float) -> float:
    """Area with earthquake-triggered landslides (Keefer & Wilson 1989)."""
    return 10.0 ** (float(mw) - 3.46)


def earthquake_children(project, catalog, tsunami=None, landslide_share=None) -> list[dict]:
    lay = project.layout
    wrap = core.wraps_east_west(project)
    land = project.hydro.layers["land_mask"].astype(bool).ravel()
    share = None if landslide_share is None else np.nan_to_num(
        np.asarray(landslide_share, dtype=np.float64)).ravel()  # fmt: skip
    coast = None
    if tsunami is not None:
        coast = np.asarray(tsunami["coastal_arrival_min"], dtype=np.float64).ravel()
    out = []
    for e in catalog:
        eid = e["event_id"]
        if e["source_type"] == "subduction_interface" and e["mw"] >= TSUNAMI_MIN_MW:
            idx, _ = core.hexes_within(lay, e["x_km"], e["y_km"], 600.0, wrap=wrap)
            reached = idx[np.isfinite(coast[idx])] if coast is not None else idx[:0]
            out.append(
                {
                    "event_id": "TS" + eid[2:],
                    "parent_event_id": eid,
                    "kind": "tsunami",
                    "time_yr": e["time_yr"],
                    "source_mw": e["mw"],
                    "coastal_hexes_within_600km": int(reached.size),
                    "first_coastal_arrival_min": (
                        float(np.nanmin(coast[reached])) if reached.size else None
                    ),
                    "note": "long-wave paths of the tsunami part; no wave height or run-up",
                }
            )
        if e["mw"] >= LANDSLIDE_MIN_MW and share is not None:
            a = landslide_area_km2(e["mw"])
            r = math.sqrt(a / math.pi)
            idx, _ = core.hexes_within(lay, e["x_km"], e["y_km"], r, wrap=wrap)
            idx = idx[land[idx] & (share[idx] > 0.01)]
            if idx.size:
                out.append(
                    {
                        "event_id": "LS" + eid[2:],
                        "parent_event_id": eid,
                        "kind": "earthquake_landslides",
                        "time_yr": e["time_yr"],
                        "source_mw": e["mw"],
                        "affected_area_km2": round(a, 1),
                        "radius_km": round(r, 1),
                        "susceptible_hexes": [int(i) for i in idx],
                    }
                )
    return out
