"""Generation profiles of Performance 2.0 (P7): STANDARD, FAST, REFERENCE.

A profile is a named set of settings applied on top of a config. STANDARD changes nothing
(the full physics of the default settings). FAST is an approximate full world whose every
difference from STANDARD is listed in :data:`DIFFERENCES`; it never replaces STANDARD in
acceptance. REFERENCE raises the accuracy settings.

Status (docs/perf2/STAGE4_REPORT.md §3): neither FAST candidate met the pre-registered
biome criterion (≥ 70 % on all three evaluation worlds; FAST-A 61 / 81 / 70 %, FAST-B
37 / 25 / 28 %). Both are **experimental** (:data:`EXPERIMENTAL`): available for quick
looks, never used by the physics tests or for acceptance.

The settings a profile changes are ordinary config fields, so they land in the world code
and in the checkpoint keys like any other setting: a FAST world is never mistaken for a
STANDARD one.
"""

from __future__ import annotations

import dataclasses

#: section -> {field: value}; "" is the top level of :class:`hexworld.config.Config`
FAST_A = {
    "earth": {"quality": "fast"},
    "atmosphere": {"quality": "fast"},
    "volcanism": {"physics_quality": "fast"},
    "topoclimate": {"quality": "preview"},
}
FAST_B = {
    **FAST_A,
    "history": {"time_step_ma": 2.0},
    "continents": {"skeleton_cells": 256},
}

PROFILES = {
    "standard": {},
    "fast": FAST_A,
    "fast_b": FAST_B,
    "reference": {
        "earth": {"quality": "high"},
        "atmosphere": {"quality": "high"},
        "volcanism": {"physics_quality": "high"},
        "topoclimate": {"quality": "reference"},
    },
}

#: profiles that failed their evaluation: quick looks only, not for physics tests
EXPERIMENTAL = frozenset({"fast", "fast_b"})

#: what each changed setting approximates (for the run report and the GUI)
DIFFERENCES = {
    ("earth", "quality"): "ocean spin-up 3 years instead of 4; ice-sheet step 500 instead of "
    "250 years",
    ("atmosphere", "quality"): "2 Picard iterations of the moisture normals instead of 3; "
    "60 instead of 160 members of the storm ensemble",
    ("volcanism", "physics_quality"): "analytic ash kernels instead of transported tephra",
    ("topoclimate", "quality"): "6 / 24 sub-hex samples per flat / mountain hex instead of "
    "12 / 48 (measured: dominant biome differs on 19-39 % of land hexes)",
    ("history", "time_step_ma"): "geological history in 2 Ma steps instead of 1 Ma",
    ("continents", "skeleton_cells"): "world raster 256 instead of 512 cells along the longer "
    "side (plates, geological history and world climate on a coarser grid; measured: a "
    "different world of the same seed, dominant biome differs on 63-75 % of land hexes)",
}


def apply(config, name: str):
    """A copy of ``config`` with the settings of profile ``name``."""
    if name not in PROFILES:
        raise ValueError(f"unknown profile {name!r}: {', '.join(PROFILES)}")
    out = config
    for section, values in PROFILES[name].items():
        if section == "":
            out = dataclasses.replace(out, **values)
        else:
            sub = dataclasses.replace(getattr(out, section), **values)
            out = dataclasses.replace(out, **{section: sub})
    return out


def differences(name: str, config=None) -> list[str]:
    """Human-readable list of what profile ``name`` approximates."""
    out = []
    if name in EXPERIMENTAL:
        out.append("experimental profile: failed its accuracy evaluation; not for physics tests")
    for section, values in PROFILES[name].items():
        for key, value in values.items():
            note = DIFFERENCES.get((section, key), "")
            where = f"{section}.{key}" if section else key
            out.append(f"{where} = {value}: {note}" if note else f"{where} = {value}")
    return out
