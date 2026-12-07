"""Names of geomorphological regions (GM-08 §8.1), namespace ``geomorphology/names/v1``.

* The existing naming registry is reused first: a MOUNTAIN / HIGHLAND region that holds
  most of a named mountain system takes that name («горы Варгар»), an ICE region the name
  of the glacier label it overlaps; manual renames of the 6.1.3 registry are respected
  through ``names.feature_names``.
* New names come from the project's procedural generator (``names.make_names``) in a
  separate deterministic stream per family, allocated in a stable order (area desc,
  then first hex), with a morphologically fitting term (равнина / низменность /
  возвышенность / плато / нагорье / горы / котловина / долина ...).
* Small or weakly defined regions get a descriptive label instead of a new proper name
  («Предгорья гор Варгар», «Остров Елиянор — неразделённый регион»), so no name is
  invented for every small patch.
* G3 sections are descriptive inside their G2: «Северный хребет — горы Варгар».
The name is never a key: ids stay the identity, the GUI shows the path.
"""

from __future__ import annotations

import numpy as np

NAMESPACE = "geomorphology/names/v1"
#: regions below this area get a descriptive label instead of a new proper name, km²
PROPER_NAME_MIN_KM2 = 15_000.0

TERM = {
    "PLAIN": "равнина",
    "UPLAND_HILLS": "возвышенность",
    "TABLELAND": "плато",
    "HIGHLAND": "нагорье",
    "MOUNTAIN": "горы",
    "FOOTHILL": "предгорья",
    "BASIN_DEPRESSION": "котловина",
    "VALLEY": "долина",
    "ESCARPMENT_BREAKS": "уступ",
    "COASTAL_COMPLEX": "приморская низменность",
    "ICE_SURFACE_COMPLEX": "ледниковое плато",
    "MIXED": "край",
    "UNRESOLVED": "неопределённый район",
}
_STREAM_KIND = {
    "MOUNTAIN": "mountains",
    "HIGHLAND": "mountains",
    "FOOTHILL": "mountains",
    "ICE_SURFACE_COMPLEX": "ice",
    "BASIN_DEPRESSION": "lake",
    "VALLEY": "river",
}
_SECTION = {
    1: ("хребет", "ый"),
    2: ("долина", "ая"),
    0: ("склоны", "ые"),
    3: ("низменность", "ая"),
    4: ("равнина", "ая"),
    5: ("возвышенная равнина", "ая"),
}


def term(family: str, mean_z: float) -> str:
    if family == "PLAIN":
        return (
            "низменность"
            if mean_z < 200.0
            else ("равнина" if mean_z < 500.0 else "возвышенная равнина")
        )
    return TERM.get(family, "район")


def proper_names(seed: str, family: str, count: int, level: int = 2) -> list[str]:
    """``count`` distinct Cyrillic names from the project's syllable generator, in an own
    deterministic stream ``geomorphology/names/v1/G<level>/<family>`` of the world seed."""
    from ..names import _END, _MID, _START, ru
    from ..rng import Stream

    stream = Stream(seed, f"{NAMESPACE}/G{level}/{family}")
    ends = _END.get(_STREAM_KIND.get(family, "plain"), _END["plain"])
    out, used = [], set()
    for i in range(count):
        for _attempt in range(8):
            name = _START[stream.integer(len(_START))]
            if stream.integer(3) > 0:
                name += _MID[stream.integer(len(_MID))]
            name += ends[stream.integer(len(ends))]
            if name not in used:
                break
        else:
            name = f"{name} {i + 1}"
        used.add(name)
        out.append(ru(name))
    return out


def compass(dx: float, dy: float) -> str:
    """Eight-point direction of (dx east, dy south) as an adjective stem."""
    ang = (np.degrees(np.arctan2(-dy, dx)) + 360.0) % 360.0  # 0 = east, counter-clockwise
    k = int(((ang + 22.5) % 360.0) // 45.0)
    # k: 0 E, 1 NE, 2 N, 3 NW, 4 W, 5 SW, 6 S, 7 SE
    return (
        "Восточн",
        "Северо-восточн",
        "Северн",
        "Северо-западн",
        "Западн",
        "Юго-западн",
        "Южн",
        "Юго-восточн",
    )[k]


def section_name(code: int, dx: float, dy: float, central: bool) -> str:
    noun, end = _SECTION.get(int(code), ("участок", "ый"))
    adj = "Центральн" if central else compass(dx, dy)
    # adjective agreement: «Северный хребет», «Северная долина», «Северные склоны»
    if end == "ая":
        a = adj + "ая"
    elif end == "ые":
        a = adj + "ые"
    else:
        a = adj + "ый"
    return f"{a} {noun}"
