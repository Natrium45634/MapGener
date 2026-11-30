"""Civilization potential, hypothetical anthropogenesis prerequisites and river civilization
geography (TZ 6.0 / 6.0.1).

An analytical layer over a finished natural world. It creates no people, settlements,
states, roads, canals, trade or history, and never writes into the natural owners. Scores
are scenario indices "баллы из 100", not probabilities; unknown stays unknown.
"""

from .adapter import ANALYSIS_VERSION, adapt_snapshot, natural_hash
from .analysis import CivAnalysis, analyze

DEFAULT_SETTINGS = {
    "era": "bronze_age",
    "livelihood": "mixed_farm",
    "vessel": None,  # the era's default river vessel
    "month": 6,
    "objective": "time",
    "strict": True,
    "engineering": False,
}


def _key(project):
    return (
        id(project.hydro),
        id(getattr(project, "biosphere", None)),
        id(getattr(project, "minerals", None)),
        id(getattr(project, "topo", None)),
    )


def settings(project) -> dict:
    """Display / scenario settings of the analysis (never natural data)."""
    s = getattr(project, "_civ_settings", None)
    if s is None:
        s = dict(DEFAULT_SETTINGS)
        try:
            project._civ_settings = s
        except Exception:  # noqa: BLE001
            pass
    return s


def cached_analysis(project):
    got = getattr(project, "_civ_analysis", None)
    if got is not None and got[0] == _key(project):
        return got[1]
    return None


def store_analysis(project, ana) -> None:
    try:
        project._civ_analysis = (_key(project), ana)
    except Exception:  # noqa: BLE001
        pass


def available(project) -> tuple[bool, str]:
    need = {
        "hydro": "гидрология",
        "env": "почвы и климат 4.5",
        "topo": "топоклимат 4.7",
        "biomes": "биомы 5.0",
    }
    miss = [t for a, t in need.items() if getattr(project, a, None) is None]
    if miss:
        return False, "нужны: " + ", ".join(miss)
    return True, ""


def get_analysis(project, report=None):
    """The cached analysis of a project (built once per natural snapshot)."""
    ok, _why = available(project)
    if not ok:
        return None
    got = cached_analysis(project)
    if got is not None:
        return got
    ana = analyze(project, month=settings(project)["month"], report=report)
    store_analysis(project, ana)
    return ana


__all__ = [
    "ANALYSIS_VERSION",
    "CivAnalysis",
    "DEFAULT_SETTINGS",
    "adapt_snapshot",
    "analyze",
    "available",
    "cached_analysis",
    "get_analysis",
    "natural_hash",
    "settings",
    "store_analysis",
]
