"""HexWorld - procedural hexagonal geographic map generator.

v1.0: tectonic foundation (plates, crust prior, plate motion, boundary graph,
diagnostic fields). v2.0: continental blocks, macro relief, sea level and
landmasses. v3.0: geological history, mountains, volcanism, limited erosion.
v4.0: climate, water balance, rivers, lakes, erosion and sediment.
Public API::

    from hexworld import Config, generate, save_project, load_project
    from hexworld import generate_v2, derive_landmasses, get_layer
"""

import os as _os
import sys as _sys

# GWC-PERF: one BLAS thread. The generator calls BLAS only for small or memory-bound
# products (dot products of raster vectors, least squares of a few columns, the supernodes of
# SuperLU); a multi-threaded OpenBLAS spent more time waking and synchronising its threads
# than computing (8 ms instead of 0.04 ms for one dot product of 250 000 values on a loaded
# 4-core machine) and its partial sums depend on the thread count, so the same world code gave
# results that differed in the last bits between computers. One thread: same maps, less CPU,
# and the same diagnostics everywhere. Set HEXWORLD_BLAS_THREADS (or OPENBLAS_NUM_THREADS)
# before starting to override; it only takes effect when numpy is not imported yet.
if "numpy" not in _sys.modules:
    for _key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        _os.environ.setdefault(_key, _os.environ.get("HEXWORLD_BLAS_THREADS", "1"))

from .api import (  # noqa: E402
    build_hydrology,
    derive_landmasses,
    erode,
    generate_climate,
    generate_continents,
    generate_history,
    generate_macro_relief,
    generate_v2,
    generate_v4,
    get_layer,
    history_events,
    sample_points,
    select_epoch,
)
from .config import PRESETS, Config, ConfigError
from .io import load_project, save_project
from .pipeline import GenerationCancelled, generate
from .project import Project
from .version import GENERATOR_VERSION as __version__

__all__ = [
    "build_hydrology",
    "erode",
    "generate_climate",
    "generate_v4",
    "PRESETS",
    "Config",
    "ConfigError",
    "GenerationCancelled",
    "Project",
    "__version__",
    "derive_landmasses",
    "generate",
    "generate_continents",
    "generate_history",
    "generate_macro_relief",
    "generate_v2",
    "get_layer",
    "history_events",
    "load_project",
    "sample_points",
    "save_project",
    "select_epoch",
]
