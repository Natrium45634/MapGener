"""Toponymy Engine 2.0: an independent naming strategy (``naming_engine = v2``).

The legacy generators stay untouched; v2 runs over a finished world, reads only geography
and writes its own registry (``project.toponymy["v2"]``). See ``docs/toponymy``."""

from .api import (  # noqa: F401
    generate,
    is_active,
    lock,
    record_for_feature,
    record_for_label,
    registry,
    rename,
    restore_alias,
    set_active,
    unlock,
)
from .engine import DEFAULTS, ConfigError, normalise_config  # noqa: F401
