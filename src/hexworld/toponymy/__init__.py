"""TZ 6.1.3 toponymy: one naming service with invented phonotactic profiles, a persisted
name registry with locks and undo, and quality metrics of the names."""

from .service import GENERATOR_VERSION, NameService, norm, quality

__all__ = ["GENERATOR_VERSION", "NameService", "norm", "quality"]
