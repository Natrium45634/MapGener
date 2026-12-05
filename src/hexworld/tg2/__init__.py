"""TerraSpan Terrain Generator 2.0 (TG2) - experimental, behind a flag.

Nothing in this package changes the legacy generator: the default pipeline never imports
it. M0 (``diagnostics``) only reads a finished project; M1 (``erosion``, ``ocean``,
``sealevel``, ``fixtures``) are standalone solvers tested on synthetic fixtures and run on
copies of legacy surfaces for comparison (``compare``). Integration into the pipeline is a
later milestone (M6) and needs the owner's acceptance first (TZ TG2 §10).
"""

TG2_VERSION = "tg2-m1-0"
