"""Thread parallelism for kernels that release the GIL (Performance 2.0, P3).

Only independent, deterministic work goes here: every task computes exactly what it would
compute serially, and results come back in input order, so the outcome does not depend on
the number of workers. ``HEXWORLD_WORKERS`` sets the number of threads; ``1`` runs
serially. Without it the count is chosen by the free memory: each extra thread of the
ocean factorisations holds ~0.6 GB more at once (measured: 24x16 world, 1 thread 2.5 GB
peak, 4 threads 4.0 GB), so up to 4 threads are used only while
``(1 - reserve) * free >= BASE_GB + EXTRA_GB * (threads - 1)``.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

MAX_DEFAULT = 4
#: peak of the world climate with one thread, GB, and the extra peak per further thread
BASE_GB = 3.0
EXTRA_GB = 0.6


def auto_workers(free_gb: float | None, reserve: float = 0.2) -> int:
    """Threads that fit the memory budget (1 when the free memory is unknown)."""
    if free_gb is None:
        return 1
    n = max(1, min(MAX_DEFAULT, os.cpu_count() or 1))
    budget = (1.0 - reserve) * free_gb
    while n > 1 and budget < BASE_GB + EXTRA_GB * (n - 1):
        n -= 1
    return n


def workers() -> int:
    raw = os.environ.get("HEXWORLD_WORKERS", "").strip()
    if raw and raw != "auto":
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    from .worldbank import available_gb

    reserve = float(os.environ.get("HEXWORLD_MEMORY_RESERVE", "0.2") or 0.2)
    return auto_workers(available_gb(), reserve)


def thread_map(fn, items, n: int | None = None) -> list:
    items = list(items)
    n = workers() if n is None else max(1, int(n))
    n = min(n, len(items))
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, items))
