"""Thread parallelism for kernels that release the GIL (Performance 2.0, P3).

Only independent, deterministic work goes here: every task computes exactly what it would
compute serially, and results come back in input order, so the outcome does not depend on
the number of workers. ``HEXWORLD_WORKERS`` sets the number of threads (default: up to 4,
at most the CPUs of the machine); ``1`` runs serially.
"""

from __future__ import annotations

import os
from concurrent.futures import ThreadPoolExecutor

MAX_DEFAULT = 4


def workers() -> int:
    raw = os.environ.get("HEXWORLD_WORKERS", "").strip()
    if raw:
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    return max(1, min(MAX_DEFAULT, os.cpu_count() or 1))


def thread_map(fn, items, n: int | None = None) -> list:
    items = list(items)
    n = workers() if n is None else max(1, int(n))
    n = min(n, len(items))
    if n <= 1:
        return [fn(x) for x in items]
    with ThreadPoolExecutor(max_workers=n) as ex:
        return list(ex.map(fn, items))
