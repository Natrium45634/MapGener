# TSG Performance 2.0 — stage 4 (P3 parallelism, P5 numeric kernels, P6 memory)

## 1. What was done

### 1.1 Repeated factorisations of the ocean (P5, bitwise)

The world climate factorises large sparse matrices (≈ 210 000 unknowns: the ocean of the
world raster, independent of the map size; each LU ≈ 235 MB). A recording of every
`splu` call of one world climate (24×16 world) showed exact repeats:

| Call site | Calls | Distinct matrices |
|---|---|---|
| Stommel stream-function operator (`earth/ocean.py`, `Circulation`) | 3 | 1 |
| Seasonal heat operators of `run_ocean` (coupler, 2 calls × 4 seasons) | 8 | 5 |
| Seasonal heat operators of `run_ocean` (atmosphere stage, 4 seasons) | 4 | 4 |

Two seasons of one `run_ocean` often have the very same operator. Now:

* `LUReuse`: the Stommel factorisation is kept for the duration of one world climate
  (one entry, cleared at its end);
* `factorize_all`: equal seasonal operators share one factorisation.

A matrix matches only if shape, index arrays and values are exactly equal (not a hash),
and SuperLU on an identical matrix gives an identical factorisation, so the results are
bitwise the same. Checked: the fingerprint of a full 24×16 world is `e5840283da74ef91`
before and after; unit tests (`tests/test_perf_kernels.py`) include a one-ulp change that
must not match.

### 1.2 Threads for the distinct factorisations (P3, bitwise)

SciPy's SuperLU releases the GIL and keeps its state per thread, so the distinct seasonal
operators are factorised in parallel (`perf/parallel.py: thread_map`). Each thread does
exactly the serial factorisation of its matrix; results come back in input order.

Measured on the idle machine (4 CPUs), 24×16 world, full generation, fresh process each:

| Threads | Wall | World climate (`v4_climate`) | Peak RSS | Fingerprint |
|---|---|---|---|---|
| 1 | 127.2 s | 72.5 s | 2.53 GB | `e5840283da74ef91` |
| 2 | 121.7 s | 70.6 s | 3.95 GB | `e5840283da74ef91` |
| 4 | 115.7 s | 66.5 s | 3.99 GB | `e5840283da74ef91` |

Before 1.1 the same world took 2.84 GB peak (measured under load, so its time is not
comparable). **Threads save 9 % of the time and cost 1.5 GB of peak memory.** Because of
that cost the thread count is not fixed:

### 1.3 Memory (P6)

* `HEXWORLD_WORKERS=N` fixes the thread count; without it (or `auto`) the count follows
  the free memory: up to 4 threads while
  `(1 − reserve) × free ≥ 3.0 GB + 0.6 GB × (threads − 1)`.
* The OOM guard of `dev run` / `test` / `rebuild` first lowers the threads, and refuses
  the run only when one thread does not fit either.
* The forecast was refitted to the measured peaks: 3.0 GB up to 500×300, 12 kB per further
  hex (B08, 1000×800: 10.1 GB measured with 4 threads, forecast with 1 thread 10.8 GB),
  0.6 GB per extra thread. It is conservative by construction and still a forecast.

## 2. Evaluated and not done

* **Running groups in parallel** (v53 ∥ v54, v551 ∥ v55, from the stage graph). Both pairs
  are Python-heavy (per-hex loops around NumPy), so threads would serialise on the GIL;
  processes would have to pickle the project (hundreds of MB per group at 500×300) both
  ways. Not done: the expected gain does not justify the memory and the risk.
* **Ordering reuse** (`permc_spec` from a previous factorisation) in the moisture and ocean
  solvers: bitwise, but measured ≈ 10 % of those factorisations only. Not done.

## 3. Where the time goes now

FAST profile results and the clean per-stage times of the evaluation worlds:
see §4 (filled from the pre-registered FAST evaluation).
