# TSG Performance & Execution Engine 2.0 — P0 baseline

Measured before any optimisation of the generator (commit `1477e6e` plus the P12 report,
which does not change generation). Raw data: `performance_baseline.json` next to this file
(every run, environment, stage spans); runner: `tools/perf2/baseline.py`.

## How it was measured

* Machine: 4 logical CPUs (Intel Xeon 2.10 GHz), 15.7 GB RAM, no swap, no cgroup limits;
  Python 3.13.18, NumPy 2.5.4, SciPy 1.18.1, native mountain engine `libpmge.so`.
  BLAS threads are pinned to 1 by the package (`HEXWORLD_BLAS_THREADS`).
* Worlds `wWxH`: default settings, seed `gwcperf`, the full chain (`through="v50"`: biomes,
  resources, minerals, biosphere). 1000×800 was not run in P0 (the TZ allows it only as a
  control map; it is planned once the memory guard exists).
* Every run is a fresh interpreter (cold imports, no shared caches), runs strictly one after
  another; 3 repetitions per size, median and spread below; plus one cProfile run per size
  (not in the statistics: the profiler slows Python-heavy code unevenly).
* Peak memory = peak resident set of the generator process (it starts no workers).
  Cores are sampled once a second from `/proc/stat`.
* Deviation: the third 100×100 run overlapped with a 60×40 stage-graph trace (`nice 19`,
  one core): 125.3 s against 113–116 s. It is kept; the median is unaffected.

## Results

| Size | Wall, median (min–max) | CPU time | Peak RSS | Cores busy (mean of 4) |
|---|---|---|---|---|
| 100×100 | **114 s** (113–125) | 132 s | 2.15–2.23 GB | 0.31–0.54 |
| 360×240 | **263 s** (254–278) | 291–319 s | 1.89–1.95 GB | 0.48–0.50 |
| 500×300 | **387 s** (385–402) | 427–437 s | 2.47 GB | 0.44–0.52 |

Spread between repetitions: ≤ 4 % (without the overlapped run). CPU time above wall time
comes from the few threaded native calls (FFT, sparse LU); the pipeline itself is one
thread: on average about half of one of the four cores' worth of extra work is used.
Swap was never touched; block I/O of a run is ~25 MB (logs only: P0 runs do not save).

### Time per stage group (median of 3, seconds)

| Group | Content | 100×100 | 360×240 | 500×300 |
|---|---|---|---|---|
| v1–v2 | plates, crust, continents, sea | 5.3 | 6.8 | 9.0 |
| v3 | geological history, mountain plan | **41.8** | **46.9** | **54.6** |
| v46 | sea floor, basins, terrain | 2.5 | 4.9 | 5.8 |
| v4 | world climate, erosion, rivers, lakes | **58.7** | **71.0** | **93.5** |
| v45 | months, soils, water, wetness | 0.1 | 0.8 | 2.3 |
| v53 | Earth system: ocean, sea ice, ice sheets | 0.6 | **63.4** | **84.5** |
| v54 | atmosphere: seasons, storms | 2.5 | 2.6 | 3.1 |
| v47 | topoclimate (sub-hex samples) | 0.4 | 6.1 | 20.6 |
| v51 | volcanism | 0.2 | **35.4** | **37.8** |
| v50 | biomes, cryosphere views | 0.2 | 2.2 | 4.5 |
| v52 | soils fertility, resources | 0.5 | 4.5 | 8.3 |
| v551 | mineral deposits | 0.1 | 13.4 | **35.6** |
| v55 | biosphere | 1.3 | 4.7 | **28.6** |

The 100×100 world of this seed has no ice sheet and almost no volcanoes, so v53/v51 are
small there; the other two worlds have both.

**Fixed cost.** v3 (42–55 s) and the world climate of v4 (57–72 s) barely depend on the
map size: they work on the world-level raster (`continents.skeleton_cells = 512` along the
longer side), not on the hexes. On 100×100 they are 100 of the 114 seconds; this is why a
small test world is not fast. The same raster dominates memory: the world climate entry of
the stage cache alone is 334 MB (measured on 40×30), the geological history ~110 MB.

## Top-10 bottlenecks (500×300, cProfile)

| # | Where | Time | What dominates |
|---|---|---|---|
| 1 | v53 ice-sheet spin-up (`cryo/model.py` spinup → `transport.step`) | 85 s | 4 498 sparse LU factorisations (`splu`, 50 s) + solves (10 s): a new factorisation for every implicit SIA solve |
| 2 | v4 world climate (`stages/climate.py:world_climate`) | 72 s | Earth coupler / ocean (`earth/ocean.py:run_ocean` 37 s over 3 calls), atmosphere normals (`atmosphere/stage.py:attach_normals` 25 s, moisture solve 15 s), 15 s of its own vectorised code — fixed cost |
| 3 | v3 geological history (`stages/history.py:run_history`) | 39 s | 60 epochs × `advance` (29 s): snapshots 12 s, erosion 9–10 s, volcanism steps 4 s — fixed cost |
| 4 | v51 volcanism (`volcanism/lava.py:simulate`) | 47 s | 159 lava flows, a Python loop per flow (23 s), tephra transport 6 s |
| 5 | v551 minerals (`minerals/plan.py:_make_system` / `_make_lots`) | 46 s | 7 464 systems; per-body quadrature (`bodies.py:quadrature` 18 s) with many small NumPy calls |
| 6 | v55 biosphere (`biosphere/production.py:land_production`) | 27 s | per-hex production 18 s, niche trapezoids (11 660 calls, 10 s) |
| 7 | v47 topoclimate | 21 s | sub-hex sampling (P4 target) |
| 8 | v4 coupled erosion (`erosion.py:step`, routing) | 19 s | 43 steps, routing and climate refresh per step |
| 9 | v3 mountain plan (native PMGE + `backend.py`) | 10 s | ridge values, sampling |
| 10 | The pipeline as a whole | — | one thread: 3 of 4 cores idle; ~2.0–2.5 GB peak whatever the map size (fixed world raster) |

Across everything: 2.9 million small NumPy reductions (`ufunc.reduce`, 21 s total) and
1.1 million `numpy.array` constructions (8 s) — the cost of per-element Python loops around
NumPy, spread over many modules.

## What it means for the targets of the TZ

| Size | Now | TZ STANDARD | TZ FAST |
|---|---|---|---|
| 100×100 | 114 s | ≤ 1 min | 5–15 s |
| 360×240 | 263 s | 1–2 min | 20–40 s |
| 500×300 | 387 s | 2–3 min | 30–60 s |

* No size meets STANDARD today. On small maps the fixed world-level cost (~100 s) alone is
  above the 1-minute target: optimising the hex stages cannot reach it; the world climate,
  the history and their memory have to become cheaper or reusable.
* For development iterations the largest win does not need faster physics: almost every
  re-test recomputes upstream stages that did not change. Persistent checkpoints (P2) turn
  "change hydrology, test it" on a 40×30 world from 52 s into 12 s and an unchanged world
  into < 1 s (measured, see the stage 2 report).

## pytest

Pipeline regression set after the stage-2 changes (`tests/test_generation.py`, `test_v2.py`,
`test_v3.py`, `test_v4.py`, `test_v46.py`, `test_world_tools.py` and the perf tests, slow
ones included, one process, no xdist): **141 passed in 55 min 36 s**. The machine was
shared with the world-bank reference runs for most of that time, so the durations are
upper bounds.

The slowest tests are whole-world generations that are repeated per test:

| Test | Time |
|---|---|
| `test_v2.py::test_sea_level_change_floods_monotonically_and_touches_nothing_else` | 254 s |
| `test_v3.py::test_sea_level_changes_only_the_masks_of_the_selected_surface` | 194 s |
| `test_v2.py::test_no_forced_ocean_at_the_window_edge` | 167 s |
| `test_generation.py::test_late_stage_changes_do_not_touch_early_stages` | 132 s |
| `test_v2.py::test_coast_irregularity_and_size_variety_act_on_shape` | 127 s |
| `test_generation.py::test_manual_plate_count_and_profiles` | 122 s |
| `test_v2.py::test_major_landmass_count_is_a_goal_with_an_honest_report` | 118 s |
| `test_v2.py::test_sea_modes_are_exclusive_and_reported` | 114 s |
| `test_v3.py::test_dependencies_between_stages` | 112 s |
| `test_v3.py::test_two_windows_show_the_same_evolved_world` | 112 s |

The top 40 add up to about 50 min of the 56. Each pays the fixed cost of the world raster
(plates, history, climate) again; this is what the checkpoint store and the FAST profile
are aimed at.
