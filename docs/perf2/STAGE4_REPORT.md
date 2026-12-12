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

## 3. FAST profile: result of the pre-registered evaluation

Plan: `FAST_PROFILE_PLAN.md` (committed before the runs; one deviation, disclosed there,
before any planned run). One run per world and profile, `--no-cache`, one at a time on an
otherwise idle machine, threads at their default. Comparison against STANDARD of the same
world; biome = dominant land biome of the hex, on hexes that are land in both.

| World | Profile | Wall | Peak RSS | Land/sea agreement | Biome agreement | Elevation RMSE | Precip. MAD | Temp. MAD |
|---|---|---|---|---|---|---|---|---|
| 100×100 `gwcperf` | STANDARD | 121.8 s | 3.06 GB | — | — | — | — | — |
| | FAST-A | 106.5 s | 3.00 GB | 100 % | 60.8 % | 4 m | 8 mm/yr | 0.02 °C |
| | FAST-B | 31.7 s | 0.79 GB | 97.9 % | 36.6 % | 19 m | 166 mm/yr | 0.20 °C |
| B05 360×240 | STANDARD | 337.4 s | 4.20 GB | — | — | — | — | — |
| | FAST-A | 288.8 s | 4.00 GB | 100 % | 81.0 % | 5 m | 1 mm/yr | 0.01 °C |
| | FAST-B | 285.9 s | 1.87 GB | 95.9 % | 24.8 % | 825 m | 519 mm/yr | 3.57 °C |
| B01 500×300 | STANDARD | 242.1 s | 3.36 GB | — | — | — | — | — |
| | FAST-A | 213.7 s | 3.25 GB | 100 % | 69.9 % | 4 m | 5 mm/yr | 0.02 °C |
| | FAST-B | 121.7 s | 1.82 GB | 96.3 % | 27.6 % | 241 m | 600 mm/yr | 1.03 °C |

### 3.1 Decision (rule fixed before the runs)

FAST-B needed land/sea ≥ 90 % **and** biome ≥ 70 % on all three worlds. Biome agreement is
37 %, 25 % and 28 %: **FAST-B is not adopted.** `--profile fast` stays FAST-A; FAST-B stays
available as `--profile fast_b` with the differences measured here. The rule was not
changed after the results.

**FAST-A fails the same criterion** (61 %, 81 %, 70 % on the three worlds; 100×100 and B01
are below 70 %). The plan only applied the criterion to FAST-B, but it is the stated bar of
a usable approximation, so both candidates are now marked **experimental**
(`profiles.EXPERIMENTAL`; the run report and `--help` say so). They stay available for
quick looks and are not used by the physics tests or for acceptance. Approximate models
of the fixed-cost stages are a separate, later experimental stage, after the exact
optimisation is exhausted.

What FAST-B is, by these numbers: not an approximation of the same world but a different
world of the same seed. The coarser world raster moves the plates and the geological
history, so relief, climate and ice differ (B05: elevation RMSE 825 m, temperature MAD
3.6 °C, ice mass ×2.9; B01: ice mass −81 %, volcanic systems −65 %).

### 3.2 FAST-A: same world, different sub-hex sampling

FAST-A keeps land/sea and relief (elevation RMSE ≤ 5 m) and climate (precipitation ≤ 8 mm/yr,
temperature ≤ 0.02 °C mean absolute difference). Its biome agreement (61–81 %) comes from
one setting: `topoclimate.quality = preview` samples 6 / 24 terrain units per flat / mountain
hex instead of 12 / 48, and the biomes are classified per terrain unit and aggregated, so
the hex's dominant biome changes where two biomes share it closely. Other notable indicator
differences: B01 permanent ice share +78 % and ice mass ×2.0 (ice-sheet step 500 instead of
250 years); 100×100 lake share of land ×5 (tiny base: 0.16 % → 0.81 %).

### 3.3 TZ time targets — **not met**

| Size | FAST target | FAST-A measured | STANDARD target | STANDARD measured |
|---|---|---|---|---|
| 100×100 | 5–15 s | 106.5 s | ≤ 1 min | 121.8 s |
| 360×240 | 20–40 s | 288.8 s | 1–2 min | 337.4 s |
| 500×300 | 30–60 s | 213.7 s | 2–3 min | 242.1 s |

FAST-A saves only 12–14 %. Accuracy settings cannot reach these targets: the world
climate and the geological history alone take 75–110 s at every size (§4). Reaching the
targets needs the work of P5 on the code itself (stage 4 continues) and, for FAST,
cheaper replacements of the fixed-cost stages that are verified like any other
approximation.

Note on the indicators: the lake indicator was corrected during this evaluation (stage 3
report, correction). The B05 STANDARD and FAST-A runs used the old count, the B05 FAST-B
run and all B01 runs the new one; the lake indicators of B05 are therefore not comparable
and are left out above. No decision used them.

## 4. Where the time goes now

The stage times recorded by the FAST evaluation tool are the intervals between progress
messages; a group that reports progress often (volcanism) is split into many short
intervals there, so those lists are not a ranking of groups. The ranking below comes from
a function profile (`cProfile`) of one STANDARD run of B01 (500×300; 270 s under the
profiler, 242 s without), cumulative time per pipeline group:

| Group | s | Main contributors |
|---|---|---|
| hydro (v4: world climate + relief evolution + rivers) | 68.1 | world climate 49.2 (ocean 26.1, moisture normals 15.6), TG2 evolution 16.4 |
| volcanism (v51) | 59.2 | **lava flows 42.9** (139 events), tephra 7.2 |
| geological history (v3) | 54.6 | history steps 27.0, snapshots 12.0, mountain plan 14.3 |
| minerals (v551) | 23.3 | ore-body planning 18.2 (grade fields, quadrature) |
| biosphere (v55) | 16.2 | land production 8.1, niche trapezoids 5.1 |
| resources (v52) | 8.7 | soil fertility integration 7.7 |
| topoclimate (v47) | 8.6 | |
| terrain (v46) | 6.9 | |
| atmosphere (v54), earth (v53), biomes (v50), env | 4.9, 4.6, 4.6, 1.7 | |

### 4.1 Lava flows (P5)

The lava of an eruption is a cellular automaton on a hex lattice of up to ~200 000 cells,
60 pulses × up to 20 relaxation steps; every step built `[cells × 6]` neighbour arrays over
the whole lattice although only the cells whose lava is thicker than its residual
thickness move anything. The step now does the neighbour work on those rows only
(`volcanism/lava.py: simulate`). Every value is computed exactly as before (row-wise
operations, the same row order in the scatter-add, contributions that are exactly zero
left out), so the result is bitwise the same. Tests: `test_perf_kernels.py`, three
lattices (cone, slope into the sea, small lattice spilling over its edge) against the
whole-lattice step kept in the test as the reference.

Measured on B01 (500×300), `dev run --no-cache`, one run each, same tool; fingerprint of
the whole world `b3e34bee7b950480` in all three runs (= the bank reference of stage 3):

| Code | Volcanism (v51) | Whole world | Fingerprint |
|---|---|---|---|
| before (lava on the whole lattice) | 62.7 s | 266.7 s | `b3e34bee7b950480` |
| lava on mobile cells | 23.4 s | 224.8 s | `b3e34bee7b950480` |
| + 4.2 and 4.3 | 22.6 s | 234.8 s | `b3e34bee7b950480` |

The "before" run overlapped a few seconds of unit tests; the run-to-run spread of single
stages on this machine is about ±10 % (biosphere 17.2 s and 22.1 s with the same code), so
only the volcanism gain (−63 %, −40 s) is clearly above the noise.

### 4.2 Grade field of ore bodies (P5)

`minerals/bodies.py: solve_grade_field` bisected the grade intercept for a fixed 200 steps;
after about 60 the interval no longer changes. The loop now stops at that fixed point (the
remaining steps would repeat it exactly), and the mass total is computed once. Bitwise:
`test_grade_bisection_stops_at_its_fixed_point_with_the_same_intercept` compares with the
full 200 steps. Expected gain ≈ 2 s of the 18–22 s minerals stage on B01 (≈ 390 000 calls
of the mean before); below the run-to-run noise of a whole world.

### 4.3 Niche scores of the biosphere (P5)

`biosphere/production.py: land_production` evaluated the trapezoid responses of every
plant group twice per microsite (soft score and most-limiting score). Both now come from
one evaluation (`niche_score_both`); equality with the two separate calls is tested.
Expected gain ≈ 2.5 s; below the noise of a whole world.
