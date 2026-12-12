# TSG Performance 2.0 — stage 5 (P4 sub-hex sampling, exact optimisation, measurements)

Scope and method: `STAGE5_PLAN.md` (written before the measurements). Exact optimisation
only — every change keeps the world bit for bit (whole-world fingerprint); no approximate
model of the world climate or of the geological history. Worlds B05 (360×240) and B01
(500×300) only. Every number below is a fresh process (`tools/perf2/repeat_bench.py`), one
run at a time on the otherwise idle 4-CPU machine; **median (min–max) of 3 repeats**
unless a single run is stated. FAST-A and FAST-B stay experimental (stage 4 §3.1) and were
not used.

**In brief.**
* Sub-hex cache: partial regeneration of B05 from v4.7 **73.5 → 64.4 s** (−12 %), the
  sampler 9.9 → 3.7 s; B01 −2 s. Bit for bit on both worlds. No gain on the first
  generation of a world.
* Removed repeats in the glacier transport: bitwise, but no measurable time change.
* Cache file 241 → 200 MB without the redundant hash column; compression rejected (slow),
  float32 rejected (changes the world).
* Adaptive detail: not done (changes the world; experimental stage later).
* Threads: no speed-up on the climate group, +1.4 GB memory.
* B05 is slower than B01 because of its glaciers (`v53` 94 s against 4 s), §2; world
  climate and history cost the same at every size because they run on a fixed
  planet-scale raster, §3.

## 1. Measurements of the code before this stage (plan item 6)

Code `fab5780` (stage 4 + the single location pass of the sub-hex surface `2e4f148`).

| Case | B05 360×240 | B01 500×300 |
|---|---|---|
| `full` whole world, no checkpoints | **287.5 s** (285.6–292.5) | **231.6 s** (212.1–237.2) |
| `build` whole world writing every checkpoint (1 run) | 330.2 s | 243.4 s |
| `load` every group loaded from checkpoints | **3.4 s** (3.3–3.7) | **4.6 s** (4.4–5.0) |
| `from_v47` partial: up to v54 loaded, v47 and later computed | **73.5 s** (71.3–73.5) | **72.7 s** (71.6–76.3) |
| `sys_v53` one subsystem: up to v45 loaded, only v53 computed | **91.5 s** (90.8–92.3) | **7.4 s** (7.3–7.5) |
| peak memory of `full` | 4.22 GB | 3.40 GB |
| checkpoint store of one world on disk | 1.0 GB | — |

Fingerprints: every `full`, `build`, `load` and `from_v47` run of B05 gave
`a83dc24afdda7841` and of B01 `b3e34bee7b950480` (the world bank references) — this also
confirms that `2e4f148` changes nothing. `sys_v53` stops after v53, so it fingerprints an
unfinished project: `bc5e066ffe0c79b1` (B05) and `ba298f6028da5faa` (B01), the same in
all repeats.

Process wall time (interpreter start, imports, writing the report) adds 3.5–4 s to every
case; a `load` is 7.3 s from the shell.

**Spread.** B05 `full` varies by 2 %. B01 `full` varies by 11 %: almost all of it is the
geological history (37.3 / 46.8 / 48.6 s) — the same code on the same input, so the
machine (a shared virtual machine), not the program. Single-run comparisons below 10 %
are therefore not evidence; that is why every comparison here has 3 + 3 runs.

## 2. Why B05 takes longer than B01 (plan question 1)

Stage medians of `full` (s):

| Stage | B05 | B01 | B05 − B01 |
|---|---|---|---|
| `v53_earth` (glaciers / ice sheets) | 93.8 | 4.3 | **+89.5** |
| `v4_climate` (world climate, ocean) | 61.7 | 51.5 | **+10.2** |
| `v47_topoclimate` (sub-hex) | 17.2 | 7.9 | +9.3 |
| `geo_history` | 34.3 | 46.8 | −12.5 |
| `v51_volcanism` | 14.5 | 21.7 | −7.2 |
| `v551_minerals` | 9.3 | 16.4 | −7.1 |
| `mountain_plan` | 4.7 | 10.3 | −5.6 |
| whole world | 287.5 | 231.6 | +55.9 |

* **Glaciers.** B05 is a mountainous world (48 % of its land above 2 km): the ice-sheet
  spin-up runs 369 time steps (`cryo/model.py: advance`), each an implicit SIA transport
  with Picard iterations — 4 084 sparse LU solves and 8 537 coefficient evaluations. B01
  has almost no ice to transport. This alone is +90 s.
* **Ocean.** Both worlds solve the ocean on a raster of the whole model domain (§3); its
  size is almost the same (B05 488×512, B01 468×512), but B05 has more sea on it:
  **190 906 ocean cells against 148 599 (+28 %)**. The number of solves is the same
  (3 × `run_ocean`, 192 seasonal solves); the cost of a sparse factorisation grows faster
  than the number of unknowns (`factorize_all` 9.1 s vs 5.0 s, `solve` 10.2 s vs 6.1 s in
  the profiles). Hence +10 s.
* **Sub-hex sampling.** More mountain hexes → more samples (48 instead of 12 per hex)
  and more points for the mountain sampler.
* B01 is slower where it has more land and more of everything on it: history (more
  continental crust to erode and snapshot), volcanoes, mineral systems, mountain plan.

## 3. Why the world climate and the geological history cost the same at every map size (question 2)

They do not run on the map. `continents.skeleton_cells = 512` sets a raster over the
**model domain** — the whole planet-scale area the plates move in — with 512 cells along
its longer side (`stages/reference.py: build_reference_grid`):

| World | Map (hexes) | Model domain | Raster | Cells | Of them inside the map |
|---|---|---|---|---|---|
| B01 | 500×300 | 46 454 × 42 454 km | 468×512 | 239 616 | 69 212 |
| B05 | 360×240 | 42 239 × 40 239 km | 488×512 | 249 856 | 64 372 |

Plates, the geological history (`HistoryGrid`, 60 `advance` steps with snapshots and
erosion) and the world climate with its ocean all work on this raster. Its cell count is
fixed by `skeleton_cells`, not by the map; what varies between worlds is how much of it is
land or sea (§2). A 1000×800 map has a bigger model domain but the same 512 cells along
it, so these stages stay near the same time while the per-hex stages grow with the map.

Lowering `skeleton_cells` would make them faster but changes the world; it is a setting
of the world, not an optimisation, and is out of scope for this stage (exact only).

## 4. Sub-hex sampling, P4 (question 5) — in the requested order

### 4.1 What it costs

v4.7 Gate A on B05: 11.2 s of a 20 s `v47_topoclimate` (first run of a world); of it the
mountain sampler (PMGE `sample_points`) 7.4 s, the four extra surface evaluations of the
central-difference slope 6.5 s (profile `B05_main.prof`). On B01 Gate A is 3.7 s of 8 s.

### 4.2 Cache (first)

`topoclimate/subhex_cache.py`. The mountain sampler's answer at a point depends on the
mountain plan and the point only — the coarse hex heights are added afterwards. The cache
stores relief, structure and valley per point, keyed by the exact bits of `(x, y)`; a
point that is not in it is sampled as before and joins it.

* **Bitwise.** Correct when the sampler answers each point independently of the others
  asked with it. Tested for both engines (PMGE and the Python reference): 6 000 random
  points sampled at once and in two shuffled parts give identical bits
  (`tests/test_subhex_cache.py`). v4.7 without cache, with a cold and with a warm cache
  give identical arrays (units, layers, monthly); whole worlds: §6.
* **Key.** SHA-256 of the mountain request (plan, amplitude and gain rasters, their grid,
  seed, snapshot, bounds, detail, height cap, policy, engine), of the engine's source files
  and of the native library. Any change of these is another cache. A point one ulp away is
  another point (tested).
* **When it is hit.** Whenever v4.7 runs again for the same mountain plan: another
  topoclimate setting, a partial regeneration from v4.7 or later, the full glacier
  calculation (v53 → v47 again), a second world with the same tectonics. The coarse
  heights may differ — only the per-point mountain detail is reused. Not hit on the first
  generation of a world.
* **Where.** In memory: the last 2 caches of the process (the program keeps the world it
  regenerates). On disk: only where the developer CLI keeps checkpoints
  (`<checkpoints>/subhex/subhex_<key>.npz`), atomic write, a damaged file is a miss, least
  recently used first above a 2 GB quota. `HEXWORLD_SUBHEX_CACHE=0` turns it off.
* **Size.** 48 bytes per point in memory (mix, x/y bits, 3 values), 40 on disk (§4.4).
  B05: **200 MB** on disk (≈ 5 M
  points: base samples and the four slope points of every mountain sample). Capped at
  512 MB per cache in memory; above the cap the cache stops growing (still correct).
* **Cost on a cold run:** lookups of an empty cache + writing: B05 `build` Gate A 11.2 s
  (before 9.9–11 s in `full` runs), writing the file 0.16 s.

| B05, `from_v47` | median (min–max) | Gate A (`v47_samples`) |
|---|---|---|
| code before the stage | 73.5 s (71.3–73.5) | 9.9 s |
| this stage, cache off (`HEXWORLD_SUBHEX_CACHE=0`) | 70.2 s (68.8–80.3) | — |
| this stage, warm cache | **64.4 s** (63.3–65.8) | **3.7 s** |

The saving is the sampler time, ≈ 6 s per regeneration of B05; all runs `a83dc24afdda7841`.
B01: see §6 table.

### 4.3 Repeated computation (second)

* `2e4f148`: the sub-hex surface located each point twice (coarse value and hex);
  once now. Confirmed bitwise on B05 and B01 by §1.
* The five surface evaluations (samples + 4 slope points) are needed by the central
  differences and are not repeats; the cache removes their sampler cost on a re-run.
* Glacier transport (`cryo/model.py: _local_geometry`, also an active-region item, §5):
  every Picard iteration called `f_of(h)` and `zb_of(h)` with the same thickness and both
  computed the body fraction (a power per cell); now once. The bed under the body sorted
  the facet cover of every cell near the ice, also of cells with no body; now only where
  there is a body (the column sums do not depend on the other columns). Bitwise against
  the previous closures on a spun-up ice sheet (`test_local_geometry_is_bitwise_the_reference_one`).
  Measured on B05 `sys_v53`: `v53_earth` 88.8 s (88.2–89.8) before, 87.2 s (86.4–89.0)
  after; the ranges overlap — **no significant effect** (the profile overstated it: the
  profiler slows small functions most). Kept because it is bitwise and tested; it is not
  counted as a speed-up.

### 4.4 Storage (third)

The cache file is the only new stored data. Options measured on the B05 file
(5 012 183 points), three save/load cycles each:

| Format | Size | Save | Load (incl. checks) | Exact |
|---|---|---|---|---|
| first version: mix + x/y bits + values, `np.savez` | 241 MB | 0.16 s | 0.66 s (first read) | yes |
| **adopted: x/y bits + values, mix recomputed on load** | **200 MB** | 0.19–0.49 s | 0.18–0.24 s | yes |
| the same, `np.savez_compressed` | 100 MB | 6.4 s | 0.83 s | yes |
| values as float32 | — | — | — | **no** (rounds the relief) |

* The mix (hash) column was redundant: loading already recomputed it to check the file.
  It is no longer written — −17 % size, no extra time. The checks stay (sorted order,
  shapes, dtype; a wrong or damaged file is a miss).
* Compression halves the file but makes every save 30–40× slower (6.4 s against
  ≈ 0.2 s, i.e. half of the 6 s it saves on B05). Not adopted; the 2 GB quota with LRU
  eviction bounds the disk use instead.
* float32 values change the relief bits, so they would change the world. Not allowed.
* The runs of §6 used the first format; the new one only changes the file (the loaded
  arrays are the same, tested round trip) and loads 0.4 s faster.
The v4.7 result itself is already stored once per checkpoint (content-addressed buffers,
stage 2) — no change.

### 4.5 Adaptive detail (last)

Not done in this stage: adaptive sample counts change the samples and so the terrain
units and the biomes (that is what made FAST-A fail, stage 4 §3.1). It belongs to the
later experimental stage with a pre-registered acceptance rule.

## 5. Active regions elsewhere (question 3)

The lava step (stage 4 §4.1) gained by computing only cells that can still change. Survey
of the other time-dominant kernels (profiles of B01 and B05):

| Kernel | Time (B01 / B05) | Already restricted? | Finding |
|---|---|---|---|
| Glacier transport `cryo/transport.py: step` | 4.6 / 75.5 s | yes: solve windows (GWC-PERF-02), local geometry within two rings of the ice | remaining full-array work: `_coefficients` self time 6 s (B05) on the solve window; body-fraction/bed change §4.3 below noise |
| Ocean `earth/ocean.py: run_ocean` | 26.1 / 40.2 s | the ocean is the domain (no land unknowns) | dominated by LU factorise/solve of the whole basin; no inactive cells to skip — the work is the physics |
| History `stages/history.py: advance` | 27.0 / 30.2 s | no | snapshot (distance transforms, coverage) and erosion over the whole raster each step; land is 24–38 % of it, but the transforms need the sea too — a restriction is possible only for the erosion solve, est. ≤ 4 s |
| TG2 erosion `tg2/erosion.py: step` | 10.7 s (B01) | not examined in detail | candidate for the next round |
| Tephra transport | 7.2 s (B01) | not examined in detail | candidate for the next round |

None of the remaining kernels has the lava step's structure (a front that leaves most
cells final early); the possible exact gains are a few seconds each.

## 6. A/B of this stage's code

| Case | before | after | fingerprint after |
|---|---|---|---|
| B05 `full` ¹ | 287.5 s (285.6–292.5) | 286.4 s (284.9–295.9) | `a83dc24afdda7841` |
| B05 `build` (first generation, n = 1) | 330.2 s ² | 297.3 s | `a83dc24afdda7841` |
| B05 `from_v47` | 73.5 s (71.3–73.5) | 64.4 s (63.3–65.8) | `a83dc24afdda7841` |
| B05 `sys_v53` | 91.5 s (90.8–92.3) | 90.8 s (90.0–92.6) | `bc5e066ffe0c79b1` |
| B05 `from_v47`, cache off | — | 70.2 s (68.8–80.3) | `a83dc24afdda7841` |
| B01 `build` (n = 1) | 243.4 s | 239.3 s | `b3e34bee7b950480` |
| B01 `from_v47` | 72.7 s (71.6–76.3) | 77.1 s (76.4–77.7) ³ | `b3e34bee7b950480` |
| B01 `from_v47`, cache off | — | 79.0 s (78.2–82.3) ³ | `b3e34bee7b950480` |
| B01 `sys_v53` | 7.4 s (7.3–7.5) | 9.4 s (9.3–9.5) ⁴ | `ba298f6028da5faa` |

All fingerprints are the references of the world bank: every result is bit for bit the
one before the stage.

1. `full` ran after `build` in the same checkpoint folder: `--no-cache` skips the
   checkpoints but not the sub-hex cache, so these runs had it warm
   (`v47_topoclimate` 12.6 / 12.6 / 17.6 s against 17.3 s before). The total is within
   the spread; the first generation of a world gains nothing from the cache.
2. One noisy run (v53 104.7 s against 93.8 s median); not a measured gain.
3. B01 before/after were measured in different sessions; unrelated stages also got
   slower (volcanism +1.2 s, minerals +0.8 s, biosphere +0.7 s), so the +4 s is machine
   drift. In one session: warm cache 77.1 s against cache off 79.0 s; Gate A 3.0 against
   3.3 s. B01 has less mountain detail than B05 (Gate A 3.7 s of 8 s), so the cache saves
   less there.
4. The code hash of the v45 group changed, so its checkpoint missed and v45 was
   recomputed (+1.5–2 s); `v53_earth` itself 4.36 → 4.50 s. Stage times, not totals,
   are the comparison here.

## 7. Parallel execution under the memory limit (question 4)

Measured on the group that the stage-4 thread pool parallelises most (`v4`, the world
and hex climate), B05, `--from v4 --system v4`, three runs each:

| Workers | Wall | `v4_climate` | Peak memory | Fingerprint |
|---|---|---|---|---|
| default (4) | 73.5 s (69.9–74.7) | 60.6 s (58.2–62.0) | 3.90 GB | `5925768f6f9fdd56` |
| 1 (`HEXWORLD_WORKERS=1`) | 72.5 s (71.7–72.7) | 60.4 s (60.4–61.2) | **2.50 GB** | `5925768f6f9fdd56` |

* **No measurable speed-up**, the same result. The long parts of `v4_climate` (the ocean
  solves) are sequential: each step needs the previous one. Why the pooled parts gain
  nothing (Python lock or their small share) was not profiled further.
* **+1.4 GB peak** with 4 workers: the workers' intermediate arrays exist at the same time.
  On the 15 GB test machine a 1000×800 world already uses most of the memory, so this is
  the wrong trade.
* **Processes instead of threads** would get past the lock but copy the world into each
  process — the same or more memory per worker, and the sequential ocean and history
  would not be split by it. Not worth it under the memory limit.
* **Where parallelism does pay:** independent worlds or independent systems in tests
  (one process each, `pytest -n`), limited by memory: the memory-aware worker count of
  stage 4 (`perf/parallel.auto_workers`) already sizes this.
* **Recommendation:** one worker for generation inside a process when memory is tight;
  the default is not changed in this stage because only B05 `v4` was measured.

## Data

Every run of this report (one JSON line per run, with stage times and fingerprints) and
the medians: `docs/perf2/stage5/` — `bench_*` before the stage, `bench_s5_*` after.
