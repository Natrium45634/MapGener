# TSG Performance 2.0 — stages 1–2 (P0, P12, P1, P2)

Status: stage 1 (P0 audit + P12 per-run report) and stage 2 (P1 stage graph + modes,
P2 persistent checkpoints) are implemented. Generation physics are unchanged: every
check below compares arrays bit for bit.

## 1. What was measured (P0)

Full numbers: `TSG_PERFORMANCE_BASELINE.md`, raw data: `performance_baseline.json`.

| size | median wall | peak RSS | cores busy |
|---|---|---|---|
| 100×100 | 114 s | 2.2 GB | 0.31–0.54 of 4 |
| 360×240 | 263 s | 1.9 GB | |
| 500×300 | 387 s | 2.5 GB | |

* ~100 s of every run is size-independent: v3 geological history and the v4 world
  climate run on the world reference raster (384 cells), not on the hex map.
* Largest hex-dependent costs at 500×300: cryosphere spin-up 85 s (half of it sparse LU
  factorisations), world climate 72 s, volcanism 47 s, minerals 46 s, biosphere 27 s.
* The machine is mostly idle: the pipeline is one long sequential chain.

## 2. Stage graph (P1)

`tools/perf2/trace_dag.py` records, for a real 60×40 run, which project fields every
stage reads and which stage wrote them (`dag_trace.md`, `dag_trace.json`), and which
source files each stage group executes (`src/hexworld/perf/stage_code.json`).

Findings:

* The chain is sequential at group level: v2 → v3 → v46 → v4 → v45 → … every group reads
  the previous ones. Independent pairs that can run in parallel later (stage 4, P3):
  **v53 (earth/cryosphere) ∥ v54 (atmosphere)** and **v551 (minerals) ∥ v55 (biosphere)**.
* One real feedback: v50 (biomes) adds `lake_*_hydrology` layers to `project.hydro`
  in place. A checkpoint of v4 therefore differs from the final world's hydro; tests
  account for this. The other "feedback" lines in the table are the final validation
  stage, which reads everything.

Modes (`hexworld dev`):

* **SYSTEM**: `dev run --system hydrology` computes only up to the system's group and
  stops (`until`).
* **INCREMENTAL**: `dev run` loads the deepest valid checkpoint and recomputes from there;
  `--from GROUP` forces recomputation from a group.
* **dry-run**: `dev plan` prints, per group, "load" or "compute", the reason
  (no checkpoint / code changed / config changed / forced) and the estimated seconds.

## 3. Persistent checkpoints (P2)

* After each stage group the whole project is stored. Large numpy arrays go into
  content-addressed blobs, so consecutive checkpoints share unchanged arrays: all 13
  groups of a 40×30 world take 550 MB, each group after v4 adds 6–11 MB, saving costs
  ~0.5 s per group.
* A checkpoint is valid when the world (v1 stage keys), the configuration and the code
  of that group and all earlier groups are unchanged. Code is hashed per file from
  `stage_code.json` plus always-relevant files (version, config, project, pipeline,
  geometry) and the native PMGE library.
* Writes are atomic, a lock directory guards concurrent runs, every blob's SHA-256 is
  checked on load (a damaged checkpoint is deleted and recomputed), and a quota
  (20 GB by default, `HEXWORLD_CHECKPOINT_QUOTA_GB`) evicts least recently used ones.
* Location: `HEXWORLD_CHECKPOINTS`, otherwise the user cache directory
  (`%LOCALAPPDATA%` / `$XDG_CACHE_HOME` / `~/.cache`) + `hexworld/checkpoints`.

Measured on a 40×30 world:

| run | wall |
|---|---|
| fresh `dev run` (with saving) | 52.4 s |
| after editing `stages/orography.py`: `dev run --system hydrology` (loads v3, computes v46 + v4) | 11.6 s |
| unchanged world, full run from cache | 0.8 s |

The cached world's fingerprint equals the fresh one (`223ab2dba2e47557`). Resuming
from v46, v45, v51 and v55 gave 0 array differences.

Two bugs found by these checks were fixed: a resumed run lost the warning
"Only one plate is visible…", and an `until` run could load a deeper checkpoint with
stale downstream data.

### 3.1 Stage salvage after a code edit

A group is invalidated as a whole when any traced file of it changes. Inside a group
some stages do not execute the edited file: e.g. an edit to `lakes/inventory.py`
invalidates v4, but v4's climate and erosion stages never run that file.

Checkpoints now also record a per-stage code hash (`stages` in `stage_code.json`:
the files traced under each progress label + the always-relevant set + native library).
After loading the deepest valid checkpoint, `run_with_checkpoints` looks for an older
checkpoint of the same world and the same config hash and takes from it the longest
prefix of the following stages whose code hash did not change (a prefix: a stage after
a recomputed one is never taken). Their results are attached as reusable stage caches;
the pipeline's normal stage-key check still applies on top.

Shown in `dev plan` ("stages reusable from an older run") and reported by `dev run`;
`--no-salvage` turns it off; `--from GROUP` disables it.

40×30 world, after editing `lakes/inventory.py`:

| run | wall | fingerprint |
|---|---|---|
| fresh | 134.9 s (machine loaded by other jobs) | `44d22710bdfc5565` |
| `--no-salvage` (loads v46, recomputes all of v4 and after) | 75.0 s | `44d22710bdfc5565` |
| with salvage (v4_climate and v4_evolution taken over) | 15.9 s | `44d22710bdfc5565` |

All arrays and warnings of the salvaged run equal the fresh run; only the bookkeeping
field `reused_stages` differs. A slow test repeats this on 24×16.

## 4. Limitations

* Code hashes are per file, not per function: editing any function in a file invalidates
  every group that executes that file (and every stage, for salvage).
* `stage_code.json` comes from traced runs (default config + legacy erosion). After adding
  modules or new call paths, regenerate it:
  `python tools/perf2/trace_dag.py OUT --code-only` (per config), then
  `trace_dag.py merge`. A test fails if a listed file disappears.
* `pipeline.py` is in the always-relevant set: any edit to it invalidates all checkpoints.
* P0 baseline peak-RSS field: the old baseline tool reported `ru_maxrss` of all children
  so far; it is renamed and the true per-run peak is taken from the run's own report.

## 5. Next (stage 3)

World bank B01–B10 + synthetic maps (P11), test modes and CLI (P7), export profiles (P8).
