# Performance 2.0 — stage 5 plan (written before the measurements)

Scope set by the user for this stage:

* exact optimisation only: no approximate model of the world climate or the geological
  history; every change must keep the world fingerprint bitwise;
* sub-hex sampling (P4) in this order: caching → removing repeated computation →
  storage → only then adaptive detail;
* FAST-A and FAST-B are experimental (stage 4 report §3.1) and not used for physics tests;
* worlds of 360×240 (B05) and 500×300 (B01) only; no extreme worlds;
* comparative timings with at least three repeats, median and range.

## Measurements (`tools/perf2/repeat_bench.py`)

Per world (B05, B01), every run a fresh process, one at a time, on an otherwise idle
machine; threads at their default.

| Case | What is measured | Repeats |
|---|---|---|
| `full` | whole world without checkpoints | 3 |
| `build` | whole world writing every checkpoint (write overhead) | 1 |
| `load` | every group loaded from checkpoints, nothing computed | 3 |
| `from_v47` | partial generation: up to v54 loaded, v47 and later computed | 3 |
| `sys_v53` | one subsystem again: up to v45 loaded, v53 (glaciers, ocean) only | 3 |

Reported: median and min..max of the wall time and of every stage; peak memory; the
fingerprint of every run (`full` runs of one world must all agree, and agree with the
fingerprint of the code before the stage-5 changes).

A code change of this stage is reported as an A/B of `full` (3 + 3 runs) or, where it
touches one subsystem only, of the case that runs that subsystem.

## Questions to answer

1. Why B05 (360×240) takes longer than B01 (500×300).
2. Why the world climate (ocean) and the geological history cost nearly the same at every
   map size.
3. Where the active-cell approach of the lava step (stage 4 §4.1) applies elsewhere.
4. What parallel execution could give under the memory limit.
5. Sub-hex sampling: share of the time, what is computed twice, what a cache would save
   and when it is hit, the size of what it stores.
