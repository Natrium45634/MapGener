# FAST profile — pre-registered evaluation plan

Written and committed **before** any FAST run was made. Nothing here is changed after
seeing results; a deviation, if any, is reported as a deviation.

## What FAST is (TZ P7)

An approximate full world with an explicit list of differences. It never replaces
STANDARD in acceptance. Every difference is an existing config setting
(`src/hexworld/perf/profiles.py`), so it lands in the world code and checkpoint keys.

Two candidates:

| Candidate | Settings changed against STANDARD |
|---|---|
| FAST-A (`--profile fast`) | `earth.quality=fast`, `atmosphere.quality=fast`, `volcanism.physics_quality=fast`, `topoclimate.quality=preview` |
| FAST-B (`--profile fast_b`) | FAST-A + `history.time_step_ma=2.0` + `reference_cells=256` (instead of 384) |

FAST-A keeps the geology and the world raster; FAST-B also coarsens them, which attacks the
fixed cost (geological history and world climate work on the reference raster).

## Runs

* Worlds: `100×100` seed `gwcperf` (the P0 baseline world), bank B05 (360×240 archipelago),
  bank B01 (500×300). 1000×800 is not run.
* For each world: STANDARD, FAST-A, FAST-B; one run each, `--no-cache`, one at a time on an
  otherwise idle machine, `HEXWORLD_WORKERS` at its default.
* Recorded: wall time, peak RSS, per-stage times (P12 report), and the comparison below.

## Comparison (FAST against STANDARD of the same world)

Over the hexes of the map:

1. land/sea agreement (share of hexes with the same land/sea state);
2. elevation: RMSE and mean difference on hexes that are land in both;
3. biome class agreement on land in both;
4. annual precipitation and temperature: mean absolute difference on land in both;
5. the world indicators of `worldbank.reference_metrics` (relative differences listed).

## Decision rule (fixed now)

* FAST-B becomes the `fast` profile if, on all three worlds, land/sea agreement ≥ 90 % and
  biome agreement ≥ 70 %. Otherwise `fast` stays FAST-A and FAST-B stays available as
  `fast_b` with its measured differences.
* The TZ time targets (100×100: 5–15 s; 360×240: 20–40 s; 500×300: 30–60 s) are reported
  as met or not met; they are not used to choose between the candidates.
