# TSG Performance 2.0 — stage 3 (P7 modes, P8 export profiles, P11 world bank)

## 1. Test and run modes (P7)

| Mode | Status | How |
|---|---|---|
| UNIT | done | functions + synthetic maps of `perf/worldbank.py` (ridge, depression, coastal glacier, river crossing chunk borders, strait, shelf, volcano) |
| SYSTEM | done | `hexworld test --world B03 --system cryosphere` = `dev run --system`: runs up to one system, loads everything before it from checkpoints |
| INCREMENTAL | done | `hexworld rebuild --world B01 --from hydrology` = `dev run --from`: recomputes from a system on; unchanged leading stages of a group are salvaged from older checkpoints (stage 2 report §3.1) |
| STANDARD | done | default settings (`--profile standard`) |
| FAST | in evaluation | `--profile fast` / `fast_b`: named sets of existing accuracy settings, every difference listed in the run report; evaluation plan fixed before runs (`FAST_PROFILE_PLAN.md`), results in the stage 4 report |
| REFERENCE | done (settings only) | `--profile reference`: `high` / `reference` accuracy settings; not benchmarked |
| REGION | **not done** | a local window with halo and boundary inflows needs boundary contracts of rivers and ice that do not exist yet; a region result must not pass for a global world (TZ §9), so nothing is faked here |

Memory guard: before a run the forecast (`worldbank.forecast_gb`, an assumption fitted to
the P0 peaks) is compared with `(1 − reserve) × free RAM`, reserve 20 %
(`HEXWORLD_MEMORY_RESERVE`); a run that does not fit is refused with exit code 3 unless
`--force-memory`. The forecast is not a measurement; the measured peaks are in §3.

## 2. Export profiles (P8)

`--export none|minimal|system|maps|full|debug` with `--export-dir`. Default for test runs:
`minimal` (metrics + performance report). Checkpoints are independent of the export.
Export time is measured separately (`export.export_s` in the performance report).

| Profile | Writes |
|---|---|
| none | nothing |
| minimal | `metrics.json` (world indicators, computed / loaded groups) + `performance_report.json` |
| system | + `system_layers.npz` of the groups computed by the run |
| maps | + first view of every map tab as PNG |
| full | + saved project + all views |
| debug | full + fingerprint + checkpoint decision |

Checked end to end on 24×16 (debug wrote 19 maps).

## 3. World bank (P11)

Ten worlds (`hexworld dev bank` lists them), fixed seeds and settings in
`perf/worldbank.py`. Reference run: `tools/perf2/bank_reference.py`, one world per fresh
process, export `minimal`, results in `worldbank_reference.json` next to this file.

**Caveat on time and memory.** These runs shared the machine with other jobs (a 56-minute
pytest run, LU experiments) and the code changed under them: B01–B03 ran before the
stage-4 LU changes, B04 with the LU reuse, B05–B10 also with threaded factorisation. The
digests are not affected (both changes are bitwise; checked by fingerprint), but the
times and peaks of different worlds are not comparable with each other. Clean timings
are in the stage 4 report. B08 ran last, alone; its slowest stages: biosphere 219 s,
Earth system 170 s, minerals 159 s, erosion 155 s, topoclimate 135 s, volcanism 93 s.

| World | Purpose | Size | Time, s | Peak, GB | Digest |
|---|---|---|---|---|---|
| B01 | balanced | 500×300 | 302 | 2.21 | `b3e34bee7b950480` |
| B02 | highlands | 500×300 | 597 | 2.74 | `8235389816b706be` |
| B03 | strong glaciation | 500×300 | 911 | 2.14 | `0df043950530fe23` |
| B04 | global drought | 500×300 | 328 | 3.66 | `73f1ea120d47c2ed` |
| B05 | archipelagos and coasts | 360×240 | 307 | 4.20 | `a83dc24afdda7841` |
| B06 | large river systems | 500×300 | 303 | 3.86 | `7a2cca272c8ab221` |
| B07 | supercontinent | 500×300 | 427 | 4.14 | `a9a6903aedc95f95` |
| B08 | scaling control | 1000×800 | 1279 | 10.08 | `ce08e72b80564cec` |
| B09 | isolated volcanoes | 360×240 | 271 | 3.73 | `620f89a13b842f48` |
| B10 | problem mountain lakes | 500×300 | 340 | 4.55 | `601b44c2e2a48fa9` |

### Does each world show what it is for?

Recorded as measured; the settings of the bank were **not** retuned after these runs.

| World | Key indicators | Verdict |
|---|---|---|
| B01 | land 15 %, 4 landmasses, max 3.3 km, precipitation on land 1223 mm | reference world, nothing to show |
| B02 | land 72 %, max 8.0 km, 21 % of land above 2 km | **shown** |
| B03 | permanent ice 27.5 % of hexes, mean land temperature −11 °C, 52 % of land without vegetation | **shown** |
| B04 | precipitation on land 704 mm (B01: 1223), 17 % without vegetation, endorheic 18 % (B01: 17 %) | **partly**: drier, but not a world of deserts |
| B05 | 12 landmasses, land 33 %, but 48 % of land above 2 km, max 8.1 km | **partly**: many landmasses, but mountainous rather than coastal |
| B06 | Strahler order 5 (B01: 4), max discharge 42 000 m³/s | **shown** |
| B07 | land 31 %, 10 landmasses (settings ask for a supercontinent with 40 % land) | **not shown** |
| B09 | 380 volcanic systems (B01: 1225), land 9 % | **not shown** by the system count: less land, fewer arcs; hotspot share not measured |
| B10 | endorheic 45 % of land, precipitation on land 334 mm | dry closed basins of the audited world are reproduced |
| B08 | 19 landmasses, land 38 %, 2782 volcanic systems; ran alone on the machine (forecast 9.7 GB, measured 10.1 GB) | control of scaling: 1279 s against the STANDARD target of 5–10 min — **not met** |

Two indicator notes:

* **Correction (found during stage 4).** `lake_hexes` and `lake_hexes_above_4km` of these
  reference runs counted every hex with any lake fraction, including the statistical
  sub-hex lakes, which are above zero on almost all ice-free land. The values in the table
  and in `worldbank_reference.json` (B02 4693, B05 4019, B06 808, B10 344, B08 958 above
  4 km) are therefore **not** counts of lakes, and the earlier reading of them as the "high
  lakes" of the five-worlds audit (HY-02) is withdrawn. The indicator now counts resolved
  lake bodies only (`lake_body_id ≥ 0`); the bank references get the corrected values at
  their next run.
* `emergent_islands` is 0 in all worlds: it counts islands born by eruptions inside the
  explicit event window (10 000 years), not volcanic islands in general.

## 4. Not done in stage 3

* REGION mode (see §1).
* GUI developer panel for modes / workers / RAM budget / cache (TZ §9): CLI only so far.
* `tsg benchmark --suite standard`: the bank runner exists as a tool script, not as a
  CLI command.
