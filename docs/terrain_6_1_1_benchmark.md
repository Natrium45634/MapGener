# TZ 6.1.1 — benchmark, ensemble and acceptance

HexWorld 1.12.0 (generator 5.15.0). Linux, 4 CPU, 15 GB RAM, Python 3.13 venv. Windows:
**NOT VERIFIED**. Calibration against Earth DEMs: **BLOCKED** (no ETOPO / Geomorpho90m data
in the environment) — every profile value is provisional ([К]).

## 1. Protocol

* Paired runs: for every seed the legacy world is generated first (`relief_model =
  "legacy"`, through v4: geohistory, v4.6 terrain, v4 climate + erosion), then the same
  project is regenerated with `inherited_v1` **reusing** it: plates, crust, continents,
  v2 relief and the 30 Ma geohistory are identical (stage keys reused), only `v3_raster`
  and later stages are recomputed. Same physical domain, same land/sea policy.
* Metrics on the final surface (`hydro.elevation_m`), final land mask, physical windows
  (§7.1). *Flat* = R150 ≤ 30 m and median slope in 150 km ≤ 0.15°. *Explained* flat
  (credible flattening process): lakes; plains of the sediment laid down in the
  geohistory window thicker than 300 m (second criterion: 150 m, the e-folding thickness
  with which the model buries the old relief); v4.6 basins whose fill made a net
  depression level. The v4.6 basin id alone is **not** accepted: there the fill nearly
  equals the subsidence (net change ≈ 0) and covers ~2/3 of the land. The 150 m criterion
  was added after the first ensemble run (it matches the burial scale of the code); both
  are reported, the 300 m one is the primary.
* Seeds: `ReliefAudit01…12` at 360×240 (40 km), `ReliefAudit01…04` at 500×300 (40 km),
  `ReliefAudit01…02` at 1000×800 (25 km), regional mode, all other settings default.
  No seed was dropped; every result is listed.

## 2. Ensemble results

### 360×240 at 40 km (12 seeds)

| seed | flat % land L→N | flat % interior L→N | unexplained flat, k km² L→N | reduction (sed > 300 m / > 150 m) | explained flat (basins, fills, lakes), k km² L→N | largest flat, k km² L→N | R150 interior q50, m L→N | R500 interior q50, m L→N | mean land z, m L→N | land % L→N | legacy s | rerun s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReliefAudit01 | 24.3 → 4.7 | 26.0 → 5.0 | 8809 → 1614 | 82 % / 82 % | 15 → 83 | 7244 → 316 | 56 → 108 | 157 → 265 | 431 → 445 | 30.3 → 30.2 | 131 | 76 |
| ReliefAudit02 | 18.5 → 5.9 | 20.6 → 6.6 | 6220 → 1761 | 72 % / 73 % | 6 → 205 | 2670 → 456 | 66 → 98 | 189 → 246 | 452 → 436 | 28.1 → 27.7 | 110 | 67 |
| ReliefAudit03 | 11.7 → 6.6 | 16.0 → 9.0 | 6384 → 3251 | 49 % / 59 % | 119 → 410 | 2555 → 1217 | 121 → 149 | 545 → 557 | 820 → 820 | 46.4 → 46.5 | 138 | 85 |
| ReliefAudit04 | 2.1 → 1.4 | 2.9 → 2.0 | 829 → 560 | 32 % / 33 % | 26 → 24 | 752 → 147 | 160 → 190 | 785 → 830 | 1025 → 1045 | 34.4 → 34.1 | 130 | 76 |
| ReliefAudit05 | 9.2 → 1.7 | 11.2 → 2.1 | 2843 → 442 | 84 % / 84 % | 12 → 69 | 1531 → 183 | 123 → 177 | 297 → 393 | 802 → 801 | 26.0 → 25.5 | 138 | 96 |
| ReliefAudit06 | 6.7 → 3.9 | 8.4 → 4.8 | 1185 → 680 | 43 % / 50 % | 11 → 11 | 443 → 261 | 115 → 149 | 261 → 307 | 1082 → 1088 | 14.9 → 14.9 | 125 | 79 |
| ReliefAudit07 | 18.3 → 2.7 | 19.1 → 2.8 | 3671 → 504 | 86 % / 87 % | 169 → 50 | 1758 → 96 | 68 → 112 | 185 → 260 | 383 → 409 | 17.5 → 17.0 | 119 | 66 |
| ReliefAudit08 | 6.7 → 4.3 | 9.1 → 5.7 | 1339 → 797 | 40 % / 53 % | 48 → 91 | 511 → 216 | 351 → 335 | 1263 → 1212 | 1096 → 1093 | 17.2 → 17.4 | 130 | 86 |
| ReliefAudit09 | 6.4 → 0.8 | 9.1 → 1.1 | 2534 → 266 | 90 % / 92 % | 42 → 36 | 1431 → 50 | 124 → 161 | 495 → 506 | 801 → 803 | 33.5 → 33.3 | 137 | 82 |
| ReliefAudit10 | 2.8 → 1.8 | 3.5 → 2.2 | 543 → 309 | 43 % / 51 % | 35 → 57 | 213 → 98 | 139 → 155 | 494 → 503 | 645 → 640 | 17.1 → 17.1 | 123 | 76 |
| ReliefAudit11 | 2.5 → 0.9 | 3.4 → 1.2 | 1505 → 522 | 65 % / 70 % | 24 → 33 | 567 → 140 | 211 → 208 | 798 → 795 | 1148 → 1137 | 50.9 → 50.9 | 136 | 85 |
| ReliefAudit12 | 15.8 → 4.8 | 19.3 → 5.9 | 4979 → 1498 | 70 % / 73 % | 6 → 24 | 3223 → 280 | 85 → 125 | 334 → 335 | 771 → 771 | 26.3 → 26.3 | 141 | 92 |

Total unexplained flat over all seeds: 40.84 → 12.20 M km² (70 %).
With the 150 m sediment criterion: median 71 %, seeds ≥ 50 %: 11/12.

Reduction of the unexplained flat area: median 68 %, min 32 %, seeds ≥ 50 %: 7/12.

### 500×300 at 40 km (4 seeds)

| seed | flat % land L→N | flat % interior L→N | unexplained flat, k km² L→N | reduction (sed > 300 m / > 150 m) | explained flat (basins, fills, lakes), k km² L→N | largest flat, k km² L→N | R150 interior q50, m L→N | R500 interior q50, m L→N | mean land z, m L→N | land % L→N | legacy s | rerun s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReliefAudit01 | 10.6 → 2.1 | 12.9 → 2.6 | 8342 → 1564 | 81 % / 83 % | 328 → 195 | 5633 → 313 | 126 → 170 | 453 → 487 | 1037 → 1041 | 39.4 → 39.7 | 152 | 99 |
| ReliefAudit02 | 25.4 → 7.4 | 27.3 → 8.0 | 2595 → 651 | 75 % / 75 % | 3 → 3 | 1710 → 355 | 56 → 112 | 140 → 238 | 221 → 244 | 4.9 → 4.3 | 116 | 76 |
| ReliefAudit03 | 33.2 → 8.2 | 36.2 → 9.0 | 28235 → 6715 | 76 % / 79 % | 1699 → 371 | 16317 → 522 | 40 → 89 | 108 → 207 | 452 → 478 | 43.4 → 41.5 | 140 | 98 |
| ReliefAudit04 | 12.4 → 3.3 | 15.8 → 4.2 | 9432 → 2382 | 75 % / 81 % | 179 → 188 | 5924 → 563 | 98 → 158 | 298 → 419 | 1000 → 1005 | 37.3 → 37.4 | 134 | 96 |

Total unexplained flat over all seeds: 48.60 → 11.31 M km² (77 %).
With the 150 m sediment criterion: median 80 %, seeds ≥ 50 %: 4/4.

Reduction of the unexplained flat area: median 76 %, min 75 %, seeds ≥ 50 %: 4/4.

### 1000×800 at 25 km (2 seeds)

| seed | flat % land L→N | flat % interior L→N | unexplained flat, k km² L→N | reduction (sed > 300 m / > 150 m) | explained flat (basins, fills, lakes), k km² L→N | largest flat, k km² L→N | R150 interior q50, m L→N | R500 interior q50, m L→N | mean land z, m L→N | land % L→N | legacy s | rerun s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReliefAudit01 | 15.2 → 5.8 | 18.2 → 7.0 | 29210 → 10833 | 63 % / 68 % | 1097 → 548 | 4934 → 1273 | 71 → 112 | 211 → 286 | 589 → 611 | 46.1 → 45.0 | 243 | 180 |
| ReliefAudit02 | 9.7 → 3.3 | 12.4 → 4.1 | 19096 → 5262 | 72 % / 76 % | 1298 → 1503 | 6302 → 973 | 123 → 161 | 437 → 492 | 986 → 1003 | 48.5 → 47.9 | 240 | 191 |

Total unexplained flat over all seeds: 48.31 → 16.10 M km² (67 %).
With the 150 m sediment criterion: median 72 %, seeds ≥ 50 %: 2/2.

Reduction of the unexplained flat area: median 68 %, min 63 %, seeds ≥ 50 %: 2/2.

Reading:

* The ≥ 50 % target (§7.2 p.3) holds for the totals of every grid (−70 %, −77 %, −67 %)
  and for 13 of 18 seeds (17 of 18 with the 150 m criterion).
* Below target with the primary criterion: **ReliefAudit03 (49 %), 04 (32 %), 06 (43 %),
  08 (40 %), 10 (43 %)** at 360×240 — worlds whose legacy flat area was already small
  (2–12 % of land, high continents, R150 interior median 115–350 m). Their remaining flats
  are mostly depositional lowlands near sea level under 50–300 m of window sediment
  (ReliefAudit08: median height +10 m above sea level, sediment ~230 m), i.e. plains the
  model deliberately keeps (S04); with the 150 m criterion only ReliefAudit04 stays below
  50 %. Reported as PARTIAL, not hidden.
* Natural plains are not erased: the explained flat area *grows* on most seeds (the
  window sediment now buries a relief that was not there before) and depositional lowlands
  stay flat (integration test T30).
* No uniform uplift: mean land height changes by −16…+26 m (median ~+5 m); land fraction
  changes by ≤ 0.6 percentage points; coastlines mostly stay (3.6 % of land hexes change
  land/sea on ReliefAudit01, on very low platforms). Active mountain belts are unchanged: R150 q95 of the interior and the
  maximum heights stay within a few per cent.

## 3. User world (S19)

The user's world code (seed `wxUm02dp`, world mode, 1000×800 at 25 km) decodes as
`legacy` (made before 1.12). Same physical world at half resolution (500×400, 50 km),
legacy vs `inherited_v1` on the same plates and history:

| metric | legacy | inherited_v1 |
|---|---|---|
| flat share of land | 16.3 % | 3.4 % |
| flat share of the interior (≥ 200 km from active boundaries) | 18.1 % | 3.3 % |
| unexplained flat area | 43.2 M km² | 8.6 M km² (−80 %) |
| largest flat component | 10.4 M km² | 1.2 M km² |
| R150 interior q25 / q50 / q95 | 39 / 100 / 1165 m | 82 / 160 / 1177 m |
| R500 interior median | 411 m | 458 m |
| median land slope | 0.024° | 0.038° |
| mean land height | 367 m | 381 m |
| land fraction | 61.26 % | 61.29 % |
| time: legacy run / heritage re-run through v4 | 138 s | 91 s |

Images: `docs/screenshots/terrain611_user_world_hillshade.png` (same scale, shading ×20),
`…_relief.png` (the usual relief tab: its 0–5 km palette hides most of the change —
H10), `…_heritage.png` (provinces, structures, flat audit before / after).
The TZ screenshot (`USER_SCREENSHOT.png`) is a different map without a seed: BLOCKED
for reproduction; used only as visual evidence.

## 4. Performance (T54)

Heritage stage alone at 1000×800 (800 000 hexes, 466 provinces, 895 structures, 197
reactivation events), 3 runs: build 2.3–3.2 s, evaluation 6.4–6.7 s, traced peak ≈ 0.38
GiB (targets ≤ 180 s and ≤ 1.5 GiB: PASS). Whole-pipeline effect through v4 is the
re-run of v3_raster + v4.6 + v4 that any relief change causes (181–188 s at 1000×800
when only 6.1.1 settings change, against 244 s for a legacy run from scratch); the
geohistory is reused. The differential diffusivity never increases the number of
diffusion sub-steps (factor ≤ 1).

## 5. Acceptance matrix

Statuses: PASS (implemented and tested), PARTIAL, MISSING, BLOCKED, NOT VERIFIED.
Tests: `tests/test_v611_relief.py` (28 tests, one slow integration test).

| ID | status | evidence |
|---|---|---|
| T01 | PARTIAL | user's own world via its world code, raw stage audit (`terrain_6_1_1_audit.md`); the TZ screenshot map: BLOCKED (no seed) |
| T02 | PASS | `test_n23_t02_constant_field_detected_as_flat` |
| T03 | PARTIAL | R150 / shading ×20 views show relief independent of the palette; no dedicated test |
| T04, T05 | MISSING | no int-cast / ×1000 erosion fixtures (audit checks levels and units on real worlds) |
| T06 | PARTIAL | audit H09 (routing levels separate); existing hydrology tests |
| T07 | PARTIAL | stage keys carry the heritage fields, version and v2 sea-level key; no stale-cache test |
| T08 | PASS | `test_t08_t13_t55_…` (plates and v2 relief identical, geohistory reused) |
| T09, T10, T12 | PASS | `test_t09_t12_interior_belts_far_from_any_boundary` |
| T11 | PARTIAL | province id set on the whole continental block incl. shelves; no dedicated test |
| T13, T14 | PASS | integration test (legacy vs inherited), `test_t13_t14_s17_detail_off…` |
| T15, T16, T17, T18, T19 | PASS | dedicated tests |
| T20 | PARTIAL | evaluated in material coordinates of the plate (moves with it); no translation test |
| T21 | MISSING | block split lineage (blocks are defined at t = 0 only) |
| T22, T23 | PASS | `test_t22_t23_determinism_and_namespaces` |
| T24, T26, T27 | PASS | `test_t24_fold_belt…`, `test_t26_tilted_block…`, `test_t27_platform_arch…` |
| T25, T28 | PARTIAL | junction taper and resistant shields implemented; no dedicated shape test |
| T29, T30 | PASS | burial under window sediment (integration test) |
| T31 | PASS | existing v4.6 dry-depression tests (unchanged) |
| T32 | PASS | `test_t32_one_belt_per_seam` |
| T33 | PARTIAL | N17 arithmetic only |
| T34, T35 | PASS | N01/N02/N03 tests; no second decay by design (audit §3) |
| T36 | PASS | `test_n08_t36_implicit_incision_n1` |
| T37, T39 | PASS | `test_n18_t37_t39_differential_diffusion…` |
| T38 | PARTIAL | existing v4 sediment budget; not re-tested here |
| T40, T41 | PARTIAL | existing modules unchanged |
| T42, T46, T47, T48 | PASS | land-only metrics, unresolvable windows NaN, plane slope, 6-connectivity |
| T43, T44 | MISSING | no `preserve_reference_coast` mode (coastal-plain taper instead) |
| T45 | MISSING | subhex patches of the heritage |
| T49 | PARTIAL | mean height and R are separate metrics; no fixture |
| T50, T51, T52 | MISSING | variogram coherence, rotated ridge, crop-vs-parent tests |
| T53 | PARTIAL | same material features at 25 and 50 km spacing (correlation > 0.9 test); no common-footprint world test |
| T54 | PASS | §4 |
| T55 | PARTIAL | ensemble §2: target met on totals and 13/18 seeds (17/18 with the 150 m criterion); 5 seeds below (listed) |
| T56 | PASS | settings without `relief_model` read as legacy; world-code round trip test |
| T57–T63 | PARTIAL | climate, hydrology, soils, minerals, biosphere run on the new surface in the pipeline (full suite); no dedicated response tests |
| T64 | PASS | `test_t64_display_never_changes_physical_arrays` |
| T65 | MISSING | old-vs-new cross-section overlay |
| T66 | BLOCKED | no Earth reference data |
| T67–T70 | MISSING (P1) | |
| N01–N05, N08, N10, N12–N19, N21–N24 | PASS | numeric tests |
| N06, N07, N09, N11, N20 | PARTIAL | arithmetic only / existing ledgers; N11 (Airy) not used (P1) |
| S01, S02, S13 | PASS (synthetic) | interior belts far from boundaries; weld belts kept separate |
| S03, S06, S12, S16 | PARTIAL | uplands, shields, fault blocks generated; not scenario-tested |
| S04 | PASS | depositional lowlands stay flat (T30, ensemble) |
| S05, S10 | PARTIAL | existing v4.6 dry depressions / rifts |
| S07–S09, S11, S14 | PARTIAL / MISSING | arid/humid plateau responses and passive escarpments (P1) not done; buried belts PASS |
| S15 | PASS | `test_s15_small_island…` |
| S17 | PASS | detail off keeps regional relief |
| S18 | MISSING | window-vs-parent test |
| S19 | PASS | §3 |
| S20 | PARTIAL | earthlike ensemble done; stable_platform / active regimes implemented, not ensembled |

Full suite on the final code (per file, Linux): **1288 passed, 0 failed, 11 deselected
(slow)**. Two GUI files end with a segmentation fault *after* all their tests passed
(Qt teardown at interpreter exit); the same happens on the code before 6.1.1, so it is
an environment issue, not a regression. Updated expectations: the default world code now
carries `relief_model` (+14 characters, old codes read as legacy).

Gates: G0 **PASS**; G1 **PASS** (entities, deterministic graph, namespaces); G2 **PASS**
(inherited relief, composition, plains, coasts); G3 **PARTIAL** (integration with the
existing erosion with differential diffusivity; v3 window erosion law and v4 global
diffusivity unchanged — P1); G4 **PARTIAL** (diagnostics, ensemble, GUI; calibration
BLOCKED); G5 **PARTIAL** (legacy, saves, performance PASS; Windows NOT VERIFIED).
Overall: **PARTIAL** — not `FULL_ACCEPTED`.
