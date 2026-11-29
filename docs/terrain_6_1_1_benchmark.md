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
| ReliefAudit01 | 24.3 → 4.7 | 26.0 → 5.1 | 8809 → 1595 | 82 % / 82 % | 15 → 103 | 7244 → 313 | 56 → 108 | 157 → 269 | 431 → 447 | 30.3 → 29.9 | 141 | 81 |
| ReliefAudit02 | 18.5 → 6.5 | 20.6 → 7.2 | 6220 → 2117 | 66 % / 67 % | 6 → 65 | 2670 → 604 | 66 → 99 | 189 → 245 | 452 → 435 | 28.1 → 27.9 | 109 | 64 |
| ReliefAudit03 | 11.7 → 6.6 | 16.0 → 9.0 | 6384 → 3240 | 49 % / 59 % | 119 → 424 | 2555 → 1217 | 121 → 149 | 545 → 558 | 820 → 820 | 46.4 → 46.5 | 129 | 83 |
| ReliefAudit04 | 2.1 → 1.5 | 2.9 → 2.0 | 829 → 574 | 31 % / 32 % | 26 → 24 | 752 → 158 | 160 → 191 | 785 → 828 | 1025 → 1044 | 34.4 → 34.0 | 126 | 75 |
| ReliefAudit05 | 9.2 → 1.4 | 11.2 → 1.7 | 2843 → 405 | 86 % / 86 % | 12 → 24 | 1531 → 144 | 123 → 179 | 297 → 427 | 802 → 805 | 26.0 → 25.4 | 125 | 81 |
| ReliefAudit06 | 6.7 → 4.2 | 8.4 → 5.2 | 1185 → 733 | 38 % / 44 % | 11 → 11 | 443 → 317 | 115 → 146 | 261 → 307 | 1082 → 1090 | 14.9 → 14.9 | 113 | 70 |
| ReliefAudit07 | 18.3 → 3.1 | 19.1 → 3.2 | 3671 → 592 | 84 % / 85 % | 169 → 48 | 1758 → 103 | 68 → 110 | 185 → 259 | 383 → 407 | 17.5 → 17.3 | 128 | 71 |
| ReliefAudit08 | 6.7 → 5.8 | 9.1 → 7.9 | 1339 → 1131 | 16 % / 34 % | 48 → 72 | 511 → 520 | 351 → 351 | 1263 → 1260 | 1096 → 1097 | 17.2 → 17.2 | 128 | 83 |
| ReliefAudit09 | 6.4 → 1.1 | 9.1 → 1.5 | 2534 → 394 | 84 % / 86 % | 42 → 40 | 1431 → 85 | 124 → 163 | 495 → 481 | 801 → 798 | 33.5 → 33.5 | 126 | 78 |
| ReliefAudit10 | 2.8 → 1.9 | 3.5 → 2.3 | 543 → 319 | 41 % / 60 % | 35 → 67 | 213 → 144 | 139 → 155 | 494 → 505 | 645 → 640 | 17.1 → 17.1 | 123 | 76 |
| ReliefAudit11 | 2.5 → 1.0 | 3.4 → 1.4 | 1505 → 592 | 61 % / 67 % | 24 → 17 | 567 → 140 | 211 → 210 | 798 → 794 | 1148 → 1138 | 50.9 → 50.9 | 117 | 74 |
| ReliefAudit12 | 15.8 → 4.9 | 19.3 → 5.9 | 4979 → 1510 | 70 % / 73 % | 6 → 24 | 3223 → 280 | 85 → 126 | 334 → 338 | 771 → 770 | 26.3 → 26.4 | 123 | 79 |

Total unexplained flat over all seeds: 40.84 → 13.20 M km² (68 %).
With the 150 m sediment criterion: median 67 %, seeds ≥ 50 %: 9/12.

Reduction of the unexplained flat area: median 63 %, min 16 %, seeds ≥ 50 %: 7/12.

### 500×300 at 40 km (4 seeds)

| seed | flat % land L→N | flat % interior L→N | unexplained flat, k km² L→N | reduction (sed > 300 m / > 150 m) | explained flat (basins, fills, lakes), k km² L→N | largest flat, k km² L→N | R150 interior q50, m L→N | R500 interior q50, m L→N | mean land z, m L→N | land % L→N | legacy s | rerun s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReliefAudit01 | 10.6 → 2.1 | 12.9 → 2.6 | 8342 → 1542 | 82 % / 83 % | 328 → 208 | 5633 → 313 | 126 → 172 | 453 → 505 | 1037 → 1049 | 39.4 → 39.3 | 144 | 89 |
| ReliefAudit02 | 25.4 → 10.3 | 27.3 → 11.1 | 2595 → 923 | 64 % / 65 % | 3 → 3 | 1710 → 355 | 56 → 109 | 140 → 236 | 221 → 237 | 4.9 → 4.3 | 117 | 70 |
| ReliefAudit03 | 33.2 → 9.3 | 36.2 → 10.2 | 28235 → 7977 | 72 % / 76 % | 1699 → 317 | 16317 → 1090 | 40 → 89 | 108 → 206 | 452 → 462 | 43.4 → 42.8 | 138 | 95 |
| ReliefAudit04 | 12.4 → 3.1 | 15.8 → 3.9 | 9432 → 2242 | 76 % / 81 % | 179 → 184 | 5924 → 563 | 98 → 160 | 298 → 421 | 1000 → 1004 | 37.3 → 37.4 | 133 | 89 |

Total unexplained flat over all seeds: 48.60 → 12.68 M km² (74 %).
With the 150 m sediment criterion: median 78 %, seeds ≥ 50 %: 4/4.

Reduction of the unexplained flat area: median 74 %, min 64 %, seeds ≥ 50 %: 4/4.

### 1000×800 at 25 km (2 seeds)

| seed | flat % land L→N | flat % interior L→N | unexplained flat, k km² L→N | reduction (sed > 300 m / > 150 m) | explained flat (basins, fills, lakes), k km² L→N | largest flat, k km² L→N | R150 interior q50, m L→N | R500 interior q50, m L→N | mean land z, m L→N | land % L→N | legacy s | rerun s |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| ReliefAudit01 | 15.2 → 6.9 | 18.2 → 8.3 | 29210 → 12790 | 56 % / 60 % | 1097 → 915 | 4934 → 3152 | 71 → 110 | 211 → 282 | 589 → 602 | 46.1 → 45.6 | 244 | 181 |
| ReliefAudit02 | 9.7 → 3.5 | 12.4 → 4.4 | 19096 → 5634 | 70 % / 74 % | 1298 → 1589 | 6302 → 975 | 123 → 163 | 437 → 507 | 986 → 1007 | 48.5 → 47.5 | 245 | 188 |

Total unexplained flat over all seeds: 48.31 → 18.42 M km² (62 %).
With the 150 m sediment criterion: median 67 %, seeds ≥ 50 %: 2/2.

Reduction of the unexplained flat area: median 63 %, min 56 %, seeds ≥ 50 %: 2/2.

Reading:

* The ≥ 50 % target (§7.2 p.3) holds for the totals of every grid (−68 %, −74 %, −62 %)
  and for 13 of 18 seeds (15 of 18 with the 150 m criterion).
* Below target: **ReliefAudit04, 06, 08, 10** — worlds whose legacy flat area was already
  small (2–7 % of land, high continents, R150 interior median 115–350 m); their remaining
  flats are mostly depositional lowlands at sea level under 50–300 m of window sediment
  (ReliefAudit08: median height +10 m above sea level, sediment 226 m), i.e. plains the
  model deliberately keeps (S04). **ReliefAudit03** (−49 % / −59 %) keeps 0.4 M km² of
  explained plains and a few interior lowlands. These are reported as PARTIAL, not hidden.
* Natural plains are not erased: the explained flat area *grows* on most seeds (the
  window sediment now buries a relief that was not there before) and depositional lowlands
  stay flat (integration test T30).
* No uniform uplift: mean land height changes by −17…+24 m (median ~+3 m); land fraction
  changes by ≤ 0.6 percentage points; coastlines stay (3 % of land hexes change on
  ReliefAudit01). Active mountain belts are unchanged: R150 q95 of the interior and the
  maximum heights stay within a few per cent.

## 3. User world (S19)

The user's world code (seed `wxUm02dp`, world mode, 1000×800 at 25 km) decodes as
`legacy` (made before 1.12). Same physical world at half resolution (500×400, 50 km),
legacy vs `inherited_v1` on the same plates and history:

| metric | legacy | inherited_v1 |
|---|---|---|
| flat share of land | 16.3 % | 3.3 % |
| flat share of the interior (≥ 200 km from active boundaries) | 18.1 % | 3.2 % |
| unexplained flat area | 43.2 M km² | 8.4 M km² (−80 %) |
| largest flat component | 10.4 M km² | 1.2 M km² |
| R150 interior q25 / q50 / q95 | 39 / 100 / 1165 m | 83 / 163 / 1180 m |
| R500 interior median | 411 m | 461 m |
| median land slope | 0.024° | 0.040° |
| mean land height | 367 m | 383 m |
| land fraction | 61.26 % | 61.28 % |
| time: legacy run / heritage re-run through v4 | 140 s | 90 s |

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
| T24–T28 | PARTIAL | parallel ridges, junction taper, tilted blocks, arches and resistant shields implemented; no shape tests |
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
| T55 | PARTIAL | ensemble §2: target met on totals and 13/18 seeds; 5 seeds below (listed) |
| T56 | PASS | settings without `relief_model` read as legacy; world-code round trip test |
| T57–T63 | PARTIAL | climate, hydrology, soils, minerals, biosphere run on the new surface in the pipeline (full suite); no dedicated response tests |
| T64 | PARTIAL | views only read layers; no hash test |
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

Gates: G0 **PASS**; G1 **PASS** (entities, deterministic graph, namespaces); G2 **PASS**
(inherited relief, composition, plains, coasts); G3 **PARTIAL** (integration with the
existing erosion with differential diffusivity; v3 window erosion law and v4 global
diffusivity unchanged — P1); G4 **PARTIAL** (diagnostics, ensemble, GUI; calibration
BLOCKED); G5 **PARTIAL** (legacy, saves, performance PASS; Windows NOT VERIFIED).
Overall: **PARTIAL** — not `FULL_ACCEPTED`.
