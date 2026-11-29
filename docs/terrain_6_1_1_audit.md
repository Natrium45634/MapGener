# TZ 6.1.1 — G0 audit: why continents are flat

Status: **G0 PASS** (causes shown with data and checkpoints). Everything below was measured
on the repository code before the 6.1.1 changes (`relief_model = "legacy"` reproduces it
exactly), with the diagnostics of `src/hexworld/geomorph/relief_diag.py`.

## 0. Setup

* Code: branch `claude/laughing-goldberg-gu0z9w`, HexWorld 1.11.0 → 1.12.0, Python 3.11,
  NumPy (venv of the session), Linux. Windows: **NOT VERIFIED**.
* Worlds:
  * **User world** (S19) — the user's world code `HW2-AZPV…` (seed `wxUm02dp`, world mode,
    1000×800 at 25 km, 10 plates, continental fraction 0.55). Audited at half resolution
    (500×400 at 50 km, the same physical world); the full size is in the benchmark.
    `REFERENCE/USER_SCREENSHOT.png` of the TZ is a different, unnamed map (no seed given):
    it is used only as visual evidence, not as data.
  * **ReliefAudit01…12** — fixed seeds, 360×240 at 40 km, regional mode (ensemble).
* Metrics (TZ §7.1): `R_r = P95 − P05` of land heights in a physical window of radius
  `r` (offsets built per odd-q column parity, inverse-CDF quantile; windows of 500 km are
  sampled on a regular sub-lattice); slope from the least-squares plane through each hex
  and its neighbours in metres; *flat candidate* = land with `R150 ≤ 30 m` and median
  slope in the 150 km window `≤ 0.15°`; 6-connected components; *interior* = land with
  `d_boundary ≥ max(2d, 200 km)` from the active plate boundaries of the epoch
  (`boundary_class > 0`). `R50` is **unavailable** at 40 and 50 km spacing (radius < 2
  spacings, N19) and is reported as such, never as zero.

## 1. Checkpoints

Same land domain (the final land mask) at every checkpoint, so differences are changes of
the surface, not of the mask. `flat` = share of land; `largest` = largest flat component.

ReliefAudit01 (360×240, 40 km):

| checkpoint | field (owner) | flat % land | flat % interior | largest, M km² | R150 interior q25 / q50, m |
|---|---|---|---|---|---|
| base_v2 | `geo.macro_elevation_m` (stages/relief.py) | 11.7 | 12.0 | 1.97 | 43 / 78 |
| v3 base component | `hist.base_component_m` (v2 at material coords) | 13.6 | 14.6 | 1.92 | 38 / 58 |
| v3 epoch (after the 30 Ma window) | `hist.elevation_m` (pipeline_v3.sample_epoch) | **25.9** | **27.7** | **7.34** | 28 / 55 |
| v4.6 surface | `terrain.surface_elevation_m` | 25.0 | 26.7 | 7.34 | 29 / 56 |
| v4.6 bedrock | surface − sediment | 2.2 | 2.3 | 0.45 | 123 / 376 |
| v4 pre-erosion | `hydro.pre_erosion_elevation_m` | 25.0 | 26.7 | 7.34 | 29 / 56 |
| v4 post-erosion = final | `hydro.elevation_m` | 24.3 | 26.0 | 7.24 | 29 / 56 |

User world (500×400 at 50 km):

| checkpoint | flat % land | flat % interior | largest, M km² | R150 interior q25 / q50, m |
|---|---|---|---|---|
| base_v2 | 10.8 | 11.1 | 2.73 | 45 / 77 |
| v3 base component | 8.7 | 9.9 | 2.09 | 48 / 85 |
| v3 epoch | **16.4** | **18.8** | **8.98** | 38 / 81 |
| v4.6 surface | 16.5 | 18.7 | 8.86 | 38 / 79 |
| v4.6 bedrock | 5.5 | 5.9 | 2.84 | 78 / 264 |
| final | 15.9 | 17.7 | 9.80 | 40 / 102 |
| final with ice | 15.2 | 17.2 | 9.10 | 41 / 118 |

Reading: the v2 surface is already smooth inside the continents (R150 median 60–85 m on
150 km windows); the v3 geohistory window doubles the flat area and merges the flats into
one component of 7–9 M km²; v4.6 and the climate erosion of v4 change little; the
bedrock under the sediments of v3/v4.6 has relief, the surface on top does not. The
number of distinct land heights stays ~25 000 / ~115 000 (no quantisation, no clamp).

## 2. Hypotheses H01–H15

| H | verdict | evidence (file:line, measurement) |
|---|---|---|
| H01 base v2 has a few levels / constant interior | **CONFIRMED (smooth, not constant)** | `stages/relief.py:106` interior = monotone function of continentality + craton noise of 5000/2500 km (±260 m); `:111` swell with wavelengths 3600…450 km, the shortest at 1/8 amplitude (≈20 m). No structure at 50–300 km inside the plates: R150 interior median 77–85 m, q25 43–48 m. |
| H02 uplift only near current boundaries | **CONFIRMED** | v3 uplift comes from boundary interactions (`stages/history.py` snapshots); PMGE mountains only where the world relief `> 60 m` (`pipeline_v3.py:365`); interior uplift_total median 0 m on the user world flats (p95 1 m). |
| H03 ancient orogens limited | **CONFIRMED** | the only inherited belts are the welds of v2 continents (`pipeline_v3.py:172-198`, `extra_elevation = 0.45 × belt`): 0–5 welds per seed; **ReliefAudit01, 03, 08 have none** (12-seed count: 0,2,0,2,2,4,1,0,4,3,5,4). No provinces, no sutures inside a v2 continent, no prehistory. |
| H04 ancient relief cut by erosion | **CONFIRMED** | v3 erosion `stages/history.py:674-680` (fluvial + hillslope `-1100·soft·∇²h`, i.e. D ≈ 1100–2600 m²/yr on the ~60–95 km raster, no isostatic rebound): a synthetic 600 m, 200 km wide belt on an 800 m plateau keeps **70–77 m after 30 Ma** (e-folding ≈ 14 Ma; TZ prior τ = 40–350 Ma). With flexural rebound (ρc/ρm, 60–120 km) it would keep 170–230 m. v3 epoch: flat 13.6 → 25.9 %. |
| H05 excessive smoothing | **CONFIRMED (v3 and v4)** | v3: the hillslope term above. v4: `config.py:292` `diffusivity_m2_yr = 800` over `duration_ma = 2` → diffusion length √(Dt) ≈ 40 km; a 150 km wavelength is damped by exp(−k²Dt) ≈ 0.06. Measured on the repaired relief: R150 median 167 m before v4 erosion → 107 m after; flat 1.3 → 5.8 %. A test with D = 200 gives 134 m and 2.9 % but raises the mountains (R150 q95 +12 %), so the global value was **not** changed (TZ 4.0 calibration; see §3). No repeated blur passes on land (`pipeline_v3.py:343` filters only the new sea floor in gaps). |
| H06 composition overwrites detail | **PARTLY** | v3 deposition fills the gentle lowlands (`stages/history.py`, deposition weight `0.25·gentle`) and v4.6 basin fill: surface flat 25 % vs bedrock 2 %. Fill of real basins is legitimate (explained flats); it is not an assignment/max/min overwrite. |
| H07 clamp / quantisation / int dtype | **REJECTED** | float32 heights, 25 500 / 114 000 distinct land levels; `limit_elevation` (`mountains/backend.py:505`) is a soft cap of peaks only; `near_constant` (range ≤ 1 m in 150 km) is 0 km² before ice. |
| H08 mountains only in the PMGE patch | **CONFIRMED (by design)** | PMGE samples only `relief_field > 60 m` (`pipeline_v3.py:365`); interiors have no relief field to sample. |
| H09 fill-sinks as physical height | **REJECTED** | v4.6 surface = v4 pre-erosion bit-for-bit in stats; routing uses separate `routing_m` / lake levels (`stages/landscape.py`). |
| H10 palette / hillshade | **PARTLY** | grey relief scale `views.py:5161` (`√(z/5000)`) hides < 50 m; but the numbers above show the DEM itself is flat, so the renderer is not the cause. |
| H11 units / radii | **REJECTED** | erosion uses km cells consistently (`stages/history.py`, `g.cell`); hex metrics in km from `HexLayout`; N15 test. |
| H12 cache overwrote the DEM | **REJECTED** | stage keys chain v2 → v3 → v4.6 → v4; the checkpoints are consistent. |
| H13 sea mask / sea level | **REJECTED** | v3 uses the v2 sea level (`geo.sea_level_m`) with ocean connectivity; flats sit 660–990 m above it (user world), not at the shore. |
| H14 a seed branch switched structures off | **CONFIRMED (weld lottery)** | ancient belts exist only if v2 welded continents (H03): 3 of 12 seeds have none at all. |
| H15 inconsistent detail scale | **CONFIRMED** | v2 noise stops at 450 km; PMGE detail exists only in active systems; nothing between ~50 and ~400 km inside the plates. |

## 3. Root causes and what was changed

1. **No inherited geology inside the plates** (H01, H02, H03, H14, H15): a plate interior
   had one smooth v2 surface and, by chance, a weld belt. → **G1–G2**: `hexworld/heritage`
   builds crustal blocks, provinces, sutures with residual-relief belts, reactivation
   events, fault blocks, platform arches and province texture, in material coordinates,
   added once in `pipeline_v3.sample_epoch` (`relief_model = "inherited_v1"`).
2. **Erosion and diffusion too strong for quiescent relief** (H04, H05): the 30 Ma v3
   erosion and the v4 diffusion flatten 100–300 km relief in a few Ma.
   → The heritage is defined as the *present* expression of structures quiescent through
   the recent window (residual-relief prior with τ = 40–350 Ma, §5.1), so it is not
   decayed a second time by the v3 raster erosion ("no double decay"). The v4 erosion acts
   on it (valleys, dissected uplands) with a **rock-dependent diffusivity** (differential
   erosion, P0): resistant basement creeps up to 5× slower, nothing faster than the
   calibrated 800 m²/yr. The global v3 erosion law and the v4 `D` are **unchanged**:
   changing them alters every active mountain range (measured +12 % relief at D = 200);
   their recalibration with flexural rebound is recorded as a P1 item, not done silently.
3. Coastlines: the heritage grows in over the margin wedge of the v2 relief (1.8–4.2 local
   shelf scales inland of the continental-crust edge), independent of the sea level, so
   coastlines move little (ReliefAudit01: 3.6 % of land hexes change land/sea, on very low
   platforms) and a sea-level change still only reclassifies water.

## 4. What is not a cause / not changed

Renderer (H10) is not the cause; no clamp (H07), no fill (H09), no cache (H12), no unit
error (H11). The ocean floor, the active orogens, PMGE and the v4.6 basins are unchanged
by the repair (only the inputs of their consumers change).
