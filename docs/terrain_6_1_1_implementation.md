# TZ 6.1.1 — implementation: geological heritage of the continents

HexWorld 1.12.0, generator 5.15.0, `heritage-6.1.1-1`. Statuses: PASS / PARTIAL / MISSING /
BLOCKED / NOT VERIFIED (Windows GUI: **NOT VERIFIED**, Linux offscreen only).

## 1. Where it sits (no second engine)

```
v1 plates/crust -> v2 continents + macro relief (unchanged, hash-identical)
  -> v3 geohistory window (unchanged simulation, reused when only 6.1.1 settings change)
  -> v3_raster: sample_epoch(...)                       <- heritage added here, once
       macro = v2(material) + weld belts + HERITAGE + uplift - erosion + sediment + volcanic
  -> v4.6 terrain (basins, massifs, sea floor)            consumers of the corrected DEM
  -> v4 climate + erosion (differential diffusivity)      ...
  -> v4.5 / v4.7 / 5.x (soils, biomes, minerals, biosphere) read the new surface
```

* `src/hexworld/heritage/model.py` — entities and the analytic evaluation.
* `src/hexworld/pipeline_v3.py` — `get_heritage`, `heritage_layers`, the call in
  `sample_epoch`, the stage key (`HERITAGE_FIELDS` are taken out of the geohistory key and
  put into the `v3_raster` key with the heritage version and the v2 sea-level key).
* `src/hexworld/stages/landscape.py` — `differential_diffusivity`, `_laplacian_var`.
* `src/hexworld/geomorph/relief_diag.py` — multi-scale diagnostics (§7).
* `src/hexworld/heritage/views611.py` — map tab; `hex_report._heritage_rows` — hex panel.

## 2. Data model (TZ §2.1)

| TZ entity | implementation | notes |
|---|---|---|
| CrustalBlock | `CrustalBlock` | connected continental crust (fraction > 0.5) of the baseline raster inside the simulated area; < 400 000 km² → no provinces (S15) |
| GeologicalProvince | `GeologicalProvince` | anchor, kind (shield / platform / accreted terrane / young mobile belt), basement and assembly ages, fabric angle (mod π), elongation, cover, level, texture, resistance; `provenance = generated_prior` |
| GeoStructure | `GeoStructure` | `suture_belt` (one per seam), `fault_block`, `platform_arch`; R0, R_res, τ, present relief, half width, asymmetry, ridge wavelength, visibility / burial reason |
| ReliefEvent | `ReliefEvent` | `reactivated_orogen`: start / end age, rate m/Ma, displacement, surface expression, support, eligibility text |
| ReliefState | existing layers | `hist.elevation_m`, `bedrock_elevation_m`, `sediment_thickness_m`, `land_surface_with_ice_m`, routing levels stay with their owners; heritage adds `heritage_relief_m` |
| ReliefDiagnostics | `relief_diag.flat_diagnostics` | R50/150/500, slope, flat candidates, components, interior distance, NaN when unavailable |

Hex layers (v3, saved with the project): `heritage_relief_m`, `geo_province_id`,
`geo_province_kind`, `heritage_structure`, `basement_age_ma`, `inherited_orogeny_age_ma`.
The full model (`describe()`) — blocks, provinces, structures, events, rejected
candidates — goes into the history summary under `heritage`.

## 3. Construction (TZ §3)

* Namespaces: `geoprovince/v1/...` (blocks, provinces, sutures, structures, textures,
  warp). Nothing else reads them: plates, continents and the history are byte-identical
  (test T08), and changing the regime / densities never moves a province (T23).
* Number of provinces: `max(1, Poisson(A / 2.5 M km² × density))` from the physical
  area; anchors by deterministic farthest-point sampling.
* Province membership: smallest anisotropic distance in a domain-warped frame (1300 km,
  3 octaves, strength 0.34) — curved, elongated provinces, not Voronoi cells.
* Kind from the craton field of the baseline (`craton > ~0.4` → shield / platform),
  otherwise terrane / mobile belt; regimes change the mix.
* Seams: pairs of provinces that share a boundary; a seam keeps a belt with probability
  0.4 (craton–craton), 0.75 (with a terrane), 0.85 (with a mobile belt). Age of the last
  orogeny ≤ assembly age ≤ basement age ≤ world age (T16).
* Present relief: `R = R_res + (R0 − R_res) exp(−t/τ)`, R0 600–1600 m, R_res 0–400 m
  (resistance), τ log-uniform 40–350 Ma ([К], CONFIG ranges). Buried when both provinces
  are platforms with > 1.5 km of cover (structure kept, surface 0; T15).
* Reactivation: probability 0.3 × strength × regime; rate 5–100 m/Ma for 2–40 Ma ending
  0–25 Ma ago; displacement = rate × duration (≤ 1400 m), expression decays with the belt τ.
  No event → no uplift (T18).
* Fault blocks: probability by kind (0.12–0.4); tilted block with a tanh scarp, a gentle
  back slope and a half-graben, length 40–600 km, width 20–220 km, displacement 100–1400 m
  decayed since faulting (5–125 Ma).
* Platform arches: platforms and shields, probability 0.55; 500–2000 km long,
  80–600 m, asymmetric flanks, warped outline, height modulated over the dome.
* Province level: −180…+320 m by kind, **zero mean per block** (continents are not lifted
  as a whole); blended across seams with weights summing to one (N05 / N21).
* Province texture: band-limited anisotropic residual along the fabric, wavelength
  100–540 km (never below 3 hex spacings), amplitude by kind; `relief_detail = 0` removes
  it, the structures stay (T14, S17).

## 4. Composition (TZ §4.3)

`heritage = taper × (level + texture + blocks + arches) + taper × weld × belts`

* one belt per seam (T32), belt profile `B(u) = max(0, 1 − u²)²` across the seam with
  asymmetric half widths, along-seam segments and terminations from a smooth field,
  junction taper where three provinces meet (no spikes, T25), parallel ridges with
  longitudinal valleys anti-aliased below 2 hex spacings;
* `taper`: zero on oceanic crust and over the first ~500 km of continental crust; in the
  pipeline also the **margin wedge** of the v2 relief: the heritage starts at 1.8 and is
  full at 4.2 local shelf scales (`shelf_scale_km · e^{0.5·noise}`, ~170 km) inland of the
  continental-crust edge (`MARGIN_START`, `MARGIN_RAMP` in `pipeline_v3`). The wedge is a
  young sediment prism over old structure; it does not depend on the sea level, so a
  sea-level change still only reclassifies water (`derive_landmasses`, TZ 4.6). Very low
  platforms far inland can still meet the sea (−30…+70 m): there the old relief makes
  skerry coasts and islands (ReliefAudit01: 3.6 % of land hexes change land/sea). The
  model can also take a baseline shoreline (`land0`, distance to the ocean-connected
  water) — used by the synthetic tests, not by the pipeline;
* burial: the heritage expression is multiplied by `exp(−S / 150 m)`, `S` = sediment laid
  down in the geohistory window at the hex: thick fills keep their plains flat (T30, S04);
* `weld`: zero within ~150 km of the welds of v2 continents — their belts already come
  from the existing weld mechanism and the mountain plan, not added twice;
* added once to the material surface in `sample_epoch`; the active uplift, PMGE mountains,
  volcanoes, v4.6 basins and the sea floor are unchanged sources on top.

Rock: hexes where belts / blocks stand > 250 m get rock type 3 (resistant orogenic
basement); v4 erosion uses the rock both for `K` and (6.1.1) for the hillslope
diffusivity: factor `clip(exp(3 (0.62 − r)), 0.2, 1)` per hex, harmonic mean per face
(volume-conservative exchange, N18 / T37). Legacy: one diffusivity, exactly as before.

## 5. Settings, legacy, saves (TZ §8, §9)

| setting | values | default |
|---|---|---|
| `history.relief_model` | `inherited_v1`, `legacy` | `inherited_v1` for new worlds |
| `history.relief_regime` | `stable_platform`, `earthlike`, `tectonically_active` | `earthlike` |
| `history.inherited_density` | 0–2 | 1 |
| `history.reactivation_strength` | 0–3 | 1 |
| `history.relief_detail` | 0–2 | 1 |

* Settings saved without `relief_model` (every save and world code made before 6.1.1)
  read as **`legacy`**: an old world opens and regenerates exactly as before; the user
  switches «Рельеф материков» in the settings to get the heritage (explicit regeneration).
* Changing only these settings reuses the geohistory (the expensive simulation): only
  `v3_raster` and later stages are recomputed. A sea-level change reuses the epoch as
  before. With the geohistory switched off there is no heritage (the v2 relief).
* GUI: tab «Рельеф: геологическое наследие» (shading ×20, provinces, ancient structures,
  heritage contribution, R150, flat audit, basement age); hex panel rows «Геологическая
  провинция», «Унаследованная структура», «Возраст древнего орогенеза», «Вклад наследия
  в высоту»; settings in the «История» group. Display never regenerates; the diagnostics
  are computed from the stored DEM.

## 6. Not done here (honest list)

* Flexural / Airy rebound of erosion in the v3 window and a recalibrated v4 diffusivity
  (H04/H05 root parts) — **P1**, changes every active range; see the audit.
* Passive-margin escarpments, broad domes, karst, glacial reworking as heritage
  mechanisms — **P1 / MISSING** (existing modules for volcanism, ice, basins are used).
* Earth reference windows (ETOPO / Geomorpho90m) calibration — **BLOCKED** (no data);
  all profile values are provisional.
* Subhex patches for the heritage (`TerrainPatch`) — **MISSING**; the 4.7 hypsometry of
  the hex reads the coarse surface as before.
* `coast_policy = preserve_reference_coast` as a separate solver — **MISSING**; the
  margin wedge keeps most coastlines (3.6 % of land hexes change on ReliefAudit01).
* Cross-section with bedrock / sediment / ice for the heritage — **PARTIAL** (the existing
  4.6 cross-section tool shows the surface and bedrock; no old-vs-new overlay).
