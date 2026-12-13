# CONSUMER_MATRIX — поля криосферы и их потребители (CSE C0)

Генерируется `tools/cse/c0_matrix.py` из реестра `consumer_registry.json`.
Классы — по `docs/engineering/DATA_BY_PURPOSE.md`: STATE — назначение «состояние
мира», EVOLUTION — явная эволюция. Читатели: статические (точное имя в
`src/hexworld`, вне модулей-писателей) и во время прогона (трассировка B01, от v54).

## Число полей по классам

| Класс | STATE | EVOLUTION |
|---|---|---|
| REQUIRED | 18 | 23 |
| DERIVED | 13 | 10 |
| OPTIONAL | 10 | 6 |
| EVOLUTION_ONLY | 4 | 6 |
| INTERNAL_NEEDED | 1 | 1 |
| DEFERRED | 4 | 4 |
| всего | 50 | 50 |

## Поля

| Поле | Ед. | STATE | EVOL | Чит. (стат./прогон) | Вывод в CSE | Риск удаления |
|---|---|---|---|---|---|---|
| `cryo_ice_mass_kg` | kg/cell | REQUIRED | REQUIRED | 8 / 1 | primary output of the state builder | high: IceSupport, export, mass ledger |
| `cryo_firn_on_body_kg` | kg/cell | REQUIRED | REQUIRED | 5 / 1 | state builder (steady firn column) | high: IceSupport load, export |
| `cryo_standalone_firn_kg` | kg/cell | REQUIRED | REQUIRED | 5 / 1 | state builder (snow/firn reservoir) | high: IceSupport load, export |
| `cryo_firn_mass_kg` | kg/cell | DERIVED | DERIVED | 1 / 1 | firn_on_body + standalone_firn | low |
| `cryo_firn_density_kg_m3` | kg/m3 | DERIVED | REQUIRED | 3 / 2 | steady Herron-Langway from T and accumulation (no age history -> steady column) | medium: IceSupport geometry, biome units |
| `cryo_body_fraction_cell` | 1 (cell plan area) | REQUIRED | REQUIRED | 11 / 3 | state builder | high: 11 src sites |
| `cryo_standalone_firn_fraction_cell` | 1 | REQUIRED | REQUIRED | 6 / 3 | state builder | high: biomes, IceSupport |
| `cryo_perennial_snow_fraction_cell` | 1 | REQUIRED | REQUIRED | 6 / 3 | state builder | high: biomes, IceSupport |
| `cryo_relic_firn_fraction_cell` | 1 | OPTIONAL | EVOLUTION_ONLY | 2 / 0 | NOT_APPLICABLE in STATE (no history) | low: export only |
| `cryo_firn_unknown_area_kg` | kg/cell | OPTIONAL | OPTIONAL | 3 / 0 | lazy diagnostic | low: export |
| `cryo_firn_on_glacier_fraction_cell` | 1 | OPTIONAL | OPTIONAL | 2 / 1 | from SMB > 0 on the body | low: only the biome view glacier_accumulation_fraction |
| `cryo_bare_ice_fraction_cell` | 1 | OPTIONAL | OPTIONAL | 1 / 0 | from SMB < 0 on the body | low: export |
| `cryo_accumulation_potential_fraction` | 1 | OPTIONAL | OPTIONAL | 1 / 1 | climate balance table | low: one unread biome view |
| `cryo_body_thickness_on_body_m` | m | DERIVED | DERIVED | 6 / 1 | mass, firn, density, fraction | high: biomes, erosion, hex report |
| `cryo_dense_ice_thickness_on_body_m` | m | DERIVED | DERIVED | 1 / 0 | mass / (rho_i f A) | low: export |
| `cryo_ice_equivalent_thickness_on_body_m` | m i.e. | DERIVED | DERIVED | 1 / 0 | mass terms / (rho_i f A) | low: export |
| `cryo_bed_under_body_m` | m a.s.l. | DERIVED | DERIVED | 3 / 1 | bed facets x cover | medium: IceSupport |
| `cryo_ice_surface_elevation_m` | m a.s.l. | DERIVED | DERIVED | 2 / 0 | bed + thickness | low: export |
| `cryo_cell_area_m2` | m2 | DERIVED | DERIVED | 5 / 2 | layout | medium: 5 readers (cheap to derive) |
| `land_ice_thickness_m` | m | DERIVED | DERIVED | 13 / 0 | mass / (rho_i A) | high: shelves, isostasy, minerals, civ, GUI (13 src sites) |
| `cryo_smb_kg_m2_yr` | kg m-2 yr-1 | OPTIONAL | REQUIRED | 1 / 0 | climate balance table | low: export |
| `cryo_flux_div_kg_m2_yr` | kg m-2 yr-1 | OPTIONAL | EVOLUTION_ONLY | 1 / 0 | transport diagnostic; DERIVED from M1/S1 fluxes | low: export |
| `cryo_calving_sea_kg_yr` | kg/yr | INTERNAL_NEEDED | INTERNAL_NEEDED | 2 / 0 | terminal flux of the state (Q_out at marine termini) | high: shelves input |
| `cryo_bare_snowfall_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 1 / 1 | climate balance (no ice needed) | medium: biome units |
| `cryo_bare_rain_mm_yr` | mm/yr | OPTIONAL | OPTIONAL | 0 / 0 | climate balance | none: no reader |
| `cryo_bare_melt_potential_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 1 / 1 | climate balance | medium: biome units |
| `cryo_bare_sublimation_potential_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 1 / 1 | climate balance | medium: biome units |
| `cryo_bare_balance_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 2 / 1 | climate balance | medium: biome annual balance |
| `cryo_body_smb_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 3 / 1 | climate balance at the ice surface | medium: biomes, report |
| `cryo_body_snowfall_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 1 / 2 | climate balance | medium: biome units |
| `cryo_body_melt_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 1 / 2 | climate balance | medium: biome units |
| `cryo_body_sublimation_mm_yr` | mm w.e./yr | REQUIRED | REQUIRED | 1 / 2 | climate balance | medium: biome units |
| `land_ice_smb_m_yr` | m i.e./yr | DERIVED | DERIVED | 3 / 0 | smb / rho_i | low: GUI, report |
| `cryo_ice_id` | - | REQUIRED | REQUIRED | 2 / 1 | topology (connected bodies) | medium: biomes, export |
| `cryo_ice_form` | enum FORMS | REQUIRED | REQUIRED | 2 / 1 | topology + morphology | high: 21 sites via ice_form |
| `cryo_state_class` | enum STATE_CLASSES | REQUIRED | REQUIRED | 2 / 1 | SMB sign + transport (relic -> NOT_APPLICABLE in STATE) | medium: glacier_state view |
| `ice_velocity_m_yr` | m/yr | DERIVED | REQUIRED | 8 / 0 | balance velocity Q / (H w) or SIA from H and slope | medium: erosion, subbiomes, report |
| `ice_seed_m` | m | EVOLUTION_ONLY | EVOLUTION_ONLY | 2 / 2 | provenance flag instead (STATE has no seed) | medium: becomes ice_initial_condition (subbiomes) |
| `cryo_firn_facet_kg` | kg | EVOLUTION_ONLY | EVOLUTION_ONLY | 0 / 0 | NOT_GENERATED in STATE | low: restart only |
| `cryo_firn_facet_span_yr` | yr | EVOLUTION_ONLY | EVOLUTION_ONLY | 0 / 0 | NOT_GENERATED in STATE | low: restart only |
| `cryo_dt_level` | - | EVOLUTION_ONLY | EVOLUTION_ONLY | 0 / 0 | none | none: no reader |
| `cryo_handoff_accumulation_kg_yr` | kg/yr | DEFERRED | DEFERRED | 1 / 0 | climate balance x cover (cheap) | low now (export only); GWC-D consumer |
| `cryo_handoff_melt_kg_yr` | kg/yr | DEFERRED | DEFERRED | 1 / 0 | climate balance x cover | low now; GWC-D (rivers) needs it |
| `cryo_handoff_sublimation_kg_yr` | kg/yr | DEFERRED | DEFERRED | 1 / 0 | climate balance x cover | low now |
| `cryo_handoff_calving_receiver_kg_yr` | kg/yr | DEFERRED | DEFERRED | 1 / 0 | terminal flux | low now |
| `shelf_thickness_m` | m | REQUIRED | REQUIRED | 8 / 1 | shelves from calving (unchanged owner) | high: biomes, wonders, landscape, civ |
| `grounding_line` | bool | OPTIONAL | OPTIONAL | 5 / 0 | shelves | low: GUI |
| `bedrock_deflection_m` | m | OPTIONAL | REQUIRED | 4 / 0 | isostasy of the load (diagnostic) | low: GUI, TG2 diagnostics |
| `land_surface_with_ice_m` | m a.s.l. | DERIVED | DERIVED | 8 / 0 | bed + f H + w | medium: geomorphology reader is broken (see C0_AUDIT) |
| `glacial_erosion_mm_yr` | mm/yr | DERIVED | REQUIRED | 3 / 0 | from velocity and thickness | medium: subbiomes |

## Читатели по полям

- **`cryo_ice_mass_kg`** (dense ice stock of the cell (the conserved quantity); f64 (H,W))
  - прогон: hexworld/cryo/support.py:85
  - статически: cryo/support.py:12, cryo/support.py:93, cryo/vertical.py:72, data_export.py:489, data_export.py:547, data_export.py:613, data_export.py:630, perf/worldbank.py:415
- **`cryo_firn_on_body_kg`** (firn on the ice body; f32 (H,W))
  - прогон: hexworld/cryo/support.py:85
  - статически: cryo/support.py:13, cryo/support.py:94, data_export.py:490, data_export.py:547, data_export.py:614
- **`cryo_standalone_firn_kg`** (firn off the body (perennial firn fields); f32 (H,W))
  - прогон: hexworld/cryo/support.py:85
  - статически: cryo/support.py:14, cryo/support.py:95, data_export.py:491, data_export.py:547, data_export.py:615
- **`cryo_firn_mass_kg`** (all firn of the cell; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339
  - статически: pipeline_v50.py:363
- **`cryo_firn_density_kg_m3`** (column-mean firn density (Herron-Langway with age); f32 (H,W), NaN no firn)
  - прогон: hexworld/cryo/support.py:89, hexworld/pipeline_v50.py:385
  - статически: cryo/support.py:89, data_export.py:495, pipeline_v50.py:385
- **`cryo_body_fraction_cell`** (ice body share of the full cell; f32 (H,W))
  - прогон: hexworld/cryo/support.py:85, hexworld/cryo/support.py:86, hexworld/pipeline_v50.py:339
  - статически: cryo/support.py:86, cryo/support.py:87, cryo/vertical.py:69, data_export.py:468, data_export.py:545, hex_report.py:736, hex_report.py:737, hex_report.py:743, pipeline_v50.py:1124, pipeline_v50.py:340, pipeline_v53.py:152
- **`cryo_standalone_firn_fraction_cell`** (standalone firn share of the cell; f32 (H,W))
  - прогон: hexworld/cryo/support.py:101, hexworld/cryo/support.py:85, hexworld/pipeline_v50.py:339
  - статически: cryo/support.py:100, cryo/support.py:101, cryo/vertical.py:70, data_export.py:469, data_export.py:618, pipeline_v50.py:353
- **`cryo_perennial_snow_fraction_cell`** (perennial snow share of the cell; f32 (H,W))
  - прогон: hexworld/cryo/support.py:104, hexworld/cryo/support.py:85, hexworld/pipeline_v50.py:339
  - статически: cryo/support.py:103, cryo/support.py:104, cryo/vertical.py:71, data_export.py:473, data_export.py:549, pipeline_v50.py:354
- **`cryo_relic_firn_fraction_cell`** (firn without current accumulation (needs history); f32 (H,W))
  - прогон: —
  - статически: data_export.py:471, data_export.py:619
- **`cryo_firn_unknown_area_kg`** (firn below the detection limit (area unknown); f32 (H,W))
  - прогон: —
  - статически: data_export.py:493, data_export.py:548, data_export.py:616
- **`cryo_firn_on_glacier_fraction_cell`** (accumulation facies inside the body; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339
  - статически: data_export.py:477, pipeline_v50.py:750
- **`cryo_bare_ice_fraction_cell`** (ablation facies inside the body; f32 (H,W))
  - прогон: —
  - статически: data_export.py:475
- **`cryo_accumulation_potential_fraction`** (climatological accumulation potential (never cover); f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339
  - статически: pipeline_v50.py:752
- **`cryo_body_thickness_on_body_m`** (physical body thickness on the body support (ice + firn); f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339
  - статически: cryo/vertical.py:75, data_export.py:479, data_export.py:636, hex_report.py:738, pipeline_v50.py:359, pipeline_v53.py:153
- **`cryo_dense_ice_thickness_on_body_m`** (dense ice on the body support; f32 (H,W))
  - прогон: —
  - статически: data_export.py:481
- **`cryo_ice_equivalent_thickness_on_body_m`** (ice equivalent of all reservoirs on the body; f32 (H,W))
  - прогон: —
  - статически: data_export.py:483
- **`cryo_bed_under_body_m`** (bed under the body (facet-weighted); f32 (H,W))
  - прогон: hexworld/cryo/support.py:85
  - статически: cryo/support.py:97, cryo/vertical.py:73, data_export.py:487
- **`cryo_ice_surface_elevation_m`** (bed_under_body + H_geom_on; f32 (H,W))
  - прогон: —
  - статически: cryo/vertical.py:74, data_export.py:485
- **`cryo_cell_area_m2`** (cell area; f32 (H,W))
  - прогон: hexworld/cryo/support.py:85, hexworld/pipeline_v50.py:339
  - статически: cryo/support.py:88, data_export.py:600, pipeline_v50.py:358, pipeline_v50.py:649, pipeline_v53.py:173
- **`land_ice_thickness_m`** (legacy v2: dense ice volume / full cell area; f32 (H,W))
  - прогон: —
  - статически: civ/adapter.py:267, cryo/support.py:107, cryo/support.py:132, hex_report.py:734, hex_report.py:735, minerals/stage.py:185, pipeline_v53.py:122, pipeline_v53.py:360, pipeline_v53.py:379, pipeline_v53.py:412, views.py:4769, views.py:4817, world_tools.py:445
- **`cryo_smb_kg_m2_yr`** (net surface balance of the cell (current epoch); f32 (H,W))
  - прогон: —
  - статически: data_export.py:497
- **`cryo_flux_div_kg_m2_yr`** (ice flux divergence; f32 (H,W))
  - прогон: —
  - статически: data_export.py:507
- **`cryo_calving_sea_kg_yr`** (calving into the sea (feeds the shelves); f32 (H,W))
  - прогон: —
  - статически: data_export.py:509, pipeline_v53.py:129
- **`cryo_bare_snowfall_mm_yr`** (snowfall on the bare surface; f32 (H,W), NaN sea)
  - прогон: hexworld/pipeline_v50.py:339
  - статически: pipeline_v50.py:389
- **`cryo_bare_rain_mm_yr`** (rain on the bare surface; f32 (H,W))
  - прогон: —
  - статически: —
- **`cryo_bare_melt_potential_mm_yr`** (melt potential of the bare surface; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339
  - статически: pipeline_v50.py:388
- **`cryo_bare_sublimation_potential_mm_yr`** (sublimation potential; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339
  - статически: pipeline_v50.py:391
- **`cryo_bare_balance_mm_yr`** (bare-surface balance (snowfall - melt - sublimation); f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339
  - статически: data_export.py:505, pipeline_v50.py:361
- **`cryo_body_smb_mm_yr`** (SMB on the body; f32 (H,W), NaN no body)
  - прогон: hexworld/pipeline_v50.py:360
  - статически: data_export.py:499, hex_report.py:739, pipeline_v50.py:360
- **`cryo_body_snowfall_mm_yr`** (body SMB term; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:372, hexworld/pipeline_v50.py:374
  - статически: data_export.py:501
- **`cryo_body_melt_mm_yr`** (body SMB term; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:372, hexworld/pipeline_v50.py:374
  - статически: data_export.py:502
- **`cryo_body_sublimation_mm_yr`** (body SMB term; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:372, hexworld/pipeline_v50.py:374
  - статически: data_export.py:503
- **`land_ice_smb_m_yr`** (legacy SMB view; f32 (H,W))
  - прогон: —
  - статически: hex_report.py:744, views.py:4770, views.py:4817
- **`cryo_ice_id`** (connected ice body id; i32 (H,W), -1 none)
  - прогон: hexworld/pipeline_v50.py:395
  - статически: data_export.py:555, pipeline_v50.py:395
- **`cryo_ice_form`** (none/mountain/cap/sheet/unknown; u8 (H,W))
  - прогон: hexworld/pipeline_v50.py:394
  - статически: data_export.py:556, pipeline_v50.py:394
- **`cryo_state_class`** (accumulation-fed / tongue / relic / firn / snow; u8 (H,W))
  - прогон: hexworld/pipeline_v50.py:756
  - статически: data_export.py:557, pipeline_v50.py:756
- **`ice_velocity_m_yr`** (depth-mean SIA flow speed (not a surface velocity); f32 (H,W))
  - прогон: —
  - статически: data_export.py:510, data_export.py:658, hex_report.py:742, hex_report.py:746, pipeline_v53.py:150, subbiomes/classify.py:358, subbiomes/classify.py:904, views.py:4771
- **`ice_seed_m`** (initial (seed) thickness of the spin-up; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:339, hexworld/pipeline_v50.py:396
  - статически: pipeline_v50.py:396, views.py:4772
- **`cryo_firn_facet_kg`** (restart: firn per facet; f32 (9,H,W))
  - прогон: —
  - статически: —
- **`cryo_firn_facet_span_yr`** (restart: firn age span; f32 (9,H,W))
  - прогон: —
  - статически: —
- **`cryo_dt_level`** (solver step level; i16 (H,W))
  - прогон: —
  - статически: —
- **`cryo_handoff_accumulation_kg_yr`** (current-epoch accumulation (hand-off window); f32 (H,W))
  - прогон: —
  - статически: data_export.py:511
- **`cryo_handoff_melt_kg_yr`** (meltwater release; f32 (H,W))
  - прогон: —
  - статически: data_export.py:513
- **`cryo_handoff_sublimation_kg_yr`** (sublimation loss; f32 (H,W))
  - прогон: —
  - статически: data_export.py:515
- **`cryo_handoff_calving_receiver_kg_yr`** (calving at the receiver cell; f32 (H,W))
  - прогон: —
  - статически: data_export.py:517
- **`shelf_thickness_m`** (floating shelf thickness; f32 (H,W))
  - прогон: hexworld/pipeline_v50.py:579
  - статически: civ/adapter.py:268, hex_report.py:751, landscape/axes.py:739, pipeline_v50.py:579, pipeline_v53.py:382, views.py:4773, views.py:4817, wonders/detect.py:458
- **`grounding_line`** (grounding line cells; bool (H,W))
  - прогон: —
  - статически: earth/shelves.py:49, hex_report.py:755, pipeline_v53.py:139, views.py:4797, views.py:4798
- **`bedrock_deflection_m`** (delayed isostatic deflection; f32 (H,W))
  - прогон: —
  - статически: cryo/support.py:30, hex_report.py:748, tg2/diagnostics.py:66, views.py:4774
- **`land_surface_with_ice_m`** (cell-mean surface with ice; f32 (H,W))
  - прогон: —
  - статически: geomorphology/analysis.py:176, geomorphology/analysis.py:178, geomorphology/analysis.py:188, geomorphology/analysis.py:201, geomorphology/analysis.py:204, pipeline_v53.py:196, pipeline_v53.py:197, views.py:4776
- **`glacial_erosion_mm_yr`** (glacial erosion rate; f32 (H,W))
  - прогон: —
  - статически: subbiomes/classify.py:179, subbiomes/classify.py:689, views.py:4775

## Представления биомов (владелец v50)

| Представление | Источник | Читатели (стат.) |
|---|---|---|
| `ice_thickness_m` | cryo_body_thickness_on_body_m | 34 |
| `ice_form` | cryo_ice_form | 26 |
| `ice_id` | cryo_ice_id | 11 |
| `ice_mass_balance_mm` | cryo_body_smb_mm_yr / cryo_bare_balance_mm_yr | 3 |
| `firn_swe_mm` | cryo_firn_mass_kg / cryo_cell_area_m2 | 11 |
| `perennial_snow_fraction` | units: perennial snow + standalone firn cover | 16 |
| `glacier_fraction` | units: body cover (cryo_body_fraction_cell) | 27 |
| `glacier_accumulation_fraction` | cryo_firn_on_glacier_fraction_cell | 1 |
| `glacier_accumulation_potential_fraction` | cryo_accumulation_potential_fraction | 1 |
| `snow_months` | biome seasonal snow (v50 own bucket) + perennial cover | 12 |
| `ice_initial_condition` | ice_seed_m > 0 | 6 |
| `glacier_state` | cryo_state_class | 5 |
| `cover_glacier_ice` | units: body cover | 5 |
| `cover_firn` | units: standalone firn cover | 5 |
| `cover_snow_perennial` | units: perennial snow cover | 3 |
