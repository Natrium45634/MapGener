# ТЗ 6.1.5 — аудит G0: полярные и холодные пустыни, геотермальные местообитания

Аудит сделан по текущему коду (ветка разработки, генератор 5.18 → 5.19) и по реальным мирам,
а не по прежним отчётам. Подбиомы 6.1.5 — производная классификация «только для чтения»
поверх участков рельефа 5.0 (`project.biomes.units`). Родительские биомы, их ID и все слои
мира не меняются (тест T56 сверяет хэши). Отдельного биомного или топонимического движка
нет: имена берутся из службы имён 6.1.3 и гидрографии 6.1.2.

Статусы: PASS, PARTIAL, MISSING, BLOCKED, NOT VERIFIED, N/A.

## 1. Что было до изменений (базовая линия)

Мир Frost7, 160×120 гексов, 75 км, широтная раскладка «от полюса до полюса».

| Показатель (суша, |широта| ≥ 60°) | До 6.1.5 | После 6.1.5 |
|---|---:|---:|
| Гексов | 1 577 | 1 577 |
| Разных классов на карте | 21 | 26 (биом + подтип) |
| Доля самого частого класса | 0,519 (`barren_polar_rock`) | 0,273 |
| Полярные пустоши с подтипом | — | 52 % площади |

Однообразие подтверждено: больше половины полярной суши — один класс
`barren_polar_rock`. Внутри него 5.0 не различал скалу, щебень, песок, соль, морену и
мерзлотные формы.

**Находка выше по течению (климат v4, не меняется в этом этапе).** Медиана осадков на
полярных пустошах этого мира — 0,02 мм/год, 90-й процентиль — 14,5 мм/год. Индекс
морозного выветривания (FWI) пропорционален осадкам, поэтому он почти везде равен нулю.
Каменные поля (`POLAR_BLOCKFIELD`) редки не из-за правил 6.1.5, а из-за сухости
климатической модели. Править климат ради подбиомов запрещено ТЗ. Находка передана в
отчёт.

## 2. Владельцы входных данных

Все входы собирает `subbiomes/classify.gather()`. Если владельца нет, поле заполняется NaN
или «неизвестно», а не нулём.

| Владелец | Поля | Единицы / маска | Качество |
|---|---|---|---|
| 5.0 биомы (участки рельефа) | `unit_hex`, `unit_weight_hex`, `unit_surface_type`, `biome`, `vegetation_fraction`, `pft_cover` (22), `cover_fractions` (9), `cryo_*`, `z_m` | доли 0–1, мм, м; участок = доля гекса | модель |
| 4.5 среда и почвы | `parent_material_class`, `coarse_fragment_frac`, `soil_depth_m`, `soil_present`, `terrain_rocky_fraction`, `soil_salinity_proxy`, `waterlogging_months`, `permafrost_potential`, `frost_number`, `warmest_month_c`, `groundwater_recharge_annual_mm`, месячная температура | гекс | модель / прокси |
| v4 климат и гидрология | `precipitation_mm_yr`, `river_mask`, `discharge_m3_s`, `flow_receiver`, `lake_id`, `endorheic_mask`, `coast_type`, `lgm_ice_mask` | гекс | модель |
| 4.7 топоклимат | `slope_deg`, `glacier_fraction`, `perennial_snow_fraction`, `wind_exposure_mean`, `topo_lake_fraction` | гекс | модель |
| 5.3 Земля | `sand_thickness_m`, `glacial_erosion_mm_yr`, `ice_form`, `ice_initial_condition` | гекс | модель |
| 5.1 вулканизм | `hydrothermal_kind` (0 нет … 4 подледное, 5 горячий источник/фумарола), `geothermal_heat_mw`, `degassing_stress_fraction`, `tephra_load_kg_m2` | гекс, МВт | модель |
| 5.4 атмосфера / морская продуктивность | `marine_productivity_potential`, `coastal_marine_influence` | гекс | прокси |

Число месяцев с переходом через 0 °C (`freeze_thaw_months`, от −10 до +5 °C) — это число
месяцев, а не число циклов замерзания (T19).

### Нет владельца (BLOCKED)

| Предикат | Чего нет в генераторе | Типы, которые остаются «не определено» |
|---|---|---|
| `thaw_history_supported` | история деградации мерзлоты | `POLAR_PERMAFROST_LAKE_MOSAIC` |
| `seabird_colony_occupied`, `nutrient_transfer_supported` | колонии птиц и перенос N/P | `POLAR_ORNITHOGENIC_OASIS` |
| `geyser_or_hydrothermal_mudpot_present` | модель гейзеров (грязевые вулканы не считаются) | `GEO_GEYSER_MUDPOT_FIELD` |
| `actual_mineral_terraces`, `precipitation_history_supported` | геометрия травертиновых и гейзеритовых террас | `GEO_MINERAL_TERRACES` |

Профиля «жизнь отключена» в генераторе нет, поэтому `life_disabled` всегда «ложь».

## 3. Реестр

`subbiomes/data/subbiomes.json` — байт в байт `CONFIG/subbiomes.json` пакета ТЗ (схема
6.1.5.1): 32 типа (14 пользовательских, 6 расширений, 12 геотермальных) и 72 предиката.
Псевдоним `POLAR_CRYPT0GAM_BARREN` (с цифрой ноль) ведёт на `POLAR_CRYPTOGAM_BARREN`.
Второй записи и второй площади он не создаёт (T02).

Эталонный скрипт ТЗ запущен изолированно (`python3 -I ACCEPTANCE/check_reference.py`):

```
PASS: 32 registry entries, 72 predicate names, 394 formal truth-table cases; 16 numerical examples.
No actual HexWorld source, physics, or GUI tests performed.
exit 0
```

Родительские биомы 5.0, на которые ссылаются шлюзы: `barren_polar_rock`,
`tundra_polar_desert_sparse`, `barren_nunatak`, `desert_temperate_cold`,
`desert_high_mountain_cold`, `scree_alpine_sparse`. Все на месте, ID не менялись (T01).

## 4. Сопоставление предикатов с полями (§11.1)

Предикаты реестра — имена интерфейса. Ниже — во что каждый превращён в коде
(`subbiomes/classify.PREDICATE_SOURCES`). Пороги с пометкой [К] — настройки, не
калибровка.

| Предикат | Источник (owner / поле) | Правило | Качество |
|---|---|---|---|
| `ablation_or_wind_exposure` | cryo balance, wind_exposure_mean | < 0 or >= 0.7 | proxy |
| `acidic_substrate_supported` | degassing (acid-sulfate proxy) | else unknown | proxy |
| `actual_mineral_terraces` | no terrace / sinter geometry | unknown | missing |
| `actual_water_body` | hot spring with water supply |  | proxy |
| `actual_water_mosaic` | topo_lake_fraction, lake_id, waterlogging_months | >= 0.05 lakes or >= 4 waterlogged months | derived |
| `aerial_thermal_suitable` | warmest_month_c (air) | >= 5 C; < 0 false | derived |
| `angular_block_cover` | env coarse_fragment_frac, terrain_rocky_fraction, parent material | >= 0.35 and rocky >= 0.3 on bedrock/colluvium; < 0.2 false; between unknown | proxy |
| `basal_melt_or_margin_anomaly_supported` | 5.1 subglacial_geothermal field |  | derived |
| `bedrock_exposed` | cover_fractions rock / ice-free cover | >= 0.55 | derived |
| `blockfield_genesis_supported` | frost_weathering_index = susceptibility x freeze-thaw months/6 x P/400 mm x exposure | >= 0.25 true, < 0.1 false (months crossing 0 C are not cycles) | proxy |
| `coastal_context` | coast_type, coastal_marine_influence | coast or >= 0.3 | derived |
| `cold_plant_occupied` | pft_cover SHRUB_DWARF_COLD+SEDGE_RUSH+FORB_ALPINE+MOSS_LICHEN | >= 0.02 | pnv_cover |
| `connected_outflow` | river_mask / discharge leaving the hex | > 0 | derived |
| `cryptogam_occupied` | pft_cover MOSS_LICHEN | >= 0.02 | pnv_cover |
| `dark_particles_on_ice` | ice-free share of the hex, tephra_load_kg_m2 | >= 0.1 rock nearby or tephra; interior sheet false | proxy |
| `debris_on_ice` | ice_form, terrain_rocky_fraction, slope_deg, cryo balance | ablating mountain glacier under rocky slopes | proxy |
| `fumarole_present` | 5.1 degassing_stress_fraction | > 0 true, else unknown | proxy |
| `geyser_or_hydrothermal_mudpot_present` | no geyser model (mud volcanoes excluded) |  | missing |
| `glacial_history_supported` | lgm_ice_mask, glacier_fraction, ice_initial_condition, glacial_erosion_mm_yr | any | derived |
| `glacier_present` | unit realm | grounded_ice | derived |
| `gravel_cover` | parent material (till/alluvium/colluvium), coarse_fragment_frac, frost weathering | >= 0.2 coarse on a coarse sediment, or >= 0.35 residual regolith on bedrock with frost-weathering index >= 0.1 | proxy |
| `groundwater_supply` | groundwater_recharge_annual_mm, waterlogging | >= 50 mm or >= 2 months | derived |
| `hot_water_supported` | 5.1 hot_spring_fumarole |  | derived |
| `hydrothermal_alteration_supported` | 5.1 surface hydrothermal field |  | derived |
| `hydrothermal_supply_supported` | hot spring with >= 300 mm |  | derived |
| `ice_free_anchor` | unit realm | ice_free_land | derived |
| `ice_rich_ground` | permafrost_potential, parent material, waterlogging_months | >= 0.67 on fine wet ground; < 0.33 false | proxy |
| `late_snow_edge` | cryo_snow_months, cover snow_perennial | >= 8 months not perennial; < 6 false | derived |
| `life_disabled` | no lifeless profile exists in the generator | false | derived |
| `liquid_meltwater` | cryo_annual_melt_mm | > 10 mm | derived |
| `liquid_water_or_film` | water supply |  | derived |
| `marine_food_supported` | marine_productivity_potential of the neighbouring sea | >= 0.3 | proxy |
| `meltwater_supply` | glacier / perennial snow fraction (hex + neighbours), cryo_annual_melt_mm | >= 0.02 ice-snow and melt > 0 | derived |
| `microbial_energy_supported` | light window or degassing redox source |  | proxy |
| `microbial_occupied` | life present (microbes assumed cosmopolitan) | true | assumed |
| `microbial_thermal_chemistry_suitable` | chemistry regime known |  | proxy |
| `moisture_supported` | precipitation_mm_yr, waterlogging_months, river_mask | >= 300 mm or wet; < 150 dry | derived |
| `moss_occupied` | pft_cover MOSS_LICHEN | >= 0.02 | pnv_cover |
| `nutrient_transfer_supported` | no nutrient ledger of colonies | unknown | missing |
| `patterned_ground_supported` | frost_number, permafrost_potential, slope_deg, soil | frost >= 0.5 on < 10 deg soil; < 0.3 or >= 20 deg false | proxy |
| `persistent_exposed_ice` | cryo balance, firn SWE | balance < 0 and firn < 100 mm | proxy |
| `photic_active_window` | warmest_month_c (summer light) | > 0 C | derived |
| `plant_or_cryptogam_occupied` | pft_cover sum | >= 0.02 | pnv_cover |
| `post_melt_active_window` | cryo_snow_months, warmest_month_c | <= 10 and > 2 C | derived |
| `precipitation_history_supported` | no mineral precipitation history | unknown | missing |
| `relative_refuge_supported` | glacier_fraction of the hex and its 6 neighbours; vegetation contrast | >= 0.4 ice matrix, or veg >= 0.15 inside a < 0.05 matrix | derived |
| `rock_emerges_from_grounded_ice` | barren_nunatak or rocky ice-free unit in >= 0.7 ice neighbourhood |  | derived |
| `root_zone_thermal_suitable` | warmest_month_c + warm-ground dT | >= 5 C | proxy |
| `salt_crust_present` | cover_fractions salt, soil_salinity_proxy + endorheic_mask | salt >= 0.2 of ice-free cover or saline closed basin floor | derived |
| `salt_source_supported` | endorheic_mask, soil_salinity_proxy, coastal_marine_influence | closed basin with saline soil / salt cover | derived |
| `sand_cover` | earth sand_thickness_m, cover_fractions sand, parent aeolian_sand | > 0.5 m or sand >= 0.3 of ice-free cover | derived |
| `saturated_ground` | waterlogging_months | >= 3 true, 0 false | derived |
| `seabird_colony_occupied` | no seabird colony model in 5.5 | unknown | missing |
| `sediment_origin_supported` | env parent_material_class; residual frost regolith | a sediment class or in-situ frost-shattered debris | derived |
| `sedimentary_basin_supported` | endorheic_mask, parent material sediment, geo basin fill |  | derived |
| `sparse_cover` | biomes.units vegetation_fraction | < 0.2 | pnv_cover |
| `sparse_vascular_cover` | pft_cover (all but MOSS_LICHEN) | < 0.15 | pnv_cover |
| `subglacial_heat_supported` | 5.1 hydrothermal_kind subglacial / geothermal_heat_mw under ice |  | derived |
| `suitable_chemistry` | chemistry regime proxy (acid-sulfate / neutral-chloride / unknown) | neutral true, acid false, else unknown | proxy |
| `sulfur_deposit_or_sulfataric_evidence` | 5.1 degassing (sulfataric proxy) | > 0 true, else unknown | proxy |
| `surface_thermal_source` | 5.1 hydrothermal_kind hot_spring_fumarole / subglacial | a surface field; a deep reservoir alone is false | derived |
| `talus_supported` | slope_deg, terrain_rocky_fraction, colluvium | >= 25 deg rocky | proxy |
| `temperature_gradient_supported` | connected outflow |  | derived |
| `thaw_history_supported` | no degradation history in the generator | unknown | missing |
| `thermal_habitat_occupied` | moss or microbes present |  | assumed |
| `thin_or_absent_soil` | env soil_depth_m, soil_present | < 0.3 m or no soil | derived |
| `till_present` | env parent_material_class | glacial_till | derived |
| `vascular_occupied` | pft_cover vascular | >= 0.05 | pnv_cover |
| `warm_ground_supported` | 5.1 geothermal_heat_mw | > 0 MW | derived |
| `water_supply` | precipitation_mm_yr, river_mask | >= 300 mm or river | derived |
| `wet_stable_bank` | river_mask, waterlogging_months, slope_deg | wet and < 15 deg | proxy |
| `wetland_occupied` | pft_cover SEDGE_RUSH | >= 0.05 | pnv_cover |

## 5. Снимки «до» для проверки

| Сценарий | Мир | Где |
|---|---|---|
| Холодный сухой мир | Frost7 160×120, pole_to_pole | `p160` (scratch) |
| Влажный полярный, тёплый, сухой, без изменений | 12 сидов 120×90 | раздел 6 отчёта |
| Вулканический район | Frost7: 232 гекса с геотермальными полями 5.1 | там же |
| Берег и открытый океан | тест `test_T61_T63_T72_passport_blocks` на `hist_project` | `tests/test_subbiomes.py` |
| Большой мир | 1000×800 (`r61/big`), 500×300 (`r614/w500`) | раздел 7 отчёта |
