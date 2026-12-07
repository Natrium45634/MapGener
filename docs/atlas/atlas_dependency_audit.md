# Аудит зависимостей Природного атласа (ТЗ «Natural Atlas 1.0», §0.1)

Дата: 2026-12-07. База: ветка `claude/laughing-goldberg-gu0z9w`, HexWorld 1.33.0 / генератор
5.34.0 (до атласа). Мировые снимки для проверки: `w500` (500×300, 40 км, сид `qyuZcrTz`,
режим regional) и `w1000` (1000×800, 40 км, сид `HexWorld1`).

Статусы: **implemented** — есть и проверено на мире; **partial** — есть, но с пробелами;
**broken** — есть, но данные дефектны; **absent** — нет; **unverified** — есть, не проверено.

## 1. Сетка, координаты, единицы

| Что | Где | Факт | Статус |
|---|---|---|---|
| Топология | `hexgrid`, `project.layout` | плоские вершины, odd-q, 6 соседей; окно не периодично в regional, периодично по x в planet | implemented |
| Координаты | `layout.center`, `world_to_offset` | локальные планарные км, x — восток, y — юг; **не WGS84** | implemented |
| Площадь гекса | `layout.hex_area_km2` | √3/2·s², при 40 км = 1385.64 км² | implemented |
| Высоты | `hydro.layers["elevation_m"]`, `current_sea_level_m` | м над уровнем моря; глубины — отрицательные высоты | implemented |
| Сохранения | `SCHEMA_VERSION hexworld-project-4` | атлас ничего не сохраняет в проект: строится по запросу и кэшируется в памяти (`project._natural_atlas`) | implemented |

## 2. Доли поверхности и домены

| Источник | Поля | Статус | Замечание |
|---|---|---|---|
| Субгексовые доли | `topo_dry_fraction`, `topo_lake_fraction`, `topo_ocean_fraction` (float32, H×W, 0…1) | implemented | сумма = 1 на всех гексах (проверено) |
| Маска суши | `land_mask` (bool) | partial | включает озёрные гексы; на w500 128 гексов, где маска расходится с долями. Атлас считает площади **по долям**, расхождение — предупреждение `SRC-MASK-FRACTION` |
| Лёд | `glacier_fraction`, `ice_thickness_m` | implemented | лёд на суше — подмножество суши, не прибавляется к площади |

## 3. Аналитические модули второго уровня

| Модуль | API, которое использует атлас | Статус | Замечание |
|---|---|---|---|
| Геоморфология (GM 1.0) | `ensure_full`, `region_id[1..3]`, `records`, `outline`, `validation` | implemented | владелец районирования G1/G2/G3; атлас его не пересчитывает и не правит. G3 — проекция уровня (неразделённые G2 видны как G3) |
| Гидрография 6.1.2 | `get_hydrography`: `rivers`, `reaches` (`xs`,`ys`,`q_monthly`), `systems`, `system_of_cell`, `display_name` | implemented | имена — латиница, атлас хранит и латиницу (алиас), и кириллицу |
| Озёра | слой `lake_id`, `hydro.lakes` | implemented | 0-глубинные озёра есть (TG2-13) → `SRC-LAKE-ZERO-DEPTH-CELLS` |
| Горные системы | `hist.plan["systems"]`, слой `mountain_system_id`, `names.make_names(seed, "mountains", n)` | partial | на w500 в окне только 3 системы; имена в порядке систем |
| Моря и океаны | `names.place_labels` (kind sea/ocean), `toponymy.places._water_owner` | partial | неподписанная вода → технические `marine:unit-*` (не выдуманные моря) |
| Материки, острова | `hist.landmasses` / `geo.landmasses`, слой `landmass_id` | implemented | порог материка 1 млн км² (как в топонимике) |
| Архипелаги | — | absent → адаптер | атлас группирует острова: BFS по воде, зазор ≤ 3 гекса, ≥ 3 острова, материки не соединяются |
| Ландшафтный атлас 6.1 | `landscape.cached_atlas`, `regions["labels"]["land"][5]`, `passport.region_title` | partial | строится ~9 с (w500); атлас берёт его только если уже рассчитан, иначе `DEP-landscape: UNKNOWN` |
| Чудеса природы 6.1.3 | `wonders.detect.World`, `detect_all`, `catalog.TYPE_RU` | implemented | 0.4–4 с |
| Вулканизм 5.1 | `project.volcanism` (системы, координаты, тип) | implemented | |
| Опасности HAZ | `hazards.atlas.cached(project, part)`, `core.prob_from_rate` | partial | атлас показывает только уже рассчитанные части; нет расчёта → «нет модели», а не «безопасно» |
| Минералы 5.5.1 | `minerals.plan.systems` (dict: среда, глубина, discovery_state), `estimates` (лоты, `not_additive_group`), `provinces` | implemented | 3252 из 3899 провинций w500 без систем — помечены `no_systems` |
| Климат | `temperature_monthly_c`, `precip_monthly_mm`, PET, сток (H×W×12) | implemented | |
| SST | `hydro` `sea_surface_temperature_c` | broken | на океане NaN → атлас берёт `earth.sst_monthly_c` (12, H, W) |
| Ветер | `earth.wind_surface_u/v_seasonal_ms` (4, H, W) float16 | implemented | результирующий вектор (circular mean) |
| Почвы | плодородие, SOC kg/m², P | partial | SOIL-01 (P > массы профиля) проверяется валидатором |
| Биомы, Кёппен | `biomes.registry.BIOMES[i].ru`, `pipeline_v50.KOPPEN` | implemented | |

## 4. GUI, который расширен (не продублирован)

* `views.register_view` — новая вкладка «Природный атлас» тем же механизмом, что и все.
* Наведение/закрепление региона `map_view` (было только для геоморфологии) обобщено до
  источника регионов `_regions()`; атлас и геоморфология используют одну реализацию.
* Подсветка объекта из окна атласа — новый слой `feature_sel` (полигон/линия/точка) в том же
  рендере (`render.render_view`), без второго рендерера.
* Базовая панель гекса: строки атласа добавлены в `geo_passport.place_rows`; кнопка
  «🧭 В атласе» в `hex_panel`.
* Имена: используются существующие (`names`, `toponymy`, GM-имена, гидрография); второго
  движка имён нет.

## 5. Хеши первичных данных

`atlas.build.primary_hashes` считает sha256 авторитетных слоёв (рельеф, доли, климат, гидрология,
минералы) до и после сборки; `manifest.read_only_ok` = совпадение. На w500, w1000 и тестовом
мире 100×100 — совпадает.

## 6. Известные дефекты источников (показываются, не исправляются атласом)

| Код | Что | Где видно |
|---|---|---|
| TG2-12 | плоские участки равной высоты ≥ 100 гексов | `SRC-FLAT-HEIGHTS` |
| TG2-13 | озёра нулевой глубины | `SRC-LAKE-ZERO-DEPTH-CELLS` |
| SOIL-01 | P больше массы профиля | `SRC-SOIL-P` |
| маска/доли | 128 гексов (w500) | `SRC-MASK-FRACTION` |
| SST NaN | поле гидрологии на океане | обходится (`earth.sst_monthly_c`) |

## 7. Вывод

Все P0-источники для реестра есть. Отсутствовали только группировка архипелагов и
технические морские единицы — сделаны как read-only адаптеры внутри атласа. Ландшафтный атлас
и опасности — необязательные зависимости: без них разделы паспорта помечены «нет данных» с
причиной.
