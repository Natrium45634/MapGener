# Матрица допусков (Accuracy by Purpose 1.0)

Источник истины — машинно-читаемый реестр
`src/hexworld/accuracy/data/cryo_accuracy_v1.json` (политика `cryo_accuracy_v1`, версия 1.0,
статус DRAFT_ENGINEERING_POLICY). Таблица ниже сгенерирована функцией
`hexworld.accuracy.policy.matrix_markdown`; тест
`tests/test_accuracy_by_purpose.py::test_policy_registry_valid_and_matrix_doc_in_sync` падает,
если реестр и таблица разошлись. Править реестр, затем перегенерировать таблицу.

Регламент: [ACCURACY_BY_PURPOSE.md](ACCURACY_BY_PURPOSE.md).

## Криосфера, политика cryo_accuracy_v1

<!-- BEGIN GENERATED: cryo_accuracy_v1 -->
| Метрика | Роль | Единица | PREVIEW | STANDARD | HIGH_FIDELITY | REFERENCE |
|---|---|---|---:|---:|---:|---:|
| `mass_conservation` | HARD | 1 | ≤ 1e-09 | ≤ 1e-09 | ≤ 1e-09 | ≤ 1e-09 |
| `global_ice_mass` | ACCEPTANCE | kg | ≤ 15 % | ≤ 5 % | ≤ 2 % | ≤ 1 % |
| `global_body_area` | ACCEPTANCE | m2 | ≤ 10 % | ≤ 5 % | ≤ 3 % | ≤ 2 % |
| `system_ice_mass` | ACCEPTANCE | kg | ≤ 20 % | ≤ 8 % | ≤ 4 % | ≤ 3 % |
| `thickness_rms` | ACCEPTANCE | 1 | ≤ 20 % | ≤ 10 % | ≤ 5 % | ≤ 2 % |
| `contour_iou` | ACCEPTANCE | 1 | ≥ 0.8 | ≥ 0.9 | ≥ 0.95 | ≥ 0.98 |
| `global_glacier_runoff` | ACCEPTANCE | kg/yr | ≤ 20 % | ≤ 5 % | ≤ 3 % | ≤ 1 % |
| `basin_glacier_runoff` | ACCEPTANCE | kg/yr | ≤ 25 % | ≤ 10 % | ≤ 5 % | ≤ 3 % |
| `sea_level_equivalent` | ACCEPTANCE | m | не требуется | не требуется | не требуется | ≤ 0.5 m |
| `system_disappearance` | FUNCTIONAL | 1 | нет | нет | нет | нет |
| `unknown_as_zero` | HARD | 1 | нет | нет | нет | нет |
| `readiness_J` | DIAGNOSTIC | 1 | — | — | — | — |
| `readiness_p99_max` | DIAGNOSTIC | 1 | — | — | — | — |
| `branch_difference` | DIAGNOSTIC | 1 | — | — | — | — |
<!-- END GENERATED -->

Пояснения:

- Пороги профилей — назначенные инженерные значения ТЗ Accuracy by Purpose 1.0 §6 для
  **новых** испытаний той же физической задачи. Старые ворота CR2, H2, A′, H3 и H3.1 сохраняют
  свои вердикты (`docs/cryo4/ACCURACY_REASSESSMENT.md`).
- `mass_conservation` — относительная невязка журнала массы льда и фирна; порог 1e-9 взят из
  действующих тестов ядра (`tests/test_cryo_unified.py`, `tests/test_cryo_fix02.py`) и
  одинаков во всех профилях (HARD). Ослаблять его по профилю нельзя: валидатор реестра отвергает
  HARD-метрику с разными порогами.
- `thickness_rms` — RMS ошибки толщины, взвешенная по площади, делённая на RMS эталонной
  толщины на объединении ледовых масок (ТЗ §5.1).
- Сток (`global_glacier_runoff`) в REFERENCE зафиксирован одним значением, 1 %, до испытаний.
- Эквивалент уровня моря (0,5 м) требуется только в REFERENCE (перенесён из CR2); в остальных
  профилях метрика «не требуется» (NOT_APPLICABLE), пока не зарегистрирован порог и проверка
  береговой линии.
- Абсолютный допуск у почти нулевого эталона (`near_zero.abs_tol`) пока не зарегистрирован:
  сравнение с нулевым эталоном даёт NOT_EVALUATED, кроме случая «пусто/пусто». Деления на
  произвольный эпсилон нет.
- DIAGNOSTIC-метрики (J, максимум p99, разница ветвей) только записываются и вердикт не решают.

## Будущие матрицы других подсистем

Ориентиры ТЗ §12 (рельеф, климат, гидрология, озёра, океан, биомы, почвы, минералы) — DRAFT и не
являются воротами. Для каждой подсистемы одно значение на метрику утверждается при подготовке
модуля, до запусков, отдельным реестром `<subsystem>_accuracy_v1.json`.
